"""DynamicDispatch sessions shared by the DiT parent, workers and hardware probe.

Keep the dependency chain free of PyTorch. A grouped run starts a fresh
worker for each layer group in each denoising step.
"""
from __future__ import annotations
import ctypes
import os
import time
from pathlib import Path

import npu_config as cfg

EP_NAME = 'RyzenAILightExecutionProvider'
BLOCK_MODS = ('shift_a', 'scale_a', 'gate_a', 'shift_f', 'scale_f', 'gate_f')
_dd_registered = False


def custom_op() -> Path:
    return cfg.ryzen_dll()


def register_dd():
    global _dd_registered
    if _dd_registered:
        return
    import onnxruntime as ort
    dll = custom_op()
    os.add_dll_directory(str(dll.parent))
    ctypes.CDLL(str(dll))
    prev = os.getcwd()
    try:
        os.chdir(dll.parent)
        ort.register_execution_provider_library(EP_NAME, str(dll))
    finally:
        os.chdir(prev)
    _dd_registered = True


def dd_session_dir(dd_dir: Path, onnx_name: str, intra=2, no_spin=False, no_arena=False, *, cpu_fallback=False):
    """dd_dir 直下の onnx を開く。compile_fusion_rt は 0 のまま開く。"""
    import onnxruntime as ort
    register_dd()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if intra:
        so.intra_op_num_threads = intra
    if no_spin:
        so.add_session_config_entry('session.intra_op.allow_spinning', '0')
        so.add_session_config_entry('session.inter_op.allow_spinning', '0')
    if no_arena:
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
    so.add_provider_for_devices([d for d in ort.get_ep_devices() if d.ep_name == EP_NAME], {
        'dd_cache': (dd_dir / 'cache').as_posix(), 'onnx_custom_ops_const_key': '', 'compile_fusion_rt': '0'})
    if cpu_fallback:
        if intra:
            so.inter_op_num_threads = 1
        so.add_provider('CPUExecutionProvider', {})
    so.register_custom_ops_library(str(custom_op()))
    return ort.InferenceSession(str(dd_dir / onnx_name), sess_options=so)


def mem_snapshot():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        vm = psutil.virtual_memory()
        d = {'rss_mb': mi.rss/2**20, 'private_mb': (mi.private/2**20 if hasattr(mi,'private') else None),
             'avail_mb': vm.available/2**20, 'peak_wset_mb': (mi.peak_wset/2**20 if hasattr(mi,'peak_wset') else None)}
        return d
    except Exception as e:
        return {'error': str(e)}


class CheckedAttention:
    """Optional repeatability check for a DD attention session with one output."""
    def __init__(self, session, layer):
        self.session = session
        self.layer = layer

    def get_inputs(self):
        return self.session.get_inputs()

    def run(self, names, feeds):
        import numpy as np

        def same(a, b):
            return (a.shape == b.shape and a.dtype == b.dtype
                    and np.array_equal(a.view(np.uint8), b.view(np.uint8)))

        first, = self.session.run(names, feeds)
        second, = self.session.run(names, feeds)
        if same(first, second):
            return [first]
        print(f'attention mismatch at layer {self.layer}, running a third time', flush=True)
        third, = self.session.run(names, feeds)
        if same(first, third) or same(second, third):
            return [third]
        raise RuntimeError(f'All three attention outputs differ at layer {self.layer}')


def group_plan(size, group, available_mb):
    """Choose the batch of layers and the memory check from the same estimate."""
    per_pair = 750 if size == 1024 else 350
    reserve = 1024
    if size == 1024 or group == 'g3':
        count = 14
    elif group == 'g2' or (group == 'auto' and available_mb < 42 * per_pair + reserve):
        count = 21
    else:
        count = 42
    return count, per_pair, count * per_pair + reserve


def session_parts(layers, size):
    for layer in layers:
        if size == 1024:
            yield layer, 'A', cfg.attn1024_dir(layer), 'replaced.onnx'
        else:
            yield layer, 'A', cfg.attn512_dir(layer), 'replaced_var.onnx'
        yield layer, 'T', cfg.ffn_dir(layer), 'replaced.onnx'


def create_sessions(layers, opts, watch_gb=2.5, *, resident=False):
    """Load all sessions before any Run, checking available RAM after each load."""
    from contextlib import ExitStack
    sessions, each = {}, {}
    t_all = time.perf_counter()
    threads = 1 if resident else getattr(opts, 'load_threads', 1)
    if not 1 <= threads <= 4:
        raise ValueError('load_threads must be between 1 and 4')
    parts = list(session_parts(layers, opts.size))

    def load(part):
        layer, kind, folder, model = part
        t = time.perf_counter()
        if runtime is None:
            session = dd_session_dir(folder, model, opts.intra, opts.no_spin, opts.no_arena)
        else:
            session = runtime.open(folder, model, opts)
        if kind == 'A' and getattr(opts, 'verify_attention', False):
            session = CheckedAttention(session, layer)
        return session, time.perf_counter() - t, mem_snapshot().get('avail_mb')

    # Initialize the provider and first A/T pair on the caller thread. Only
    # create independent sessions concurrently, in bounded waves. All futures
    # have joined before the caller uses or releases any session.
    with ExitStack() as stack:
        runtime = None
        if threads > 1:
            from concurrent.futures import ThreadPoolExecutor
            from ort_dd import Runtime
            runtime = Runtime(custom_op())
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=threads))
        pos = 0
        while pos < len(parts):
            width = 1 if pos < 2 else threads
            batch = parts[pos:pos + width]
            pos += len(batch)
            results = [load(batch[0])] if len(batch) == 1 else list(pool.map(load, batch))
            for (layer, kind, _, _), (session, dt, avail) in zip(batch, results, strict=True):
                tag = f'{layer}:{kind}'
                sessions[tag] = session
                each[tag] = dt
                memory = f' avail {avail:.0f}MB' if avail is not None else ''
                print(f'session {tag}: {dt:.2f}s{memory}', flush=True)
                if avail is not None and avail < watch_gb * 1024:
                    print(f'AVAIL LOW {avail:.0f}MB < {watch_gb}GB at {tag}', flush=True)
                    return None, each, time.perf_counter() - t_all, layer
    return sessions, each, time.perf_counter() - t_all, None


def run_timed(sess, out_names, feeds):
    t = time.perf_counter()
    r = sess.run(out_names, feeds)
    dt = (time.perf_counter() - t) * 1000
    return dict(zip(out_names, r)), dt
