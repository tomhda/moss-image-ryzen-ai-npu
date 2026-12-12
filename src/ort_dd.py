"""Small binding to the ORT 1.27 C API supplied with Ryzen AI 1.8.

ctypes releases the GIL during CreateSession. This is for grouped DD workers
only. A worker creates its sessions once and never overlaps Run with creation.
"""
from __future__ import annotations
import ctypes as C
import os
import weakref
from types import SimpleNamespace

import numpy as np

P, S, W, N, I = C.c_void_p, C.c_char_p, C.c_wchar_p, C.c_size_t, C.c_int
ref = C.byref
EP = b'RyzenAILightExecutionProvider'


def names(values):
    return (S * len(values))(*(v.encode('utf-8') for v in values))


def prefer_fast_cores():
    """Limit this short-lived worker to the fastest eligible Windows CPU set."""
    import psutil
    import struct
    from ctypes import wintypes as w

    try:
        query = C.WinDLL('kernel32').GetSystemCpuSetInformation
        query.argtypes = [P, w.DWORD, P, w.HANDLE, w.DWORD]
        length = w.DWORD()
        query(None, 0, ref(length), None, 0)
        if not length.value:
            return
        data = C.create_string_buffer(length.value)
        if not query(data, length, ref(length), None, 0):
            return
        cores = {}
        offset = 0
        while offset < length.value:
            size, kind = struct.unpack_from('<II', data, offset)
            if size < 8 or offset + size > length.value:
                return
            if kind == 0:
                group, cpu, rank = struct.unpack_from('<HB3xB', data, offset + 12)
                if group != 0:
                    return
                cores[cpu] = rank
            offset += size
        if len(set(cores.values())) > 1:
            process = psutil.Process()
            cpus = [c for c in process.cpu_affinity() if cores.get(c) == max(cores.values())]
            if cpus:
                process.cpu_affinity(cpus)
                print(f'load worker CPUs {cpus}', flush=True)
    except (AttributeError, OSError, ValueError, struct.error, psutil.Error):
        pass


class Runtime:
    def __init__(self, plugin):
        directory = plugin.parent
        self.plugin = str(plugin)
        self.search = os.add_dll_directory(str(directory))
        self.lib = C.WinDLL(str(directory / 'onnxruntime.dll'))
        self.lib.OrtGetApiBase.restype = C.POINTER(P)
        base = self.lib.OrtGetApiBase()
        version = C.WINFUNCTYPE(S)(base[1])()
        if version != b'1.27.0' or C.sizeof(P) != 8:
            raise RuntimeError(f'Parallel DD loading requires 64-bit ORT 1.27.0, got {version!r}')
        api = C.WINFUNCTYPE(C.POINTER(P), C.c_uint32)(base[0])(27)
        if not api:
            raise RuntimeError('ORT API 27 unavailable')
        # Indices are offsetof(OrtApi, member) / sizeof(void*) from the SDK's
        # onnxruntime_c_api.h. The ABI is checked before accessing the table.
        def bind(slot, result, *args):
            return C.WINFUNCTYPE(result, *args)(api[slot])

        message = bind(2, S, P)
        release_status = bind(93, None, P)

        def status_check(status, func, args):
            if status:
                try:
                    raise RuntimeError(message(status).decode('utf-8', 'replace'))
                finally:
                    release_status(status)

        def checked(slot, *args):
            func = bind(slot, P, *args)
            func.errcheck = status_check
            return func

        self.create_options = checked(10, P)
        self.free_options = bind(100, None, P)
        self.set_optimization = checked(23, P, I)
        self.set_intra = checked(24, P, I)
        self.set_config = checked(130, P, S, S)
        self.disable_arena = checked(19, P)
        self.disable_pattern = checked(17, P)
        self.add_provider = checked(304, P, P, P, N, P, P, N)
        self.add_ops = checked(228, P, W)
        self.create_session = checked(7, P, W, P, P)
        self.free_session = bind(95, None, P)
        self.input_count = checked(30, P, P)
        self.input_name = checked(36, P, N, P, P)
        self.free_name = checked(76, P, P)
        self.make_tensor = checked(49, P, P, N, P, N, I, P)
        self.free_tensor = bind(96, None, P)
        self.run = checked(9, P, P, P, P, N, P, N, P)
        self.env, self.allocator, self.mem = P(), P(), P()
        checked(3, I, S, P)(3, b'moss', ref(self.env))
        weakref.finalize(self, bind(92, None, P), self.env)
        checked(78, P)(ref(self.allocator))
        checked(69, I, I, P)(1, 0, ref(self.mem))
        weakref.finalize(self, bind(94, None, P), self.mem)
        prev = os.getcwd()
        try:
            os.chdir(directory)
            checked(301, P, S, W)(self.env, EP, self.plugin)
        finally:
            os.chdir(prev)
        devs, count = C.POINTER(P)(), N()
        checked(303, P, P, P)(self.env, ref(devs), ref(count))
        ep_name = bind(312, S, P)
        devices = [devs[i] for i in range(count.value) if ep_name(devs[i]) == EP]
        if not devices:
            raise RuntimeError('Ryzen AI Light EP unavailable')
        self.devices = (P * len(devices))(*devices)

    def open(self, folder, model, opts):
        opt = P()
        self.create_options(ref(opt))
        try:
            self.set_optimization(opt, 0)
            if opts.intra:
                self.set_intra(opt, opts.intra)
            if opts.no_spin:
                for pool in (b'intra', b'inter'):
                    self.set_config(opt, b'session.' + pool + b'_op.allow_spinning', b'0')
            if opts.no_arena:
                self.disable_arena(opt)
                self.disable_pattern(opt)
            config = {'dd_cache': (folder / 'cache').as_posix(), 'onnx_custom_ops_const_key': '',
                      'compile_fusion_rt': '0'}
            self.add_provider(opt, self.env, self.devices, len(self.devices),
                              names(config), names(config.values()), len(config))
            self.add_ops(opt, self.plugin)
            session = P()
            self.create_session(self.env, str(folder / model), opt, ref(session))
            return Session(self, session)
        finally:
            self.free_options(opt)


class Session:
    def __init__(self, ort, handle):
        self.ort = ort
        self.handle = handle
        weakref.finalize(self, ort.free_session, handle)
        self.inputs = []
        count = N()
        ort.input_count(handle, ref(count))
        for i in range(count.value):
            name = S()
            ort.input_name(handle, i, ort.allocator, ref(name))
            try:
                self.inputs.append(SimpleNamespace(name=name.value.decode('utf-8')))
            finally:
                ort.free_name(ort.allocator, name)

    def get_inputs(self):
        return self.inputs

    def run(self, output_names, feeds):
        # A and T produce float32 outputs with the same shape as x.
        inputs = [np.ascontiguousarray(value) for value in feeds.values()]
        outputs = [np.empty_like(feeds['x'], order='C') for _ in output_names]
        buffers = []
        try:
            for arr in inputs + outputs:
                if arr.dtype != np.float32:
                    raise TypeError(f'Expected float32, got {arr.dtype}')
                value = P()
                dims = (C.c_int64 * arr.ndim)(*arr.shape)
                self.ort.make_tensor(self.ort.mem, arr.ctypes.data, arr.nbytes, dims, arr.ndim, 1, ref(value))
                buffers.append(value)
            n, m = len(inputs), len(outputs)
            self.ort.run(self.handle, None, names(feeds), (P * n)(*buffers[:n]), n,
                         names(output_names), m, (P * m)(*buffers[n:]))
            return outputs
        finally:
            for value in buffers:
                self.ort.free_tensor(value)
