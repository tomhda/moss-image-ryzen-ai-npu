"""DiT段 (NPU env): 全組4ステップ、最後の潜在を npz 保存。--size 512|1024。
512 は A が replaced_var、1024 は A が attn1024。T は共通の FFN の塊。
worker は実行ごとの一時フォルダを使い、run_id で今回の分だけ受け取る。"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
import dit_runtime as dd
import prepost as rn
import layer_var as lv
import layer_hd as lh
from moss_model import load_pipeline_module
import npu_config as cfg
from resolution import latent_grid
from image_latents import fast_schedule, load_initial, set_strength

def cpu_seconds() -> float:
    t = os.times()
    return t.user + t.system

def rope_tables(gen, text_len, height, width):
    rope = gen['rope_mod'](height, width, text_len, torch.device('cpu')).numpy()
    return rope[0, :, :64], rope[0, :, 64:]


def make_scheduler():
    sch = load_pipeline_module(cfg.moss()).MOSSImageScheduler()
    sch.set_timesteps(4, device='cpu')
    return sch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--intra', type=int, default=2)
    ap.add_argument('--load-threads', type=int, choices=range(1, 5), default=1)
    ap.add_argument('--reuse-ffn', action='store_true',
                    help='Retain all FFNs between steps and replace only the attention sessions')
    ap.add_argument('--no-spin', action='store_true')
    ap.add_argument('--no-arena', action='store_true')
    ap.add_argument('--verify-attention', action='store_true', help='Repeat each attention call and check its output')
    ap.add_argument('--torch-threads', type=int, default=1)
    ap.add_argument('--group', choices=['auto', 'all', 'g2', 'g3'], default='auto')
    ap.add_argument('--size', type=int, choices=[512, 1024], default=512)
    ap.add_argument('--width', type=int)
    ap.add_argument('--height', type=int)
    ap.add_argument('--strength', type=float)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--_reexec', action='store_true')
    a = ap.parse_args()
    if a.reuse_ffn and a.group != 'auto':
        ap.error('--reuse-ffn requires --group auto')
    t_start = time.perf_counter(); c_start = cpu_seconds()
    worker_cpu_total = 0.0
    try:
        height, width = latent_grid(a.size, a.width, a.height)
        IMGTOK = height * width
        LAYER = lv if a.size == 512 else lh
        RUN_LAYER = lv.run_layer_var if a.size == 512 else lh.run_layer_hd
        if a.torch_threads:
            torch.set_num_threads(a.torch_threads)
        torch.set_grad_enabled(False)
        out = Path(a.out)
        manifest = json.loads((out / 'text_manifest.json').read_text(encoding='utf-8'))
        if manifest.get('run_id') != a.run_id:
            raise SystemExit(f"text_manifest の run_id が違う: {manifest.get('run_id')} != {a.run_id}")
        entries = manifest['items']
        print(f'dit size {a.size} items {len(entries)} failed {len(manifest.get("failed", []))} intra {a.intra} no_spin {a.no_spin} no_arena {a.no_arena} torch_threads {torch.get_num_threads()}', flush=True)
        print(f'mem before {dd.mem_snapshot()}', flush=True)
        log = {'run_id': a.run_id, 'size': a.size, 'width': width * 16, 'height': height * 16,
               'config': {'intra': a.intra, 'no_spin': a.no_spin, 'no_arena': a.no_arena,
                          'torch_threads': torch.get_num_threads(), 'group': a.group,
                          'verify_attention': a.verify_attention, 'load_threads': a.load_threads},
               'items': [], 'worker_runs': []}
        if entries:
            initial = load_initial(out, a.run_id, height, width) if a.strength is not None else None
            gen = rn.load_prepost()
            _rope_cache = {}
            def tables_for(L):
                if L not in _rope_cache:
                    _rope_cache[L] = rope_tables(gen, L, height, width)
                return _rope_cache[L]

            @lru_cache(maxsize=1)
            def constants_for(length):
                sin, cos = tables_for(length)
                return LAYER.consts_for(sin, cos, length)

            reuse_layout = None
            if a.reuse_ffn:
                from dit_reuse import ReusedFFN, reuse_plan
                reuse_layout = reuse_plan(a.size, dd.mem_snapshot().get('avail_mb') or 0)
                if reuse_layout is None:
                    print('Insufficient free memory for FFN reuse, using grouped workers', flush=True)
            if reuse_layout is not None:
                sigmas, times = fast_schedule(a.strength)
                timesteps = times.tolist()
            else:
                sch0 = make_scheduler()
                start = set_strength(sch0, a.strength)
                timesteps = sch0.timesteps[start:].tolist()
                sigmas = sch0.sigmas[start:]
            log['strength'] = a.strength
            log['sigmas'] = sigmas.tolist()
            print(f"scheduler timesteps {timesteps} sigmas {log['sigmas']}", flush=True)
            layers = list(range(42))
            sessions, sess_s = None, 0.0
            avail_now = dd.mem_snapshot().get('avail_mb') or 0
            reuse = None
            if reuse_layout is not None:
                largest, need_mb = reuse_layout
                layout = f'42 FFNs and up to {largest} attention sessions'
            else:
                largest, per_pair_mb, need_mb = dd.group_plan(a.size, a.group, avail_now)
                layout = f'largest_group_pairs {largest} per_pair {per_pair_mb}MB'
            groups = [layers[i:i + largest] for i in range(0, len(layers), largest)]
            grouped = len(groups) > 1
            print(f'memory check: {layout} need {need_mb:.0f}MB avail {avail_now:.0f}MB', flush=True)
            if avail_now < need_mb:
                raise SystemExit(f'メモリ不足: 空き {avail_now:.0f}MB < 見込み {need_mb:.0f}MB ({layout})')
            if reuse_layout is not None:
                reuse = ReusedFFN(a)
                log['reuse'] = reuse.stats
                print('FFN sessions ready', reuse.stats, flush=True)
            if not grouped:
                sessions, each, sess_s, fail_at = dd.create_sessions(layers, a, resident=True)
                if sessions is None:
                    if a.group == 'all':
                        raise SystemExit(f'all sessions failed at layer {fail_at}')
                    if a._reexec:
                        raise SystemExit(f'all sessions failed at layer {fail_at} (reexec済み)')
                    import subprocess
                    cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--items', a.items, '--out', a.out,
                           '--intra', str(a.intra), '--group', 'g2', '--size', str(a.size), '--run-id', a.run_id,
                           '--load-threads', str(a.load_threads), '--_reexec',
                           '--width', str(width * 16), '--height', str(height * 16)]
                    if a.strength is not None: cmd += ['--strength', str(a.strength)]
                    if a.no_spin: cmd.append('--no-spin')
                    if a.no_arena: cmd.append('--no-arena')
                    if a.verify_attention: cmd.append('--verify-attention')
                    if a.torch_threads: cmd += ['--torch-threads', str(a.torch_threads)]
                    print(f'all sessions failed at layer {fail_at}, reexec grouped: {cmd}', flush=True)
                    rc = subprocess.run(cmd).returncode
                    if rc != 0:
                        raise SystemExit(f'grouped reexec failed exit {rc}')
                    # reexec 側が dit_log と cpu json を書いたので引き継ぐ
                    sub_cpu = out / f'dit_cpu_{a.run_id}.json'
                    if sub_cpu.exists():
                        worker_cpu_total = float(json.loads(sub_cpu.read_text(encoding='utf-8')).get('worker_cpu_s', 0.0))
                    return
            if sessions is not None:
                print(f'sessions all created {sess_s:.2f}s mem {dd.mem_snapshot()}', flush=True)
            log.update({'session_s': sess_s, 'timesteps': timesteps,
                        'config': {**log['config'], 'load_threads': a.load_threads if grouped else 1, 'grouped': grouped,
                                   'reuse_ffn': reuse is not None, 'groups': [len(g) for g in groups]}})
            lat_dir = out / 'latents'; lat_dir.mkdir(parents=True, exist_ok=True)
            run_dir = out / '.run' / a.run_id / 'worker'
            run_dir.mkdir(parents=True, exist_ok=True)
            states = {}
            for e in entries:
                from safetensors import safe_open
                with safe_open(e['cache_file'], framework='pt') as f:
                    embeds = f.get_tensor('last_hidden_state')[None]
                g = torch.Generator('cpu').manual_seed(int(e['seed']))
                lat = torch.randn((1, 128, height, width), generator=g, dtype=torch.float32)
                sch = None if reuse is not None else make_scheduler()
                if initial is not None and reuse is not None:
                    lat = sigmas[0] * lat + (1.0 - sigmas[0]) * initial
                elif initial is not None:
                    first = set_strength(sch, a.strength)
                    lat = sch.scale_noise(initial, sch.timesteps[first:first + 1], lat)
                states[f"{e['id']}_s{e['seed']}"] = {'entry': e, 'embeds': embeds, 'lat': lat, 'sch': sch, 'wall': 0.0}
            t_dit0 = time.perf_counter()
            for step_idx, ts in enumerate(timesteps):
                xs, modss, heads = {}, {}, {}
                for e in entries:
                    st = states[f"{e['id']}_s{e['seed']}"]
                    x0_t, mod_t, head_t, _rope = rn.preprocess_np(gen, st['lat'], ts, st['embeds'], height=height, width=width)
                    xs[f"{e['id']}_s{e['seed']}"] = x0_t.numpy().astype(np.float32, copy=False)
                    modss[f"{e['id']}_s{e['seed']}"] = rn.mods_of(mod_t.numpy().astype(np.float32))
                    heads[f"{e['id']}_s{e['seed']}"] = head_t
                if not grouped or reuse is not None:
                    for grp in groups:
                        batch = reuse.group(grp) if reuse is not None else nullcontext(sessions)
                        with batch as active:
                            for key, st in states.items():
                                t0 = time.perf_counter()
                                cur = xs[key]
                                constants = constants_for(int(st['entry']['tokens']))
                                for l in grp:
                                    cur, _, _ = RUN_LAYER(active, l, cur, modss[key], constants)
                                    if reuse is not None:
                                        reuse.sample()
                                xs[key] = cur
                                st['wall'] += time.perf_counter() - t0
                        if reuse is not None:
                            print(f"reuse step {step_idx} L{grp[0]}-{grp[-1]} free {dd.mem_snapshot()['avail_mb']:.0f}", flush=True)
                    curs = xs
                else:
                    curs = dict(xs)
                    import subprocess
                    for grp in groups:
                        win = run_dir / f'in_{a.run_id}_s{step_idx}_L{grp[0]}-{grp[-1]}.npz'
                        wout = run_dir / f'out_{a.run_id}_s{step_idx}_L{grp[0]}-{grp[-1]}.npz'
                        done = Path(str(wout) + '.done.json')
                        for p in (wout, done):
                            p.unlink(missing_ok=True)
                        data = {'n_items': np.array(len(entries))}
                        for i, e in enumerate(entries):
                            sin_i, cos_i = tables_for(int(e['tokens']))
                            data[f'L{i}'] = np.array(int(e['tokens']))
                            data[f'sin{i}'] = np.ascontiguousarray(sin_i, np.float32)
                            data[f'cos{i}'] = np.ascontiguousarray(cos_i, np.float32)
                        for i, e in enumerate(entries):
                            data[f'cur{i}'] = curs[f"{e['id']}_s{e['seed']}"]
                            for nm, arr in modss[f"{e['id']}_s{e['seed']}"].items():
                                data[f'mod{i}_{nm}'] = arr
                        tmp_in = Path(str(win) + '.tmp.npz')
                        np.savez(tmp_in, **data)
                        os.replace(tmp_in, win)
                        cmd = [sys.executable, '-u', str(Path(__file__).resolve().parent / 'stage_dit_worker.py'),
                               '--in', str(win), '--out', str(wout), '--layers', f'{grp[0]}-{grp[-1]}',
                               '--intra', str(a.intra), '--size', str(a.size), '--run-id', a.run_id,
                               '--load-threads', str(a.load_threads)]
                        if a.no_spin: cmd.append('--no-spin')
                        if a.no_arena: cmd.append('--no-arena')
                        if a.verify_attention: cmd.append('--verify-attention')
                        t_w = time.perf_counter()
                        rc = subprocess.run(cmd).returncode
                        w_wall = time.perf_counter() - t_w
                        w_cpu = 0.0; w_create = None; w_items = []
                        if rc == 0:
                            try:
                                dj = json.loads(done.read_text(encoding='utf-8'))
                                if (dj.get('run_id') != a.run_id or dj.get('layers') != f'{grp[0]}-{grp[-1]}'
                                        or dj.get('size') != a.size):
                                    raise ValueError('Wrong run, layer group or frame in completion marker')
                                w_cpu = float(dj.get('cpu_s', 0.0))
                                w_create = dj.get('create_s')
                                w_items = [float(t) for t in dj.get('items_s', [])]
                                if hashlib.sha256(wout.read_bytes()).hexdigest() != dj.get('sha256'):
                                    rc = -1
                                    print('worker output hash mismatch', flush=True)
                            except Exception as ex:
                                print(f'worker done marker unreadable: {ex}', flush=True)
                                rc = -1
                        worker_cpu_total += w_cpu
                        log['worker_runs'].append({'step': step_idx, 'layers': f'{grp[0]}-{grp[-1]}',
                                                   'exit_code': rc, 'wall_s': round(w_wall, 2), 'cpu_s': round(w_cpu, 2),
                                                   'create_s': w_create, 'items_s': w_items})
                        for i, e in enumerate(entries):
                            if i < len(w_items):
                                states[f"{e['id']}_s{e['seed']}"]['wall'] += w_items[i]
                        print(f'worker step {step_idx} layers {grp[0]}-{grp[-1]} exit {rc} out_exists {wout.exists()}', flush=True)
                        if rc != 0 or not wout.exists():
                            raise RuntimeError(f'worker failed step {step_idx} layers {grp[0]}-{grp[-1]} exit {rc}')
                        z = np.load(wout)
                        for i, e in enumerate(entries):
                            curs[f"{e['id']}_s{e['seed']}"] = z[f'cur{i}'].astype(np.float32, copy=False)
                        z.close()
                        if a.size == 1024:
                            win.unlink(missing_ok=True); wout.unlink(missing_ok=True)
                for key, st in states.items():
                    t0 = time.perf_counter()
                    vel_t = rn.postprocess_np(gen, torch.from_numpy(curs[key]), heads[key], height=height, width=width)
                    if reuse is not None:
                        # All samples share the fp32 Euler interval, including an optional partial first step.
                        st['lat'] = st['lat'] + (sigmas[step_idx + 1] - sigmas[step_idx]) * vel_t
                    else:
                        st['lat'] = st['sch'].step(vel_t, torch.tensor(ts), st['lat'], return_dict=False)[0].float()
                    st['wall'] += time.perf_counter() - t0
                    print(f"dit {key} step {step_idx} done", flush=True)
            log['dit_wall_s'] = round(time.perf_counter() - t_dit0, 2)
            for e in entries:
                st = states[f"{e['id']}_s{e['seed']}"]
                final = st['lat'].numpy().astype(np.float32)
                name = f"{e['id']}_s{e['seed']}"
                expected = (1, 128, height, width)
                if final.shape != expected or final.dtype != np.float32 or not bool(np.isfinite(final).all()):
                    raise SystemExit(f'潜在の検査に失敗: {name} shape={final.shape} dtype={final.dtype} finite={bool(np.isfinite(final).all()) if final.size else False}')
                tmp_lat = lat_dir / f'{name}.tmp.npz'
                np.savez(tmp_lat, final_latents=final)
                os.replace(tmp_lat, lat_dir / f'{name}.npz')
                L_i = int(e['tokens']); nchunk_i = LAYER.plan(IMGTOK + L_i)[0]
                log['items'].append({'id': e['id'], 'seed': e['seed'], 'tokens': L_i, 't_chunks': int(nchunk_i),
                                     'finite': True, 'steps': len(timesteps), 'wall_steps_s': round(st['wall'], 2),
                                     'latents': str(lat_dir / f'{name}.npz')})
                if len(timesteps) == 4:
                    log['items'][-1]['wall_4steps_s'] = round(st['wall'], 2)
                print(f'dit saved {name} finite True', flush=True)
            if reuse is not None:
                log['session_s'] = round(reuse.stats['create_s'], 3)
            if sessions is not None:
                rn.release_sessions(sessions)
            log['mem_final'] = dd.mem_snapshot()
        wall = time.perf_counter() - t_start; cpu = (cpu_seconds() - c_start) + worker_cpu_total
        # cpu は自プロセス (user+system) と worker が書いた CPU 時間の合計。worker_cpu_s は内訳。
        log['wall_s'] = round(wall, 2); log['cpu_s'] = round(cpu, 2); log['worker_cpu_s'] = round(worker_cpu_total, 2)
        tmp_log = out / 'dit_log.json.tmp'
        tmp_log.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding='utf-8')
        os.replace(tmp_log, out / 'dit_log.json')
        (out / f'dit_cpu_{a.run_id}.json').write_text(json.dumps({'stage': 'dit', 'run_id': a.run_id, 'cpu_s': round(cpu, 2), 'worker_cpu_s': round(worker_cpu_total, 2), 'wall_s': round(wall, 2)}), encoding='utf-8')
        print(f'dit done wall {wall:.2f}s cpu {cpu:.2f}s worker_cpu {worker_cpu_total:.2f}s', flush=True)
    except BaseException:
        try:
            wall = time.perf_counter() - t_start; cpu = cpu_seconds() - c_start
            (Path(a.out) / f'dit_cpu_{a.run_id}.json').write_text(json.dumps({'stage': 'dit', 'run_id': a.run_id, 'cpu_s': round(cpu, 2), 'worker_cpu_s': round(worker_cpu_total, 2), 'wall_s': round(wall, 2), 'failed': True}), encoding='utf-8')
        except Exception:
            pass
        raise

if __name__ == '__main__':
    main()
