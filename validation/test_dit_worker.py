"""CPU-only checks for the DiT worker. Run with python validation/test_dit_worker.py."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
import dit_runtime as dd
from dit_reuse import ReusedFFN, reuse_plan
import layer_hd
import layer_var


class WorkerTests(unittest.TestCase):
    def test_import_without_torch(self):
        subprocess.run(
            [sys.executable, '-B', '-c',
             "import sys, stage_dit_worker, doctor_probe\n"
             "if 'torch' in sys.modules: raise SystemExit('unexpected PyTorch import')"],
            cwd=SRC, check=True,
        )

    def test_every_supported_length(self):
        # A 256-row tile has two discarded spans. Include the last partial tile
        # and test the exact filler indices used for the discarded rows.
        for frame in (layer_var, layer_hd):
            for rows in range(frame.IMG + 1, frame.M + 1):
                count, src, spans = frame.plan(rows)
                self.assertEqual(count, (rows + 239) // 240)
                expected = np.arange(count * 240).reshape(count, 240)
                head = np.maximum(expected[:, :1], 1).repeat(8, axis=1)
                middle = expected[:, 151:152].repeat(8, axis=1)
                padded = np.concatenate([head, expected[:, :152], middle, expected[:, 152:]], axis=1)
                np.testing.assert_array_equal(src, np.minimum(padded.ravel(), rows - 1))
                dest = 0
                for indices, valid in zip(src.reshape(count, 256), spans, strict=True):
                    for lo, hi, offset in valid:
                        self.assertEqual(offset, dest)
                        self.assertTrue((8 <= lo < hi <= 160) or (168 <= lo < hi <= 256))
                        self.assertEqual(indices[lo], dest)
                        dest += hi - lo
                self.assertEqual(dest, rows)

    def test_tile_buffers_match_whole_frame(self):
        for frame, run in ((layer_var, layer_var.run_layer_var), (layer_hd, layer_hd.run_layer_hd)):
            for length in (1, 24, frame.M - frame.IMG, 1):
                rows = frame.IMG + length
                x = np.arange(rows * 4, dtype=np.float32).reshape(1, rows, 4)
                _, src, _ = frame.plan(rows)
                x_full = np.take(x, src, axis=1)
                a_full = np.take(-x, src, axis=1)
                pos = 0

                def attention(names, feeds):
                    self.assertEqual(names, ['att'])
                    self.assertEqual(set(feeds), {'x'})
                    np.testing.assert_array_equal(feeds['x'][:, :rows], x)
                    self.assertFalse(feeds['x'][:, rows:].any())
                    return [-feeds['x']]

                def ffn(names, feeds):
                    nonlocal pos
                    self.assertEqual(names, ['out', 'x2'])
                    np.testing.assert_array_equal(feeds['x'], x_full[:, pos:pos + 256])
                    np.testing.assert_array_equal(feeds['att'], a_full[:, pos:pos + 256])
                    pos += 256
                    return [feeds['att'], feeds['x']]

                sessions = {
                    '0:A': SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name='x')], run=attention),
                    '0:T': SimpleNamespace(run=ffn),
                }
                mods = dict.fromkeys(dd.BLOCK_MODS)
                out, x2, _ = run(sessions, 0, x, mods, {}, want_x2=True)
                self.assertEqual(pos, src.size)
                np.testing.assert_array_equal(out, -x)
                np.testing.assert_array_equal(x2, x)

    def test_optional_attention_check(self):
        a = np.array([0.0, 1.0], np.float32)
        b = np.array([-0.0, 1.0], np.float32)
        c = np.array([0.0, 2.0], np.float32)
        for values, expected in [([a, a.copy()], a), ([a, b, b.copy()], b), ([a, b, a.copy()], a)]:
            raw = Mock()
            raw.run.side_effect = [[v] for v in values]
            checked = dd.CheckedAttention(raw, 7)
            self.assertIs(checked.get_inputs(), raw.get_inputs.return_value)
            result, = checked.run(['att'], {})
            self.assertEqual(result.tobytes(), expected.tobytes())
            self.assertEqual(raw.run.call_count, len(values))
        raw = Mock()
        raw.run.side_effect = [[a], [b], [c]]
        with self.assertRaisesRegex(RuntimeError, 'layer 7'):
            dd.CheckedAttention(raw, 7).run(['att'], {})

    def test_only_attention_gets_the_optional_check(self):
        for size in (512, 1024):
            for verify in (False, True):
                opts = SimpleNamespace(intra=2, no_spin=False, no_arena=False,
                                       size=size, verify_attention=verify)
                with patch.object(dd.cfg, 'parts_root', return_value=Path('parts')), \
                        patch.object(dd, 'dd_session_dir', side_effect=[object(), object()]), \
                        patch.object(dd, 'mem_snapshot', return_value={'avail_mb': 8192}):
                    sessions, _, _, _ = dd.create_sessions([1], opts)
                    self.assertEqual(isinstance(sessions['1:A'], dd.CheckedAttention), verify)
                    self.assertNotIsInstance(sessions['1:T'], dd.CheckedAttention)

    def test_auto_group_includes_the_memory_reserve(self):
        for free in (14999, 15000, 15723):
            self.assertEqual(dd.group_plan(512, 'auto', free), (21, 350, 8374))
        self.assertEqual(dd.group_plan(512, 'auto', 15724), (42, 350, 15724))
        self.assertEqual(dd.group_plan(512, 'all', 15000), (42, 350, 15724))
        self.assertEqual(dd.group_plan(512, 'g2', 18000), (21, 350, 8374))
        self.assertEqual(dd.group_plan(512, 'g3', 18000), (14, 350, 5924))
        self.assertEqual(dd.group_plan(1024, 'auto', 18000), (14, 750, 11524))

    def test_parallel_load_order_and_memory_floor(self):
        opts = SimpleNamespace(size=1024, load_threads=4, verify_attention=False)
        paths = []
        def open_one(folder, model, options):
            paths.append(folder)
            return (folder, model)

        with patch.object(dd.cfg, 'parts_root', return_value=Path('parts')), \
                patch.object(dd, 'custom_op', return_value=Path('plugin.dll')), \
                patch('ort_dd.Runtime') as native, \
                patch.object(dd, 'mem_snapshot', return_value={'avail_mb': 9000}) as mem:
            native.return_value.open.side_effect = open_one
            sessions, _, _, failed = dd.create_sessions(range(4), opts)
            self.assertIsNone(failed)
            self.assertEqual(list(sessions), [f'{i}:{kind}' for i in range(4) for kind in 'AT'])
            self.assertEqual(len(paths), 8)
            for i in range(4):
                self.assertEqual(sessions[f'{i}:A'][0], dd.cfg.attn1024_dir(i))
                self.assertEqual(sessions[f'{i}:T'][0], dd.cfg.ffn_dir(i))
            paths.clear()
            mem.side_effect = [{'avail_mb': 9000}] * 2 + [{'avail_mb': 1024}] * 4
            sessions, _, _, failed = dd.create_sessions(range(14), opts)
            self.assertIsNone(sessions)
            self.assertEqual(failed, 1)
            self.assertEqual(len(paths), 6)

    def test_parallel_exception_stops_future_loads(self):
        opts = SimpleNamespace(size=512, load_threads=2, verify_attention=False)
        with patch.object(dd.cfg, 'parts_root', return_value=Path('parts')), \
                patch.object(dd, 'custom_op', return_value=Path('plugin.dll')), \
                patch('ort_dd.Runtime') as native, \
                patch.object(dd, 'mem_snapshot', return_value={'avail_mb': 9000}):
            native.return_value.open.side_effect = [object(), object(), ValueError('bad part'), object()]
            with self.assertRaisesRegex(ValueError, 'bad part'):
                dd.create_sessions(range(21), opts)
            self.assertLessEqual(native.return_value.open.call_count, 4)

    def test_reuse_memory_boundaries(self):
        self.assertIsNone(reuse_plan(512, 10599))
        self.assertEqual(reuse_plan(512, 10600), (7, 10600))
        self.assertEqual(reuse_plan(1024, 14600), (4, 11000))

    def test_reuse_session_lifetimes(self):
        import weakref

        class Session:
            pass

        for size, threads in [(512, 1), (1024, 4)]:
            opts = SimpleNamespace(size=size, load_threads=threads, verify_attention=True)
            with patch.object(dd.cfg, 'parts_root', return_value=Path('parts')), \
                    patch.object(dd, 'custom_op', return_value=Path('plugin.dll')), \
                    patch('ort_dd.Runtime') as native, \
                    patch.object(dd, 'mem_snapshot', return_value={'avail_mb': 12000}):
                native.return_value.open.side_effect = lambda *args: Session()
                cache = ReusedFFN(opts)
                saved = {k: v for k, v in cache.sessions.items() if k.endswith(':T')}
                self.assertEqual(len(saved), 42)
                width, _ = reuse_plan(size, 12000)
                for step in range(4):
                    for lo in range(0, 42, width):
                        indices = list(range(lo, min(lo + width, 42)))
                        with cache.group(indices) as active:
                            self.assertEqual(len(active), 42 + len(indices))
                            for layer in indices:
                                tag = f'{layer}:A'
                                self.assertIsInstance(active[tag], dd.CheckedAttention)
                                self.assertIs(active[f'{layer}:T'], saved[f'{layer}:T'])
                            refs = [weakref.ref(active[f'{layer}:A'].session) for layer in indices]
                        self.assertEqual(cache.sessions, saved)
                        self.assertTrue(all(ref() is None for ref in refs))
                self.assertEqual(cache.stats['ffn_sessions'], 42)
                self.assertEqual(cache.stats['attention_sessions'], 168)
                self.assertEqual(native.return_value.open.call_count, 210)

    def test_reuse_stops_on_low_memory_and_releases_attention_on_error(self):
        opts = SimpleNamespace(size=512, load_threads=1, verify_attention=False)
        with patch.object(dd.cfg, 'parts_root', return_value=Path('parts')), \
                patch.object(dd, 'custom_op', return_value=Path('plugin.dll')), \
                patch('ort_dd.Runtime') as native, \
                patch.object(dd, 'mem_snapshot', return_value={'avail_mb': 12000}) as mem:
            cache = ReusedFFN(opts)
            with self.assertRaisesRegex(RuntimeError, 'inference'):
                with cache.group([0, 1]):
                    raise RuntimeError('inference failed')
            self.assertEqual(len(cache.sessions), 42)
            self.assertTrue(all(k.endswith(':T') for k in cache.sessions))
            calls = native.return_value.open.call_count
            mem.return_value = {'avail_mb': 2559}
            with self.assertRaisesRegex(RuntimeError, '2.5 GiB'):
                with cache.group([2, 3]):
                    self.fail('should not run')
            self.assertEqual(native.return_value.open.call_count, calls)

    def test_npu_decoder_session_options(self):
        from stage_vae_npu import make_session

        mock = Mock()
        mock.get_ep_devices.return_value = [SimpleNamespace(ep_name=dd.EP_NAME)]
        with patch.dict(sys.modules, {'onnxruntime': mock}), \
                patch.object(dd, 'register_dd'), \
                patch.object(dd, 'custom_op', return_value=Path('plugin.dll')), \
                patch.object(dd.cfg, 'genai_sd', return_value=Path('sdk')), \
                patch.object(dd.cfg, 'klein_vae_dd', return_value=Path('klein')), \
                patch.dict('os.environ', {}):
            make_session(3)
        opt = mock.SessionOptions.return_value
        self.assertEqual((opt.intra_op_num_threads, opt.inter_op_num_threads), (3, 1))
        opt.add_provider_for_devices.assert_called_once_with(mock.get_ep_devices.return_value, {
            'dd_cache': 'klein/cache', 'onnx_custom_ops_const_key': '', 'compile_fusion_rt': '0'})
        opt.add_provider.assert_called_once_with('CPUExecutionProvider', {})
        mock.InferenceSession.assert_called_once_with(str(Path('klein/replaced.onnx')), sess_options=opt)

    def test_low_memory_stops_session_creation(self):
        opts = SimpleNamespace(intra=2, no_spin=False, no_arena=False, size=1024)
        with patch.object(dd.cfg, 'parts_root', return_value=Path('parts')), \
                patch.object(dd, 'dd_session_dir') as create, \
                patch.object(dd, 'mem_snapshot', return_value={'avail_mb': 1024}):
            sessions, _, _, failed = dd.create_sessions([3, 4], opts)
            self.assertIsNone(sessions)
            self.assertEqual(failed, 3)
            self.assertEqual(create.call_count, 1)


if __name__ == '__main__':
    unittest.main()
