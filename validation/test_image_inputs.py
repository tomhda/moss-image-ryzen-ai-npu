"""CPU tests for rectangular inputs, VAE packing and partial denoising."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import layer_hd
import layer_var
from image_latents import fast_schedule, load_initial, pack_latent, set_strength, unpack_latent
from resolution import latent_grid
from prepost import _RoPE


class ResolutionTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(latent_grid(512), (32, 32))
        self.assertEqual(latent_grid(1024), (64, 64))
        self.assertEqual(latent_grid(512, 640, 384), (24, 40))
        self.assertEqual(latent_grid(1024, 768, 1280), (80, 48))
        for w, h in [(640, 512), (640, None), (0, 32), (-16, 64), (32, 17)]:
            with self.assertRaises(ValueError):
                latent_grid(512, w, h)

    def test_frame_split_and_mask(self):
        rope = _RoPE(128, 10000.0)
        for frame in (layer_var, layer_hd):
            for rows in (frame.IMG // 2, frame.IMG - 8, frame.IMG):
                for n in (1, 41, frame.M - frame.IMG):
                    pos = rope(rows // 8, 8, n, torch.device('cpu')).numpy()[0]
                    sin, cos = np.split(pos, 2, axis=1)
                    feed = frame.consts_for(sin, cos, n)
                    mark = feed['mark'][0, :, 0]
                    np.testing.assert_array_equal(mark, np.arange(frame.M) < rows + n)
                    for key, reference, pad in [('sin', sin, 0), ('cos', cos, 1)]:
                        first, last = feed[f'rope_{key}_image'], feed[f'rope_{key}_text']
                        self.assertEqual(first.shape, (frame.IMG, 64))
                        self.assertEqual(last.shape, (frame.M - frame.IMG, 64))
                        actual = np.concatenate([first, last])
                        np.testing.assert_array_equal(actual[:rows+n], reference)
                        self.assertTrue(np.all(actual[rows+n:] == pad))

    def test_bad_positions(self):
        for n, text in [(1, 1), (1026, 1), (1025, 193)]:
            values = np.zeros((n, 64), np.float32)
            with self.assertRaises(ValueError):
                layer_var.consts_for(values, values, text)


class ImageConditioningTests(unittest.TestCase):
    def test_pack_matches_vae_order(self):
        vae = SimpleNamespace(bn=SimpleNamespace(running_mean=torch.linspace(-1, 1, 128),
                                                  running_var=torch.linspace(.5, 2, 128)),
                              config=SimpleNamespace(batch_norm_eps=1e-5))
        z = torch.randn((1, 32, 6, 10), generator=torch.Generator().manual_seed(12))
        packed = pack_latent(z, vae)
        expected = torch.nn.functional.pixel_unshuffle(z, 2)
        expected = (expected - vae.bn.running_mean[None, :, None, None]) / (
            vae.bn.running_var + vae.config.batch_norm_eps).sqrt()[None, :, None, None]
        torch.testing.assert_close(packed, expected)
        torch.testing.assert_close(unpack_latent(packed, vae), z)

    def test_strength(self):
        from diffusers import FlowMatchEulerDiscreteScheduler
        for strength, first in [(1, 0), (.95, 0), (.8, 1), (.717, 2), (.6, 2), (.01, 3)]:
            sch = FlowMatchEulerDiscreteScheduler()
            sch.set_timesteps(sigmas=[1., .91, .717, .024])
            idx = set_strength(sch, strength)
            self.assertEqual(first, idx)
            self.assertEqual(sch.begin_index, idx)
            self.assertAlmostEqual(float(sch.sigmas[idx]), strength, places=6)
            source = torch.ones((1, 128, 4, 8))
            noise = torch.zeros_like(source)
            sample = sch.scale_noise(source, sch.timesteps[idx:idx+1], noise)
            torch.testing.assert_close(sample, source * (1 - strength))
            for ts in sch.timesteps[idx:]:
                sample = sch.step(noise - source, ts, sample).prev_sample
            torch.testing.assert_close(sample, source)
        for v in (0, -.2, 1.1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                set_strength(sch, v)

    def test_fast_schedule_matches_moss_euler(self):
        from diffusers import FlowMatchEulerDiscreteScheduler

        # Reference sigmas produced by MOSSImageScheduler().set_timesteps(4).
        full = [1., 0.9099999666213989, 0.7170000076293945, 0.024000002071261406]
        rng = torch.Generator().manual_seed(31)
        for strength in (None, 1., .96, .91, .90, .717, .57, .024, .01, .34567885):
            ref = FlowMatchEulerDiscreteScheduler()
            ref.set_timesteps(sigmas=full)
            begin = set_strength(ref, strength)
            sigmas, times = fast_schedule(strength)
            self.assertTrue(torch.equal(sigmas, ref.sigmas[begin:]))
            self.assertTrue(torch.equal(times, ref.timesteps[begin:]))
            x = torch.randn((1, 128, 5, 7), generator=rng)
            y = x.clone()
            if strength is not None:
                source = torch.randn(x.shape, generator=rng)
                x = sigmas[0] * x + (1.0 - sigmas[0]) * source
                y = ref.scale_noise(source, times[:1], y)
                self.assertTrue(torch.equal(x, y))
            for i, ts in enumerate(times):
                velocity = torch.randn(x.shape, generator=rng)
                x = x + (sigmas[i + 1] - sigmas[i]) * velocity
                y = ref.step(velocity, ts, y).prev_sample
                self.assertTrue(torch.equal(x, y))
        for strength in (0, -.25, 2, float('nan')):
            with self.assertRaises(ValueError):
                fast_schedule(strength)

    def test_reject_stale_or_bad_latent(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            root = base / '.run' / 'fresh'
            root.mkdir(parents=True)
            z = np.zeros((1, 128, 4, 8), np.float32)
            for run_id, arr in [('stale', z), ('fresh', z.astype(np.float64)),
                                ('fresh', z[:, :, :1]), ('fresh', z + np.nan)]:
                np.savez(root / 'initial.npz', run_id=run_id, latent=arr)
                with self.assertRaises(ValueError):
                    load_initial(base, 'fresh', 4, 8)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
