"""MOSS uses 2x2 packed and batch-normalized FLUX.2 VAE latents."""
from __future__ import annotations

import numpy as np
import torch


def pack_latent(z, vae):
    b, c, h, w = z.shape
    if c != 32 or h % 2 or w % 2:
        raise ValueError(f'Unexpected VAE latent: {tuple(z.shape)}')
    packed = z.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
    packed = packed.reshape(b, c * 4, h // 2, w // 2)
    mean = vae.bn.running_mean.to(z).view(1, -1, 1, 1)
    std = (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().to(z).view(1, -1, 1, 1)
    return (packed - mean) / std


def unpack_latent(z, vae):
    mean = vae.bn.running_mean.to(z).view(1, -1, 1, 1)
    std = (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().to(z).view(1, -1, 1, 1)
    z = z * std + mean
    b, c, h, w = z.shape
    return z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)


def load_initial(out, run_id, height, width):
    with np.load(out / '.run' / run_id / 'initial.npz', allow_pickle=False) as f:
        if str(f['run_id']) != run_id:
            raise ValueError('Input latent belongs to another run')
        lat = f['latent']
    if lat.shape != (1, 128, height, width) or lat.dtype != np.float32 or not np.isfinite(lat).all():
        raise ValueError('Invalid input latent')
    return torch.from_numpy(lat)


def set_strength(scheduler, strength):
    """Keep the upstream scheduler at its selected start for the default runtime."""
    idx = _start_at(scheduler.sigmas, scheduler.timesteps, strength, scheduler.config.num_train_timesteps)
    if strength is not None:
        scheduler.set_begin_index(idx)
    return idx


def fast_schedule(strength):
    """The pinned four-step MOSS model uses training grid points 1000, 910, 717 and 24."""
    # Recreate the original fp32 grid. Dividing the rounded timestep by 1000
    # would give a different float at 910 and 24.
    grid = torch.linspace(1.0, 0.001, 1000, dtype=torch.float32)
    sigmas = torch.cat((grid[[0, 90, 283, 976]], torch.zeros(1, dtype=torch.float32)))
    timesteps = sigmas[:-1] * 1000
    start = _start_at(sigmas, timesteps, strength, 1000)
    return sigmas[start:], timesteps[start:]


def _start_at(sigmas, timesteps, strength, total):
    """Start at the requested flow noise level, retaining each lower MOSS step."""
    if strength is None:
        return 0
    if not 0 < strength <= 1 or np.float32(strength) == 0:
        raise ValueError('Strength must be greater than 0 and at most 1')
    # Pick the interval [next sigma, current sigma] containing the start.
    sigma = float(np.float32(strength))
    for level in sigmas[:-1].tolist():
        if abs(level - sigma) <= 1e-7:
            sigma = level
            break
    idx = int((sigmas[:-1] >= sigma).sum()) - 1
    if idx < 0:
        raise ValueError('Strength is outside the schedule')
    sigmas[idx] = sigma
    timesteps[idx] = sigma * total
    return idx
