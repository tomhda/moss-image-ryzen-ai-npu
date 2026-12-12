"""Encode one source image in the CPU text environment before denoising."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image, ImageOps

import npu_config as cfg
from image_latents import pack_latent
from resolution import latent_grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--image', required=True, type=Path)
    ap.add_argument('--size', type=int, required=True)
    ap.add_argument('--width', type=int, required=True)
    ap.add_argument('--height', type=int, required=True)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--run-id', required=True)
    a = ap.parse_args()
    t0 = time.perf_counter()
    cpu = time.process_time()
    h, w = latent_grid(a.size, a.width, a.height)
    torch.set_num_threads(a.threads)
    try:
        with Image.open(a.image) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        ap.error(f'Cannot read source image {a.image}: {exc}')
    original = image.size
    if original != (a.width, a.height):
        print(f'Fitting {original} to {(a.width, a.height)} with a centered crop', flush=True)
        image = ImageOps.fit(image, (a.width, a.height), method=Image.Resampling.LANCZOS)
    from diffusers import AutoencoderKLFlux2
    from diffusers.image_processor import VaeImageProcessor
    with torch.inference_mode():
        vae = AutoencoderKLFlux2.from_pretrained(cfg.moss() / 'vae', torch_dtype=torch.float32).eval()
        pixels = VaeImageProcessor(vae_scale_factor=16).preprocess(image, height=a.height, width=a.width)
        initial = pack_latent(vae.encode(pixels).latent_dist.mode(), vae)
    if tuple(initial.shape) != (1, 128, h, w) or not torch.isfinite(initial).all():
        raise RuntimeError('Invalid encoded image latent')
    directory = a.out / '.run' / a.run_id
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / 'initial.tmp.npz'
    np.savez(tmp, run_id=a.run_id, latent=initial.numpy())
    os.replace(tmp, directory / 'initial.npz')
    report = dict(stage='encode', run_id=a.run_id, source_size=original, width=a.width, height=a.height,
                  cpu_s=round(time.process_time() - cpu, 2), wall_s=round(time.perf_counter() - t0, 2))
    (a.out / f'encode_cpu_{a.run_id}.json').write_text(json.dumps(report), encoding='utf-8')
    print(f"Encoded initial image in {report['wall_s']:.2f}s", flush=True)


if __name__ == '__main__':
    main()
