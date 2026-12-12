"""Pixel dimensions and the fixed attention frame are independent."""
from __future__ import annotations


def latent_grid(size, width=None, height=None):
    if size not in (512, 1024):
        raise ValueError('Expected a 512 or 1024 attention frame')
    if width is None and height is None:
        width = height = size
    if not all(isinstance(x, int) and x > 0 and x % 16 == 0 for x in (width, height)):
        raise ValueError('Width and height must both be positive multiples of 16')
    if width * height > size * size:
        raise ValueError(f'The requested image exceeds the {size} frame')
    return height // 16, width // 16
