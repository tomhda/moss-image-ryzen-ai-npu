"""Shared attention and feed-forward passes for the fixed NPU frames.

The input to each feed-forward session is always 256 rows. Keep the original
discarded rows, including their fillers, even on the final partial tile.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from dit_runtime import run_timed

CHUNK = 256
_BAD = set(range(0, 8)) | set(range(160, 168))
_REAL = [r for r in range(CHUNK) if r not in _BAD]


def frame_constants(sin, cos, text_len, capacity, text_capacity):
    """Place real image and text rows contiguously, then pad the unused suffix.

    The compiled graph concatenates the two RoPE inputs at a fixed split.
    Text positions may start in the first input on a smaller rectangular grid.
    """
    total = capacity + text_capacity
    if not 1 <= text_len <= text_capacity:
        raise ValueError(f'Invalid prompt length: {text_len}')
    if sin.ndim != 2 or sin.shape[1] != 64 or cos.shape != sin.shape:
        raise ValueError('Expected matching [rows, 64] RoPE tables')
    rows = len(sin)
    if not 1 <= rows - text_len <= capacity:
        raise ValueError(f'Invalid image token count: {rows - text_len}')
    mark = np.zeros((1, total, 3072), np.float32)
    mark[:, :rows] = 1
    result = {'mark': mark}
    for name, values, pad in [('cos', cos, 1), ('sin', sin, 0)]:
        table = np.full((total, 64), pad, np.float32)
        table[:rows] = values
        result[f'rope_{name}_image'] = table[:capacity]
        result[f'rope_{name}_text'] = table[capacity:]
    return result


@lru_cache(maxsize=32)
def plan(rows: int):
    """Map a tile to source rows, then map its two valid spans back to the output."""
    nchunk = -(-rows // len(_REAL))
    slot = np.array([c * CHUNK + r for c in range(nchunk) for r in _REAL])[:rows]
    pos = np.full(nchunk * CHUNK, -1, np.int64); pos[slot] = np.arange(rows)
    src = np.empty(nchunk * CHUNK, np.int64); last = 0
    for p in range(nchunk * CHUNK):
        if pos[p] >= 0:
            last = pos[p]
        src[p] = pos[p] if pos[p] >= 0 else min(last + (1 if p % CHUNK < 8 else 0), rows - 1)
    spans = []
    for c in range(nchunk):
        sp = []
        for lo, hi in ((8, 160), (168, CHUNK)):
            o0 = int(pos[c * CHUNK + lo])
            if o0 < 0:
                continue
            n = min(hi - lo, rows - o0)
            sp.append((lo, lo + n, o0))
        spans.append(sp)
    # All source rows, including padding, are valid. Check before using the
    # unbuffered take mode so an indexing bug cannot silently change a row.
    if src.min() < 0 or src.max() >= rows:
        raise ValueError(f'Invalid feed-forward mapping for {rows} rows')
    src.flags.writeable = False
    return nchunk, src, spans


_bufs = {}


def _buf(name, shape, dtype):
    b = _bufs.get(name)
    if b is None or b.shape != shape or b.dtype != dtype:
        b = _bufs[name] = np.empty(shape, dtype)
    return b


def run_layer(sessions, layer, cur, mods, consts, want_x2, frame_rows):
    """Run one attention call, gathering the two FFN inputs one tile at a time."""
    sa, st = sessions[f'{layer}:A'], sessions[f'{layer}:T']
    if cur.ndim != 3 or cur.shape[0] != 1 or not 2 <= cur.shape[1] <= frame_rows:
        raise ValueError(f'Invalid input for a {frame_rows}-row frame: {cur.shape}')
    rows, channels = cur.shape[1:]
    mark = consts.get('mark')
    if mark is not None and (mark[0, rows - 1, 0] != 1 or (rows < frame_rows and mark[0, rows, 0] != 0)):
        raise ValueError('Attention mask and hidden-state lengths disagree')
    xa = _buf('xa', (1, frame_rows, channels), cur.dtype)
    xa[:, :rows] = cur
    xa[:, rows:] = 0.0
    fa = {'x': xa, 'shift_a': mods['shift_a'], 'scale_a': mods['scale_a'], **consts}
    inputs = {i.name for i in sa.get_inputs()}
    oa, elapsed = run_timed(sa, ['att'], {k: v for k, v in fa.items() if k in inputs})
    att = oa['att']
    if att.shape != xa.shape or att.dtype != cur.dtype:
        raise ValueError(f'Unexpected attention output: {att.shape} {att.dtype}')

    nchunk, src, spans = plan(rows)
    shape = (1, CHUNK, channels)
    x_tile = _buf('x', shape, cur.dtype)
    a_tile = _buf('att', shape, cur.dtype)
    feeds = {'x': x_tile, 'att': a_tile, 'gate_a': mods['gate_a'],
             'shift_f': mods['shift_f'], 'scale_f': mods['scale_f'], 'gate_f': mods['gate_f']}
    result = np.empty_like(cur)
    x2 = np.empty_like(cur) if want_x2 else None
    names = ['out', 'x2'] if want_x2 else ['out']
    for indices, valid in zip(src.reshape(nchunk, CHUNK), spans, strict=True):
        # The default mode of np.take buffers the entire result even with out=.
        # These two buffers can be reused as soon as the synchronous run returns.
        np.take(cur[0], indices, axis=0, out=x_tile[0], mode='clip')
        np.take(att[0], indices, axis=0, out=a_tile[0], mode='clip')
        oc, dt = run_timed(st, names, feeds)
        elapsed += dt
        for lo, hi, offset in valid:
            dest = slice(offset, offset + hi - lo)
            result[:, dest] = oc['out'][:, lo:hi]
            if want_x2:
                x2[:, dest] = oc['x2'][:, lo:hi]
    return result, x2, elapsed
