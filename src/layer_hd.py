"""DD attention frame for up to 4096 image positions and 256 text positions."""
from __future__ import annotations
from dit_layer import frame_constants, plan, run_layer

M, IMG, TEXT_FRAME = 4352, 4096, 256


def consts_for(rope_sin, rope_cos, text_len: int):
    return frame_constants(rope_sin, rope_cos, text_len, IMG, TEXT_FRAME)


def run_layer_hd(sessions, layer, cur, mods, consts, want_x2=False):
    return run_layer(sessions, layer, cur, mods, consts, want_x2, M)
