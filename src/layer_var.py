"""DD attention frame for up to 1024 image positions and 192 text positions."""
from __future__ import annotations
from dit_layer import frame_constants, plan, run_layer

M, IMG, TEXT_MAX = 1216, 1024, 192


def consts_for(rope_sin, rope_cos, text_len: int):
    return frame_constants(rope_sin, rope_cos, text_len, IMG, TEXT_MAX)


def run_layer_var(sessions, layer, cur, mods, consts, want_x2=False):
    return run_layer(sessions, layer, cur, mods, consts, want_x2, M)
