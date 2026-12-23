"""Transcode base-3 digits once so inner loops only need shifts and masks."""

import triton
import triton.language as tl


@triton.jit
def weight2(Q, Scale, Gain, Ref, row, col, K: tl.constexpr):
    i = row * K + col
    byte = tl.load(Q + i // 4).to(tl.int32)
    sign = ((byte >> ((i % 4) * 2)) & 3) - 1
    gain = (tl.load(Gain + i // 64).to(tl.int32) >> ((i // 16 % 4) * 2)) & 3
    amp = tl.where(
        gain == 0, 0.62, tl.where(gain == 1, 0.86, tl.where(gain == 2, 1.12, 1.48))
    )
    code = tl.load(Scale + i // 128).to(tl.float32)
    scale = tl.exp2((code - 128.0) / 24.0) * tl.load(Ref + row).to(tl.float32)
    return sign.to(tl.float32) * amp * scale


@triton.jit
def expand2(Q, Scale, Gain, Ref, W, K: tl.constexpr):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    tl.store(W + i, weight2(Q, Scale, Gain, Ref, i // K, i % K, K))
