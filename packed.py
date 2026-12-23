"""Share each packed weight tile across a small group of decode rows."""

import torch
import triton
import triton.language as tl
from packed_ops import _weights
from packed_ops import linear as original

from trits import expand2, weight2


@triton.jit
def _group(
    X,
    Q,
    Scale,
    Gain,
    Ref,
    Y,
    K: tl.constexpr,
    M: tl.constexpr,
    QUAD: tl.constexpr,
    TWO: tl.constexpr,
    B: tl.constexpr,
    A: tl.constexpr,
):
    row = tl.program_id(0)
    batch = tl.program_id(1) * B + tl.arange(0, B)
    acc = tl.full((B, A), 0.0, tl.float32)
    for tile in tl.range(K // A):
        col = tile * A + tl.arange(0, A)
        if TWO:
            w = weight2(Q, Scale, Gain, Ref, row, col, K)
        else:
            w = _weights(Q, Scale, Gain, Ref, row, col, K, QUAD)
        x = tl.load(X + batch[:, None] * K + col[None, :])
        acc += x.to(tl.float32) * w[None, :]
    tl.store(Y + batch * M + row, tl.sum(acc, axis=1))


def grouped(x, q, s, g, r):
    k = x.shape[-1]
    n = x.numel() // k
    m = s.size(0)
    two = g is not None and q.numel() == m * k // 4
    if two and n > 32:
        w = x.new_empty((m, k))
        expand2[(m * k // 512,)](q, s, g, r, w, k)
        return torch.nn.functional.linear(x, w)
    if not two and (n == 1 or n > 32 or k % 512 or q.dtype == torch.int8):
        return original(x, q, s, g, r)
    b = min(n & -n, 8)
    y = x.new_empty((*x.shape[:-1], m))
    _group[(m, n // b)](
        x.contiguous(),
        q,
        s,
        s if g is None else g,
        s if r is None else r,
        y,
        k,
        m,
        g is None,
        two,
        b,
        512,
        num_warps=4,
    )
    return y
