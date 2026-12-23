"""SM110a Blackwell Tensor Core projections for Loyal Puli 30B."""

import ctypes
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import torch
import torch.nn.functional as F
from codec import rot


@cache
def build():
    with tempfile.TemporaryDirectory() as tmp:
        lib_path = Path(tmp) / "project.so"
        subprocess.run(
            [
                "nvcc",
                "-arch=sm_110a",
                "-O3",
                "--shared",
                "-Xcompiler=-fPIC",
                Path(__file__).with_suffix(".cu"),
                "-o",
                lib_path,
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(lib_path))
    lib.launch_ternary_matrix.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.launch_ternary_matrix.restype = ctypes.c_int
    lib.launch_q4_matrix.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.launch_q4_matrix.restype = ctypes.c_int
    lib.launch_wht_dense.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    lib.launch_wht_dense.restype = ctypes.c_int
    lib.launch_expand_ternary.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    lib.launch_expand_ternary.restype = ctypes.c_int
    lib.launch_expand_q4.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    lib.launch_expand_q4.restype = ctypes.c_int
    return lib


# Reusable scratch buffer for X_pack: max K=19968, NB_TILES=2 -> (19968/16)*2*32*8 = 638,976 bytes.
_XPACK_BUF = None
_XPACK_PTR = 0


def _ensure_xpack(device):
    global _XPACK_BUF, _XPACK_PTR
    if _XPACK_BUF is None or _XPACK_BUF.device != device:
        _XPACK_BUF = torch.empty(655360, dtype=torch.uint8, device=device)
        _XPACK_PTR = _XPACK_BUF.data_ptr()
    return _XPACK_PTR


class FastRMSNorm(torch.nn.Module):
    """Fused F.rms_norm replacement for Python-looped MuseGlimmerRMSNorm."""

    def __init__(self, orig):
        super().__init__()
        self.eps = orig.eps
        self.weight = orig.weight if orig.with_scale else None

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class FastMatrix(torch.nn.Module):
    """Drop-in replacement for chat.Matrix using SM110a fused WHT-512 + Tensor Core MMA."""

    # Set True to run exact expanded BF16 reference (for parity verification).
    reference_mode = False

    def __init__(self, orig):
        super().__init__()
        self.d = orig.d.contiguous()
        self.q = orig.q.contiguous()
        self.s = orig.s.contiguous()
        self.r = orig.r.contiguous() if orig.r is not None else None
        self.k = self.d.numel()
        self._lib = build()
        if self.q.dtype == torch.int8:
            # Protected INT8 v_proj (only 18 tiny 256x6656 matrices = ~61 MB total):
            # pre-fuse (q * s) with WHT-512 and d into BF16 for a single 6 us cuBLAS GEMM.
            self.kind = "bf16"
            w = (self.q.float().reshape(-1, 64) * self.s.float().reshape(-1, 1)).view_as(self.q)
            w = (rot(w) * self.d.float()).bfloat16().contiguous()
            self.m = w.size(0)
            self.w = w
            self.q = self.s = self.d = None
        elif self.r is not None:
            self.kind = "ternary"
            self.m = self.r.numel()
            self._d_ptr = self.d.data_ptr()
            self._q_ptr = self.q.data_ptr()
            self._s_ptr = self.s.data_ptr()
            self._r_ptr = self.r.data_ptr()
            self._xpack_ptr = _ensure_xpack(self.q.device)
            self._launch = self._lib.launch_ternary_matrix
        else:
            self.kind = "q4"
            self.m = self.q.size(0) * 16
            self._d_ptr = self.d.data_ptr()
            self._q_ptr = self.q.data_ptr()
            self._s_ptr = self.s.data_ptr()
            self._xpack_ptr = _ensure_xpack(self.q.device)
            self._launch = self._lib.launch_q4_matrix

    def forward(self, x):
        if self.kind == "bf16":
            return F.linear(x, self.w)
        if not x.is_contiguous():
            x = x.contiguous()
        k = self.k
        m = self.m
        n = x.numel() // k

        if FastMatrix.reference_mode or n > 32:
            stream = torch.cuda.current_stream(x.device).cuda_stream
            if FastMatrix.reference_mode:
                z = rot(x.float() * self.d.float()).to(x.dtype)
            else:
                z = torch.empty_like(x)
                st = self._lib.launch_wht_dense(x.data_ptr(), self._d_ptr, z.data_ptr(), n, k, stream)
                if st:
                    raise RuntimeError(f"wht_dense failed with CUDA error {st}")
            w = x.new_empty((m, k))
            if self.kind == "ternary":
                st = self._lib.launch_expand_ternary(
                    self._q_ptr, self._s_ptr, self._r_ptr, w.data_ptr(), m, k, stream
                )
            else:
                st = self._lib.launch_expand_q4(self._q_ptr, self._s_ptr, w.data_ptr(), m, k, stream)
            if st:
                raise RuntimeError(f"expand failed with CUDA error {st}")
            return F.linear(z, w)

        y = x.new_empty((*x.shape[:-1], m))
        stream = torch.cuda.current_stream().cuda_stream
        if self.kind == "ternary":
            st = self._launch(
                x.data_ptr(),
                self._d_ptr,
                self._q_ptr,
                self._s_ptr,
                self._r_ptr,
                self._xpack_ptr,
                y.data_ptr(),
                n,
                m,
                k,
                stream,
            )
        else:
            st = self._launch(
                x.data_ptr(),
                self._d_ptr,
                self._q_ptr,
                self._s_ptr,
                self._xpack_ptr,
                y.data_ptr(),
                n,
                m,
                k,
                stream,
            )
        if st:
            raise RuntimeError(f"SM110a {self.kind} MMA launch failed with CUDA error {st}")
        return y


def install_fast_matrices(model, head, chat_mod):
    """Replace chat.Matrix and MuseGlimmerRMSNorm modules with fused SM110a ops."""
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerRMSNorm

    if isinstance(model.norm, MuseGlimmerRMSNorm):
        model.norm = FastRMSNorm(model.norm)
    for layer in model.layers:
        for name, mod in list(layer.named_modules()):
            if isinstance(mod, chat_mod.Matrix):
                layer.set_submodule(name, FastMatrix(mod))
            elif isinstance(mod, MuseGlimmerRMSNorm):
                layer.set_submodule(name, FastRMSNorm(mod))
    return FastMatrix(head)
