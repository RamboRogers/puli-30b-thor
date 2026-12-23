"""SM110a Blackwell Tensor Core projections & fused norms for Loyal Puli 30B."""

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
                "-gencode=arch=compute_110a,code=sm_110a",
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
    lib.launch_rms_norm.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_float] * 2 + [ctypes.c_void_p]
    lib.launch_rms_norm.restype = ctypes.c_int
    lib.launch_wht_to_nvfp4.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.launch_wht_to_nvfp4.restype = ctypes.c_int
    lib.launch_silu_mul_wht_to_nvfp4.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.launch_silu_mul_wht_to_nvfp4.restype = ctypes.c_int
    lib.launch_wht_dense.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    lib.launch_wht_dense.restype = ctypes.c_int
    lib.launch_expand_ternary_nvfp4.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.launch_expand_ternary_nvfp4.restype = ctypes.c_int
    lib.launch_expand_ternary_fp8.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.launch_expand_ternary_fp8.restype = ctypes.c_int
    lib.launch_expand_ternary.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    lib.launch_expand_ternary.restype = ctypes.c_int
    lib.launch_expand_q4.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    lib.launch_expand_q4.restype = ctypes.c_int
    return lib


# Reusable scratch buffers (lazily allocated, zero per-layer allocator churn):
_XPACK_BUF = None
_XPACK_PTR = 0
_PREFILL_SCRATCH = {}
_OPS = None

# Fixed per-tensor activation global scale for fused WHT-512 -> NVFP4:
# With x_gs = 8.0, FP8 E4M3 * FP4 E2M1 covers per-16 block max from ~0.002 to 336.0 with zero amax pass.
_NVFP4_XGS = 8.0


def _get_ops():
    global _OPS
    if _OPS is None:
        import vllm._custom_ops as ops

        _OPS = ops
    return _OPS


def _ensure_xpack(device):
    global _XPACK_BUF, _XPACK_PTR
    if _XPACK_BUF is None or _XPACK_BUF.device != device:
        _XPACK_BUF = torch.empty(1310720, dtype=torch.uint8, device=device)
        _XPACK_PTR = _XPACK_BUF.data_ptr()
    return _XPACK_PTR


def _get_scratch(key, numel, dtype, device):
    buf = _PREFILL_SCRATCH.get(key)
    if buf is None or buf.device != device or buf.dtype != dtype or buf.numel() < numel:
        buf = torch.empty(numel, dtype=dtype, device=device)
        _PREFILL_SCRATCH[key] = buf
    return buf[:numel]


class FastRMSNorm(torch.nn.Module):
    """Vectorized 128-bit SM110a RMSNorm (13x faster than PyTorch F.rms_norm on D=6656)."""

    def __init__(self, orig):
        super().__init__()
        self.eps = float(orig.eps)
        self.weight = orig.weight.contiguous() if orig.with_scale else None
        self._w_ptr = self.weight.data_ptr() if self.weight is not None else 0
        self._lib = build()

    def forward(self, x, extra_scale=1.0):
        if not x.is_contiguous():
            x = x.contiguous()
        d = x.shape[-1]
        if d % 8 == 0 and x.dtype == torch.bfloat16:
            n = x.numel() // d
            y = torch.empty_like(x)
            st = self._lib.launch_rms_norm(
                x.data_ptr(),
                self._w_ptr,
                y.data_ptr(),
                n,
                d,
                self.eps,
                float(extra_scale),
                torch.cuda.current_stream().cuda_stream,
            )
            if st:
                raise RuntimeError(f"launch_rms_norm failed with CUDA error {st}")
            return y
        y = F.rms_norm(x, (d,), self.weight, self.eps)
        return y * extra_scale if extra_scale != 1.0 else y


class FastMatrix(torch.nn.Module):
    """Drop-in replacement for chat.Matrix using SM110a fused WHT-512 + Tensor Core MMA.

    - N <= 128 (decode, DFlash verify, short prompts): zero-expansion fused 2-bit/4-bit -> BF16 MMA.
    - N > 128 (long prefill): fused WHT-512->NVFP4 + coalesced ternary->NVFP4 + cutlass_scaled_fp4_mm.
    """

    reference_mode = False
    prefill_prec = "fp4"  # "fp4", "fp8", or "bf16"

    def __init__(self, orig):
        super().__init__()
        self.d = orig.d.contiguous()
        self.q = orig.q.contiguous()
        self.s = orig.s.contiguous()
        self.r = orig.r.contiguous() if orig.r is not None else None
        self.k = self.d.numel()
        self._lib = build()
        if self.q.dtype == torch.int8:
            # Protected INT8 v_proj (18 tiny 256x6656 matrices = ~61 MB total):
            # pre-fuse (q * s) with WHT-512 and d into BF16 for a single cuBLAS GEMM.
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
            meta_bytes = self.s.view(-1, 4)
            max_s = int(meta_bytes[:, 2].amax().item())
            max_r = float(self.r.abs().amax().float().item())
            max_amp = max(1.48 * (2.0 ** ((max_s - 128) / 24.0)) * max_r, 1e-6)
            self._nvfp4_wgs = 2688.0 / max_amp
            self._nvfp4_alpha = torch.tensor(
                [1.0 / (_NVFP4_XGS * self._nvfp4_wgs)], device=self.q.device, dtype=torch.float32
            )
            self._fp8_wscale = 448.0 / max_amp
            self._fp8_inv_wscale = torch.tensor(
                [1.0 / self._fp8_wscale], device=self.q.device, dtype=torch.float32
            )
        else:
            self.kind = "q4"
            self.m = self.q.size(0) * 16
            self._d_ptr = self.d.data_ptr()
            self._q_ptr = self.q.data_ptr()
            self._s_ptr = self.s.data_ptr()
            self._xpack_ptr = _ensure_xpack(self.q.device)
            self._launch = self._lib.launch_q4_matrix

    def _nvfp4_gemm_from_quant_x(self, x_fp4, x_s, orig_shape, device, stream):
        ops = _get_ops()
        m, k = self.m, self.k
        w_fp4 = _get_scratch("w_fp4", m * (k // 2), torch.uint8, device).view(m, k // 2)
        w_s = _get_scratch("w_fp4s", m * (k // 16), torch.float8_e4m3fn, device).view(m, k // 16)
        st = self._lib.launch_expand_ternary_nvfp4(
            self._q_ptr,
            self._s_ptr,
            self._r_ptr,
            w_fp4.data_ptr(),
            w_s.data_ptr(),
            self._nvfp4_wgs / 6.0,
            m,
            k,
            stream,
        )
        if st:
            raise RuntimeError(f"expand_ternary_nvfp4 failed with CUDA error {st}")
        y = ops.cutlass_scaled_fp4_mm(x_fp4, w_fp4, x_s, w_s, self._nvfp4_alpha, torch.bfloat16)
        return y.view(*orig_shape, m)

    def forward_silu_mul(self, gate, up):
        """Fused silu(gate) * up + WHT-512 -> NVFP4 + GEMM for mlp.down_proj on long prefill."""
        n = gate.numel() // self.k
        if (
            not FastMatrix.reference_mode
            and self.kind == "ternary"
            and FastMatrix.prefill_prec == "fp4"
            and n > 128
            and (self.m % 128 == 0)
            and (self.k % 64 == 0)
        ):
            if not gate.is_contiguous():
                gate = gate.contiguous()
            if not up.is_contiguous():
                up = up.contiguous()
            k = self.k
            n_pad = ((n + 127) // 128) * 128
            x_fp4 = _get_scratch("x_fp4", n * (k // 2), torch.uint8, gate.device).view(n, k // 2)
            x_s = _get_scratch("x_fp4s", n_pad * (k // 16), torch.float8_e4m3fn, gate.device).view(n_pad, k // 16)
            stream = torch.cuda.current_stream().cuda_stream
            st = self._lib.launch_silu_mul_wht_to_nvfp4(
                gate.data_ptr(),
                up.data_ptr(),
                self._d_ptr,
                x_fp4.data_ptr(),
                x_s.data_ptr(),
                _NVFP4_XGS,
                n,
                k,
                stream,
            )
            if st:
                raise RuntimeError(f"silu_mul_wht_to_nvfp4 failed with CUDA error {st}")
            return self._nvfp4_gemm_from_quant_x(x_fp4, x_s, gate.shape[:-1], gate.device, stream)
        return self.forward(F.silu(gate) * up)

    def forward(self, x):
        if self.kind == "bf16":
            return F.linear(x, self.w)
        if not x.is_contiguous():
            x = x.contiguous()
        k = self.k
        m = self.m
        n = x.numel() // k
        stream = torch.cuda.current_stream().cuda_stream

        if FastMatrix.reference_mode:
            z = rot(x.float() * self.d.float()).to(x.dtype)
            w = _get_scratch("ref_bf16", m * k, x.dtype, x.device).view(m, k)
            if self.kind == "ternary":
                st = self._lib.launch_expand_ternary(
                    self._q_ptr, self._s_ptr, self._r_ptr, w.data_ptr(), m, k, stream
                )
            else:
                st = self._lib.launch_expand_q4(self._q_ptr, self._s_ptr, w.data_ptr(), m, k, stream)
            if st:
                raise RuntimeError(f"reference expand failed with CUDA error {st}")
            return F.linear(z, w)

        # Decode, DFlash verification, and short prompts (N <= 128):
        # Zero-expansion fused WHT-512 + register-decoded MMA (100% lossless BF16).
        if n <= 128:
            y = x.new_empty((*x.shape[:-1], m))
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

        # Long prefill (N > 128): fused WHT-512 -> NVFP4 (zero DRAM Z, zero amax pass).
        if self.kind == "ternary" and FastMatrix.prefill_prec == "fp4" and (m % 128 == 0) and (k % 64 == 0):
            n_pad = ((n + 127) // 128) * 128
            x_fp4 = _get_scratch("x_fp4", n * (k // 2), torch.uint8, x.device).view(n, k // 2)
            x_s = _get_scratch("x_fp4s", n_pad * (k // 16), torch.float8_e4m3fn, x.device).view(n_pad, k // 16)
            st = self._lib.launch_wht_to_nvfp4(
                x.data_ptr(),
                self._d_ptr,
                x_fp4.data_ptr(),
                x_s.data_ptr(),
                _NVFP4_XGS,
                n,
                k,
                stream,
            )
            if st:
                raise RuntimeError(f"wht_to_nvfp4 failed with CUDA error {st}")
            return self._nvfp4_gemm_from_quant_x(x_fp4, x_s, x.shape[:-1], x.device, stream)

        # FP8 or BF16 prefill fallback:
        z = _get_scratch("wht_z", n * k, x.dtype, x.device).view(n, k)
        st = self._lib.launch_wht_dense(x.data_ptr(), self._d_ptr, z.data_ptr(), n, k, stream)
        if st:
            raise RuntimeError(f"wht_dense failed with CUDA error {st}")

        if self.kind == "ternary" and FastMatrix.prefill_prec == "fp8":
            w_fp8 = _get_scratch("w_fp8", m * k, torch.float8_e4m3fn, x.device).view(m, k)
            st = self._lib.launch_expand_ternary_fp8(
                self._q_ptr,
                self._s_ptr,
                self._r_ptr,
                w_fp8.data_ptr(),
                self._fp8_wscale,
                m,
                k,
                stream,
            )
            if st:
                raise RuntimeError(f"expand_ternary_fp8 failed with CUDA error {st}")
            x_sc = (z.abs().amax().float().clamp(min=1e-12) / 448.0).reshape(1)
            z_fp8 = (z.float() / x_sc).to(torch.float8_e4m3fn)
            y = torch._scaled_mm(
                z_fp8, w_fp8.T, scale_a=x_sc, scale_b=self._fp8_inv_wscale, out_dtype=torch.bfloat16
            )
            return y.view(*x.shape[:-1], m)

        w = _get_scratch("w_bf16", m * k, x.dtype, x.device).view(m, k)
        if self.kind == "ternary":
            st = self._lib.launch_expand_ternary(
                self._q_ptr, self._s_ptr, self._r_ptr, w.data_ptr(), m, k, stream
            )
        else:
            st = self._lib.launch_expand_q4(self._q_ptr, self._s_ptr, w.data_ptr(), m, k, stream)
        if st:
            raise RuntimeError(f"expand failed with CUDA error {st}")
        return F.linear(z, w).view(*x.shape[:-1], m)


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
