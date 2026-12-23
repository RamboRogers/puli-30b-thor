"""Repack one layer at a time on CPU before transferring it to Thor's GPU."""

import ctypes
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import torch
from safetensors.torch import load


@cache
def _build_repack():
    with tempfile.TemporaryDirectory() as tmp:
        library = Path(tmp) / "repack.so"
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-fopenmp",
                "-shared",
                "-fPIC",
                Path(__file__).with_name("repack.c"),
                "-o",
                library,
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(library))
    lib.repack.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.repack.restype = None
    lib.repack_mma_ternary.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2
    lib.repack_mma_ternary.restype = None
    lib.repack_mma_q4.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2
    lib.repack_mma_q4.restype = None
    return lib


def make_reader():
    """Legacy linear 2-bit repacker for Triton --two-bit benchmarks."""
    repack = _build_repack().repack

    def read(path, device="cpu"):
        tensors = load(path.read_bytes())
        for key in list(tensors):
            if key.endswith(".g"):
                base = key[:-1]
                src = tensors[base + "q"]
                n = tensors[key].numel() * 16
                if (
                    src.dtype != torch.uint8
                    or src.numel() != (4 * n + 4) // 5
                    or not src.is_contiguous()
                ):
                    raise ValueError(f"Invalid packed weights in {path}: {base}")
                dst = torch.empty(n, dtype=torch.uint8)
                repack(src.data_ptr(), dst.data_ptr(), n)
                tensors[base + "q"] = dst
        return {k: v.to(device) for k, v in tensors.items()}

    return read


def _repack_dict_mma(tensors, lib):
    """Repack ternary and 4-bit matrices inside a tensor dict into SM110a MMA tiles."""
    done = set()
    for key in list(tensors):
        if key.endswith(".g"):
            base = key[:-1]
            done.add(base)
            q = tensors[base + "q"].contiguous()
            s = tensors[base + "s"].contiguous()
            g = tensors[base + "g"].contiguous()
            m, k_blocks = s.shape
            k = k_blocks * 128
            if (
                q.dtype != torch.uint8
                or s.dtype != torch.uint8
                or g.dtype != torch.uint8
                or m % 16
                or k % 512
                or q.numel() != (m * k + 4) // 5
                or g.shape != (m, k // 64)
            ):
                raise ValueError(f"Invalid ternary layout for MMA repack: {base}")
            q_mma = torch.empty((m // 16, k // 128, 32, 16), dtype=torch.uint8)
            meta = torch.empty((m // 16, k // 128, 8, 8), dtype=torch.uint8)
            lib.repack_mma_ternary(
                q.data_ptr(),
                s.data_ptr(),
                g.data_ptr(),
                q_mma.data_ptr(),
                meta.data_ptr(),
                m,
                k,
            )
            tensors[base + "q"] = q_mma
            tensors[base + "s"] = meta
            del tensors[base + "g"]
    for key in list(tensors):
        if (
            key.endswith(".q")
            and key[:-1] not in done
            and (key[:-1] + "s") in tensors
            and "embed_tokens" not in key
            and tensors[key].dtype == torch.uint8
        ):
            base = key[:-1]
            q = tensors[base + "q"].contiguous()
            s = tensors[base + "s"].contiguous()
            m, k_half = q.shape
            k = k_half * 2
            if s.dtype != torch.float16 or m % 16 or k % 512 or s.shape != (m, k // 64):
                raise ValueError(f"Invalid 4-bit layout for MMA repack: {base}")
            q4_mma = torch.empty((m // 16, k // 64, 32, 16), dtype=torch.uint8)
            s4_mma = torch.empty((m // 16, k // 64, 8, 2), dtype=torch.float16)
            lib.repack_mma_q4(
                q.data_ptr(),
                s.data_ptr(),
                q4_mma.data_ptr(),
                s4_mma.data_ptr(),
                m,
                k,
            )
            tensors[base + "q"] = q4_mma
            tensors[base + "s"] = s4_mma


def install_mma_loader(chat_mod, unpack_mod):
    """Hook chat/unpack layer loading to repack weights directly to SM110a MMA tiles."""
    lib = _build_repack()
    here = unpack_mod.here

    def load_file_mma(path, device="cpu"):
        tensors = load(Path(path).read_bytes())
        # head.st has lm_head.weight (.q, .s, .d) ready for immediate 4-bit MMA repack.
        # embedding.st is 3-bit and skipped by _repack_dict_mma.
        if Path(path).name == "head.st":
            _repack_dict_mma(tensors, lib)
        return {k: v.to(device) for k, v in tensors.items()}

    def layer_mma(i, scales, dev):
        tensors = load((here / f"layer-{i:02}.st").read_bytes())
        prefix = f"{i}."
        for k, v in scales.items():
            if k.startswith(prefix):
                tensors[k.split(".", 1)[1]] = v
        _repack_dict_mma(tensors, lib)
        return {k: v.to(dev) for k, v in tensors.items()}

    chat_mod.load_file = unpack_mod.load_file = load_file_mma
    chat_mod.layer = unpack_mod.layer = layer_mma
