"""CPU-only tests for legacy linear 2-bit repack and SM110a MMA tile repackers."""

import ctypes
import subprocess
import tempfile
from pathlib import Path


def _compile():
    tmp = tempfile.TemporaryDirectory()
    so = Path(tmp.name) / "repack.so"
    subprocess.run(
        [
            "cc",
            "-O2",
            "-shared",
            "-fPIC",
            Path(__file__).with_name("repack.c"),
            "-o",
            so,
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.repack.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.repack.restype = None
    lib.repack_mma_ternary.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2
    lib.repack_mma_ternary.restype = None
    lib.repack_mma_q4.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2
    lib.repack_mma_q4.restype = None
    return tmp, lib


def test_repack():
    tmp, lib = _compile()
    try:
        src = bytes(range(243)) * 5
        for n in [1, 2, 3, 4, 5, 1500, 1501, 1502, 1503, 1504]:
            out = ctypes.create_string_buffer(n)
            lib.repack(src[: (4 * n + 4) // 5], out, n)
            for j in range(4 * n):
                assert (out.raw[j // 4] >> (2 * (j % 4))) & 3 == src[j // 5] // (
                    3 ** (j % 5)
                ) % 3

        # Verify SM110a ternary MMA bit packing for M=32, K=512 (non-multiple-of-5 K!)
        M, K = 32, 512
        trits = [(r * 13 + c * 7) % 3 for r in range(M) for c in range(K)]
        q_bytes = bytearray((M * K + 4) // 5)
        for i in range(0, M * K, 5):
            v = 0
            p = 1
            for j in range(5):
                if i + j < M * K:
                    v += trits[i + j] * p
                p *= 3
            q_bytes[i // 5] = v
        s_bytes = bytes((r * 7 + tk * 11) & 255 for r in range(M) for tk in range(K // 128))
        g_bytes = bytes((r * 5 + j * 3) & 255 for r in range(M) for j in range(K // 64))
        dst_q = (ctypes.c_uint32 * ((M // 16) * (K // 128) * 128))()
        dst_m = (ctypes.c_uint32 * ((M // 16) * (K // 128) * 16))()
        lib.repack_mma_ternary(
            bytes(q_bytes), s_bytes, g_bytes, ctypes.byref(dst_q), ctypes.byref(dst_m), M, K
        )
        num_kt = K // 128
        for tm in range(M // 16):
            for tk in range(num_kt):
                base_q = (tm * num_kt + tk) * 128
                base_m = (tm * num_kt + tk) * 16
                for gID in range(8):
                    r0, r1 = tm * 16 + gID, tm * 16 + gID + 8
                    m0, m1 = dst_m[base_m + gID * 2], dst_m[base_m + gID * 2 + 1]
                    assert (m0 >> 16) == s_bytes[r0 * num_kt + tk]
                    assert (m1 >> 16) == s_bytes[r1 * num_kt + tk]
                    assert (m0 & 0xFFFF) == (g_bytes[r0 * (K // 64) + tk * 2] | (g_bytes[r0 * (K // 64) + tk * 2 + 1] << 8))
                    assert (m1 & 0xFFFF) == (g_bytes[r1 * (K // 64) + tk * 2] | (g_bytes[r1 * (K // 64) + tk * 2 + 1] << 8))
                    for tID in range(4):
                        lane = gID * 4 + tID
                        for s in range(8):
                            w = dst_q[base_q + lane * 4 + (s >> 1)] >> (8 if (s & 1) else 0)
                            c0 = tk * 128 + s * 16 + 2 * tID
                            c2 = c0 + 8
                            assert ((w >> 0) & 3) == trits[r0 * K + c0]
                            assert ((w >> 16) & 3) == trits[r0 * K + c0 + 1]
                            assert ((w >> 2) & 3) == trits[r1 * K + c0]
                            assert ((w >> 18) & 3) == trits[r1 * K + c0 + 1]
                            assert ((w >> 4) & 3) == trits[r0 * K + c2]
                            assert ((w >> 20) & 3) == trits[r0 * K + c2 + 1]
                            assert ((w >> 6) & 3) == trits[r1 * K + c2]
                            assert ((w >> 22) & 3) == trits[r1 * K + c2 + 1]

        # Verify SM110a 4-bit MMA bit packing for M=32, K=512
        nibs = [(r * 11 + c * 5) & 15 for r in range(M) for c in range(K)]
        q4_bytes = bytes(nibs[2 * i] | (nibs[2 * i + 1] << 4) for i in range(M * K // 2))
        s4_vals = (ctypes.c_uint16 * (M * (K // 64)))(*((i * 17) & 0xFFFF for i in range(M * (K // 64))))
        dst_q4 = (ctypes.c_uint32 * ((M // 16) * (K // 64) * 128))()
        dst_s4 = (ctypes.c_uint16 * ((M // 16) * (K // 64) * 16))()
        lib.repack_mma_q4(q4_bytes, ctypes.byref(s4_vals), ctypes.byref(dst_q4), ctypes.byref(dst_s4), M, K)
        num_kt4 = K // 64
        for tm in range(M // 16):
            for tk in range(num_kt4):
                base_q = (tm * num_kt4 + tk) * 128
                base_s = (tm * num_kt4 + tk) * 16
                for gID in range(8):
                    r0, r1 = tm * 16 + gID, tm * 16 + gID + 8
                    assert dst_s4[base_s + gID * 2] == s4_vals[r0 * num_kt4 + tk]
                    assert dst_s4[base_s + gID * 2 + 1] == s4_vals[r1 * num_kt4 + tk]
                    for tID in range(4):
                        lane = gID * 4 + tID
                        for s in range(4):
                            w = dst_q4[base_q + lane * 4 + s]
                            c0 = tk * 64 + s * 16 + 2 * tID
                            c2 = c0 + 8
                            assert ((w >> 0) & 15) == nibs[r0 * K + c0]
                            assert ((w >> 16) & 15) == nibs[r0 * K + c0 + 1]
                            assert ((w >> 4) & 15) == nibs[r1 * K + c0]
                            assert ((w >> 20) & 15) == nibs[r1 * K + c0 + 1]
                            assert ((w >> 8) & 15) == nibs[r0 * K + c2]
                            assert ((w >> 24) & 15) == nibs[r0 * K + c2 + 1]
                            assert ((w >> 12) & 15) == nibs[r1 * K + c2]
                            assert ((w >> 28) & 15) == nibs[r1 * K + c2 + 1]
    finally:
        tmp.cleanup()


if __name__ == "__main__":
    test_repack()
    print("all repack tests passed")
