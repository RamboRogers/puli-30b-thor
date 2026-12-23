// SM110a Blackwell Tensor Core kernels for Loyal Puli 30B:
//   - Fused (x * d) -> 512-pt Walsh-Hadamard Transform -> MMA-packed X_pack (N <= 32) or dense BF16
//   - Fused 2-bit ternary register decode (LOP3+HFMA2) -> mma.sync.m16n8k16 (decode + short prefill)
//   - Fused 4-bit unsigned register decode (LOP3+SUB)  -> mma.sync.m16n8k16 (lm_head, k/v_proj)
//   - Coalesced GPU MMA-tile expanders to NVFP4 (tcgen05 prefill), FP8, and BF16
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

static __device__ __forceinline__ float fast_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ uint32_t lop3_mask_or(uint32_t a, uint32_t mask, uint32_t or_val) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(mask), "r"(or_val));
    return r;
}

static __device__ __forceinline__ uint32_t fma_bf16x2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

static __device__ __forceinline__ uint32_t sub_bf16x2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

static __device__ __forceinline__ float decode_gain(uint32_t g) {
    return (g & 2u) ? ((g & 1u) ? 1.48f : 1.12f) : ((g & 1u) ? 0.86f : 0.62f);
}

// Map 2-bit trit (0=-1, 1=0, 2=+1) -> 4-bit FP4 E2M1 ({-6.0=0xF, 0.0=0x0, +6.0=0x7}).
// Using +-6.0 utilizes the full E2M1 dynamic range; per-16 block scale = (amp / 6.0) * w_gs.
static __device__ __forceinline__ uint32_t trit_to_e2m1_6(uint32_t t) {
    return (t == 1u) ? 0u : ((t == 2u) ? 7u : 15u);
}

static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Decode 8 trits (4 BF16x2 registers) in 9 instructions using LOP3 + BF16x2 FMA/SUB.
static __device__ __forceinline__ void decode_ternary_step(
    uint32_t w, uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3) {
    a0 = sub_bf16x2(lop3_mask_or(w, 0x00030003u, 0x43004300u), 0x43014301u);
    a1 = fma_bf16x2(0x3E803E80u, lop3_mask_or(w, 0x000C000Cu, 0x43004300u), 0xC204C204u);
    a2 = fma_bf16x2(0x3D803D80u, lop3_mask_or(w, 0x00300030u, 0x43004300u), 0xC110C110u);
    uint32_t w6 = w >> 6;
    a3 = sub_bf16x2(lop3_mask_or(w6, 0x00030003u, 0x43004300u), 0x43014301u);
}

// Decode 8 4-bit unsigned nibbles -> (v - 7.5) in BF16x2 exact:
// 0x4280 = 64.0f (ULP=0.5), 0x428F = 71.5f -> (64.0 + v) - 71.5 = v - 7.5 exact.
static __device__ __forceinline__ void decode_q4_step(
    uint32_t w, uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3) {
    a0 = sub_bf16x2(lop3_mask_or(w << 1, 0x001E001Eu, 0x42804280u), 0x428F428Fu);
    a1 = sub_bf16x2(lop3_mask_or(w >> 3, 0x001E001Eu, 0x42804280u), 0x428F428Fu);
    a2 = sub_bf16x2(lop3_mask_or(w >> 7, 0x001E001Eu, 0x42804280u), 0x428F428Fu);
    a3 = sub_bf16x2(lop3_mask_or(w >> 11, 0x001E001Eu, 0x42804280u), 0x428F428Fu);
}

// =========================================================================
// 1. Fused (x * d) -> 512-point Walsh-Hadamard Transform
//    Variant A: writes MMA-packed X_pack[K/16, NB_TILES, 32] uint2 (NB_TILES = 1, 2, 4)
//    Variant B: writes row-major BF16 Z[N, K] (for long prefill)
// =========================================================================
static __device__ __forceinline__ void wht512_warp(float v[16], int lane) {
    #pragma unroll
    for (int stride = 1; stride <= 8; stride <<= 1) {
        #pragma unroll
        for (int i = 0; i < 16; i += stride * 2) {
            #pragma unroll
            for (int j = 0; j < stride; ++j) {
                float a = v[i + j];
                float b_val = v[i + j + stride];
                v[i + j] = a + b_val;
                v[i + j + stride] = a - b_val;
            }
        }
    }
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        bool neg = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float other = __shfl_xor_sync(0xffffffff, v[i], mask);
            v[i] = neg ? (other - v[i]) : (v[i] + other);
        }
    }
}

template<int NB_TILES>
__global__ void wht512_xpack_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __half* __restrict__ D,
    uint2* __restrict__ X_pack,
    int N, int K) {

    const int lane = threadIdx.x;
    const int c = blockIdx.x;
    const int b = blockIdx.y;

    const int nb = b >> 3;
    const int gID = b & 7;
    const int k16 = c * 32 + lane;
    uint2* out_base = X_pack + ((size_t)k16 * NB_TILES + nb) * 32 + gID * 4;

    if (b >= N) {
        uint2 z = make_uint2(0u, 0u);
        out_base[0] = z; out_base[1] = z; out_base[2] = z; out_base[3] = z;
        return;
    }

    const int base_col = c * 512 + lane * 16;
    const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)b * K + base_col);
    const uint4* dp = reinterpret_cast<const uint4*>(D + base_col);
    uint4 xv0 = xp[0], xv1 = xp[1];
    uint4 dv0 = dp[0], dv1 = dp[1];

    float v[16];
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv0);
    const __half* db = reinterpret_cast<const __half*>(&dv0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(xb[i]) * __half2float(db[i]);
    xb = reinterpret_cast<const __nv_bfloat16*>(&xv1);
    db = reinterpret_cast<const __half*>(&dv1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[8 + i] = __bfloat162float(xb[i]) * __half2float(db[i]);

    wht512_warp(v, lane);

    const float inv_sqrt512 = 0.04419417382415922f;
    __nv_bfloat16 bv[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) bv[i] = __float2bfloat16(v[i] * inv_sqrt512);

    const uint32_t* bp = reinterpret_cast<const uint32_t*>(bv);
    #pragma unroll
    for (int tID = 0; tID < 4; ++tID) {
        out_base[tID] = make_uint2(bp[tID], bp[tID + 4]);
    }
}

__global__ void wht512_dense_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __half* __restrict__ D,
    __nv_bfloat16* __restrict__ Z,
    int N, int K) {

    const int lane = threadIdx.x;
    const int c = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= N) return;

    const int base_col = c * 512 + lane * 16;
    const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)b * K + base_col);
    const uint4* dp = reinterpret_cast<const uint4*>(D + base_col);
    uint4 xv0 = xp[0], xv1 = xp[1];
    uint4 dv0 = dp[0], dv1 = dp[1];

    float v[16];
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv0);
    const __half* db = reinterpret_cast<const __half*>(&dv0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(xb[i]) * __half2float(db[i]);
    xb = reinterpret_cast<const __nv_bfloat16*>(&xv1);
    db = reinterpret_cast<const __half*>(&dv1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[8 + i] = __bfloat162float(xb[i]) * __half2float(db[i]);

    wht512_warp(v, lane);

    const float inv_sqrt512 = 0.04419417382415922f;
    uint4 ov0, ov1;
    __nv_bfloat16* ob0 = reinterpret_cast<__nv_bfloat16*>(&ov0);
    __nv_bfloat16* ob1 = reinterpret_cast<__nv_bfloat16*>(&ov1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob0[i] = __float2bfloat16(v[i] * inv_sqrt512);
        ob1[i] = __float2bfloat16(v[8 + i] * inv_sqrt512);
    }
    uint4* zp = reinterpret_cast<uint4*>(Z + (size_t)b * K + base_col);
    zp[0] = ov0;
    zp[1] = ov1;
}

// =========================================================================
// 1b. Fast Vectorized RMSNorm + Fused WHT-512 -> NVFP4 Quantizer (SM110a)
// =========================================================================

// Vectorized 128-bit RMSNorm (1 CTA of 256 threads per row).
// Replaces PyTorch's slow non-power-of-2 F.rms_norm (612 ms -> ~45 ms at N=2048).
__global__ void fast_rms_norm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W, // may be nullptr when with_scale=false
    __nv_bfloat16* __restrict__ Y,
    int D, float eps, float extra_scale) {

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int nvec = D >> 3; // 8 bf16 per uint4
    const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)row * D);
    uint4* yp = reinterpret_cast<uint4*>(Y + (size_t)row * D);

    float sum_sq = 0.0f;
    for (int i = tid; i < nvec; i += blockDim.x) {
        uint4 v = xp[i];
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float f = __bfloat162float(b[j]);
            sum_sq = fmaf(f, f, sum_sq);
        }
    }

    // Warp reduction
    for (int off = 16; off > 0; off >>= 1)
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);

    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = sum_sq;
    __syncthreads();

    if (tid < 32) {
        float val = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            val += __shfl_down_sync(0xffffffff, val, off);
        if (tid == 0) smem[0] = rsqrtf(val / (float)D + eps) * extra_scale;
    }
    __syncthreads();
    const float inv_rms = smem[0];

    if (W != nullptr) {
        const uint4* wp = reinterpret_cast<const uint4*>(W);
        for (int i = tid; i < nvec; i += blockDim.x) {
            uint4 xv = xp[i];
            uint4 wv = wp[i];
            uint4 ov;
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
            __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                ob[j] = __float2bfloat16(__bfloat162float(xb[j]) * inv_rms * __bfloat162float(wb[j]));
            }
            yp[i] = ov;
        }
    } else {
        for (int i = tid; i < nvec; i += blockDim.x) {
            uint4 xv = xp[i];
            uint4 ov;
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
            __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                ob[j] = __float2bfloat16(__bfloat162float(xb[j]) * inv_rms);
            }
            yp[i] = ov;
        }
    }
}

// Hardware Blackwell sm_110a FP32x2 -> packed FP4 E2M1x2 (1 byte: low nibble = a, high nibble = b).
static __device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2(float a, float b) {
    uint32_t out;
    // PTX cvt.rn.satfinite.e2m1x2.f32 puts first src in high nibble and second in low nibble!
    asm("{\n"
        ".reg .b8 tmp;\n"
        "cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\n"
        "cvt.u32.u8 %0, tmp;\n"
        "}\n"
        : "=r"(out) : "f"(a), "f"(b));
    return (uint8_t)out;
}

static __device__ __forceinline__ void quantize_16_to_nvfp4(
    float v[16], float x_gs,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_scale,
    int b, int c, int lane, int K) {

    const float inv_sqrt512 = 0.04419417382415922f;
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] *= inv_sqrt512;
        amax = fmaxf(amax, fabsf(v[i]));
    }

    __nv_fp8_e4m3 sf = __nv_fp8_e4m3((amax * (1.0f / 6.0f)) * x_gs);
    float sf_q = float(sf);
    float inv_s = (sf_q > 0.0f) ? (x_gs / sf_q) : 0.0f;

    uint8_t packed[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        packed[i] = cvt_f32x2_to_e2m1x2(v[2 * i] * inv_s, v[2 * i + 1] * inv_s);
    }
    uint2 out_v;
    memcpy(&out_v, packed, 8);
    reinterpret_cast<uint2*>(X_fp4 + (size_t)b * (K >> 1) + c * 256)[lane] = out_v;

    const int kb = c * 32 + lane;
    const int num_ct = (K >> 4) >> 2;
    const int rt = b >> 7, rin = b & 127;
    const int ct = kb >> 2, cin = kb & 3;
    X_scale[((size_t)rt * num_ct + ct) * 512 + (rin & 31) * 16 + (rin >> 5) * 4 + cin] =
        *reinterpret_cast<uint8_t*>(&sf);
}

// Fused (x * d) -> WHT-512 -> NVFP4 (X_fp4 + swizzled X_scale). Zero DRAM Z, zero amax pass!
__global__ void wht512_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __half* __restrict__ D,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_scale,
    float x_gs, int N, int K) {

    const int lane = threadIdx.x;
    const int c = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= N) return;

    const int base_col = c * 512 + lane * 16;
    const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)b * K + base_col);
    const uint4* dp = reinterpret_cast<const uint4*>(D + base_col);
    uint4 xv0 = xp[0], xv1 = xp[1];
    uint4 dv0 = dp[0], dv1 = dp[1];

    float v[16];
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv0);
    const __half* db = reinterpret_cast<const __half*>(&dv0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(xb[i]) * __half2float(db[i]);
    xb = reinterpret_cast<const __nv_bfloat16*>(&xv1);
    db = reinterpret_cast<const __half*>(&dv1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[8 + i] = __bfloat162float(xb[i]) * __half2float(db[i]);

    wht512_warp(v, lane);
    quantize_16_to_nvfp4(v, x_gs, X_fp4, X_scale, b, c, lane, K);
}

// Fused (silu(gate) * up * d) -> WHT-512 -> NVFP4 for mlp.down_proj!
// Eliminates separate silu*up (110 ms), wht (44 ms), amax (66 ms), and scaled_fp4_quant (29 ms)!
__global__ void silu_mul_wht512_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ G,
    const __nv_bfloat16* __restrict__ U,
    const __half* __restrict__ D,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_scale,
    float x_gs, int N, int K) {

    const int lane = threadIdx.x;
    const int c = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= N) return;

    const int base_col = c * 512 + lane * 16;
    const uint4* gp = reinterpret_cast<const uint4*>(G + (size_t)b * K + base_col);
    const uint4* up = reinterpret_cast<const uint4*>(U + (size_t)b * K + base_col);
    const uint4* dp = reinterpret_cast<const uint4*>(D + base_col);
    uint4 gv0 = gp[0], gv1 = gp[1];
    uint4 uv0 = up[0], uv1 = up[1];
    uint4 dv0 = dp[0], dv1 = dp[1];

    float v[16];
    const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&gv0);
    const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&uv0);
    const __half* db = reinterpret_cast<const __half*>(&dv0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float g = __bfloat162float(gb[i]);
        float s = g / (1.0f + __expf(-g));
        v[i] = (s * __bfloat162float(ub[i])) * __half2float(db[i]);
    }
    gb = reinterpret_cast<const __nv_bfloat16*>(&gv1);
    ub = reinterpret_cast<const __nv_bfloat16*>(&uv1);
    db = reinterpret_cast<const __half*>(&dv1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float g = __bfloat162float(gb[i]);
        float s = g / (1.0f + __expf(-g));
        v[8 + i] = (s * __bfloat162float(ub[i])) * __half2float(db[i]);
    }

    wht512_warp(v, lane);
    quantize_16_to_nvfp4(v, x_gs, X_fp4, X_scale, b, c, lane, K);
}

// =========================================================================
// 2. Fused 2-bit Ternary -> BF16 Tensor Core MMA Kernel (NB_TILES = 1, 2, 4 -> N <= 32)
// =========================================================================
template<int WARPS, int NB_TILES>
__global__ void __launch_bounds__(WARPS * 32)
ternary_mma_xpack(
    const uint2* __restrict__ X_pack,
    const uint4* __restrict__ Q_mma,
    const uint2* __restrict__ Meta,
    const __half* __restrict__ refs,
    __nv_bfloat16* __restrict__ Y,
    int N, int M, int K) {

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int gID = lane >> 2;
    const int tID = lane & 3;

    const int tm = blockIdx.x * WARPS + warp;
    const int row0 = tm * 16 + gID;
    const int row1 = row0 + 8;
    if (tm * 16 >= M) return;

    const int num_kt = K >> 7;

    float acc0[NB_TILES], acc1[NB_TILES], acc2[NB_TILES], acc3[NB_TILES];
    #pragma unroll
    for (int nb = 0; nb < NB_TILES; ++nb) {
        acc0[nb] = 0.0f; acc1[nb] = 0.0f; acc2[nb] = 0.0f; acc3[nb] = 0.0f;
    }

    const float ref0 = __half2float(refs[row0]);
    const float ref1 = __half2float(refs[row1]);

    const uint4* q_base = Q_mma + (size_t)tm * num_kt * 32 + lane;
    const uint2* m_base = Meta + (size_t)tm * num_kt * 8 + gID;
    const uint2* x_base = X_pack + lane;

    uint4 qv_next;
    uint2 mv_next;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(qv_next.x), "=r"(qv_next.y), "=r"(qv_next.z), "=r"(qv_next.w) : "l"(q_base));
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                 : "=r"(mv_next.x), "=r"(mv_next.y) : "l"(m_base));

    for (int tk = 0; tk < num_kt; ++tk) {
        uint4 qv = qv_next;
        uint2 mv = mv_next;
        if (tk + 1 < num_kt) {
            const uint4* qptr = q_base + (size_t)(tk + 1) * 32;
            const uint2* mptr = m_base + (size_t)(tk + 1) * 8;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(qv_next.x), "=r"(qv_next.y), "=r"(qv_next.z), "=r"(qv_next.w) : "l"(qptr));
            asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                         : "=r"(mv_next.x), "=r"(mv_next.y) : "l"(mptr));
        }

        uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        uint32_t g0_pack = mv.x;
        uint32_t g1_pack = mv.y;
        float sc0 = fast_exp2f((int((mv.x >> 16) & 255u) - 128) * (1.0f / 24.0f)) * ref0;
        float sc1 = fast_exp2f((int((mv.y >> 16) & 255u) - 128) * (1.0f / 24.0f)) * ref1;

        float sub0[NB_TILES], sub1[NB_TILES], sub2[NB_TILES], sub3[NB_TILES];
        #pragma unroll
        for (int nb = 0; nb < NB_TILES; ++nb) {
            sub0[nb] = 0.0f; sub1[nb] = 0.0f; sub2[nb] = 0.0f; sub3[nb] = 0.0f;
        }

        const uint2* x_tk = x_base + (size_t)tk * 8 * NB_TILES * 32;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t w = (s & 1) ? (qw[s >> 1] >> 8) : qw[s >> 1];
            uint32_t a0, a1, a2, a3;
            decode_ternary_step(w, a0, a1, a2, a3);

            float gn0 = decode_gain((g0_pack >> (2 * s)) & 3u);
            float gn1 = decode_gain((g1_pack >> (2 * s)) & 3u);

            #pragma unroll
            for (int nb = 0; nb < NB_TILES; ++nb) {
                uint2 bv = __ldg(x_tk + (s * NB_TILES + nb) * 32);
                float d0, d1, d2, d3;
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, bv.x, bv.y, 0.0f, 0.0f, 0.0f, 0.0f);
                sub0[nb] = fmaf(gn0, d0, sub0[nb]);
                sub1[nb] = fmaf(gn0, d1, sub1[nb]);
                sub2[nb] = fmaf(gn1, d2, sub2[nb]);
                sub3[nb] = fmaf(gn1, d3, sub3[nb]);
            }
        }
        #pragma unroll
        for (int nb = 0; nb < NB_TILES; ++nb) {
            acc0[nb] = fmaf(sc0, sub0[nb], acc0[nb]);
            acc1[nb] = fmaf(sc0, sub1[nb], acc1[nb]);
            acc2[nb] = fmaf(sc1, sub2[nb], acc2[nb]);
            acc3[nb] = fmaf(sc1, sub3[nb], acc3[nb]);
        }
    }

    #pragma unroll
    for (int nb = 0; nb < NB_TILES; ++nb) {
        int b0 = nb * 8 + 2 * tID;
        int b1 = b0 + 1;
        if (b0 < N) {
            Y[(size_t)b0 * M + row0] = __float2bfloat16(acc0[nb]);
            Y[(size_t)b0 * M + row1] = __float2bfloat16(acc2[nb]);
        }
        if (b1 < N) {
            Y[(size_t)b1 * M + row0] = __float2bfloat16(acc1[nb]);
            Y[(size_t)b1 * M + row1] = __float2bfloat16(acc3[nb]);
        }
    }
}

// =========================================================================
// 3. Fused 4-bit Unsigned -> BF16 Tensor Core MMA Kernel (lm_head, k/v_proj)
// =========================================================================
template<int WARPS, int NB_TILES>
__global__ void __launch_bounds__(WARPS * 32)
q4_mma_xpack(
    const uint2* __restrict__ X_pack,
    const uint4* __restrict__ Q4_mma,
    const __half2* __restrict__ S4_mma,
    __nv_bfloat16* __restrict__ Y,
    int N, int M, int K) {

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int gID = lane >> 2;
    const int tID = lane & 3;

    const int tm = blockIdx.x * WARPS + warp;
    const int row0 = tm * 16 + gID;
    const int row1 = row0 + 8;
    if (tm * 16 >= M) return;

    const int num_kt = K >> 6;

    float acc0[NB_TILES], acc1[NB_TILES], acc2[NB_TILES], acc3[NB_TILES];
    #pragma unroll
    for (int nb = 0; nb < NB_TILES; ++nb) {
        acc0[nb] = 0.0f; acc1[nb] = 0.0f; acc2[nb] = 0.0f; acc3[nb] = 0.0f;
    }

    const uint4* q_base = Q4_mma + (size_t)tm * num_kt * 32 + lane;
    const __half2* s_base = S4_mma + (size_t)tm * num_kt * 8 + gID;
    const uint2* x_base = X_pack + lane;

    uint4 qv_next;
    uint32_t sv_next;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(qv_next.x), "=r"(qv_next.y), "=r"(qv_next.z), "=r"(qv_next.w) : "l"(q_base));
    asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(sv_next) : "l"(s_base));

    for (int tk = 0; tk < num_kt; ++tk) {
        uint4 qv = qv_next;
        uint32_t sv = sv_next;
        if (tk + 1 < num_kt) {
            const uint4* qptr = q_base + (size_t)(tk + 1) * 32;
            const __half2* sptr = s_base + (size_t)(tk + 1) * 8;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(qv_next.x), "=r"(qv_next.y), "=r"(qv_next.z), "=r"(qv_next.w) : "l"(qptr));
            asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(sv_next) : "l"(sptr));
        }

        uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        float2 sc = __half22float2(*reinterpret_cast<const __half2*>(&sv));

        float sub0[NB_TILES], sub1[NB_TILES], sub2[NB_TILES], sub3[NB_TILES];
        #pragma unroll
        for (int nb = 0; nb < NB_TILES; ++nb) {
            sub0[nb] = 0.0f; sub1[nb] = 0.0f; sub2[nb] = 0.0f; sub3[nb] = 0.0f;
        }

        const uint2* x_tk = x_base + (size_t)tk * 4 * NB_TILES * 32;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3;
            decode_q4_step(qw[s], a0, a1, a2, a3);
            #pragma unroll
            for (int nb = 0; nb < NB_TILES; ++nb) {
                uint2 bv = __ldg(x_tk + (s * NB_TILES + nb) * 32);
                mma_m16n8k16_bf16(
                    sub0[nb], sub1[nb], sub2[nb], sub3[nb],
                    a0, a1, a2, a3, bv.x, bv.y,
                    sub0[nb], sub1[nb], sub2[nb], sub3[nb]);
            }
        }
        #pragma unroll
        for (int nb = 0; nb < NB_TILES; ++nb) {
            acc0[nb] = fmaf(sc.x, sub0[nb], acc0[nb]);
            acc1[nb] = fmaf(sc.x, sub1[nb], acc1[nb]);
            acc2[nb] = fmaf(sc.y, sub2[nb], acc2[nb]);
            acc3[nb] = fmaf(sc.y, sub3[nb], acc3[nb]);
        }
    }

    #pragma unroll
    for (int nb = 0; nb < NB_TILES; ++nb) {
        int b0 = nb * 8 + 2 * tID;
        int b1 = b0 + 1;
        if (b0 < N) {
            Y[(size_t)b0 * M + row0] = __float2bfloat16(acc0[nb]);
            Y[(size_t)b0 * M + row1] = __float2bfloat16(acc2[nb]);
        }
        if (b1 < N) {
            Y[(size_t)b1 * M + row0] = __float2bfloat16(acc1[nb]);
            Y[(size_t)b1 * M + row1] = __float2bfloat16(acc3[nb]);
        }
    }
}

// =========================================================================
// 4. Coalesced Prefill Expanders: Q_mma -> NVFP4 (386 TF), FP8 (217 TF), BF16
// =========================================================================

// Expand 2-bit ternary Q_mma -> NVFP4 W_fp4 [M, K/2] + 128x4 swizzled FP8 scales W_scale.
// Shared-memory staging guarantees 100% coalesced 128-bit stores (~230 GB/s).
__global__ void expand_ternary_to_nvfp4_kernel(
    const uint4* __restrict__ Q_mma,
    const uint2* __restrict__ Meta,
    const __half* __restrict__ refs,
    uint8_t* __restrict__ W_fp4,
    uint8_t* __restrict__ W_scale,
    float inv6_times_wgs,
    int M, int K) {

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int gID = lane >> 2;
    const int tID = lane & 3;
    const int num_kt = K >> 7;
    const size_t tile_idx = (size_t)blockIdx.x * 4 + warp;
    const size_t total_tiles = (size_t)(M >> 4) * num_kt;
    if (tile_idx >= total_tiles) return;

    const int tm = (int)(tile_idx / num_kt);
    const int tk = (int)(tile_idx % num_kt);
    const int row0 = tm * 16 + gID;
    const int row1 = row0 + 8;

    uint4 qv;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(qv.x), "=r"(qv.y), "=r"(qv.z), "=r"(qv.w)
                 : "l"(Q_mma + tile_idx * 32 + lane));
    uint2 mv;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                 : "=r"(mv.x), "=r"(mv.y)
                 : "l"(Meta + tile_idx * 8 + gID));
    uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};

    __shared__ uint8_t sW[4][16][64];

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        uint32_t w = (s & 1) ? (qw[s >> 1] >> 8) : qw[s >> 1];
        uint8_t b00 = (uint8_t)(trit_to_e2m1_6((w >> 0)  & 3u) | (trit_to_e2m1_6((w >> 16) & 3u) << 4));
        uint8_t b10 = (uint8_t)(trit_to_e2m1_6((w >> 2)  & 3u) | (trit_to_e2m1_6((w >> 18) & 3u) << 4));
        uint8_t b02 = (uint8_t)(trit_to_e2m1_6((w >> 4)  & 3u) | (trit_to_e2m1_6((w >> 20) & 3u) << 4));
        uint8_t b12 = (uint8_t)(trit_to_e2m1_6((w >> 6)  & 3u) | (trit_to_e2m1_6((w >> 22) & 3u) << 4));
        int off = s * 8 + tID;
        sW[warp][gID][off]         = b00;
        sW[warp][gID + 8][off]     = b10;
        sW[warp][gID][off + 4]     = b02;
        sW[warp][gID + 8][off + 4] = b12;
    }
    __syncwarp();

    const int k_half = K >> 1;
    const int col_byte_base = tk * 64;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int idx = p * 32 + lane;
        int r = idx >> 2;
        int v = idx & 3;
        uint4 val = reinterpret_cast<const uint4*>(sW[warp][r])[v];
        reinterpret_cast<uint4*>(W_fp4 + (size_t)(tm * 16 + r) * k_half + col_byte_base)[v] = val;
    }

    float sc0 = fast_exp2f((int((mv.x >> 16) & 255u) - 128) * (1.0f / 24.0f)) * __half2float(refs[row0]) * inv6_times_wgs;
    float sc1 = fast_exp2f((int((mv.y >> 16) & 255u) - 128) * (1.0f / 24.0f)) * __half2float(refs[row1]) * inv6_times_wgs;

    const int num_ct = num_kt * 2;
    int rt0 = row0 >> 7, rin0 = row0 & 127;
    int rt1 = row1 >> 7, rin1 = row1 & 127;
    int base_off0 = (rin0 & 31) * 16 + (rin0 >> 5) * 4 + tID;
    int base_off1 = (rin1 & 31) * 16 + (rin1 >> 5) * 4 + tID;

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int s = sub * 4 + tID;
        int ct = tk * 2 + sub;
        __nv_fp8_e4m3 f0 = __nv_fp8_e4m3(decode_gain((mv.x >> (2 * s)) & 3u) * sc0);
        __nv_fp8_e4m3 f1 = __nv_fp8_e4m3(decode_gain((mv.y >> (2 * s)) & 3u) * sc1);
        W_scale[((size_t)rt0 * num_ct + ct) * 512 + base_off0] = *reinterpret_cast<uint8_t*>(&f0);
        W_scale[((size_t)rt1 * num_ct + ct) * 512 + base_off1] = *reinterpret_cast<uint8_t*>(&f1);
    }
}

// Expand 2-bit ternary Q_mma -> FP8 E4M3 [M, K] with coalesced 128-bit stores.
__global__ void expand_ternary_to_fp8_kernel(
    const uint4* __restrict__ Q_mma,
    const uint2* __restrict__ Meta,
    const __half* __restrict__ refs,
    uint8_t* __restrict__ W_fp8,
    float w_scale,
    int M, int K) {

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int gID = lane >> 2;
    const int tID = lane & 3;
    const int num_kt = K >> 7;
    const size_t tile_idx = (size_t)blockIdx.x * 4 + warp;
    const size_t total_tiles = (size_t)(M >> 4) * num_kt;
    if (tile_idx >= total_tiles) return;

    const int tm = (int)(tile_idx / num_kt);
    const int tk = (int)(tile_idx % num_kt);
    const int row0 = tm * 16 + gID;
    const int row1 = row0 + 8;

    uint4 qv;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(qv.x), "=r"(qv.y), "=r"(qv.z), "=r"(qv.w)
                 : "l"(Q_mma + tile_idx * 32 + lane));
    uint2 mv;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                 : "=r"(mv.x), "=r"(mv.y)
                 : "l"(Meta + tile_idx * 8 + gID));
    uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};

    float sc0 = fast_exp2f((int((mv.x >> 16) & 255u) - 128) * (1.0f / 24.0f)) * __half2float(refs[row0]) * w_scale;
    float sc1 = fast_exp2f((int((mv.y >> 16) & 255u) - 128) * (1.0f / 24.0f)) * __half2float(refs[row1]) * w_scale;

    __shared__ uint8_t sW[4][16][128];

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        uint32_t w = (s & 1) ? (qw[s >> 1] >> 8) : qw[s >> 1];
        float a0 = decode_gain((mv.x >> (2 * s)) & 3u) * sc0;
        float a1 = decode_gain((mv.y >> (2 * s)) & 3u) * sc1;
        __nv_fp8_e4m3 p0 = __nv_fp8_e4m3(a0), n0 = __nv_fp8_e4m3(-a0);
        __nv_fp8_e4m3 p1 = __nv_fp8_e4m3(a1), n1 = __nv_fp8_e4m3(-a1);
        uint8_t bp0 = *reinterpret_cast<uint8_t*>(&p0), bn0 = *reinterpret_cast<uint8_t*>(&n0);
        uint8_t bp1 = *reinterpret_cast<uint8_t*>(&p1), bn1 = *reinterpret_cast<uint8_t*>(&n1);
        auto enc0 = [&](uint32_t t) -> uint8_t { return t == 1u ? 0u : (t == 2u ? bp0 : bn0); };
        auto enc1 = [&](uint32_t t) -> uint8_t { return t == 1u ? 0u : (t == 2u ? bp1 : bn1); };
        int c0 = s * 16 + 2 * tID;
        int c2 = c0 + 8;
        sW[warp][gID][c0]         = enc0((w >> 0)  & 3u);
        sW[warp][gID][c0 + 1]     = enc0((w >> 16) & 3u);
        sW[warp][gID + 8][c0]     = enc1((w >> 2)  & 3u);
        sW[warp][gID + 8][c0 + 1] = enc1((w >> 18) & 3u);
        sW[warp][gID][c2]         = enc0((w >> 4)  & 3u);
        sW[warp][gID][c2 + 1]     = enc0((w >> 20) & 3u);
        sW[warp][gID + 8][c2]     = enc1((w >> 6)  & 3u);
        sW[warp][gID + 8][c2 + 1] = enc1((w >> 22) & 3u);
    }
    __syncwarp();

    const int col_base = tk * 128;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int idx = p * 32 + lane;
        int r = idx >> 3;
        int v = idx & 7;
        uint4 val = reinterpret_cast<const uint4*>(sW[warp][r])[v];
        reinterpret_cast<uint4*>(W_fp8 + (size_t)(tm * 16 + r) * K + col_base)[v] = val;
    }
}

// Coalesced expand 2-bit ternary Q_mma -> BF16 [M, K] (for --prefill-prec bf16 & exact ref).
__global__ void expand_ternary_mma_kernel(
    const uint4* __restrict__ Q_mma,
    const uint2* __restrict__ Meta,
    const __half* __restrict__ refs,
    __nv_bfloat16* __restrict__ W,
    int M, int K) {

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int gID = lane >> 2;
    const int tID = lane & 3;
    const int num_kt = K >> 7;
    const size_t tile_idx = (size_t)blockIdx.x * 4 + warp;
    const size_t total_tiles = (size_t)(M >> 4) * num_kt;
    if (tile_idx >= total_tiles) return;

    const int tm = (int)(tile_idx / num_kt);
    const int tk = (int)(tile_idx % num_kt);
    const int row0 = tm * 16 + gID;
    const int row1 = row0 + 8;

    uint4 qv = Q_mma[tile_idx * 32 + lane];
    uint2 mv = Meta[tile_idx * 8 + gID];
    uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};

    float sc0 = exp2f((int((mv.x >> 16) & 255u) - 128) / 24.0f) * __half2float(refs[row0]);
    float sc1 = exp2f((int((mv.y >> 16) & 255u) - 128) / 24.0f) * __half2float(refs[row1]);

    __shared__ __nv_bfloat16 sW[4][16][128];

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        uint32_t w = (s & 1) ? (qw[s >> 1] >> 8) : qw[s >> 1];
        float amp0 = decode_gain((mv.x >> (2 * s)) & 3u) * sc0;
        float amp1 = decode_gain((mv.y >> (2 * s)) & 3u) * sc1;
        int c0 = 16 * s + 2 * tID;
        int c2 = c0 + 8;

        sW[warp][gID][c0]         = __float2bfloat16(float(int((w >> 0)  & 3u) - 1) * amp0);
        sW[warp][gID][c0 + 1]     = __float2bfloat16(float(int((w >> 16) & 3u) - 1) * amp0);
        sW[warp][gID + 8][c0]     = __float2bfloat16(float(int((w >> 2)  & 3u) - 1) * amp1);
        sW[warp][gID + 8][c0 + 1] = __float2bfloat16(float(int((w >> 18) & 3u) - 1) * amp1);
        sW[warp][gID][c2]         = __float2bfloat16(float(int((w >> 4)  & 3u) - 1) * amp0);
        sW[warp][gID][c2 + 1]     = __float2bfloat16(float(int((w >> 20) & 3u) - 1) * amp0);
        sW[warp][gID + 8][c2]     = __float2bfloat16(float(int((w >> 6)  & 3u) - 1) * amp1);
        sW[warp][gID + 8][c2 + 1] = __float2bfloat16(float(int((w >> 22) & 3u) - 1) * amp1);
    }
    __syncwarp();

    // 16 rows * 16 uint4 (256 bytes/row) = 256 uint4 -> 8 uint4 per lane!
    const int col_base = tk * 128;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int idx = p * 32 + lane;
        int r = idx >> 4;
        int v = idx & 15;
        uint4 val = reinterpret_cast<const uint4*>(sW[warp][r])[v];
        reinterpret_cast<uint4*>(W + (size_t)(tm * 16 + r) * K + col_base)[v] = val;
    }
}

// Coalesced expand 4-bit Q4_mma -> BF16 [M, K] (k_proj, v_proj prefill & exact ref).
__global__ void expand_q4_mma_kernel(
    const uint4* __restrict__ Q4_mma,
    const __half2* __restrict__ S4_mma,
    __nv_bfloat16* __restrict__ W,
    int M, int K) {

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int gID = lane >> 2;
    const int tID = lane & 3;
    const int num_kt = K >> 6;
    const size_t tile_idx = (size_t)blockIdx.x * 4 + warp;
    const size_t total_tiles = (size_t)(M >> 4) * num_kt;
    if (tile_idx >= total_tiles) return;

    const int tm = (int)(tile_idx / num_kt);
    const int tk = (int)(tile_idx % num_kt);

    uint4 qv = Q4_mma[tile_idx * 32 + lane];
    float2 sc = __half22float2(S4_mma[tile_idx * 8 + gID]);
    uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};

    __shared__ __nv_bfloat16 sW[4][16][64];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint32_t w = qw[s];
        int c0 = 16 * s + 2 * tID;
        int c2 = c0 + 8;
        sW[warp][gID][c0]         = __float2bfloat16((float((w >> 0)  & 15u) - 7.5f) * sc.x);
        sW[warp][gID][c0 + 1]     = __float2bfloat16((float((w >> 16) & 15u) - 7.5f) * sc.x);
        sW[warp][gID + 8][c0]     = __float2bfloat16((float((w >> 4)  & 15u) - 7.5f) * sc.y);
        sW[warp][gID + 8][c0 + 1] = __float2bfloat16((float((w >> 20) & 15u) - 7.5f) * sc.y);
        sW[warp][gID][c2]         = __float2bfloat16((float((w >> 8)  & 15u) - 7.5f) * sc.x);
        sW[warp][gID][c2 + 1]     = __float2bfloat16((float((w >> 24) & 15u) - 7.5f) * sc.x);
        sW[warp][gID + 8][c2]     = __float2bfloat16((float((w >> 12) & 15u) - 7.5f) * sc.y);
        sW[warp][gID + 8][c2 + 1] = __float2bfloat16((float((w >> 28) & 15u) - 7.5f) * sc.y);
    }
    __syncwarp();

    // 16 rows * 8 uint4 (128 bytes/row) = 128 uint4 -> 4 uint4 per lane!
    const int col_base = tk * 64;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int idx = p * 32 + lane;
        int r = idx >> 3;
        int v = idx & 7;
        uint4 val = reinterpret_cast<const uint4*>(sW[warp][r])[v];
        reinterpret_cast<uint4*>(W + (size_t)(tm * 16 + r) * K + col_base)[v] = val;
    }
}

// =========================================================================
// 5. C Entrypoints
// =========================================================================
extern "C" int launch_ternary_matrix(
    const __nv_bfloat16* X, const __half* D,
    const uint4* Q_mma, const uint2* Meta, const __half* R,
    uint2* X_pack, __nv_bfloat16* Y,
    int N, int M, int K, cudaStream_t stream) {

    const int chunks = K / 512;
    const int tm = M / 16;
    while (N > 0) {
        int b = N > 32 ? 32 : N;
        if (b <= 8) {
            wht512_xpack_kernel<1><<<dim3(chunks, 8), 32, 0, stream>>>(X, D, X_pack, b, K);
            if (tm <= 416) {
                ternary_mma_xpack<2, 1><<<(tm + 1) / 2, dim3(32, 2), 0, stream>>>(X_pack, Q_mma, Meta, R, Y, b, M, K);
            } else {
                ternary_mma_xpack<8, 1><<<(tm + 7) / 8, dim3(32, 8), 0, stream>>>(X_pack, Q_mma, Meta, R, Y, b, M, K);
            }
        } else if (b <= 16) {
            wht512_xpack_kernel<2><<<dim3(chunks, 16), 32, 0, stream>>>(X, D, X_pack, b, K);
            if (tm <= 416) {
                ternary_mma_xpack<2, 2><<<(tm + 1) / 2, dim3(32, 2), 0, stream>>>(X_pack, Q_mma, Meta, R, Y, b, M, K);
            } else {
                ternary_mma_xpack<4, 2><<<(tm + 3) / 4, dim3(32, 4), 0, stream>>>(X_pack, Q_mma, Meta, R, Y, b, M, K);
            }
        } else {
            wht512_xpack_kernel<4><<<dim3(chunks, 32), 32, 0, stream>>>(X, D, X_pack, b, K);
            if (tm <= 416) {
                ternary_mma_xpack<2, 4><<<(tm + 1) / 2, dim3(32, 2), 0, stream>>>(X_pack, Q_mma, Meta, R, Y, b, M, K);
            } else {
                ternary_mma_xpack<4, 4><<<(tm + 3) / 4, dim3(32, 4), 0, stream>>>(X_pack, Q_mma, Meta, R, Y, b, M, K);
            }
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
        X += (size_t)b * K;
        Y += (size_t)b * M;
        N -= b;
    }
    return 0;
}

extern "C" int launch_q4_matrix(
    const __nv_bfloat16* X, const __half* D,
    const uint4* Q4_mma, const __half2* S4_mma,
    uint2* X_pack, __nv_bfloat16* Y,
    int N, int M, int K, cudaStream_t stream) {

    const int chunks = K / 512;
    const int tm = M / 16;
    while (N > 0) {
        int b = N > 32 ? 32 : N;
        if (b <= 8) {
            wht512_xpack_kernel<1><<<dim3(chunks, 8), 32, 0, stream>>>(X, D, X_pack, b, K);
            if (tm <= 32) q4_mma_xpack<1, 1><<<tm, dim3(32, 1), 0, stream>>>(X_pack, Q4_mma, S4_mma, Y, b, M, K);
            else          q4_mma_xpack<4, 1><<<(tm + 3) / 4, dim3(32, 4), 0, stream>>>(X_pack, Q4_mma, S4_mma, Y, b, M, K);
        } else if (b <= 16) {
            wht512_xpack_kernel<2><<<dim3(chunks, 16), 32, 0, stream>>>(X, D, X_pack, b, K);
            if (tm <= 32) q4_mma_xpack<1, 2><<<tm, dim3(32, 1), 0, stream>>>(X_pack, Q4_mma, S4_mma, Y, b, M, K);
            else          q4_mma_xpack<4, 2><<<(tm + 3) / 4, dim3(32, 4), 0, stream>>>(X_pack, Q4_mma, S4_mma, Y, b, M, K);
        } else {
            wht512_xpack_kernel<4><<<dim3(chunks, 32), 32, 0, stream>>>(X, D, X_pack, b, K);
            if (tm <= 32) q4_mma_xpack<1, 4><<<tm, dim3(32, 1), 0, stream>>>(X_pack, Q4_mma, S4_mma, Y, b, M, K);
            else          q4_mma_xpack<4, 4><<<(tm + 3) / 4, dim3(32, 4), 0, stream>>>(X_pack, Q4_mma, S4_mma, Y, b, M, K);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
        X += (size_t)b * K;
        Y += (size_t)b * M;
        N -= b;
    }
    return 0;
}

extern "C" int launch_rms_norm(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int N, int D, float eps, float extra_scale, cudaStream_t stream) {
    int threads = (D >= 2048) ? 256 : 32;
    fast_rms_norm_kernel<<<N, threads, 0, stream>>>(X, W, Y, D, eps, extra_scale);
    return (int)cudaGetLastError();
}

extern "C" int launch_wht_to_nvfp4(
    const __nv_bfloat16* X, const __half* D,
    uint8_t* X_fp4, uint8_t* X_scale,
    float x_gs, int N, int K, cudaStream_t stream) {
    wht512_to_nvfp4_kernel<<<dim3(K / 512, N), 32, 0, stream>>>(X, D, X_fp4, X_scale, x_gs, N, K);
    return (int)cudaGetLastError();
}

extern "C" int launch_silu_mul_wht_to_nvfp4(
    const __nv_bfloat16* G, const __nv_bfloat16* U, const __half* D,
    uint8_t* X_fp4, uint8_t* X_scale,
    float x_gs, int N, int K, cudaStream_t stream) {
    silu_mul_wht512_to_nvfp4_kernel<<<dim3(K / 512, N), 32, 0, stream>>>(G, U, D, X_fp4, X_scale, x_gs, N, K);
    return (int)cudaGetLastError();
}

extern "C" int launch_wht_dense(
    const __nv_bfloat16* X, const __half* D, __nv_bfloat16* Z,
    int N, int K, cudaStream_t stream) {
    wht512_dense_kernel<<<dim3(K / 512, N), 32, 0, stream>>>(X, D, Z, N, K);
    return (int)cudaGetLastError();
}

extern "C" int launch_expand_ternary_nvfp4(
    const uint4* Q_mma, const uint2* Meta, const __half* R,
    uint8_t* W_fp4, uint8_t* W_scale, float inv6_times_wgs,
    int M, int K, cudaStream_t stream) {
    size_t total = (size_t)(M >> 4) * (K >> 7);
    expand_ternary_to_nvfp4_kernel<<<(unsigned)((total + 3) / 4), dim3(32, 4), 0, stream>>>(
        Q_mma, Meta, R, W_fp4, W_scale, inv6_times_wgs, M, K);
    return (int)cudaGetLastError();
}

extern "C" int launch_expand_ternary_fp8(
    const uint4* Q_mma, const uint2* Meta, const __half* R,
    uint8_t* W_fp8, float w_scale,
    int M, int K, cudaStream_t stream) {
    size_t total = (size_t)(M >> 4) * (K >> 7);
    expand_ternary_to_fp8_kernel<<<(unsigned)((total + 3) / 4), dim3(32, 4), 0, stream>>>(
        Q_mma, Meta, R, W_fp8, w_scale, M, K);
    return (int)cudaGetLastError();
}

extern "C" int launch_expand_ternary(
    const uint4* Q_mma, const uint2* Meta, const __half* R,
    __nv_bfloat16* W, int M, int K, cudaStream_t stream) {
    size_t total = (size_t)(M >> 4) * (K >> 7);
    expand_ternary_mma_kernel<<<(unsigned)((total + 3) / 4), dim3(32, 4), 0, stream>>>(Q_mma, Meta, R, W, M, K);
    return (int)cudaGetLastError();
}

extern "C" int launch_expand_q4(
    const uint4* Q4_mma, const __half2* S4_mma,
    __nv_bfloat16* W, int M, int K, cudaStream_t stream) {
    size_t total = (size_t)(M >> 4) * (K >> 6);
    expand_q4_mma_kernel<<<(unsigned)((total + 3) / 4), dim3(32, 4), 0, stream>>>(Q4_mma, S4_mma, W, M, K);
    return (int)cudaGetLastError();
}
