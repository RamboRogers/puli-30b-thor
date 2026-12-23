// Repack Puli's base-3 ternary and 4-bit weights into linear 2-bit or SM110a MMA tile layouts.
#include <stdint.h>
#include <stddef.h>

// Legacy linear 2-bit repacker: 4 source bytes (20 trits) -> 5 output bytes (20 2-bit codes).
void repack(const uint8_t *src, uint8_t *dst, size_t n) {
    uint16_t lut[256];
    for (unsigned i = 0; i < 256; ++i) {
        unsigned value = 0, x = i;
        for (int shift = 0; shift < 10; shift += 2, x /= 3)
            value |= (x % 3) << shift;
        lut[i] = value;
    }
    #pragma omp parallel for num_threads(6)
    for (size_t j = 0; j < n / 5; ++j) {
        const uint8_t *p = src + 4*j;
        uint64_t v = lut[p[0]] | (uint64_t)lut[p[1]] << 10 |
                     (uint64_t)lut[p[2]] << 20 | (uint64_t)lut[p[3]] << 30;
        for (int k = 0; k < 5; ++k) dst[5*j+k] = v >> (8*k);
    }
    for (size_t j = n/5*5; j < n; ++j) {
        size_t i = j*4/5;
        dst[j] = (lut[src[i]] | (j%5 ? lut[src[i+1]] << 10 : 0)) >> (2*(j*4%5));
    }
}

// SM110a MMA tile repacker for ternary weights (base-3 src_q + uint8 src_s + uint8 src_g).
// Produces:
//   dst_q:    [M/16, K/128, 32, 4] uint32_t (512 bytes per 16x128 tile, 1 uint4 per lane)
//   dst_meta: [M/16, K/128, 8, 2]  uint32_t (64 bytes per 16x128 tile: .x=row0, .y=row1)
//     meta word = uint16(gains_for_8_steps) | (uint32(scale_byte) << 16)
void repack_mma_ternary(
    const uint8_t *src_q,
    const uint8_t *src_s,
    const uint8_t *src_g,
    uint32_t *dst_q,
    uint32_t *dst_meta,
    int M,
    int K) {

    uint8_t lut5[256][5];
    for (unsigned i = 0; i < 256; ++i) {
        unsigned x = i;
        for (int p = 0; p < 5; ++p) {
            lut5[i][p] = (uint8_t)(x % 3);
            x /= 3;
        }
    }

    const int num_tm = M / 16;
    const int num_kt = K / 128;

    #pragma omp parallel for num_threads(8) schedule(static)
    for (int tm = 0; tm < num_tm; ++tm) {
        uint8_t tile[16][128];
        const int row_base = tm * 16;

        for (int tk = 0; tk < num_kt; ++tk) {
            const int col_base = tk * 128;

            // Decode 16x128 trits from base-3 into L1-resident tile[16][128]
            for (int r = 0; r < 16; ++r) {
                size_t idx = (size_t)(row_base + r) * (size_t)K + (size_t)col_base;
                size_t byte_i = idx / 5;
                int rem = (int)(idx % 5);
                int c = 0;
                if (rem != 0) {
                    const uint8_t *d = lut5[src_q[byte_i++]];
                    for (int p = rem; p < 5; ++p) tile[r][c++] = d[p];
                }
                while (c + 5 <= 128) {
                    const uint8_t *d = lut5[src_q[byte_i++]];
                    tile[r][c + 0] = d[0];
                    tile[r][c + 1] = d[1];
                    tile[r][c + 2] = d[2];
                    tile[r][c + 3] = d[3];
                    tile[r][c + 4] = d[4];
                    c += 5;
                }
                if (c < 128) {
                    const uint8_t *d = lut5[src_q[byte_i]];
                    for (int p = 0; c < 128; ++p, ++c) tile[r][c] = d[p];
                }
            }

            // Pack Q_mma[tm, tk, lane, 0..3] for mma.sync.m16n8k16 + LOP3/HFMA2 decode
            uint32_t *q_out = dst_q + ((size_t)tm * num_kt + tk) * 128;
            for (int gID = 0; gID < 8; ++gID) {
                const uint8_t *r0 = tile[gID];
                const uint8_t *r1 = tile[gID + 8];
                for (int tID = 0; tID < 4; ++tID) {
                    uint32_t *lane_out = q_out + (gID * 4 + tID) * 4;
                    for (int p = 0; p < 4; ++p) {
                        uint32_t w = 0;
                        for (int half = 0; half < 2; ++half) {
                            int s = 2 * p + half;
                            int sh = half ? 8 : 0;
                            int c0 = 16 * s + 2 * tID;
                            int c2 = c0 + 8;
                            w |= ((uint32_t)r0[c0]     << (sh + 0))  |
                                 ((uint32_t)r0[c0 + 1] << (sh + 16)) |
                                 ((uint32_t)r1[c0]     << (sh + 2))  |
                                 ((uint32_t)r1[c0 + 1] << (sh + 18)) |
                                 ((uint32_t)r0[c2]     << (sh + 4))  |
                                 ((uint32_t)r0[c2 + 1] << (sh + 20)) |
                                 ((uint32_t)r1[c2]     << (sh + 6))  |
                                 ((uint32_t)r1[c2 + 1] << (sh + 22));
                        }
                        lane_out[p] = w;
                    }
                }
            }

            // Pack Meta[tm, tk, gID, 0..1]
            uint32_t *m_out = dst_meta + ((size_t)tm * num_kt + tk) * 16;
            for (int gID = 0; gID < 8; ++gID) {
                int r0 = row_base + gID;
                int r1 = r0 + 8;
                size_t g_off0 = (size_t)r0 * (num_kt * 2) + tk * 2;
                size_t g_off1 = (size_t)r1 * (num_kt * 2) + tk * 2;
                uint32_t g0 = (uint32_t)src_g[g_off0] | ((uint32_t)src_g[g_off0 + 1] << 8);
                uint32_t g1 = (uint32_t)src_g[g_off1] | ((uint32_t)src_g[g_off1 + 1] << 8);
                uint32_t s0 = (uint32_t)src_s[(size_t)r0 * num_kt + tk];
                uint32_t s1 = (uint32_t)src_s[(size_t)r1 * num_kt + tk];
                m_out[gID * 2 + 0] = g0 | (s0 << 16);
                m_out[gID * 2 + 1] = g1 | (s1 << 16);
            }
        }
    }
}

// SM110a MMA tile repacker for 4-bit unsigned weights (lm_head, k_proj, v_proj).
// Input:
//   src_q: [M, K/2]  uint8_t  (low nibble = even col, high nibble = odd col)
//   src_s: [M, K/64] uint16_t (float16 scales per 64 weights)
// Output:
//   dst_q: [M/16, K/64, 32, 4] uint32_t (512 bytes per 16x64 tile, 1 uint4 per lane)
//   dst_s: [M/16, K/64, 8, 2]  uint16_t (32 bytes per 16x64 tile: __half2(s_row0, s_row1))
void repack_mma_q4(
    const uint8_t *src_q,
    const uint16_t *src_s,
    uint32_t *dst_q,
    uint16_t *dst_s,
    int M,
    int K) {

    const int num_tm = M / 16;
    const int num_kt = K / 64;
    const int k_bytes = K / 2;

    #pragma omp parallel for num_threads(8) schedule(static)
    for (int tm = 0; tm < num_tm; ++tm) {
        const int row_base = tm * 16;
        for (int tk = 0; tk < num_kt; ++tk) {
            const int col_byte_base = tk * 32; // 64 nibbles = 32 bytes
            uint32_t *q_out = dst_q + ((size_t)tm * num_kt + tk) * 128;
            uint16_t *s_out = dst_s + ((size_t)tm * num_kt + tk) * 16;

            for (int gID = 0; gID < 8; ++gID) {
                int r0 = row_base + gID;
                int r1 = r0 + 8;
                const uint8_t *p0 = src_q + (size_t)r0 * k_bytes + col_byte_base;
                const uint8_t *p1 = src_q + (size_t)r1 * k_bytes + col_byte_base;

                s_out[gID * 2 + 0] = src_s[(size_t)r0 * num_kt + tk];
                s_out[gID * 2 + 1] = src_s[(size_t)r1 * num_kt + tk];

                for (int tID = 0; tID < 4; ++tID) {
                    uint32_t *lane_out = q_out + (gID * 4 + tID) * 4;
                    for (int s = 0; s < 4; ++s) {
                        // byte offset for cols (16*s + 2*tID, +1) is 8*s + tID
                        // byte offset for cols (16*s + 2*tID + 8, +9) is 8*s + tID + 4
                        uint8_t b00 = p0[8 * s + tID];
                        uint8_t b10 = p1[8 * s + tID];
                        uint8_t b02 = p0[8 * s + tID + 4];
                        uint8_t b12 = p1[8 * s + tID + 4];
                        uint32_t w =
                            ((uint32_t)(b00 & 15u) << 0)  | ((uint32_t)(b00 >> 4) << 16) |
                            ((uint32_t)(b10 & 15u) << 4)  | ((uint32_t)(b10 >> 4) << 20) |
                            ((uint32_t)(b02 & 15u) << 8)  | ((uint32_t)(b02 >> 4) << 24) |
                            ((uint32_t)(b12 & 15u) << 12) | ((uint32_t)(b12 >> 4) << 28);
                        lane_out[s] = w;
                    }
                }
            }
        }
    }
}
