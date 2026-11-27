// repack_helpers.h - Shared CPU Load-Time Sharding & SoA Weight Repacking (ZERO model file edit, ZERO extra VRAM, 100% bit-exact!)
#pragma once

#include <stdint.h>
#include <string.h>
#include <math.h>
#include <vector>
#include "quant_defs.h"

static inline float fp16_to_fp32_host(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            f = s | ((e + 127 - 15) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

// Fast CPU dequantization of a single token row from mmap'd Q6_K token_embd (~2 microseconds!)
static inline void dequant_q6_k_row_scaled(const block_q6_K* row, float* out, int n_embd, float scale) {
    int nb = n_embd >> 8;
    for (int ib = 0; ib < nb; ib++) {
        const block_q6_K* b = &row[ib];
        float d = fp16_to_fp32_host(b->d) * scale;
        float* dst = out + ib * 256;
        for (int half_idx = 0; half_idx < 2; half_idx++) {
            const uint8_t* ql = b->ql + half_idx * 64;
            const uint8_t* qh = b->qh + half_idx * 32;
            const int8_t*  sc = b->scales + half_idx * 8;
            float* dhalf = dst + half_idx * 128;
            for (int l = 0; l < 32; l++) {
                int is = l >> 4;
                int q1 = (int)((ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l]      >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                dhalf[l +  0] = d * (float)sc[is + 0] * (float)q1;
                dhalf[l + 32] = d * (float)sc[is + 2] * (float)q2;
                dhalf[l + 64] = d * (float)sc[is + 4] * (float)q3;
                dhalf[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
        }
    }
}

static inline void pack_q4_k_block_soa(const block_q4_K* b, uint8_t* qs_dst, uint32_t* hdr_dst) {
    memcpy(qs_dst, b->qs, 128);
    uint8_t sc[8], mn[8];
    for (int j = 0; j < 4; j++) {
        sc[j] = b->scales[j] & 63;
        mn[j] = b->scales[j + 4] & 63;
    }
    for (int j = 4; j < 8; j++) {
        sc[j] = (b->scales[j + 4] & 0xF) | ((b->scales[j - 4] >> 6) << 4);
        mn[j] = (b->scales[j + 4] >>  4) | ((b->scales[j]     >> 6) << 4);
    }
    uint64_t sc_pack = 0, mn_pack = 0;
    for (int j = 0; j < 8; j++) {
        sc_pack |= ((uint64_t)(sc[j] & 63u)) << (j * 6);
        mn_pack |= ((uint64_t)(mn[j] & 63u)) << (j * 6);
    }
    hdr_dst[0] = (uint32_t)b->d | ((uint32_t)b->dmin << 16);
    hdr_dst[1] = (uint32_t)(sc_pack & 0xFFFFFFFFULL);
    hdr_dst[2] = (uint32_t)((sc_pack >> 32) & 0xFFFFULL) | ((uint32_t)(mn_pack & 0xFFFFULL) << 16);
    hdr_dst[3] = (uint32_t)((mn_pack >> 16) & 0xFFFFFFFFULL);
}

// Shard [r0..r0+r_cnt, c0..c0+c_cnt] of a Q4_K or Q6_K matrix and repack into 128B-aligned SoA buffer!
static inline void repack_mat_shard(
    const void* src, uint32_t type,
    int full_cols, int r0, int r_cnt, int c0, int c_cnt,
    std::vector<uint8_t>& out)
{
    int full_nb = full_cols >> 8;
    int c0_nb   = c0 >> 8;
    int nb      = c_cnt >> 8;
    size_t total_blocks = (size_t)r_cnt * (size_t)nb;

    if (type == GGML_TYPE_Q4_K) {
        out.resize(total_blocks * sizeof(block_q4_K));
        uint8_t*  qs_base  = out.data();
        uint32_t* hdr_base = (uint32_t*)(out.data() + total_blocks * 128);
        const block_q4_K* sb = (const block_q4_K*)src;
        for (int r = 0; r < r_cnt; r++) {
            const block_q4_K* srow = sb + (size_t)(r0 + r) * full_nb + c0_nb;
            size_t row_idx = (size_t)r * nb;
            for (int ib = 0; ib < nb; ib++) {
                size_t idx = row_idx + ib;
                pack_q4_k_block_soa(&srow[ib], qs_base + idx * 128, hdr_base + idx * 4);
            }
        }
    } else {
        out.resize(total_blocks * sizeof(block_q6_K));
        uint8_t*  ql_base = out.data();
        uint8_t*  qh_base = out.data() + total_blocks * 128;
        int8_t*   sc_base = (int8_t*)(out.data() + total_blocks * 192);
        uint16_t* d_base  = (uint16_t*)(out.data() + total_blocks * 208);
        const block_q6_K* sb = (const block_q6_K*)src;
        for (int r = 0; r < r_cnt; r++) {
            const block_q6_K* srow = sb + (size_t)(r0 + r) * full_nb + c0_nb;
            size_t row_idx = (size_t)r * nb;
            for (int ib = 0; ib < nb; ib++) {
                size_t idx = row_idx + ib;
                memcpy(ql_base + idx * 128, srow[ib].ql, 128);
                memcpy(qh_base + idx * 64,  srow[ib].qh, 64);
                memcpy(sc_base + idx * 16,  srow[ib].scales, 16);
                d_base[idx] = srow[ib].d;
            }
        }
    }
}

// Concatenate 2 or 3 same-type row-sharded matrices (e.g., Wq + Wk [+ Wv]) into ONE SoA RepackedMat!
struct MatSliceSrc {
    const void* ptr;
    int r0;
    int r_cnt;
};

static inline void repack_concat_rows_shard(
    const MatSliceSrc* slices, int n_slices, uint32_t type, int cols,
    std::vector<uint8_t>& out)
{
    int nb = cols >> 8;
    int total_rows = 0;
    for (int s = 0; s < n_slices; s++) total_rows += slices[s].r_cnt;
    size_t total_blocks = (size_t)total_rows * (size_t)nb;

    if (type == GGML_TYPE_Q4_K) {
        out.resize(total_blocks * sizeof(block_q4_K));
        uint8_t*  qs_base  = out.data();
        uint32_t* hdr_base = (uint32_t*)(out.data() + total_blocks * 128);
        size_t dst_row = 0;
        for (int s = 0; s < n_slices; s++) {
            const block_q4_K* sb = (const block_q4_K*)slices[s].ptr;
            for (int r = 0; r < slices[s].r_cnt; r++) {
                const block_q4_K* srow = sb + (size_t)(slices[s].r0 + r) * nb;
                size_t row_idx = dst_row * nb;
                for (int ib = 0; ib < nb; ib++) {
                    size_t idx = row_idx + ib;
                    pack_q4_k_block_soa(&srow[ib], qs_base + idx * 128, hdr_base + idx * 4);
                }
                dst_row++;
            }
        }
    } else {
        out.resize(total_blocks * sizeof(block_q6_K));
        uint8_t*  ql_base = out.data();
        uint8_t*  qh_base = out.data() + total_blocks * 128;
        int8_t*   sc_base = (int8_t*)(out.data() + total_blocks * 192);
        uint16_t* d_base  = (uint16_t*)(out.data() + total_blocks * 208);
        size_t dst_row = 0;
        for (int s = 0; s < n_slices; s++) {
            const block_q6_K* sb = (const block_q6_K*)slices[s].ptr;
            for (int r = 0; r < slices[s].r_cnt; r++) {
                const block_q6_K* srow = sb + (size_t)(slices[s].r0 + r) * nb;
                size_t row_idx = dst_row * nb;
                for (int ib = 0; ib < nb; ib++) {
                    size_t idx = row_idx + ib;
                    memcpy(ql_base + idx * 128, srow[ib].ql, 128);
                    memcpy(qh_base + idx * 64,  srow[ib].qh, 64);
                    memcpy(sc_base + idx * 16,  srow[ib].scales, 16);
                    d_base[idx] = srow[ib].d;
                }
                dst_row++;
            }
        }
    }
}
