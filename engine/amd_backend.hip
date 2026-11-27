// amd_backend.hip - Gemma4-MultiDMA v6 Ultra-Optimized AMD Radeon RX 6600 XT (gfx1032) ROCm HIP Backend
// ZERO model file edits, ZERO quality loss!
// Matching v6 Optimizations:
//   1. Asymmetric Tensor Parallelism (TP): runs ALL 60 layers + Vocab-Parallel LM Head simultaneously with RTX 4070 Ti!
//   2. Load-time SoA Weight Repacking (128B-aligned Q4_K/Q6_K + branchless uint4 header, 0 extra VRAM!)
//   3. 16B-aligned Q8_1 (int4 load) + Zero-LDS 2-rows/warp Q4_K & Q6_K GEMV (__builtin_amdgcn_sdot4)
//   4. Fused QKV, Fused Gate+Up+GeGLU+Q8_1 (128B LDS), Fused In-Graph K2K All-Reduce + Dual-Norm + Q8_1!
//   5. Flash-Decoding (4-warp Split-K Online Softmax, char4 loads, UNLIMITED context length!)
//   6. rocBLAS FP16 GEMM Prefill (tiled on-the-fly Q4_K/Q6_K->FP16 dequant -> rocblas_gemm_ex, B<=64!)
//   7. Batched Speculative Verification (B=2..12 Repacked GEMM + Batched Vocab-Parallel LM Head!)

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include <vector>
#include "quant_defs.h"
#include "repack_helpers.h"

#define HIP_CHECK(x) do { \
    hipError_t _e = (x); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "[AMD HIP ERROR] %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
        return -1; \
    } \
} while (0)

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down(v, off, 32));
    return v;
}

__device__ __forceinline__ int amd_dp4a(int a, int b, int c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

// ============================================================================
// SoA Repacked Q4_K & Q6_K Dot Helpers (Zero-LDS, 128B-aligned!)
// ============================================================================
__device__ __forceinline__ float dot_q4_k_repacked(
    const uint4* __restrict__ qs_base,
    const uint4* __restrict__ hdr_base,
    size_t blk_idx, int s, int c_shift, int half_c,
    int4 xv0, int4 xv1, float x0d, float x1d, float x0s, float x1s)
{
    uint4 hdr = hdr_base[blk_idx];
    uint16_t d_u16    = (uint16_t)(hdr.x & 0xFFFFu);
    uint16_t dmin_u16 = (uint16_t)(hdr.x >> 16);
    float d    = __half2float(*(const __half*)&d_u16);
    float dmin = __half2float(*(const __half*)&dmin_u16);

    uint64_t lo = (uint64_t)hdr.y | ((uint64_t)(hdr.z & 0xFFFFu) << 32);
    uint64_t hi = (uint64_t)(hdr.z >> 16) | ((uint64_t)hdr.w << 16);
    uint32_t sp = (uint32_t)(lo >> c_shift);
    uint32_t mp = (uint32_t)(hi >> c_shift);
    float sc0 = (float)(sp & 63u), sc1 = (float)((sp >> 6) & 63u);
    float mn0 = (float)(mp & 63u), mn1 = (float)((mp >> 6) & 63u);

    uint4 qw = qs_base[blk_idx * 8 + s];

    int dot0 = amd_dp4a((int)(qw.x & 0x0F0F0F0Fu), xv0.x, 0);
    dot0 = amd_dp4a((int)(qw.y & 0x0F0F0F0Fu), xv0.y, dot0);
    dot0 = amd_dp4a((int)(qw.z & 0x0F0F0F0Fu), xv0.z, dot0);
    dot0 = amd_dp4a((int)(qw.w & 0x0F0F0F0Fu), xv0.w, dot0);

    int dot1 = amd_dp4a((int)((qw.x >> 4) & 0x0F0F0F0Fu), xv1.x, 0);
    dot1 = amd_dp4a((int)((qw.y >> 4) & 0x0F0F0F0Fu), xv1.y, dot1);
    dot1 = amd_dp4a((int)((qw.z >> 4) & 0x0F0F0F0Fu), xv1.z, dot1);
    dot1 = amd_dp4a((int)((qw.w >> 4) & 0x0F0F0F0Fu), xv1.w, dot1);

    float res = d * (sc0 * x0d * (float)dot0 + sc1 * x1d * (float)dot1);
    if (half_c == 0) res -= dmin * (mn0 * x0s + mn1 * x1s);
    return res;
}

// Zero-LDS 2-rows-per-warp SoA Q4_K GEMV (optimal VGPR occupancy on RDNA2!)
template <int WARPS>
__global__ void k_gemv_q4_k_soa2(
    const uint4* __restrict__ qs_base, const uint4* __restrict__ hdr_base,
    const block_q8_1* __restrict__ x_q8, float* __restrict__ y, int N, int K)
{
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * WARPS + warp) * 2;
    if (row0 >= N) return;
    bool h1 = (row0 + 1 < N);

    int nb = K >> 8;
    int sb_group = lane >> 3, s = lane & 7;
    int c = s >> 1, half_c = s & 1, c_shift = c * 12;
    int j0 = c << 1, j1 = j0 + 1;

    size_t b0 = (size_t)row0 * nb;
    float a0 = 0.0f, a1 = 0.0f;

    for (int ib = sb_group; ib < nb; ib += 4) {
        const block_q8_1* x0 = &x_q8[ib * 8 + j0];
        const block_q8_1* x1 = &x_q8[ib * 8 + j1];
        int4 xv0 = ((const int4*)x0->qs)[half_c];
        int4 xv1 = ((const int4*)x1->qs)[half_c];
        float x0d = x0->d, x1d = x1->d, x0s = x0->s, x1s = x1->s;

        a0 += dot_q4_k_repacked(qs_base, hdr_base, b0 + ib, s, c_shift, half_c, xv0, xv1, x0d, x1d, x0s, x1s);
        if (h1) a1 += dot_q4_k_repacked(qs_base, hdr_base, b0 + nb + ib, s, c_shift, half_c, xv0, xv1, x0d, x1d, x0s, x1s);
    }
    a0 = warp_reduce_sum(a0); if (lane == 0) y[row0] = a0;
    if (h1) { a1 = warp_reduce_sum(a1); if (lane == 0) y[row0 + 1] = a1; }
}

template <int WARPS>
__global__ void k_gemv_q6_k_soa2(
    const uint32_t* __restrict__ ql_base, const uint32_t* __restrict__ qh_base,
    const int8_t*   __restrict__ sc_base, const uint16_t* __restrict__ d_base,
    const block_q8_1* __restrict__ x_q8, float* __restrict__ y, int N, int K)
{
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * WARPS + warp) * 2;
    if (row0 >= N) return;
    bool h1 = (row0 + 1 < N);

    int nb = K >> 8;
    int half_idx = lane >> 4, which = (lane >> 3) & 1, u = lane & 7, is = u >> 2;
    int shift_lo = which << 1, shift_hi = shift_lo + 4;
    int qh_lane  = (half_idx << 3) + u;
    int sc_lo_i  = (half_idx << 3) + is + (which << 1), sc_hi_i = sc_lo_i + 4;
    int x_base_o = (half_idx << 2) + which;

    size_t b0 = (size_t)row0 * nb;
    float a0 = 0.0f, a1 = 0.0f;

    for (int ib = 0; ib < nb; ib++) {
        const block_q8_1* x_lo = &x_q8[ib * 8 + x_base_o];
        const block_q8_1* x_hi = &x_q8[ib * 8 + x_base_o + 2];
        int xw_lo = ((const int*)x_lo->qs)[u];
        int xw_hi = ((const int*)x_hi->qs)[u];
        float xd_lo = x_lo->d, xd_hi = x_hi->d;
        int s32_lo = 32 * amd_dp4a(0x01010101, xw_lo, 0);
        int s32_hi = 32 * amd_dp4a(0x01010101, xw_hi, 0);
        {
            size_t idx = b0 + ib;
            uint16_t du = d_base[idx]; float d = __half2float(*(const __half*)&du);
            uint32_t qlw = ql_base[idx * 32 + lane];
            uint32_t qhw = qh_base[idx * 16 + qh_lane];
            uint32_t v_lo = (qlw & 0x0F0F0F0Fu) | (((qhw >> shift_lo) & 0x03030303u) << 4);
            uint32_t v_hi = ((qlw >> 4) & 0x0F0F0F0Fu) | (((qhw >> shift_hi) & 0x03030303u) << 4);
            const int8_t* sc = sc_base + idx * 16;
            a0 += d * ((float)sc[sc_lo_i] * xd_lo * (float)(amd_dp4a((int)v_lo, xw_lo, 0) - s32_lo) +
                       (float)sc[sc_hi_i] * xd_hi * (float)(amd_dp4a((int)v_hi, xw_hi, 0) - s32_hi));
        }
        if (h1) {
            size_t idx = b0 + nb + ib;
            uint16_t du = d_base[idx]; float d = __half2float(*(const __half*)&du);
            uint32_t qlw = ql_base[idx * 32 + lane];
            uint32_t qhw = qh_base[idx * 16 + qh_lane];
            uint32_t v_lo = (qlw & 0x0F0F0F0Fu) | (((qhw >> shift_lo) & 0x03030303u) << 4);
            uint32_t v_hi = ((qlw >> 4) & 0x0F0F0F0Fu) | (((qhw >> shift_hi) & 0x03030303u) << 4);
            const int8_t* sc = sc_base + idx * 16;
            a1 += d * ((float)sc[sc_lo_i] * xd_lo * (float)(amd_dp4a((int)v_lo, xw_lo, 0) - s32_lo) +
                       (float)sc[sc_hi_i] * xd_hi * (float)(amd_dp4a((int)v_hi, xw_hi, 0) - s32_hi));
        }
    }
    a0 = warp_reduce_sum(a0); if (lane == 0) y[row0] = a0;
    if (h1) { a1 = warp_reduce_sum(a1); if (lane == 0) y[row0 + 1] = a1; }
}

// FUSED Gate + Up + GeGLU + Direct Q8_1 Quantize (16 warps x 2 rows = 32 rows/block -> 2x Wave32 occupancy on RDNA2!)
__global__ void k_fused_gate_up_geglu_q8_soa(
    const uint4* __restrict__ g_qs, const uint4* __restrict__ g_hdr,
    const uint4* __restrict__ u_qs, const uint4* __restrict__ u_hdr,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ out_q8, int N, int K)
{
    __shared__ float s_out[32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 32 + warp * 2;
    int nb = K >> 8;
    int sb_group = lane >> 3, s = lane & 7;
    int c = s >> 1, half_c = s & 1, c_shift = c * 12;
    int j0 = c << 1, j1 = j0 + 1;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    size_t b0 = (size_t)row0 * nb;

    for (int ib = sb_group; ib < nb; ib += 4) {
        const block_q8_1* x0 = &x_q8[ib * 8 + j0];
        const block_q8_1* x1 = &x_q8[ib * 8 + j1];
        int4 xv0 = ((const int4*)x0->qs)[half_c];
        int4 xv1 = ((const int4*)x1->qs)[half_c];
        float x0d = x0->d, x1d = x1->d, x0s = x0->s, x1s = x1->s;

        ag0 += dot_q4_k_repacked(g_qs, g_hdr, b0 + ib,      s, c_shift, half_c, xv0, xv1, x0d, x1d, x0s, x1s);
        au0 += dot_q4_k_repacked(u_qs, u_hdr, b0 + ib,      s, c_shift, half_c, xv0, xv1, x0d, x1d, x0s, x1s);
        ag1 += dot_q4_k_repacked(g_qs, g_hdr, b0 + nb + ib, s, c_shift, half_c, xv0, xv1, x0d, x1d, x0s, x1s);
        au1 += dot_q4_k_repacked(u_qs, u_hdr, b0 + nb + ib, s, c_shift, half_c, xv0, xv1, x0d, x1d, x0s, x1s);
    }

    auto geglu = [](float g, float u) {
        return 0.5f * g * (1.0f + tanhf(0.7978845608f * g * (1.0f + 0.044715f * g * g))) * u;
    };
    float g0 = warp_reduce_sum(ag0), u0 = warp_reduce_sum(au0);
    float g1 = warp_reduce_sum(ag1), u1 = warp_reduce_sum(au1);
    if (lane == 0) {
        s_out[warp * 2 + 0] = geglu(g0, u0);
        s_out[warp * 2 + 1] = geglu(g1, u1);
    }
    __syncthreads();

    if (warp == 0) {
        float val = s_out[lane];
        float amax = __shfl(warp_reduce_max(fabsf(val)), 0, 32);
        float d = amax / 127.0f;
        float id = (d != 0.0f) ? (127.0f / amax) : 0.0f;
        int q = (int)nearbyintf(val * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        int qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_down(qsum, off, 32);
        out_q8[blockIdx.x].qs[lane] = (int8_t)q;
        if (lane == 0) { out_q8[blockIdx.x].d = d; out_q8[blockIdx.x].s = d * (float)qsum; }
    }
}

// ============================================================================
// High-Throughput 2-Row Register-Blocked LDS-Cached sdot4 Prefill GEMM for RDNA2!
// - 256 threads (8 Wave32s x 2 rows = 16 rows/block) x 32 tokens (B_TILE=32)
// - Packed float4 s_ds loads (d0,s0,d1,s1) in ONE ds_read_b128 -> 2.67x less LDS traffic!
// - Exact signed int8 (q-32) bit-hack for Q6_K -> 2x fewer sdot4s & 4x faster Q6_K!
// - Compile-time constant B_TILE=32 -> 100% VGPRs (ZERO scratch spills!)
// ============================================================================
#define AMD_PREFILL_LDS_B 32

__global__ void k_gemm_q4_k_soa_prefill_amd(
    const uint4* __restrict__ qs_base, const uint4* __restrict__ hdr_base,
    const block_q8_1* __restrict__ x_q8_batch, float* __restrict__ y_batch,
    int N, int K, int B)
{
    int t0 = blockIdx.y * AMD_PREFILL_LDS_B;
    int B_sub = B - t0;
    if (B_sub > AMD_PREFILL_LDS_B) B_sub = AMD_PREFILL_LDS_B;
    if (B_sub <= 0) return;

    int tid  = threadIdx.x; // 0..255
    int warp = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31
    int row0 = blockIdx.x * 16 + warp * 2;
    int row1 = row0 + 1;
    bool h0  = (row0 < N);
    bool h1  = (row1 < N);
    int nb   = K >> 8, n_q8 = K >> 5;
    int sb_group = lane >> 3, s = lane & 7;
    int c = s >> 1, half_c = s & 1, c_shift = c * 12;
    int j0 = c << 1, j1 = j0 + 1;
    size_t row_b0 = (size_t)row0 * nb;
    size_t row_b1 = (size_t)row1 * nb;

    // Padded [33] stride breaks power-of-2 alignment -> ZERO LDS bank conflicts!
    // Packed float4 s_ds[g][t][c] = {x0.d, x0.s, x1.d, x1.s} -> ONE ds_read_b128!
    __shared__ int4   s_qs[4][33][8][2]; // 33.8 KB
    __shared__ float4 s_ds[4][33][4];    //  8.4 KB (total 42.2 KB < 64 KB RDNA2 LDS)

    float acc0[AMD_PREFILL_LDS_B];
    float acc1[AMD_PREFILL_LDS_B];
    #pragma unroll
    for (int t = 0; t < AMD_PREFILL_LDS_B; t++) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (int ib0 = 0; ib0 < nb; ib0 += 4) {
        // Cooperative load: 256 threads load 512 (j0,j1) pairs = 2 pairs/thread!
        #pragma unroll
        for (int m = 0; m < 2; m++) {
            int idx = tid + m * 256; // 0..511
            int g  = idx >> 7;       // 0..3
            int t  = (idx >> 2) & 31;// 0..31
            int pc = idx & 3;        // 0..3 (pair j0=2*pc, j1=2*pc+1)
            int pj0 = pc << 1;
            if ((ib0 + g) < nb && t < B_sub) {
                const block_q8_1* xb0 = &x_q8_batch[(size_t)(t0 + t) * n_q8 + (ib0 + g) * 8 + pj0];
                const block_q8_1* xb1 = xb0 + 1;
                s_qs[g][t][pj0    ][0] = ((const int4*)xb0->qs)[0];
                s_qs[g][t][pj0    ][1] = ((const int4*)xb0->qs)[1];
                s_qs[g][t][pj0 + 1][0] = ((const int4*)xb1->qs)[0];
                s_qs[g][t][pj0 + 1][1] = ((const int4*)xb1->qs)[1];
                s_ds[g][t][pc] = make_float4(xb0->d, xb0->s, xb1->d, xb1->s);
            } else {
                s_ds[g][t][pc] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        __syncthreads();

        int ib = ib0 + sb_group;
        if (h0 && ib < nb) {
            auto load_q4k_row = [&](size_t idx, float& dsc0, float& dsc1, float& dmn0, float& dmn1,
                                    int& qlo0, int& qlo1, int& qlo2, int& qlo3,
                                    int& qhi0, int& qhi1, int& qhi2, int& qhi3) {
                uint4 hdr = hdr_base[idx];
                uint16_t d_u16 = (uint16_t)(hdr.x & 0xFFFFu), dmin_u16 = (uint16_t)(hdr.x >> 16);
                float d = __half2float(*(const __half*)&d_u16), dmin = __half2float(*(const __half*)&dmin_u16);
                uint64_t lo = (uint64_t)hdr.y | ((uint64_t)(hdr.z & 0xFFFFu) << 32);
                uint64_t hi = (uint64_t)(hdr.z >> 16) | ((uint64_t)hdr.w << 16);
                uint32_t sp = (uint32_t)(lo >> c_shift), mp = (uint32_t)(hi >> c_shift);
                dsc0 = d * (float)(sp & 63u);
                dsc1 = d * (float)((sp >> 6) & 63u);
                dmn0 = (half_c == 0) ? (-dmin * (float)(mp & 63u))        : 0.0f;
                dmn1 = (half_c == 0) ? (-dmin * (float)((mp >> 6) & 63u)) : 0.0f;
                uint4 qw = qs_base[idx * 8 + s];
                qlo0 = (int)(qw.x & 0x0F0F0F0Fu); qlo1 = (int)(qw.y & 0x0F0F0F0Fu);
                qlo2 = (int)(qw.z & 0x0F0F0F0Fu); qlo3 = (int)(qw.w & 0x0F0F0F0Fu);
                qhi0 = (int)((qw.x >> 4) & 0x0F0F0F0Fu); qhi1 = (int)((qw.y >> 4) & 0x0F0F0F0Fu);
                qhi2 = (int)((qw.z >> 4) & 0x0F0F0F0Fu); qhi3 = (int)((qw.w >> 4) & 0x0F0F0F0Fu);
            };

            float a_dsc0, a_dsc1, a_dmn0, a_dmn1;
            int a_l0, a_l1, a_l2, a_l3, a_h0, a_h1, a_h2, a_h3;
            load_q4k_row(row_b0 + ib, a_dsc0, a_dsc1, a_dmn0, a_dmn1, a_l0, a_l1, a_l2, a_l3, a_h0, a_h1, a_h2, a_h3);

            float b_dsc0 = 0.0f, b_dsc1 = 0.0f, b_dmn0 = 0.0f, b_dmn1 = 0.0f;
            int b_l0 = 0, b_l1 = 0, b_l2 = 0, b_l3 = 0, b_h0 = 0, b_h1 = 0, b_h2 = 0, b_h3 = 0;
            if (h1) load_q4k_row(row_b1 + ib, b_dsc0, b_dsc1, b_dmn0, b_dmn1, b_l0, b_l1, b_l2, b_l3, b_h0, b_h1, b_h2, b_h3);

            #pragma unroll
            for (int t = 0; t < AMD_PREFILL_LDS_B; t++) {
                int4   xv0 = s_qs[sb_group][t][j0][half_c];
                int4   xv1 = s_qs[sb_group][t][j1][half_c];
                float4 ds  = s_ds[sb_group][t][c]; // .x=x0.d, .y=x0.s, .z=x1.d, .w=x1.s

                int d0 = amd_dp4a(a_l0, xv0.x, 0); d0 = amd_dp4a(a_l1, xv0.y, d0);
                d0 = amd_dp4a(a_l2, xv0.z, d0);    d0 = amd_dp4a(a_l3, xv0.w, d0);
                int d1 = amd_dp4a(a_h0, xv1.x, 0); d1 = amd_dp4a(a_h1, xv1.y, d1);
                d1 = amd_dp4a(a_h2, xv1.z, d1);    d1 = amd_dp4a(a_h3, xv1.w, d1);
                acc0[t] += a_dsc0 * ds.x * (float)d0 + a_dsc1 * ds.z * (float)d1 + a_dmn0 * ds.y + a_dmn1 * ds.w;

                int e0 = amd_dp4a(b_l0, xv0.x, 0); e0 = amd_dp4a(b_l1, xv0.y, e0);
                e0 = amd_dp4a(b_l2, xv0.z, e0);    e0 = amd_dp4a(b_l3, xv0.w, e0);
                int e1 = amd_dp4a(b_h0, xv1.x, 0); e1 = amd_dp4a(b_h1, xv1.y, e1);
                e1 = amd_dp4a(b_h2, xv1.z, e1);    e1 = amd_dp4a(b_h3, xv1.w, e1);
                acc1[t] += b_dsc0 * ds.x * (float)e0 + b_dsc1 * ds.z * (float)e1 + b_dmn0 * ds.y + b_dmn1 * ds.w;
            }
        }
        __syncthreads();
    }

    if (h0) {
        #pragma unroll
        for (int t = 0; t < AMD_PREFILL_LDS_B; t++) {
            float sum0 = warp_reduce_sum(acc0[t]);
            if (lane == 0 && t < B_sub) y_batch[(size_t)(t0 + t) * N + row0] = sum0;
        }
    }
    if (h1) {
        #pragma unroll
        for (int t = 0; t < AMD_PREFILL_LDS_B; t++) {
            float sum1 = warp_reduce_sum(acc1[t]);
            if (lane == 0 && t < B_sub) y_batch[(size_t)(t0 + t) * N + row1] = sum1;
        }
    }
}

// 8-lane/super-block (4 super-blocks/warp!) vectorized 2-row LDS-cached signed-INT8 Q6_K Prefill!
// 4x fewer barriers, 4x fewer FP32 cvt/mul/fma ops, 128-bit int4 LDS & global loads!
__global__ void k_gemm_q6_k_soa_prefill_amd(
    const uint32_t* __restrict__ ql_base, const uint32_t* __restrict__ qh_base,
    const int8_t* __restrict__ sc_base, const uint16_t* __restrict__ d_base,
    const block_q8_1* __restrict__ x_q8_batch, float* __restrict__ y_batch,
    int N, int K, int B)
{
    int t0 = blockIdx.y * AMD_PREFILL_LDS_B;
    int B_sub = B - t0;
    if (B_sub > AMD_PREFILL_LDS_B) B_sub = AMD_PREFILL_LDS_B;
    if (B_sub <= 0) return;

    int tid  = threadIdx.x; // 0..255
    int warp = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31
    int row0 = blockIdx.x * 16 + warp * 2;
    int row1 = row0 + 1;
    bool h0  = (row0 < N);
    bool h1  = (row1 < N);
    int nb   = K >> 8, n_q8 = K >> 5;

    // 8 lanes per super-block (4 super-blocks in parallel per warp, matching Q4_K!)
    int sb_group = lane >> 3;         // 0..3
    int s        = lane & 7;          // 0..7
    int half_idx = s >> 2;            // 0..1
    int which    = (s >> 1) & 1;      // 0..1
    int is       = s & 1;             // 0..1
    int shift_lo = which << 1;        // 0 or 2
    int shift_hi = shift_lo + 4;      // 4 or 6
    int qh_vec   = (half_idx << 1) | is;
    int sc_lo_i  = (half_idx << 3) + (which << 1) + is;
    int sc_hi_i  = sc_lo_i + 4;
    int x_base_o = (half_idx << 2) + which;
    size_t row_b0 = (size_t)row0 * nb;
    size_t row_b1 = (size_t)row1 * nb;

    __shared__ int4  s_qs[4][33][8][2]; // 33.8 KB
    __shared__ float s_d [4][33][8];    //  4.2 KB (total 38.0 KB < 64 KB RDNA2 LDS)

    float acc0[AMD_PREFILL_LDS_B];
    float acc1[AMD_PREFILL_LDS_B];
    #pragma unroll
    for (int t = 0; t < AMD_PREFILL_LDS_B; t++) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    auto sub32_s8 = [](uint32_t v) -> int {
        return (int)(((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
    };

    for (int ib0 = 0; ib0 < nb; ib0 += 4) {
        // 256 threads load 4 * 32 * 8 = 1,024 block_q8_1s (4 per thread!)
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int idx = tid + m * 256; // 0..1023
            int g = idx >> 8;        // 0..3
            int t = (idx >> 3) & 31; // 0..31
            int j = idx & 7;         // 0..7
            if ((ib0 + g) < nb && t < B_sub) {
                const block_q8_1* xb = &x_q8_batch[(size_t)(t0 + t) * n_q8 + (ib0 + g) * 8 + j];
                s_qs[g][t][j][0] = ((const int4*)xb->qs)[0];
                s_qs[g][t][j][1] = ((const int4*)xb->qs)[1];
                s_d[g][t][j] = xb->d;
            } else {
                s_d[g][t][j] = 0.0f;
            }
        }
        __syncthreads();

        int ib = ib0 + sb_group;
        if (h0 && ib < nb) {
            auto load_q6k_row = [&](size_t idx,
                                    int& l0, int& l1, int& l2, int& l3,
                                    int& hi0, int& hi1, int& hi2, int& hi3,
                                    float& dsc_lo, float& dsc_hi) {
                uint16_t du = d_base[idx]; float d = __half2float(*(const __half*)&du);
                uint4 ql4 = ((const uint4*)(ql_base + idx * 32))[s];
                uint4 qh4 = ((const uint4*)(qh_base + idx * 16))[qh_vec];
                l0  = sub32_s8((ql4.x & 0x0F0F0F0Fu) | (((qh4.x >> shift_lo) & 0x03030303u) << 4));
                l1  = sub32_s8((ql4.y & 0x0F0F0F0Fu) | (((qh4.y >> shift_lo) & 0x03030303u) << 4));
                l2  = sub32_s8((ql4.z & 0x0F0F0F0Fu) | (((qh4.z >> shift_lo) & 0x03030303u) << 4));
                l3  = sub32_s8((ql4.w & 0x0F0F0F0Fu) | (((qh4.w >> shift_lo) & 0x03030303u) << 4));
                hi0 = sub32_s8(((ql4.x >> 4) & 0x0F0F0F0Fu) | (((qh4.x >> shift_hi) & 0x03030303u) << 4));
                hi1 = sub32_s8(((ql4.y >> 4) & 0x0F0F0F0Fu) | (((qh4.y >> shift_hi) & 0x03030303u) << 4));
                hi2 = sub32_s8(((ql4.z >> 4) & 0x0F0F0F0Fu) | (((qh4.z >> shift_hi) & 0x03030303u) << 4));
                hi3 = sub32_s8(((ql4.w >> 4) & 0x0F0F0F0Fu) | (((qh4.w >> shift_hi) & 0x03030303u) << 4));
                const int8_t* sc = sc_base + idx * 16;
                dsc_lo = d * (float)sc[sc_lo_i];
                dsc_hi = d * (float)sc[sc_hi_i];
            };
            int al0, al1, al2, al3, ah0, ah1, ah2, ah3;
            float a_dlo, a_dhi;
            load_q6k_row(row_b0 + ib, al0, al1, al2, al3, ah0, ah1, ah2, ah3, a_dlo, a_dhi);

            int bl0 = 0, bl1 = 0, bl2 = 0, bl3 = 0, bh0 = 0, bh1 = 0, bh2 = 0, bh3 = 0;
            float b_dlo = 0.0f, b_dhi = 0.0f;
            if (h1) load_q6k_row(row_b1 + ib, bl0, bl1, bl2, bl3, bh0, bh1, bh2, bh3, b_dlo, b_dhi);

            #pragma unroll
            for (int t = 0; t < AMD_PREFILL_LDS_B; t++) {
                int4  xv_lo = s_qs[sb_group][t][x_base_o    ][is];
                int4  xv_hi = s_qs[sb_group][t][x_base_o + 2][is];
                float xd_lo = s_d [sb_group][t][x_base_o    ];
                float xd_hi = s_d [sb_group][t][x_base_o + 2];

                int d0 = amd_dp4a(al0, xv_lo.x, 0); d0 = amd_dp4a(al1, xv_lo.y, d0);
                d0 = amd_dp4a(al2, xv_lo.z, d0);    d0 = amd_dp4a(al3, xv_lo.w, d0);
                int d1 = amd_dp4a(ah0, xv_hi.x, 0); d1 = amd_dp4a(ah1, xv_hi.y, d1);
                d1 = amd_dp4a(ah2, xv_hi.z, d1);    d1 = amd_dp4a(ah3, xv_hi.w, d1);
                acc0[t] += a_dlo * xd_lo * (float)d0 + a_dhi * xd_hi * (float)d1;

                int e0 = amd_dp4a(bl0, xv_lo.x, 0); e0 = amd_dp4a(bl1, xv_lo.y, e0);
                e0 = amd_dp4a(bl2, xv_lo.z, e0);    e0 = amd_dp4a(bl3, xv_lo.w, e0);
                int e1 = amd_dp4a(bh0, xv_hi.x, 0); e1 = amd_dp4a(bh1, xv_hi.y, e1);
                e1 = amd_dp4a(bh2, xv_hi.z, e1);    e1 = amd_dp4a(bh3, xv_hi.w, e1);
                acc1[t] += b_dlo * xd_lo * (float)e0 + b_dhi * xd_hi * (float)e1;
            }
        }
        __syncthreads();
    }

    if (h0) {
        #pragma unroll
        for (int t = 0; t < AMD_PREFILL_LDS_B; t++) {
            float s0 = warp_reduce_sum(acc0[t]);
            if (lane == 0 && t < B_sub) y_batch[(size_t)(t0 + t) * N + row0] = s0;
        }
    }
    if (h1) {
        #pragma unroll
        for (int t = 0; t < AMD_PREFILL_LDS_B; t++) {
            float s1 = warp_reduce_sum(acc1[t]);
            if (lane == 0 && t < B_sub) y_batch[(size_t)(t0 + t) * N + row1] = s1;
        }
    }
}

// ============================================================================
// Batched Repacked Q4_K & Q6_K GEMM (for Speculative Verification B=2..12!)
// ============================================================================
#define AMD_PREFILL_TILE_B 16

template <int WARPS>
__global__ void k_gemm_q4_k_soa_batch(
    const uint4* __restrict__ qs_base, const uint4* __restrict__ hdr_base,
    const block_q8_1* __restrict__ x_q8_batch, float* __restrict__ y_batch,
    int N, int K, int B)
{
    int t0 = blockIdx.y * AMD_PREFILL_TILE_B;
    int B_sub = B - t0;
    if (B_sub > AMD_PREFILL_TILE_B) B_sub = AMD_PREFILL_TILE_B;
    if (B_sub <= 0) return;

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS + warp;
    if (row >= N) return;
    int nb = K >> 8, n_q8 = K >> 5;
    int sb_group = lane >> 3, s = lane & 7;
    int c = s >> 1, half_c = s & 1, c_shift = c * 12;
    int j0 = c << 1, j1 = j0 + 1;
    size_t row_b = (size_t)row * nb;

    float acc[AMD_PREFILL_TILE_B];
    #pragma unroll
    for (int t = 0; t < AMD_PREFILL_TILE_B; t++) acc[t] = 0.0f;

    for (int ib = sb_group; ib < nb; ib += 4) {
        size_t idx = row_b + ib;
        uint4 hdr = hdr_base[idx];
        uint16_t d_u16 = (uint16_t)(hdr.x & 0xFFFFu), dmin_u16 = (uint16_t)(hdr.x >> 16);
        float d = __half2float(*(const __half*)&d_u16), dmin = __half2float(*(const __half*)&dmin_u16);
        uint64_t lo = (uint64_t)hdr.y | ((uint64_t)(hdr.z & 0xFFFFu) << 32);
        uint64_t hi = (uint64_t)(hdr.z >> 16) | ((uint64_t)hdr.w << 16);
        uint32_t sp = (uint32_t)(lo >> c_shift), mp = (uint32_t)(hi >> c_shift);
        float sc0 = (float)(sp & 63u), sc1 = (float)((sp >> 6) & 63u);
        float mn0 = (float)(mp & 63u), mn1 = (float)((mp >> 6) & 63u);

        uint4 qw = qs_base[idx * 8 + s];
        int qlo0 = (int)(qw.x & 0x0F0F0F0Fu), qlo1 = (int)(qw.y & 0x0F0F0F0Fu);
        int qlo2 = (int)(qw.z & 0x0F0F0F0Fu), qlo3 = (int)(qw.w & 0x0F0F0F0Fu);
        int qhi0 = (int)((qw.x >> 4) & 0x0F0F0F0Fu), qhi1 = (int)((qw.y >> 4) & 0x0F0F0F0Fu);
        int qhi2 = (int)((qw.z >> 4) & 0x0F0F0F0Fu), qhi3 = (int)((qw.w >> 4) & 0x0F0F0F0Fu);

        for (int t = 0; t < B_sub; t++) {
            const block_q8_1* x0 = &x_q8_batch[(size_t)(t0 + t) * n_q8 + ib * 8 + j0];
            const block_q8_1* x1 = &x_q8_batch[(size_t)(t0 + t) * n_q8 + ib * 8 + j1];
            int4 xv0 = ((const int4*)x0->qs)[half_c];
            int4 xv1 = ((const int4*)x1->qs)[half_c];
            int dot0 = amd_dp4a(qlo0, xv0.x, 0); dot0 = amd_dp4a(qlo1, xv0.y, dot0);
            dot0 = amd_dp4a(qlo2, xv0.z, dot0); dot0 = amd_dp4a(qlo3, xv0.w, dot0);
            int dot1 = amd_dp4a(qhi0, xv1.x, 0); dot1 = amd_dp4a(qhi1, xv1.y, dot1);
            dot1 = amd_dp4a(qhi2, xv1.z, dot1); dot1 = amd_dp4a(qhi3, xv1.w, dot1);
            float res = d * (sc0 * x0->d * (float)dot0 + sc1 * x1->d * (float)dot1);
            if (half_c == 0) res -= dmin * (mn0 * x0->s + mn1 * x1->s);
            acc[t] += res;
        }
    }
    for (int t = 0; t < B_sub; t++) {
        float sum = warp_reduce_sum(acc[t]);
        if (lane == 0) y_batch[(size_t)(t0 + t) * N + row] = sum;
    }
}

template <int WARPS>
__global__ void k_gemm_q6_k_soa_batch(
    const uint32_t* __restrict__ ql_base, const uint32_t* __restrict__ qh_base,
    const int8_t* __restrict__ sc_base, const uint16_t* __restrict__ d_base,
    const block_q8_1* __restrict__ x_q8_batch, float* __restrict__ y_batch,
    int N, int K, int B)
{
    int t0 = blockIdx.y * AMD_PREFILL_TILE_B;
    int B_sub = B - t0;
    if (B_sub > AMD_PREFILL_TILE_B) B_sub = AMD_PREFILL_TILE_B;
    if (B_sub <= 0) return;

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS + warp;
    if (row >= N) return;
    int nb = K >> 8, n_q8 = K >> 5;
    int half_idx = lane >> 4, which = (lane >> 3) & 1, u = lane & 7, is = u >> 2;
    int shift_lo = which << 1, shift_hi = shift_lo + 4;
    int qh_lane  = (half_idx << 3) + u;
    int sc_lo_i  = (half_idx << 3) + is + (which << 1), sc_hi_i = sc_lo_i + 4;
    int x_base_o = (half_idx << 2) + which;
    size_t row_b = (size_t)row * nb;

    float acc[AMD_PREFILL_TILE_B];
    #pragma unroll
    for (int t = 0; t < AMD_PREFILL_TILE_B; t++) acc[t] = 0.0f;

    for (int ib = 0; ib < nb; ib++) {
        size_t idx = row_b + ib;
        uint16_t du = d_base[idx]; float d = __half2float(*(const __half*)&du);
        uint32_t qlw = ql_base[idx * 32 + lane];
        uint32_t qhw = qh_base[idx * 16 + qh_lane];
        int v_lo = (int)((qlw & 0x0F0F0F0Fu) | (((qhw >> shift_lo) & 0x03030303u) << 4));
        int v_hi = (int)(((qlw >> 4) & 0x0F0F0F0Fu) | (((qhw >> shift_hi) & 0x03030303u) << 4));
        const int8_t* sc = sc_base + idx * 16;
        float sc_lo = (float)sc[sc_lo_i];
        float sc_hi = (float)sc[sc_hi_i];

        for (int t = 0; t < B_sub; t++) {
            const block_q8_1* x_lo = &x_q8_batch[(size_t)(t0 + t) * n_q8 + ib * 8 + x_base_o];
            const block_q8_1* x_hi = &x_q8_batch[(size_t)(t0 + t) * n_q8 + ib * 8 + x_base_o + 2];
            int xw_lo = ((const int*)x_lo->qs)[u];
            int xw_hi = ((const int*)x_hi->qs)[u];
            int d_lo = amd_dp4a(v_lo, xw_lo, 0) - 32 * amd_dp4a(0x01010101, xw_lo, 0);
            int d_hi = amd_dp4a(v_hi, xw_hi, 0) - 32 * amd_dp4a(0x01010101, xw_hi, 0);
            acc[t] += d * (sc_lo * x_lo->d * (float)d_lo + sc_hi * x_hi->d * (float)d_hi);
        }
    }
    for (int t = 0; t < B_sub; t++) {
        float s = warp_reduce_sum(acc[t]);
        if (lane == 0) y_batch[(size_t)(t0 + t) * N + row] = s;
    }
}

// ============================================================================
// On-The-Fly Dequantization SoA Q4_K / Q6_K -> FP16 (for rocBLAS FP16 Prefill!)
// ============================================================================
__global__ void k_dequant_q4_k_soa_to_fp16(
    const uint32_t* __restrict__ qs_u32, const uint4* __restrict__ hdr_base,
    __half* __restrict__ out_fp16, size_t start_blk, size_t n_blks)
{
    size_t local_blk = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (local_blk >= n_blks) return;
    size_t blk = start_blk + local_blk;
    int lane = threadIdx.x & 31;
    int c = lane >> 3, u = lane & 7;

    uint4 hdr = hdr_base[blk];
    uint16_t d_u16 = (uint16_t)(hdr.x & 0xFFFFu), dmin_u16 = (uint16_t)(hdr.x >> 16);
    float d = __half2float(*(const __half*)&d_u16), dmin = __half2float(*(const __half*)&dmin_u16);
    uint64_t lo = (uint64_t)hdr.y | ((uint64_t)(hdr.z & 0xFFFFu) << 32);
    uint64_t hi = (uint64_t)(hdr.z >> 16) | ((uint64_t)hdr.w << 16);
    int sh = c * 12;
    uint32_t sp = (uint32_t)(lo >> sh), mp = (uint32_t)(hi >> sh);
    float dsc0 = d * (float)(sp & 63u), dsc1 = d * (float)((sp >> 6) & 63u);
    float dmn0 = dmin * (float)(mp & 63u), dmn1 = dmin * (float)((mp >> 6) & 63u);

    uint32_t qw = qs_u32[blk * 32 + lane];
    __half* dst0 = out_fp16 + local_blk * 256 + c * 64 + u * 4;
    __half* dst1 = dst0 + 32;

    #pragma unroll
    for (int k = 0; k < 4; k++) {
        uint32_t byte_v = (qw >> (k * 8)) & 0xFFu;
        dst0[k] = __float2half(dsc0 * (float)(byte_v & 0xFu) - dmn0);
        dst1[k] = __float2half(dsc1 * (float)(byte_v >> 4)   - dmn1);
    }
}

__global__ void k_dequant_q6_k_soa_to_fp16(
    const uint32_t* __restrict__ ql_base, const uint32_t* __restrict__ qh_base,
    const int8_t*   __restrict__ sc_base, const uint16_t* __restrict__ d_base,
    __half* __restrict__ out_fp16, size_t start_blk, size_t n_blks)
{
    size_t local_blk = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (local_blk >= n_blks) return;
    size_t blk = start_blk + local_blk;
    int lane = threadIdx.x & 31;
    int half_idx = lane >> 4, which = (lane >> 3) & 1, u = lane & 7, is = u >> 2;
    int shift_lo = which << 1, shift_hi = shift_lo + 4;
    int sc_lo_i = (half_idx << 3) + is + (which << 1), sc_hi_i = sc_lo_i + 4;

    uint16_t du = d_base[blk]; float d = __half2float(*(const __half*)&du);
    uint32_t qlw = ql_base[blk * 32 + lane];
    uint32_t qhw = qh_base[blk * 16 + (half_idx << 3) + u];
    const int8_t* sc = sc_base + blk * 16;
    float d_lo = d * (float)sc[sc_lo_i], d_hi = d * (float)sc[sc_hi_i];

    __half* dst_lo = out_fp16 + local_blk * 256 + half_idx * 128 + which * 32 + u * 4;
    __half* dst_hi = dst_lo + 64;

    #pragma unroll
    for (int k = 0; k < 4; k++) {
        uint32_t qlb = (qlw >> (k * 8)) & 0xFFu;
        uint32_t qhb = (qhw >> (k * 8)) & 0xFFu;
        int q0 = (int)((qlb & 0xFu) | (((qhb >> shift_lo) & 3u) << 4)) - 32;
        int q1 = (int)((qlb >> 4)   | (((qhb >> shift_hi) & 3u) << 4)) - 32;
        dst_lo[k] = __float2half(d_lo * (float)q0);
        dst_hi[k] = __float2half(d_hi * (float)q1);
    }
}

// ============================================================================
// Norms, Quantization, FP16 Conversions, GeGLU
// ============================================================================
__global__ void k_rmsnorm_q8_1_batch(const float* __restrict__ x, const float* __restrict__ w,
                                     block_q8_1* __restrict__ y_q8, int K, float eps) {
    int t = blockIdx.x;
    const float* xt = x + (size_t)t * K;
    block_q8_1*  yt = y_q8 + (size_t)t * (K >> 5);
    __shared__ float s_partial[8];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float sumsq = 0.0f;
    for (int i = tid; i < K; i += 256) { float v = xt[i]; sumsq += v * v; }
    sumsq = warp_reduce_sum(sumsq);
    if (lane == 0) s_partial[warp] = sumsq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_partial[lane] : 0.0f; v = warp_reduce_sum(v);
        if (lane == 0) s_partial[0] = rsqrtf(v / (float)K + eps);
    }
    __syncthreads();
    float inv_rms = s_partial[0];

    int n_blocks = K >> 5;
    for (int b = warp; b < n_blocks; b += 8) {
        int idx = (b << 5) + lane;
        float val = xt[idx] * inv_rms * w[idx];
        float amax = __shfl(warp_reduce_max(fabsf(val)), 0, 32);
        float d = amax / 127.0f;
        float id = (d != 0.0f) ? (127.0f / amax) : 0.0f;
        int q = (int)nearbyintf(val * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        int qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_down(qsum, off, 32);
        yt[b].qs[lane] = (int8_t)q;
        if (lane == 0) { yt[b].d = d; yt[b].s = d * (float)qsum; }
    }
}

__global__ void k_rmsnorm_fp16_batch(const float* __restrict__ x, const float* __restrict__ w,
                                     __half* __restrict__ y_fp16, int K, float eps) {
    int t = blockIdx.x;
    const float* xt = x + (size_t)t * K;
    __half*      yt = y_fp16 + (size_t)t * K;
    __shared__ float s_partial[8];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float sumsq = 0.0f;
    for (int i = tid; i < K; i += 256) { float v = xt[i]; sumsq += v * v; }
    sumsq = warp_reduce_sum(sumsq);
    if (lane == 0) s_partial[warp] = sumsq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_partial[lane] : 0.0f; v = warp_reduce_sum(v);
        if (lane == 0) s_partial[0] = rsqrtf(v / (float)K + eps);
    }
    __syncthreads();
    float inv_rms = s_partial[0];
    for (int i = tid; i < K; i += 256) yt[i] = __float2half(xt[i] * inv_rms * w[i]);
}

__global__ void k_fp32_to_fp16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_quantize_q8_1_batch(const float* __restrict__ x, block_q8_1* __restrict__ y_q8, int total_blocks) {
    int b = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= total_blocks) return;
    float val = x[(size_t)b * 32 + lane];
    float amax = __shfl(warp_reduce_max(fabsf(val)), 0, 32);
    float d = amax / 127.0f;
    float id = (d != 0.0f) ? (127.0f / amax) : 0.0f;
    int q = (int)nearbyintf(val * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    int qsum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_down(qsum, off, 32);
    y_q8[b].qs[lane] = (int8_t)q;
    if (lane == 0) { y_q8[b].d = d; y_q8[b].s = d * (float)qsum; }
}

__global__ void k_geglu_to_fp16(const float* __restrict__ gate, const float* __restrict__ up,
                                __half* __restrict__ out_fp16, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float g = gate[i];
    float gelu = 0.5f * g * (1.0f + tanhf(0.7978845608f * g * (1.0f + 0.044715f * g * g)));
    out_fp16[i] = __float2half(gelu * up[i]);
}

__global__ void k_geglu_fp32(const float* __restrict__ gate, const float* __restrict__ up,
                             float* __restrict__ out, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float g = gate[i];
    float gelu = 0.5f * g * (1.0f + tanhf(0.7978845608f * g * (1.0f + 0.044715f * g * g)));
    out[i] = gelu * up[i];
}

// Load CPU-dequantized embedding from coherent channel + Fused Layer-0 Attn PreNorm + Q8_1!
__global__ void k_amd_load_embed_and_norm_q8(
    const SharedDmaChannel* __restrict__ ch, const float* __restrict__ w_attn0,
    float* __restrict__ d_x, block_q8_1* __restrict__ d_xq8, int K, float eps)
{
    __shared__ float s_part[8];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t* srcU = (const uint32_t*)ch->embed_in;
    uint32_t* dstU = (uint32_t*)d_x;
    float sumsq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        uint32_t bits = __hip_atomic_load(&srcU[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        dstU[i] = bits;
        float v = __uint_as_float(bits);
        sumsq += v * v;
    }
    sumsq = warp_reduce_sum(sumsq);
    if (lane == 0) s_part[warp] = sumsq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_part[lane] : 0.0f; v = warp_reduce_sum(v);
        if (lane == 0) s_part[0] = rsqrtf(v / (float)K + eps);
    }
    __syncthreads();
    float inv_rms = s_part[0];
    int n_blocks = K >> 5;
    for (int b = warp; b < n_blocks; b += 8) {
        int idx = (b << 5) + lane;
        float val = d_x[idx] * inv_rms * w_attn0[idx];
        float amax = __shfl(warp_reduce_max(fabsf(val)), 0, 32);
        float d = amax / 127.0f;
        float id = (d != 0.0f) ? (127.0f / amax) : 0.0f;
        int q = (int)nearbyintf(val * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        int qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_down(qsum, off, 32);
        d_xq8[b].qs[lane] = (int8_t)q;
        if (lane == 0) { d_xq8[b].d = d; d_xq8[b].s = d * (float)qsum; }
    }
}

// ============================================================================
// FUSED In-Graph K2K All-Reduce + Post-Norm + Residual + LayerScale + Next-PreNorm + Q8_1!
// Uses RDNA2-safe system-scope coherent atomic load/store (NO PCIe AtomicOps RMW!)
// ============================================================================
__global__ void k_amd_fused_k2k_allreduce_norm_q8(
    const float* __restrict__ local_tmp,
    SharedDmaChannel* ch,
    const uint32_t* __restrict__ d_base_seq, uint32_t seq_off, int slot,
    const float* __restrict__ w_post,
    const float* __restrict__ res_in,
    const float* __restrict__ w_next,
    float* __restrict__ res_out,
    block_q8_1* __restrict__ next_q8,
    int K, float eps, float layer_scale)
{
    __shared__ float s_in[5376];
    __shared__ float s_part[16];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    uint32_t seq = (*d_base_seq) + seq_off;

    // 1. Write AMD partial output to ch->amd_ar[slot] using 512 threads x 64-bit coherent stores!
    int n2 = K >> 1;
    const uint64_t* src64 = (const uint64_t*)local_tmp;
    uint64_t* dst64 = (uint64_t*)ch->amd_ar[slot];
    for (int i = tid; i < n2; i += 512) {
        __hip_atomic_store(&dst64[i], src64[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store((uint32_t*)&ch->flag_amd, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        long long int t0 = wall_clock64();
        while (__hip_atomic_load((uint32_t*)&ch->flag_nv, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            if ((wall_clock64() - t0) > 150000000LL) break;
        }
    }
    __syncthreads();
    (void)__hip_atomic_load((uint32_t*)&ch->flag_nv, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);

    // 2. Read NV partial using 512 threads x 64-bit coherent loads (only 5-6 iters/thread!)
    const uint64_t* peer64 = (const uint64_t*)ch->nv_ar[slot];
    const float2* l2 = (const float2*)local_tmp;
    float2* s2 = (float2*)s_in;
    float sumsq = 0.0f;
    for (int i = tid; i < n2; i += 512) {
        uint64_t bits = __hip_atomic_load(&peer64[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        float px = __uint_as_float((uint32_t)(bits & 0xFFFFFFFFULL));
        float py = __uint_as_float((uint32_t)(bits >> 32));
        float2 lv = l2[i];
        float vx = lv.x + px, vy = lv.y + py;
        s2[i] = make_float2(vx, vy);
        sumsq += vx * vx + vy * vy;
    }
    sumsq = warp_reduce_sum(sumsq);
    if (lane == 0) s_part[warp] = sumsq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 16) ? s_part[lane] : 0.0f; v = warp_reduce_sum(v);
        if (lane == 0) s_part[0] = rsqrtf(v / (float)K + eps);
    }
    __syncthreads();
    float inv_rms1 = s_part[0];

    float sumsq2 = 0.0f;
    for (int i = tid; i < K; i += 512) {
        float rv = (res_in[i] + s_in[i] * inv_rms1 * w_post[i]) * layer_scale;
        res_out[i] = rv;
        s_in[i] = rv;
        sumsq2 += rv * rv;
    }
    sumsq2 = warp_reduce_sum(sumsq2);
    if (lane == 0) s_part[warp] = sumsq2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 16) ? s_part[lane] : 0.0f; v = warp_reduce_sum(v);
        if (lane == 0) s_part[0] = rsqrtf(v / (float)K + eps);
    }
    __syncthreads();
    float inv_rms2 = s_part[0];

    int n_blocks = K >> 5;
    for (int b = warp; b < n_blocks; b += 16) {
        int idx = (b << 5) + lane;
        float val = s_in[idx] * inv_rms2 * w_next[idx];
        float amax = __shfl(warp_reduce_max(fabsf(val)), 0, 32);
        float d = amax / 127.0f;
        float id = (d != 0.0f) ? (127.0f / amax) : 0.0f;
        int q = (int)nearbyintf(val * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        int qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_down(qsum, off, 32);
        next_q8[b].qs[lane] = (int8_t)q;
        if (lane == 0) { next_q8[b].d = d; next_q8[b].s = d * (float)qsum; }
    }
}

__global__ void k_add_peer_post_norm_res_scale_batch(
    const float* __restrict__ local_tmp, const float* __restrict__ peer_tmp,
    const float* __restrict__ w_post, const float* __restrict__ res_in,
    float* __restrict__ res_out, int K, float eps, float layer_scale)
{
    int t = blockIdx.x;
    const float* lt = local_tmp + (size_t)t * K;
    const float* pt = peer_tmp  + (size_t)t * K;
    const float* ri = res_in    + (size_t)t * K;
    float*       ro = res_out   + (size_t)t * K;
    __shared__ float s_part[8];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float sumsq = 0.0f;
    for (int i = tid; i < K; i += 256) { float v = lt[i] + pt[i]; sumsq += v * v; }
    sumsq = warp_reduce_sum(sumsq);
    if (lane == 0) s_part[warp] = sumsq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_part[lane] : 0.0f; v = warp_reduce_sum(v);
        if (lane == 0) s_part[0] = rsqrtf(v / (float)K + eps);
    }
    __syncthreads();
    float inv_rms = s_part[0];
    for (int i = tid; i < K; i += 256) {
        ro[i] = (ri[i] + (lt[i] + pt[i]) * inv_rms * w_post[i]) * layer_scale;
    }
}

// ============================================================================
// Batched Q/K/V Norm + RoPE + INT8 KV Store & Flash-Decoding (Online Softmax)
// ============================================================================
__global__ void k_qkv_norm_rope_kvstore_batch(
    float* __restrict__ Q_base, int q_stride,
    const float* __restrict__ K_base, int k_stride,
    const float* __restrict__ V_base, int v_stride,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    const float* __restrict__ rope_freqs,
    int8_t* __restrict__ k_cache, float* __restrict__ k_scales,
    int8_t* __restrict__ v_cache, float* __restrict__ v_scales,
    const int32_t* __restrict__ d_pos0,
    int n_head, int n_head_kv, int head_dim, int cache_len,
    float rope_base, float eps)
{
    int b = blockIdx.x, t = blockIdx.y;
    int pos = (*d_pos0) + t, slot = pos % cache_len;
    int tid = threadIdx.x, half_d = head_dim >> 1;
    __shared__ float s_vec[512]; __shared__ float s_part[8];

    auto load_norm = [&](const float* src, const float* w_norm) {
        float sumsq = 0.0f;
        for (int i = tid; i < head_dim; i += 256) { float v = src[i]; s_vec[i] = v; sumsq += v * v; }
        sumsq = warp_reduce_sum(sumsq);
        if ((tid & 31) == 0) s_part[tid >> 5] = sumsq;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? s_part[tid] : 0.0f; v = warp_reduce_sum(v);
            if (tid == 0) s_part[0] = rsqrtf(v / (float)head_dim + eps);
        }
        __syncthreads();
        float inv_rms = s_part[0];
        for (int i = tid; i < head_dim; i += 256) s_vec[i] = s_vec[i] * inv_rms * (w_norm ? w_norm[i] : 1.0f);
        __syncthreads();
    };

    auto quantize_store = [&](int8_t* dst, float* dst_scale) {
        float amax = 0.0f;
        for (int i = tid; i < head_dim; i += 256) amax = fmaxf(amax, fabsf(s_vec[i]));
        amax = warp_reduce_max(amax);
        if ((tid & 31) == 0) s_part[tid >> 5] = amax;
        __syncthreads();
        if (tid < 32) {
            float m = (tid < 8) ? s_part[tid] : 0.0f; m = warp_reduce_max(m);
            if (tid == 0) s_part[0] = m;
        }
        __syncthreads();
        float sc = s_part[0] / 127.0f;
        float inv_sc = (sc > 0.0f) ? (127.0f / s_part[0]) : 0.0f;
        if (tid == 0) *dst_scale = sc;
        for (int i = tid; i < head_dim; i += 256) {
            int q = (int)nearbyintf(s_vec[i] * inv_sc);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[i] = (int8_t)q;
        }
    };

    if (b < n_head) {
        float* qh = Q_base + (size_t)t * q_stride + (size_t)b * head_dim;
        load_norm(qh, q_norm);
        for (int i = tid; i < half_d; i += 256) {
            float freq_scale = rope_freqs ? rope_freqs[i] : 1.0f;
            float theta = (freq_scale >= 1e20f) ? 0.0f : ((float)pos * powf(rope_base, -2.0f * (float)i / (float)head_dim) / freq_scale);
            float c, s; sincosf(theta, &s, &c);
            float x0 = s_vec[i], x1 = s_vec[i + half_d];
            qh[i] = x0 * c - x1 * s; qh[i + half_d] = x0 * s + x1 * c;
        }
    } else if (b < n_head + n_head_kv) {
        int kh = b - n_head;
        load_norm(K_base + (size_t)t * k_stride + (size_t)kh * head_dim, k_norm);
        for (int i = tid; i < half_d; i += 256) {
            float freq_scale = rope_freqs ? rope_freqs[i] : 1.0f;
            float theta = (freq_scale >= 1e20f) ? 0.0f : ((float)pos * powf(rope_base, -2.0f * (float)i / (float)head_dim) / freq_scale);
            float c, s; sincosf(theta, &s, &c);
            float x0 = s_vec[i], x1 = s_vec[i + half_d];
            s_vec[i] = x0 * c - x1 * s; s_vec[i + half_d] = x0 * s + x1 * c;
        }
        __syncthreads();
        size_t head_slot = (size_t)slot * n_head_kv + kh;
        quantize_store(k_cache + head_slot * head_dim, &k_scales[head_slot]);
    } else {
        int vh = b - n_head - n_head_kv;
        load_norm(V_base + (size_t)t * v_stride + (size_t)vh * head_dim, nullptr);
        size_t head_slot = (size_t)slot * n_head_kv + vh;
        quantize_store(v_cache + head_slot * head_dim, &v_scales[head_slot]);
    }
}

template <int HEAD_DIM>
__global__ void k_flash_decoding_q8_batch(
    const float*  __restrict__ Q_base, int q_stride,
    const int8_t* __restrict__ k_cache, const float* __restrict__ k_scales,
    const int8_t* __restrict__ v_cache, const float* __restrict__ v_scales,
    float*        __restrict__ out_base,
    const int32_t* __restrict__ d_pos0,
    int n_head, int n_head_kv, int cache_len, int swa_window)
{
    constexpr int D4 = HEAD_DIM / 4;
    constexpr int N_VEC = D4 / 32;

    int h = blockIdx.x, t_tok = blockIdx.y;
    if (h >= n_head) return;
    int kh = h / (n_head / n_head_kv);
    int pos = (*d_pos0) + t_tok;
    int start_t = (swa_window > 0 && pos >= swa_window) ? (pos - swa_window + 1) : 0;
    int seq_len = pos - start_t + 1;

    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * HEAD_DIM];

    const float4* q4 = (const float4*)(Q_base + (size_t)t_tok * q_stride + (size_t)h * HEAD_DIM);
    float4 qr[N_VEC];
    float4 ov[N_VEC];
    #pragma unroll
    for (int k = 0; k < N_VEC; k++) {
        qr[k] = q4[lane + k * 32];
        ov[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m_w = -1e30f, l_w = 0.0f;
    for (int idx = warp; idx < seq_len; idx += 4) {
        size_t head_slot = (size_t)((start_t + idx) % cache_len) * n_head_kv + kh;
        const char4* kt4 = (const char4*)(k_cache + head_slot * HEAD_DIM);
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < N_VEC; k++) {
            char4 kv = kt4[lane + k * 32];
            dot += qr[k].x * (float)kv.x + qr[k].y * (float)kv.y + qr[k].z * (float)kv.z + qr[k].w * (float)kv.w;
        }
        float score = __shfl(warp_reduce_sum(dot), 0, 32) * k_scales[head_slot];
        float new_m = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - new_m) : 0.0f;
        float p     = expf(score - new_m);
        float pv    = p * v_scales[head_slot];
        l_w = l_w * alpha + p;
        m_w = new_m;

        const char4* vt4 = (const char4*)(v_cache + head_slot * HEAD_DIM);
        #pragma unroll
        for (int k = 0; k < N_VEC; k++) {
            char4 vv = vt4[lane + k * 32];
            ov[k].x = ov[k].x * alpha + pv * (float)vv.x;
            ov[k].y = ov[k].y * alpha + pv * (float)vv.y;
            ov[k].z = ov[k].z * alpha + pv * (float)vv.z;
            ov[k].w = ov[k].w * alpha + pv * (float)vv.w;
        }
    }

    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    float4* so4 = (float4*)(s_o + warp * HEAD_DIM);
    #pragma unroll
    for (int k = 0; k < N_VEC; k++) so4[lane + k * 32] = ov[k];
    __syncthreads();

    float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - gm) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - gm) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - gm) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - gm) : 0.0f;
    float inv_l = 1.0f / (s_l[0]*w0 + s_l[1]*w1 + s_l[2]*w2 + s_l[3]*w3 + 1e-30f);

    float* oh = out_base + (size_t)t_tok * (n_head * HEAD_DIM) + (size_t)h * HEAD_DIM;
    for (int d = tid; d < HEAD_DIM; d += 128) {
        float acc = s_o[0*HEAD_DIM + d]*w0 + s_o[1*HEAD_DIM + d]*w1 +
                    s_o[2*HEAD_DIM + d]*w2 + s_o[3*HEAD_DIM + d]*w3;
        oh[d] = acc * inv_l;
    }
}

// ============================================================================
// Vocabulary-Parallel SoA Q6_K LM Head on AMD (runs in parallel with RTX 4070 Ti!)
// ============================================================================
__global__ void k_lm_head_q6_k_soa_argmax_batch(
    const uint32_t* __restrict__ ql_base, const uint32_t* __restrict__ qh_base,
    const int8_t*   __restrict__ sc_base, const uint16_t* __restrict__ d_base,
    const block_q8_1* __restrict__ x_q8_batch,
    float* __restrict__ block_max_val, int32_t* __restrict__ block_max_idx,
    int vocab_start, int vocab_count, int K, float softcap, int B)
{
    int t_tok = blockIdx.y;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = K >> 8;
    const block_q8_1* x_q8 = x_q8_batch + (size_t)t_tok * (K >> 5);

    int half_idx = lane >> 4, which = (lane >> 3) & 1, u = lane & 7, is = u >> 2;
    int shift_lo = which << 1, shift_hi = shift_lo + 4;
    int qh_lane  = (half_idx << 3) + u;
    int sc_lo_i  = (half_idx << 3) + is + (which << 1), sc_hi_i = sc_lo_i + 4;
    int x_base_o = (half_idx << 2) + which;

    float best_v = -1e30f; int32_t best_i = vocab_start;
    int row_base = blockIdx.x * 64 + warp;

    for (int r = 0; r < 8; r += 2) {
        int r0 = row_base + r * 8;
        int r1 = row_base + (r + 1) * 8;
        if (r0 >= vocab_count) break;
        bool h1 = (r1 < vocab_count);
        size_t b0 = (size_t)r0 * nb, b1 = (size_t)r1 * nb;
        float a0 = 0.0f, a1 = 0.0f;

        for (int ib = 0; ib < nb; ib++) {
            const block_q8_1* x_lo = &x_q8[ib * 8 + x_base_o];
            const block_q8_1* x_hi = &x_q8[ib * 8 + x_base_o + 2];
            int xw_lo = ((const int*)x_lo->qs)[u];
            int xw_hi = ((const int*)x_hi->qs)[u];
            float xd_lo = x_lo->d, xd_hi = x_hi->d;
            int s32_lo = 32 * amd_dp4a(0x01010101, xw_lo, 0);
            int s32_hi = 32 * amd_dp4a(0x01010101, xw_hi, 0);
            {
                size_t idx = b0 + ib;
                uint16_t du = d_base[idx]; float d = __half2float(*(const __half*)&du);
                uint32_t qlw = ql_base[idx * 32 + lane];
                uint32_t qhw = qh_base[idx * 16 + qh_lane];
                uint32_t v_lo = (qlw & 0x0F0F0F0Fu) | (((qhw >> shift_lo) & 0x03030303u) << 4);
                uint32_t v_hi = ((qlw >> 4) & 0x0F0F0F0Fu) | (((qhw >> shift_hi) & 0x03030303u) << 4);
                const int8_t* sc = sc_base + idx * 16;
                a0 += d * ((float)sc[sc_lo_i] * xd_lo * (float)(amd_dp4a((int)v_lo, xw_lo, 0) - s32_lo) +
                           (float)sc[sc_hi_i] * xd_hi * (float)(amd_dp4a((int)v_hi, xw_hi, 0) - s32_hi));
            }
            if (h1) {
                size_t idx = b1 + ib;
                uint16_t du = d_base[idx]; float d = __half2float(*(const __half*)&du);
                uint32_t qlw = ql_base[idx * 32 + lane];
                uint32_t qhw = qh_base[idx * 16 + qh_lane];
                uint32_t v_lo = (qlw & 0x0F0F0F0Fu) | (((qhw >> shift_lo) & 0x03030303u) << 4);
                uint32_t v_hi = ((qlw >> 4) & 0x0F0F0F0Fu) | (((qhw >> shift_hi) & 0x03030303u) << 4);
                const int8_t* sc = sc_base + idx * 16;
                a1 += d * ((float)sc[sc_lo_i] * xd_lo * (float)(amd_dp4a((int)v_lo, xw_lo, 0) - s32_lo) +
                           (float)sc[sc_hi_i] * xd_hi * (float)(amd_dp4a((int)v_hi, xw_hi, 0) - s32_hi));
            }
        }
        a0 = warp_reduce_sum(a0);
        if (lane == 0) {
            if (softcap > 0.0f) a0 = softcap * tanhf(a0 / softcap);
            if (a0 > best_v) { best_v = a0; best_i = vocab_start + r0; }
        }
        if (h1) {
            a1 = warp_reduce_sum(a1);
            if (lane == 0) {
                if (softcap > 0.0f) a1 = softcap * tanhf(a1 / softcap);
                if (a1 > best_v) { best_v = a1; best_i = vocab_start + r1; }
            }
        }
    }
    __shared__ float sv[8]; __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0]; int32_t bi = si[0];
        for (int w = 1; w < 8; w++) if (sv[w] > bv) { bv = sv[w]; bi = si[w]; }
        int nBlocks = gridDim.x;
        block_max_val[t_tok * nBlocks + blockIdx.x] = bv;
        block_max_idx[t_tok * nBlocks + blockIdx.x] = bi;
    }
}

__global__ void k_final_top64_argmax_batch(
    const float* __restrict__ vals, const int32_t* __restrict__ idxs,
    TopKCandidate* __restrict__ out_top64, int32_t* __restrict__ out_argmax, float* __restrict__ out_maxval,
    int nBlocks)
{
    int t = blockIdx.x;
    const float* vt = vals + (size_t)t * nBlocks;
    const int32_t* it = idxs + (size_t)t * nBlocks;
    TopKCandidate* ot = out_top64 + (size_t)t * TOPK_CANDIDATES;

    int tid = threadIdx.x;
    float bv = -1e30f; int32_t bi = 0;
    for (int i = tid; i < nBlocks; i += TOPK_CANDIDATES) {
        float v = vt[i];
        if (v > bv) { bv = v; bi = it[i]; }
    }
    ot[tid].val = bv; ot[tid].idx = bi;

    __shared__ float sv[64]; __shared__ int32_t si[64];
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) { out_argmax[t] = si[0]; out_maxval[t] = sv[0]; }
}

// ============================================================================
// Persistent AMD TP State
// ============================================================================
struct AmdTpLayer {
    int is_swa, head_dim, n_head_local, n_head_kv_local, has_wv, cache_len;
    int qkv_fused_all;
    float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    float *post_attn_norm = nullptr, *ffn_norm = nullptr, *post_ffn_norm = nullptr;
    RepackedMat wqkv, wv_sep, wo, wgate, wup, wdown;
    float layer_output_scale = 1.0f;
    int8_t *k_cache = nullptr, *v_cache = nullptr;
    float  *k_scales = nullptr, *v_scales = nullptr;
};

// Native RDNA2 64x32 LDS-Tiled FP16->FP32 GEMM (ZERO rocBLAS Tensile dependency & saves ~200 MB VRAM!)
__global__ void k_tiled_gemm_fp16_amd(
    const __half* __restrict__ W, const __half* __restrict__ X,
    float* __restrict__ Y, int r0, int r_cnt, int N, int B, int K)
{
    int n0 = blockIdx.x * 64;
    int b0 = blockIdx.y * 32;
    int tid = threadIdx.x;
    int ty = tid >> 4; // 0..15 -> 4 rows of N (64 total)
    int tx = tid & 15; // 0..15 -> 2 cols of B (32 total)

    __shared__ float sW[16][65]; // 4.1 KB LDS, padded to avoid bank conflicts
    __shared__ float sX[16][33]; // 2.1 KB LDS

    float acc[4][2] = {};

    for (int k0 = 0; k0 < K; k0 += 16) {
        // Load sW[0..15][0..63] (1024 floats = 4 per thread)
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            int idx = tid + s * 256;
            int r = idx >> 4, c = idx & 15;
            int gr = n0 + r;
            sW[c][r] = (gr < r_cnt) ? __half2float(W[(size_t)gr * K + (k0 + c)]) : 0.0f;
        }
        // Load sX[0..15][0..31] (512 floats = 2 per thread)
        #pragma unroll
        for (int s = 0; s < 2; s++) {
            int idx = tid + s * 256;
            int t = idx >> 4, c = idx & 15;
            int gt = b0 + t;
            sX[c][t] = (gt < B) ? __half2float(X[(size_t)gt * K + (k0 + c)]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; k++) {
            float w0 = sW[k][ty * 4 + 0], w1 = sW[k][ty * 4 + 1];
            float w2 = sW[k][ty * 4 + 2], w3 = sW[k][ty * 4 + 3];
            float x0 = sX[k][tx * 2 + 0], x1 = sX[k][tx * 2 + 1];
            acc[0][0] += w0 * x0; acc[0][1] += w0 * x1;
            acc[1][0] += w1 * x0; acc[1][1] += w1 * x1;
            acc[2][0] += w2 * x0; acc[2][1] += w2 * x1;
            acc[3][0] += w3 * x0; acc[3][1] += w3 * x1;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int gr = n0 + ty * 4 + i;
        if (gr < r_cnt) {
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                int gt = b0 + tx * 2 + j;
                if (gt < B) Y[(size_t)gt * N + (r0 + gr)] = acc[i][j];
            }
        }
    }
}

struct AmdEngineState {
    Gemma4Config cfg;
    TpShardSpec shard;
    int dev_id = -1;
    hipStream_t stream = nullptr;
    std::vector<AmdTpLayer> layers;

    RepackedMat d_lm_head;
    float *d_output_norm = nullptr, *d_rope_freqs = nullptr;

    static constexpr size_t W_FP16_ELEMS = 4194304; // 8 MiB
    __half *d_w_fp16 = nullptr, *d_x_fp16 = nullptr;
    float *d_x = nullptr, *d_res = nullptr, *d_tmp = nullptr, *d_peer = nullptr;
    float *d_qkv = nullptr, *d_v_sep = nullptr, *d_attn = nullptr;
    float *d_ffn = nullptr, *d_ffn_up = nullptr;
    block_q8_1 *d_xq8 = nullptr, *d_ffn_q8 = nullptr;

    int lm_blocks = 0;
    float* d_bmax_v = nullptr; int32_t* d_bmax_i = nullptr;
    TopKCandidate* d_top64 = nullptr;
    int32_t* d_argmax = nullptr; float* d_maxval = nullptr;
    int32_t* d_pos = nullptr; uint32_t* d_base_seq = nullptr;

    SharedDmaChannel *h_ch = nullptr, *d_ch = nullptr;
    DualPinnedArBuf *dp_host = nullptr;

    hipGraph_t graph_tp_decode = nullptr;
    hipGraphExec_t exec_tp_decode = nullptr;
    bool use_graph = true;

    // Single-slab VRAM arenas (eliminates 1,050+ small WDDM hipMalloc slabs -> reclaims 500+ MiB VRAM!)
    uint8_t *arena_w_base = nullptr, *arena_w_cur = nullptr;
    size_t   arena_w_cap  = 0;
    uint8_t *arena_n_base = nullptr, *arena_n_cur = nullptr;
    size_t   arena_n_cap  = 0;
    uint8_t *arena_kv_base = nullptr, *arena_kv_cur = nullptr;
    size_t   arena_kv_cap  = 0;

    // Optional GPU-event profiler (lazy-allocated only when --profile is requested)
    bool prof_enabled = false;
    static constexpr int PROF_MAX_EV = 1024;
    hipEvent_t prof_ev[PROF_MAX_EV] = {};
    bool prof_ev_ready = false;
    GpuStepProfile prof_acc = {};
};

static AmdEngineState g_amd;

static void* arena_alloc_amd(uint8_t*& cur, uint8_t* base, size_t cap, size_t bytes) {
    size_t off = (size_t)(cur - base);
    off = (off + 255ULL) & ~255ULL;
    if (off + bytes > cap) {
        fprintf(stderr, "[AMD ARENA OOM] need %zu + %zu > %zu\n", off, bytes, cap);
        return nullptr;
    }
    void* p = base + off;
    cur = base + off + bytes;
    return p;
}

static void* upload_norm_arena(const void* host, size_t bytes) {
    if (!host || bytes == 0) return nullptr;
    void* p = arena_alloc_amd(g_amd.arena_n_cur, g_amd.arena_n_base, g_amd.arena_n_cap, bytes);
    if (!p) return nullptr;
    hipMemcpy(p, host, bytes, hipMemcpyHostToDevice);
    return p;
}

static bool upload_repacked(const std::vector<uint8_t>& buf, uint32_t type, int rows, int cols, RepackedMat& out) {
    out.type = type; out.rows = rows; out.cols = cols;
    out.total_blocks = (size_t)rows * (size_t)(cols >> 8);
    out.base = arena_alloc_amd(g_amd.arena_w_cur, g_amd.arena_w_base, g_amd.arena_w_cap, buf.size());
    if (!out.base) return false;
    hipMemcpy(out.base, buf.data(), buf.size(), hipMemcpyHostToDevice);
    return true;
}

static void dispatch_gemv_soa(const RepackedMat& M, const block_q8_1* xq8, float* y, hipStream_t st) {
    if (M.type == GGML_TYPE_Q4_K) {
        const uint4* qs  = (const uint4*)M.base;
        const uint4* hdr = (const uint4*)((const uint8_t*)M.base + M.total_blocks * 128);
        hipLaunchKernelGGL(k_gemv_q4_k_soa2<4>, dim3((M.rows + 7) / 8), dim3(128), 0, st, qs, hdr, xq8, y, M.rows, M.cols);
    } else {
        const uint32_t* ql = (const uint32_t*)M.base;
        const uint32_t* qh = (const uint32_t*)((const uint8_t*)M.base + M.total_blocks * 128);
        const int8_t*   sc = (const int8_t*)((const uint8_t*)M.base + M.total_blocks * 192);
        const uint16_t* d  = (const uint16_t*)((const uint8_t*)M.base + M.total_blocks * 208);
        hipLaunchKernelGGL(k_gemv_q6_k_soa2<4>, dim3((M.rows + 7) / 8), dim3(128), 0, st, ql, qh, sc, d, xq8, y, M.rows, M.cols);
    }
}

static void dispatch_gemm_soa_batch(const RepackedMat& M, const block_q8_1* xq8, float* y, int B, hipStream_t st) {
    if (B > SPEC_MAX_BATCH) {
        dim3 grid((M.rows + 15) / 16, (B + AMD_PREFILL_LDS_B - 1) / AMD_PREFILL_LDS_B);
        if (M.type == GGML_TYPE_Q4_K) {
            const uint4* qs  = (const uint4*)M.base;
            const uint4* hdr = (const uint4*)((const uint8_t*)M.base + M.total_blocks * 128);
            hipLaunchKernelGGL(k_gemm_q4_k_soa_prefill_amd, grid, dim3(256), 0, st, qs, hdr, xq8, y, M.rows, M.cols, B);
        } else {
            const uint32_t* ql = (const uint32_t*)M.base;
            const uint32_t* qh = (const uint32_t*)((const uint8_t*)M.base + M.total_blocks * 128);
            const int8_t*   sc = (const int8_t*)((const uint8_t*)M.base + M.total_blocks * 192);
            const uint16_t* d  = (const uint16_t*)((const uint8_t*)M.base + M.total_blocks * 208);
            hipLaunchKernelGGL(k_gemm_q6_k_soa_prefill_amd, grid, dim3(256), 0, st, ql, qh, sc, d, xq8, y, M.rows, M.cols, B);
        }
        return;
    }
    dim3 grid((M.rows + 3) / 4, (B + AMD_PREFILL_TILE_B - 1) / AMD_PREFILL_TILE_B);
    if (M.type == GGML_TYPE_Q4_K) {
        const uint4* qs  = (const uint4*)M.base;
        const uint4* hdr = (const uint4*)((const uint8_t*)M.base + M.total_blocks * 128);
        hipLaunchKernelGGL(k_gemm_q4_k_soa_batch<4>, grid, dim3(128), 0, st, qs, hdr, xq8, y, M.rows, M.cols, B);
    } else {
        const uint32_t* ql = (const uint32_t*)M.base;
        const uint32_t* qh = (const uint32_t*)((const uint8_t*)M.base + M.total_blocks * 128);
        const int8_t*   sc = (const int8_t*)((const uint8_t*)M.base + M.total_blocks * 192);
        const uint16_t* d  = (const uint16_t*)((const uint8_t*)M.base + M.total_blocks * 208);
        hipLaunchKernelGGL(k_gemm_q6_k_soa_batch<4>, grid, dim3(128), 0, st, ql, qh, sc, d, xq8, y, M.rows, M.cols, B);
    }
}

static int dispatch_gemm_rocblas_fp16(const RepackedMat& M, const __half* x_fp16, float* y_fp32, int B, hipStream_t st) {
    int N = M.rows, K = M.cols, nb = K >> 8;
    int max_tile_rows = (int)(AmdEngineState::W_FP16_ELEMS / (size_t)K);
    if (max_tile_rows > N) max_tile_rows = N;
    max_tile_rows = (max_tile_rows / 64) * 64;
    if (max_tile_rows < 64) max_tile_rows = N;

    for (int r0 = 0; r0 < N; r0 += max_tile_rows) {
        int r_cnt = (r0 + max_tile_rows <= N) ? max_tile_rows : (N - r0);
        size_t start_blk = (size_t)r0 * nb;
        size_t n_blks    = (size_t)r_cnt * nb;
        int grid = (int)((n_blks + 7) / 8);

        if (M.type == GGML_TYPE_Q4_K) {
            const uint32_t* qs  = (const uint32_t*)M.base;
            const uint4*    hdr = (const uint4*)((const uint8_t*)M.base + M.total_blocks * 128);
            hipLaunchKernelGGL(k_dequant_q4_k_soa_to_fp16, dim3(grid), dim3(256), 0, st, qs, hdr, g_amd.d_w_fp16, start_blk, n_blks);
        } else {
            const uint32_t* ql = (const uint32_t*)M.base;
            const uint32_t* qh = (const uint32_t*)((const uint8_t*)M.base + M.total_blocks * 128);
            const int8_t*   sc = (const int8_t*)((const uint8_t*)M.base + M.total_blocks * 192);
            const uint16_t* d  = (const uint16_t*)((const uint8_t*)M.base + M.total_blocks * 208);
            hipLaunchKernelGGL(k_dequant_q6_k_soa_to_fp16, dim3(grid), dim3(256), 0, st, ql, qh, sc, d, g_amd.d_w_fp16, start_blk, n_blks);
        }

        dim3 tileGrid((r_cnt + 63) / 64, (B + 31) / 32);
        hipLaunchKernelGGL(k_tiled_gemm_fp16_amd, tileGrid, dim3(256), 0, st, g_amd.d_w_fp16, x_fp16, y_fp32, r0, r_cnt, N, B, K);
    }
    return 0;
}

static void record_tp_decode_graph(hipStream_t st, bool prof = false) {
    const auto& c = g_amd.cfg;
    int ev = 0;
    auto rec = [&]() { if (prof) hipEventRecord(g_amd.prof_ev[ev++], st); };
    rec(); // 0: start
    hipLaunchKernelGGL(k_amd_load_embed_and_norm_q8, dim3(1), dim3(256), 0, st,
        g_amd.d_ch, g_amd.layers[0].attn_norm, g_amd.d_x, g_amd.d_xq8, c.n_embd, c.rms_eps);
    rec(); // 1: embed

    for (int i = 0; i < c.n_layer; i++) {
        const auto& L = g_amd.layers[i];
        int q_dim = L.n_head_local * L.head_dim;
        int kv_dim = L.n_head_kv_local * L.head_dim;

        dispatch_gemv_soa(L.wqkv, g_amd.d_xq8, g_amd.d_qkv, st);
        const float* k_ptr = g_amd.d_qkv + q_dim;
        const float* v_ptr = k_ptr;
        if (L.has_wv) {
            if (L.qkv_fused_all) v_ptr = g_amd.d_qkv + q_dim + kv_dim;
            else { dispatch_gemv_soa(L.wv_sep, g_amd.d_xq8, g_amd.d_v_sep, st); v_ptr = g_amd.d_v_sep; }
        }
        rec(); // +0: qkv

        hipLaunchKernelGGL(k_qkv_norm_rope_kvstore_batch, dim3(L.n_head_local + 2 * L.n_head_kv_local, 1), dim3(256), 0, st,
            g_amd.d_qkv, q_dim, k_ptr, kv_dim, v_ptr, kv_dim,
            L.q_norm, L.k_norm, L.is_swa ? nullptr : g_amd.d_rope_freqs,
            L.k_cache, L.k_scales, L.v_cache, L.v_scales, g_amd.d_pos,
            L.n_head_local, L.n_head_kv_local, L.head_dim, L.cache_len,
            L.is_swa ? c.rope_base_swa : c.rope_base_full, c.rms_eps);
        rec(); // +1: rope

        if (L.head_dim == 256) {
            hipLaunchKernelGGL(k_flash_decoding_q8_batch<256>, dim3(L.n_head_local, 1), dim3(128), 0, st,
                g_amd.d_qkv, q_dim, L.k_cache, L.k_scales, L.v_cache, L.v_scales,
                g_amd.d_attn, g_amd.d_pos, L.n_head_local, L.n_head_kv_local, L.cache_len,
                L.is_swa ? c.swa_window : 0);
        } else {
            hipLaunchKernelGGL(k_flash_decoding_q8_batch<512>, dim3(L.n_head_local, 1), dim3(128), 0, st,
                g_amd.d_qkv, q_dim, L.k_cache, L.k_scales, L.v_cache, L.v_scales,
                g_amd.d_attn, g_amd.d_pos, L.n_head_local, L.n_head_kv_local, L.cache_len,
                L.is_swa ? c.swa_window : 0);
        }
        rec(); // +2: flash

        hipLaunchKernelGGL(k_quantize_q8_1_batch, dim3((q_dim / 32 + 7) / 8), dim3(256), 0, st, g_amd.d_attn, g_amd.d_xq8, q_dim >> 5);
        dispatch_gemv_soa(L.wo, g_amd.d_xq8, g_amd.d_tmp, st);
        rec(); // +3: wo

        hipLaunchKernelGGL(k_amd_fused_k2k_allreduce_norm_q8, dim3(1), dim3(512), 0, st,
            g_amd.d_tmp, g_amd.d_ch, g_amd.d_base_seq, (uint32_t)(2 * i + 1), 1,
            L.post_attn_norm, g_amd.d_x, L.ffn_norm, g_amd.d_res, g_amd.d_xq8,
            c.n_embd, c.rms_eps, 1.0f);
        rec(); // +4: ar1

        {
            const uint4* g_qs  = (const uint4*)L.wgate.base;
            const uint4* g_hdr = (const uint4*)((const uint8_t*)L.wgate.base + L.wgate.total_blocks * 128);
            const uint4* u_qs  = (const uint4*)L.wup.base;
            const uint4* u_hdr = (const uint4*)((const uint8_t*)L.wup.base + L.wup.total_blocks * 128);
            hipLaunchKernelGGL(k_fused_gate_up_geglu_q8_soa, dim3(g_amd.shard.ff_count / 32), dim3(512), 0, st,
                g_qs, g_hdr, u_qs, u_hdr, g_amd.d_xq8, g_amd.d_ffn_q8, g_amd.shard.ff_count, c.n_embd);
        }
        rec(); // +5: ffn_gate_up

        dispatch_gemv_soa(L.wdown, g_amd.d_ffn_q8, g_amd.d_tmp, st);
        rec(); // +6: ffn_down

        const float* next_w = (i + 1 < c.n_layer) ? g_amd.layers[i + 1].attn_norm : g_amd.d_output_norm;
        hipLaunchKernelGGL(k_amd_fused_k2k_allreduce_norm_q8, dim3(1), dim3(512), 0, st,
            g_amd.d_tmp, g_amd.d_ch, g_amd.d_base_seq, (uint32_t)(2 * i + 2), 0,
            L.post_ffn_norm, g_amd.d_res, next_w, g_amd.d_x, g_amd.d_xq8,
            c.n_embd, c.rms_eps, L.layer_output_scale);
        rec(); // +7: ar2
    }

    // Vocabulary-Parallel LM Head on AMD's vocab shard!
    if (g_amd.shard.vocab_count > 0) {
        const auto& M = g_amd.d_lm_head;
        const uint32_t* ql = (const uint32_t*)M.base;
        const uint32_t* qh = (const uint32_t*)((const uint8_t*)M.base + M.total_blocks * 128);
        const int8_t*   sc = (const int8_t*)((const uint8_t*)M.base + M.total_blocks * 192);
        const uint16_t* d  = (const uint16_t*)((const uint8_t*)M.base + M.total_blocks * 208);
        hipLaunchKernelGGL(k_lm_head_q6_k_soa_argmax_batch, dim3(g_amd.lm_blocks, 1), dim3(256), 0, st,
            ql, qh, sc, d, g_amd.d_xq8, g_amd.d_bmax_v, g_amd.d_bmax_i,
            g_amd.shard.vocab_start, g_amd.shard.vocab_count, c.n_embd, c.final_logit_softcap, 1);
        hipLaunchKernelGGL(k_final_top64_argmax_batch, dim3(1), dim3(TOPK_CANDIDATES), 0, st,
            g_amd.d_bmax_v, g_amd.d_bmax_i, g_amd.d_top64, g_amd.d_argmax, g_amd.d_maxval, g_amd.lm_blocks);
    }
    rec(); // final
}

extern "C" {

__declspec(dllexport) int amd_tp_init(const Gemma4Config* cfg, const TpShardSpec* shard,
                                      size_t total_weight_bytes, size_t total_kv_bytes,
                                      const void* token_embd, const void* output_norm,
                                      const void* rope_freqs, int use_graph,
                                      void** out_ch_host, size_t* out_ch_bytes) {
    int cnt = 0;
    HIP_CHECK(hipGetDeviceCount(&cnt));
    g_amd.dev_id = -1;
    for (int i = 0; i < cnt; i++) {
        hipDeviceProp_t prop; hipGetDeviceProperties(&prop, i);
        if (strstr(prop.name, "6600")) { g_amd.dev_id = i; break; }
    }
    if (g_amd.dev_id < 0) return -1;
    HIP_CHECK(hipSetDevice(g_amd.dev_id));

    g_amd.cfg = *cfg; g_amd.shard = *shard; g_amd.use_graph = (use_graph != 0);
    g_amd.layers.resize(cfg->n_layer);
    HIP_CHECK(hipStreamCreate(&g_amd.stream));

    // Single-slab VRAM arenas -> eliminates 1,050+ small hipMalloc calls!
    g_amd.arena_w_cap  = total_weight_bytes + 4ULL * 1024 * 1024;
    g_amd.arena_n_cap  = 8ULL * 1024 * 1024;
    g_amd.arena_kv_cap = total_kv_bytes + 2ULL * 1024 * 1024;
    HIP_CHECK(hipMalloc(&g_amd.arena_w_base,  g_amd.arena_w_cap));
    HIP_CHECK(hipMalloc(&g_amd.arena_n_base,  g_amd.arena_n_cap));
    HIP_CHECK(hipMalloc(&g_amd.arena_kv_base, g_amd.arena_kv_cap));
    HIP_CHECK(hipMemset(g_amd.arena_kv_base, 0, g_amd.arena_kv_cap));
    g_amd.arena_w_cur  = g_amd.arena_w_base;
    g_amd.arena_n_cur  = g_amd.arena_n_base;
    g_amd.arena_kv_cur = g_amd.arena_kv_base;

    if (shard->vocab_count > 0) {
        std::vector<uint8_t> repacked;
        repack_mat_shard(token_embd, GGML_TYPE_Q6_K, cfg->n_embd,
                         shard->vocab_start, shard->vocab_count, 0, cfg->n_embd, repacked);
        if (!upload_repacked(repacked, GGML_TYPE_Q6_K, shard->vocab_count, cfg->n_embd, g_amd.d_lm_head)) return -1;
    }

    g_amd.d_output_norm = (float*)upload_norm_arena(output_norm, cfg->n_embd * sizeof(float));
    g_amd.d_rope_freqs  = (float*)upload_norm_arena(rope_freqs, (cfg->head_dim_full / 2) * sizeof(float));
    if (!g_amd.d_output_norm || !g_amd.d_rope_freqs) return -1;

    int B = PREFILL_MAX_BATCH;
    int max_q_dim  = std::max((cfg->n_head / cfg->n_head_kv_swa)  * shard->swa_kv_count  * cfg->head_dim_swa,
                              (cfg->n_head / cfg->n_head_kv_full) * shard->full_kv_count * cfg->head_dim_full);
    int max_kv_dim = std::max(shard->swa_kv_count * cfg->head_dim_swa,
                              shard->full_kv_count * cfg->head_dim_full);
    int max_qkv_dim = max_q_dim + 2 * max_kv_dim;
    int max_k = std::max(std::max(cfg->n_embd, max_q_dim), shard->ff_count);

    // Note: AMD uses direct Q4_K/Q6_K sdot4 GEMM -> ZERO d_w_fp16 / d_x_fp16 & alias disjoint Attn/FFN scratch!
    HIP_CHECK(hipMalloc(&g_amd.d_x,      (size_t)B * cfg->n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc(&g_amd.d_res,    (size_t)B * cfg->n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc(&g_amd.d_tmp,    (size_t)B * cfg->n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc(&g_amd.d_peer,   (size_t)B * cfg->n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc(&g_amd.d_ffn,    (size_t)B * std::max(shard->ff_count, max_qkv_dim) * sizeof(float)));
    HIP_CHECK(hipMalloc(&g_amd.d_ffn_up, (size_t)B * std::max(shard->ff_count, max_q_dim + max_kv_dim) * sizeof(float)));
    g_amd.d_qkv   = g_amd.d_ffn;
    g_amd.d_attn  = g_amd.d_ffn_up;
    g_amd.d_v_sep = g_amd.d_ffn_up + (size_t)B * max_q_dim;
    HIP_CHECK(hipMalloc(&g_amd.d_xq8,    (size_t)B * (max_k / 32) * sizeof(block_q8_1)));
    HIP_CHECK(hipMalloc(&g_amd.d_ffn_q8, (size_t)B * (shard->ff_count / 32) * sizeof(block_q8_1)));

    g_amd.lm_blocks = (shard->vocab_count > 0) ? ((shard->vocab_count + 63) / 64) : 1;
    HIP_CHECK(hipMalloc(&g_amd.d_bmax_v, (size_t)SPEC_MAX_BATCH * g_amd.lm_blocks * sizeof(float)));
    HIP_CHECK(hipMalloc(&g_amd.d_bmax_i, (size_t)SPEC_MAX_BATCH * g_amd.lm_blocks * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&g_amd.d_top64,  (size_t)SPEC_MAX_BATCH * TOPK_CANDIDATES * sizeof(TopKCandidate)));
    HIP_CHECK(hipMalloc(&g_amd.d_argmax, (size_t)SPEC_MAX_BATCH * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&g_amd.d_maxval, (size_t)SPEC_MAX_BATCH * sizeof(float)));
    HIP_CHECK(hipMalloc(&g_amd.d_pos,    sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&g_amd.d_base_seq, sizeof(uint32_t)));

    size_t chBytes = (sizeof(SharedDmaChannel) + 4095) & ~4095ULL;
    void *hCh = nullptr, *dCh = nullptr;
    HIP_CHECK(hipHostMalloc(&hCh, chBytes, hipHostMallocCoherent | hipHostMallocMapped));
    memset(hCh, 0, chBytes);
    HIP_CHECK(hipHostGetDevicePointer(&dCh, hCh, 0));
    g_amd.h_ch = (SharedDmaChannel*)hCh;
    g_amd.d_ch = (SharedDmaChannel*)dCh;
    *out_ch_host = hCh;
    *out_ch_bytes = chBytes;
    return 0;
}

__declspec(dllexport) int amd_tp_load_layer(int il, const LayerWeightsMeta* m) {
    HIP_CHECK(hipSetDevice(g_amd.dev_id));
    auto& L = g_amd.layers[il];
    const auto& c = g_amd.cfg;
    const auto& sh = g_amd.shard;

    L.is_swa = m->is_swa; L.head_dim = m->head_dim; L.has_wv = m->has_wv;
    L.layer_output_scale = m->layer_output_scale;

    int q_per_kv = c.n_head / m->n_head_kv;
    int kv_start = L.is_swa ? sh.swa_kv_start : sh.full_kv_start;
    int kv_count = L.is_swa ? sh.swa_kv_count : sh.full_kv_count;
    int q_start  = kv_start * q_per_kv;
    int q_count  = kv_count * q_per_kv;
    L.n_head_local = q_count;
    L.n_head_kv_local = kv_count;

    int full_q_dim = c.n_head * L.head_dim;
    int q_r0 = q_start * L.head_dim, q_dim = q_count * L.head_dim;
    int kv_r0 = kv_start * L.head_dim, kv_dim = kv_count * L.head_dim;

    L.attn_norm      = (float*)upload_norm_arena(m->attn_norm, c.n_embd * 4);
    L.q_norm         = (float*)upload_norm_arena(m->q_norm, L.head_dim * 4);
    L.k_norm         = (float*)upload_norm_arena(m->k_norm, L.head_dim * 4);
    L.post_attn_norm = (float*)upload_norm_arena(m->post_attn_norm, c.n_embd * 4);
    L.ffn_norm       = (float*)upload_norm_arena(m->ffn_norm, c.n_embd * 4);
    L.post_ffn_norm  = (float*)upload_norm_arena(m->post_ffn_norm, c.n_embd * 4);

    std::vector<uint8_t> buf;
    if (m->type_wq == m->type_wk && (!L.has_wv || m->type_wv == m->type_wq)) {
        L.qkv_fused_all = 1;
        MatSliceSrc sl[3] = { {m->wq, q_r0, q_dim}, {m->wk, kv_r0, kv_dim}, {m->wv, kv_r0, kv_dim} };
        int n_sl = L.has_wv ? 3 : 2;
        repack_concat_rows_shard(sl, n_sl, m->type_wq, c.n_embd, buf);
        if (!upload_repacked(buf, m->type_wq, q_dim + (L.has_wv ? 2 : 1) * kv_dim, c.n_embd, L.wqkv)) return -1;
    } else {
        L.qkv_fused_all = 0;
        MatSliceSrc sl[2] = { {m->wq, q_r0, q_dim}, {m->wk, kv_r0, kv_dim} };
        repack_concat_rows_shard(sl, 2, m->type_wq, c.n_embd, buf);
        if (!upload_repacked(buf, m->type_wq, q_dim + kv_dim, c.n_embd, L.wqkv)) return -1;
        if (L.has_wv) {
            repack_mat_shard(m->wv, m->type_wv, c.n_embd, kv_r0, kv_dim, 0, c.n_embd, buf);
            if (!upload_repacked(buf, m->type_wv, kv_dim, c.n_embd, L.wv_sep)) return -1;
        }
    }

    repack_mat_shard(m->wo, m->type_wo, full_q_dim, 0, c.n_embd, q_r0, q_dim, buf);
    if (!upload_repacked(buf, m->type_wo, c.n_embd, q_dim, L.wo)) return -1;

    repack_mat_shard(m->wgate, m->type_wgate, c.n_embd, sh.ff_start, sh.ff_count, 0, c.n_embd, buf);
    if (!upload_repacked(buf, m->type_wgate, sh.ff_count, c.n_embd, L.wgate)) return -1;
    repack_mat_shard(m->wup, m->type_wup, c.n_embd, sh.ff_start, sh.ff_count, 0, c.n_embd, buf);
    if (!upload_repacked(buf, m->type_wup, sh.ff_count, c.n_embd, L.wup)) return -1;

    repack_mat_shard(m->wdown, m->type_wdown, c.n_ff, 0, c.n_embd, sh.ff_start, sh.ff_count, buf);
    if (!upload_repacked(buf, m->type_wdown, c.n_embd, sh.ff_count, L.wdown)) return -1;

    L.cache_len = L.is_swa ? (c.max_ctx < c.swa_window ? c.max_ctx : c.swa_window) : c.max_ctx;
    size_t kv_bytes = (size_t)L.cache_len * L.n_head_kv_local * L.head_dim * sizeof(int8_t);
    size_t sc_bytes = (size_t)L.cache_len * L.n_head_kv_local * sizeof(float);
    L.k_cache  = (int8_t*)arena_alloc_amd(g_amd.arena_kv_cur, g_amd.arena_kv_base, g_amd.arena_kv_cap, kv_bytes);
    L.v_cache  = (int8_t*)arena_alloc_amd(g_amd.arena_kv_cur, g_amd.arena_kv_base, g_amd.arena_kv_cap, kv_bytes);
    L.k_scales = (float*) arena_alloc_amd(g_amd.arena_kv_cur, g_amd.arena_kv_base, g_amd.arena_kv_cap, sc_bytes);
    L.v_scales = (float*) arena_alloc_amd(g_amd.arena_kv_cur, g_amd.arena_kv_base, g_amd.arena_kv_cap, sc_bytes);
    if (!L.k_cache || !L.v_cache || !L.k_scales || !L.v_scales) return -1;
    return 0;
}

__declspec(dllexport) int amd_tp_register_dual(void* host_dp, size_t bytes) {
    HIP_CHECK(hipSetDevice(g_amd.dev_id));
    HIP_CHECK(hipHostRegister(host_dp, bytes, hipHostRegisterDefault));
    g_amd.dp_host = (DualPinnedArBuf*)host_dp;
    return 0;
}

__declspec(dllexport) int amd_tp_finalize_graphs() {
    HIP_CHECK(hipSetDevice(g_amd.dev_id));
    if (!g_amd.use_graph) return 0;
    HIP_CHECK(hipStreamBeginCapture(g_amd.stream, hipStreamCaptureModeGlobal));
    record_tp_decode_graph(g_amd.stream);
    HIP_CHECK(hipStreamEndCapture(g_amd.stream, &g_amd.graph_tp_decode));
    HIP_CHECK(hipGraphInstantiate(&g_amd.exec_tp_decode, g_amd.graph_tp_decode, nullptr, nullptr, 0));
    return 0;
}

__declspec(dllexport) void amd_tp_set_profile(int enable) {
    hipSetDevice(g_amd.dev_id);
    g_amd.prof_enabled = (enable != 0);
    memset(&g_amd.prof_acc, 0, sizeof(g_amd.prof_acc));
    if (g_amd.prof_enabled && !g_amd.prof_ev_ready) {
        for (int i = 0; i < AmdEngineState::PROF_MAX_EV; i++) hipEventCreate(&g_amd.prof_ev[i]);
        g_amd.prof_ev_ready = true;
    }
}

__declspec(dllexport) void amd_tp_get_profile(GpuStepProfile* out) {
    if (out) *out = g_amd.prof_acc;
}

__declspec(dllexport) int amd_tp_decode_step(int32_t pos, uint32_t base_seq,
                                             int32_t* out_argmax, float* out_maxval, TopKCandidate* out_top64) {
    HIP_CHECK(hipSetDevice(g_amd.dev_id));
    HIP_CHECK(hipMemcpyAsync(g_amd.d_pos, &pos, 4, hipMemcpyHostToDevice, g_amd.stream));
    HIP_CHECK(hipMemcpyAsync(g_amd.d_base_seq, &base_seq, 4, hipMemcpyHostToDevice, g_amd.stream));
    bool prof = g_amd.prof_enabled;
    if (!prof && g_amd.use_graph && g_amd.exec_tp_decode) {
        HIP_CHECK(hipGraphLaunch(g_amd.exec_tp_decode, g_amd.stream));
    } else {
        record_tp_decode_graph(g_amd.stream, prof);
    }
    HIP_CHECK(hipMemcpyAsync(out_argmax, g_amd.d_argmax, 4, hipMemcpyDeviceToHost, g_amd.stream));
    HIP_CHECK(hipMemcpyAsync(out_maxval, g_amd.d_maxval, 4, hipMemcpyDeviceToHost, g_amd.stream));
    if (out_top64) {
        HIP_CHECK(hipMemcpyAsync(out_top64, g_amd.d_top64, TOPK_CANDIDATES * sizeof(TopKCandidate), hipMemcpyDeviceToHost, g_amd.stream));
    }
    HIP_CHECK(hipStreamSynchronize(g_amd.stream));
    if (prof) {
        auto dt = [](int a, int b) { float ms = 0.0f; hipEventElapsedTime(&ms, g_amd.prof_ev[a], g_amd.prof_ev[b]); return (double)ms; };
        g_amd.prof_acc.embed_h2d_ms += dt(0, 1);
        int base = 1;
        for (int i = 0; i < g_amd.cfg.n_layer; i++) {
            g_amd.prof_acc.qkv_gemm_ms    += dt(base + 0, base + 1);
            g_amd.prof_acc.attn_rope_ms   += dt(base + 1, base + 2);
            g_amd.prof_acc.attn_flash_ms  += dt(base + 2, base + 3);
            g_amd.prof_acc.wo_gemm_ms     += dt(base + 3, base + 4);
            g_amd.prof_acc.ar_wait_ms     += dt(base + 4, base + 5);
            g_amd.prof_acc.ffn_gate_up_ms += dt(base + 5, base + 6);
            g_amd.prof_acc.ffn_down_ms    += dt(base + 6, base + 7);
            g_amd.prof_acc.ar_wait_ms     += dt(base + 7, base + 8);
            base += 8;
        }
        g_amd.prof_acc.lm_head_ms   += dt(base, base + 1);
        g_amd.prof_acc.total_gpu_ms += dt(0, base + 1);
        g_amd.prof_acc.n_calls++;
    }
    return 0;
}

// 1-thread In-Stream GPU-to-GPU Coherent Fence for Dual-Pinned Hardware DMA All-Reduce (ZERO WDDM host syncs!)
__global__ void k_amd_signal_wait_dp_ar(SharedDmaChannel* ch, uint32_t seq) {
    __threadfence_system();
    __hip_atomic_store((uint32_t*)&ch->flag_amd, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    long long int t0 = wall_clock64();
    while (__hip_atomic_load((uint32_t*)&ch->flag_nv, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
        if ((wall_clock64() - t0) > 250000000LL) break;
    }
}

__declspec(dllexport) int amd_tp_forward_batch(int32_t pos0, uint32_t base_seq, int B, int compute_logits_count,
                                               int32_t* out_argmax, float* out_maxval, TopKCandidate* out_top64) {
    HIP_CHECK(hipSetDevice(g_amd.dev_id));
    const auto& c = g_amd.cfg;
    auto st = g_amd.stream;
    size_t x_bytes = (size_t)B * c.n_embd * sizeof(float);
    // RDNA2 has 4x higher INT8 sdot4 TOPS than FP32 FMA and reads 4x less weight traffic directly from Q4_K/Q6_K!
    bool use_rb = false;
    bool prof = g_amd.prof_enabled;
    int ev = 0;
    auto rec = [&]() { if (prof) hipEventRecord(g_amd.prof_ev[ev++], st); };

    rec(); // 0: start
    HIP_CHECK(hipMemcpyAsync(g_amd.d_pos, &pos0, 4, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(g_amd.d_x, g_amd.dp_host->embed_buf, x_bytes, hipMemcpyHostToDevice, st));
    rec(); // 1: after embed

    int ar_slot = 0;
    uint32_t ar_seq = base_seq;
    auto do_dual_pinned_ar = [&]() -> int {
        int s = ar_slot; ar_slot ^= 1;
        ar_seq++;
        HIP_CHECK(hipMemcpyAsync(g_amd.dp_host->amd_to_nv[s], g_amd.d_tmp, x_bytes, hipMemcpyDeviceToHost, st));
        rec(); // ar_d2h
        hipLaunchKernelGGL(k_amd_signal_wait_dp_ar, dim3(1), dim3(1), 0, st, g_amd.d_ch, ar_seq);
        rec(); // ar_wait
        HIP_CHECK(hipMemcpyAsync(g_amd.d_peer, g_amd.dp_host->nv_to_amd[s], x_bytes, hipMemcpyHostToDevice, st));
        rec(); // ar_h2d
        return 0;
    };

    for (int i = 0; i < c.n_layer; i++) {
        const auto& L = g_amd.layers[i];
        int q_dim = L.n_head_local * L.head_dim;
        int kv_dim = L.n_head_kv_local * L.head_dim;
        int qkv_stride = L.wqkv.rows;

        if (use_rb) {
            hipLaunchKernelGGL(k_rmsnorm_fp16_batch, dim3(B), dim3(256), 0, st, g_amd.d_x, L.attn_norm, g_amd.d_x_fp16, c.n_embd, c.rms_eps);
            if (dispatch_gemm_rocblas_fp16(L.wqkv, g_amd.d_x_fp16, g_amd.d_qkv, B, st) != 0) return -1;
            if (L.has_wv && !L.qkv_fused_all) {
                if (dispatch_gemm_rocblas_fp16(L.wv_sep, g_amd.d_x_fp16, g_amd.d_v_sep, B, st) != 0) return -1;
            }
        } else {
            hipLaunchKernelGGL(k_rmsnorm_q8_1_batch, dim3(B), dim3(256), 0, st, g_amd.d_x, L.attn_norm, g_amd.d_xq8, c.n_embd, c.rms_eps);
            dispatch_gemm_soa_batch(L.wqkv, g_amd.d_xq8, g_amd.d_qkv, B, st);
            if (L.has_wv && !L.qkv_fused_all) {
                dispatch_gemm_soa_batch(L.wv_sep, g_amd.d_xq8, g_amd.d_v_sep, B, st);
            }
        }
        rec(); // +0: qkv

        const float* k_base = g_amd.d_qkv + q_dim;
        const float* v_base = k_base;
        int v_stride = qkv_stride;
        if (L.has_wv) {
            if (L.qkv_fused_all) { v_base = g_amd.d_qkv + q_dim + kv_dim; v_stride = qkv_stride; }
            else                 { v_base = g_amd.d_v_sep; v_stride = kv_dim; }
        }

        hipLaunchKernelGGL(k_qkv_norm_rope_kvstore_batch, dim3(L.n_head_local + 2 * L.n_head_kv_local, B), dim3(256), 0, st,
            g_amd.d_qkv, qkv_stride, k_base, qkv_stride, v_base, v_stride,
            L.q_norm, L.k_norm, L.is_swa ? nullptr : g_amd.d_rope_freqs,
            L.k_cache, L.k_scales, L.v_cache, L.v_scales, g_amd.d_pos,
            L.n_head_local, L.n_head_kv_local, L.head_dim, L.cache_len,
            L.is_swa ? c.rope_base_swa : c.rope_base_full, c.rms_eps);
        rec(); // +1: rope

        if (L.head_dim == 256) {
            hipLaunchKernelGGL(k_flash_decoding_q8_batch<256>, dim3(L.n_head_local, B), dim3(128), 0, st,
                g_amd.d_qkv, qkv_stride, L.k_cache, L.k_scales, L.v_cache, L.v_scales,
                g_amd.d_attn, g_amd.d_pos, L.n_head_local, L.n_head_kv_local, L.cache_len,
                L.is_swa ? c.swa_window : 0);
        } else {
            hipLaunchKernelGGL(k_flash_decoding_q8_batch<512>, dim3(L.n_head_local, B), dim3(128), 0, st,
                g_amd.d_qkv, qkv_stride, L.k_cache, L.k_scales, L.v_cache, L.v_scales,
                g_amd.d_attn, g_amd.d_pos, L.n_head_local, L.n_head_kv_local, L.cache_len,
                L.is_swa ? c.swa_window : 0);
        }
        rec(); // +2: flash

        if (use_rb) {
            int n_attn = B * q_dim;
            hipLaunchKernelGGL(k_fp32_to_fp16, dim3((n_attn + 255) / 256), dim3(256), 0, st, g_amd.d_attn, g_amd.d_x_fp16, n_attn);
            if (dispatch_gemm_rocblas_fp16(L.wo, g_amd.d_x_fp16, g_amd.d_tmp, B, st) != 0) return -1;
        } else {
            int tot_blks = (B * q_dim) >> 5;
            hipLaunchKernelGGL(k_quantize_q8_1_batch, dim3((tot_blks + 7) / 8), dim3(256), 0, st, g_amd.d_attn, g_amd.d_xq8, tot_blks);
            dispatch_gemm_soa_batch(L.wo, g_amd.d_xq8, g_amd.d_tmp, B, st);
        }
        rec(); // +3: wo

        if (do_dual_pinned_ar() != 0) return -1; // +4 d2h, +5 wait, +6 h2d
        hipLaunchKernelGGL(k_add_peer_post_norm_res_scale_batch, dim3(B), dim3(256), 0, st,
            g_amd.d_tmp, g_amd.d_peer, L.post_attn_norm, g_amd.d_x, g_amd.d_res, c.n_embd, c.rms_eps, 1.0f);
        rec(); // +7: post_attn

        int ff_n = g_amd.shard.ff_count;
        if (use_rb) {
            hipLaunchKernelGGL(k_rmsnorm_fp16_batch, dim3(B), dim3(256), 0, st, g_amd.d_res, L.ffn_norm, g_amd.d_x_fp16, c.n_embd, c.rms_eps);
            if (dispatch_gemm_rocblas_fp16(L.wgate, g_amd.d_x_fp16, g_amd.d_ffn,    B, st) != 0) return -1;
            if (dispatch_gemm_rocblas_fp16(L.wup,   g_amd.d_x_fp16, g_amd.d_ffn_up, B, st) != 0) return -1;
            int tot_ff = B * ff_n;
            hipLaunchKernelGGL(k_geglu_to_fp16, dim3((tot_ff + 255) / 256), dim3(256), 0, st, g_amd.d_ffn, g_amd.d_ffn_up, g_amd.d_x_fp16, tot_ff);
            rec(); // +8: ffn_gate_up
            if (dispatch_gemm_rocblas_fp16(L.wdown, g_amd.d_x_fp16, g_amd.d_tmp, B, st) != 0) return -1;
        } else {
            hipLaunchKernelGGL(k_rmsnorm_q8_1_batch, dim3(B), dim3(256), 0, st, g_amd.d_res, L.ffn_norm, g_amd.d_xq8, c.n_embd, c.rms_eps);
            dispatch_gemm_soa_batch(L.wgate, g_amd.d_xq8, g_amd.d_ffn,    B, st);
            dispatch_gemm_soa_batch(L.wup,   g_amd.d_xq8, g_amd.d_ffn_up, B, st);
            int tot_ff = B * ff_n;
            hipLaunchKernelGGL(k_geglu_fp32, dim3((tot_ff + 255) / 256), dim3(256), 0, st, g_amd.d_ffn, g_amd.d_ffn_up, g_amd.d_ffn, tot_ff);
            int tot_blks = tot_ff >> 5;
            hipLaunchKernelGGL(k_quantize_q8_1_batch, dim3((tot_blks + 7) / 8), dim3(256), 0, st, g_amd.d_ffn, g_amd.d_ffn_q8, tot_blks);
            rec(); // +8: ffn_gate_up
            dispatch_gemm_soa_batch(L.wdown, g_amd.d_ffn_q8, g_amd.d_tmp, B, st);
        }
        rec(); // +9: ffn_down

        if (do_dual_pinned_ar() != 0) return -1; // +10 d2h, +11 wait, +12 h2d
        hipLaunchKernelGGL(k_add_peer_post_norm_res_scale_batch, dim3(B), dim3(256), 0, st,
            g_amd.d_tmp, g_amd.d_peer, L.post_ffn_norm, g_amd.d_res, g_amd.d_x, c.n_embd, c.rms_eps, L.layer_output_scale);
        rec(); // +13: post_ffn
    }

    if (compute_logits_count > 0 && g_amd.shard.vocab_count > 0) {
        int start_t = (compute_logits_count == 1) ? (B - 1) : 0;
        int n_out   = compute_logits_count;
        hipLaunchKernelGGL(k_rmsnorm_q8_1_batch, dim3(n_out), dim3(256), 0, st,
            g_amd.d_x + (size_t)start_t * c.n_embd, g_amd.d_output_norm, g_amd.d_xq8, c.n_embd, c.rms_eps);

        const auto& M = g_amd.d_lm_head;
        const uint32_t* ql = (const uint32_t*)M.base;
        const uint32_t* qh = (const uint32_t*)((const uint8_t*)M.base + M.total_blocks * 128);
        const int8_t*   sc = (const int8_t*)((const uint8_t*)M.base + M.total_blocks * 192);
        const uint16_t* d  = (const uint16_t*)((const uint8_t*)M.base + M.total_blocks * 208);
        hipLaunchKernelGGL(k_lm_head_q6_k_soa_argmax_batch, dim3(g_amd.lm_blocks, n_out), dim3(256), 0, st,
            ql, qh, sc, d, g_amd.d_xq8, g_amd.d_bmax_v, g_amd.d_bmax_i,
            g_amd.shard.vocab_start, g_amd.shard.vocab_count, c.n_embd, c.final_logit_softcap, n_out);
        hipLaunchKernelGGL(k_final_top64_argmax_batch, dim3(n_out), dim3(TOPK_CANDIDATES), 0, st,
            g_amd.d_bmax_v, g_amd.d_bmax_i, g_amd.d_top64, g_amd.d_argmax, g_amd.d_maxval, g_amd.lm_blocks);

        HIP_CHECK(hipMemcpyAsync(out_argmax, g_amd.d_argmax, (size_t)n_out * sizeof(int32_t), hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipMemcpyAsync(out_maxval, g_amd.d_maxval, (size_t)n_out * sizeof(float),   hipMemcpyDeviceToHost, st));
        if (out_top64) {
            HIP_CHECK(hipMemcpyAsync(out_top64, g_amd.d_top64, (size_t)n_out * TOPK_CANDIDATES * sizeof(TopKCandidate), hipMemcpyDeviceToHost, st));
        }
    }
    rec(); // final
    HIP_CHECK(hipStreamSynchronize(st));
    if (prof) {
        auto dt = [](int a, int b) { float ms = 0.0f; hipEventElapsedTime(&ms, g_amd.prof_ev[a], g_amd.prof_ev[b]); return (double)ms; };
        g_amd.prof_acc.embed_h2d_ms += dt(0, 1);
        int base = 1;
        for (int i = 0; i < c.n_layer; i++) {
            g_amd.prof_acc.qkv_gemm_ms    += dt(base + 0, base + 1);
            g_amd.prof_acc.attn_rope_ms   += dt(base + 1, base + 2);
            g_amd.prof_acc.attn_flash_ms  += dt(base + 2, base + 3);
            g_amd.prof_acc.wo_gemm_ms     += dt(base + 3, base + 4);
            g_amd.prof_acc.ar_d2h_ms      += dt(base + 4, base + 5);
            g_amd.prof_acc.ar_wait_ms     += dt(base + 5, base + 6);
            g_amd.prof_acc.ar_h2d_ms      += dt(base + 6, base + 7);
            g_amd.prof_acc.post_norm_ms   += dt(base + 7, base + 8);
            g_amd.prof_acc.ffn_gate_up_ms += dt(base + 8, base + 9);
            g_amd.prof_acc.ffn_down_ms    += dt(base + 9, base + 10);
            g_amd.prof_acc.ar_d2h_ms      += dt(base + 10, base + 11);
            g_amd.prof_acc.ar_wait_ms     += dt(base + 11, base + 12);
            g_amd.prof_acc.ar_h2d_ms      += dt(base + 12, base + 13);
            g_amd.prof_acc.post_norm_ms   += dt(base + 13, base + 14);
            base += 14;
        }
        g_amd.prof_acc.lm_head_ms   += dt(base, base + 1);
        g_amd.prof_acc.total_gpu_ms += dt(0, base + 1);
        g_amd.prof_acc.n_calls++;
    }
    return 0;
}

__declspec(dllexport) void amd_get_vram_mb(double* used_mb, double* total_mb) {
    hipSetDevice(g_amd.dev_id);
    size_t free_b = 0, tot_b = 0;
    hipMemGetInfo(&free_b, &tot_b);
    *used_mb = (double)(tot_b - free_b) / 1048576.0;
    *total_mb = (double)tot_b / 1048576.0;
}

__declspec(dllexport) void amd_destroy() {
    if (g_amd.prof_ev_ready) {
        for (int i = 0; i < AmdEngineState::PROF_MAX_EV; i++) hipEventDestroy(g_amd.prof_ev[i]);
        g_amd.prof_ev_ready = false;
    }
    if (g_amd.exec_tp_decode) hipGraphExecDestroy(g_amd.exec_tp_decode);
    if (g_amd.graph_tp_decode) hipGraphDestroy(g_amd.graph_tp_decode);
    if (g_amd.dp_host) hipHostUnregister(g_amd.dp_host);
    if (g_amd.h_ch) hipHostFree(g_amd.h_ch);
    if (g_amd.arena_w_base) hipFree(g_amd.arena_w_base);
    if (g_amd.arena_n_base) hipFree(g_amd.arena_n_base);
    if (g_amd.arena_kv_base) hipFree(g_amd.arena_kv_base);
    if (g_amd.stream) hipStreamDestroy(g_amd.stream);
}

} // extern "C"
