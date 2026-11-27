// quant_defs.h - Gemma4-MultiDMA v6:
//   - Exact GGML Q4_K (144B), Q6_K (210B), 16B-aligned Q8_1 (48B)
//   - Load-time SoA Weight Repacking descriptors (0 extra VRAM, 100% bit-exact!)
//   - Asymmetric Tensor Parallelism (TP) shard config + 2-slot Coherent K2K All-Reduce channel
//   - Vocab-Parallel LM Head Top-64 exchange + Batched Speculative Verification
#pragma once

#include <stdint.h>

#define QK_K 256
#define K_SCALE_SIZE 12
#define QK8_1 32
#define PREFILL_MAX_BATCH 128
#define SPEC_MAX_BATCH 12
#define TOPK_CANDIDATES 64

enum GgmlType : uint32_t {
    GGML_TYPE_F32  = 0,
    GGML_TYPE_F16  = 1,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q6_K = 14,
};

#pragma pack(push, 1)
struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[K_SCALE_SIZE];
    uint8_t  qs[QK_K / 2];
};

struct block_q6_K {
    uint8_t  ql[QK_K / 2];
    uint8_t  qh[QK_K / 4];
    int8_t   scales[QK_K / 16];
    uint16_t d;
};
#pragma pack(pop)

// 48-byte (16-byte aligned!) Q8_1 activation block so qs[0..15] and qs[16..31] are ALWAYS 16B-aligned int4!
struct alignas(16) block_q8_1 {
    int8_t   qs[QK8_1]; // offset 0..31 (16-byte aligned!)
    float    d;         // offset 32..35
    float    s;         // offset 36..39
    uint32_t pad[2];    // offset 40..47
};

static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 bytes");
static_assert(sizeof(block_q8_1) == 48,  "block_q8_1 must be 48 bytes (16B aligned)");

// Load-time SoA Repacked Matrix handle (single GPU allocation, ZERO extra VRAM, 128B-aligned!)
// - For Q4_K (144 B/blk):
//     qs  = base                           (total_blocks * 128 B, 128B aligned)
//     hdr = base + total_blocks * 128      (total_blocks * 16 B,  16B aligned uint4:
//           x = d_f16 | (dmin_f16 << 16)
//           y = lo32(sc[0..7] packed 6-bit)
//           z = hi16(sc[0..7]) | (lo16(mn[0..7]) << 16)
//           w = hi32(mn[0..7] packed 6-bit))
// - For Q6_K (210 B/blk):
//     ql     = base                        (total_blocks * 128 B, 128B aligned)
//     qh     = base + total_blocks * 128   (total_blocks * 64 B,   64B aligned)
//     scales = base + total_blocks * 192   (total_blocks * 16 B,   16B aligned)
//     d      = base + total_blocks * 208   (total_blocks * 2 B,     2B aligned)
struct RepackedMat {
    void*    base = nullptr;
    size_t   total_blocks = 0;
    uint32_t type = GGML_TYPE_Q4_K;
    int      rows = 0;
    int      cols = 0;
};

struct TopKCandidate {
    float   val;
    int32_t idx;
};

// Coherent Zero-Copy GPU-to-GPU Channel (hipHostMallocCoherent | hipHostMallocMapped + cudaHostRegisterMapped)
// Supports BOTH:
//   - Asymmetric Tensor Parallelism (2-slot ping-pong K2K All-Reduce + Embed broadcast + AMD Vocab Top-64!)
//   - Legacy Pipeline Parallelism (nv_to_amd / amd_to_nv)
struct alignas(64) SharedDmaChannel {
    volatile uint32_t flag_nv;        // offset 0   (NV release flag for K2K All-Reduce)
    uint32_t pad0[15];
    volatile uint32_t flag_amd;       // offset 64  (AMD release flag for K2K All-Reduce)
    uint32_t pad1[15];
    volatile uint32_t flag_lm_ready;  // offset 128 (NV signals RX 570 the instant Layer 59 x_norm is ready!)
    uint32_t pad2[15];

    // 2 alternating slots (seq & 1) -> 100% race-free full-duplex K2K All-Reduce across all 120 barriers!
    float nv_ar[2][8192];             // 64 KB (NV writes, AMD reads)
    float amd_ar[2][8192];            // 64 KB (AMD writes, NV reads)

    // CPU-dequantized single-token / small-batch embedding broadcast (0 cross-GPU sync needed!)
    float embed_in[SPEC_MAX_BATCH * 8192]; // 384 KB

    // Layer-59 normalized hidden state streamed directly to RX 570 for 3-GPU Parallel LM Head!
    float lm_in_f32[SPEC_MAX_BATCH * 8192]; // 384 KB
};

struct Gemma4Config {
    int n_layer;
    int n_embd;
    int n_ff;
    int n_vocab;
    int n_head;
    int n_head_kv_swa;
    int n_head_kv_full;
    int head_dim_swa;
    int head_dim_full;
    int swa_window;
    float rope_base_swa;
    float rope_base_full;
    float rms_eps;
    float final_logit_softcap;
    int max_ctx;
    int is_swa[64];
    int n_head_kv[64];
};

// Asymmetric TP shard specification for a single GPU (GPU 0 = NV, GPU 1 = AMD)
struct TpShardSpec {
    int ff_start;      // multiple of 256 (e.g. 0 for NV, 12800 for AMD)
    int ff_count;      // multiple of 256 (e.g. 12800 for NV, 8704 for AMD)
    int swa_kv_start;  // e.g. 0 for NV, 9 for AMD
    int swa_kv_count;  // e.g. 9 for NV, 7 for AMD
    int full_kv_start; // e.g. 0 for NV, 2 for AMD
    int full_kv_count; // e.g. 2 for NV, 2 for AMD
    int vocab_start;   // e.g. 0 for NV, 139264 for AMD
    int vocab_count;   // e.g. 139264 for NV, 122880 for AMD
};

struct LayerWeightsMeta {
    int layer_idx;
    int is_swa;
    int head_dim;
    int n_head_kv;
    int has_wv;

    uint32_t type_wq, type_wk, type_wv, type_wo;
    uint32_t type_wgate, type_wup, type_wdown;

    const void* attn_norm;
    const void* wq;
    const void* wk;
    const void* wv;
    const void* wo;
    const void* q_norm;
    const void* k_norm;
    const void* post_attn_norm;
    const void* ffn_norm;
    const void* wgate;
    const void* wup;
    const void* wdown;
    const void* post_ffn_norm;
    float       layer_output_scale;
};

// DMA transport mode
enum DmaMode : int {
    DMA_COHERENT_K2K = 0, // Always Coherent K2K Zero-Copy
    DMA_DUAL_PINNED  = 1, // Always Dual-Pinned Main-Memory Async Hardware DMA
    DMA_AUTO         = 2, // Adaptive Hybrid: <=threshold -> In-Graph Coherent K2K, >threshold -> Dual-Pinned Hardware DMA!
};

// Dual-Pinned Host Buffer layout for large batched TP All-Reduce (2 alternating slots = 100% race-free, exact FP32!)
struct DualPinnedArBuf {
    float nv_to_amd[2][PREFILL_MAX_BATCH * 8192]; // 2 x 4.0 MB (exact FP32!)
    float amd_to_nv[2][PREFILL_MAX_BATCH * 8192]; // 2 x 4.0 MB
    float embed_buf[PREFILL_MAX_BATCH * 8192];    // 4.0 MB
};

// Detailed per-stage GPU event profiler breakdown (0 overhead when profiling is OFF!)
struct GpuStepProfile {
    double embed_h2d_ms;
    double qkv_gemm_ms;
    double attn_rope_ms;
    double attn_flash_ms;
    double wo_gemm_ms;
    double ar_d2h_ms;
    double ar_wait_ms;
    double ar_h2d_ms;
    double post_norm_ms;
    double ffn_gate_up_ms;
    double ffn_down_ms;
    double lm_head_ms;
    double total_gpu_ms;
    int    n_calls;
};
