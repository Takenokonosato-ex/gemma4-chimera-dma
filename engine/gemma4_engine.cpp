// gemma4_engine.cpp - Gemma4-MultiDMA v6 (ZERO model edits, ZERO quality loss!):
//   1. Asymmetric Cross-Vendor Tensor Parallelism (RTX 4070 Ti ~58.5% + RX 6600 XT ~41.5% in parallel on ALL 60 layers!)
//   2. Load-Time SoA Weight Repacking (128B-aligned Q4_K/Q6_K, branchless scale unpack, 0 extra VRAM)
//   3. Fused QKV, Fused Gate+Up+GeGLU+Q8_1, Fused In-Graph K2K All-Reduce + Dual-RMSNorm + Q8_1 (120 barriers/tok!)
//   4. Vocabulary-Parallel LM Head (both GPUs search their vocab shards in parallel & merge Top-64!)
//   5. Flash-Decoding (4-warp Split-K Online Softmax, UNLIMITED context length!)
//   6. cuBLAS Tensor Core FP16 + rocBLAS FP16 GEMM Prefill (B<=64) with 2-slot Dual-Pinned Full-Duplex All-Reduce
//   7. Lossless Prompt-Lookup (N-gram) Speculative Decoding (mathematically 100% exact greedy & stochastic verification!)
//   8. Full OpenAI-Compatible HTTP/1.1 + SSE Streaming Server (--server) + KV Prefix Cache Reuse

#define NOMINMAX
#include "http_server.h"

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <atomic>
#include <random>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <algorithm>

#include "quant_defs.h"
#include "gguf_reader.h"
#include "repack_helpers.h"

static double NowMs() {
    static LARGE_INTEGER freq = []() { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;
}

typedef void (*BarrierFn)(void* ctx);

struct SpinBarrier {
    std::atomic<uint32_t> arrived{0};
    std::atomic<uint32_t> phase{0};
    void Wait() {
        uint32_t p = phase.load(std::memory_order_acquire);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == 1) {
            arrived.store(0, std::memory_order_relaxed);
            phase.store(p + 1, std::memory_order_release);
        } else {
            while (phase.load(std::memory_order_acquire) == p) { _mm_pause(); }
        }
    }
    static void Callback(void* ctx) { ((SpinBarrier*)ctx)->Wait(); }
};

struct NvTpApi {
    HMODULE dll = nullptr;
    int  (*init)(const Gemma4Config*, const TpShardSpec*, size_t, size_t, const void*, const void*, const void*, int) = nullptr;
    int  (*load_layer)(int, const LayerWeightsMeta*) = nullptr;
    int  (*register_shared)(void*, size_t) = nullptr;
    int  (*register_dual)(void*, size_t) = nullptr;
    int  (*finalize_graphs)() = nullptr;
    int  (*decode_step)(int32_t, uint32_t, int32_t*, float*, TopKCandidate*) = nullptr;
    int  (*forward_batch)(int32_t, uint32_t, int, int, int32_t*, float*, TopKCandidate*) = nullptr;
    void (*set_profile)(int) = nullptr;
    void (*get_profile)(GpuStepProfile*) = nullptr;
    void (*get_vram)(double*, double*) = nullptr;
    void (*destroy)() = nullptr;

    bool Load() {
        dll = LoadLibraryA("gemma4_nv.dll");
        if (!dll) { fprintf(stderr, "Failed to load gemma4_nv.dll\n"); return false; }
        #define S(v,n) v = (decltype(v))GetProcAddress(dll, n)
        S(init, "nv_tp_init"); S(load_layer, "nv_tp_load_layer");
        S(register_shared, "nv_tp_register_shared"); S(register_dual, "nv_tp_register_dual");
        S(finalize_graphs, "nv_tp_finalize_graphs"); S(decode_step, "nv_tp_decode_step");
        S(forward_batch, "nv_tp_forward_batch"); S(set_profile, "nv_tp_set_profile");
        S(get_profile, "nv_tp_get_profile"); S(get_vram, "nv_get_vram_mb"); S(destroy, "nv_destroy");
        #undef S
        return init && load_layer && decode_step && forward_batch;
    }
};

struct AmdTpApi {
    HMODULE dll = nullptr;
    int  (*init)(const Gemma4Config*, const TpShardSpec*, size_t, size_t, const void*, const void*, const void*, int, void**, size_t*) = nullptr;
    int  (*load_layer)(int, const LayerWeightsMeta*) = nullptr;
    int  (*register_dual)(void*, size_t) = nullptr;
    int  (*finalize_graphs)() = nullptr;
    int  (*decode_step)(int32_t, uint32_t, int32_t*, float*, TopKCandidate*) = nullptr;
    int  (*forward_batch)(int32_t, uint32_t, int, int, int32_t*, float*, TopKCandidate*) = nullptr;
    void (*set_profile)(int) = nullptr;
    void (*get_profile)(GpuStepProfile*) = nullptr;
    void (*get_vram)(double*, double*) = nullptr;
    void (*destroy)() = nullptr;

    bool Load() {
        dll = LoadLibraryA("gemma4_amd.dll");
        if (!dll) { fprintf(stderr, "Failed to load gemma4_amd.dll\n"); return false; }
        #define S(v,n) v = (decltype(v))GetProcAddress(dll, n)
        S(init, "amd_tp_init"); S(load_layer, "amd_tp_load_layer");
        S(register_dual, "amd_tp_register_dual"); S(finalize_graphs, "amd_tp_finalize_graphs");
        S(decode_step, "amd_tp_decode_step"); S(forward_batch, "amd_tp_forward_batch");
        S(set_profile, "amd_tp_set_profile"); S(get_profile, "amd_tp_get_profile");
        S(get_vram, "amd_get_vram_mb"); S(destroy, "amd_destroy");
        #undef S
        return init && load_layer && decode_step && forward_batch;
    }
};

static LayerWeightsMeta BuildLayerMeta(const GgufFile& gguf, int il) {
    LayerWeightsMeta m = {};
    m.layer_idx = il;
    m.is_swa = gguf.cfg.is_swa[il];
    m.head_dim = m.is_swa ? gguf.cfg.head_dim_swa : gguf.cfg.head_dim_full;
    m.n_head_kv = gguf.cfg.n_head_kv[il];

    auto get = [&](const char* suffix, bool required = true) -> const GgufTensorInfo* {
        char buf[128]; snprintf(buf, sizeof(buf), "blk.%d.%s", il, suffix);
        const GgufTensorInfo* t = gguf.Find(buf);
        if (!t && required) { fprintf(stderr, "[ERROR] Missing tensor: %s\n", buf); exit(1); }
        return t;
    };

    auto* t_an  = get("attn_norm.weight"); auto* t_wq  = get("attn_q.weight");
    auto* t_wk  = get("attn_k.weight");    auto* t_wv  = get("attn_v.weight", false);
    auto* t_wo  = get("attn_output.weight"); auto* t_qn = get("attn_q_norm.weight");
    auto* t_kn  = get("attn_k_norm.weight"); auto* t_pan = get("post_attention_norm.weight");
    auto* t_fn  = get("ffn_norm.weight");  auto* t_wg  = get("ffn_gate.weight");
    auto* t_wu  = get("ffn_up.weight");    auto* t_wd  = get("ffn_down.weight");
    auto* t_pfn = get("post_ffw_norm.weight"); auto* t_los = get("layer_output_scale.weight", false);

    m.attn_norm = t_an->ptr;
    m.wq = t_wq->ptr; m.type_wq = t_wq->type;
    m.wk = t_wk->ptr; m.type_wk = t_wk->type;
    if (t_wv) { m.has_wv = 1; m.wv = t_wv->ptr; m.type_wv = t_wv->type; }
    m.wo = t_wo->ptr; m.type_wo = t_wo->type;
    m.q_norm = t_qn->ptr; m.k_norm = t_kn->ptr; m.post_attn_norm = t_pan->ptr;
    m.ffn_norm = t_fn->ptr;
    m.wgate = t_wg->ptr; m.type_wgate = t_wg->type;
    m.wup   = t_wu->ptr; m.type_wup   = t_wu->type;
    m.wdown = t_wd->ptr; m.type_wdown = t_wd->type;
    m.post_ffn_norm = t_pfn->ptr;
    m.layer_output_scale = t_los ? *(const float*)t_los->ptr : 1.0f;
    return m;
}

static std::string ExtractModelStem(const std::string& path) {
    size_t slash = path.find_last_of("\\/");
    std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    size_t dot = base.find_last_of('.');
    if (dot != std::string::npos) base = base.substr(0, dot);
    return base.empty() ? "gemma4-31b" : base;
}

// ============================================================================
// Asymmetric TP + Hybrid DMA + Speculative Decoding Runtime
// ============================================================================
struct EngineStats {
    std::atomic<uint64_t> k2k_allreduces{0};
    std::atomic<uint64_t> dual_pinned_allreduces{0};
    std::atomic<uint64_t> spec_drafts_proposed{0};
    std::atomic<uint64_t> spec_drafts_accepted{0};
    std::atomic<uint64_t> spec_verify_batches{0};
    std::atomic<uint64_t> total_requests{0};
    std::atomic<uint64_t> prefix_cache_hits{0};
    double last_prefill_tps = 0.0;
    double last_decode_tps = 0.0;
};

struct Rx570VkApi {
    HMODULE dll = nullptr;
    int    (*init)(const void*, int, int, int, float, const char*) = nullptr;
    int    (*wait_warm)(const volatile uint32_t*, uint32_t) = nullptr;
    int    (*lm_head)(const float*, int, int32_t*, float*, TopKCandidate*) = nullptr;
    double (*get_vram)() = nullptr;
    void   (*destroy)() = nullptr;

    bool Load() {
        dll = LoadLibraryA("gemma4_rx570_vk.dll");
        if (!dll) { fprintf(stderr, "[WARN] gemma4_rx570_vk.dll not found, falling back to 2-GPU.\n"); return false; }
        #define S(v,n) v = (decltype(v))GetProcAddress(dll, n)
        S(init, "rx570_vk_init"); S(wait_warm, "rx570_vk_wait_warm"); S(lm_head, "rx570_vk_lm_head");
        S(get_vram, "rx570_vk_get_vram_mb"); S(destroy, "rx570_vk_destroy");
        #undef S
        return init && wait_warm && lm_head && get_vram && destroy;
    }
};

struct AmdTpJob {
    int type = 0; // 1=decode_tp_graph, 2=forward_batch, -1=exit
    int32_t pos = 0;
    uint32_t base_seq = 0;
    int B = 1;
    int compute_logits = 1;
    int32_t* out_argmax = nullptr;
    float* out_maxval = nullptr;
    TopKCandidate* out_top64 = nullptr;
};

struct Rx570Job {
    int type = 0; // 1=lm_head, -1=exit
    uint32_t wait_seq = 0;
    int B = 1;
    int32_t* out_argmax = nullptr;
    float* out_maxval = nullptr;
    TopKCandidate* out_top64 = nullptr;
};

class Gemma4TpRuntime {
public:
    GgufFile gguf;
    NvTpApi nv;
    AmdTpApi amd;
    Rx570VkApi rx570;
    EngineStats stats;

    TpShardSpec nvShard = {}, amdShard = {};
    int rx570VocabStart = 0, rx570VocabCount = 0;
    bool useRx570 = false;
    int maxCtx = 16384;
    int useGraph = 1;
    bool enableSpeculative = true;
    int specDraftMax = 5;

    const block_q6_K* hostEmbdQ6K = nullptr;
    float embdScale = 1.0f;

    SharedDmaChannel* chHost = nullptr;
    size_t chBytes = 0;
    DualPinnedArBuf* dpBuf = nullptr;
    SpinBarrier barrier;

    std::atomic<int> jobState{0};
    AmdTpJob curJob;
    std::thread amdWorker;

    std::atomic<int> rxJobState{0};
    Rx570Job curRxJob;
    std::thread rx570Worker;
    double profNvMs = 0.0, profAmdWaitMs = 0.0, profRxWaitMs = 0.0, profRxExecMs = 0.0;
    int profDecCnt = 0;

    std::mutex inferMutex;
    std::mt19937 rng{42};

    uint32_t baseSeq = 0;
    std::vector<int32_t> cachedTokens;

    bool Init(const std::string& modelPath, int ctx, int ffNvBlocks, int swaKvNv, int fullKvNv,
              int vocabNvPct, int vocabRx570Pct, int graph, bool spec) {
        maxCtx = ctx;
        useGraph = graph;
        enableSpeculative = spec;

        if (!nv.Load() || !amd.Load()) return false;
        if (vocabRx570Pct > 0 && rx570.Load()) useRx570 = true;
        else vocabRx570Pct = 0;

        double t0 = NowMs();
        if (!gguf.Open(modelPath.c_str())) return false;
        gguf.cfg.max_ctx = maxCtx;

        const auto* t_embd = gguf.Find("token_embd.weight");
        const auto* t_on   = gguf.Find("output_norm.weight");
        const auto* t_rf   = gguf.Find("rope_freqs.weight");
        if (!t_embd || !t_on || !t_rf) return false;
        hostEmbdQ6K = (const block_q6_K*)t_embd->ptr;
        embdScale   = sqrtf((float)gguf.cfg.n_embd);

        // Compute exact 256/64-aligned 3-GPU Asymmetric Shards!
        int ff_nv = ffNvBlocks * 256;
        int vocab_rx570 = useRx570 ? (((gguf.cfg.n_vocab * vocabRx570Pct / 100) / 64) * 64) : 0;
        int vocab_nv    = ((gguf.cfg.n_vocab * vocabNvPct / 100) / 64) * 64;
        if (vocab_nv + vocab_rx570 > gguf.cfg.n_vocab) vocab_nv = gguf.cfg.n_vocab - vocab_rx570;
        int vocab_amd   = gguf.cfg.n_vocab - vocab_nv - vocab_rx570;

        nvShard         = { 0, ff_nv, 0, swaKvNv, 0, fullKvNv, 0, vocab_nv };
        amdShard        = { ff_nv, gguf.cfg.n_ff - ff_nv,
                            swaKvNv, gguf.cfg.n_head_kv_swa - swaKvNv,
                            fullKvNv, gguf.cfg.n_head_kv_full - fullKvNv,
                            vocab_nv, vocab_amd };
        rx570VocabStart = vocab_nv + vocab_amd;
        rx570VocabCount = vocab_rx570;

        printf("[3GPU] Heterogeneous Asymmetric Shard Split (ctx=%d):\n", maxCtx);
        printf("       RTX 4070 Ti (CUDA)  : FFN=%d/%d (%.1f%%), SWA-KV=%d/%d, Full-KV=%d/%d, Vocab=%d/%d (%.1f%%)\n",
               nvShard.ff_count, gguf.cfg.n_ff, 100.0 * nvShard.ff_count / gguf.cfg.n_ff,
               nvShard.swa_kv_count, gguf.cfg.n_head_kv_swa,
               nvShard.full_kv_count, gguf.cfg.n_head_kv_full,
               nvShard.vocab_count, gguf.cfg.n_vocab, 100.0 * nvShard.vocab_count / gguf.cfg.n_vocab);
        printf("       RX 6600 XT  (HIP)   : FFN=%d/%d (%.1f%%), SWA-KV=%d/%d, Full-KV=%d/%d, Vocab=%d/%d (%.1f%%)\n",
               amdShard.ff_count, gguf.cfg.n_ff, 100.0 * amdShard.ff_count / gguf.cfg.n_ff,
               amdShard.swa_kv_count, gguf.cfg.n_head_kv_swa,
               amdShard.full_kv_count, gguf.cfg.n_head_kv_full,
               amdShard.vocab_count, gguf.cfg.n_vocab, 100.0 * amdShard.vocab_count / gguf.cfg.n_vocab);
        if (useRx570) {
            printf("       RX 570      (Vulkan): Vocab-Parallel LM Head=%d/%d (%.1f%%)\n",
                   rx570VocabCount, gguf.cfg.n_vocab, 100.0 * rx570VocabCount / gguf.cfg.n_vocab);
        }

        auto calcArenaBytes = [&](const TpShardSpec& sh, size_t& outW, size_t& outKv) {
            auto mb = [](int rows, int cols, uint32_t t) -> size_t {
                size_t nb = ((size_t)rows * (size_t)cols) >> 8;
                size_t b = nb * (t == GGML_TYPE_Q4_K ? sizeof(block_q4_K) : sizeof(block_q6_K));
                return (b + 255ULL) & ~255ULL;
            };
            outW = mb(sh.vocab_count, gguf.cfg.n_embd, GGML_TYPE_Q6_K);
            outKv = 0;
            for (int il = 0; il < gguf.cfg.n_layer; il++) {
                auto m = BuildLayerMeta(gguf, il);
                int q_per_kv = gguf.cfg.n_head / m.n_head_kv;
                int kv_c = m.is_swa ? sh.swa_kv_count : sh.full_kv_count;
                int q_c  = kv_c * q_per_kv;
                int qd = q_c * m.head_dim, kvd = kv_c * m.head_dim;
                outW += mb(qd, gguf.cfg.n_embd, m.type_wq) + mb(kvd, gguf.cfg.n_embd, m.type_wk);
                if (m.has_wv) outW += mb(kvd, gguf.cfg.n_embd, m.type_wv);
                outW += mb(gguf.cfg.n_embd, qd, m.type_wo);
                outW += mb(sh.ff_count, gguf.cfg.n_embd, m.type_wgate) + mb(sh.ff_count, gguf.cfg.n_embd, m.type_wup);
                outW += mb(gguf.cfg.n_embd, sh.ff_count, m.type_wdown) + 4096;
                int clen = m.is_swa ? std::min(maxCtx, gguf.cfg.swa_window) : maxCtx;
                outKv += 2ULL * ((size_t)clen * kv_c * m.head_dim + 256) + 2ULL * ((size_t)clen * kv_c * 4 + 256);
            }
        };
        size_t nvW = 0, nvKv = 0, amdW = 0, amdKv = 0;
        calcArenaBytes(nvShard, nvW, nvKv);
        calcArenaBytes(amdShard, amdW, amdKv);
        printf("[Arena] Single-Slab Allocation: NV=%.1f MiB W + %.1f MiB KV | AMD=%.1f MiB W + %.1f MiB KV\n",
               nvW / 1048576.0, nvKv / 1048576.0, amdW / 1048576.0, amdKv / 1048576.0);

        void* chPtr = nullptr;
        if (amd.init(&gguf.cfg, &amdShard, amdW, amdKv, t_embd->ptr, t_on->ptr, t_rf->ptr, useGraph, &chPtr, &chBytes) != 0) return false;
        chHost = (SharedDmaChannel*)chPtr;
        if (nv.init(&gguf.cfg, &nvShard, nvW, nvKv, t_embd->ptr, t_on->ptr, t_rf->ptr, useGraph) != 0) return false;
        if (nv.register_shared(chHost, chBytes) != 0) return false;

        dpBuf = (DualPinnedArBuf*)VirtualAlloc(nullptr, sizeof(DualPinnedArBuf), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        memset(dpBuf, 0, sizeof(DualPinnedArBuf));
        if (nv.register_dual(dpBuf, sizeof(DualPinnedArBuf)) != 0) return false;
        if (amd.register_dual(dpBuf, sizeof(DualPinnedArBuf)) != 0) return false;

        // Parallel SoA Repack & Load across ALL 3 GPUs simultaneously!
        int nvErr = 0, amdErr = 0, rxErr = 0;
        std::thread tNv([&]() {
            for (int i = 0; i < gguf.cfg.n_layer; i++) {
                auto meta = BuildLayerMeta(gguf, i);
                if (nv.load_layer(i, &meta) != 0) { nvErr = -1; return; }
            }
        });
        std::thread tAmd([&]() {
            for (int i = 0; i < gguf.cfg.n_layer; i++) {
                auto meta = BuildLayerMeta(gguf, i);
                if (amd.load_layer(i, &meta) != 0) { amdErr = -1; return; }
            }
        });
        std::thread tRx;
        if (useRx570) {
            tRx = std::thread([&]() {
                if (rx570.init(t_embd->ptr, rx570VocabStart, rx570VocabCount,
                               gguf.cfg.n_embd, gguf.cfg.final_logit_softcap, "lm_head_q6k.spv") != 0) {
                    rxErr = -1;
                }
            });
        }
        tNv.join(); tAmd.join();
        if (tRx.joinable()) tRx.join();
        if (nvErr || amdErr || rxErr) return false;

        if (nv.finalize_graphs() != 0 || amd.finalize_graphs() != 0) return false;

        double nvUsed = 0, nvTot = 0, amdUsed = 0, amdTot = 0;
        nv.get_vram(&nvUsed, &nvTot); amd.get_vram(&amdUsed, &amdTot);
        double rxUsed = useRx570 ? rx570.get_vram() : 0.0;
        printf("[Load] SoA Repacked + Sharded 17.4 GiB across %d GPUs in %.2f s!\n", useRx570 ? 3 : 2, (NowMs() - t0) / 1000.0);
        printf("[VRAM] RTX 4070 Ti: %.0f / %.0f MiB | RX 6600 XT: %.0f / %.0f MiB | RX 570: %.0f / 8192 MiB\n",
               nvUsed, nvTot, amdUsed, amdTot, rxUsed);
        printf("[OPT ] 3-GPU Asymmetric TP + Single-Slab Arenas + SoA Repack + Flash-Decoding (ctx=%d) + Speculative=%s\n\n",
               maxCtx, enableSpeculative ? "ON (Lossless Prompt-Lookup)" : "OFF");

        // Start persistent AMD RX 6600 XT worker thread
        amdWorker = std::thread([this]() {
            while (true) {
                while (jobState.load(std::memory_order_acquire) != 1) { _mm_pause(); }
                if (curJob.type == -1) { jobState.store(2, std::memory_order_release); break; }
                if (curJob.type == 1) {
                    amd.decode_step(curJob.pos, curJob.base_seq, curJob.out_argmax, curJob.out_maxval, curJob.out_top64);
                } else if (curJob.type == 2) {
                    amd.forward_batch(curJob.pos, curJob.base_seq, curJob.B, curJob.compute_logits,
                                      curJob.out_argmax, curJob.out_maxval, curJob.out_top64);
                }
                jobState.store(2, std::memory_order_release);
            }
        });

        // Start persistent AMD RX 570 (Vulkan) 3rd-GPU worker thread!
        if (useRx570) {
            rx570Worker = std::thread([this]() {
                while (true) {
                    while (rxJobState.load(std::memory_order_acquire) != 1) { _mm_pause(); }
                    if (curRxJob.type == -1) { rxJobState.store(2, std::memory_order_release); break; }
                    if (curRxJob.type == 1) {
                        // Spin on NV's coherent Layer-59 flag (~0.2 us wake!) -> overlap RX 570 LM Head with NV + RX 6600 XT!
                        // Keep RX 570 hot (1750 MHz MCLK) while waiting for NV Layer 59 -> cuts RXexec from 17ms to ~4-5ms!
                        rx570.wait_warm(&chHost->flag_lm_ready, curRxJob.wait_seq);
                        std::atomic_thread_fence(std::memory_order_acquire);
                        double tr0 = NowMs();
                        rx570.lm_head(chHost->lm_in_f32, curRxJob.B, curRxJob.out_argmax, curRxJob.out_maxval, curRxJob.out_top64);
                        if (curRxJob.B == 1) profRxExecMs += (NowMs() - tr0);
                    }
                    rxJobState.store(2, std::memory_order_release);
                }
            });
        }

        // Warmup 1 decode step to prime graphs + WDDM queues
        ResetChannel();
        int32_t dummyTok = 0;
        std::vector<TopKCandidate> dummyCands;
        RunDecodeStep(gguf.bos_id, 0, dummyTok, dummyCands, false);
        ResetChannel();
        cachedTokens.clear();
        return true;
    }

    void ResetChannel() {
        chHost->flag_nv = 0;
        chHost->flag_amd = 0;
        chHost->flag_lm_ready = 0;
        baseSeq = 0;
    }

    // Merge 3-GPU (RTX 4070 Ti + RX 6600 XT + RX 570) Vocab-Parallel Argmax & Top-64 -> 100% Exact Global!
    void MergeVocabResults3(int32_t nvArg, float nvMax, const TopKCandidate* nvTop,
                            int32_t amdArg, float amdMax, const TopKCandidate* amdTop,
                            int32_t rxArg, float rxMax, const TopKCandidate* rxTop,
                            int32_t& outArgmax, std::vector<TopKCandidate>& outMerged, bool needTop) {
        float bestV = -1e30f; int32_t bestI = 0;
        if (nvShard.vocab_count > 0 && nvMax > bestV)   { bestV = nvMax;  bestI = nvArg; }
        if (amdShard.vocab_count > 0 && amdMax > bestV) { bestV = amdMax; bestI = amdArg; }
        if (useRx570 && rx570VocabCount > 0 && rxMax > bestV) { bestV = rxMax; bestI = rxArg; }
        outArgmax = bestI;
        if (needTop) {
            outMerged.clear();
            outMerged.reserve(3 * TOPK_CANDIDATES);
            if (nvShard.vocab_count > 0)  for (int i = 0; i < TOPK_CANDIDATES; i++) outMerged.push_back(nvTop[i]);
            if (amdShard.vocab_count > 0) for (int i = 0; i < TOPK_CANDIDATES; i++) outMerged.push_back(amdTop[i]);
            if (useRx570 && rx570VocabCount > 0) for (int i = 0; i < TOPK_CANDIDATES; i++) outMerged.push_back(rxTop[i]);
        }
    }

    // Single-token In-Graph 3-GPU Asymmetric TP Decode!
    void RunDecodeStep(int32_t tok, int32_t pos, int32_t& outArgmax, std::vector<TopKCandidate>& outMerged, bool needTop) {
        int nb = gguf.cfg.n_embd >> 8;
        dequant_q6_k_row_scaled(hostEmbdQ6K + (size_t)tok * nb, chHost->embed_in, gguf.cfg.n_embd, embdScale);
        std::atomic_thread_fence(std::memory_order_release);

        int32_t nvArg = 0, amdArg = 0, rxArg = 0;
        float nvMax = -1e30f, amdMax = -1e30f, rxMax = -1e30f;
        TopKCandidate nvTop[TOPK_CANDIDATES], amdTop[TOPK_CANDIDATES], rxTop[TOPK_CANDIDATES];

        uint32_t seq0 = baseSeq;
        uint32_t lmSeq = seq0 + (uint32_t)(2 * gguf.cfg.n_layer);
        baseSeq = lmSeq;
        stats.k2k_allreduces += 2 * gguf.cfg.n_layer;

        // Arm RX 570 worker BEFORE launching NV+AMD graphs so it fires the microsecond Layer 59 completes!
        if (useRx570) {
            curRxJob = { 1, lmSeq, 1, &rxArg, &rxMax, needTop ? rxTop : nullptr };
            rxJobState.store(1, std::memory_order_release);
        }

        curJob = { 1, pos, seq0, 1, 1, &amdArg, &amdMax, needTop ? amdTop : nullptr };
        jobState.store(1, std::memory_order_release);

        double td0 = NowMs();
        nv.decode_step(pos, seq0, &nvArg, &nvMax, needTop ? nvTop : nullptr);
        double td1 = NowMs();

        while (jobState.load(std::memory_order_acquire) != 2) { _mm_pause(); }
        jobState.store(0, std::memory_order_relaxed);
        double td2 = NowMs();

        if (useRx570) {
            while (rxJobState.load(std::memory_order_acquire) != 2) { _mm_pause(); }
            rxJobState.store(0, std::memory_order_relaxed);
        }
        double td3 = NowMs();
        profNvMs += (td1 - td0);
        profAmdWaitMs += (td2 - td1);
        profRxWaitMs += (td3 - td2);
        profDecCnt++;

        MergeVocabResults3(nvArg, nvMax, nvTop, amdArg, amdMax, amdTop, rxArg, rxMax, rxTop, outArgmax, outMerged, needTop);
    }

    // Batched 3-GPU Asymmetric TP Forward (Prefill & Speculative Verification!)
    void RunBatchStep(const int32_t* toks, int pos0, int B, int computeLogitsCount,
                      std::vector<int32_t>& outArgmaxs, std::vector<std::vector<TopKCandidate>>& outMergedList, bool needTop) {
        int nb = gguf.cfg.n_embd >> 8;
        for (int t = 0; t < B; t++) {
            dequant_q6_k_row_scaled(hostEmbdQ6K + (size_t)toks[t] * nb,
                                    dpBuf->embed_buf + (size_t)t * gguf.cfg.n_embd,
                                    gguf.cfg.n_embd, embdScale);
        }
        std::atomic_thread_fence(std::memory_order_release);

        int nOut = std::max(1, computeLogitsCount);
        std::vector<int32_t> nvArg(nOut, 0), amdArg(nOut, 0), rxArg(nOut, 0);
        std::vector<float>   nvMax(nOut, -1e30f), amdMax(nOut, -1e30f), rxMax(nOut, -1e30f);
        std::vector<TopKCandidate> nvTop(needTop ? nOut * TOPK_CANDIDATES : 0);
        std::vector<TopKCandidate> amdTop(needTop ? nOut * TOPK_CANDIDATES : 0);
        std::vector<TopKCandidate> rxTop(needTop ? nOut * TOPK_CANDIDATES : 0);

        uint32_t seq0 = baseSeq;
        uint32_t lmSeq = seq0 + (uint32_t)(2 * gguf.cfg.n_layer);
        baseSeq = lmSeq;
        stats.dual_pinned_allreduces += 2 * gguf.cfg.n_layer;

        if (useRx570 && computeLogitsCount > 0) {
            curRxJob = { 1, lmSeq, computeLogitsCount, rxArg.data(), rxMax.data(), needTop ? rxTop.data() : nullptr };
            rxJobState.store(1, std::memory_order_release);
        }

        curJob = { 2, pos0, seq0, B, computeLogitsCount, amdArg.data(), amdMax.data(), needTop ? amdTop.data() : nullptr };
        jobState.store(1, std::memory_order_release);

        nv.forward_batch(pos0, seq0, B, computeLogitsCount,
                         nvArg.data(), nvMax.data(), needTop ? nvTop.data() : nullptr);

        while (jobState.load(std::memory_order_acquire) != 2) { _mm_pause(); }
        jobState.store(0, std::memory_order_relaxed);

        if (useRx570 && computeLogitsCount > 0) {
            while (rxJobState.load(std::memory_order_acquire) != 2) { _mm_pause(); }
            rxJobState.store(0, std::memory_order_relaxed);
        }

        if (computeLogitsCount > 0) {
            outArgmaxs.resize(computeLogitsCount);
            if (needTop) outMergedList.resize(computeLogitsCount);
            for (int t = 0; t < computeLogitsCount; t++) {
                std::vector<TopKCandidate> dummy;
                MergeVocabResults3(nvArg[t], nvMax[t], needTop ? &nvTop[t * TOPK_CANDIDATES] : nullptr,
                                   amdArg[t], amdMax[t], needTop ? &amdTop[t * TOPK_CANDIDATES] : nullptr,
                                   rxArg[t], rxMax[t], needTop ? &rxTop[t * TOPK_CANDIDATES] : nullptr,
                                   outArgmaxs[t], needTop ? outMergedList[t] : dummy, needTop);
            }
        }
    }

    // Build exact truncated probability distribution from merged Top-128 candidates
    struct ProbDist {
        std::vector<int32_t> ids;
        std::vector<float> probs;
    };

    ProbDist BuildDistribution(const std::vector<TopKCandidate>& merged,
                               float temperature, int top_k, float top_p, float rep_penalty,
                               const std::vector<int32_t>& recent) {
        std::vector<TopKCandidate> v = merged;
        if (rep_penalty > 1.0f && !recent.empty()) {
            size_t lookback = std::min((size_t)64, recent.size());
            for (auto& c : v) {
                for (size_t j = recent.size() - lookback; j < recent.size(); j++) {
                    if (recent[j] == c.idx) {
                        c.val = (c.val > 0.0f) ? (c.val / rep_penalty) : (c.val * rep_penalty);
                        break;
                    }
                }
            }
        }
        std::sort(v.begin(), v.end(), [](const TopKCandidate& a, const TopKCandidate& b) { return a.val > b.val; });

        int k = std::max(1, std::min(top_k, (int)v.size()));
        float maxv = v[0].val;
        std::vector<float> probs(k);
        float sum = 0.0f;
        for (int i = 0; i < k; i++) {
            probs[i] = expf((v[i].val - maxv) / temperature);
            sum += probs[i];
        }
        for (int i = 0; i < k; i++) probs[i] /= sum;

        float cum = 0.0f;
        int cutoff = k;
        for (int i = 0; i < k; i++) {
            cum += probs[i];
            if (cum >= top_p) { cutoff = i + 1; break; }
        }
        ProbDist pd;
        pd.ids.resize(cutoff);
        pd.probs.resize(cutoff);
        for (int i = 0; i < cutoff; i++) {
            pd.ids[i] = v[i].idx;
            pd.probs[i] = probs[i] / cum;
        }
        return pd;
    }

    int32_t SampleFromDist(const ProbDist& pd, int32_t excludeId = -1) {
        float tot = 0.0f;
        for (size_t i = 0; i < pd.ids.size(); i++) {
            if (pd.ids[i] != excludeId) tot += pd.probs[i];
        }
        if (tot <= 0.0f) return pd.ids[0];
        std::uniform_real_distribution<float> dist(0.0f, tot);
        float r = dist(rng), acc = 0.0f;
        for (size_t i = 0; i < pd.ids.size(); i++) {
            if (pd.ids[i] == excludeId) continue;
            acc += pd.probs[i];
            if (r <= acc) return pd.ids[i];
        }
        return pd.ids[0];
    }

    int32_t SampleToken(int32_t argmaxTok, const std::vector<TopKCandidate>& merged,
                        float temperature, int top_k, float top_p, float rep_penalty,
                        const std::vector<int32_t>& recent) {
        if (temperature <= 1e-4f || top_k == 1) return argmaxTok;
        auto pd = BuildDistribution(merged, temperature, top_k, top_p, rep_penalty, recent);
        return SampleFromDist(pd);
    }

    // Lossless Prompt-Lookup / N-gram Drafter (L=5..3 avoids false-positive 2-gram Japanese particles!)
    std::vector<int32_t> ProposeNgramDraft(const std::vector<int32_t>& history, int maxK) const {
        int n = (int)history.size();
        if (n < 8 || maxK <= 0) return {};
        for (int L = 5; L >= 3; L--) {
            if (n <= L + 1) continue;
            for (int i = n - L - 1; i >= 0; i--) {
                bool match = true;
                for (int j = 0; j < L; j++) {
                    if (history[i + j] != history[n - L + j]) { match = false; break; }
                }
                if (match) {
                    int avail = std::min(maxK, n - (i + L));
                    if (avail >= 2) {
                        std::vector<int32_t> draft(avail);
                        for (int k = 0; k < avail; k++) draft[k] = history[i + L + k];
                        return draft;
                    }
                }
            }
        }
        return {};
    }

    void RunPrefill(const std::vector<int32_t>& toks, int startPos,
                    int32_t& outArgmax, std::vector<TopKCandidate>& outMerged, bool needTop) {
        int nRem = (int)toks.size() - startPos;
        if (nRem <= 0) return;
        if (nRem == 1) {
            RunDecodeStep(toks[startPos], startPos, outArgmax, outMerged, needTop);
            return;
        }
        for (int off = 0; off < nRem; ) {
            int B = std::min(PREFILL_MAX_BATCH, nRem - off);
            bool isLast = (off + B >= nRem);
            std::vector<int32_t> args;
            std::vector<std::vector<TopKCandidate>> mlist;
            RunBatchStep(&toks[startPos + off], startPos + off, B, isLast ? 1 : 0, args, mlist, needTop);
            if (isLast) {
                outArgmax = args[0];
                if (needTop) outMerged = std::move(mlist[0]);
            }
            off += B;
        }
    }

    std::string FormatGemma4Chat(const std::vector<minijson::ChatMessage>& msgs, bool enableThinking) const {
        std::string out, sysPrefix;
        for (const auto& m : msgs) {
            if (m.role == "system") {
                if (!sysPrefix.empty()) sysPrefix += "\n";
                sysPrefix += m.content;
            } else if (m.role == "user") {
                out += "<|turn>user\n";
                if (!sysPrefix.empty()) { out += sysPrefix + "\n\n"; sysPrefix.clear(); }
                out += m.content + "<turn|>\n";
            } else if (m.role == "assistant" || m.role == "model") {
                out += "<|turn>model\n";
                if (!enableThinking) out += "<|channel>thought\n<channel|>";
                out += m.content + "<turn|>\n";
            }
        }
        out += "<|turn>model\n";
        if (!enableThinking) out += "<|channel>thought\n<channel|>";
        else out += "<|channel>thought\n";
        return out;
    }

    struct GenResult {
        std::string text;
        int prompt_tokens = 0;
        int cached_prefix = 0;
        int completion_tokens = 0;
        int spec_accepted = 0;
        int spec_proposed = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        std::string finish_reason = "stop";
    };

    GenResult Generate(const std::vector<int32_t>& promptToksIn,
                       int maxTokens, float temperature, int topK, float topP, float repPenalty,
                       const std::vector<std::string>& stopStrings,
                       std::function<bool(const std::string&)> onTokenChunk) {
        std::lock_guard<std::mutex> lock(inferMutex);
        stats.total_requests++;

        GenResult res;
        std::vector<int32_t> promptToks = promptToksIn;
        if ((int)promptToks.size() >= maxCtx - 4) promptToks.resize(maxCtx - 4);
        res.prompt_tokens = (int)promptToks.size();
        if (promptToks.empty()) return res;

        int matchLen = 0;
        int maxMatch = (int)std::min(cachedTokens.size(), promptToks.size()) - 1;
        while (matchLen < maxMatch && cachedTokens[matchLen] == promptToks[matchLen]) matchLen++;
        res.cached_prefix = matchLen;
        if (matchLen > 0) stats.prefix_cache_hits++;

        ResetChannel();
        bool needTop = (temperature > 1e-4f && topK != 1);
        int32_t argmaxTok = 0;
        std::vector<TopKCandidate> mergedTop;

        double tPre0 = NowMs();
        RunPrefill(promptToks, matchLen, argmaxTok, mergedTop, needTop);
        res.prefill_ms = NowMs() - tPre0;

        int evaluatedPromptToks = (int)promptToks.size() - matchLen;
        if (evaluatedPromptToks > 0 && res.prefill_ms > 0.1) {
            stats.last_prefill_tps = (double)evaluatedPromptToks * 1000.0 / res.prefill_ms;
        }

        cachedTokens = promptToks;
        std::vector<int32_t> recent = promptToks;
        int32_t nextTok = SampleToken(argmaxTok, mergedTop, temperature, topK, topP, repPenalty, recent);

        Utf8StreamBuffer utf8Buf;
        int maxGen = std::min(maxTokens, maxCtx - (int)promptToks.size() - 1);
        if (maxGen < 1) maxGen = 1;

        double tDec0 = NowMs();
        int pos = (int)promptToks.size();
        res.finish_reason = "length";

        auto emitToken = [&](int32_t tok) -> bool {
            if (tok == gguf.eos_id || tok == gguf.eot_id) {
                res.finish_reason = "stop";
                return false;
            }
            std::string piece = utf8Buf.Push(gguf.DecodeToken(tok));
            res.text += piece;
            res.completion_tokens++;
            recent.push_back(tok);

            for (const auto& st : stopStrings) {
                if (!st.empty() && res.text.size() >= st.size() &&
                    res.text.compare(res.text.size() - st.size(), st.size(), st) == 0) {
                    res.text.resize(res.text.size() - st.size());
                    res.finish_reason = "stop";
                    return false;
                }
            }
            if (onTokenChunk && !piece.empty()) {
                if (!onTokenChunk(piece)) return false;
            }
            return (res.completion_tokens < maxGen);
        };

        // Emit first token from Prefill
        if (emitToken(nextTok)) {
            int32_t curTok = nextTok;
            while (res.completion_tokens < maxGen && pos < maxCtx - 2) {
                // Check Lossless Prompt-Lookup Speculative Decoding!
                std::vector<int32_t> draft;
                if (enableSpeculative) {
                    int remCap = std::min(specDraftMax, std::min(maxGen - res.completion_tokens - 1, maxCtx - pos - 3));
                    if (remCap >= 2) draft = ProposeNgramDraft(recent, remCap);
                }

                if (!draft.empty()) {
                    // Batched Speculative Verification: evaluate [curTok, draft[0..K-1]] in ONE parallel 2-GPU pass!
                    int K = (int)draft.size();
                    std::vector<int32_t> verifyToks(K + 1);
                    verifyToks[0] = curTok;
                    for (int k = 0; k < K; k++) verifyToks[k + 1] = draft[k];

                    std::vector<int32_t> vArgs;
                    std::vector<std::vector<TopKCandidate>> vMerged;
                    RunBatchStep(verifyToks.data(), pos, K + 1, K + 1, vArgs, vMerged, needTop);

                    stats.spec_verify_batches++;
                    stats.spec_drafts_proposed += K;
                    res.spec_proposed += K;

                    // Commit curTok into KV cache history
                    cachedTokens.push_back(curTok);
                    pos++;

                    int accepted = 0;
                    int32_t finalTok = -1;
                    bool stopNow = false;

                    for (int k = 0; k < K; k++) {
                        int32_t targetTok = vArgs[k];
                        bool accept = false;
                        if (!needTop) {
                            // 100% Exact Greedy Verification!
                            accept = (targetTok == draft[k]);
                            if (!accept) finalTok = targetTok;
                        } else {
                            // 100% Exact Lossless Rejection Sampling!
                            auto pd = BuildDistribution(vMerged[k], temperature, topK, topP, repPenalty, recent);
                            float p_d = 0.0f;
                            for (size_t j = 0; j < pd.ids.size(); j++) {
                                if (pd.ids[j] == draft[k]) { p_d = pd.probs[j]; break; }
                            }
                            std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                            if (udist(rng) < p_d) accept = true;
                            else finalTok = SampleFromDist(pd, draft[k]);
                        }

                        if (accept) {
                            accepted++;
                            stats.spec_drafts_accepted++;
                            res.spec_accepted++;
                            cachedTokens.push_back(draft[k]);
                            pos++;
                            if (!emitToken(draft[k])) { stopNow = true; break; }
                        } else {
                            if (!emitToken(finalTok)) { stopNow = true; }
                            else { curTok = finalTok; }
                            break;
                        }
                    }

                    if (stopNow) break;

                    if (accepted == K) {
                        // All K draft tokens accepted -> emit (K+1)-th BONUS token!
                        int32_t bonusTok = SampleToken(vArgs[K], needTop ? vMerged[K] : mergedTop,
                                                       temperature, topK, topP, repPenalty, recent);
                        if (!emitToken(bonusTok)) break;
                        curTok = bonusTok;
                    }
                    // Note: KV slots at >= pos are automatically overwritten on next step (free rewind)!
                    cachedTokens.resize(pos);
                } else {
                    // Single-token In-Graph Asymmetric TP Decode (~36 ms/tok!)
                    cachedTokens.push_back(curTok);
                    RunDecodeStep(curTok, pos++, argmaxTok, mergedTop, needTop);
                    nextTok = SampleToken(argmaxTok, mergedTop, temperature, topK, topP, repPenalty, recent);
                    if (!emitToken(nextTok)) break;
                    curTok = nextTok;
                }
            }
        }

        std::string tail = utf8Buf.Flush();
        if (!tail.empty()) {
            res.text += tail;
            if (onTokenChunk) onTokenChunk(tail);
        }

        res.decode_ms = NowMs() - tDec0;
        int decSteps = std::max(0, res.completion_tokens - 1);
        if (decSteps > 0 && res.decode_ms > 0.1) {
            stats.last_decode_tps = (double)decSteps * 1000.0 / res.decode_ms;
        }
        return res;
    }

    ~Gemma4TpRuntime() {
        if (rx570Worker.joinable()) {
            curRxJob.type = -1;
            rxJobState.store(1, std::memory_order_release);
            rx570Worker.join();
        }
        if (amdWorker.joinable()) {
            curJob.type = -1;
            jobState.store(1, std::memory_order_release);
            amdWorker.join();
        }
        if (dpBuf) VirtualFree(dpBuf, 0, MEM_RELEASE);
        if (useRx570) rx570.destroy();
        nv.destroy();
        amd.destroy();
    }
};

// ============================================================================
// Main: OpenAI API Server (--server) & Full v6 Benchmark Suite
// ============================================================================
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    SetConsoleOutputCP(CP_UTF8);

    const char* envModel  = std::getenv("GEMMA4_MODEL");
    std::string modelPath = envModel ? std::string(envModel) : std::string();
    std::string modelName;
    std::string host      = "127.0.0.1";
    int port              = 8000;
    int maxCtx            = 16384; // 16K context unlocked by 3-GPU RX 570 Vulkan Vocab-Parallel LM Head!
    int nPredict          = 64;
    int ffNvBlocks        = 50; // 50/84 = 59.5% FFN on RTX 4070 Ti, 34/84 = 40.5% on RX 6600 XT
    int swaKvNv           = 9;  // 9/16  = 56.3% SWA on RTX 4070 Ti, 7/16  = 43.7% on RX 6600 XT
    int fullKvNv          = 2;  // 2/4   = 50.0% Full Attn on each
    int vocabNvPct        = 15; // 15% NV + 13% RX 6600 XT (7825 MiB = zero WDDM KV paging!) + 72% RX 570 -> 16K ~21 tok/s!
    int vocabRx570Pct     = 72;
    int useGraph          = 1;
    bool enableSpec       = true;
    bool serverMode       = false;
    bool benchSuite       = false;
    bool profileMode      = false;

    auto printUsage = []() {
        printf("Usage: gemma4_multidma.exe --model <path/to/model.gguf> [options]\n"
               "  (or set environment variable GEMMA4_MODEL)\n\n"
               "Modes:\n"
               "  --server              Start OpenAI-compatible HTTP/SSE server\n"
               "  --bench               Run 3-prompt benchmark suite (Short / Long / RAG)\n"
               "  --profile             Run per-stage GPU event profiler (Prefill & Decode)\n\n"
               "Options:\n"
               "  --model <path>        Path to Gemma 4 31B GGUF model (Q4_K_M / Q6_K)\n"
               "  --model-name <id>     Model ID exposed via /v1/models (default: GGUF filename)\n"
               "  --host <ip>           Bind address for --server (default: 127.0.0.1)\n"
               "  --port <port>         Listen port for --server (default: 8000)\n"
               "  --ctx <tokens>        Max context length (default: 16384)\n"
               "  --n-predict <tokens>  Tokens to generate in bench mode (default: 64)\n"
               "  --speculative <on|off> Lossless prompt-lookup speculative decoding (default: on)\n"
               "  --graph <0|1>         CUDA/HIP Graph capture for decode (default: 1)\n"
               "  --ff-nv <blocks>      FFN 256-row blocks assigned to GPU 0 out of 84 (default: 50)\n"
               "  --swa-kv-nv <heads>   SWA KV heads assigned to GPU 0 out of 16 (default: 9)\n"
               "  --full-kv-nv <heads>  Full-Attn KV heads assigned to GPU 0 out of 4 (default: 2)\n"
               "  --vocab-nv-pct <pct>  LM Head vocab %% on GPU 0 (default: 15)\n"
               "  --vocab-rx570-pct <p> LM Head vocab %% on GPU 2 Vulkan (default: 72; 0 disables GPU 2)\n");
    };

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { printUsage(); return 0; }
        else if (a == "--server") serverMode = true;
        else if (a == "--bench") benchSuite = true;
        else if (a == "--profile") profileMode = true;
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = atoi(argv[++i]);
        else if (a == "--model" && i + 1 < argc) modelPath = argv[++i];
        else if (a == "--model-name" && i + 1 < argc) modelName = argv[++i];
        else if (a == "--ctx" && i + 1 < argc) maxCtx = atoi(argv[++i]);
        else if (a == "--n-predict" && i + 1 < argc) nPredict = atoi(argv[++i]);
        else if (a == "--ff-nv" && i + 1 < argc) ffNvBlocks = atoi(argv[++i]);
        else if (a == "--swa-kv-nv" && i + 1 < argc) swaKvNv = atoi(argv[++i]);
        else if (a == "--full-kv-nv" && i + 1 < argc) fullKvNv = atoi(argv[++i]);
        else if (a == "--vocab-nv-pct" && i + 1 < argc) vocabNvPct = atoi(argv[++i]);
        else if (a == "--vocab-rx570-pct" && i + 1 < argc) vocabRx570Pct = atoi(argv[++i]);
        else if (a == "--graph" && i + 1 < argc) useGraph = atoi(argv[++i]);
        else if (a == "--speculative" && i + 1 < argc) {
            std::string s = argv[++i];
            enableSpec = (s != "off" && s != "0" && s != "false");
        }
    }

    if (modelPath.empty()) {
        fprintf(stderr, "[ERROR] No GGUF model path specified. Pass --model <path> or set GEMMA4_MODEL.\n\n");
        printUsage();
        return 1;
    }
    if (modelName.empty()) modelName = ExtractModelStem(modelPath);

    printf("===============================================================================\n");
    printf(" Gemma4-MultiDMA v7: 3-GPU Heterogeneous Asymmetric TP + 16K Context Engine\n");
    printf(" RTX 4070 Ti (CUDA) || RX 6600 XT (ROCm HIP) || RX 570 (Vulkan LM Head)\n");
    printf("===============================================================================\n\n");

    Gemma4TpRuntime rt;
    if (!rt.Init(modelPath, maxCtx, ffNvBlocks, swaKvNv, fullKvNv, vocabNvPct, vocabRx570Pct, useGraph, enableSpec)) {
        fprintf(stderr, "[FATAL] Failed to initialize Gemma4TpRuntime!\n");
        return 1;
    }

    if (serverMode) {
        MiniHttpServer srv;
        srv.ListenAndServe(host, port, [&](const MiniHttpServer::Request& hreq) {
            if (hreq.method == "GET" && hreq.path == "/health") {
                double nu = 0, nt = 0, au = 0, at = 0;
                rt.nv.get_vram(&nu, &nt); rt.amd.get_vram(&au, &at);
                double ru = rt.useRx570 ? rt.rx570.get_vram() : 0.0;
                char buf[512];
                snprintf(buf, sizeof(buf),
                    "{\"status\":\"ok\",\"engine\":\"gemma4-multidma-v7-3gpu\",\"model\":\"%s\","
                    "\"max_ctx\":%d,\"speculative\":%s,\"nv_vram_mb\":%.0f,\"amd_vram_mb\":%.0f,\"rx570_vram_mb\":%.0f}",
                    minijson::Escape(modelName).c_str(), rt.maxCtx, rt.enableSpeculative ? "true" : "false", nu, au, ru);
                MiniHttpServer::SendJson(hreq.sock, 200, buf);
                return;
            }
            if (hreq.method == "GET" && hreq.path == "/v1/models") {
                std::string mjson = "{\"object\":\"list\",\"data\":[{\"id\":\"" + minijson::Escape(modelName) +
                    "\",\"object\":\"model\",\"created\":1764160000,\"owned_by\":\"gemma4-multidma-v7-3gpu\"}]}";
                MiniHttpServer::SendJson(hreq.sock, 200, mjson);
                return;
            }
            if (hreq.method == "GET" && hreq.path == "/stats") {
                double nu = 0, nt = 0, au = 0, at = 0;
                rt.nv.get_vram(&nu, &nt); rt.amd.get_vram(&au, &at);
                double ru = rt.useRx570 ? rt.rx570.get_vram() : 0.0;
                char buf[1024];
                snprintf(buf, sizeof(buf),
                    "{\"engine\":\"gemma4-multidma-v7-3gpu\",\"max_ctx\":%d,"
                    "\"k2k_allreduces\":%llu,\"dual_pinned_allreduces\":%llu,"
                    "\"spec_drafts_proposed\":%llu,\"spec_drafts_accepted\":%llu,\"spec_verify_batches\":%llu,"
                    "\"total_requests\":%llu,\"prefix_cache_hits\":%llu,"
                    "\"last_prefill_tps\":%.2f,\"last_decode_tps\":%.2f,"
                    "\"nv_vram_used_mb\":%.0f,\"nv_vram_total_mb\":%.0f,"
                    "\"amd_vram_used_mb\":%.0f,\"amd_vram_total_mb\":%.0f,\"rx570_vram_used_mb\":%.0f}",
                    rt.maxCtx,
                    (unsigned long long)rt.stats.k2k_allreduces.load(),
                    (unsigned long long)rt.stats.dual_pinned_allreduces.load(),
                    (unsigned long long)rt.stats.spec_drafts_proposed.load(),
                    (unsigned long long)rt.stats.spec_drafts_accepted.load(),
                    (unsigned long long)rt.stats.spec_verify_batches.load(),
                    (unsigned long long)rt.stats.total_requests.load(),
                    (unsigned long long)rt.stats.prefix_cache_hits.load(),
                    rt.stats.last_prefill_tps, rt.stats.last_decode_tps,
                    nu, nt, au, at, ru);
                MiniHttpServer::SendJson(hreq.sock, 200, buf);
                return;
            }
            if (hreq.method == "POST" && hreq.path == "/tokenize") {
                minijson::CompletionRequest creq;
                minijson::ParseCompletionRequest(hreq.body, false, creq);
                std::string txt = creq.prompt;
                if (txt.empty()) {
                    size_t p = hreq.body.find("\"content\"");
                    if (p != std::string::npos) {
                        size_t col = hreq.body.find(':', p);
                        if (col != std::string::npos) { col++; minijson::ParseString(hreq.body, col, txt); }
                    }
                }
                auto toks = rt.gguf.Encode(txt, true, true);
                std::ostringstream oss;
                oss << "{\"tokens\":[";
                for (size_t i = 0; i < toks.size(); i++) oss << (i ? "," : "") << toks[i];
                oss << "]}";
                MiniHttpServer::SendJson(hreq.sock, 200, oss.str());
                return;
            }
            if (hreq.method == "POST" && (hreq.path == "/v1/chat/completions" || hreq.path == "/v1/completions")) {
                bool isChat = (hreq.path == "/v1/chat/completions");
                minijson::CompletionRequest creq;
                if (!minijson::ParseCompletionRequest(hreq.body, isChat, creq)) {
                    MiniHttpServer::SendJson(hreq.sock, 400, "{\"error\":{\"message\":\"Invalid JSON\"}}");
                    return;
                }
                std::string fullPrompt = isChat ? rt.FormatGemma4Chat(creq.messages, creq.enable_thinking) : creq.prompt;
                auto promptToks = rt.gguf.Encode(fullPrompt, true, true);
                long long created = (long long)time(nullptr);
                char idBuf[64]; snprintf(idBuf, sizeof(idBuf), "chatcmpl-%lld", created);

                if (creq.stream) {
                    MiniHttpServer::StartSse(hreq.sock);
                    if (isChat) {
                        std::string first = "{\"id\":\"" + std::string(idBuf) +
                            "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                            ",\"model\":\"" + minijson::Escape(creq.model) +
                            "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}";
                        MiniHttpServer::SendSseData(hreq.sock, first);
                    }
                    auto gres = rt.Generate(promptToks, creq.max_tokens, creq.temperature, creq.top_k,
                                            creq.top_p, creq.repetition_penalty, creq.stop,
                                            [&](const std::string& piece) -> bool {
                        std::string chunk = isChat
                            ? ("{\"id\":\"" + std::string(idBuf) + "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                               ",\"model\":\"" + minijson::Escape(creq.model) + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + minijson::Escape(piece) + "\"},\"finish_reason\":null}]}")
                            : ("{\"id\":\"" + std::string(idBuf) + "\",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                               ",\"model\":\"" + minijson::Escape(creq.model) + "\",\"choices\":[{\"index\":0,\"text\":\"" + minijson::Escape(piece) + "\"},\"finish_reason\":null}]}");
                        return MiniHttpServer::SendSseData(hreq.sock, chunk);
                    });
                    double ppTps = (gres.prefill_ms > 0.1) ? ((gres.prompt_tokens - gres.cached_prefix) * 1000.0 / gres.prefill_ms) : 0.0;
                    double tgTps = (gres.decode_ms > 0.1 && gres.completion_tokens > 1) ? ((gres.completion_tokens - 1) * 1000.0 / gres.decode_ms) : 0.0;
                    char endBuf[512];
                    snprintf(endBuf, sizeof(endBuf),
                        "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":\"%s\","
                        "\"choices\":[{\"index\":0,\"%s\":{},\"finish_reason\":\"%s\"}],"
                        "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                        "\"timings\":{\"prompt_per_second\":%.2f,\"predicted_per_second\":%.2f,\"cached_prefix_tokens\":%d,\"spec_accepted\":%d}}",
                        idBuf, isChat ? "chat.completion.chunk" : "text_completion", created,
                        minijson::Escape(creq.model).c_str(), isChat ? "delta" : "text",
                        gres.finish_reason.c_str(), gres.prompt_tokens, gres.completion_tokens,
                        gres.prompt_tokens + gres.completion_tokens, ppTps, tgTps, gres.cached_prefix, gres.spec_accepted);
                    MiniHttpServer::SendSseData(hreq.sock, endBuf);
                    MiniHttpServer::SendSseData(hreq.sock, "[DONE]");
                } else {
                    auto gres = rt.Generate(promptToks, creq.max_tokens, creq.temperature, creq.top_k,
                                            creq.top_p, creq.repetition_penalty, creq.stop, nullptr);
                    double ppTps = (gres.prefill_ms > 0.1) ? ((gres.prompt_tokens - gres.cached_prefix) * 1000.0 / gres.prefill_ms) : 0.0;
                    double tgTps = (gres.decode_ms > 0.1 && gres.completion_tokens > 1) ? ((gres.completion_tokens - 1) * 1000.0 / gres.decode_ms) : 0.0;
                    std::ostringstream oss;
                    if (isChat) {
                        oss << "{\"id\":\"" << idBuf << "\",\"object\":\"chat.completion\",\"created\":" << created
                            << ",\"model\":\"" << minijson::Escape(creq.model) << "\","
                            << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                            << minijson::Escape(gres.text) << "\"},\"finish_reason\":\"" << gres.finish_reason << "\"}],";
                    } else {
                        oss << "{\"id\":\"" << idBuf << "\",\"object\":\"text_completion\",\"created\":" << created
                            << ",\"model\":\"" << minijson::Escape(creq.model) << "\","
                            << "\"choices\":[{\"index\":0,\"text\":\"" << minijson::Escape(gres.text)
                            << "\",\"finish_reason\":\"" << gres.finish_reason << "\"}],";
                    }
                    oss << "\"usage\":{\"prompt_tokens\":" << gres.prompt_tokens
                        << ",\"completion_tokens\":" << gres.completion_tokens
                        << ",\"total_tokens\":" << (gres.prompt_tokens + gres.completion_tokens) << "},"
                        << "\"timings\":{\"prompt_ms\":" << std::fixed << std::setprecision(1) << gres.prefill_ms
                        << ",\"prompt_per_second\":" << std::setprecision(2) << ppTps
                        << ",\"predicted_ms\":" << std::setprecision(1) << gres.decode_ms
                        << ",\"predicted_per_second\":" << std::setprecision(2) << tgTps
                        << ",\"cached_prefix_tokens\":" << gres.cached_prefix
                        << ",\"spec_accepted\":" << gres.spec_accepted << "}}";
                    MiniHttpServer::SendJson(hreq.sock, 200, oss.str());
                }
                return;
            }
            MiniHttpServer::SendJson(hreq.sock, 404, "{\"error\":{\"message\":\"Not found\"}}");
        });
        return 0;
    }

    // =========================================================================
    // Benchmark Suite: Short Prompt (36 tok), Long Prompt (238 tok), & Summary/RAG Prompt (Speculative Showcase)
    // =========================================================================
    std::string shortPrompt =
        "<|turn>user\nこんにちは、ナヒーダ！知恵の神様として、GPU同士のDMA通信について短く教えて。<turn|>\n"
        "<|turn>model\n<|channel>thought\n<channel|>";
    std::string longPrompt =
        "<|turn>user\nこんにちは、ナヒーダ！今、NVIDIA GeForce RTX 4070 Ti（12GB VRAM、PCIe 4.0 x16）と"
        "AMD Radeon RX 6600 XT（8GB VRAM、ROCm HIP対応）という異種メーカーの2枚のGPUを使って、"
        "Gemma 4 31Bモデル（Q4_K_M量子化、17.4GB）をVRAM内に収める専用推論エンジンを作っているんだ。"
        "推論のPrefillフェーズではcuBLAS Tensor CoreとrocBLAS FP16 GEMMで並列計算し、"
        "Decodeフェーズでは非対称Tensor Parallelism（RTX 4070 Ti 60% / RX 6600 XT 40%）で全60層を2枚のGPUで同時並列実行しながら、"
        "In-Graph Coherent K2KゼロコピーAll-Reduceとロード時SoA重みRepacking、Flash-Decoding、投機的デコードを組み合わせているよ。"
        "この仕組みのメリットを、知恵の神様らしく分かりやすく短くまとめて教えて！<turn|>\n"
        "<|turn>model\n<|channel>thought\n<channel|>";
    std::string ragPrompt =
        "<|turn>user\n以下の技術仕様テキストから、各最適化手法の名前と効果をそのまま箇条書きで正確に抜き出して整理して：\n"
        "1. Asymmetric Cross-Vendor Tensor Parallelism: RTX 4070 TiとRX 6600 XTで全60層を同時並列実行し実効メモリ帯域を合算する。\n"
        "2. Load-Time SoA Weight Repacking: GGUFモデルを変更せずVRAM上で128バイト整列へ変換し分岐なしでスケールを展開する。\n"
        "3. In-Graph Coherent K2K All-Reduce: PCIeゼロコピー同期とDual-RMSNormとQ8_1量子化を1カーネルに完全融合する。\n"
        "4. cuBLAS Tensor Core & rocBLAS FP16 Prefill: オンザフライFP16展開で行列積を高速化する。\n"
        "5. Lossless Prompt-Lookup Speculative Decoding: 追加モデルなしでN-gram先読みと一括並列検証を行い品質劣化ゼロで加速する。\n"
        "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";

    auto shortToks = rt.gguf.Encode(shortPrompt, true, true);
    auto longToks  = rt.gguf.Encode(longPrompt,  true, true);
    auto ragToks   = rt.gguf.Encode(ragPrompt,   true, true);

    if (profileMode) {
        auto printProfTable = [](const char* title, const GpuStepProfile& nvP, const GpuStepProfile& amdP, double div, double wallMs) {
            double nt = std::max(0.001, nvP.total_gpu_ms / div);
            double at = std::max(0.001, amdP.total_gpu_ms / div);
            auto row = [&](const char* name, double nvV, double amdV) {
                double n = nvV / div, a = amdV / div;
                printf("  %-30s | %7.2f ms (%5.1f%%) | %7.2f ms (%5.1f%%)\n",
                       name, n, 100.0 * n / nt, a, 100.0 * a / at);
            };
            printf("\n===============================================================================\n");
            printf(" %s (Wall = %.2f ms)\n", title, wallMs);
            printf("-------------------------------------------------------------------------------\n");
            printf("  %-30s | %-18s | %-18s\n", "Stage (60 layers sum)", "RTX 4070 Ti (CUDA)", "RX 6600 XT (HIP)");
            printf("-------------------------------------------------------------------------------\n");
            row("0. Embed H2D / Load+Norm0",      nvP.embed_h2d_ms,   amdP.embed_h2d_ms);
            row("1. QKV GEMM/GEMV (+AttnNorm)",   nvP.qkv_gemm_ms,    amdP.qkv_gemm_ms);
            row("2. Q/K/V Norm + RoPE + KVStore", nvP.attn_rope_ms,   amdP.attn_rope_ms);
            row("3. Flash-Decoding Attention",    nvP.attn_flash_ms,  amdP.attn_flash_ms);
            row("4. Wo GEMM/GEMV (+Quant/FP16)",  nvP.wo_gemm_ms,     amdP.wo_gemm_ms);
            row("5. FFN Gate+Up+GeGLU (+Norm)",   nvP.ffn_gate_up_ms, amdP.ffn_gate_up_ms);
            row("6. FFN Down GEMM/GEMV",          nvP.ffn_down_ms,    amdP.ffn_down_ms);
            row("7. Post-Attn & Post-FFN Norm",   nvP.post_norm_ms,   amdP.post_norm_ms);
            row("8a. All-Reduce DMA D2H (120x)",  nvP.ar_d2h_ms,      amdP.ar_d2h_ms);
            row("8b. All-Reduce PeerWait (120x)", nvP.ar_wait_ms,     amdP.ar_wait_ms);
            row("8c. All-Reduce DMA H2D (120x)",  nvP.ar_h2d_ms,      amdP.ar_h2d_ms);
            row("9. LM Head (Vocab Shard)",       nvP.lm_head_ms,     amdP.lm_head_ms);
            printf("-------------------------------------------------------------------------------\n");
            row("TOTAL GPU TIME",                 nvP.total_gpu_ms,   amdP.total_gpu_ms);
            printf("===============================================================================\n");
        };

        // 1. Profile Prefill (255 tokens = 4 chunks: 64+64+64+63)
        rt.ResetChannel();
        rt.nv.set_profile(1); rt.amd.set_profile(1);
        int32_t tok = 0; std::vector<TopKCandidate> top;
        double t0 = NowMs();
        rt.RunPrefill(longToks, 0, tok, top, false);
        double preWall = NowMs() - t0;
        GpuStepProfile nvPre = {}, amdPre = {};
        rt.nv.get_profile(&nvPre); rt.amd.get_profile(&amdPre);
        rt.nv.set_profile(0); rt.amd.set_profile(0);
        char ptitle[128];
        snprintf(ptitle, sizeof(ptitle), "PREFILL PROFILE (%zu tokens, %.2f tok/s, %d chunks of <=%d)",
                 longToks.size(), longToks.size() * 1000.0 / preWall, nvPre.n_calls, PREFILL_MAX_BATCH);
        printProfTable(ptitle, nvPre, amdPre, 1.0, preWall);

        // 2. Reference Graph-ON Decode wall time (16 tokens)
        int pos = (int)longToks.size();
        rt.profNvMs = rt.profAmdWaitMs = rt.profRxWaitMs = rt.profRxExecMs = 0.0;
        rt.profDecCnt = 0;
        double tdg0 = NowMs();
        for (int s = 0; s < 16; s++) rt.RunDecodeStep(tok, pos++, tok, top, false);
        double decGraphMs = (NowMs() - tdg0) / 16.0;
        printf("\n[Decode Graph-ON Reference] %.2f ms/tok (%.2f tok/s) | NV=%.2f + AMDw=%.2f + RXw=%.2f (RX570 exec=%.2f ms)\n",
               decGraphMs, 1000.0 / decGraphMs,
               rt.profNvMs / 16.0, rt.profAmdWaitMs / 16.0, rt.profRxWaitMs / 16.0, rt.profRxExecMs / 16.0);

        // 3. Profile Decode per-stage with GPU events (10 tokens, non-graph stream)
        rt.nv.set_profile(1); rt.amd.set_profile(1);
        rt.profNvMs = rt.profAmdWaitMs = rt.profRxWaitMs = rt.profRxExecMs = 0.0;
        rt.profDecCnt = 0;
        double tdp0 = NowMs();
        for (int s = 0; s < 10; s++) rt.RunDecodeStep(tok, pos++, tok, top, false);
        double decProfMs = (NowMs() - tdp0) / 10.0;
        GpuStepProfile nvDec = {}, amdDec = {};
        rt.nv.get_profile(&nvDec); rt.amd.get_profile(&amdDec);
        rt.nv.set_profile(0); rt.amd.set_profile(0);
        printProfTable("DECODE PROFILE (per 1 token, GPU events, non-graph; 8b = Fused K2K+DualNorm+Q8)",
                       nvDec, amdDec, (double)nvDec.n_calls, decProfMs);
        printf("  [RX 570 Vulkan LM Head (72%% vocab)] Exec = %.2f ms | Exposed wait after NV+AMD = %.2f ms\n",
               rt.profRxExecMs / 10.0, rt.profRxWaitMs / 10.0);
        return 0;
    }

    auto runCase = [&](const char* label, const std::vector<int32_t>& toks, bool spec) -> std::string {
        rt.enableSpeculative = spec;
        rt.cachedTokens.clear();
        rt.profNvMs = rt.profAmdWaitMs = rt.profRxWaitMs = rt.profRxExecMs = 0.0;
        rt.profDecCnt = 0;
        auto g = rt.Generate(toks, nPredict, 0.0f, 1, 1.0f, 1.0f, {}, nullptr);
        double pp = (double)toks.size() * 1000.0 / g.prefill_ms;
        double tg = (double)(g.completion_tokens - 1) * 1000.0 / g.decode_ms;
        int pc = std::max(1, rt.profDecCnt);
        printf("  %-26s | Prompt=%3zu | Prefill=%6.2f tok/s (%6.1f ms) | Decode=%6.2f tok/s (%5.2f ms/tok) | Spec=%d/%d | [NV=%.1f +AMDw=%.1f +RXw=%.1f (RXexec=%.1f)ms]\n",
               label, toks.size(), pp, g.prefill_ms, tg, g.decode_ms / std::max(1, g.completion_tokens - 1),
               g.spec_accepted, g.spec_proposed,
               rt.profNvMs / pc, rt.profAmdWaitMs / pc, rt.profRxWaitMs / pc, rt.profRxExecMs / pc);
        return g.text;
    };

    printf("\n==================== 1. SHORT PROMPT (%zu tokens) ====================\n", shortToks.size());
    std::string outOff1 = runCase("3GPU v7 (Spec OFF)", shortToks, false);
    std::string outOn1  = runCase("3GPU v7 (Spec ON) ", shortToks, true);
    printf("  [Lossless Parity Check] Spec OFF vs Spec ON: %s\n", (outOff1 == outOn1) ? "100% BIT-EXACT MATCH!" : "DIFF!");
    printf("  [Output] %s\n", outOff1.c_str());
    if (outOff1 != outOn1) printf("  [OutON ] %s\n", outOn1.c_str());

    if (benchSuite) {
        printf("\n==================== 2. LONG PROMPT (%zu tokens) =====================\n", longToks.size());
        std::string outOff2 = runCase("3GPU v7 (Spec OFF)", longToks, false);
        std::string outOn2  = runCase("3GPU v7 (Spec ON) ", longToks, true);
        printf("  [Lossless Parity Check] Spec OFF vs Spec ON: %s\n", (outOff2 == outOn2) ? "100% BIT-EXACT MATCH!" : "DIFF!");
        printf("  [Output] %s\n", outOff2.c_str());
        if (outOff2 != outOn2) printf("  [OutON ] %s\n", outOn2.c_str());

        printf("\n==================== 3. RAG / EXTRACT PROMPT (%zu tokens) ============\n", ragToks.size());
        std::string outOff3 = runCase("3GPU v7 (Spec OFF)", ragToks, false);
        std::string outOn3  = runCase("3GPU v7 (Spec ON) ", ragToks, true);
        printf("  [Lossless Parity Check] Spec OFF vs Spec ON: %s\n", (outOff3 == outOn3) ? "100% BIT-EXACT MATCH!" : "DIFF!");
        printf("  [Output] %s\n", outOff3.c_str());
        if (outOff3 != outOn3) printf("  [OutON ] %s\n", outOn3.c_str());
    }
    return 0;
}
