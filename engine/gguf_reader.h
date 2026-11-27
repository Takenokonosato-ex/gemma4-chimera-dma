// gguf_reader.h - Zero-dependency memory-mapped GGUF v3 parser + Exact Gemma 4 BPE Tokenizer
#pragma once

#define NOMINMAX
#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <queue>
#include "quant_defs.h"

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    const uint8_t* ptr = nullptr;
};

class GgufFile {
public:
    Gemma4Config cfg = {};
    std::unordered_map<std::string, GgufTensorInfo> tensors;
    std::vector<std::string> vocab;
    std::vector<int32_t> token_types;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> merge_ranks; // "A B" -> rank (lower = higher priority)
    std::vector<std::pair<std::string, int32_t>> special_tokens; // sorted by descending length
    int32_t byte_tokens[256] = {};

    int bos_id = 2;
    int eos_id = 1;
    int eot_id = 106; // <turn|>
    bool add_bos = true;
    bool add_space_prefix = false;

    ~GgufFile() { Close(); }

    void Close() {
        if (base_) { UnmapViewOfFile(base_); base_ = nullptr; }
        if (hMap_) { CloseHandle(hMap_); hMap_ = nullptr; }
        if (hFile_ != INVALID_HANDLE_VALUE) { CloseHandle(hFile_); hFile_ = INVALID_HANDLE_VALUE; }
    }

    bool Open(const char* path) {
        hFile_ = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile_ == INVALID_HANDLE_VALUE) {
            fprintf(stderr, "[GGUF] Failed to open %s\n", path);
            return false;
        }
        LARGE_INTEGER fsz;
        GetFileSizeEx(hFile_, &fsz);
        fileSize_ = (uint64_t)fsz.QuadPart;

        hMap_ = CreateFileMappingA(hFile_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap_) { fprintf(stderr, "[GGUF] CreateFileMapping failed\n"); return false; }

        base_ = (const uint8_t*)MapViewOfFile(hMap_, FILE_MAP_READ, 0, 0, 0);
        if (!base_) { fprintf(stderr, "[GGUF] MapViewOfFile failed\n"); return false; }

        size_t pos = 0;
        auto readRaw = [&](void* dst, size_t n) { memcpy(dst, base_ + pos, n); pos += n; };
        auto readU32 = [&]() { uint32_t v; readRaw(&v, 4); return v; };
        auto readI32 = [&]() { int32_t v;  readRaw(&v, 4); return v; };
        auto readU64 = [&]() { uint64_t v; readRaw(&v, 8); return v; };
        auto readF32 = [&]() { float v;    readRaw(&v, 4); return v; };
        auto readStr = [&]() {
            uint64_t n = readU64();
            std::string s((const char*)(base_ + pos), (size_t)n);
            pos += (size_t)n;
            return s;
        };

        char magic[4];
        readRaw(magic, 4);
        if (memcmp(magic, "GGUF", 4) != 0) { fprintf(stderr, "[GGUF] Invalid magic\n"); return false; }
        uint32_t version = readU32(); (void)version;
        uint64_t nTensors = readU64();
        uint64_t nKv = readU64();

        cfg.n_layer = 60; cfg.n_embd = 5376; cfg.n_ff = 21504; cfg.n_vocab = 262144;
        cfg.n_head = 32; cfg.head_dim_swa = 256; cfg.head_dim_full = 512;
        cfg.swa_window = 1024; cfg.rope_base_swa = 10000.0f; cfg.rope_base_full = 1000000.0f;
        cfg.rms_eps = 1e-6f; cfg.final_logit_softcap = 30.0f; cfg.max_ctx = 1024;

        auto skipScalar = [&](uint32_t t) {
            static const size_t sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
            if (t == 8) { readStr(); return; }
            pos += sz[t];
        };

        uint64_t alignment = 32;

        for (uint64_t i = 0; i < nKv; i++) {
            std::string k = readStr();
            uint32_t t = readU32();

            if (k == "general.alignment" && t == 4) { alignment = readU32(); continue; }
            if (k == "gemma4.block_count" && t == 4) { cfg.n_layer = (int)readU32(); continue; }
            if (k == "gemma4.embedding_length" && t == 4) { cfg.n_embd = (int)readU32(); continue; }
            if (k == "gemma4.feed_forward_length" && t == 4) { cfg.n_ff = (int)readU32(); continue; }
            if (k == "gemma4.attention.head_count" && t == 4) { cfg.n_head = (int)readU32(); continue; }
            if (k == "gemma4.attention.key_length" && t == 4) { cfg.head_dim_full = (int)readU32(); continue; }
            if (k == "gemma4.attention.key_length_swa" && t == 4) { cfg.head_dim_swa = (int)readU32(); continue; }
            if (k == "gemma4.attention.sliding_window" && t == 4) { cfg.swa_window = (int)readU32(); continue; }
            if (k == "gemma4.rope.freq_base" && t == 6) { cfg.rope_base_full = readF32(); continue; }
            if (k == "gemma4.rope.freq_base_swa" && t == 6) { cfg.rope_base_swa = readF32(); continue; }
            if (k == "gemma4.attention.layer_norm_rms_epsilon" && t == 6) { cfg.rms_eps = readF32(); continue; }
            if (k == "gemma4.final_logit_softcapping" && t == 6) { cfg.final_logit_softcap = readF32(); continue; }
            if (k == "tokenizer.ggml.bos_token_id" && t == 4) { bos_id = (int)readU32(); continue; }
            if (k == "tokenizer.ggml.eos_token_id" && t == 4) { eos_id = (int)readU32(); continue; }
            if (k == "tokenizer.ggml.add_bos_token" && t == 7) { uint8_t b; readRaw(&b, 1); add_bos = (b != 0); continue; }
            if (k == "tokenizer.ggml.add_space_prefix" && t == 7) { uint8_t b; readRaw(&b, 1); add_space_prefix = (b != 0); continue; }

            if (k == "gemma4.attention.head_count_kv" && t == 9) {
                readU32(); uint64_t cnt = readU64();
                for (uint64_t j = 0; j < cnt; j++) cfg.n_head_kv[j] = (int)readU32();
                continue;
            }
            if (k == "gemma4.attention.sliding_window_pattern" && t == 9) {
                readU32(); uint64_t cnt = readU64();
                for (uint64_t j = 0; j < cnt; j++) { uint8_t b = 0; readRaw(&b, 1); cfg.is_swa[j] = b ? 1 : 0; }
                continue;
            }
            if (k == "tokenizer.ggml.tokens" && t == 9) {
                readU32(); uint64_t cnt = readU64();
                vocab.resize((size_t)cnt);
                cfg.n_vocab = (int)cnt;
                token_to_id.reserve((size_t)cnt * 2);
                for (uint64_t j = 0; j < cnt; j++) {
                    vocab[(size_t)j] = readStr();
                    token_to_id[vocab[(size_t)j]] = (int32_t)j;
                    if (vocab[(size_t)j] == "<turn|>") eot_id = (int)j;
                }
                continue;
            }
            if (k == "tokenizer.ggml.token_type" && t == 9) {
                readU32(); uint64_t cnt = readU64();
                token_types.resize((size_t)cnt);
                for (uint64_t j = 0; j < cnt; j++) token_types[(size_t)j] = readI32();
                continue;
            }
            if (k == "tokenizer.ggml.merges" && t == 9) {
                readU32(); uint64_t cnt = readU64();
                merge_ranks.reserve((size_t)cnt * 2);
                for (uint64_t j = 0; j < cnt; j++) {
                    std::string m = readStr();
                    merge_ranks.emplace(std::move(m), (int32_t)j);
                }
                continue;
            }

            if (t == 9) {
                uint32_t et = readU32(); uint64_t cnt = readU64();
                static const size_t sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
                if (et == 8) { for (uint64_t j = 0; j < cnt; j++) readStr(); }
                else { pos += (size_t)cnt * sz[et]; }
            } else {
                skipScalar(t);
            }
        }

        cfg.n_head_kv_swa  = cfg.n_head_kv[0];
        cfg.n_head_kv_full = cfg.n_head_kv[5];

        // Build byte fallback table (<0x00>..<0xFF>) & special control tokens list
        for (int b = 0; b < 256; b++) {
            char buf[8]; snprintf(buf, sizeof(buf), "<0x%02X>", b);
            auto it = token_to_id.find(buf);
            byte_tokens[b] = (it != token_to_id.end()) ? it->second : 3;
        }
        for (size_t i = 0; i < vocab.size(); i++) {
            int32_t tt = (i < token_types.size()) ? token_types[i] : 1;
            if ((tt == 3 || tt == 4) && !vocab[i].empty()) { // CONTROL (3) & USER_DEFINED (4) special tokens
                special_tokens.push_back({ vocab[i], (int32_t)i });
            }
        }
        std::sort(special_tokens.begin(), special_tokens.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        // Read tensor headers
        std::vector<GgufTensorInfo> list;
        list.reserve((size_t)nTensors);
        for (uint64_t i = 0; i < nTensors; i++) {
            GgufTensorInfo ti;
            ti.name = readStr();
            uint32_t nd = readU32();
            ti.dims.resize(nd);
            uint64_t ne = 1;
            for (uint32_t d = 0; d < nd; d++) { ti.dims[d] = readU64(); ne *= ti.dims[d]; }
            ti.type = readU32();
            ti.offset = readU64();
            if (ti.type == GGML_TYPE_F32)       ti.nbytes = ne * 4;
            else if (ti.type == GGML_TYPE_F16)  ti.nbytes = ne * 2;
            else if (ti.type == GGML_TYPE_Q4_K) ti.nbytes = (ne / 256) * sizeof(block_q4_K);
            else if (ti.type == GGML_TYPE_Q6_K) ti.nbytes = (ne / 256) * sizeof(block_q6_K);
            else { fprintf(stderr, "[GGUF] Unsupported tensor type %u for %s\n", ti.type, ti.name.c_str()); return false; }
            list.push_back(std::move(ti));
        }

        uint64_t dataStart = (pos + alignment - 1) / alignment * alignment;
        for (auto& ti : list) {
            ti.ptr = base_ + dataStart + ti.offset;
            tensors[ti.name] = ti;
        }
        printf("[GGUF] Loaded %s: %d layers, embd=%d, ff=%d, vocab=%d, merges=%zu\n",
               path, cfg.n_layer, cfg.n_embd, cfg.n_ff, cfg.n_vocab, merge_ranks.size());
        return true;
    }

    const GgufTensorInfo* Find(const std::string& name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }

    // Exact Gemma 4 BPE Tokenizer (handles control tokens, UTF-8 Japanese, SentencePiece '▁', byte fallback)
    std::vector<int32_t> Encode(const std::string& text, bool addBos = true, bool parseSpecial = true) const {
        std::vector<int32_t> out;
        if (addBos && add_bos) out.push_back(bos_id);

        size_t i = 0;
        std::string chunk;
        auto flushChunk = [&]() {
            if (chunk.empty()) return;
            EncodeBpeSegment(chunk, out);
            chunk.clear();
        };

        while (i < text.size()) {
            bool matchedSpecial = false;
            if (parseSpecial && text[i] == '<') {
                for (const auto& sp : special_tokens) {
                    if (text.compare(i, sp.first.size(), sp.first) == 0) {
                        flushChunk();
                        out.push_back(sp.second);
                        i += sp.first.size();
                        matchedSpecial = true;
                        break;
                    }
                }
            }
            if (!matchedSpecial) {
                chunk.push_back(text[i++]);
            }
        }
        flushChunk();
        return out;
    }

    std::string DecodeToken(int id) const {
        if (id < 0 || id >= (int)vocab.size()) return "";
        // Do not emit control tokens as text
        if (id < (int)token_types.size() && token_types[id] == 3) return "";
        const std::string& s = vocab[id];
        if (s.size() == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
            char ch = (char)strtol(s.substr(3, 2).c_str(), nullptr, 16);
            return std::string(1, ch);
        }
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size(); ) {
            if (i + 2 < s.size() && (uint8_t)s[i] == 0xE2 && (uint8_t)s[i+1] == 0x96 && (uint8_t)s[i+2] == 0x81) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(s[i++]);
            }
        }
        return out;
    }

private:
    void EncodeBpeSegment(const std::string& raw, std::vector<int32_t>& out) const {
        // Replace ASCII space ' ' with SentencePiece '▁' (0xE2 0x96 0x81)
        std::string s;
        s.reserve(raw.size() * 2);
        for (char ch : raw) {
            if (ch == ' ') { s.push_back((char)0xE2); s.push_back((char)0x96); s.push_back((char)0x81); }
            else s.push_back(ch);
        }

        // Split into initial UTF-8 codepoints (linked list of symbols for O(N log N) BPE merging)
        struct Sym { std::string text; int prev; int next; bool alive; };
        std::vector<Sym> syms;
        for (size_t i = 0; i < s.size(); ) {
            unsigned char c = (unsigned char)s[i];
            size_t len = (c < 0x80) ? 1 : (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
            if (i + len > s.size()) len = s.size() - i;
            int idx = (int)syms.size();
            syms.push_back({ s.substr(i, len), idx - 1, idx + 1, true });
            i += len;
        }
        if (syms.empty()) return;
        syms.back().next = -1;

        struct Cand {
            int32_t rank;
            int left;
            int right;
            size_t len;
            bool operator>(const Cand& o) const {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

        auto tryPush = [&](int l, int r) {
            if (l < 0 || r < 0 || !syms[l].alive || !syms[r].alive) return;
            std::string key;
            key.reserve(syms[l].text.size() + 1 + syms[r].text.size());
            key.append(syms[l].text); key.push_back(' '); key.append(syms[r].text);
            auto it = merge_ranks.find(key);
            if (it != merge_ranks.end()) {
                pq.push({ it->second, l, r, syms[l].text.size() + syms[r].text.size() });
            }
        };

        for (int i = 0; i + 1 < (int)syms.size(); i++) tryPush(i, i + 1);

        while (!pq.empty()) {
            Cand c = pq.top(); pq.pop();
            if (!syms[c.left].alive || !syms[c.right].alive) continue;
            if (syms[c.left].next != c.right) continue;
            if (syms[c.left].text.size() + syms[c.right].text.size() != c.len) continue;

            syms[c.left].text += syms[c.right].text;
            syms[c.right].alive = false;
            int nxt = syms[c.right].next;
            syms[c.left].next = nxt;
            if (nxt >= 0) syms[nxt].prev = c.left;

            tryPush(syms[c.left].prev, c.left);
            tryPush(c.left, nxt);
        }

        for (int idx = 0; idx >= 0; idx = syms[idx].next) {
            if (!syms[idx].alive) continue;
            auto it = token_to_id.find(syms[idx].text);
            if (it != token_to_id.end()) {
                out.push_back(it->second);
            } else {
                for (unsigned char b : syms[idx].text) out.push_back(byte_tokens[b]);
            }
        }
    }

    HANDLE hFile_ = INVALID_HANDLE_VALUE;
    HANDLE hMap_ = nullptr;
    const uint8_t* base_ = nullptr;
    uint64_t fileSize_ = 0;
};
