# gemma4-chimera-dma

**異種ベンダー・3 世代 GPU（NVIDIA CUDA + AMD ROCm HIP + AMD Vulkan 1.3）を協調動作させる Gemma 4 31B（GGUF）専用・超高速マルチ GPU 推論エンジン＆OpenAI 互換 HTTP/SSE サーバー**

A custom cross-vendor, 3-GPU heterogeneous inference engine for **Gemma 4 31B (GGUF Q4_K_M / Q6_K)** on Windows, combining **CUDA**, **ROCm HIP**, and **Vulkan 1.3 Compute** via coherent zero-copy K2K / Dual-Pinned DMA All-Reduce — with **zero model file modification** and **zero quality degradation**.

---

## 特長 / Highlights

- **3-GPU・3-API 異種協調アーキテクチャ**
  - **GPU 0 — NVIDIA RTX 4070 Ti (12 GB, CUDA `sm_89`)**: 全 60 層の約 59.5%（FFN 50/84・SWA-KV 9/16・Full-KV 2/4）＋ 語彙 15%
  - **GPU 1 — AMD Radeon RX 6600 XT (8 GB, ROCm HIP `gfx1032`)**: 全 60 層の約 40.5%（FFN 34/84・SWA-KV 7/16・Full-KV 2/4）＋ 語彙 13%
  - **GPU 2 — AMD Radeon RX 570 (8 GB, Vulkan 1.3 `gfx803` / PCIe 3.0 x1)**: Vocab-Parallel LM Head の **72%（188,736 語彙）** を担当し、4070 Ti / 6600 XT の VRAM を約 794 MiB 解放して **16K（16,384 トークン）コンテキスト** を WDDM ページングゼロで実現
- **モデル無加工・無劣化（Exact FP32 All-Reduce & Lossless Speculative Decoding）**
  - GGUF ファイルを一切改変せず、ロード時にオンメモリで 128B 整列 SoA 形式へ無劣化リパック（追加 VRAM ゼロ）
  - すべての All-Reduce を高精度 FP32 で実行し、`llama.cpp` 基準出力と完全一致する品質を維持
  - 外部ドラフトモデル不要の **Lossless Prompt-Lookup（N-gram）投機的デコード** を搭載（RAG・抽出系で最大 **28.8 tok/s**・100% Bit-Exact）
- **独自カーネルによる徹底的な最適化（外部 BLAS 依存ゼロ）**
  - **CUDA / HIP Graph キャプチャ**：Decode 時の全 60 層＋120 回の GPU 間 K2K All-Reduce（Dual-RMSNorm＋Q8_1 量子化まで完全融合）を 1 グラフ起動で実行
  - **Fused In-Kernel Q4_K / Q6_K → SMEM → Native Tensor Core WMMA**（RTX 4070 Ti）：FP16 中間 VRAM 書き出しを廃止し、4070 Ti の Prefill GEMM を 12 倍以上高速化
  - **2 行レジスタブロッキング LDS キャッシュ `sdot4` GEMM ＋ 8 レーン符号付き INT8 Q6_K**（RX 6600 XT）
  - **Zero-LDS Polaris Wave64 Vulkan シェーダー＋`HOST_CACHED` リードバック＋Keep-Warm クロック維持**（RX 570）：PCIe Gen3 x1 でも 136〜141 GB/s（約 6.0 ms/tok）を達成
  - **Single-Slab VRAM Arena**：1,050 回以上の小口 `cudaMalloc`/`hipMalloc` 断片化を排除して 500〜900 MiB の VRAM を回収
  - **Flash-Decoding（4-Warp Split-K Online Softmax）**：最大 16,384 トークンの長文コンテキストに対応
- **OpenAI 互換 HTTP/1.1 + SSE ストリーミングサーバー**
  - `/v1/chat/completions`（`stream: true/false`）、`/v1/completions`、`/v1/models`、`/tokenize`、`/health`、`/stats` に対応
  - マルチターン会話向けの自動 **KV Prefix Cache** 再利用を内蔵

---

## ベンチマーク結果 / Benchmarks

実測環境：Windows 11 / RTX 4070 Ti (12 GB) + RX 6600 XT (8 GB) + RX 570 (8 GB) / Gemma 4 31B (`Q4_K_M`, 17.4 GiB)

| エンジン / 構成 | 最大コンテキスト | Short Prefill (36 tok) | Long Prefill (255 tok) | Decode (通常) | Decode (RAG・投機ON) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `llama.cpp` (CUDA 単体 + CPU オフロード) | 4,096 | — | — | 2.19 tok/s | — |
| `llama.cpp` (2-GPU Vulkan) | 4,096 | — | — | 7.54 tok/s | — |
| **Gemma4-MultiDMA v7 (3-GPU)** | **16,384 (16K)** | **100.6 tok/s** | **158.7 tok/s** | **20.5〜21.1 tok/s** | **28.8 tok/s** *(Spec 33/35)* |

- **VRAM 使用量（`--ctx 16384`）**：RTX 4070 Ti `~12,150 / 12,282 MiB` | RX 6600 XT `7,825 / 8,176 MiB` | RX 570 `794 / 8,192 MiB`
- **3-GPU 並列ロード時間**：約 10〜13 秒（SoA リパック込み）

---

## アーキテクチャ概要 / Architecture

```
                     ┌──────────────────────────────────────┐
                     │     gemma4_multidma.exe (Host C++)   │
                     │  GGUF Loader / SoA Repacker / HTTP   │
                     └──────┬───────────┬──────────────┬────┘
                            │           │              │
         ┌──────────────────▼──┐     ┌──▼──────────────┴───┐
         │ RTX 4070 Ti (CUDA)  │◄───►│ RX 6600 XT (HIP)    │
         │ 59.5% FFN, 9/16 SWA │DMA  │ 40.5% FFN, 7/16 SWA │
         │ 2/4 Full, 15% Vocab │AR   │ 2/4 Full, 13% Vocab │
         └──────────┬──────────┘     └─────────────────────┘
                    │ Layer 59 x_norm (21.5 KB/tok)
                    ▼
         ┌─────────────────────────────────────────────────┐
         │      RX 570 (Vulkan 1.3 Compute, PCIe x1)       │
         │   72% Vocab-Parallel Q6_K LM Head (188,736 rows)│
         └─────────────────────────────────────────────────┘
```

- **Decode (`B = 1`)**：In-Graph 2-Slot Ping-Pong **Coherent K2K Zero-Copy All-Reduce**（120 バリア/トークン、ホスト同期ゼロ）
- **Prefill / Speculative Verify (`B = 2..128`)**：2-Slot **Dual-Pinned Hardware DMA FP32 All-Reduce**（In-Stream 1 スレッド GPU フェンス同期）

---

## ファイル構成 / Repository Layout

```
.
├── LICENSE                        # The Unlicense (Public Domain)
├── README.md
├── .gitignore
└── engine/
    ├── gemma4_engine.cpp          # 3-GPU ランタイム / 投機的デコード / OpenAI HTTP・SSE サーバー
    ├── nv_backend.cu              # NVIDIA CUDA バックエンド (Fused WMMA / K2K AR / Flash-Decoding)
    ├── amd_backend.hip            # AMD ROCm HIP バックエンド (LDS sdot4 / 8-lane Q6_K / K2K AR)
    ├── rx570_vk_backend.cpp       # AMD RX 570 Vulkan 1.3 LM Head バックエンド (Keep-Warm / HOST_CACHED)
    ├── lm_head_q6k.comp           # Zero-LDS Polaris Wave64 Q6_K Compute Shader (GLSL 450)
    ├── quant_defs.h               # Q4_K / Q6_K / Q8_1・DMA チャネル・プロファイラ構造体定義
    ├── repack_helpers.h           # ロード時 128B 整列 SoA リパッカー＆埋め込み展開
    ├── gguf_reader.h              # GGUF v3 パーサー＆BPE トークナイザー
    ├── http_server.h              # Winsock2 HTTP/1.1 + SSE サーバー＆軽量 JSON パーサー
    ├── build_engine.bat           # 全 DLL・SPIR-V・EXE 一括ビルドスクリプト
    └── start_server.bat           # OpenAI 互換サーバー起動スクリプト (デフォルト 16K)
```

---

## ビルド要件 / Prerequisites

- Windows 10 / 11 (x64)
- Visual Studio 2022（MSVC `cl.exe`）
- NVIDIA CUDA Toolkit（例：v13.2）
- AMD ROCm HIP SDK for Windows（例：6.4）
- LunarG Vulkan SDK（`glslc.exe` / `vulkan-1.lib`、例：1.4.x）

---

## ビルド方法 / Build

環境変数 `CUDA_PATH` / `HIP_PATH` / `VULKAN_SDK` / `CUDA_ARCH` / `AMD_ARCH` を必要に応じて設定し、`engine\build_engine.bat` を実行します（未設定時はスクリプト内のデフォルト値が使用されます）。

```bat
cd engine
build_engine.bat
```

成功すると `lm_head_q6k.spv`、`gemma4_nv.dll`、`gemma4_amd.dll`、`gemma4_rx570_vk.dll`、`gemma4_multidma.exe` が生成されます。

---

## 使い方 / Usage

### 1. OpenAI 互換サーバー起動（デフォルト 16K コンテキスト）

```bat
cd engine
start_server.bat --model C:\path\to\gemma4-31b-Q4_K_M.gguf
```

または環境変数 `GEMMA4_MODEL` を設定して起動できます：

```bat
set GEMMA4_MODEL=C:\path\to\gemma4-31b-Q4_K_M.gguf
start_server.bat
```

### 2. API リクエスト例（`http://127.0.0.1:8000/v1`）

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma4-31b",
    "messages": [{"role": "user", "content": "こんにちは！"}],
    "temperature": 0.7,
    "max_tokens": 256,
    "stream": true
  }'
```

### 3. ベンチマーク＆GPU プロファイラ

```bat
REM 3 プロンプトベンチマーク（Short / Long / RAG + Spec OFF/ON 一致検証）
gemma4_multidma.exe --model C:\path\to\model.gguf --bench --ctx 16384 --n-predict 64

REM Prefill & Decode の GPU ステージ別イベント計測
gemma4_multidma.exe --model C:\path\to\model.gguf --profile --ctx 16384

REM 2-GPU 構成で動かす場合（RX 570 無効化・6K コンテキスト推奨）
gemma4_multidma.exe --model C:\path\to\model.gguf --server --ctx 6144 --vocab-rx570-pct 0 --vocab-nv-pct 38
```

### 主な CLI オプション

| オプション | 既定値 | 説明 |
| :--- | :---: | :--- |
| `--model <path>` | `GEMMA4_MODEL` | Gemma 4 31B GGUF ファイルパス |
| `--model-name <id>` | ファイル名 | `/v1/models` に返すモデル ID |
| `--server` | off | OpenAI 互換 HTTP/SSE サーバーを起動 |
| `--host` / `--port` | `127.0.0.1` / `8000` | バインド先アドレス・ポート |
| `--ctx <tokens>` | `16384` | 最大コンテキスト長 |
| `--speculative <on\|off>` | `on` | Lossless Prompt-Lookup 投機的デコード |
| `--graph <0\|1>` | `1` | Decode 用 CUDA / HIP Graph キャプチャ |
| `--ff-nv <blocks>` | `50` | GPU 0 へ割り当てる FFN ブロック数（全 84 中） |
| `--vocab-nv-pct` / `--vocab-rx570-pct` | `15` / `72` | GPU 0 / GPU 2 の LM Head 語彙分担率（%） |
| `--bench` / `--profile` | off | ベンチマーク実行 / GPU イベント詳細プロファイル |

---

## ライセンス / License

本プロジェクトは **The Unlicense**（パブリックドメイン相当）の下で公開されています。商用・非商用を問わず、著作権表示の義務なく自由に改変・再配布・利用できます。詳細は [LICENSE](LICENSE) をご覧ください。
