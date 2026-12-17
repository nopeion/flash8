<p align="center">
  <img src="assets/banner.png" alt="flash8 — 256K Hybrid CUDA / AVX-512 Engine" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus" alt="C++20" />
  <img src="https://img.shields.io/badge/CUDA-sm__89%20(Ada)-76B900?style=flat-square&logo=nvidia" alt="CUDA sm_89" />
  <img src="https://img.shields.io/badge/SIMD-AVX--512%20VNNI-0071C5?style=flat-square" alt="AVX-512 VNNI" />
  <img src="https://img.shields.io/badge/Dependencies-Zero-22C55E?style=flat-square" alt="Zero Dependencies" />
  <img src="https://img.shields.io/badge/License-MIT-38BDF8?style=flat-square" alt="MIT License" />
</p>

**flash8** is a zero-dependency C++20 + CUDA (`sm_89`) + AVX-512 VNNI inference engine built from scratch for **`Qwen4-35B-A3B`** (`qwen4exp`) on **8 GB VRAM + 32 GB DDR5 + NVMe** laptops. It delivers **100%-lossless 256K (`262,144`) context** inference at **47–49 tok/s** with zero Windows WDDM VRAM spillover, fast batched prefill, and an OpenAI-compatible HTTP/SSE server with NVMe-backed multi-session caching.

---

## Benchmarks

Reference hardware: **RTX 4060 Laptop (8 GB VRAM)**, **8C/16T AVX-512 VNNI CPU**, **32 GB DDR5-5600** (~41.7 GB/s measured AVX-512 read bandwidth), **NVMe SSD** (Windows x64).  
Model: **`Qwen4-35B-A3B`** (`qwen4exp`, ~31 GB mixed `IQ3_S` / `IQ4_XS` / `Q4_K` GGUF, 40 trunk blocks + `blk.40` native MTP head), **`ctx = 262,144` (256K)**, 100% lossless (`lm_head = 1.84 ms`, zero WDDM spill):

| Workload | `llama.cpp` (MTP=2, 256K) | **`flash8` Raw (`B=1`)** | **`flash8` MTP-2 (`blk.40`)** | Speedup |
|---|---:|---:|---:|---:|
| **0K Decode** (`ctx=262K`) | 14.5 tok/s (`7,810 MiB`) | **36.42 tok/s** | **45.3–48.9 tok/s** (`7,408 MiB`) | **3.1–3.4×** |
| **32K Decode** (`32,768` filled) | 8.7 tok/s (at 30K) | **39.87 tok/s** (`25.1 ms/tok`) | **49.23 tok/s** (`20.3 ms/tok`) | **5.7×** |
| **128K Decode** (`131,072` filled) | WDDM spill (`< 8 tok/s`) | **39.95 tok/s** (`25.0 ms/tok`) | **48.44 tok/s** (`20.6 ms/tok`) | **> 6.0×** |
| **244K Decode** (`250,000` filled) | WDDM spill (`< 7 tok/s`) | **38.43 tok/s** (`26.0 ms/tok`) | **47.04 tok/s** (`21.3 ms/tok`) | **> 6.7×** |
| **Sampled Decode** (`temp=0.6`, GPU Top-64) | — | — | **42.7–48+ tok/s** | — |
| **Batched Prefill** (`pp=512` / `2048` / `8192`) | — | **249.5 / 229.2 / 182.3 tok/s** (peak `300 tok/s`) | — | — |
| **Multi-Session / New-Chat Switch** (`4.3K`–`13.8K` ctx) | Cold re-prefill | **~42–130 ms NVMe restore** (`4K–17K tok/s` eff.) | — | **40–150×** |
| **Cold Start** | ~12 s | **1.1–1.3 s** | **1.1–1.3 s** | **~9.5×** |

---

## 3-Tier Memory Architecture (256K Context on 8 GB VRAM)

```mermaid
flowchart LR
    subgraph VRAM["VRAM — 7.2 GiB (Strict WDDM Headroom)"]
        T["Non-Expert Trunk Weights<br/>2.54 GiB Native GGML"]
        S["GDN Recurrent States + PLE<br/>63 MiB"]
        I["256K QSA 4:1 Indexer Keys<br/>85 MiB (Q8_0)"]
        M["blk.40 MTP Draft Head<br/>48 Hot Expert Slots"]
        H["Dynamic Hot MoE Cache<br/>~1,819–1,851 Trunk Experts"]
    end

    subgraph RAM["System RAM — ~18 GiB (Zero-Copy)"]
        E["All 10,240 MoE Experts (mmap)<br/>15.03 GiB · 12 AVX-512 VNNI Threads"]
        K["256K Mapped Pinned Q8_0 KV<br/>2.66 GiB max · Lazy 4096-tok Pages"]
    end

    subgraph NVME["NVMe SSD — 0 Active RAM"]
        P["PLE Engram Table<br/>11.52 GiB · 16-Thread Lazy Gather"]
        C["Multi-Session 256K LRU Slots<br/>4 Chat Slots + Shared Prefix Cache"]
    end

    E <-->|"Overlap CPU MoE + Async Promote"| H
    K -->|"Zero-Copy PCIe Gather on copy_stream"| I
    P -->|"~0.1–0.3 ms/tok"| S
    C <-->|"~40–130 ms Save / Restore"| K
```

| Tier | Budget | Contents |
|---|---|---|
| **VRAM** | `~7,390–7,408 MiB` (`~780–800 MiB` free) | All non-expert trunk weights (`2.54 GiB`), GDN states (`63 MiB`), full 256K QSA 4:1 pooled indexer keys in Q8_0 (`85 MiB`), `blk.40` MTP head (`48` hot slots), single-snapshot GPU rollback (`63 MiB`), and IQ3_S-weighted dynamic hot MoE cache (`~1,819–1,851` experts, ~60–68% warm decode hit rate). |
| **System RAM** | `~18 GiB` | All 10,240 MoE routed experts (`15.03 GiB` via `FILE_FLAG_RANDOM_ACCESS` mmap, evaluated on 12 AVX-512 VNNI threads) + lazy-allocated 256K zero-copy mapped pinned Q8_0 KV store (`2.66 GiB` max). |
| **NVMe SSD** | `0` active RAM | `per_layer_token_embd` Engram table (`11.52 GiB`, 16 parallel lazy row reads/token) + up to 4 full 256K session LRU slots & shared system/workspace prefix caches. |

---

## Core Engineering Highlights

- **40/40 Chained Mega CUDA Graphs (Zero WDDM Bubbles):** Device-pointer step metadata (`d_step_pos`, `d_mtp_meta`) allows capturing **all 40 trunk layers** (including Layer 1 PLE+GDN and all 10 multi-stream 256K QSA layers), `blk.40` MTP drafts, `lm_head`, and GPU state rollback (`0.1 ms`) into 1 `cudaGraphLaunch` per layer for `B=1` and `B=2..4`.
- **100% GPU-Autonomous 256K QSA Pipeline:**
  - Fused Q8_0 query quantization + 4-lane-per-pool `__dp4a` 256K pool scoring (`0.36 ms`/10L, `237 GB/s`).
  - Parallel 256-thread reverse-prefix Top-K threshold scan + lock-free 4096-slot shared-memory union deduplication (zero host syncs).
  - Persistent 16-block zero-copy PCIe gather on `copy_stream` overlapped concurrently with `attn_q/k/v`.
  - 64-thread (`float4` + `uint16_t`) Tile-4 `kGqaSplits=24` Split-K Flash-Decoding (`0.76 ms`/10L, bit-exact FP32).
- **512-Thread Register-Resident GDN (`0` stack spill):** `sr[32]` stays 100% in registers (`0.43 ms`/30L at `B=1`, `0.64 ms`/30L at `B=3`).
- **Fast `B=512` Prefill Pipeline:**
  - **AVX-512 VNNI `4×4` packed CPU MoE kernels** (`IQ3_S`, `IQ4_XS`, `Q4_K`, up to `418 tok/s` CPU MoE) reading and dequantizing each expert row once across all routed tokens.
  - **Ada `sm_89` Tensor Core WMMA tiled GEMMs (`64×64×32`, FP16→FP32)** for `B >= 16` across `Q8_0`, `BF16`, `F32`, `Q4_K`, and `Q6_K` (`3.0×` faster GPU prefill).
  - **64-thread GQA-8 causal batch attention** (8× less KV traffic for `0K–2K` prefill) + formally disjoint phase scratch aliasing (`B=512` in `+46 MiB` VRAM).
- **Native `blk.40` MTP-2 Speculative Decoding + GPU Top-64 Graph:**
  - Lossless 2-step speculative drafting + batched `B=3` verification + `0.1 ms` graphed GPU rollback.
  - Exact 2-stage GPU Top-64 kernel captured inside the chained head CUDA Graph (`1.5 KB` D2H instead of `3 MB` raw logits + `<0.002 ms` zero-allocation Leviathan et al. sampler), keeping full speed even at `temperature > 0`.
- **NVMe Multi-Session 256K Cache + Auto-Learned Shared Prefix Cache:**
  - In-RAM `StateSnapshot` before atomic `<|im_start|>` for zero-disk-I/O multi-turn continuation (immune to `\n\n` / `<tool_call>` BPE boundary merges).
  - Automatic NVMe checkpointing of both `<|im_start|>system ... <|im_end|>` (system prompt + tool schemas) and learned static injected workspace context (e.g., repo guidelines / skill catalogs before volatile timestamps).
  - Up to 4 LRU full-session 256K NVMe slots (GDN + PLE + QSA indexer pools + full paged Q8_0 KV, cleaned up automatically on exit) + live console prefill progress/ETA logs.

---

## Requirements

- **OS:** Windows 10/11 x64
- **GPU:** NVIDIA RTX 40-series (`sm_89`, 8 GB+ VRAM) with CUDA Toolkit 12.x / 13.x (`CUDA_PATH` set)
- **CPU:** x86-64 CPU with **AVX-512F + AVX-512BW + AVX-512 VNNI** (e.g., AMD Zen 4/5 or Intel Ice Lake / Sapphire Rapids+)
- **RAM / Storage:** 32 GB+ DDR5 RAM + NVMe SSD
- **Build Tools:** Visual Studio 2022+ (MSVC C++20) with CMake & Ninja
- **Model:** A `Qwen4-35B-A3B` (`qwen4exp`) GGUF file (with native `blk.40` MTP block recommended)

---

## Build & Test

`scripts\build.bat` automatically detects Visual Studio (via `vswhere.exe`) and `nvcc` (via `PATH` / `CUDA_PATH`):

```bat
scripts\build.bat configure
scripts\build.bat build
scripts\build.bat test
```

You can override the target CUDA architecture with `set F8_CUDA_ARCH=89` (default `89`) before running `configure`.

All 7 unit/smoke tests run via CTest (`gguf`, `tokenizer`, `kda`, `layers`, `gdn_layer`, `qsa`, `cuda_smoke`).

---

## Usage

### 1. OpenAI-Compatible HTTP/SSE Server

```bat
scripts\flash8_server.bat path\to\qwen4-35b-a3b.gguf
```

Or invoke directly with custom flags:

```bat
build\flash8_server.exe path\to\qwen4-35b-a3b.gguf --ctx 262144 --port 8080 --threads 12 --headroom 830 --mtp-depth 2
```

**CLI Flags:**
- `--ctx <n>`: Maximum context length (default `262144`)
- `--port <n>` / `--host <ip>`: Bind address (default `127.0.0.1:8080`)
- `--threads <n>`: CPU MoE thread count (default `12`)
- `--headroom <mib>`: VRAM headroom below WDDM limit (default `830`; raise if other GPU apps are open)
- `--mtp-depth <0..3>` / `--no-mtp`: Native `blk.40` speculative draft depth (default `2`)
- `--no-think`: Disable `<think>` reasoning prefix by default (still toggleable per request via `reasoning_effort` or `enable_thinking`)
- `--alias <name>`: Model ID exposed on `/v1/models` (default `qwen4-35b-a3b`)

**Supported Endpoints & Features:**
- `GET /health` — Engine status, MoE cache hit rate, MTP acceptance rate, and NVMe cache slot stats
- `GET /v1/models` — OpenAI model listing with `context_length`
- `POST /v1/chat/completions` — Streaming SSE & non-streaming, Qwen4 chat template (`role: "developer"` → `"system"`), `reasoning_effort` (`off`/`none`/`low`/`medium`/`high`), `reasoning_content` (`<think>`), OpenAI `tool_calls` (`<tool_call>`), and `usage.prompt_tokens_details.cached_tokens`
- `POST /completion` — Raw prompt completion endpoint

**Client Configuration (OpenAI-Compatible Coding Agents):**
- **Base URL:** `http://127.0.0.1:8080/v1`
- **Model ID:** `qwen4-35b-a3b`
- **API Key:** any non-empty string (e.g., `local`)

### 2. Benchmark Tool

```bat
build\bench_cuda.exe path\to\qwen4-35b-a3b.gguf 262144 128 12 2 830
```

Set `F8_PROFILE=1` for detailed per-phase GPU/CPU/QSA/MTP timing breakdowns, or `F8_BENCH_PP8K=1` to include an 8,192-token sparse-QSA prefill benchmark.

---

## Scope & Known Limitations

- **Model-specific by design:** Engineered specifically for the `qwen4exp` architecture (`Qwen4-35B-A3B`: Hyper-Connections + GDN linear attention + 256K QSA sparse attention + PLE Engram + 256-expert MoE + `blk.40` MTP). It is not a general-purpose runtime for arbitrary model families.
- **Platform:** Currently targets **Windows x64** (`Winsock2` HTTP server, Win32 `CreateFileA` mmap) + **CUDA `sm_89`** + **AVX-512 VNNI**. Linux/POSIX port and AVX2 fallback paths are straightforward future contributions.
- **Cold prefill physics:** Because routed MoE weights (`15 GiB`) live in system DDR5, the very first cold prefill of a huge 10K–14K coding-agent prompt is bounded by DDR5 memory bandwidth (~180–250 tok/s). Subsequent turns and new chats automatically hit the in-RAM snapshot or NVMe shared-prefix cache in milliseconds.

---

## Project Layout

```text
flash8/
├── assets/banner.png          # Project banner
├── CMakeLists.txt             # Zero-dependency CMake build (C++20 + CUDA)
├── LICENSE                    # MIT License
├── scripts/
│   ├── build.bat              # Auto-detecting VS + CUDA build/test wrapper
│   ├── flash8_server.bat      # Portable server launcher
│   ├── dump_*_ref.py          # NumPy golden reference generators for unit tests
│   └── gen_unicode.py         # Unicode table generator for BPE pre-tokenizer
├── src/
│   ├── core/                  # Common utils, zero-copy mmap, thread pool
│   ├── format/                # Native GGUF parser, JSON parser, BPE tokenizer
│   ├── model/                 # Qwen4 config, GGUF loader, 256K Hybrid CUDA Engine
│   ├── ops/cpu/               # AVX-512 VNNI quant/MoE kernels + CPU reference ops
│   ├── ops/cuda/              # sm_89 CUDA kernels (WMMA GEMM, QSA, GDN, HC, Top-64, MTP)
│   └── server/                # OpenAI HTTP/SSE server, chat template, fast sampler
├── tests/                     # 7 CTest unit & CUDA smoke tests + reference fixtures
└── tools/                     # flash8_server, bench_cuda, gguf_info, hwbench, compare_logits
```

---

## License

[MIT](LICENSE)
