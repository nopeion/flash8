<p align="center">
  <img src="assets/banner.png" alt="flash8 - 256K Hybrid CUDA / AVX-512 Engine" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus" alt="C++20" />
  <img src="https://img.shields.io/badge/CUDA-sm__80%2B%20%2F%20sm__89-76B900?style=flat-square&logo=nvidia" alt="CUDA sm_80+ / sm_89" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20%7C%20Linux-4B5563?style=flat-square" alt="Windows and Linux" />
  <img src="https://img.shields.io/badge/Dependencies-Zero-22C55E?style=flat-square" alt="Zero Dependencies" />
  <img src="https://img.shields.io/badge/License-MIT-38BDF8?style=flat-square" alt="MIT License" />
</p>

**flash8** is a zero-dependency C++20 + CUDA (`sm_80+` / `sm_89`) + AVX-512 VNNI / AVX2 inference engine built from scratch for **`Qwen4-35B-A3B`** (`qwen4exp`) on Windows x64 and Linux x64. It scales automatically from **8 GB VRAM laptops** (hybrid GPU/CPU + PCIe-split MoE with zero Windows WDDM spillover) up to **24 GB+ GPUs** (100% VRAM-resident experts, zero-sync full-layer CUDA Graphs, 256K VRAM-resident `Q8_0`/`Q4_0` KV pages, adaptive `B <= 8` MTP speculative decoding, and `B=1024` INT8 Tensor Core prefill), serving an OpenAI-compatible HTTP/SSE API with RAM-budget LRU multi-agent session caching.

---

## Benchmarks

Models: **`Qwen4-35B-A3B`** (`qwen4exp`, 40 trunk blocks + `blk.40` native MTP head), 100% lossless:
- **Unsloth `UD-IQ4_NL` + `engram-Q8_0`** (official non-abliterated, zero 3-bit tensors, `412` `Q8_0` dense tensors, updated Dec-7 MTP, 20.53 GiB `Q8_0` Engram in 2 MB HugePages)
- **Unsloth `UD-IQ4_XS` + `engram-IQ4_NL`** (official non-abliterated, zero 3-bit tensors, `~164K` VRAM-resident KV, updated Dec-7 MTP)
- **Mix-31G / Mix-33G** (abliterated community GGUF builds, `IQ3_S`/`IQ4_XS`/`Q4_K`/`Q5_K`)

### 1. NVIDIA L4 (24 GB VRAM, `sm_89`, 72W TDP, 53 GB RAM, Linux x64)

Full-VRAM zero-sync CUDA Graph mode (`10,496` preloaded experts across all 41 layers), `B=1024` INT8 Tensor Core prefill, 2 MB HugePage Engram, 20 GiB in-RAM multi-agent slot store:

#### Official Unsloth `UD-IQ4_NL` + `engram-Q8_0` (`ctx=262K`, `21,082 MiB` VRAM, 20.53 GiB `Q8_0` Engram in HugePages)

| Workload | `kv=Q4_0` (`~124K` VRAM KV, `1.55 GiB`/256K slot) Raw / **MTP-3** / **MTP-5** | `kv=Q8_0` (`~64K` VRAM KV, `2.80 GiB`/256K slot) Raw / **MTP-3** / **MTP-5** |
|---|---:|---:|
| **0K Decode** (`ctx=262K`) | **58.48** / **90.87** / 83.79 tok/s | 57.49 / **94.85** / 76.08 tok/s |
| **32K Decode** (`32,768` filled) | **53.96** / **84.14** / 77.54 tok/s | 52.05 / 74.08 / 67.63 tok/s |
| **128K Decode** (`131,072` filled) | **52.70** / 76.10 / **83.31 tok/s** | 50.56 / 70.99 / 67.53 tok/s |
| **244K Decode** (`250,000` filled) | **51.66** / **81.02** / 68.94 tok/s | 49.77 / 75.09 / 70.89 tok/s |
| **Batched Prefill** (`pp=512` / `2048` / `8192`) | **1,322.9 / 1,418.6 / 1,413.9 tok/s** | **1,332.7 / 1,425.0 / 1,393.7 tok/s** |

*With `engram-IQ4_NL` (11.0 GiB HugePages) and `kv=Q8_0`, `UD-IQ4_NL` reaches `54.71 / 96.76 tok/s` (0K) and `48.78 / 94.79 tok/s` (128K). `UD-IQ4_XS` (`20,042 MiB` VRAM, `~164K` VRAM KV in `Q8_0`) reaches `56.58 / 84.35 tok/s` (0K), `50.56 / 84.15 tok/s` (128K), and `1,093.7 / 1,148.6 / 1,114.4 tok/s` prefill.*

#### Mix-31G (`ctx=262K`, `18,960 MiB` VRAM, `3,603 MiB` free, up to `~256K` VRAM-resident KV)

| Workload | Raw (`B=1`) | **MTP-2 (`blk.40`)** | **MTP-3 (`blk.40`)** |
|---|---:|---:|---:|
| **0K Decode** (`ctx=262K`) | 60.65 tok/s | **87.16 tok/s** | **91.53 tok/s** |
| **32K Decode** (`32,768` filled) | 55.25 tok/s | **88.42 tok/s** | 83.15 tok/s |
| **128K Decode** (`131,072` filled) | 54.75 tok/s | **89.62 tok/s** | **94.94 tok/s** |
| **244K Decode** (`250,000` filled) | 53.52 tok/s | **86.94 tok/s** | 81.60 tok/s |
| **Code Edit Decode** (Hybrid N-gram + MTP-2) | - | **118+ tok/s** | - |
| **Batched Prefill** (`pp=512` / `2048` / `8192`) | **1,286.2 / 1,360.9 / 1,327.6 tok/s** (peak `1,423.8 tok/s`) | - | - |

#### Mix-33G (`Q5_K` + `Q4_K` + `IQ4_XS`, `21,032 - 21,074 MiB` VRAM, `~64K - 68K` VRAM KV + zero-copy pinned spillover)

| Workload | `ctx=128K` Raw / **MTP-2** | `ctx=256K` Raw / **MTP-2** |
|---|---:|---:|
| **0K Decode** | 55.20 / **87.40 tok/s** | 55.06 / **76.93 tok/s** |
| **32K Decode** (`32,768` filled) | 50.62 / **71.90 tok/s** | 50.79 / **73.53 tok/s** |
| **128K Decode** (`131,072` filled) | 49.16 / **82.95 tok/s** | 48.91 / **82.84 tok/s** |
| **244K Decode** (`250,000` filled) | - | 48.01 / **76.04 tok/s** |
| **Batched Prefill** (`pp=512` / `2048` / `8192`) | **1,346.3 / 1,454.5 / 1,412.9 tok/s** | **1,357.2 / 1,442.2 / 1,403.2 tok/s** |

### 2. RTX 4060 Laptop (8 GB VRAM, `sm_89`, 8C/16T AVX-512 VNNI, 32 GB DDR5, NVMe, Windows x64)

Hybrid GPU/CPU MoE (`7,412 MiB` VRAM used, `776 MiB` free, zero WDDM spill), IQ3_S-weighted hot VRAM expert cache (`2,290` cached experts), FR-Spec 49K draft shortlist, Hybrid Suffix/N-gram + MTP-2:

| Workload | `llama.cpp` (MTP=2, 256K) | **`flash8` MTP-2 (`blk.40`)** | Speedup |
|---|---:|---:|---:|
| **0K Decode** (`ctx=262K`) | 14.5 tok/s (`7,810 MiB`) | **63.9 - 68.5 tok/s** (`7,412 MiB`) | **4.4 - 4.7x** |
| **32K Decode** (`32,768` filled) | 8.7 tok/s (at 30K) | **66.2 tok/s** | **7.6x** |
| **128K Decode** (`131,072` filled) | WDDM spill (`< 8 tok/s`) | **60.8 tok/s** | **> 7.5x** |
| **244K Decode** (`250,000` filled) | WDDM spill (`< 7 tok/s`) | **61.4 tok/s** | **> 8.5x** |
| **Code Edit Decode** (Hybrid N-gram + MTP-2) | - | **88.6 tok/s** | - |
| **Batched Prefill** (`pp=512` / `2048` / `8192`) | - | **781.6 / 766.5 / 517.4 tok/s** | - |
| **Cold Start** | ~12 s | **1.1 - 1.3 s** | **~9.5x** |

---

## Adaptive Memory Architecture

`flash8` probes GPU VRAM and system RAM at startup and selects the optimal memory layout automatically:

- **8 GB VRAM Tier (Hybrid GPU/CPU/NVMe):**
  - **VRAM (~7.2 GiB, strict WDDM headroom):** All non-expert trunk weights, GDN states (`63 MiB`), full 256K QSA 4:1 pooled indexer keys in Q8_0 (`85 MiB`), `blk.40` MTP head (`64` hot slots), and IQ3_S-weighted dynamic hot MoE cache (`~2,290` experts, ~60-78% warm decode hit rate).
  - **System RAM (~18 GiB):** All 10,240 routed MoE experts (`mmap`, AVX-512 VNNI / AVX2 parallel evaluation) + lazy-allocated 256K zero-copy mapped pinned Q8_0 KV store (`2.66 GiB` max).
  - **NVMe SSD:** `per_layer_token_embd` Engram table (`11.52 GiB`, 16 parallel lazy reads/token) + LRU session cache slots.
- **24 GB+ VRAM Tier (Full-VRAM Zero-Sync Mode):**
  - **VRAM (~19 GiB + up to 2.7 GiB KV):** 100% of all 41 layers' MoE experts (`10,496` experts) preloaded sequentially at startup, plus all 256K Q8_0 KV pages allocated directly in VRAM (`VRAM-resident KV pages`) whenever headroom permits.
  - **High-RAM (32 GB+ Linux):** Automatically copies the 11 GiB active Engram + token embedding tables into 2 MB HugePages (`MADV_HUGEPAGE`), releases dead mmap pages for VRAM-resident experts (`MADV_DONTNEED`), and reserves up to 20 GiB for zero-syscall in-RAM multi-agent session slots.

---

## Core Engineering Highlights

- **40/40 Chained & Full-VRAM Zero-Sync CUDA Graphs:** Device-pointer metadata (`d_step_pos`, `d_mtp_meta`) captures all 40 trunk layers (including Layer 1 PLE+GDN and 10 multi-stream 256K QSA layers), `blk.40` MTP drafts, `lm_head`, and `0.1 ms` GPU rollback up to `B <= 8`. On 24 GB+ GPUs where all experts fit in VRAM, `MaxM<1/4/8>` templated `launch_moe_gpu_hits_grouped_dp` removes all 42 host syncs per decode cycle while keeping `B=1` at 40-43 registers (0 spill) and `B<=4` at 62-88 registers.
- **Hybrid CPU + PCIe Miss Split (8 GB GPUs):** During multi-token speculative verification on hybrid 8 GB GPUs, missing MoE experts are dynamically split between AVX-512 VNNI CPU threads and async `copy_stream` PCIe staging (`kPcieMissSlots=6`, toggleable with `F8_NO_PCIE_SPLIT=1`).
- **Ada / Ampere `sm_80+` INT8 Tensor Core (`mma.sync.aligned.m16n8k32`) Prefill:**
  - Dense `Q8_0` SoA GEMMs (`B >= 16`) copy raw `int8` weights directly to shared memory with inline `X` Q8 quantization (1.7x faster than FP16 WMMA).
  - `IQ3_S` and `IQ4_XS` prefill MoE (`M=16, N=128, K=32`) dequantize directly to `int8` with shared-memory LUTs and zero-sync on-GPU tile building (`launch_moe_gpu_wmma_grouped_dp`), scaling up to single-pass `B=1024` on 15 GB+ GPUs (with automatic FP16 WMMA fallback for `Q4_K`, `Q5_K`, and `sm_75`).
  - Batched Layer 1 PLE (`launch_ple_mix_batch`) replaces `2*B` serial kernel launches with 2 launches.
- **100% GPU-Autonomous 256K QSA Pipeline (`Q8_0` and `Q4_0` KV):**
  - Decode (`B <= 8`): fused Q8_0 `__dp4a` pool scoring, parallel 256-thread histogram Top-K + 4096-slot shared-memory union deduplication, overlapped `copy_stream` gather, and 64-thread Split-K Flash-Decoding supporting both `Q8_0` (`544 B/row`) and `Q4_0` (`288 B/row`, `--kv-type q4_0`, doubling VRAM-resident KV capacity from `~64K` to `~124K` on L4 while keeping `blk.40` MTP KV in `Q8_0`).
  - Prefill (`pos > 2048` on VRAM-resident KV): `launch_qsa_prefill_paged_direct` batches 32 tokens with multi-token DP4A scoring, shared-memory histograms, parallel per-token Top-K tiebreaking, and zero-gather direct-paged WMMA FP16 GQA-8 attention for both `Q8_0` and `Q4_0` KV (reaching `1,413.9 tok/s` at `pp=8192` on L4).
- **Split-4 Register-Resident GDN:** 128-CTA split-4 exact FP32 GDN (`k_gdn_recurrent_gated_batch_split4`) with 0 stack spill.
- **Native `blk.40` MTP + FR-Spec + Hybrid Suffix/N-gram Speculative Decoding (`depth 1..7`):**
  - 49,152-token FR-Spec draft shortlist (+ dynamic prompt/special tokens) keeps MTP drafting at `~1.5-2.8 ms`, with cumulative `min_m` confidence gating scaling adaptively from `depth=1..3` on prose up to `depth=5..7` on high-confidence code/JSON spans.
  - Lossless 3-gram/4-gram suffix matching (up to 7 tokens) boosts repetitive code-edit throughput up to `88.6 tok/s` (RTX 4060) and `118+ tok/s` (L4).
  - Exact GPU Top-64 kernel captured inside the chained head CUDA Graph (`1.5 KB` D2H instead of `3 MB` raw logits) preserves full speed at `temperature > 0`.
- **Multi-Agent Session Cache & Coding-Agent OpenAI Server:**
  - Lock-free `/health` endpoint with strict FIFO inference queueing (`max_conns=64`), Bearer API key auth (`--api-key` / `F8_API_KEY`), and `X-Accel-Buffering: no` for reverse proxies.
  - Direct in-RAM session slot store (`--ram-slots-mib`, auto up to 20 GiB on High-RAM Linux / 8 GiB on 32 GB+ Windows) with proactive RAM-budget LRU eviction of abandoned chats (protecting active restore targets and shared system/learned prefixes), seamless `--session-dir` (auto `/dev/shm` on Linux) fallback, up to 32 concurrent LRU slots (`--slots`), automatic system + learned workspace prefix caching, and automatic 8K-token mid-conversation RAM checkpoints for fast message edits and subagent branching.
  - Native Qwen4 chat template with segmented anti-injection tokenization, `reasoning_effort` (`off`/`low`/`medium`/`high`), `preserve_thinking`, `tool_choice` (`none`/`auto`/`required`/named function), schema-aware XML `<tool_call>` parameter coercion, `stop` sequences, `stream_options.include_usage`, and `/v1/completions` support.

---

## Requirements

- **OS:** Windows 10/11 x64 or Linux x64
- **GPU:** NVIDIA GPU with CUDA Toolkit 12.x / 13.x (`sm_80+` / `sm_89` recommended; `sm_75` supported via FP16 WMMA fallback), 8 GB+ VRAM
- **CPU:** x86-64 CPU (AVX-512 VNNI recommended for 8 GB hybrid mode; AVX2 fallback supported via `-DF8_AVX512=OFF` on MSVC or `-march=native` on Linux)
- **RAM / Storage:** 32 GB+ RAM (or 53 GB High-RAM for HugePage Engram + in-RAM session slots) and NVMe SSD
- **Build Tools:** CMake + Ninja + C++20 compiler (Visual Studio 2022+ on Windows, GCC 11+ / Clang on Linux)
- **Model:** A `Qwen4-35B-A3B` (`qwen4exp`) single or multi-shard split GGUF file (with native `blk.40` MTP block recommended; optional external `--ple` Engram table supported)

---

## Build & Test

### Windows (MSVC + CUDA)

`scripts\build.bat` automatically detects Visual Studio (via `vswhere.exe`) and `nvcc` (via `PATH` / `CUDA_PATH`):

```bat
scripts\build.bat configure
scripts\build.bat build
scripts\build.bat test
```

### Linux (GCC/Clang + CUDA)

`scripts/build.sh` automatically detects the GPU compute capability via `nvidia-smi`:

```bash
chmod +x scripts/build.sh
./scripts/build.sh test
```

Override the target CUDA architecture on either platform with `F8_CUDA_ARCH=89` (or `86`, `80`, `75`) before configuring.

All 8 CTest suites run automatically (`gguf`, `tokenizer`, `server`, `kda`, `layers`, `gdn_layer`, `qsa`, `cuda_smoke`).

---

## Usage

### 1. OpenAI-Compatible HTTP/SSE Server

Windows:

```bat
build\flash8_server.exe path\to\qwen4-35b-a3b.gguf --ctx 262144 --port 8080 --threads 12 --headroom 830 --mtp-depth 2
```

Linux (24 GB+ GPU with High-RAM):

```bash
./build/flash8_server /path/to/qwen4-35b-a3b.gguf \
  --host 127.0.0.1 --port 8080 --ctx 262144 --threads 10 \
  --headroom 512 --mtp-depth 2 --slots 24 \
  --moe-profile /path/to/moe_profile_sm89.bin
```

**CLI Flags:**
- `--ctx <n>`: Maximum context length (default `262144`)
- `--port <n>` / `--host <ip>`: Bind address (default `127.0.0.1:8080`)
- `--threads <n>`: CPU MoE / Engram thread count (default `12`)
- `--headroom <mib>`: VRAM headroom below limit (default `830` on Windows; `512` is safe on headless Linux)
- `--cache-mib <mib>`: Cap VRAM MoE expert cache (`0` = auto)
- `--mtp-depth <0..7>` / `--no-mtp`: Native `blk.40` adaptive speculative draft depth (default `2`; `3` recommended for highest sustained throughput on L4, `5..7` for boilerplate/suffix bursts)
- `--kv-type <q8_0|q4_0>`: Trunk QSA KV cache quantization (default `q8_0`; `q4_0` doubles VRAM-resident KV capacity and halves session snapshot RAM while keeping `blk.40` MTP KV in `Q8_0`; also reads `F8_KV_TYPE` env var)
- `--slots <1..32>`: Concurrent cached conversation slots (default `8`)
- `--ram-slots-mib <n>` / `--no-ram-slots`: In-RAM session slot budget in MiB (`0` = auto, `<0` = disk/tmpfs only)
- `--session-dir <path>`: Session snapshot fallback directory (auto `/dev/shm` on Linux)
- `--moe-profile <path>` / `--no-moe-profile`: Persistent warm MoE cache profile for fast restarts
- `--api-key <secret>`: Require `Authorization: Bearer <secret>` on `/v1/*` (also reads `F8_API_KEY` env var)
- `--ple <path>`: External PLE/Engram GGUF table override (also reads `F8_PLE_PATH` env var; supports Unsloth split GGUFs `-00001-of-00002.gguf` and higher-precision `engram-Q8_0.gguf_file` tables)
- `--no-think`: Disable `<think>` reasoning prefix by default (toggleable per request via `reasoning_effort` or `enable_thinking`)
- `--alias <name>`: Model ID exposed on `/v1/models` (default `qwen4-35b-a3b`)

**Supported Endpoints:**
- `GET /health`: Non-blocking engine status, MoE hit rate, MTP acceptance rate, cached slot counts, and `ram_cache_mib`
- `GET /v1/models`: OpenAI model listing with `context_length`
- `POST /v1/chat/completions`: Streaming SSE and non-streaming chat completions (`reasoning_effort`, `reasoning_content`, `preserve_thinking`, `tools`, `tool_choice`, `stop`, `stream_options.include_usage`, `usage.prompt_tokens_details.cached_tokens`)
- `POST /v1/completions`: OpenAI text completions (streaming SSE and non-streaming)
- `POST /completion`: Raw prompt completion endpoint with per-phase timing stats

### 2. Benchmark Tool

```bash
./build/bench_cuda path/to/qwen4-35b-a3b.gguf 262144 64 10 2 512
```

Environment variables:
- `F8_PROFILE=1`: Per-phase GPU/CPU/Engram/QSA/MTP timing breakdown
- `F8_BENCH_PP8K=1`: Include an 8,192-token sparse-QSA prefill benchmark
- `F8_PREFILL_BATCH=<n>`: Override prefill batch size (auto `512` on 8 GB, `1024` on 15 GB+ GPUs)
- `F8_NO_VRAM_KV=1` / `F8_NO_HUGEPAGE_ENGRAM=1` / `F8_NO_FULL_VRAM_GRAPH=1` / `F8_NO_PCIE_SPLIT=1`: Diagnostic toggles

---

## Scope & Known Limitations

- **Model-specific by design:** Engineered specifically for the `qwen4exp` architecture (`Qwen4-35B-A3B`: Hyper-Connections + GDN linear attention + 256K QSA sparse attention + PLE Engram + 256-expert MoE + `blk.40` MTP). Text-only (no vision projector).
- **8 GB cold prefill:** On 8 GB GPUs where ~78% of MoE weights stay in system DDR5, the first cold prefill of a large prompt is bounded by DDR5 bandwidth and PCIe offload (~517-781 tok/s). Subsequent turns and multi-agent switches hit in-RAM / NVMe prefix caches in milliseconds.

---

## Project Layout

```text
flash8/
├── assets/banner.png          # Project banner
├── CMakeLists.txt             # Zero-dependency CMake build (C++20 + CUDA, Windows & Linux)
├── LICENSE                    # MIT License
├── scripts/
│   ├── build.bat              # Windows VS + CUDA build/test wrapper
│   ├── build.sh               # Linux GCC/Clang + CUDA build/test wrapper
│   ├── flash8_server.bat      # Windows server launcher
│   ├── dump_*_ref.py          # NumPy golden reference generators for unit tests
│   └── gen_unicode.py         # Unicode table generator for BPE pre-tokenizer
├── src/
│   ├── core/                  # Common utils, cross-platform mmap, thread pool
│   ├── format/                # Native GGUF parser, strict JSON parser, BPE tokenizer
│   ├── model/                 # Qwen4 config, GGUF loader, 256K Hybrid / Full-VRAM CUDA Engine
│   ├── ops/cpu/               # AVX-512 VNNI / AVX2 quant & MoE kernels + CPU reference ops
│   ├── ops/cuda/              # sm_80+/sm_89 CUDA kernels (INT8 TC, WMMA, QSA, GDN, HC, PLE, MTP)
│   └── server/                # OpenAI HTTP/SSE server, Qwen4 chat template, fast sampler
├── tests/                     # 8 CTest suites (gguf, tokenizer, server, kda, layers, gdn, qsa, cuda_smoke)
└── tools/                     # flash8_server, bench_cuda, gguf_info, hwbench, compare_logits
```

---

## License

[MIT](LICENSE)
