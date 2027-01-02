#pragma once
#include "model/cuda_engine.hpp"

#include "core/common.hpp"
#include "format/gguf.hpp"
#include "ops/cpu/moe.hpp"
#include "ops/cpu/ple.hpp"
#include "ops/cpu/quant.hpp"
#include "ops/cuda/quant_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <exception>
#include <mutex>
#include <thread>
#ifndef _WIN32
#include <fstream>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace f8 {

#define CUDA_OK(expr)                                                              \
    do {                                                                           \
        cudaError_t _e = (expr);                                                   \
        F8_CHECK(_e == cudaSuccess,                                                \
                 std::string("CUDA error: ") + cudaGetErrorString(_e) + " at " +   \
                     #expr);                                                       \
    } while (0)

struct DeviceTensor {
    void* ptr = nullptr;
    int8_t* soa_qs = nullptr;
    uint16_t* soa_scales = nullptr;
    uint8_t* soa_ql = nullptr;
    uint8_t* soa_qh = nullptr;
    int8_t* soa_q6_sc = nullptr;
    uint16_t* soa_q6_d = nullptr;
    uint32_t type = 0;
    size_t size = 0;
};

static inline bool is_wmma_moe_type(uint32_t t) {
    return t == GGML_IQ3_S || t == GGML_IQ4_XS || t == GGML_Q4_K || t == GGML_Q5_K;
}

struct PendingPromote {
    uint32_t il = 0;
    uint32_t eid = 0;
    uint32_t slot = 0;
    bool is_mtp = false;
};

struct OffloadJob {
    uint32_t il = 0;
    uint32_t n_eids = 0;
    const uint32_t* eids = nullptr;
    const uint32_t* eid_off = nullptr;
    const uint32_t* eid_cnt = nullptr;
    const uint32_t* toks = nullptr;
    const float* ws = nullptr;
    uint32_t gate_type = 0;
    uint32_t up_type = 0;
    uint32_t down_type = 0;
    size_t gate_bytes = 0;
    size_t up_bytes = 0;
    size_t down_bytes = 0;
    size_t total_bytes = 0;
    uint32_t hidden = 0;
    uint32_t ff = 0;
};

struct DeviceHc {
    float* norm_w = nullptr;
    DeviceTensor down_inject;
    DeviceTensor down;
    DeviceTensor inject;
    DeviceTensor up;
};

struct DeviceBlock {
    bool is_linear = true;
    bool has_ple = false;

    DeviceHc hc_attn;
    DeviceHc hc_ffn;

    // Linear (GDN)
    DeviceTensor attn_qkv_gate;
    float* ssm_conv1d = nullptr;
    float* ssm_dt_bias = nullptr;
    float* ssm_a = nullptr;
    DeviceTensor ssm_beta_alpha;
    float* ssm_norm = nullptr;
    DeviceTensor ssm_out;

    // Sparse (QSA)
    DeviceTensor attn_q;
    DeviceTensor attn_k;
    DeviceTensor attn_v;
    DeviceTensor attn_output;
    float* attn_q_norm = nullptr;
    float* attn_k_norm = nullptr;
    DeviceTensor idx_q_proj;
    DeviceTensor idx_k_proj;
    float* idx_q_norm = nullptr;
    float* idx_k_norm = nullptr;

    // PLE
    DeviceTensor ple_key;
    DeviceTensor ple_value;
    float* ple_norm_key = nullptr;
    float* ple_norm_query = nullptr;
    float* ple_norm_conv = nullptr;
    float* ple_conv1d = nullptr;

    // MoE non-expert weights on GPU
    DeviceTensor ffn_gate_inp;
    float* ffn_gate_inp_shexp = nullptr;
    DeviceTensor ffn_gate_shexp;
    DeviceTensor ffn_up_shexp;
    DeviceTensor ffn_down_shexp;

    // Per-expert byte sizes (for VRAM expert cache)
    size_t exp_gate_bytes = 0;
    size_t exp_up_bytes = 0;
    size_t exp_down_bytes = 0;
    size_t exp_total_bytes = 0;
};

struct LayerMoeCache {
    uint8_t* d_pool = nullptr;           // [n_slots * exp_total_bytes]
    uint32_t n_slots = 0;
    std::vector<int32_t> expert_to_slot; // [256] -> slot or -1
    std::vector<int32_t> slot_to_expert; // [n_slots] -> expert_id or -1
    std::vector<uint32_t> freq;          // [256] access counter
    uint32_t next_free_slot = 0;
};

struct Qwen4CudaEngine::Impl {
    const Qwen4Model& m;
    CudaEngineConfig ecfg;
    ThreadPool pool;

    cudaStream_t stream = nullptr;
    cudaEvent_t router_ev = nullptr;
    cudaEvent_t qsa_ev = nullptr;
    cudaEvent_t kv_ev = nullptr;
    cudaEvent_t qsa_copy_ev = nullptr;
    cudaEvent_t emb_ev = nullptr;
    bool emb_copy_pending = false;
    cudaEvent_t ple_ev = nullptr;
    bool ple_copy_pending = false;
    std::vector<cudaEvent_t> layer_prom_ev;
    std::vector<bool> layer_prom_pending;
    std::vector<PendingPromote> pending_promotes;

    std::vector<void*> all_d_allocs;
    std::vector<void*> all_h_pinned;

    // Global GPU weights (token_embd lives on CPU mmap; 286 MiB freed for hot MoE cache!)
    DeviceTensor d_output_weight;
    DeviceHc d_output_hc;
    std::vector<DeviceBlock> d_blocks;  // size = cfg.n_layers (40)
    bool use_router_f16 = true;
    bool use_q6_soa = true;
    bool use_kv_cache = true;
    bool adaptive_mtp = true;
    bool fuse_shexp_graph = true;
    void* d_cur_q8_1 = nullptr;         // [kMaxLogitsBatch * (8192/32) * 40B] = 40 KB

    // FR-Spec draft vocab shortlist for blk.40 (100% lossless, zero extra VRAM, CUDA-Graphable)
    static constexpr uint32_t kMaxShortlistExtra = 4096u;
    uint32_t mtp_shortlist_prefix = 49152u;
    uint32_t* d_shortlist_extra = nullptr;
    uint32_t* d_shortlist_n_extra = nullptr;
    uint32_t* h_shortlist_extra = nullptr;
    uint32_t* h_shortlist_n_extra = nullptr;
    std::vector<uint8_t> shortlist_seen;
    uint32_t shortlist_extra_cnt = 0;
    bool shortlist_dirty = false;

    // Hybrid Suffix/N-gram + MTP speculative drafting (100% lossless)
    bool use_suffix_draft = true;
    static constexpr uint32_t kNgramBuckets = 65536u;
    struct NgramSlot {
        uint32_t p0 = 0xFFFFFFFFu;
        uint32_t p1 = 0xFFFFFFFFu;
    };
    std::vector<NgramSlot> ngram4_tbl;
    std::vector<NgramSlot> ngram3_tbl;
    uint32_t ngram_indexed = 0;
    uint32_t suffix_3g_cooldown = 0;

    // GDN states on GPU
    std::vector<float*> d_gdn_conv;
    std::vector<float*> d_gdn_S;
    std::vector<uint32_t> lin_to_block;
    size_t gdn_conv_floats = 0;
    size_t gdn_S_floats = 0;

    // PLE state on GPU
    float* d_ple_conv = nullptr;
    size_t ple_conv_floats = 0;
    int32_t ple_prev[4] = {-1, -1, -1, -1};

    // 256K QSA Indexer pooled keys in VRAM (Q8_0: 136 B/pool -> 85 MiB at 256K!) + raw tail
    uint32_t n_sparse = 0;
    uint32_t max_pools = 0;
    size_t idx_pool_row_bytes = 0;
    std::vector<uint8_t*> d_idx_pool_q8;     // [n_sparse][max_pools * idx_pool_row_bytes]
    std::vector<float*> d_idx_raw_tail;      // [n_sparse][pool_sz * idx_dim]

    // 256K Q8_0 KV store in VRAM (when headroom allows) or Zero-Copy Mapped Pinned Host RAM (4096 tok/page on demand!)
    // GPU reads/writes directly over VRAM or PCIe 4.0 x8 at 13 GB/s with ZERO host syncs & ZERO CPU memcpy!
    static constexpr uint32_t kKvPageTokens = 4096;
    size_t kv_row_bytes = 0;                 // 512 / 32 * 34 = 544 bytes
    uint32_t max_sel_cap = 0;                // indexer_top_k + compress = 2052
    std::vector<std::vector<uint8_t*>> ram_k_host_pages; // [n_sparse][n_pages] host ptr (null when VRAM-backed)
    std::vector<std::vector<uint8_t*>> ram_v_host_pages;
    std::vector<std::vector<uint8_t*>> ram_k_dev_pages;  // [n_sparse][n_pages] GPU device ptr
    std::vector<std::vector<uint8_t*>> ram_v_dev_pages;
    std::vector<std::vector<uint8_t>> ram_k_is_vram;     // [n_sparse][n_pages] 1 when backed by VRAM
    bool use_vram_kv = false;
    size_t vram_kv_reserve_b = 0;
    std::vector<uint8_t**> d_ram_k_ptrs;                 // [n_sparse] device table [n_pages]
    std::vector<uint8_t**> d_ram_v_ptrs;

    void ensure_kv_pages_mapped(uint32_t sp, uint32_t max_tok_inclusive) {
        const uint32_t need_pg = max_tok_inclusive / kKvPageTokens;
        if (ram_k_dev_pages[sp][need_pg] != nullptr) return;
        const size_t page_bytes = size_t(kKvPageTokens) * kv_row_bytes;
        for (uint32_t pg = 0; pg <= need_pg; pg++) {
            if (ram_k_dev_pages[sp][pg] == nullptr) {
                if (use_vram_kv) {
                    size_t f_now = 0, t_now = 0;
                    CUDA_OK(cudaMemGetInfo(&f_now, &t_now));
                    if (f_now > vram_kv_reserve_b + 2u * page_bytes) {
                        auto* dk = static_cast<uint8_t*>(d_alloc(page_bytes));
                        auto* dv = static_cast<uint8_t*>(d_alloc(page_bytes));
                        ram_k_host_pages[sp][pg] = nullptr;
                        ram_v_host_pages[sp][pg] = nullptr;
                        ram_k_dev_pages[sp][pg] = dk;
                        ram_v_dev_pages[sp][pg] = dv;
                        ram_k_is_vram[sp][pg] = 1u;
                        continue;
                    }
                }
                void* hk = nullptr;
                void* hv = nullptr;
                void* dk = nullptr;
                void* dv = nullptr;
                CUDA_OK(cudaHostAlloc(&hk, page_bytes, cudaHostAllocMapped));
                CUDA_OK(cudaHostAlloc(&hv, page_bytes, cudaHostAllocMapped));
                CUDA_OK(cudaHostGetDevicePointer(&dk, hk, 0));
                CUDA_OK(cudaHostGetDevicePointer(&dv, hv, 0));
                ram_k_host_pages[sp][pg] = static_cast<uint8_t*>(hk);
                ram_v_host_pages[sp][pg] = static_cast<uint8_t*>(hv);
                ram_k_dev_pages[sp][pg] = static_cast<uint8_t*>(dk);
                ram_v_dev_pages[sp][pg] = static_cast<uint8_t*>(dv);
                ram_k_is_vram[sp][pg] = 0u;
                all_h_pinned.push_back(hk);
                all_h_pinned.push_back(hv);
            }
        }
        CUDA_OK(cudaMemcpy(d_ram_k_ptrs[sp], ram_k_dev_pages[sp].data(),
                           ram_k_dev_pages[sp].size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_ram_v_ptrs[sp], ram_v_dev_pages[sp].data(),
                           ram_v_dev_pages[sp].size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    }
    bool all_kv_pages_vram(uint32_t sp, uint32_t max_tok_inclusive) const {
        const uint32_t need_pg = max_tok_inclusive / kKvPageTokens;
        for (uint32_t pg = 0; pg <= need_pg; pg++) {
            if (!ram_k_is_vram[sp][pg]) return false;
        }
        return true;
    }
    void copy_kv_row_to_host(uint32_t sp, uint32_t tok_pos, uint8_t* dst_k, uint8_t* dst_v) const {
        const uint32_t pg = tok_pos / kKvPageTokens;
        const size_t off = size_t(tok_pos % kKvPageTokens) * kv_row_bytes;
        if (ram_k_is_vram[sp][pg]) {
            CUDA_OK(cudaMemcpy(dst_k, ram_k_dev_pages[sp][pg] + off, kv_row_bytes, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(dst_v, ram_v_dev_pages[sp][pg] + off, kv_row_bytes, cudaMemcpyDeviceToHost));
        } else {
            std::memcpy(dst_k, ram_k_host_pages[sp][pg] + off, kv_row_bytes);
            std::memcpy(dst_v, ram_v_host_pages[sp][pg] + off, kv_row_bytes);
        }
    }
    bool is_q4_kv = false;
    void launch_quantize_kv_to_paged(const float* d_k, const float* d_v,
                                     uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
                                     uint32_t start_pos, uint32_t kv_dim, uint32_t B,
                                     cudaStream_t s, const uint32_t* d_pos_ptr = nullptr) const {
        if (is_q4_kv) {
            cu::launch_quantize_q4_0_to_paged(d_k, d_v, d_k_pages, d_v_pages,
                                              start_pos, kv_dim, uint32_t(kv_row_bytes), B, s, d_pos_ptr);
        } else {
            cu::launch_quantize_q8_0_to_paged(d_k, d_v, d_k_pages, d_v_pages,
                                              start_pos, kv_dim, uint32_t(kv_row_bytes), B, s, d_pos_ptr);
        }
    }
    void launch_quantize_kv_direct_dp(const float* d_k, const float* d_v,
                                      uint8_t* d_k_direct, uint8_t* d_v_direct,
                                      const uint32_t* d_slot_ptr, uint32_t kv_dim, uint32_t B,
                                      cudaStream_t s) const {
        if (is_q4_kv) {
            cu::launch_quantize_q4_0_kv_direct_dp(d_k, d_v, d_k_direct, d_v_direct,
                                                  d_slot_ptr, kv_dim, uint32_t(kv_row_bytes), B, s);
        } else {
            cu::launch_quantize_q8_0_kv_direct_dp(d_k, d_v, d_k_direct, d_v_direct,
                                                  d_slot_ptr, kv_dim, uint32_t(kv_row_bytes), B, s);
        }
    }
    void launch_qsa_attn_kv(const float* d_q, const float* d_gate,
                            const void* d_k, const void* d_v, float* d_att, uint32_t n_sel,
                            uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                            cudaStream_t s) const {
        if (is_q4_kv) {
            cu::launch_qsa_attn_q4(d_q, d_gate, d_k, d_v, d_att, n_sel, n_heads, n_kv_heads, head_dim, s);
        } else {
            cu::launch_qsa_attn_q8(d_q, d_gate, d_k, d_v, d_att, n_sel, n_heads, n_kv_heads, head_dim, s);
        }
    }
    void launch_qsa_attn_kv_causal_batch(const float* d_q, const float* d_gate,
                                         const void* d_k, const void* d_v, float* d_att,
                                         uint32_t start_pos, uint32_t B,
                                         uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                         cudaStream_t s, const uint32_t* d_pos_ptr = nullptr) const {
        if (is_q4_kv) {
            cu::launch_qsa_attn_q4_causal_batch(d_q, d_gate, d_k, d_v, d_att, start_pos, B,
                                                n_heads, n_kv_heads, head_dim, s, d_pos_ptr);
        } else {
            cu::launch_qsa_attn_q8_causal_batch(d_q, d_gate, d_k, d_v, d_att, start_pos, B,
                                                n_heads, n_kv_heads, head_dim, s, d_pos_ptr);
        }
    }
    void launch_qsa_attn_kv_indexed(const float* d_q, const float* d_gate,
                                    const void* d_k, const void* d_v,
                                    const uint32_t* d_map, uint32_t map_stride,
                                    const uint32_t* d_nsel, float* d_att, uint32_t B,
                                    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                    cudaStream_t s) const {
        if (is_q4_kv) {
            cu::launch_qsa_attn_q4_indexed(d_q, d_gate, d_k, d_v, d_map, map_stride, d_nsel,
                                           d_att, B, n_heads, n_kv_heads, head_dim, s);
        } else {
            cu::launch_qsa_attn_q8_indexed(d_q, d_gate, d_k, d_v, d_map, map_stride, d_nsel,
                                           d_att, B, n_heads, n_kv_heads, head_dim, s);
        }
    }
    // Keep up to `gpu_kv_cap` (2056) slots directly in VRAM per sparse layer so
    // short sequences (< 2048) never even copy KV over PCIe!
    uint32_t gpu_kv_cap = 0;
    uint32_t kv_cache_n_pools = 0;
    bool kv_direct_mirrored = false;
    std::vector<uint8_t*> d_k_direct_q8;     // [n_sparse][gpu_kv_cap * kv_row_bytes]
    std::vector<uint8_t*> d_v_direct_q8;     // [n_sparse][gpu_kv_cap * kv_row_bytes]
    std::vector<uint32_t*> d_kv_cache_tags;  // [n_sparse][512] direct-mapped pool tags (2 KB/layer)

    // GPU Top-K filter buffers for 256K QSA sparse selection (sized for up to B=4 simultaneous tokens!)
    static constexpr uint32_t kMaxTopkTies = 4096;
    uint32_t max_kp_stride = 0;
    uint32_t* d_topk_counts = nullptr;       // [4 * 2] = {n_gt, n_tie} per token
    uint32_t* d_topk_gt = nullptr;           // [4 * max_kp_stride]
    uint32_t* d_topk_tie_idx = nullptr;      // [4 * kMaxTopkTies]
    float* d_topk_tie_val = nullptr;         // [4 * kMaxTopkTies]
    uint32_t* h_topk_counts = nullptr;
    uint32_t* h_topk_gt = nullptr;
    uint32_t* h_topk_tie_idx = nullptr;
    float* h_topk_tie_val = nullptr;

    // Shared active union KV staging buffers + GPU union-dedup buffers (ZERO host sync!)
    uint8_t* d_k_sel_q8 = nullptr;
    uint8_t* d_v_sel_q8 = nullptr;
    uint8_t* h_k_sel_q8 = nullptr;           // pinned (fallback only)
    uint8_t* h_v_sel_q8 = nullptr;           // pinned (fallback only)
    uint32_t* d_qsa_map = nullptr;           // [4 * max_sel_cap]
    uint32_t* d_qsa_nsel = nullptr;          // [4]
    uint32_t* h_qsa_map = nullptr;           // pinned [4 * max_sel_cap]
    uint32_t* h_qsa_nsel = nullptr;          // pinned [4]
    int32_t* d_pool_to_u = nullptr;          // [max_pools] initialized once to -1!
    uint32_t* d_union_pools = nullptr;       // [4 * max_kp_stride]
    uint32_t* d_u_info = nullptr;            // [4] = {u_pools, tail_base, tail_lo, n_tail}
    std::vector<int32_t> pool_to_u;          // [max_pools] O(U) deduplication map
    std::vector<uint32_t> union_pools;       // [4 * max_kp_stride]

    // Hot MoE expert cache in VRAM
    std::vector<LayerMoeCache> moe_cache;

    // Max batch size for chunked prefill (512 on 8 GB, 1024 on >= 15 GB) & MTP speculative verify (B <= 8)
    static constexpr uint32_t kMaxBatchCap = 1024;
    static constexpr uint32_t kMaxLogitsBatch = 8;
    static constexpr uint32_t kMaxSpecDepth = kMaxLogitsBatch - 1u;
    static constexpr uint32_t kSpecGraphSlots = kMaxSpecDepth;
    uint32_t max_batch = 512;
    uint32_t prefill_batch = 512;

    // GPU scratch buffers (sized for max_batch tokens)
    float* d_emb = nullptr;
    float* d_res_hc = nullptr;
    float* d_cur = nullptr;
    float* d_sub_out = nullptr;
    float* d_cpu_y = nullptr;
    float* d_hc_xn = nullptr;
    float* d_hc_lo = nullptr;
    float* d_hc_gate = nullptr;
    float* d_inject = nullptr;

    float* d_gdn_proj = nullptr;
    float* d_gdn_qkv = nullptr;
    float* d_gdn_ba = nullptr;
    float* d_gdn_att = nullptr;

    float* d_sp_qg = nullptr;
    float* d_sp_q = nullptr;
    float* d_sp_gate = nullptr;
    float* d_sp_k = nullptr;
    float* d_sp_v = nullptr;
    float* d_sp_att = nullptr;
    float* d_idx_q = nullptr;
    float* d_idx_k_raw = nullptr;
    float* d_idx_scores = nullptr;

    float* d_ple_emb = nullptr;
    float* d_ple_key = nullptr;
    float* d_ple_val = nullptr;

    float* d_router_logits = nullptr;
    uint32_t* d_top_idx = nullptr;
    float* d_top_w = nullptr;
    float* d_exp_g = nullptr;
    float* d_exp_u = nullptr;
    float* d_moe_act = nullptr;  // [kMaxBatch * kMaxActiveExperts * expert_ff]
    float* d_sh_out = nullptr;
    uint8_t* d_kv_q8_tmp = nullptr;  // [kMaxBatch * 2 * kv_row_bytes]
    uint8_t* h_kv_q8_tmp = nullptr;  // pinned [kMaxBatch * 2 * kv_row_bytes]
    float* d_logits = nullptr;       // [kMaxLogitsBatch * vocab]
    int32_t* d_argmax_id = nullptr;  // [kMaxLogitsBatch]
    float* d_argmax_margin = nullptr;
    float* h_argmax_margin = nullptr;
    float last_mtp_margin = 0.0f;
    float* d_topk64_vals = nullptr;  // [kMaxLogitsBatch * 64]
    int32_t* d_topk64_ids = nullptr; // [kMaxLogitsBatch * 64]
    float* h_topk64_vals = nullptr;  // pinned [kMaxLogitsBatch * 64]
    int32_t* h_topk64_ids = nullptr; // pinned [kMaxLogitsBatch * 64]
    uint32_t post_prefill_warm_steps = 0;

    // Grouped WMMA GPU MoE metadata (VRAM hits, B >= 16) - single coalesced H2D blob!
    uint8_t* d_wmma_meta = nullptr;
    uint8_t* h_wmma_meta = nullptr;
    size_t wmma_meta_cap = 0;
    std::vector<uint16_t> hit_slot_buf;

    // Triple-buffered PCIe heavy-cold-expert WMMA offload (prefill B >= 64)
    static constexpr uint32_t kOffloadBufs = 3;
    static constexpr uint32_t kOffloadExps = 4;
    static constexpr uint32_t kOffloadMaxTiles = 512u;
    bool prefill_offload_auto = true;
    uint32_t prefill_offload_min = 12;
    uint8_t* d_offload_buf[kOffloadBufs] = {};
    uint8_t* h_offload_buf[kOffloadBufs] = {};
    uint8_t* d_off_meta[kOffloadBufs] = {};
    uint8_t* h_off_meta[kOffloadBufs] = {};
    size_t off_meta_cap = 0;
    cudaEvent_t offload_copy_ev[kOffloadBufs] = {};
    cudaEvent_t offload_comp_ev[kOffloadBufs] = {};
    uint32_t offload_ring_idx_ = 0u;
    std::vector<uint32_t> offload_eids_buf;
    std::vector<uint32_t> offload_cnt_buf;
    std::vector<uint32_t> offload_off_buf;
    std::vector<uint32_t> offload_toks_buf;
    std::vector<float> offload_w_buf;
    std::vector<CpuMoeTask> cpu_light_tasks_buf;
    std::thread offload_worker_;
    std::mutex offload_mtx_;
    std::condition_variable offload_cv_;
    bool offload_stop_ = false;
    bool offload_busy_ = false;
    OffloadJob offload_job_{};
    std::exception_ptr offload_err_ = nullptr;

    // Batched GPU MoE hit metadata (device + pinned host)
    uint32_t* d_bt_task_tok = nullptr;     // [kMaxBatch * 8]
    size_t* d_bt_task_off = nullptr;       // [kMaxBatch * 8]
    uint32_t* d_bt_tok_nhits = nullptr;    // [kMaxBatch]
    uint32_t* d_bt_tok_tid = nullptr;      // [kMaxBatch * 8]
    size_t* d_bt_tok_off = nullptr;        // [kMaxBatch * 8]
    float* d_bt_tok_w = nullptr;           // [kMaxBatch * 8]
    uint32_t* h_bt_task_tok = nullptr;
    size_t* h_bt_task_off = nullptr;
    uint32_t* h_bt_tok_nhits = nullptr;
    uint32_t* h_bt_tok_tid = nullptr;
    size_t* h_bt_tok_off = nullptr;
    float* h_bt_tok_w = nullptr;

    // Pinned host buffers for zero-stall GPU<->CPU exchange
    float* h_emb = nullptr;
    float* h_cur = nullptr;
    float* h_cpu_y = nullptr;
    uint32_t* h_top_idx = nullptr;
    float* h_top_w = nullptr;
    float* h_sp_k = nullptr;
    float* h_sp_v = nullptr;
    float* h_idx_scores = nullptr;
    float* h_ple_emb = nullptr;
    int32_t* h_argmax_id = nullptr;
    uint32_t* d_step_pos = nullptr;
    uint32_t* h_step_pos = nullptr;
    uint32_t* d_mtp_meta = nullptr;  // [4]: {tok_id, rope_pos, kv_slot, kv_nsel}
    uint32_t* h_mtp_meta = nullptr;
    static constexpr uint32_t kPromoteRing = 16;
    uint8_t* h_promote_ring[kPromoteRing] = {};
    cudaEvent_t promote_ev[kPromoteRing] = {};
    uint32_t promote_ring_idx = 0;
    size_t h_promote_cap = 0;
    cudaStream_t copy_stream = nullptr;

    // CPU MoE activation scratch [8 * expert_ff] & reusable batch buffers (zero heap alloc/cycle!)
    std::vector<float> cpu_moe_act;
    std::vector<uint32_t> idx_sort_buf;
    std::vector<int32_t> sel_buf;
    std::vector<CpuMoeTask> cpu_tasks_buf;
    std::vector<int64_t> ple_all_rows_buf;

    // Optional Linux 2 MB HugePage backing for Engram and token embeddings
    void* ple_huge_ptr = nullptr;
    size_t ple_huge_bytes = 0;
    void* emb_huge_ptr = nullptr;
    size_t emb_huge_bytes = 0;

    // Tracking
    uint32_t pos = 0;
    std::vector<int32_t> token_history;
    EngineStats st;
    bool profile_enabled = false;
    double prof_engram_ms = 0, prof_qsa_ms = 0, prof_router_wait_ms = 0;
    double prof_cpu_moe_ms = 0, prof_promote_ms = 0, prof_head_ms = 0;
    uint64_t prof_tokens = 0;
    double last_spec_gpu_wait_ms = 0, last_spec_cpu_moe_ms = 0, last_spec_trunk_ms = 0, last_spec_qsa_ms = 0;
    double sp_draft_ms = 0, sp_verify_ms = 0, sp_gpu_ms = 0, sp_cpu_ms = 0, sp_qsa_ms = 0, sp_head_ms = 0, sp_rb_ms = 0;
    uint64_t sp_cycles = 0, sp_emitted = 0;
    uint64_t qsa_u_pools_sum = 0, qsa_u_pools_cnt = 0;
    uint64_t freq_decay_tick = 0;
    bool use_grouped_gpu_moe = false;

    void maybe_decay_freq(uint32_t n_toks) {
        // Gentle 0.75x EMA decay every 2048 tokens so hot coding-session experts adapt 4x faster!
        const uint64_t prev_bucket = freq_decay_tick >> 11;
        freq_decay_tick += n_toks;
        if ((freq_decay_tick >> 11) > prev_bucket) {
            for (auto& mc : moe_cache) {
                for (uint32_t& f : mc.freq) {
                    if (f > 1u) f = (f * 3u + 2u) >> 2;
                }
            }
            for (uint32_t& f : mtp_moe_cache.freq) {
                if (f > 1u) f = (f * 3u + 2u) >> 2;
            }
        }
    }

    // Native Qwen4 MTP (blk.40) speculative decoding state & GPU rollback snapshots
    bool mtp_ready = false;
    DeviceBlock d_mtp_block;
    LayerMoeCache mtp_moe_cache;             // 32-slot hot expert VRAM cache for blk.40!
    DeviceTensor d_mtp_eh_proj;
    float* d_mtp_enorm = nullptr;
    float* d_mtp_hnorm = nullptr;
    DeviceHc d_mtp_hc_head;
    static constexpr uint32_t kMtpKvCap = 2048;
    size_t mtp_kv_row_bytes = 0;             // blk.40 stays Q8_0 (544 B/row) for crisp drafts
    uint8_t* d_mtp_k_q8 = nullptr;           // [kMtpKvCap * mtp_kv_row_bytes]
    uint8_t* d_mtp_v_q8 = nullptr;           // [kMtpKvCap * mtp_kv_row_bytes]
    uint32_t mtp_kv_count = 0;
    float* d_last_h_trunk = nullptr;         // [kMaxLogitsBatch * hc_dim]
    float* d_mtp_eh_in = nullptr;            // [hc * 2 * hidden]
    float* d_mtp_h_cur = nullptr;            // [hc_dim]
    float* d_mtp_res_hc = nullptr;           // [hc_dim]

    // Single 63 MiB S_snap0 + compact (qkv, ba) replay buffers support MTP depth 1..7!
    std::vector<float*> d_gdn_S_snap0;       // [n_lin] state after t=0 (63 MiB total)
    std::vector<float*> d_gdn_qkv_save;      // [n_lin] saved t=1..6 qkv
    std::vector<float*> d_gdn_ba_save;       // [n_lin] saved t=1..6 ba
    std::vector<float*> d_gdn_conv_snaps;    // [n_lin] contiguous [kMaxSpecDepth * gdn_conv_floats]
    float* d_ple_conv_snap[kMaxSpecDepth] = {};
    std::vector<float*> d_idx_tail_snaps;    // [n_sparse] contiguous [kMaxSpecDepth * pool_sz * idx_dim]
    int32_t ple_prev_snap[kMaxSpecDepth][4] = {};

    // Hybrid CPU + PCIe miss split double-buffered staging pool (8 GB hybrid GPUs only)
    static constexpr uint32_t kPcieMissBufs = 2u;
    static constexpr uint32_t kPcieMissSlots = 4u;
    uint8_t* d_pcie_miss_pool[kPcieMissBufs] = {};
    uint8_t* h_pcie_miss_stage[kPcieMissBufs] = {};
    cudaEvent_t ev_pcie_miss[kPcieMissBufs] = {};
    cudaEvent_t ev_pcie_miss_done[kPcieMissBufs] = {};
    bool pcie_miss_pending[kPcieMissBufs] = {};
    bool pcie_miss_done_pending[kPcieMissBufs] = {};
    uint32_t pcie_miss_buf_idx = 0u;
    bool use_pcie_split = false;
    size_t max_pcie_exp_bytes = 0;

    // Full-VRAM zero-sync CUDA Graph mode (enabled automatically on >=20 GB GPUs when
    // all 256/256 experts are preloaded with slot == eid; F8_NO_FULL_VRAM_GRAPH disables).
    bool all_vram_trunk = false;
    bool all_vram_mtp = false;

    // Per-layer CUDA Graphs (100% of all 40 trunk layers + MTP + rollback graphed -> zero WDDM bubbles!)
    std::vector<cudaGraphExec_t> g1_gdn_pre;            // [40] (all linear layers, incl. Layer 1 PLE+GDN)
    std::vector<cudaGraphExec_t> g1_gdn_chained;        // [40] [H2D(d_cpu_y) + hc_combine_add(il-1) + gdn_pre(il)]
    std::vector<cudaGraphExec_t> g1_qsa_direct;         // [n_sparse] 0K-2K full sparse layer graph (B=1)
    std::vector<cudaGraphExec_t> g1_qsa_direct_chained; // [n_sparse] chained 0K-2K full sparse layer graph (B=1)
    std::vector<cudaGraphExec_t> g1_qsa_sparse;         // [n_sparse] 2K-256K full multi-stream sparse graph (B=1)
    std::vector<cudaGraphExec_t> g1_qsa_sparse_chained; // [n_sparse] chained 2K-256K full multi-stream sparse graph (B=1)
    std::vector<cudaGraphExec_t> g1_qsa_ffn_pre;        // [40] fallback for non-indexer tests
    std::vector<cudaGraphExec_t> g1_shexp;              // [40]
    std::vector<cudaGraphExec_t> g1_lin_allvram;        // [40] full-VRAM zero-sync linear layer (B=1)
    std::vector<cudaGraphExec_t> g1_qsa_direct_allvram; // [n_sparse] full-VRAM 0K-2K sparse layer (B=1)
    std::vector<cudaGraphExec_t> g1_qsa_sparse_allvram; // [n_sparse] full-VRAM 2K-256K sparse layer (B=1)
    std::vector<cudaGraphExec_t> g1_qsa_ffn_allvram;    // [40] full-VRAM sparse post-attn FFN (B=1)
    cudaGraphExec_t g1_head = nullptr;
    cudaGraphExec_t g1_head_chained = nullptr;
    std::vector<cudaGraphExec_t> g_spec_gdn_pre[kSpecGraphSlots];            // bi = B - 2 for B in 2..8
    std::vector<cudaGraphExec_t> g_spec_gdn_chained[kSpecGraphSlots];
    std::vector<cudaGraphExec_t> g_spec_qsa_direct[kSpecGraphSlots];
    std::vector<cudaGraphExec_t> g_spec_qsa_direct_chained[kSpecGraphSlots];
    std::vector<cudaGraphExec_t> g_spec_qsa_sparse[kSpecGraphSlots];
    std::vector<cudaGraphExec_t> g_spec_qsa_sparse_chained[kSpecGraphSlots];
    std::vector<cudaGraphExec_t> g_spec_qsa_hc[kSpecGraphSlots];
    std::vector<cudaGraphExec_t> g_spec_qsa_hc_chained[kSpecGraphSlots];
    std::vector<cudaGraphExec_t> g_spec_qsa_qkv[kSpecGraphSlots];
    std::vector<cudaGraphExec_t> g_spec_qsa_ffn_pre[kSpecGraphSlots];
    std::vector<cudaGraphExec_t> g_spec_shexp[kSpecGraphSlots];
    std::vector<cudaGraphExec_t> g_spec_lin_allvram[kSpecGraphSlots];
    std::vector<cudaGraphExec_t> g_spec_qsa_direct_allvram[kSpecGraphSlots];
    std::vector<cudaGraphExec_t> g_spec_qsa_sparse_allvram[kSpecGraphSlots];
    std::vector<cudaGraphExec_t> g_spec_qsa_ffn_allvram[kSpecGraphSlots];
    cudaGraphExec_t g_spec_head[kSpecGraphSlots] = {};
    cudaGraphExec_t g_spec_head_chained[kSpecGraphSlots] = {};
    cudaGraphExec_t g_spec_head_topk[kSpecGraphSlots] = {};
    cudaGraphExec_t g_spec_head_topk_chained[kSpecGraphSlots] = {};
    cudaGraphExec_t g_rollback[kSpecGraphSlots] = {};
    cudaGraphExec_t g_mtp_attn_qkv = nullptr;
    cudaGraphExec_t g_mtp_pre[2] = {nullptr, nullptr};
    cudaGraphExec_t g_mtp_full_pre[2] = {nullptr, nullptr};
    cudaGraphExec_t g_mtp_kv_push = nullptr;
    cudaGraphExec_t g_mtp_ffn_pre = nullptr;
    cudaGraphExec_t g_mtp_shexp = nullptr;
    cudaGraphExec_t g_mtp_head = nullptr;
    cudaGraphExec_t g_mtp_tail[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaGraphExec_t g_mtp_allvram[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    std::vector<cudaGraphExec_t> all_graphs;

    template <typename Fn>
    void launch_or_capture(cudaGraphExec_t& slot, Fn&& emit_ops) {
        if (slot) {
            CUDA_OK(cudaGraphLaunch(slot, stream));
            return;
        }
        // Synchronize both streams before first capture (safe for multi-stream fork-join graphs!)
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamSynchronize(copy_stream));
        cudaGraph_t gr = nullptr;
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        struct CaptureGuard {
            cudaStream_t st;
            bool active = true;
            ~CaptureGuard() {
                if (active) {
                    cudaGraph_t aborted = nullptr;
                    (void)cudaStreamEndCapture(st, &aborted);
                    if (aborted) (void)cudaGraphDestroy(aborted);
                }
            }
        } guard{stream, true};
        emit_ops();
        guard.active = false;
        CUDA_OK(cudaStreamEndCapture(stream, &gr));
        try {
            CUDA_OK(cudaGraphInstantiate(&slot, gr, 0));
        } catch (...) {
            if (gr) (void)cudaGraphDestroy(gr);
            throw;
        }
        CUDA_OK(cudaGraphDestroy(gr));
        all_graphs.push_back(slot);
        CUDA_OK(cudaGraphLaunch(slot, stream));
    }

    Impl(const Qwen4Model& model, const CudaEngineConfig& cfg_in);

    ~Impl();

    void* d_alloc(size_t bytes) {
        void* p = nullptr;
        CUDA_OK(cudaMalloc(&p, bytes));
        all_d_allocs.push_back(p);
        return p;
    }

    void* h_alloc_pinned(size_t bytes) {
        void* p = nullptr;
        CUDA_OK(cudaMallocHost(&p, bytes));
        all_h_pinned.push_back(p);
        return p;
    }

    DeviceTensor upload_qtensor(const QTensor& qt);

    DeviceTensor upload_router_f16(const QTensor& qt);

    DeviceTensor upload_qtensor_soa(const QTensor& qt, void*& d_repack_tmp, size_t& repack_cap);

    DeviceTensor upload_q6_k_soa(const QTensor& qt, void*& d_repack_tmp, size_t& repack_cap);

    void gemv_dt(const DeviceTensor& dt, const float* d_x, float* d_y,
                 uint32_t out_rows, uint32_t in_cols,
                 bool add_to_y = false, float scale = 1.0f) {
        if (dt.soa_qs) {
            cu::launch_gemm_q8_0_soa(dt.soa_qs, dt.soa_scales, d_x, d_y,
                                     out_rows, in_cols, 1u, stream, add_to_y, scale);
        } else if (dt.soa_ql) {
            cu::launch_gemm_q6_k_soa(dt.soa_ql, dt.soa_qh, dt.soa_q6_sc, dt.soa_q6_d,
                                     d_x, d_y, out_rows, in_cols, 1u, stream, add_to_y, scale);
        } else {
            cu::launch_gemv_q(dt.type, dt.ptr, d_x, d_y, out_rows, in_cols,
                              stream, add_to_y, scale);
        }
    }

    void gemm_dt(const DeviceTensor& dt, const float* d_X, float* d_Y,
                 uint32_t out_rows, uint32_t in_cols, uint32_t B,
                 bool add_to_y = false, float scale = 1.0f) {
        if (dt.soa_qs) {
            cu::launch_gemm_q8_0_soa(dt.soa_qs, dt.soa_scales, d_X, d_Y,
                                     out_rows, in_cols, B, stream, add_to_y, scale);
        } else if (dt.soa_ql) {
            cu::launch_gemm_q6_k_soa(dt.soa_ql, dt.soa_qh, dt.soa_q6_sc, dt.soa_q6_d,
                                     d_X, d_Y, out_rows, in_cols, B, stream, add_to_y, scale);
        } else {
            cu::launch_gemm_q(dt.type, dt.ptr, d_X, d_Y, out_rows, in_cols, B,
                              stream, add_to_y, scale);
        }
    }

    void gemm_dt_preq(const DeviceTensor& dt, const void* d_X_q8_1, const float* d_X,
                      float* d_Y, uint32_t out_rows, uint32_t in_cols, uint32_t B,
                      bool add_to_y = false, float scale = 1.0f) {
        if (dt.soa_qs && B <= kMaxLogitsBatch && in_cols <= 8192u) {
            cu::launch_gemm_q8_0_soa_preq(dt.soa_qs, dt.soa_scales, d_X_q8_1, d_Y,
                                          out_rows, in_cols, B, stream, add_to_y, scale);
        } else {
            gemm_dt(dt, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
        }
    }

    void emit_shexp_ops(const DeviceBlock& db, uint32_t B);

    // Zero-sync Full-VRAM FFN block (requires slot == eid for all 256 experts on layer `il`).
    void emit_allvram_ffn_ops(uint32_t il, uint32_t B, bool save_last_h);

    void note_shortlist_token(int32_t tok_id);

    void reset_shortlist_extras();

    void rebuild_shortlist_from_history();

    void sync_shortlist_to_gpu();

    static uint32_t ngram_hash(const int32_t* p, uint32_t len) {
        uint64_t h = 0x9E3779B97F4A7C15ull ^ uint64_t(len);
        for (uint32_t i = 0; i < len; i++) {
            uint64_t x = uint64_t(uint32_t(p[i])) + 0x9E3779B97F4A7C15ull;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
            x ^= (x >> 31);
            h ^= x + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        }
        return uint32_t(h & (kNgramBuckets - 1u));
    }

    void ngram_reset();

    void ngram_sync_history();

    uint32_t try_suffix_draft(int32_t cur_tok, uint32_t max_depth,
                              int32_t d[8], bool& from_3g);

    const uint8_t* ple_data_ptr() const {
        return ple_huge_ptr ? static_cast<const uint8_t*>(ple_huge_ptr)
                            : static_cast<const uint8_t*>(m.per_layer_token_embd.data);
    }
    const uint8_t* emb_data_ptr() const {
        return emb_huge_ptr ? static_cast<const uint8_t*>(emb_huge_ptr)
                            : static_cast<const uint8_t*>(m.token_embd.data);
    }

    void dequant_tok_to_h_emb(int32_t tok_id);

    void dequant_toks_to_h_emb(const int32_t* toks, uint32_t B);

    void gather_ple_single(int32_t token_id);

    void gather_ple_batch(const int32_t* toks, uint32_t B, bool save_spec_snaps);

    void reset_kv_cache_tags();

    void pack_experts_to_pinned(uint8_t* dst_base, const uint32_t* eids, uint32_t n_exps,
                                const Qwen4BlockWeights& b, const DeviceBlock& db);

    void defer_promote_expert(uint32_t il, uint32_t eid, uint32_t slot, bool is_mtp);

    void flush_pending_promotes();

    void offload_worker_loop();

    float* upload_f32(const std::vector<float>& v);

    DeviceHc upload_hc(const Qwen4HcWeights& hc, void*& d_repack_tmp, size_t& repack_cap);

    void upload_expert_to_slot(uint32_t il, uint32_t expert_id, uint32_t slot, bool async_copy);

    void init_all();

    void reset_state();

    // One-time bulk copy of direct GPU KV (0..pos-1) into Zero-Copy Mapped 256K RAM when sequence
    // crosses gpu_kv_cap (~2056 tokens). Eliminates ALL per-token D2H syncs on short ctx!
    void mirror_direct_kv_to_ram();

    void restore_direct_kv_from_ram(uint32_t n_toks);

    void run_hc_mix(const DeviceHc& hc, const float* d_streams, float* d_mixed, float* d_inj);

    void run_hc_mix_batch(const DeviceHc& hc, const float* d_streams, float* d_mixed,
                          float* d_inj, uint32_t B);

    int32_t step_token(int32_t token_id, bool compute_logits, float* logits_out);

    // Batched forward pass for B tokens (1 <= B <= max_batch).
    // Used by BOTH chunked prefill (B=512 or 1024) and MTP speculative verify (B<=8)!
    // If compute_all_logits is true (requires B <= kMaxLogitsBatch), computes logits &
    // argmax for all B tokens into argmax_out[0..B-1] (and optional last_logits_out for all B).
    // Otherwise if compute_last_logits is true, computes logits only for token B-1.
    int32_t step_batch(const int32_t* toks, uint32_t B, bool compute_all_logits,
                       bool compute_last_logits, int32_t* argmax_out = nullptr,
                       float* logits_out = nullptr, bool save_spec_snaps = false,
                       bool want_topk64 = false);

    void rollback_to_snap(uint32_t snap_idx, uint32_t target_pos);

    // Native Qwen4 MTP single draft step (blk.40):
    //   takes (tok_id, d_h_in[8192]) at rope_pos, writes its own sliding Q8_0 KV at kv_slot,
    //   optionally saves output residual to d_h_out[8192], and returns greedy drafted token id.
    int32_t step_mtp_token(int32_t tok_id, const float* d_h_in, int32_t rope_pos,
                           uint32_t kv_slot, uint32_t kv_n_sel,
                           float* d_h_out, bool compute_logits);

    uint32_t draft_mtp_tokens(int32_t token_id, uint32_t start_pos, uint32_t max_emit,
                              int32_t d[8]);

    std::vector<int32_t> step_speculative_greedy(int32_t token_id, uint32_t max_emit);

    std::vector<int32_t> step_speculative_sampled(
        int32_t token_id, uint32_t max_emit,
        const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const float*)>& verify_fn);

    std::vector<int32_t> step_speculative_topk(
        int32_t token_id, uint32_t max_emit,
        const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const int32_t*, const float*, uint32_t)>& verify_topk_fn);

    // Softly rescale MoE frequencies into [0..6] after large prefill so decode experts
    // can swiftly replace stale system-prompt/JSON experts (47% -> 65%+ hit rate!).
    void rescale_moe_freq_after_prefill();
};

}  // namespace f8
