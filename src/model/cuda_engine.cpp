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

namespace {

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

}  // namespace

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

    // Grouped WMMA GPU MoE metadata (VRAM hits, B >= 16)
    size_t* d_wmma_slot_off = nullptr;
    size_t* h_wmma_slot_off = nullptr;
    cu::MoeWmmaTile* d_wmma_tiles = nullptr;
    cu::MoeWmmaTile* h_wmma_tiles = nullptr;
    uint32_t* d_wmma_toks = nullptr;
    uint32_t* h_wmma_toks = nullptr;
    float* d_wmma_w = nullptr;
    float* h_wmma_w = nullptr;
    std::vector<uint16_t> hit_slot_buf;

    // Double-buffered PCIe heavy-cold-expert WMMA offload (prefill B >= 64)
    static constexpr uint32_t kOffloadExps = 2;
    bool prefill_offload_auto = true;
    uint32_t prefill_offload_min = 12;
    uint8_t* d_offload_buf[2] = {nullptr, nullptr};
    uint8_t* h_offload_buf[2] = {nullptr, nullptr};
    size_t* d_off_slot_off[2] = {nullptr, nullptr};
    size_t* h_off_slot_off[2] = {nullptr, nullptr};
    cu::MoeWmmaTile* d_off_tiles[2] = {nullptr, nullptr};
    cu::MoeWmmaTile* h_off_tiles[2] = {nullptr, nullptr};
    uint32_t* d_off_toks[2] = {nullptr, nullptr};
    uint32_t* h_off_toks[2] = {nullptr, nullptr};
    float* d_off_w[2] = {nullptr, nullptr};
    float* h_off_w[2] = {nullptr, nullptr};
    cudaEvent_t offload_copy_ev[2] = {nullptr, nullptr};
    cudaEvent_t offload_comp_ev[2] = {nullptr, nullptr};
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
    static constexpr uint32_t kPromoteRing = 8;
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

    // Hybrid CPU + PCIe miss split staging pool (8 GB hybrid GPUs only, Basalt rule)
    static constexpr uint32_t kPcieMissSlots = 6u;
    uint8_t* d_pcie_miss_pool = nullptr;
    uint8_t* h_pcie_miss_stage = nullptr;
    cudaEvent_t ev_pcie_miss = nullptr;
    cudaEvent_t ev_pcie_miss_done = nullptr;
    bool pcie_miss_pending = false;
    bool pcie_miss_done_pending = false;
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
        emit_ops();
        CUDA_OK(cudaStreamEndCapture(stream, &gr));
        CUDA_OK(cudaGraphInstantiate(&slot, gr, 0));
        CUDA_OK(cudaGraphDestroy(gr));
        all_graphs.push_back(slot);
        CUDA_OK(cudaGraphLaunch(slot, stream));
    }

    Impl(const Qwen4Model& model, const CudaEngineConfig& cfg_in)
        : m(model), ecfg(cfg_in), pool(cfg_in.cpu_threads) {
        CUDA_OK(cudaStreamCreate(&stream));
        CUDA_OK(cudaStreamCreate(&copy_stream));
        CUDA_OK(cudaEventCreateWithFlags(&router_ev, cudaEventDisableTiming));
        CUDA_OK(cudaEventCreateWithFlags(&qsa_ev, cudaEventDisableTiming));
        CUDA_OK(cudaEventCreateWithFlags(&kv_ev, cudaEventDisableTiming));
        CUDA_OK(cudaEventCreateWithFlags(&qsa_copy_ev, cudaEventDisableTiming));
        CUDA_OK(cudaEventCreateWithFlags(&emb_ev, cudaEventDisableTiming));
        CUDA_OK(cudaEventCreateWithFlags(&ple_ev, cudaEventDisableTiming));
        for (uint32_t i = 0; i < kPromoteRing; i++) {
            CUDA_OK(cudaEventCreateWithFlags(&promote_ev[i], cudaEventDisableTiming));
        }
        init_all();
    }

    ~Impl() {
        if (offload_worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(offload_mtx_);
                offload_stop_ = true;
            }
            offload_cv_.notify_one();
            offload_worker_.join();
        }
        if (stream) cudaStreamSynchronize(stream);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        for (int bi = 0; bi < 2; bi++) {
            if (offload_copy_ev[bi]) cudaEventDestroy(offload_copy_ev[bi]);
            if (offload_comp_ev[bi]) cudaEventDestroy(offload_comp_ev[bi]);
        }
        for (cudaEvent_t ev : layer_prom_ev) {
            if (ev) cudaEventDestroy(ev);
        }
        for (uint32_t i = 0; i < kPromoteRing; i++) {
            if (promote_ev[i]) cudaEventDestroy(promote_ev[i]);
        }
        for (cudaGraphExec_t g : all_graphs) {
            if (g) cudaGraphExecDestroy(g);
        }
        if (router_ev) cudaEventDestroy(router_ev);
        if (qsa_ev) cudaEventDestroy(qsa_ev);
        if (kv_ev) cudaEventDestroy(kv_ev);
        if (qsa_copy_ev) cudaEventDestroy(qsa_copy_ev);
        if (emb_ev) cudaEventDestroy(emb_ev);
        if (ple_ev) cudaEventDestroy(ple_ev);
        if (ev_pcie_miss) cudaEventDestroy(ev_pcie_miss);
        if (ev_pcie_miss_done) cudaEventDestroy(ev_pcie_miss_done);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (stream) cudaStreamDestroy(stream);
        for (void* p : all_d_allocs) cudaFree(p);
        for (void* p : all_h_pinned) cudaFreeHost(p);
#ifndef _WIN32
        if (ple_huge_ptr && ple_huge_bytes > 0) munmap(ple_huge_ptr, ple_huge_bytes);
        if (emb_huge_ptr && emb_huge_bytes > 0) munmap(emb_huge_ptr, emb_huge_bytes);
#endif
    }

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

    DeviceTensor upload_qtensor(const QTensor& qt) {
        DeviceTensor dt;
        if (!qt.valid()) return dt;
        dt.ptr = d_alloc(qt.size);
        dt.type = qt.type;
        dt.size = qt.size;
        CUDA_OK(cudaMemcpy(dt.ptr, qt.data, qt.size, cudaMemcpyHostToDevice));
        return dt;
    }

    DeviceTensor upload_router_f16(const QTensor& qt) {
        if (use_router_f16 && qt.valid() && qt.type == GGML_F32 && (qt.size % 4u) == 0u) {
            const size_t n = size_t(qt.size) / 4u;
            const auto* src = static_cast<const float*>(qt.data);
            std::vector<uint16_t> tmp(n);
            for (size_t i = 0; i < n; i++) tmp[i] = fp32_to_fp16(src[i]);
            DeviceTensor dt;
            dt.size = n * sizeof(uint16_t);
            dt.type = GGML_F16;
            dt.ptr = d_alloc(dt.size);
            CUDA_OK(cudaMemcpy(dt.ptr, tmp.data(), dt.size, cudaMemcpyHostToDevice));
            return dt;
        }
        return upload_qtensor(qt);
    }

    DeviceTensor upload_qtensor_soa(const QTensor& qt, void*& d_repack_tmp, size_t& repack_cap) {
        if (qt.valid() && qt.type == GGML_Q8_0 && qt.dims.size() >= 2 && (qt.dims[0] & 31u) == 0u) {
            const uint32_t in_cols = uint32_t(qt.dims[0]);
            const size_t rb = row_nbytes(GGML_Q8_0, in_cols);
            if (rb > 0u && (qt.size % rb) == 0u) {
                const uint32_t out_rows = uint32_t(qt.size / rb);
                if (qt.size > repack_cap) {
                    if (d_repack_tmp) {
                        CUDA_OK(cudaFree(d_repack_tmp));
                        d_repack_tmp = nullptr;
                    }
                    CUDA_OK(cudaMalloc(&d_repack_tmp, qt.size));
                    repack_cap = size_t(qt.size);
                }
                DeviceTensor dt;
                dt.soa_qs = static_cast<int8_t*>(d_alloc(size_t(out_rows) * in_cols));
                dt.soa_scales = static_cast<uint16_t*>(d_alloc(size_t(out_rows) * (in_cols >> 5) * sizeof(uint16_t)));
                CUDA_OK(cudaMemcpyAsync(d_repack_tmp, qt.data, qt.size, cudaMemcpyHostToDevice, stream));
                cu::launch_repack_q8_0_soa(d_repack_tmp, dt.soa_qs, dt.soa_scales, out_rows, in_cols, stream);
                CUDA_OK(cudaStreamSynchronize(stream));
                dt.ptr = dt.soa_qs;
                dt.type = GGML_Q8_0;
                dt.size = size_t(qt.size);
                return dt;
            }
        }
        return upload_qtensor(qt);
    }

    DeviceTensor upload_q6_k_soa(const QTensor& qt, void*& d_repack_tmp, size_t& repack_cap) {
        if (use_q6_soa && qt.valid() && qt.type == GGML_Q6_K &&
            qt.dims.size() >= 2 && (qt.dims[0] & 255u) == 0u) {
            const uint32_t in_cols = uint32_t(qt.dims[0]);
            const size_t rb = row_nbytes(GGML_Q6_K, in_cols);
            if (rb > 0u && (qt.size % rb) == 0u) {
                const uint32_t out_rows = uint32_t(qt.size / rb);
                const uint32_t nb = in_cols >> 8;
                const uint32_t chunk_rows = 4096u;
                const size_t max_chunk_bytes = size_t(std::min(chunk_rows, out_rows)) * rb;
                if (max_chunk_bytes > repack_cap) {
                    if (d_repack_tmp) {
                        CUDA_OK(cudaFree(d_repack_tmp));
                        d_repack_tmp = nullptr;
                    }
                    CUDA_OK(cudaMalloc(&d_repack_tmp, max_chunk_bytes));
                    repack_cap = max_chunk_bytes;
                }
                DeviceTensor dt;
                dt.soa_ql    = static_cast<uint8_t*>(d_alloc(size_t(out_rows) * (in_cols / 2u)));
                dt.soa_qh    = static_cast<uint8_t*>(d_alloc(size_t(out_rows) * (in_cols / 4u)));
                dt.soa_q6_sc = static_cast<int8_t*>(d_alloc(size_t(out_rows) * (in_cols / 16u)));
                dt.soa_q6_d  = static_cast<uint16_t*>(d_alloc(size_t(out_rows) * nb * sizeof(uint16_t)));
                const auto* src_base = static_cast<const uint8_t*>(qt.data);
                for (uint32_t r0 = 0; r0 < out_rows; r0 += chunk_rows) {
                    const uint32_t cur_rows = std::min(chunk_rows, out_rows - r0);
                    const size_t cur_bytes = size_t(cur_rows) * rb;
                    CUDA_OK(cudaMemcpyAsync(d_repack_tmp, src_base + size_t(r0) * rb,
                                            cur_bytes, cudaMemcpyHostToDevice, stream));
                    cu::launch_repack_q6_k_soa_chunk(d_repack_tmp, dt.soa_ql, dt.soa_qh,
                                                     dt.soa_q6_sc, dt.soa_q6_d,
                                                     r0, cur_rows, in_cols, stream);
                    CUDA_OK(cudaStreamSynchronize(stream));
                }
                dt.ptr = dt.soa_ql;
                dt.type = GGML_Q6_K;
                dt.size = size_t(qt.size);
                return dt;
            }
        }
        return upload_qtensor(qt);
    }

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

    void emit_shexp_ops(const DeviceBlock& db, uint32_t B) {
        const auto& cfg = m.cfg;
        const uint32_t hidden = cfg.hidden;
        CUDA_OK(cudaMemsetAsync(d_sub_out, 0, size_t(B) * hidden * sizeof(float), stream));
        // Always quantize d_cur -> d_cur_q8_1 for B <= 4 so downstream GPU MoE reuses it!
        const bool preq = (B <= kMaxLogitsBatch) && (hidden <= 8192u) && ((hidden & 31u) == 0u);
        if (preq) {
            cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
            gemm_dt_preq(db.ffn_gate_shexp, d_cur_q8_1, d_cur, d_exp_g, cfg.moe.shared_ff, hidden, B);
            gemm_dt_preq(db.ffn_up_shexp, d_cur_q8_1, d_cur, d_exp_u, cfg.moe.shared_ff, hidden, B);
        } else {
            gemm_dt(db.ffn_gate_shexp, d_cur, d_exp_g, cfg.moe.shared_ff, hidden, B);
            gemm_dt(db.ffn_up_shexp, d_cur, d_exp_u, cfg.moe.shared_ff, hidden, B);
        }
        cu::launch_silu_mul(d_exp_g, d_exp_u, B * cfg.moe.shared_ff, stream);
        gemm_dt(db.ffn_down_shexp, d_exp_g, d_sh_out, hidden, cfg.moe.shared_ff, B);
        if (B == 1u) {
            cu::launch_shared_gate_add(db.ffn_gate_inp_shexp, d_cur, d_sh_out, d_sub_out, hidden, stream);
        } else {
            cu::launch_shared_gate_add_batch(db.ffn_gate_inp_shexp, d_cur, d_sh_out, d_sub_out, hidden, B, stream);
        }
    }

    // Zero-sync Full-VRAM FFN block (requires slot == eid for all 256 experts on layer `il`).
    void emit_allvram_ffn_ops(uint32_t il, uint32_t B, bool save_last_h) {
        const auto& cfg = m.cfg;
        const auto& b = m.blocks[il];
        const auto& db = d_blocks[il];
        const auto& mc = moe_cache[il];
        const uint32_t hidden = cfg.hidden;
        const uint32_t hc_cnt = cfg.hc.count;
        const uint32_t hc_dim = cfg.hc_dim();
        const void* d_x_preq = (B <= kMaxLogitsBatch && hidden <= 8192u && (hidden & 31u) == 0u)
            ? d_cur_q8_1 : nullptr;
        run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
        if (B == 1u) {
            gemv_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden);
            cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                 cfg.moe.n_experts, cfg.moe.n_active,
                                 cfg.moe.norm_topk, stream);
        } else {
            gemm_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden, B);
            cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                       cfg.moe.n_experts, cfg.moe.n_active,
                                       cfg.moe.norm_topk, B, stream);
        }
        emit_shexp_ops(db, B);
        cu::launch_moe_gpu_hits_grouped_dp(
            mc.d_pool, d_top_idx, d_top_w,
            B, cfg.moe.n_active, db.exp_total_bytes,
            b.ffn_gate_exps.type, db.exp_gate_bytes,
            b.ffn_up_exps.type, db.exp_up_bytes,
            b.ffn_down_exps.type,
            d_cur, d_moe_act, d_sub_out,
            hidden, cfg.moe.expert_ff, stream, d_x_preq);
        if (B == 1u) {
            cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
        } else {
            cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
        }
        if (save_last_h) {
            CUDA_OK(cudaMemcpyAsync(d_last_h_trunk, d_res_hc,
                                    size_t(B) * hc_dim * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
        }
    }

    void note_shortlist_token(int32_t tok_id) {
        if (mtp_shortlist_prefix == 0u || mtp_shortlist_prefix >= m.cfg.vocab) return;
        if (tok_id < 0) return;
        const uint32_t u = uint32_t(tok_id);
        if (u < mtp_shortlist_prefix || u >= m.cfg.vocab) return;
        if (shortlist_seen[u] || shortlist_extra_cnt >= kMaxShortlistExtra) return;
        shortlist_seen[u] = 1u;
        h_shortlist_extra[shortlist_extra_cnt++] = u;
        shortlist_dirty = true;
    }

    void reset_shortlist_extras() {
        for (uint32_t i = 0; i < shortlist_extra_cnt; i++) {
            shortlist_seen[h_shortlist_extra[i]] = 0u;
        }
        shortlist_extra_cnt = 0u;
        if (m.tokenizer.eos_id >= 0) note_shortlist_token(m.tokenizer.eos_id);
        for (uint32_t tid = 248044u; tid <= 248075u && tid < m.cfg.vocab; tid++) {
            note_shortlist_token(int32_t(tid));
        }
        shortlist_dirty = true;
    }

    void rebuild_shortlist_from_history() {
        reset_shortlist_extras();
        for (int32_t tok : token_history) note_shortlist_token(tok);
    }

    void sync_shortlist_to_gpu() {
        if (!shortlist_dirty) return;
        *h_shortlist_n_extra = shortlist_extra_cnt;
        if (shortlist_extra_cnt > 0u) {
            CUDA_OK(cudaMemcpyAsync(d_shortlist_extra, h_shortlist_extra,
                                    size_t(shortlist_extra_cnt) * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, stream));
        }
        CUDA_OK(cudaMemcpyAsync(d_shortlist_n_extra, h_shortlist_n_extra,
                                sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        shortlist_dirty = false;
    }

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

    void ngram_reset() {
        std::fill(ngram4_tbl.begin(), ngram4_tbl.end(), NgramSlot{});
        std::fill(ngram3_tbl.begin(), ngram3_tbl.end(), NgramSlot{});
        ngram_indexed = 0u;
        suffix_3g_cooldown = 0u;
    }

    void ngram_sync_history() {
        const uint32_t n = uint32_t(token_history.size());
        if (n < ngram_indexed) ngram_indexed = n;
        const int32_t* th = token_history.data();
        while (ngram_indexed < n) {
            const uint32_t p = ngram_indexed;
            if (p >= 3u) {
                NgramSlot& s = ngram3_tbl[ngram_hash(&th[p - 3u], 3u)];
                if (s.p0 != p) s = {p, s.p0};
            }
            if (p >= 4u) {
                NgramSlot& s = ngram4_tbl[ngram_hash(&th[p - 4u], 4u)];
                if (s.p0 != p) s = {p, s.p0};
            }
            ngram_indexed++;
        }
    }

    uint32_t try_suffix_draft(int32_t cur_tok, uint32_t max_depth,
                              int32_t d[8], bool& from_3g) {
        ngram_sync_history();
        const uint32_t n = uint32_t(token_history.size());
        if (n < 4u || max_depth < 2u) return 0u;
        const int32_t* th = token_history.data();

        // Try 4-gram match first (highest precision)
        const int32_t q4[4] = {th[n - 3u], th[n - 2u], th[n - 1u], cur_tok};
        const NgramSlot s4 = ngram4_tbl[ngram_hash(q4, 4u)];
        const uint32_t cands4[2] = {s4.p0, s4.p1};
        for (uint32_t p : cands4) {
            if (p != 0xFFFFFFFFu && p >= 4u && p + 2u <= n &&
                th[p - 4u] == q4[0] && th[p - 3u] == q4[1] &&
                th[p - 2u] == q4[2] && th[p - 1u] == q4[3]) {
                const uint32_t depth = std::min<uint32_t>(max_depth, n - p);
                d[0] = cur_tok;
                for (uint32_t s = 0; s < depth; s++) d[1u + s] = th[p + s];
                from_3g = false;
                return depth;
            }
        }

        // Fall back to 3-gram match when not in cooldown
        if (suffix_3g_cooldown == 0u) {
            const int32_t q3[3] = {th[n - 2u], th[n - 1u], cur_tok};
            const NgramSlot s3 = ngram3_tbl[ngram_hash(q3, 3u)];
            const uint32_t cands3[2] = {s3.p0, s3.p1};
            for (uint32_t p : cands3) {
                if (p != 0xFFFFFFFFu && p >= 3u && p + 2u <= n &&
                    th[p - 3u] == q3[0] && th[p - 2u] == q3[1] && th[p - 1u] == q3[2]) {
                    const uint32_t depth = std::min<uint32_t>(std::min<uint32_t>(max_depth, 3u), n - p);
                    d[0] = cur_tok;
                    for (uint32_t s = 0; s < depth; s++) d[1u + s] = th[p + s];
                    from_3g = true;
                    return depth;
                }
            }
        }
        return 0u;
    }

    const uint8_t* ple_data_ptr() const {
        return ple_huge_ptr ? static_cast<const uint8_t*>(ple_huge_ptr)
                            : static_cast<const uint8_t*>(m.per_layer_token_embd.data);
    }
    const uint8_t* emb_data_ptr() const {
        return emb_huge_ptr ? static_cast<const uint8_t*>(emb_huge_ptr)
                            : static_cast<const uint8_t*>(m.token_embd.data);
    }

    void dequant_tok_to_h_emb(int32_t tok_id) {
        if (emb_copy_pending) {
            CUDA_OK(cudaEventSynchronize(emb_ev));
            emb_copy_pending = false;
        }
        const uint32_t hidden = m.cfg.hidden;
        const size_t emb_rb = row_nbytes(m.token_embd.type, hidden);
        dequant_row(m.token_embd.type,
                    emb_data_ptr() + size_t(tok_id) * emb_rb,
                    h_emb, hidden);
    }

    void dequant_toks_to_h_emb(const int32_t* toks, uint32_t B) {
        if (emb_copy_pending) {
            CUDA_OK(cudaEventSynchronize(emb_ev));
            emb_copy_pending = false;
        }
        const uint32_t hidden = m.cfg.hidden;
        const size_t emb_rb = row_nbytes(m.token_embd.type, hidden);
        const auto* base = emb_data_ptr();
        if (B <= kMaxLogitsBatch) {
            for (uint32_t t = 0; t < B; t++) {
                dequant_row(m.token_embd.type, base + size_t(toks[t]) * emb_rb,
                            h_emb + size_t(t) * hidden, hidden);
            }
        } else {
            pool.parallel_range(B, [&](uint32_t b0, uint32_t b1) {
                for (uint32_t t = b0; t < b1; t++) {
                    dequant_row(m.token_embd.type, base + size_t(toks[t]) * emb_rb,
                                h_emb + size_t(t) * hidden, hidden);
                }
            });
        }
    }

    void gather_ple_single(int32_t token_id) {
        if (ple_copy_pending) {
            CUDA_OK(cudaEventSynchronize(ple_ev));
            ple_copy_pending = false;
        }
        const auto& cfg = m.cfg;
        const uint32_t n_heads = cfg.ple.n_heads();
        const uint32_t hd = cfg.ple.head_dim;
        int64_t rows[32];
        ple_hash_rows(cfg.ple, token_id, ple_prev, rows);
        const size_t ple_rb = row_nbytes(m.per_layer_token_embd.type, hd);
        const auto* ple_base = ple_data_ptr();
        pool.parallel_range(n_heads, [&](uint32_t b0, uint32_t b1) {
            for (uint32_t h = b0; h < b1; h++) {
                dequant_row(m.per_layer_token_embd.type,
                            ple_base + size_t(rows[h]) * ple_rb,
                            h_ple_emb + size_t(h) * hd, hd);
            }
        });
    }

    void gather_ple_batch(const int32_t* toks, uint32_t B, bool save_spec_snaps) {
        if (ple_copy_pending) {
            CUDA_OK(cudaEventSynchronize(ple_ev));
            ple_copy_pending = false;
        }
        const auto& cfg = m.cfg;
        const uint32_t n_heads = cfg.ple.n_heads();
        const uint32_t hd = cfg.ple.head_dim;
        const uint32_t hidden = cfg.hidden;
        int64_t* all_rows = ple_all_rows_buf.data();
        for (uint32_t t = 0; t < B; t++) {
            ple_hash_rows(cfg.ple, toks[t], ple_prev, all_rows + size_t(t) * n_heads);
            if (save_spec_snaps && t + 1 < B && t < kMaxSpecDepth) {
                for (int k = 0; k < 4; k++) ple_prev_snap[t][k] = ple_prev[k];
            }
        }
        const size_t ple_rb = row_nbytes(m.per_layer_token_embd.type, hd);
        const auto* ple_base = ple_data_ptr();
        pool.parallel_range(B * n_heads, [&](uint32_t b0, uint32_t b1) {
            for (uint32_t idx = b0; idx < b1; idx++) {
                const uint32_t t = idx / n_heads;
                const uint32_t h = idx % n_heads;
                dequant_row(m.per_layer_token_embd.type,
                            ple_base + size_t(all_rows[idx]) * ple_rb,
                            h_ple_emb + size_t(t) * hidden + size_t(h) * hd, hd);
            }
        });
    }

    void reset_kv_cache_tags() {
        for (uint32_t sp = 0; sp < n_sparse; sp++) {
            if (d_kv_cache_tags[sp]) {
                CUDA_OK(cudaMemsetAsync(d_kv_cache_tags[sp], 0xFF,
                                        512u * sizeof(uint32_t), stream));
            }
        }
    }

    void defer_promote_expert(uint32_t il, uint32_t eid, uint32_t slot, bool is_mtp) {
        auto& mc = is_mtp ? mtp_moe_cache : moe_cache[il];
        int32_t old_exp = mc.slot_to_expert[slot];
        if (old_exp >= 0) mc.expert_to_slot[old_exp] = -1;
        mc.slot_to_expert[slot] = int32_t(eid);
        mc.expert_to_slot[eid] = int32_t(slot);
        pending_promotes.push_back({il, eid, slot, is_mtp});
    }

    void flush_pending_promotes() {
        if (pending_promotes.empty()) return;
        const uint32_t n_layers = m.cfg.n_layers;
        for (const auto& p : pending_promotes) {
            const uint32_t blk_idx = p.is_mtp ? n_layers : p.il;
            const auto& b = m.blocks[blk_idx];
            const auto& db = p.is_mtp ? d_mtp_block : d_blocks[p.il];
            const auto& mc = p.is_mtp ? mtp_moe_cache : moe_cache[p.il];
            uint8_t* dst = mc.d_pool + size_t(p.slot) * db.exp_total_bytes;

            const uint8_t* src_g = static_cast<const uint8_t*>(b.ffn_gate_exps.data) + size_t(p.eid) * db.exp_gate_bytes;
            const uint8_t* src_u = static_cast<const uint8_t*>(b.ffn_up_exps.data) + size_t(p.eid) * db.exp_up_bytes;
            const uint8_t* src_d = static_cast<const uint8_t*>(b.ffn_down_exps.data) + size_t(p.eid) * db.exp_down_bytes;

            if (db.exp_total_bytes <= h_promote_cap) {
                const uint32_t ridx = promote_ring_idx++ % kPromoteRing;
                CUDA_OK(cudaEventSynchronize(promote_ev[ridx]));
                uint8_t* buf = h_promote_ring[ridx];
                std::memcpy(buf, src_g, db.exp_gate_bytes);
                std::memcpy(buf + db.exp_gate_bytes, src_u, db.exp_up_bytes);
                std::memcpy(buf + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes);
                CUDA_OK(cudaMemcpyAsync(dst, buf, db.exp_total_bytes, cudaMemcpyHostToDevice, copy_stream));
                CUDA_OK(cudaEventRecord(promote_ev[ridx], copy_stream));
            } else {
                CUDA_OK(cudaMemcpy(dst, src_g, db.exp_gate_bytes, cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes, src_u, db.exp_up_bytes, cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes, cudaMemcpyHostToDevice));
            }
            CUDA_OK(cudaEventRecord(layer_prom_ev[blk_idx], copy_stream));
            layer_prom_pending[blk_idx] = true;
        }
        (void)cudaStreamQuery(copy_stream);
        pending_promotes.clear();
    }

    void offload_worker_loop() {
        for (;;) {
            OffloadJob job;
            {
                std::unique_lock<std::mutex> lk(offload_mtx_);
                offload_cv_.wait(lk, [&] { return offload_stop_ || offload_busy_; });
                if (offload_stop_) return;
                job = offload_job_;
            }
            std::exception_ptr err = nullptr;
            try {
                const auto& b = m.blocks[job.il];
                const auto* g_base = static_cast<const uint8_t*>(b.ffn_gate_exps.data);
                const auto* u_base = static_cast<const uint8_t*>(b.ffn_up_exps.data);
                const auto* d_base = static_cast<const uint8_t*>(b.ffn_down_exps.data);

                for (uint32_t c0 = 0, chunk_idx = 0; c0 < job.n_eids; c0 += kOffloadExps, chunk_idx++) {
                    const uint32_t bi = chunk_idx & 1u;
                    const uint32_t n_ce = std::min<uint32_t>(kOffloadExps, job.n_eids - c0);
                    CUDA_OK(cudaEventSynchronize(offload_comp_ev[bi]));

                    uint32_t n_tk = 0;
                    uint32_t n_tiles = 0;
                    for (uint32_t s = 0; s < n_ce; s++) {
                        const uint32_t gi = c0 + s;
                        const uint32_t eid = job.eids[gi];
                        const uint32_t off = job.eid_off[gi];
                        const uint32_t cnt = job.eid_cnt[gi];
                        uint8_t* dst = h_offload_buf[bi] + size_t(s) * job.total_bytes;
                        std::memcpy(dst, g_base + size_t(eid) * job.gate_bytes, job.gate_bytes);
                        std::memcpy(dst + job.gate_bytes, u_base + size_t(eid) * job.up_bytes, job.up_bytes);
                        std::memcpy(dst + job.gate_bytes + job.up_bytes, d_base + size_t(eid) * job.down_bytes, job.down_bytes);

                        h_off_slot_off[bi][s] = size_t(s) * job.total_bytes;
                        const uint32_t tk_start = n_tk;
                        for (uint32_t j = 0; j < cnt; j++) {
                            h_off_toks[bi][n_tk] = job.toks[off + j];
                            h_off_w[bi][n_tk] = job.ws[off + j];
                            n_tk++;
                        }
                        for (uint32_t j = 0; j < cnt; j += cu::kMoeWmmaTileM) {
                            h_off_tiles[bi][n_tiles++] = cu::MoeWmmaTile{
                                s, tk_start + j, std::min<uint32_t>(cu::kMoeWmmaTileM, cnt - j)};
                        }
                    }

                    CUDA_OK(cudaMemcpyAsync(d_offload_buf[bi], h_offload_buf[bi],
                                            size_t(n_ce) * job.total_bytes,
                                            cudaMemcpyHostToDevice, copy_stream));
                    CUDA_OK(cudaMemcpyAsync(d_off_slot_off[bi], h_off_slot_off[bi],
                                            size_t(n_ce) * sizeof(size_t),
                                            cudaMemcpyHostToDevice, copy_stream));
                    CUDA_OK(cudaMemcpyAsync(d_off_tiles[bi], h_off_tiles[bi],
                                            size_t(n_tiles) * sizeof(cu::MoeWmmaTile),
                                            cudaMemcpyHostToDevice, copy_stream));
                    CUDA_OK(cudaMemcpyAsync(d_off_toks[bi], h_off_toks[bi],
                                            size_t(n_tk) * sizeof(uint32_t),
                                            cudaMemcpyHostToDevice, copy_stream));
                    CUDA_OK(cudaMemcpyAsync(d_off_w[bi], h_off_w[bi],
                                            size_t(n_tk) * sizeof(float),
                                            cudaMemcpyHostToDevice, copy_stream));
                    CUDA_OK(cudaEventRecord(offload_copy_ev[bi], copy_stream));
                    (void)cudaStreamQuery(copy_stream);

                    CUDA_OK(cudaStreamWaitEvent(stream, offload_copy_ev[bi], 0));
                    cu::launch_moe_gpu_wmma_grouped(
                        d_offload_buf[bi], d_off_slot_off[bi],
                        d_off_tiles[bi], n_tiles,
                        d_off_toks[bi], d_off_w[bi],
                        job.gate_type, job.gate_bytes,
                        job.up_type, job.up_bytes,
                        job.down_type,
                        d_cur, d_moe_act, d_sub_out,
                        job.hidden, job.ff, stream);
                    CUDA_OK(cudaEventRecord(offload_comp_ev[bi], stream));
                    (void)cudaStreamQuery(stream);
                }
            } catch (...) {
                err = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(offload_mtx_);
                offload_err_ = err;
                offload_busy_ = false;
            }
            offload_cv_.notify_one();
        }
    }

    float* upload_f32(const std::vector<float>& v) {
        if (v.empty()) return nullptr;
        auto* p = static_cast<float*>(d_alloc(v.size() * sizeof(float)));
        CUDA_OK(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
        return p;
    }

    DeviceHc upload_hc(const Qwen4HcWeights& hc, void*& d_repack_tmp, size_t& repack_cap) {
        DeviceHc d;
        d.norm_w = upload_f32(hc.norm_w);
        d.down_inject = upload_qtensor_soa(hc.down_inject, d_repack_tmp, repack_cap);
        d.down = upload_qtensor_soa(hc.down, d_repack_tmp, repack_cap);
        d.inject = upload_qtensor_soa(hc.inject, d_repack_tmp, repack_cap);
        d.up = upload_qtensor_soa(hc.up, d_repack_tmp, repack_cap);
        return d;
    }

    void upload_expert_to_slot(uint32_t il, uint32_t expert_id, uint32_t slot, bool async_copy) {
        const auto& b = m.blocks[il];
        const auto& db = d_blocks[il];
        auto& mc = moe_cache[il];
        uint8_t* dst = mc.d_pool + size_t(slot) * db.exp_total_bytes;

        const uint8_t* src_g = static_cast<const uint8_t*>(b.ffn_gate_exps.data) + size_t(expert_id) * db.exp_gate_bytes;
        const uint8_t* src_u = static_cast<const uint8_t*>(b.ffn_up_exps.data) + size_t(expert_id) * db.exp_up_bytes;
        const uint8_t* src_d = static_cast<const uint8_t*>(b.ffn_down_exps.data) + size_t(expert_id) * db.exp_down_bytes;

        if (async_copy && db.exp_total_bytes <= h_promote_cap) {
            const uint32_t ridx = promote_ring_idx++ % kPromoteRing;
            CUDA_OK(cudaEventSynchronize(promote_ev[ridx]));
            uint8_t* buf = h_promote_ring[ridx];
            std::memcpy(buf, src_g, db.exp_gate_bytes);
            std::memcpy(buf + db.exp_gate_bytes, src_u, db.exp_up_bytes);
            std::memcpy(buf + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes);
            CUDA_OK(cudaMemcpyAsync(dst, buf, db.exp_total_bytes, cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaEventRecord(promote_ev[ridx], stream));
        } else {
            CUDA_OK(cudaMemcpy(dst, src_g, db.exp_gate_bytes, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes, src_u, db.exp_up_bytes, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes, cudaMemcpyHostToDevice));
        }

        int32_t old_exp = mc.slot_to_expert[slot];
        if (old_exp >= 0) mc.expert_to_slot[old_exp] = -1;
        mc.slot_to_expert[slot] = int32_t(expert_id);
        mc.expert_to_slot[expert_id] = int32_t(slot);
    }

    void init_all() {
        cu::prealloc_cuda_scratch();

        const ModelConfig& cfg = m.cfg;
        const uint32_t hidden = cfg.hidden;
        const uint32_t hc = cfg.hc.count;
        const uint32_t hc_dim = cfg.hc_dim();
        const uint32_t lr = cfg.hc.low_rank;
        const uint32_t conv_dim = cfg.conv_dim();
        const uint32_t value_dim = cfg.value_dim();
        const uint32_t H_v = cfg.linear.n_v_heads;
        const uint32_t K_lin = cfg.linear.head_dim;
        const uint32_t H_q = cfg.sparse.n_heads;
        const uint32_t H_kv = cfg.sparse.n_kv_heads;
        const uint32_t D_sp = cfg.sparse.head_dim;
        const uint32_t kv_dim = H_kv * D_sp;
        const uint32_t idx_dim = cfg.sparse.indexer_head_dim;
        const uint32_t idx_h = cfg.sparse.indexer_heads;
        const uint32_t pool_sz = cfg.sparse.indexer_compress;

        use_router_f16 = (std::getenv("F8_ROUTER_F32") == nullptr);
        use_q6_soa = (std::getenv("F8_NO_Q6_SOA") == nullptr);
        use_kv_cache = (std::getenv("F8_NO_KV_CACHE") == nullptr);
        fuse_shexp_graph = (std::getenv("F8_SPLIT_SHEXP") == nullptr);
        if (const char* ea = std::getenv("F8_ADAPTIVE_MTP")) {
            adaptive_mtp = (std::atoi(ea) != 0);
        }
        if (const char* esd = std::getenv("F8_SUFFIX_DRAFT")) {
            use_suffix_draft = (std::atoi(esd) != 0);
        }
        if (const char* esl = std::getenv("F8_MTP_SHORTLIST")) {
            int v = std::atoi(esl);
            if (v <= 0) {
                mtp_shortlist_prefix = 0u;
            } else {
                const uint32_t uv = uint32_t(v);
                mtp_shortlist_prefix = std::min<uint32_t>(cfg.vocab, std::max<uint32_t>(1024u, uv));
            }
        } else {
            mtp_shortlist_prefix = (cfg.vocab > 49152u + kMaxShortlistExtra) ? 49152u : 0u;
        }
        if (const char* eom = std::getenv("F8_PREFILL_OFFLOAD_MIN")) {
            int v = std::atoi(eom);
            prefill_offload_auto = false;
            prefill_offload_min = (v <= 0) ? 0u : uint32_t(v);
        }

        // Temporary GPU staging buffer for SoA Q8_0 / Q6_K repacking (freed BEFORE MoE budget!)
        struct RepackTmp {
            void* ptr = nullptr;
            size_t cap = 0;
            void free_now() {
                if (ptr) {
                    cudaFree(ptr);
                    ptr = nullptr;
                    cap = 0;
                }
            }
            ~RepackTmp() { free_now(); }
        } repack_tmp;

        // 1. Upload global non-expert weights to VRAM (token_embd stays in CPU mmap!)
        d_output_weight = upload_q6_k_soa(m.output_weight, repack_tmp.ptr, repack_tmp.cap);
        d_output_hc = upload_hc(m.output_hc, repack_tmp.ptr, repack_tmp.cap);

        d_blocks.resize(cfg.n_layers);
        layer_prom_ev.assign(size_t(cfg.n_layers) + 1u, nullptr);
        layer_prom_pending.assign(size_t(cfg.n_layers) + 1u, false);
        for (uint32_t i = 0; i <= cfg.n_layers; i++) {
            CUDA_OK(cudaEventCreateWithFlags(&layer_prom_ev[i], cudaEventDisableTiming));
        }
        g1_gdn_pre.assign(cfg.n_layers, nullptr);
        g1_gdn_chained.assign(cfg.n_layers, nullptr);
        g1_qsa_ffn_pre.assign(cfg.n_layers, nullptr);
        g1_shexp.assign(cfg.n_layers, nullptr);
        g1_lin_allvram.assign(cfg.n_layers, nullptr);
        g1_qsa_ffn_allvram.assign(cfg.n_layers, nullptr);
        for (uint32_t bi = 0; bi < kSpecGraphSlots; bi++) {
            g_spec_gdn_pre[bi].assign(cfg.n_layers, nullptr);
            g_spec_gdn_chained[bi].assign(cfg.n_layers, nullptr);
            g_spec_qsa_ffn_pre[bi].assign(cfg.n_layers, nullptr);
            g_spec_shexp[bi].assign(cfg.n_layers, nullptr);
            g_spec_lin_allvram[bi].assign(cfg.n_layers, nullptr);
            g_spec_qsa_ffn_allvram[bi].assign(cfg.n_layers, nullptr);
        }
        lin_to_block.clear();
        uint32_t n_lin = 0;
        n_sparse = 0;
        size_t max_exp_bytes = 0;
        for (uint32_t il = 0; il < cfg.n_layers; il++) {
            const auto& b = m.blocks[il];
            auto& db = d_blocks[il];
            db.is_linear = b.is_linear;
            db.has_ple = b.has_ple;
            db.hc_attn = upload_hc(b.hc_attn, repack_tmp.ptr, repack_tmp.cap);
            db.hc_ffn = upload_hc(b.hc_ffn, repack_tmp.ptr, repack_tmp.cap);

            if (b.is_linear) {
                db.attn_qkv_gate = upload_qtensor_soa(b.attn_qkv_gate, repack_tmp.ptr, repack_tmp.cap);
                db.ssm_conv1d = upload_f32(b.ssm_conv1d);
                db.ssm_dt_bias = upload_f32(b.ssm_dt_bias);
                db.ssm_a = upload_f32(b.ssm_a);
                db.ssm_beta_alpha = upload_qtensor_soa(b.ssm_beta_alpha, repack_tmp.ptr, repack_tmp.cap);
                db.ssm_norm = upload_f32(b.ssm_norm);
                db.ssm_out = upload_qtensor_soa(b.ssm_out, repack_tmp.ptr, repack_tmp.cap);
                lin_to_block.push_back(il);
                n_lin++;
            } else {
                db.attn_q = upload_qtensor_soa(b.attn_q, repack_tmp.ptr, repack_tmp.cap);
                db.attn_k = upload_qtensor_soa(b.attn_k, repack_tmp.ptr, repack_tmp.cap);
                db.attn_v = upload_qtensor_soa(b.attn_v, repack_tmp.ptr, repack_tmp.cap);
                db.attn_output = upload_qtensor_soa(b.attn_output, repack_tmp.ptr, repack_tmp.cap);
                db.attn_q_norm = upload_f32(b.attn_q_norm);
                db.attn_k_norm = upload_f32(b.attn_k_norm);
                db.idx_q_proj = upload_qtensor_soa(b.idx_q_proj, repack_tmp.ptr, repack_tmp.cap);
                db.idx_k_proj = upload_qtensor_soa(b.idx_k_proj, repack_tmp.ptr, repack_tmp.cap);
                db.idx_q_norm = upload_f32(b.idx_q_norm);
                db.idx_k_norm = upload_f32(b.idx_k_norm);
                n_sparse++;
            }

            if (b.has_ple) {
                db.ple_key = upload_qtensor_soa(b.ple_key, repack_tmp.ptr, repack_tmp.cap);
                db.ple_value = upload_qtensor_soa(b.ple_value, repack_tmp.ptr, repack_tmp.cap);
                db.ple_norm_key = upload_f32(b.ple_norm_key);
                db.ple_norm_query = upload_f32(b.ple_norm_query);
                db.ple_norm_conv = upload_f32(b.ple_norm_conv);
                db.ple_conv1d = upload_f32(b.ple_conv1d);
            }

            db.ffn_gate_inp = upload_router_f16(b.ffn_gate_inp);
            db.ffn_gate_inp_shexp = upload_f32(b.ffn_gate_inp_shexp);
            db.ffn_gate_shexp = upload_qtensor_soa(b.ffn_gate_shexp, repack_tmp.ptr, repack_tmp.cap);
            db.ffn_up_shexp = upload_qtensor_soa(b.ffn_up_shexp, repack_tmp.ptr, repack_tmp.cap);
            db.ffn_down_shexp = upload_qtensor_soa(b.ffn_down_shexp, repack_tmp.ptr, repack_tmp.cap);

            db.exp_gate_bytes = row_nbytes(b.ffn_gate_exps.type, hidden) * cfg.moe.expert_ff;
            db.exp_up_bytes = row_nbytes(b.ffn_up_exps.type, hidden) * cfg.moe.expert_ff;
            db.exp_down_bytes = row_nbytes(b.ffn_down_exps.type, cfg.moe.expert_ff) * hidden;
            db.exp_total_bytes = db.exp_gate_bytes + db.exp_up_bytes + db.exp_down_bytes;
            max_exp_bytes = std::max(max_exp_bytes, db.exp_total_bytes);
        }

        // 2. Allocate GDN + PLE states in VRAM
        gdn_conv_floats = size_t(cfg.linear.conv_kernel - 1) * conv_dim;
        gdn_S_floats = size_t(H_v) * K_lin * K_lin;
        d_gdn_conv.resize(n_lin);
        d_gdn_S.resize(n_lin);
        for (uint32_t i = 0; i < n_lin; i++) {
            d_gdn_conv[i] = static_cast<float*>(d_alloc(gdn_conv_floats * sizeof(float)));
            d_gdn_S[i] = static_cast<float*>(d_alloc(gdn_S_floats * sizeof(float)));
        }
        if (cfg.ple.present) {
            ple_conv_floats = size_t(cfg.ple.conv_kernel - 1) * cfg.ple.ngram_size * hc_dim;
            d_ple_conv = static_cast<float*>(d_alloc(ple_conv_floats * sizeof(float)));
        }

        // 3. Allocate 256K QSA Indexer pooled keys (Q8_0 in VRAM) + 256K Q8_0/Q4_0 KV in VRAM or mapped RAM
        is_q4_kv = (ecfg.kv_type == KvQuantType::Q4_0);
        max_pools = ecfg.max_ctx / pool_sz + 1;
        idx_pool_row_bytes = row_nbytes(GGML_Q8_0, idx_dim);  // 136 B/pool
        kv_row_bytes = row_nbytes(is_q4_kv ? GGML_Q4_0 : GGML_Q8_0, kv_dim);  // 288 B (Q4_0) or 544 B (Q8_0)
        mtp_kv_row_bytes = row_nbytes(GGML_Q8_0, kv_dim);     // 544 B (Q8_0)
        max_sel_cap = cfg.sparse.indexer_top_k + pool_sz + 4;
        gpu_kv_cap = std::min<uint32_t>(ecfg.max_ctx, max_sel_cap);
        kv_cache_n_pools = (use_kv_cache && gpu_kv_cap >= 512u * pool_sz) ? 512u : 0u;

        d_idx_pool_q8.resize(n_sparse);
        d_idx_raw_tail.resize(n_sparse);
        g1_qsa_direct.assign(n_sparse, nullptr);
        g1_qsa_direct_chained.assign(n_sparse, nullptr);
        g1_qsa_sparse.assign(n_sparse, nullptr);
        g1_qsa_sparse_chained.assign(n_sparse, nullptr);
        g1_qsa_direct_allvram.assign(n_sparse, nullptr);
        g1_qsa_sparse_allvram.assign(n_sparse, nullptr);
        for (uint32_t bi = 0; bi < kSpecGraphSlots; bi++) {
            g_spec_qsa_direct[bi].assign(n_sparse, nullptr);
            g_spec_qsa_direct_chained[bi].assign(n_sparse, nullptr);
            g_spec_qsa_sparse[bi].assign(n_sparse, nullptr);
            g_spec_qsa_sparse_chained[bi].assign(n_sparse, nullptr);
            g_spec_qsa_direct_allvram[bi].assign(n_sparse, nullptr);
            g_spec_qsa_sparse_allvram[bi].assign(n_sparse, nullptr);
            g_spec_qsa_hc[bi].assign(n_sparse, nullptr);
            g_spec_qsa_hc_chained[bi].assign(n_sparse, nullptr);
            g_spec_qsa_qkv[bi].assign(n_sparse, nullptr);
        }
        const uint32_t n_pages = (ecfg.max_ctx + kKvPageTokens - 1) / kKvPageTokens;
        ram_k_host_pages.resize(n_sparse);
        ram_v_host_pages.resize(n_sparse);
        ram_k_dev_pages.resize(n_sparse);
        ram_v_dev_pages.resize(n_sparse);
        ram_k_is_vram.resize(n_sparse);
        d_ram_k_ptrs.resize(n_sparse);
        d_ram_v_ptrs.resize(n_sparse);
        d_k_direct_q8.resize(n_sparse);
        d_v_direct_q8.resize(n_sparse);
        d_kv_cache_tags.resize(n_sparse);
        for (uint32_t i = 0; i < n_sparse; i++) {
            d_idx_pool_q8[i] = static_cast<uint8_t*>(d_alloc(size_t(max_pools) * idx_pool_row_bytes));
            d_idx_raw_tail[i] = static_cast<float*>(d_alloc(size_t(pool_sz) * idx_dim * sizeof(float)));
            ram_k_host_pages[i].assign(n_pages, nullptr);
            ram_v_host_pages[i].assign(n_pages, nullptr);
            ram_k_dev_pages[i].assign(n_pages, nullptr);
            ram_v_dev_pages[i].assign(n_pages, nullptr);
            ram_k_is_vram[i].assign(n_pages, 0u);
            d_ram_k_ptrs[i] = static_cast<uint8_t**>(d_alloc(size_t(n_pages) * sizeof(uint8_t*)));
            d_ram_v_ptrs[i] = static_cast<uint8_t**>(d_alloc(size_t(n_pages) * sizeof(uint8_t*)));
            d_k_direct_q8[i] = static_cast<uint8_t*>(d_alloc(size_t(gpu_kv_cap) * kv_row_bytes));
            d_v_direct_q8[i] = static_cast<uint8_t*>(d_alloc(size_t(gpu_kv_cap) * kv_row_bytes));
            d_kv_cache_tags[i] = static_cast<uint32_t*>(d_alloc(512u * sizeof(uint32_t)));
        }

        max_kp_stride = cfg.sparse.indexer_top_k / pool_sz + 4;
        const size_t qsa_map_cap = size_t(kMaxLogitsBatch) * max_sel_cap;
        const size_t union_sel_cap = std::max<size_t>(
            qsa_map_cap,
            size_t(kMaxLogitsBatch) * max_kp_stride * pool_sz + pool_sz + kMaxLogitsBatch);
        d_k_sel_q8 = static_cast<uint8_t*>(d_alloc(union_sel_cap * kv_row_bytes));
        d_v_sel_q8 = static_cast<uint8_t*>(d_alloc(union_sel_cap * kv_row_bytes));
        h_k_sel_q8 = static_cast<uint8_t*>(h_alloc_pinned(size_t(max_sel_cap) * kv_row_bytes));
        h_v_sel_q8 = static_cast<uint8_t*>(h_alloc_pinned(size_t(max_sel_cap) * kv_row_bytes));
        d_qsa_map = static_cast<uint32_t*>(d_alloc(qsa_map_cap * sizeof(uint32_t)));
        d_qsa_nsel = static_cast<uint32_t*>(d_alloc(size_t(kMaxLogitsBatch) * sizeof(uint32_t)));
        h_qsa_map = static_cast<uint32_t*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * sizeof(uint32_t)));
        h_qsa_nsel = static_cast<uint32_t*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * sizeof(uint32_t)));
        pool_to_u.assign(max_pools, -1);

        union_pools.resize(size_t(kMaxLogitsBatch) * max_kp_stride);
        d_pool_to_u = static_cast<int32_t*>(d_alloc(size_t(max_pools) * sizeof(int32_t)));
        CUDA_OK(cudaMemset(d_pool_to_u, 0xFF, size_t(max_pools) * sizeof(int32_t)));  // all -1!
        d_union_pools = static_cast<uint32_t*>(d_alloc(size_t(kMaxLogitsBatch) * max_kp_stride * sizeof(uint32_t)));
        d_u_info = static_cast<uint32_t*>(d_alloc(4 * sizeof(uint32_t)));
        d_topk_counts = static_cast<uint32_t*>(d_alloc(size_t(kMaxLogitsBatch) * 2 * sizeof(uint32_t)));
        d_topk_gt = static_cast<uint32_t*>(d_alloc(size_t(kMaxLogitsBatch) * max_kp_stride * sizeof(uint32_t)));
        d_topk_tie_idx = static_cast<uint32_t*>(d_alloc(size_t(kMaxLogitsBatch) * kMaxTopkTies * sizeof(uint32_t)));
        d_topk_tie_val = static_cast<float*>(d_alloc(size_t(kMaxLogitsBatch) * kMaxTopkTies * sizeof(float)));
        h_topk_counts = static_cast<uint32_t*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * 2 * sizeof(uint32_t)));
        h_topk_gt = static_cast<uint32_t*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * max_kp_stride * sizeof(uint32_t)));
        h_topk_tie_idx = static_cast<uint32_t*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * kMaxTopkTies * sizeof(uint32_t)));
        h_topk_tie_val = static_cast<float*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * kMaxTopkTies * sizeof(float)));

        // Select dynamic max_batch before Section 4 scratch allocation (1024 on >= 15 GB GPUs, 512 on 8 GB).
        {
            size_t f_init = 0, t_init = 0;
            CUDA_OK(cudaMemGetInfo(&f_init, &t_init));
            max_batch = (t_init >= (15ull << 30)) ? kMaxBatchCap : 512u;
            if (const char* epb = std::getenv("F8_PREFILL_BATCH")) {
                int v = std::atoi(epb);
                if (v >= 16) {
                    const uint32_t uv = std::min<uint32_t>(kMaxBatchCap, uint32_t(v));
                    if (uv <= 512u) {
                        max_batch = 512u;
                    } else if (t_init >= (15ull << 30)) {
                        max_batch = uv;
                    } else {
                        max_batch = 512u;
                    }
                }
            }
            prefill_batch = max_batch;
            if (max_batch > 512u) {
                printf("[flash8] Prefill batch size: %u\n", max_batch);
                fflush(stdout);
            }
        }

        // 4. Allocate GPU & pinned host scratch buffers (sized for max_batch,
        //    with formally disjoint phase aliasing across Embed/PLE/HC/GDN/QSA/FFN!)
        auto df = [&](size_t n) { return static_cast<float*>(d_alloc(n * sizeof(float))); };
        const size_t MB = max_batch;
        ple_all_rows_buf.resize(MB * 32u);
        const uint32_t max_ff = std::max(cfg.moe.expert_ff, cfg.moe.shared_ff);
        d_res_hc = df(MB * hc_dim);
        d_cur = df(MB * hidden);
        d_sub_out = df(MB * hidden);
        d_cpu_y = df(MB * hidden);
        d_hc_lo = df(MB * (lr + hc));
        d_inject = df(MB * hc);

        // Two primary per-phase scratch arenas (strictly disjoint across Embed/PLE/HC/GDN/QSA/FFN):
        const size_t gdn_proj_cap = std::max<size_t>(
            conv_dim + value_dim,
            std::max<size_t>(size_t(H_q) * 3 * D_sp,
                             size_t(hc_dim) + std::max<size_t>(hidden, size_t(max_ff) + cfg.moe.n_experts)));
        const size_t gdn_qkv_cap = std::max<size_t>(
            std::max<size_t>(conv_dim, size_t(H_q) * 2 * D_sp),
            std::max<size_t>(hc_dim, size_t(kMaxActiveExperts) * cfg.moe.expert_ff + hidden));
        d_gdn_proj = df(MB * gdn_proj_cap);
        d_gdn_qkv = df(MB * gdn_qkv_cap);
        d_gdn_ba = df(MB * 2 * H_v);
        d_gdn_att = df(MB * value_dim);

        // HC mix aliases (d_gdn_proj & d_gdn_qkv are dead during HC mix)
        d_hc_xn = d_gdn_proj;
        d_hc_gate = d_gdn_qkv;

        // QSA aliases (disjoint from GDN / HC / FFN)
        d_sp_qg = d_gdn_proj;
        d_sp_q = d_gdn_proj + MB * H_q * 2 * D_sp;
        d_sp_gate = d_gdn_qkv;
        d_sp_att = d_gdn_qkv + MB * H_q * D_sp;
        d_sp_k = df(MB * kv_dim);
        d_sp_v = df(MB * kv_dim);
        d_idx_q = df(MB * idx_h * idx_dim);
        d_idx_k_raw = df(MB * idx_dim);
        d_idx_scores = df(size_t(kMaxLogitsBatch) * max_pools);

        // Embed & PLE aliases (d_ple_emb in d_gdn_qkv; d_ple_key/val in d_gdn_proj)
        d_emb = d_gdn_qkv;
        d_ple_emb = d_gdn_qkv;
        d_ple_key = d_gdn_proj;
        d_ple_val = d_gdn_proj + MB * hc_dim;

        // FFN aliases (d_exp_u is also used by run_hc_mix_batch after d_hc_xn, at +hc_dim)
        d_exp_g = d_gdn_proj;
        d_exp_u = d_gdn_proj + MB * hc_dim;
        d_router_logits = d_gdn_proj + MB * (hc_dim + max_ff);
        d_moe_act = d_gdn_qkv;
        d_sh_out = d_gdn_qkv + MB * kMaxActiveExperts * cfg.moe.expert_ff;

        d_top_idx = static_cast<uint32_t*>(d_alloc(MB * kMaxActiveExperts * sizeof(uint32_t)));
        d_top_w = df(MB * kMaxActiveExperts);
        d_logits = df(size_t(kMaxLogitsBatch) * cfg.vocab);
        d_argmax_id = static_cast<int32_t*>(d_alloc(kMaxLogitsBatch * sizeof(int32_t)));
        d_argmax_margin = static_cast<float*>(d_alloc(sizeof(float)));
        h_argmax_margin = static_cast<float*>(h_alloc_pinned(sizeof(float)));
        d_shortlist_extra = static_cast<uint32_t*>(d_alloc(size_t(kMaxShortlistExtra) * sizeof(uint32_t)));
        d_shortlist_n_extra = static_cast<uint32_t*>(d_alloc(sizeof(uint32_t)));
        h_shortlist_extra = static_cast<uint32_t*>(h_alloc_pinned(size_t(kMaxShortlistExtra) * sizeof(uint32_t)));
        h_shortlist_n_extra = static_cast<uint32_t*>(h_alloc_pinned(sizeof(uint32_t)));
        shortlist_seen.assign(cfg.vocab, 0u);
        ngram4_tbl.assign(kNgramBuckets, NgramSlot{});
        ngram3_tbl.assign(kNgramBuckets, NgramSlot{});
        d_cur_q8_1 = d_alloc(size_t(kMaxLogitsBatch) * (8192u / 32u) * 40u);
        d_topk64_vals = df(size_t(kMaxLogitsBatch) * 64u);
        d_topk64_ids = static_cast<int32_t*>(d_alloc(size_t(kMaxLogitsBatch) * 64u * sizeof(int32_t)));
        h_topk64_vals = static_cast<float*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * 64u * sizeof(float)));
        h_topk64_ids = static_cast<int32_t*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * 64u * sizeof(int32_t)));

        d_bt_task_tok = static_cast<uint32_t*>(d_alloc(MB * kMaxActiveExperts * sizeof(uint32_t)));
        d_bt_task_off = static_cast<size_t*>(d_alloc(MB * kMaxActiveExperts * sizeof(size_t)));
        d_bt_tok_nhits = static_cast<uint32_t*>(d_alloc(MB * sizeof(uint32_t)));
        d_bt_tok_tid = static_cast<uint32_t*>(d_alloc(MB * kMaxActiveExperts * sizeof(uint32_t)));
        d_bt_tok_off = static_cast<size_t*>(d_alloc(MB * kMaxActiveExperts * sizeof(size_t)));
        d_bt_tok_w = df(MB * kMaxActiveExperts);

        h_bt_task_tok = static_cast<uint32_t*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(uint32_t)));
        h_bt_task_off = static_cast<size_t*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(size_t)));
        h_bt_tok_nhits = static_cast<uint32_t*>(h_alloc_pinned(MB * sizeof(uint32_t)));
        h_bt_tok_tid = static_cast<uint32_t*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(uint32_t)));
        h_bt_tok_off = static_cast<size_t*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(size_t)));
        h_bt_tok_w = static_cast<float*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(float)));

        h_emb = static_cast<float*>(h_alloc_pinned(MB * hidden * sizeof(float)));
        h_cur = static_cast<float*>(h_alloc_pinned(MB * hidden * sizeof(float)));
        h_cpu_y = static_cast<float*>(h_alloc_pinned(MB * hidden * sizeof(float)));
        h_top_idx = static_cast<uint32_t*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(uint32_t)));
        h_top_w = static_cast<float*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(float)));
        h_sp_k = static_cast<float*>(h_alloc_pinned(kv_dim * sizeof(float)));
        h_sp_v = static_cast<float*>(h_alloc_pinned(kv_dim * sizeof(float)));
        h_idx_scores = static_cast<float*>(h_alloc_pinned(size_t(max_pools) * sizeof(float)));
        h_ple_emb = static_cast<float*>(h_alloc_pinned(MB * hidden * sizeof(float)));
        h_argmax_id = static_cast<int32_t*>(h_alloc_pinned(kMaxLogitsBatch * sizeof(int32_t)));
        d_step_pos = static_cast<uint32_t*>(d_alloc(sizeof(uint32_t)));
        h_step_pos = static_cast<uint32_t*>(h_alloc_pinned(sizeof(uint32_t)));
        d_mtp_meta = static_cast<uint32_t*>(d_alloc(4 * sizeof(uint32_t)));
        h_mtp_meta = static_cast<uint32_t*>(h_alloc_pinned(4 * sizeof(uint32_t)));
        h_promote_cap = std::max<size_t>(2 * 1024 * 1024, max_exp_bytes);
        for (uint32_t i = 0; i < kPromoteRing; i++) {
            h_promote_ring[i] = static_cast<uint8_t*>(h_alloc_pinned(h_promote_cap));
        }

        // Grouped WMMA GPU MoE metadata buffers (VRAM hits, B >= 16)
        d_wmma_slot_off = static_cast<size_t*>(d_alloc(256u * sizeof(size_t)));
        h_wmma_slot_off = static_cast<size_t*>(h_alloc_pinned(256u * sizeof(size_t)));
        d_wmma_tiles = static_cast<cu::MoeWmmaTile*>(d_alloc(1024u * sizeof(cu::MoeWmmaTile)));
        h_wmma_tiles = static_cast<cu::MoeWmmaTile*>(h_alloc_pinned(1024u * sizeof(cu::MoeWmmaTile)));
        d_wmma_toks = static_cast<uint32_t*>(d_alloc(MB * 8u * sizeof(uint32_t)));
        h_wmma_toks = static_cast<uint32_t*>(h_alloc_pinned(MB * 8u * sizeof(uint32_t)));
        d_wmma_w = static_cast<float*>(d_alloc(MB * 8u * sizeof(float)));
        h_wmma_w = static_cast<float*>(h_alloc_pinned(MB * 8u * sizeof(float)));
        hit_slot_buf.resize(MB * kMaxActiveExperts);

        // Double-buffered PCIe heavy-cold-expert WMMA offload ring (prefill B >= 64)
        if (prefill_offload_min > 0u && max_exp_bytes > 0u) {
            const size_t off_buf_bytes = size_t(kOffloadExps) * max_exp_bytes;
            for (int bi = 0; bi < 2; bi++) {
                d_offload_buf[bi] = static_cast<uint8_t*>(d_alloc(off_buf_bytes));
                h_offload_buf[bi] = static_cast<uint8_t*>(h_alloc_pinned(off_buf_bytes));
                d_off_slot_off[bi] = static_cast<size_t*>(d_alloc(size_t(kOffloadExps) * sizeof(size_t)));
                h_off_slot_off[bi] = static_cast<size_t*>(h_alloc_pinned(size_t(kOffloadExps) * sizeof(size_t)));
                d_off_tiles[bi] = static_cast<cu::MoeWmmaTile*>(d_alloc(512u * sizeof(cu::MoeWmmaTile)));
                h_off_tiles[bi] = static_cast<cu::MoeWmmaTile*>(h_alloc_pinned(512u * sizeof(cu::MoeWmmaTile)));
                d_off_toks[bi] = static_cast<uint32_t*>(d_alloc(MB * size_t(kOffloadExps) * sizeof(uint32_t)));
                h_off_toks[bi] = static_cast<uint32_t*>(h_alloc_pinned(MB * size_t(kOffloadExps) * sizeof(uint32_t)));
                d_off_w[bi] = static_cast<float*>(d_alloc(MB * size_t(kOffloadExps) * sizeof(float)));
                h_off_w[bi] = static_cast<float*>(h_alloc_pinned(MB * size_t(kOffloadExps) * sizeof(float)));
                CUDA_OK(cudaEventCreateWithFlags(&offload_copy_ev[bi], cudaEventDisableTiming));
                CUDA_OK(cudaEventCreateWithFlags(&offload_comp_ev[bi], cudaEventDisableTiming));
            }
            offload_eids_buf.reserve(cfg.moe.n_experts);
            offload_cnt_buf.reserve(cfg.moe.n_experts);
            offload_off_buf.reserve(cfg.moe.n_experts);
            offload_toks_buf.reserve(MB * kMaxActiveExperts);
            offload_w_buf.reserve(MB * kMaxActiveExperts);
            cpu_light_tasks_buf.reserve(MB * kMaxActiveExperts);
            offload_worker_ = std::thread([this] { offload_worker_loop(); });
        }

        cpu_moe_act.resize(size_t(cfg.moe.n_active) * cfg.moe.expert_ff);
        idx_sort_buf.resize(max_pools);
        sel_buf.resize(max_sel_cap);

        // 4b. Upload native MTP blk.40 weights + allocate GPU rollback snapshots (if enabled)
        mtp_ready = ecfg.enable_mtp && (m.blocks.size() > cfg.n_layers) && m.blocks[cfg.n_layers].is_mtp;
        if (mtp_ready) {
            const auto& mb = m.blocks[cfg.n_layers];
            d_mtp_block.is_linear = false;
            d_mtp_block.has_ple = false;
            d_mtp_block.hc_attn = upload_hc(mb.hc_attn, repack_tmp.ptr, repack_tmp.cap);
            d_mtp_block.hc_ffn = upload_hc(mb.hc_ffn, repack_tmp.ptr, repack_tmp.cap);
            d_mtp_block.attn_q = upload_qtensor_soa(mb.attn_q, repack_tmp.ptr, repack_tmp.cap);
            d_mtp_block.attn_k = upload_qtensor_soa(mb.attn_k, repack_tmp.ptr, repack_tmp.cap);
            d_mtp_block.attn_v = upload_qtensor_soa(mb.attn_v, repack_tmp.ptr, repack_tmp.cap);
            d_mtp_block.attn_output = upload_qtensor_soa(mb.attn_output, repack_tmp.ptr, repack_tmp.cap);
            d_mtp_block.attn_q_norm = upload_f32(mb.attn_q_norm);
            d_mtp_block.attn_k_norm = upload_f32(mb.attn_k_norm);
            d_mtp_block.ffn_gate_inp = upload_router_f16(mb.ffn_gate_inp);
            d_mtp_block.ffn_gate_inp_shexp = upload_f32(mb.ffn_gate_inp_shexp);
            d_mtp_block.ffn_gate_shexp = upload_qtensor_soa(mb.ffn_gate_shexp, repack_tmp.ptr, repack_tmp.cap);
            d_mtp_block.ffn_up_shexp = upload_qtensor_soa(mb.ffn_up_shexp, repack_tmp.ptr, repack_tmp.cap);
            d_mtp_block.ffn_down_shexp = upload_qtensor_soa(mb.ffn_down_shexp, repack_tmp.ptr, repack_tmp.cap);
            d_mtp_block.exp_gate_bytes = row_nbytes(mb.ffn_gate_exps.type, hidden) * cfg.moe.expert_ff;
            d_mtp_block.exp_up_bytes = row_nbytes(mb.ffn_up_exps.type, hidden) * cfg.moe.expert_ff;
            d_mtp_block.exp_down_bytes = row_nbytes(mb.ffn_down_exps.type, cfg.moe.expert_ff) * hidden;
            d_mtp_block.exp_total_bytes = d_mtp_block.exp_gate_bytes + d_mtp_block.exp_up_bytes + d_mtp_block.exp_down_bytes;

            d_mtp_eh_proj = upload_qtensor_soa(mb.nextn_eh_proj, repack_tmp.ptr, repack_tmp.cap);
            d_mtp_enorm = upload_f32(mb.nextn_enorm);
            d_mtp_hnorm = upload_f32(mb.nextn_hnorm);
            d_mtp_hc_head = upload_hc(mb.nextn_hc_head, repack_tmp.ptr, repack_tmp.cap);

            d_mtp_k_q8 = static_cast<uint8_t*>(d_alloc(size_t(kMtpKvCap) * mtp_kv_row_bytes));
            d_mtp_v_q8 = static_cast<uint8_t*>(d_alloc(size_t(kMtpKvCap) * mtp_kv_row_bytes));
            d_last_h_trunk = df(size_t(kMaxLogitsBatch) * hc_dim);
            d_mtp_eh_in = df(size_t(hc) * 2 * hidden);
            d_mtp_h_cur = df(hc_dim);
            d_mtp_res_hc = df(hc_dim);

            // Single 63 MiB d_gdn_S_snap0 + compact (qkv, ba) replay buffers for depth 1..7
            d_gdn_S_snap0.resize(n_lin);
            d_gdn_qkv_save.resize(n_lin);
            d_gdn_ba_save.resize(n_lin);
            d_gdn_conv_snaps.resize(n_lin);
            for (uint32_t i = 0; i < n_lin; i++) {
                d_gdn_S_snap0[i] = df(gdn_S_floats);
                d_gdn_qkv_save[i] = df(size_t(kMaxLogitsBatch - 2u) * conv_dim);
                d_gdn_ba_save[i] = df(size_t(kMaxLogitsBatch - 2u) * 2 * H_v);
                d_gdn_conv_snaps[i] = df(size_t(kMaxSpecDepth) * gdn_conv_floats);
            }
            for (uint32_t si = 0; si < kMaxSpecDepth; si++) {
                if (cfg.ple.present) d_ple_conv_snap[si] = df(ple_conv_floats);
            }
            d_idx_tail_snaps.resize(n_sparse);
            for (uint32_t i = 0; i < n_sparse; i++) {
                d_idx_tail_snaps[i] = df(size_t(kMaxSpecDepth) * size_t(pool_sz) * idx_dim);
            }
        }

        // Free temporary Q8_0 SoA staging buffer BEFORE measuring free VRAM for MoE cache!
        repack_tmp.free_now();

        // 5. Auto-size Hot MoE Expert Cache in remaining VRAM!
        size_t free_b = 0, total_b = 0;
        CUDA_OK(cudaMemGetInfo(&free_b, &total_b));
        const size_t headroom_b = size_t(ecfg.vram_headroom_mib) << 20;
        size_t budget_b = (free_b > headroom_b) ? (free_b - headroom_b) : 0;
        if (ecfg.max_moe_cache_mib > 0) {
            budget_b = std::min(budget_b, size_t(ecfg.max_moe_cache_mib) << 20);
        }

        size_t all_trunk_exp_bytes = 0;
        for (uint32_t il = 0; il < cfg.n_layers; il++) {
            all_trunk_exp_bytes += size_t(cfg.moe.n_experts) * d_blocks[il].exp_total_bytes;
        }

        // Reserve compact CPU + PCIe miss split pool ONLY on hybrid GPUs (zero cost on >= 20 GB full-VRAM GPUs).
        if (all_trunk_exp_bytes > budget_b && std::getenv("F8_NO_PCIE_SPLIT") == nullptr && max_exp_bytes > 0u) {
            const size_t miss_pool_bytes = size_t(kPcieMissSlots) * max_exp_bytes;
            if (budget_b > miss_pool_bytes + (512ull << 20)) {
                d_pcie_miss_pool = static_cast<uint8_t*>(d_alloc(miss_pool_bytes));
                h_pcie_miss_stage = static_cast<uint8_t*>(h_alloc_pinned(miss_pool_bytes));
                CUDA_OK(cudaEventCreateWithFlags(&ev_pcie_miss, cudaEventDisableTiming));
                CUDA_OK(cudaEventCreateWithFlags(&ev_pcie_miss_done, cudaEventDisableTiming));
                max_pcie_exp_bytes = max_exp_bytes;
                use_pcie_split = true;
                budget_b -= miss_pool_bytes;
            }
        }

        // Reserve hot VRAM slots for blk.40 MTP (runs 2x serially per cycle -> highest ROI/MiB!).
        // When all trunk layers + all MTP experts fit in VRAM (e.g. 24 GB L4/3090/4090), give MTP all 256 slots too!
        if (mtp_ready && d_mtp_block.exp_total_bytes > 0 && budget_b > (512ull << 20)) {
            uint32_t want_mtp = 64u;
            const size_t full_mtp_bytes = size_t(cfg.moe.n_experts) * d_mtp_block.exp_total_bytes;
            if (all_trunk_exp_bytes + full_mtp_bytes <= budget_b) {
                want_mtp = cfg.moe.n_experts;
            }
            if (const char* em = std::getenv("F8_MTP_SLOTS")) {
                int v = std::atoi(em);
                if (v >= 0 && v <= 256) want_mtp = uint32_t(v);
            }
            const uint32_t mtp_slots = std::min<uint32_t>(want_mtp, cfg.moe.n_experts);
            const size_t mtp_bytes = size_t(mtp_slots) * d_mtp_block.exp_total_bytes;
            if (mtp_slots > 0 && mtp_bytes < budget_b) {
                mtp_moe_cache.n_slots = mtp_slots;
                mtp_moe_cache.expert_to_slot.assign(cfg.moe.n_experts, -1);
                mtp_moe_cache.slot_to_expert.assign(mtp_slots, -1);
                mtp_moe_cache.freq.assign(cfg.moe.n_experts, 0);
                mtp_moe_cache.d_pool = static_cast<uint8_t*>(d_alloc(mtp_bytes));
                budget_b -= mtp_bytes;
            }
        }

        // Weighted per-layer MoE cache allocation: IQ3_S layers are 14% smaller in VRAM
        // and 1.54x slower on CPU (1.77x higher speedup/MiB!) than IQ4_XS layers!
        double iq3_w = 1.65;
        if (const char* ew = std::getenv("F8_IQ3_WEIGHT")) {
            double v = std::atof(ew);
            if (v >= 0.5 && v <= 4.0) iq3_w = v;
        }
        std::vector<double> layer_w(cfg.n_layers, 1.0);
        double weighted_cost = 0.0;
        for (uint32_t il = 0; il < cfg.n_layers; il++) {
            if (m.blocks[il].ffn_gate_exps.type == GGML_IQ3_S) layer_w[il] = iq3_w;
            weighted_cost += layer_w[il] * double(d_blocks[il].exp_total_bytes);
        }
        std::vector<uint32_t> layer_slots(cfg.n_layers, 0);
        size_t used_b = 0;
        if (weighted_cost > 0.0) {
            const double base_slots = double(budget_b) / weighted_cost;
            for (uint32_t il = 0; il < cfg.n_layers; il++) {
                uint32_t sl = std::min<uint32_t>(cfg.moe.n_experts, uint32_t(base_slots * layer_w[il]));
                layer_slots[il] = sl;
                used_b += size_t(sl) * d_blocks[il].exp_total_bytes;
            }
            // Greedily fill remaining budget prioritizing IQ3_S layers first!
            bool added = true;
            while (added) {
                added = false;
                for (int pass = 0; pass < 2; pass++) {
                    for (uint32_t il = 0; il < cfg.n_layers; il++) {
                        bool is_iq3 = (m.blocks[il].ffn_gate_exps.type == GGML_IQ3_S);
                        if ((pass == 0 && !is_iq3) || (pass == 1 && is_iq3)) continue;
                        if (layer_slots[il] < cfg.moe.n_experts &&
                            used_b + d_blocks[il].exp_total_bytes <= budget_b) {
                            layer_slots[il]++;
                            used_b += d_blocks[il].exp_total_bytes;
                            added = true;
                        }
                    }
                }
            }
        }

        moe_cache.resize(cfg.n_layers);
        uint32_t total_cached = 0;
        for (uint32_t il = 0; il < cfg.n_layers; il++) {
            auto& mc = moe_cache[il];
            const uint32_t sl = layer_slots[il];
            mc.n_slots = sl;
            mc.expert_to_slot.assign(cfg.moe.n_experts, -1);
            mc.slot_to_expert.assign(sl, -1);
            mc.freq.assign(cfg.moe.n_experts, 0);
            if (sl > 0) {
                mc.d_pool = static_cast<uint8_t*>(d_alloc(size_t(sl) * d_blocks[il].exp_total_bytes));
                total_cached += sl;
            }
        }
        st.slots_per_layer = cfg.n_layers ? (total_cached / cfg.n_layers) : 0;
        st.cached_experts_total = total_cached;

        // Preload 100% of experts sequentially into VRAM for any layer whose full expert table fits
        // (e.g. 24 GB L4/3090/4090 -> 100.0% VRAM hit rate from Token #1, zero cold mmap page faults!).
        auto preload_full_layer = [&](LayerMoeCache& mc, const Qwen4BlockWeights& b, const DeviceBlock& db) -> uint32_t {
            if (mc.n_slots < cfg.moe.n_experts || !mc.d_pool) return 0u;
            const auto* g_base = static_cast<const uint8_t*>(b.ffn_gate_exps.data);
            const auto* u_base = static_cast<const uint8_t*>(b.ffn_up_exps.data);
            const auto* d_base = static_cast<const uint8_t*>(b.ffn_down_exps.data);
            for (uint32_t eid = 0; eid < cfg.moe.n_experts; eid++) {
                uint8_t* dst = mc.d_pool + size_t(eid) * db.exp_total_bytes;
                const uint8_t* src_g = g_base + size_t(eid) * db.exp_gate_bytes;
                const uint8_t* src_u = u_base + size_t(eid) * db.exp_up_bytes;
                const uint8_t* src_d = d_base + size_t(eid) * db.exp_down_bytes;
                if (db.exp_total_bytes <= h_promote_cap) {
                    const uint32_t ridx = promote_ring_idx++ % kPromoteRing;
                    CUDA_OK(cudaEventSynchronize(promote_ev[ridx]));
                    uint8_t* buf = h_promote_ring[ridx];
                    std::memcpy(buf, src_g, db.exp_gate_bytes);
                    std::memcpy(buf + db.exp_gate_bytes, src_u, db.exp_up_bytes);
                    std::memcpy(buf + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes);
                    CUDA_OK(cudaMemcpyAsync(dst, buf, db.exp_total_bytes,
                                            cudaMemcpyHostToDevice, copy_stream));
                    CUDA_OK(cudaEventRecord(promote_ev[ridx], copy_stream));
                } else {
                    CUDA_OK(cudaMemcpy(dst, src_g, db.exp_gate_bytes, cudaMemcpyHostToDevice));
                    CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes, src_u, db.exp_up_bytes, cudaMemcpyHostToDevice));
                    CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes, cudaMemcpyHostToDevice));
                }
                mc.expert_to_slot[eid] = int32_t(eid);
                mc.slot_to_expert[eid] = int32_t(eid);
                mc.freq[eid] = 1u;
            }
            mc.next_free_slot = cfg.moe.n_experts;
            return cfg.moe.n_experts;
        };

        uint32_t preloaded_layers = 0u;
        uint32_t preloaded_exps = 0u;
        Timer t_pre;
        for (uint32_t il = 0; il < cfg.n_layers; il++) {
            uint32_t n = preload_full_layer(moe_cache[il], m.blocks[il], d_blocks[il]);
            if (n > 0u) { preloaded_layers++; preloaded_exps += n; }
        }
        if (mtp_ready) {
            uint32_t n = preload_full_layer(mtp_moe_cache, m.blocks[cfg.n_layers], d_mtp_block);
            if (n > 0u) { preloaded_layers++; preloaded_exps += n; }
        }
        if (preloaded_exps > 0u) {
            CUDA_OK(cudaStreamSynchronize(copy_stream));
            printf("[flash8] preloaded 100%% VRAM experts (%u layers, %u experts) in %.0f ms\n",
                   preloaded_layers, preloaded_exps, t_pre.ms());
            fflush(stdout);
        }

#ifndef _WIN32
        {
            auto madvise_dontneed_interior = [](const void* ptr, size_t bytes) -> size_t {
                if (!ptr || bytes == 0) return 0;
                const uintptr_t page = 4096u;
                const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
                const uintptr_t lo = (addr + page - 1u) & ~(page - 1u);
                const uintptr_t hi = (addr + bytes) & ~(page - 1u);
                if (hi <= lo) return 0;
                const size_t len = static_cast<size_t>(hi - lo);
                if (madvise(reinterpret_cast<void*>(lo), len, MADV_DONTNEED) == 0) {
                    return len;
                }
                return 0;
            };

            size_t freed_mmap_bytes = 0;
            auto release_layer_exps = [&](const LayerMoeCache& mc, const Qwen4BlockWeights& b,
                                          const DeviceBlock& db) {
                if (mc.next_free_slot < cfg.moe.n_experts) return;
                freed_mmap_bytes += madvise_dontneed_interior(
                    b.ffn_gate_exps.data, size_t(db.exp_gate_bytes) * cfg.moe.n_experts);
                freed_mmap_bytes += madvise_dontneed_interior(
                    b.ffn_up_exps.data, size_t(db.exp_up_bytes) * cfg.moe.n_experts);
                freed_mmap_bytes += madvise_dontneed_interior(
                    b.ffn_down_exps.data, size_t(db.exp_down_bytes) * cfg.moe.n_experts);
            };
            for (uint32_t il = 0; il < cfg.n_layers; il++) {
                release_layer_exps(moe_cache[il], m.blocks[il], d_blocks[il]);
            }
            if (mtp_ready) {
                release_layer_exps(mtp_moe_cache, m.blocks[cfg.n_layers], d_mtp_block);
            }

            size_t hp_bytes = 0;
            Timer t_hp;
            if (std::getenv("F8_NO_HUGEPAGE_ENGRAM") == nullptr) {
                const size_t ple_bytes = m.per_layer_token_embd.valid()
                    ? size_t(m.per_layer_token_embd.size) : 0u;
                const size_t emb_bytes = m.token_embd.valid()
                    ? size_t(m.token_embd.size) : 0u;
                size_t mem_avail_b = 0;
                {
                    std::ifstream minfo("/proc/meminfo");
                    std::string line;
                    while (std::getline(minfo, line)) {
                        if (line.rfind("MemAvailable:", 0) == 0) {
                            const uint64_t val_kb = static_cast<uint64_t>(
                                std::strtoull(line.c_str() + 13, nullptr, 10));
                            mem_avail_b = size_t(val_kb) * 1024u;
                            break;
                        }
                    }
                }
                const size_t need_b = ple_bytes + emb_bytes;
                if (need_b > 0u && mem_avail_b >= need_b + (8ull << 30)) {
                    auto alloc_huge_copy = [&](const void* src, size_t bytes,
                                               void*& out_ptr, size_t& out_sz) -> bool {
                        if (!src || bytes == 0u) return false;
                        const size_t hp = 2ull << 20;
                        const size_t aligned_sz = (bytes + hp - 1u) & ~(hp - 1u);
                        void* raw = mmap(nullptr, aligned_sz + hp, PROT_READ | PROT_WRITE,
                                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                        if (raw == MAP_FAILED) return false;
                        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
                        const uintptr_t aligned_addr = (raw_addr + hp - 1u) & ~(hp - 1u);
                        const size_t lead = static_cast<size_t>(aligned_addr - raw_addr);
                        const size_t trail = hp - lead;
                        if (lead > 0u) munmap(raw, lead);
                        if (trail > 0u) munmap(reinterpret_cast<void*>(aligned_addr + aligned_sz), trail);
                        void* p = reinterpret_cast<void*>(aligned_addr);
#ifdef MADV_HUGEPAGE
                        (void)madvise(p, aligned_sz, MADV_HUGEPAGE);
#endif
                        const size_t chunk = 4ull << 20;
                        const uint32_t n_chunks = uint32_t((bytes + chunk - 1u) / chunk);
                        const auto* s = static_cast<const uint8_t*>(src);
                        auto* d = static_cast<uint8_t*>(p);
                        pool.parallel_range(n_chunks, [&](uint32_t c0, uint32_t c1) {
                            for (uint32_t c = c0; c < c1; c++) {
                                const size_t off = size_t(c) * chunk;
                                const size_t len = std::min(chunk, bytes - off);
                                std::memcpy(d + off, s + off, len);
                            }
                        });
                        out_ptr = p;
                        out_sz = aligned_sz;
                        return true;
                    };
                    if (ple_bytes > 0u &&
                        alloc_huge_copy(m.per_layer_token_embd.data, ple_bytes,
                                        ple_huge_ptr, ple_huge_bytes)) {
                        hp_bytes += ple_bytes;
                        freed_mmap_bytes += madvise_dontneed_interior(
                            m.per_layer_token_embd.data, ple_bytes);
                    }
                    if (emb_bytes > 0u &&
                        alloc_huge_copy(m.token_embd.data, emb_bytes,
                                        emb_huge_ptr, emb_huge_bytes)) {
                        hp_bytes += emb_bytes;
                        freed_mmap_bytes += madvise_dontneed_interior(
                            m.token_embd.data, emb_bytes);
                    }
                }
            }
            if (hp_bytes > 0u) {
                printf("[flash8] Engram+Emb pinned in 2MB HugePages (%.2f GiB in %.0f ms); released %.2f GiB VRAM-cached mmap pages\n",
                       double(hp_bytes) / double(1ull << 30), t_hp.ms(),
                       double(freed_mmap_bytes) / double(1ull << 30));
                fflush(stdout);
            } else if (freed_mmap_bytes > 0u) {
                printf("[flash8] Released %.2f GiB VRAM-cached mmap pages\n",
                       double(freed_mmap_bytes) / double(1ull << 30));
                fflush(stdout);
            }
        }
#endif

        const bool no_fv_graph = (std::getenv("F8_NO_FULL_VRAM_GRAPH") != nullptr);
        if (!no_fv_graph && cfg.moe.n_active <= 8u) {
            all_vram_trunk = (cfg.n_layers > 0u);
            for (uint32_t il = 0; il < cfg.n_layers; il++) {
                const auto& mc = moe_cache[il];
                if (mc.n_slots < cfg.moe.n_experts ||
                    mc.next_free_slot < cfg.moe.n_experts ||
                    mc.d_pool == nullptr) {
                    all_vram_trunk = false;
                    break;
                }
            }
            all_vram_mtp = mtp_ready &&
                           (mtp_moe_cache.n_slots >= cfg.moe.n_experts) &&
                           (mtp_moe_cache.next_free_slot >= cfg.moe.n_experts) &&
                           (mtp_moe_cache.d_pool != nullptr);
        }
        if (all_vram_trunk || all_vram_mtp) {
            printf("[flash8] Full-VRAM zero-sync CUDA Graph mode: trunk=%s mtp=%s\n",
                   all_vram_trunk ? "ON" : "OFF", all_vram_mtp ? "ON" : "OFF");
            fflush(stdout);
        }

        CUDA_OK(cudaMemGetInfo(&free_b, &total_b));
        st.vram_free_bytes = free_b;
        st.vram_used_bytes = total_b - free_b;
        vram_kv_reserve_b = headroom_b + (256ull << 20);
        const size_t kv_layer_pair_page_b = size_t(n_sparse) * 2u * size_t(kKvPageTokens) * kv_row_bytes;
        use_vram_kv = (std::getenv("F8_NO_VRAM_KV") == nullptr) &&
                      (n_sparse > 0u) &&
                      (kv_layer_pair_page_b > 0u) &&
                      (free_b > vram_kv_reserve_b + kv_layer_pair_page_b);
        if (use_vram_kv) {
            const size_t est_pages = (free_b - vram_kv_reserve_b) / kv_layer_pair_page_b;
            const uint32_t est_ctx_k = static_cast<uint32_t>(
                std::min<size_t>(ecfg.max_ctx, est_pages * size_t(kKvPageTokens)) / 1024u);
            printf("[flash8] VRAM-resident KV pages enabled (kv=%s, %zu B/row, up to ~%uK ctx in VRAM)\n",
                   is_q4_kv ? "Q4_0" : "Q8_0", kv_row_bytes, est_ctx_k);
            fflush(stdout);
        } else if (is_q4_kv) {
            printf("[flash8] QSA KV cache: Q4_0 (%zu B/row)\n", kv_row_bytes);
            fflush(stdout);
        }
        profile_enabled = (std::getenv("F8_PROFILE") != nullptr);
        use_grouped_gpu_moe = true;
        if (const char* egm = std::getenv("F8_GROUPED_MOE")) {
            use_grouped_gpu_moe = (std::atoi(egm) != 0);
        }
        if (const char* epb = std::getenv("F8_PREFILL_BATCH")) {
            int v = std::atoi(epb);
            if (v >= 16 && v <= int(max_batch)) prefill_batch = uint32_t(v);
        }

        reset_state();
    }

    void reset_state() {
        flush_pending_promotes();
        CUDA_OK(cudaStreamSynchronize(copy_stream));
        std::fill(layer_prom_pending.begin(), layer_prom_pending.end(), false);
        pos = 0;
        kv_direct_mirrored = false;
        mtp_kv_count = 0;
        emb_copy_pending = false;
        pcie_miss_pending = false;
        pcie_miss_done_pending = false;
        ple_copy_pending = false;
        token_history.clear();
        reset_shortlist_extras();
        ngram_reset();
        for (auto* p : d_gdn_conv) CUDA_OK(cudaMemsetAsync(p, 0, gdn_conv_floats * sizeof(float), stream));
        for (auto* p : d_gdn_S) CUDA_OK(cudaMemsetAsync(p, 0, gdn_S_floats * sizeof(float), stream));
        if (d_ple_conv) CUDA_OK(cudaMemsetAsync(d_ple_conv, 0, ple_conv_floats * sizeof(float), stream));
        reset_kv_cache_tags();
        for (int i = 0; i < 4; i++) ple_prev[i] = -1;
        CUDA_OK(cudaStreamSynchronize(stream));
    }

    // One-time bulk copy of direct GPU KV (0..pos-1) into Zero-Copy Mapped 256K RAM when sequence
    // crosses gpu_kv_cap (~2056 tokens). Eliminates ALL per-token D2H syncs on short ctx!
    void mirror_direct_kv_to_ram() {
        if (kv_direct_mirrored || pos == 0) {
            if (!kv_direct_mirrored) reset_kv_cache_tags();
            kv_direct_mirrored = true;
            return;
        }
        const uint32_t n_copy = std::min(pos, gpu_kv_cap);
        CUDA_OK(cudaStreamSynchronize(stream));
        for (uint32_t sp = 0; sp < n_sparse; sp++) {
            ensure_kv_pages_mapped(sp, n_copy - 1);
            // n_copy <= gpu_kv_cap (~2056) < kKvPageTokens (4096) -> fits completely in page 0!
            if (ram_k_is_vram[sp][0]) {
                CUDA_OK(cudaMemcpy(ram_k_dev_pages[sp][0], d_k_direct_q8[sp], size_t(n_copy) * kv_row_bytes,
                                   cudaMemcpyDeviceToDevice));
                CUDA_OK(cudaMemcpy(ram_v_dev_pages[sp][0], d_v_direct_q8[sp], size_t(n_copy) * kv_row_bytes,
                                   cudaMemcpyDeviceToDevice));
            } else {
                CUDA_OK(cudaMemcpy(ram_k_host_pages[sp][0], d_k_direct_q8[sp], size_t(n_copy) * kv_row_bytes,
                                   cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(ram_v_host_pages[sp][0], d_v_direct_q8[sp], size_t(n_copy) * kv_row_bytes,
                                   cudaMemcpyDeviceToHost));
            }
        }
        reset_kv_cache_tags();
        kv_direct_mirrored = true;
    }

    void run_hc_mix(const DeviceHc& hc, const float* d_streams, float* d_mixed, float* d_inj) {
        const ModelConfig& cfg = m.cfg;
        const uint32_t hidden = cfg.hidden;
        const uint32_t hc_cnt = cfg.hc.count;
        const uint32_t hc_dim = cfg.hc_dim();
        const uint32_t lr = cfg.hc.low_rank;

        cu::launch_hc_rmsnorm(d_streams, hc.norm_w, d_hc_xn, hc_cnt, hidden, cfg.rms_eps, stream);
        if (hc.down_inject.ptr) {
            gemv_dt(hc.down_inject, d_hc_xn, d_hc_lo, lr + hc_cnt, hc_dim);
            cu::launch_hc_lo_silu_split(d_hc_lo, d_inj, lr, hc_cnt, stream);
        } else {
            if (hc.down.soa_qs && hc.inject.soa_qs && d_inj && hc_dim <= 8192u && (hc_dim & 31u) == 0u) {
                cu::launch_quantize_q8_1(d_hc_xn, d_cur_q8_1, hc_dim, 1u, stream);
                gemm_dt_preq(hc.down, d_cur_q8_1, d_hc_xn, d_hc_lo, lr, hc_dim, 1u);
                cu::launch_hc_lo_silu_split(d_hc_lo, nullptr, lr, hc_cnt, stream);
                gemm_dt_preq(hc.inject, d_cur_q8_1, d_hc_xn, d_inj, hc_cnt, hc_dim, 1u,
                             false, 1.0f / float(hc_cnt));
            } else {
                gemv_dt(hc.down, d_hc_xn, d_hc_lo, lr, hc_dim);
                cu::launch_hc_lo_silu_split(d_hc_lo, nullptr, lr, hc_cnt, stream);
                if (hc.inject.ptr && d_inj) {
                    gemv_dt(hc.inject, d_hc_xn, d_inj, hc_cnt, hc_dim, false, 1.0f / float(hc_cnt));
                }
            }
        }
        gemv_dt(hc.up, d_hc_lo, d_hc_gate, hc_dim, lr);
        cu::launch_hc_mix_reduce(d_hc_xn, d_hc_gate, d_mixed, hc_cnt, hidden, stream);
    }

    void run_hc_mix_batch(const DeviceHc& hc, const float* d_streams, float* d_mixed,
                          float* d_inj, uint32_t B) {
        if (B == 1) {
            run_hc_mix(hc, d_streams, d_mixed, d_inj);
            return;
        }
        const ModelConfig& cfg = m.cfg;
        const uint32_t hidden = cfg.hidden;
        const uint32_t hc_cnt = cfg.hc.count;
        const uint32_t hc_dim = cfg.hc_dim();
        const uint32_t lr = cfg.hc.low_rank;

        cu::launch_hc_rmsnorm_batch(d_streams, hc.norm_w, d_hc_xn, hc_cnt, hidden, B, cfg.rms_eps, stream);
        if (hc.down_inject.ptr) {
            gemm_dt(hc.down_inject, d_hc_xn, d_hc_lo, lr + hc_cnt, hc_dim, B);
            // Fused silu + compact lr cols directly into d_exp_u (ZERO cudaMemcpy2DAsync!)
            cu::launch_hc_lo_silu_split_batch(d_hc_lo, d_exp_u, d_inj, lr, hc_cnt, B, stream);
            gemm_dt(hc.up, d_exp_u, d_hc_gate, hc_dim, lr, B);
        } else {
            if (B <= kMaxLogitsBatch && hc.down.soa_qs && hc.inject.soa_qs && d_inj &&
                hc_dim <= 8192u && (hc_dim & 31u) == 0u) {
                cu::launch_quantize_q8_1(d_hc_xn, d_cur_q8_1, hc_dim, B, stream);
                gemm_dt_preq(hc.down, d_cur_q8_1, d_hc_xn, d_hc_lo, lr, hc_dim, B);
                cu::launch_hc_lo_silu_split_batch(d_hc_lo, nullptr, nullptr, lr, hc_cnt, B, stream);
                gemm_dt_preq(hc.inject, d_cur_q8_1, d_hc_xn, d_inj, hc_cnt, hc_dim, B,
                             false, 1.0f / float(hc_cnt));
            } else {
                gemm_dt(hc.down, d_hc_xn, d_hc_lo, lr, hc_dim, B);
                cu::launch_hc_lo_silu_split_batch(d_hc_lo, nullptr, nullptr, lr, hc_cnt, B, stream);
                if (hc.inject.ptr && d_inj) {
                    gemm_dt(hc.inject, d_hc_xn, d_inj, hc_cnt, hc_dim, B,
                            false, 1.0f / float(hc_cnt));
                }
            }
            gemm_dt(hc.up, d_hc_lo, d_hc_gate, hc_dim, lr, B);
        }
        cu::launch_hc_mix_reduce_batch(d_hc_xn, d_hc_gate, d_mixed, hc_cnt, hidden, B, stream);
    }

    int32_t step_token(int32_t token_id, bool compute_logits, float* logits_out) {
        const ModelConfig& cfg = m.cfg;
        F8_CHECK(pos < ecfg.max_ctx, "Qwen4CudaEngine: sequence exceeded max_ctx");
        F8_CHECK(token_id >= 0 && uint32_t(token_id) < cfg.vocab, "token_id out of range");

        const uint32_t hidden = cfg.hidden;
        const uint32_t hc_cnt = cfg.hc.count;
        const uint32_t hc_dim = cfg.hc_dim();
        const uint32_t conv_dim = cfg.conv_dim();
        const uint32_t value_dim = cfg.value_dim();
        const uint32_t H_v = cfg.linear.n_v_heads;
        const uint32_t H_k = cfg.linear.n_k_heads;
        const uint32_t K_lin = cfg.linear.head_dim;
        const uint32_t H_q = cfg.sparse.n_heads;
        const uint32_t H_kv = cfg.sparse.n_kv_heads;
        const uint32_t D_sp = cfg.sparse.head_dim;
        const uint32_t kv_dim = H_kv * D_sp;
        const uint32_t idx_dim = cfg.sparse.indexer_head_dim;
        const uint32_t idx_h = cfg.sparse.indexer_heads;
        const uint32_t pool_sz = cfg.sparse.indexer_compress;
        const uint32_t max_k_pools = cfg.sparse.indexer_top_k / pool_sz;

        // 1. Token embedding on CPU mmap -> pinned h_emb -> GPU + upload current pos!
        // Wait on emb_ev (via dequant_tok_to_h_emb) before overwriting h_step_pos too.
        dequant_tok_to_h_emb(token_id);
        *h_step_pos = pos;
        CUDA_OK(cudaMemcpyAsync(d_step_pos, h_step_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_emb, h_emb, hidden * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaEventRecord(emb_ev, stream));
        emb_copy_pending = true;
        cu::launch_hc_init(d_emb, d_res_hc, hc_cnt, hidden, stream);

        // Defer Layer 1 Engram gather into Layer 0's router_wait shadow (0 ms critical path!)
        const bool defer_ple = cfg.ple.present && (cfg.n_layers > 1u) && !d_blocks[0].has_ple;
        bool ple_pending = false;
        if (cfg.ple.present && !defer_ple) {
            Timer t_engram;
            gather_ple_single(token_id);
            ple_pending = true;
            if (profile_enabled) prof_engram_ms += t_engram.ms();
        }

        uint32_t lin_i = 0;
        uint32_t sp_i = 0;
        uint32_t promotions_this_tok = 0;
        bool prev_had_cpu = false;
        bool saved_last_h = false;

        // 2. Trunk blocks 0..39 (ALL 40 layers execute as 1 single CUDA Graph launch/layer!)
        for (uint32_t il = 0; il < cfg.n_layers; il++) {
            const auto& b = m.blocks[il];
            const auto& db = d_blocks[il];

            // Full-VRAM zero-sync path (B=1): 0 D2H copies, 0 router_ev syncs across all 40 layers!
            if (all_vram_trunk) {
                const bool save_lh = (il + 1u == cfg.n_layers) && mtp_ready;
                if (db.is_linear) {
                    const uint32_t cur_lin = lin_i;
                    const bool do_ple = (db.has_ple && ple_pending);
                    launch_or_capture(g1_lin_allvram[il], [&] {
                        if (do_ple) {
                            CUDA_OK(cudaMemcpyAsync(d_ple_emb, h_ple_emb, hidden * sizeof(float),
                                                    cudaMemcpyHostToDevice, stream));
                            const bool ple_soa = db.ple_key.soa_qs || db.ple_value.soa_qs;
                            if (ple_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                                cu::launch_quantize_q8_1(d_ple_emb, d_cur_q8_1, hidden, 1u, stream);
                            }
                            gemm_dt_preq(db.ple_key, d_cur_q8_1, d_ple_emb, d_ple_key, hc_dim, hidden, 1u);
                            gemm_dt_preq(db.ple_value, d_cur_q8_1, d_ple_emb, d_ple_val, hidden, hidden, 1u);
                            cu::launch_ple_mix(d_ple_key, d_ple_val, db.ple_norm_key,
                                               db.ple_norm_query, db.ple_norm_conv, db.ple_conv1d,
                                               d_ple_conv, d_res_hc, hc_cnt, hidden,
                                               cfg.ple.conv_kernel, cfg.ple.ngram_size,
                                               cfg.rms_eps, stream);
                        }
                        run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                        const bool gdn_soa = db.attn_qkv_gate.soa_qs || db.ssm_beta_alpha.soa_qs;
                        if (gdn_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                            cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                        }
                        gemm_dt_preq(db.attn_qkv_gate, d_cur_q8_1, d_cur, d_gdn_proj, conv_dim + value_dim, hidden, 1u);
                        cu::launch_gdn_conv_silu(d_gdn_proj, db.ssm_conv1d, d_gdn_conv[cur_lin],
                                                 d_gdn_qkv, conv_dim, cfg.linear.conv_kernel, stream);
                        gemm_dt_preq(db.ssm_beta_alpha, d_cur_q8_1, d_cur, d_gdn_ba, 2 * H_v, hidden, 1u);
                        cu::launch_gdn_recurrent_gated(
                            d_gdn_qkv, d_gdn_proj + conv_dim, d_gdn_ba, db.ssm_dt_bias,
                            db.ssm_a, db.ssm_norm, d_gdn_S[cur_lin], d_gdn_att,
                            H_k, H_v, K_lin, cfg.rms_eps, stream);
                        gemv_dt(db.ssm_out, d_gdn_att, d_sub_out, hidden, value_dim);
                        cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                        emit_allvram_ffn_ops(il, 1u, save_lh);
                    });
                    if (do_ple) ple_pending = false;
                    lin_i++;
                } else {
                    const uint32_t cur_sp = sp_i;
                    const uint32_t n_tok = pos + 1;
                    const uint32_t n_pools = n_tok / pool_sz;
                    const bool need_sparse_select = (n_pools > max_k_pools) && (db.idx_q_proj.ptr != nullptr);
                    const bool can_graph_direct = (n_tok <= gpu_kv_cap && !need_sparse_select &&
                                                   db.idx_k_proj.ptr && D_sp == 256u && H_q == H_kv * 8u);
                    const bool can_graph_sparse = (!can_graph_direct && need_sparse_select &&
                                                   db.idx_k_proj.ptr && D_sp == 256u && H_q == H_kv * 8u);
                    if (can_graph_direct) {
                        launch_or_capture(g1_qsa_direct_allvram[cur_sp], [&] {
                            run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                            const bool qsa_soa = db.idx_k_proj.soa_qs || db.attn_q.soa_qs ||
                                                 db.attn_k.soa_qs || db.attn_v.soa_qs;
                            if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                                cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                            }
                            gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, 1u);
                            cu::launch_qsa_idx_tail_update_batch(
                                d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                                d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                                nullptr, 0u, 0u, 1u, idx_dim, pool_sz,
                                cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                            gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                            gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                            gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                            cu::launch_qsa_qk_norm_rope_batch(
                                d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                                H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                                0, 1u, cfg.rms_eps, stream, d_step_pos);
                            launch_quantize_kv_direct_dp(
                                d_sp_k, d_sp_v, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                                d_step_pos, kv_dim, 1u, stream);
                            launch_qsa_attn_kv_causal_batch(
                                d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                                d_sp_att, 0u, 1u, H_q, H_kv, D_sp, stream, d_step_pos);
                            gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
                            cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                            emit_allvram_ffn_ops(il, 1u, save_lh);
                        });
                    } else if (can_graph_sparse) {
                        if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                        ensure_kv_pages_mapped(cur_sp, pos);
                        launch_or_capture(g1_qsa_sparse_allvram[cur_sp], [&] {
                            run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                            const bool qsa_soa = db.idx_k_proj.soa_qs || db.idx_q_proj.soa_qs ||
                                                 db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                            if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                                cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                            }
                            gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, 1u);
                            gemm_dt_preq(db.idx_q_proj, d_cur_q8_1, d_cur, d_idx_q, idx_h * idx_dim, hidden, 1u);
                            cu::launch_qsa_idx_tail_update_batch(
                                d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                                d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                                nullptr, 0u, 0u, 1u, idx_dim, pool_sz,
                                cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                            cu::launch_qsa_indexer_score_and_topk_union_gpu(
                                d_idx_q, db.idx_q_norm, d_idx_pool_q8[cur_sp], d_idx_scores,
                                max_pools, 0u, 0u, pool_sz, 1u,
                                idx_h, idx_dim, cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps,
                                max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                                d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                                d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                                d_u_info, stream, d_step_pos);
                            CUDA_OK(cudaEventRecord(qsa_ev, stream));

                            CUDA_OK(cudaStreamWaitEvent(copy_stream, qsa_ev, 0));
                            cu::launch_qsa_cache_plan_and_gather_hist(
                                d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                                d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                                d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                                d_kv_cache_tags[cur_sp], kv_cache_n_pools,
                                max_k_pools, 0u, pool_sz, uint32_t(kv_row_bytes), copy_stream, d_step_pos);
                            CUDA_OK(cudaEventRecord(qsa_copy_ev, copy_stream));

                            gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                            gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                            gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                            cu::launch_qsa_qk_norm_rope_batch(
                                d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                                H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                                0, 1u, cfg.rms_eps, stream, d_step_pos);
                            launch_quantize_kv_to_paged(
                                d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                                0u, kv_dim, 1u, stream, d_step_pos);

                            CUDA_OK(cudaStreamWaitEvent(stream, qsa_copy_ev, 0));
                            cu::launch_qsa_gather_mapped_tail(
                                d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                                d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                                0u, pool_sz, uint32_t(kv_row_bytes), stream, d_step_pos);
                            launch_qsa_attn_kv_indexed(
                                d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                                d_qsa_map, max_sel_cap, d_qsa_nsel,
                                d_sp_att, 1u, H_q, H_kv, D_sp, stream);
                            gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
                            cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                            emit_allvram_ffn_ops(il, 1u, save_lh);
                        });
                    } else {
                        run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                        const bool qsa_soa = db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                        if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                            cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                        }
                        if (n_tok <= gpu_kv_cap && !need_sparse_select) {
                            gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                            gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                            gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                            cu::launch_qsa_qk_norm_rope(
                                d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                                H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                                int32_t(pos), cfg.rms_eps, stream);
                            launch_quantize_kv_direct_dp(
                                d_sp_k, d_sp_v, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                                d_step_pos, kv_dim, 1u, stream);
                            launch_qsa_attn_kv(d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp],
                                               d_v_direct_q8[cur_sp], d_sp_att, n_tok,
                                               H_q, H_kv, D_sp, stream);
                        } else {
                            if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                            ensure_kv_pages_mapped(cur_sp, pos);
                            gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                            gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                            gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                            cu::launch_qsa_qk_norm_rope(
                                d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                                H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                                int32_t(pos), cfg.rms_eps, stream);
                            launch_quantize_kv_to_paged(
                                d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                                pos, kv_dim, 1u, stream);
                            CUDA_OK(cudaStreamSynchronize(stream));
                            const uint32_t n_sel = std::min(n_tok, max_sel_cap);
                            for (uint32_t j = 0; j < n_sel; j++) {
                                const size_t dst_off = size_t(j) * kv_row_bytes;
                                copy_kv_row_to_host(cur_sp, j, h_k_sel_q8 + dst_off, h_v_sel_q8 + dst_off);
                            }
                            CUDA_OK(cudaMemcpyAsync(d_k_sel_q8, h_k_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                    cudaMemcpyHostToDevice, stream));
                            CUDA_OK(cudaMemcpyAsync(d_v_sel_q8, h_v_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                    cudaMemcpyHostToDevice, stream));
                            launch_qsa_attn_kv(d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                                               d_sp_att, n_sel, H_q, H_kv, D_sp, stream);
                        }
                        launch_or_capture(g1_qsa_ffn_allvram[il], [&] {
                            gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
                            cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                            emit_allvram_ffn_ops(il, 1u, save_lh);
                        });
                    }
                    sp_i++;
                }
                if (il == 0u && defer_ple) {
                    (void)cudaStreamQuery(stream);
                    Timer t_engram;
                    gather_ple_single(token_id);
                    ple_pending = true;
                    if (profile_enabled) prof_engram_ms += t_engram.ms();
                }
                st.moe_hits += cfg.moe.n_active;
                if (save_lh) saved_last_h = true;
                continue;
            }

            if (db.is_linear) {
                // Capture & replay [chained H2D+combine_add?] + [PLE?] + GDN + FFN router + 3x D2H as ONE Graph!
                const uint32_t cur_lin = lin_i;
                const bool chained = prev_had_cpu;
                const bool do_ple = (db.has_ple && ple_pending);
                prev_had_cpu = false;
                cudaGraphExec_t& gslot = chained ? g1_gdn_chained[il] : g1_gdn_pre[il];
                launch_or_capture(gslot, [&] {
                    if (chained) {
                        CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        cu::launch_hc_combine_add(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
                    }
                    if (do_ple) {
                        CUDA_OK(cudaMemcpyAsync(d_ple_emb, h_ple_emb, hidden * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        const bool ple_soa = db.ple_key.soa_qs || db.ple_value.soa_qs;
                        if (ple_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                            cu::launch_quantize_q8_1(d_ple_emb, d_cur_q8_1, hidden, 1u, stream);
                        }
                        gemm_dt_preq(db.ple_key, d_cur_q8_1, d_ple_emb, d_ple_key, hc_dim, hidden, 1u);
                        gemm_dt_preq(db.ple_value, d_cur_q8_1, d_ple_emb, d_ple_val, hidden, hidden, 1u);
                        cu::launch_ple_mix(d_ple_key, d_ple_val, db.ple_norm_key,
                                           db.ple_norm_query, db.ple_norm_conv, db.ple_conv1d,
                                           d_ple_conv, d_res_hc, hc_cnt, hidden,
                                           cfg.ple.conv_kernel, cfg.ple.ngram_size,
                                           cfg.rms_eps, stream);
                    }
                    run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                    const bool gdn_soa = db.attn_qkv_gate.soa_qs || db.ssm_beta_alpha.soa_qs;
                    if (gdn_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                        cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                    }
                    gemm_dt_preq(db.attn_qkv_gate, d_cur_q8_1, d_cur, d_gdn_proj, conv_dim + value_dim, hidden, 1u);
                    cu::launch_gdn_conv_silu(d_gdn_proj, db.ssm_conv1d, d_gdn_conv[cur_lin],
                                             d_gdn_qkv, conv_dim, cfg.linear.conv_kernel, stream);
                    gemm_dt_preq(db.ssm_beta_alpha, d_cur_q8_1, d_cur, d_gdn_ba, 2 * H_v, hidden, 1u);
                    cu::launch_gdn_recurrent_gated(
                        d_gdn_qkv, d_gdn_proj + conv_dim, d_gdn_ba, db.ssm_dt_bias,
                        db.ssm_a, db.ssm_norm, d_gdn_S[cur_lin], d_gdn_att,
                        H_k, H_v, K_lin, cfg.rms_eps, stream);
                    gemv_dt(db.ssm_out, d_gdn_att, d_sub_out, hidden, value_dim);
                    cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                    run_hc_mix(db.hc_ffn, d_res_hc, d_cur, d_inject);
                    gemv_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden);
                    cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                         cfg.moe.n_experts, cfg.moe.n_active,
                                         cfg.moe.norm_topk, stream);
                    CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, cfg.moe.n_active * sizeof(uint32_t),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, cfg.moe.n_active * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, hidden * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    if (fuse_shexp_graph) {
                        CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                        emit_shexp_ops(db, 1u);
                    }
                });
                if (do_ple) ple_pending = false;
                lin_i++;
                if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
            } else {
                // QSA Sparse Attention (100% graphed 0K-2K direct AND 2K-256K multi-stream sparse!)
                const uint32_t cur_sp = sp_i;
                const uint32_t n_tok = pos + 1;
                const uint32_t n_pools = n_tok / pool_sz;
                const bool need_sparse_select = (n_pools > max_k_pools) && (db.idx_q_proj.ptr != nullptr);
                const bool can_graph_direct = (n_tok <= gpu_kv_cap && !need_sparse_select &&
                                               db.idx_k_proj.ptr && D_sp == 256u && H_q == H_kv * 8u);
                const bool can_graph_sparse = (!can_graph_direct && need_sparse_select &&
                                               db.idx_k_proj.ptr && D_sp == 256u && H_q == H_kv * 8u);

                if (can_graph_direct) {
                    const bool chained = prev_had_cpu;
                    prev_had_cpu = false;
                    cudaGraphExec_t& gslot = chained ? g1_qsa_direct_chained[cur_sp] : g1_qsa_direct[cur_sp];
                    launch_or_capture(gslot, [&] {
                        if (chained) {
                            CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                                    cudaMemcpyHostToDevice, stream));
                            cu::launch_hc_combine_add(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
                        }
                        run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                        const bool qsa_soa = db.idx_k_proj.soa_qs || db.attn_q.soa_qs ||
                                             db.attn_k.soa_qs || db.attn_v.soa_qs;
                        if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                            cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                        }
                        gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, 1u);
                        cu::launch_qsa_idx_tail_update_batch(
                            d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                            d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                            nullptr, 0u, 0u, 1u, idx_dim, pool_sz,
                            cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            0, 1u, cfg.rms_eps, stream, d_step_pos);
                        launch_quantize_kv_direct_dp(
                            d_sp_k, d_sp_v, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_step_pos, kv_dim, 1u, stream);
                        launch_qsa_attn_kv_causal_batch(
                            d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_sp_att, 0u, 1u, H_q, H_kv, D_sp, stream, d_step_pos);
                        gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
                        cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                        run_hc_mix(db.hc_ffn, d_res_hc, d_cur, d_inject);
                        gemv_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden);
                        cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                             cfg.moe.n_experts, cfg.moe.n_active,
                                             cfg.moe.norm_topk, stream);
                        CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, cfg.moe.n_active * sizeof(uint32_t),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, cfg.moe.n_active * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, hidden * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        if (fuse_shexp_graph) {
                            CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                            emit_shexp_ops(db, 1u);
                        }
                    });
                    sp_i++;
                    if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
                } else if (can_graph_sparse) {
                    if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                    ensure_kv_pages_mapped(cur_sp, pos);
                    const bool chained = prev_had_cpu;
                    prev_had_cpu = false;
                    cudaGraphExec_t& gslot = chained ? g1_qsa_sparse_chained[cur_sp] : g1_qsa_sparse[cur_sp];
                    launch_or_capture(gslot, [&] {
                        if (chained) {
                            CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                                    cudaMemcpyHostToDevice, stream));
                            cu::launch_hc_combine_add(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
                        }
                        run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                        const bool qsa_soa = db.idx_k_proj.soa_qs || db.idx_q_proj.soa_qs ||
                                             db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                        if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                            cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                        }
                        gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, 1u);
                        gemm_dt_preq(db.idx_q_proj, d_cur_q8_1, d_cur, d_idx_q, idx_h * idx_dim, hidden, 1u);
                        cu::launch_qsa_idx_tail_update_batch(
                            d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                            d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                            nullptr, 0u, 0u, 1u, idx_dim, pool_sz,
                            cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                        cu::launch_qsa_indexer_score_and_topk_union_gpu(
                            d_idx_q, db.idx_q_norm, d_idx_pool_q8[cur_sp], d_idx_scores,
                            max_pools, 0u, 0u, pool_sz, 1u,
                            idx_h, idx_dim, cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps,
                            max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                            d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                            d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                            d_u_info, stream, d_step_pos);
                        CUDA_OK(cudaEventRecord(qsa_ev, stream));

                        CUDA_OK(cudaStreamWaitEvent(copy_stream, qsa_ev, 0));
                        cu::launch_qsa_cache_plan_and_gather_hist(
                            d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_kv_cache_tags[cur_sp], kv_cache_n_pools,
                            max_k_pools, 0u, pool_sz, uint32_t(kv_row_bytes), copy_stream, d_step_pos);
                        CUDA_OK(cudaEventRecord(qsa_copy_ev, copy_stream));

                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            0, 1u, cfg.rms_eps, stream, d_step_pos);
                        launch_quantize_kv_to_paged(
                            d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            0u, kv_dim, 1u, stream, d_step_pos);

                        CUDA_OK(cudaStreamWaitEvent(stream, qsa_copy_ev, 0));
                        cu::launch_qsa_gather_mapped_tail(
                            d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            0u, pool_sz, uint32_t(kv_row_bytes), stream, d_step_pos);
                        launch_qsa_attn_kv_indexed(
                            d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                            d_qsa_map, max_sel_cap, d_qsa_nsel,
                            d_sp_att, 1u, H_q, H_kv, D_sp, stream);
                        gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
                        cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                        run_hc_mix(db.hc_ffn, d_res_hc, d_cur, d_inject);
                        gemv_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden);
                        cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                             cfg.moe.n_experts, cfg.moe.n_active,
                                             cfg.moe.norm_topk, stream);
                        CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, cfg.moe.n_active * sizeof(uint32_t),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, cfg.moe.n_active * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, hidden * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        if (fuse_shexp_graph) {
                            CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                            emit_shexp_ops(db, 1u);
                        }
                    });
                    sp_i++;
                    if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
                } else {
                    // Fallback only for synthetic models without QSA indexer
                    if (prev_had_cpu) {
                        CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        cu::launch_hc_combine_add(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
                        prev_had_cpu = false;
                    }
                    run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                    const bool qsa_soa = db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                    if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                        cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                    }
                    if (n_tok <= gpu_kv_cap && !need_sparse_select) {
                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                        cu::launch_qsa_qk_norm_rope(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            int32_t(pos), cfg.rms_eps, stream);
                        launch_quantize_kv_direct_dp(
                            d_sp_k, d_sp_v, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_step_pos, kv_dim, 1u, stream);
                        launch_qsa_attn_kv(d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp],
                                           d_v_direct_q8[cur_sp], d_sp_att, n_tok,
                                           H_q, H_kv, D_sp, stream);
                    } else {
                        if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                        ensure_kv_pages_mapped(cur_sp, pos);
                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                        cu::launch_qsa_qk_norm_rope(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            int32_t(pos), cfg.rms_eps, stream);
                        launch_quantize_kv_to_paged(
                            d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            pos, kv_dim, 1u, stream);
                        CUDA_OK(cudaStreamSynchronize(stream));
                        const uint32_t n_sel = std::min(n_tok, max_sel_cap);
                        for (uint32_t j = 0; j < n_sel; j++) {
                            const size_t dst_off = size_t(j) * kv_row_bytes;
                            copy_kv_row_to_host(cur_sp, j, h_k_sel_q8 + dst_off, h_v_sel_q8 + dst_off);
                        }
                        CUDA_OK(cudaMemcpyAsync(d_k_sel_q8, h_k_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                cudaMemcpyHostToDevice, stream));
                        CUDA_OK(cudaMemcpyAsync(d_v_sel_q8, h_v_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                cudaMemcpyHostToDevice, stream));
                        launch_qsa_attn_kv(d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                                           d_sp_att, n_sel, H_q, H_kv, D_sp, stream);
                    }
                    sp_i++;
                    launch_or_capture(g1_qsa_ffn_pre[il], [&] {
                        gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
                        cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                        run_hc_mix(db.hc_ffn, d_res_hc, d_cur, d_inject);
                        gemv_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden);
                        cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                             cfg.moe.n_experts, cfg.moe.n_active,
                                             cfg.moe.norm_topk, stream);
                        CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, cfg.moe.n_active * sizeof(uint32_t),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, cfg.moe.n_active * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, hidden * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        if (fuse_shexp_graph) {
                            CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                            emit_shexp_ops(db, 1u);
                        }
                    });
                    if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
                }
            }

            // When F8_SPLIT_SHEXP=1, launch Shared Expert as a separate CUDA Graph
            if (!fuse_shexp_graph) {
                launch_or_capture(g1_shexp[il], [&] { emit_shexp_ops(db, 1u); });
            }

            // Kick WDDM immediately so GPU runs Mega-Graph concurrently with CPU shadow work!
            if ((db.is_linear && !pending_promotes.empty()) || (il == 0u && defer_ple)) {
                (void)cudaStreamQuery(stream);
            }
            // Hide deferred async promotions & Layer 1 Engram gather inside router_wait shadow!
            if (db.is_linear) flush_pending_promotes();
            if (il == 0u && defer_ple) {
                Timer t_engram;
                gather_ple_single(token_id);
                ple_pending = true;
                if (profile_enabled) prof_engram_ms += t_engram.ms();
            }

            // Wait for tiny router result (8 KB D2H)
            Timer t_rw;
            CUDA_OK(cudaEventSynchronize(router_ev));
            emb_copy_pending = false;
            if (profile_enabled) prof_router_wait_ms += t_rw.ms();

            // Partition active experts into VRAM-hits (fused 2-kernel GPU batch) vs RAM-misses (CPU)
            auto& mc = moe_cache[il];
            cu::GpuHitBatch gpu_batch;
            uint32_t cpu_ids[kMaxActiveExperts];
            float cpu_w[kMaxActiveExperts];
            uint32_t n_cpu = 0;
            uint8_t slot_hit_now[256] = {};

            for (uint32_t i = 0; i < cfg.moe.n_active; i++) {
                const uint32_t eid = h_top_idx[i];
                const float w = h_top_w[i];
                mc.freq[eid]++;
                int32_t slot = mc.n_slots > 0 ? mc.expert_to_slot[eid] : -1;
                if (slot >= 0) {
                    st.moe_hits++;
                    if (uint32_t(slot) < 256u) slot_hit_now[slot] = 1u;
                    gpu_batch.slot_off[gpu_batch.n_hits] = size_t(slot) * db.exp_total_bytes;
                    gpu_batch.weight[gpu_batch.n_hits] = w;
                    gpu_batch.n_hits++;
                } else {
                    st.moe_misses++;
                    cpu_ids[n_cpu] = eid;
                    cpu_w[n_cpu] = w;
                    n_cpu++;
                }
            }
            if (gpu_batch.n_hits > 0) {
                if (layer_prom_pending[il]) {
                    CUDA_OK(cudaStreamWaitEvent(stream, layer_prom_ev[il], 0));
                    layer_prom_pending[il] = false;
                }
                const void* d_x_preq = (hidden <= 8192u && (hidden & 31u) == 0u) ? d_cur_q8_1 : nullptr;
                cu::launch_moe_gpu_hits_fused(
                    mc.d_pool, gpu_batch,
                    b.ffn_gate_exps.type, db.exp_gate_bytes,
                    b.ffn_up_exps.type, db.exp_up_bytes,
                    b.ffn_down_exps.type,
                    d_cur, d_moe_act, d_sub_out,
                    hidden, cfg.moe.expert_ff, stream, d_x_preq);
            }
            // Force Windows WDDM command buffer flush so GPU runs shexp + gpu_moe CONCURRENTLY with CPU MoE!
            if (n_cpu > 0) (void)cudaStreamQuery(stream);

            // Compute CPU-miss experts across 8 AVX-512 cores IN PARALLEL with GPU!
            if (n_cpu > 0) {
                Timer t_cm;
                moe_cpu_experts_fused(cpu_ids, cpu_w, n_cpu,
                                      b.ffn_gate_exps.data, b.ffn_gate_exps.type,
                                      b.ffn_up_exps.data, b.ffn_up_exps.type,
                                      b.ffn_down_exps.data, b.ffn_down_exps.type,
                                      h_cur, h_cpu_y, hidden, cfg.moe.expert_ff,
                                      cpu_moe_act.data(), &pool, false);
                if (profile_enabled) prof_cpu_moe_ms += t_cm.ms();
                const bool can_chain_next = (il + 1 < cfg.n_layers) ||
                                            (il + 1 == cfg.n_layers && compute_logits && !logits_out);
                if (can_chain_next) {
                    prev_had_cpu = true;
                } else {
                    CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
                    cu::launch_hc_combine_add(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
                    prev_had_cpu = false;
                }

                // Deferred async copy_stream promotion (0 ms critical path, never evicts hit slots!)
                Timer t_pr;
                if (ecfg.enable_dynamic_cache && mc.n_slots > 0) {
                    const uint32_t lim = (mc.next_free_slot < mc.n_slots) ? 40u : ecfg.max_promotions_per_tok;
                    for (uint32_t ci = 0; ci < n_cpu && promotions_this_tok < lim; ci++) {
                        uint32_t eid = cpu_ids[ci];
                        if (mc.next_free_slot < mc.n_slots) {
                            const uint32_t sl = mc.next_free_slot++;
                            if (sl < 256u) slot_hit_now[sl] = 1u;
                            defer_promote_expert(il, eid, sl, false);
                            st.moe_promotions++;
                            promotions_this_tok++;
                        } else if (mc.freq[eid] >= 2) {
                            // Find coldest non-hit slot in this layer
                            uint32_t min_f = mc.freq[eid];
                            int32_t victim = -1;
                            for (uint32_t sl = 0; sl < mc.n_slots; sl++) {
                                if (sl < 256u && slot_hit_now[sl]) continue;
                                int32_t ce = mc.slot_to_expert[sl];
                                if (ce >= 0 && mc.freq[ce] < min_f) {
                                    min_f = mc.freq[ce];
                                    victim = int32_t(sl);
                                    if (min_f <= 1) break;
                                }
                            }
                            if (victim >= 0) {
                                if (uint32_t(victim) < 256u) slot_hit_now[victim] = 1u;
                                defer_promote_expert(il, eid, uint32_t(victim), false);
                                st.moe_promotions++;
                                promotions_this_tok++;
                            }
                        }
                    }
                }
                if (profile_enabled) prof_promote_ms += t_pr.ms();
            } else {
                // FFN HC combine (100% GPU hits!)
                cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                prev_had_cpu = false;
            }
        }

        if (mtp_ready && !prev_had_cpu && !saved_last_h) {
            CUDA_OK(cudaMemcpyAsync(d_last_h_trunk, d_res_hc, size_t(hc_dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
        }

        token_history.push_back(token_id);
        note_shortlist_token(token_id);
        pos++;
        maybe_decay_freq(1);

        if (!compute_logits) {
            if (all_vram_trunk) {
                CUDA_OK(cudaStreamSynchronize(stream));
                emb_copy_pending = false;
            }
            flush_pending_promotes();
            return -1;
        }

        // 3. Output HC mixer + Q6_K LM Head + Argmax on GPU (chained Mega-Graph!)
        Timer t_hd;
        if (!logits_out) {
            const bool chained = prev_had_cpu;
            cudaGraphExec_t& hslot = chained ? g1_head_chained : g1_head;
            launch_or_capture(hslot, [&] {
                if (chained) {
                    CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
                    cu::launch_hc_combine_add(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
                    if (mtp_ready) {
                        CUDA_OK(cudaMemcpyAsync(d_last_h_trunk, d_res_hc, size_t(hc_dim) * sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream));
                    }
                }
                run_hc_mix(d_output_hc, d_res_hc, d_cur, nullptr);
                gemv_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden);
                cu::launch_argmax(d_logits, d_argmax_id, cfg.vocab, stream);
                CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
            });
        } else {
            run_hc_mix(d_output_hc, d_res_hc, d_cur, nullptr);
            gemv_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden);
            cu::launch_argmax(d_logits, d_argmax_id, cfg.vocab, stream);
            CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(logits_out, d_logits, size_t(cfg.vocab) * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
        }
        // Flush any remaining deferred promotions on copy_stream overlapped with lm_head!
        flush_pending_promotes();
        CUDA_OK(cudaStreamSynchronize(stream));
        emb_copy_pending = false;
        if (profile_enabled && compute_logits) {
            prof_head_ms += t_hd.ms();
            prof_tokens++;
            if (prof_tokens % 32 == 0) {
                double n = double(prof_tokens);
                fprintf(stderr,
                        "[profile avg/tok over %llu] engram=%.2fms qsa=%.2fms router_wait=%.2fms cpu_moe=%.2fms promote=%.2fms lm_head=%.2fms\n",
                        (unsigned long long)prof_tokens,
                        prof_engram_ms / n, prof_qsa_ms / n, prof_router_wait_ms / n,
                        prof_cpu_moe_ms / n, prof_promote_ms / n, prof_head_ms / n);
            }
        }
        return *h_argmax_id;
    }

    // Batched forward pass for B tokens (1 <= B <= max_batch).
    // Used by BOTH chunked prefill (B=512 or 1024) and MTP speculative verify (B<=8)!
    // If compute_all_logits is true (requires B <= kMaxLogitsBatch), computes logits &
    // argmax for all B tokens into argmax_out[0..B-1] (and optional last_logits_out for all B).
    // Otherwise if compute_last_logits is true, computes logits only for token B-1.
    int32_t step_batch(const int32_t* toks, uint32_t B, bool compute_all_logits,
                       bool compute_last_logits, int32_t* argmax_out = nullptr,
                       float* logits_out = nullptr, bool save_spec_snaps = false,
                       bool want_topk64 = false) {
        if (B == 1) {
            int32_t id = step_token(toks[0], compute_all_logits || compute_last_logits, logits_out);
            if (argmax_out) argmax_out[0] = id;
            return id;
        }
        const ModelConfig& cfg = m.cfg;
        F8_CHECK(B <= max_batch, "step_batch: B > max_batch");
        F8_CHECK(pos + B <= ecfg.max_ctx, "Qwen4CudaEngine: sequence exceeded max_ctx");
        if (compute_all_logits) F8_CHECK(B <= kMaxLogitsBatch, "compute_all_logits requires B <= 8");
        if (save_spec_snaps) F8_CHECK(mtp_ready && B <= kMaxLogitsBatch, "save_spec_snaps requires mtp_ready and B <= 8");

        const uint32_t start_pos = pos;
        const uint32_t hidden = cfg.hidden;
        const uint32_t hc_cnt = cfg.hc.count;
        const uint32_t hc_dim = cfg.hc_dim();
        const uint32_t conv_dim = cfg.conv_dim();
        const uint32_t value_dim = cfg.value_dim();
        const uint32_t H_v = cfg.linear.n_v_heads;
        const uint32_t H_k = cfg.linear.n_k_heads;
        const uint32_t K_lin = cfg.linear.head_dim;
        const uint32_t H_q = cfg.sparse.n_heads;
        const uint32_t H_kv = cfg.sparse.n_kv_heads;
        const uint32_t D_sp = cfg.sparse.head_dim;
        const uint32_t kv_dim = H_kv * D_sp;
        const uint32_t idx_dim = cfg.sparse.indexer_head_dim;
        const uint32_t idx_h = cfg.sparse.indexer_heads;
        const uint32_t pool_sz = cfg.sparse.indexer_compress;
        const uint32_t max_k_pools = cfg.sparse.indexer_top_k / pool_sz;

        double bp_engram = 0, bp_attn = 0, bp_qsa = 0, bp_router = 0, bp_gmoe = 0, bp_cpu_moe = 0, bp_prom = 0, bp_tail = 0;
        Timer t_batch_all;

        // 1. Batch token embedding on CPU mmap -> pinned h_emb -> GPU + upload start_pos!
        // Wait on emb_ev (via dequant_toks_to_h_emb) before overwriting h_step_pos so
        // async multi-chunk prefill never races h_step_pos across chunks.
        dequant_toks_to_h_emb(toks, B);
        *h_step_pos = start_pos;
        CUDA_OK(cudaMemcpyAsync(d_step_pos, h_step_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_emb, h_emb, size_t(B) * hidden * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaEventRecord(emb_ev, stream));
        emb_copy_pending = true;
        cu::launch_hc_init_batch(d_emb, d_res_hc, hc_cnt, hidden, B, stream);

        // Defer Layer 1 Engram gather into Layer 0's router_wait shadow (0 ms critical path!)
        const bool defer_ple = cfg.ple.present && (cfg.n_layers > 1u) && !d_blocks[0].has_ple;
        bool ple_pending = false;
        if (cfg.ple.present && !defer_ple) {
            gather_ple_batch(toks, B, save_spec_snaps);
            ple_pending = true;
            if (profile_enabled && save_spec_snaps) bp_engram = t_batch_all.ms();
        }

        uint32_t lin_i = 0;
        uint32_t sp_i = 0;
        uint32_t promotions_this_batch = 0;
        auto& cpu_tasks = cpu_tasks_buf;
        if (cpu_tasks.capacity() < size_t(B) * cfg.moe.n_active) {
            cpu_tasks.reserve(size_t(B) * cfg.moe.n_active);
        }
        bool prev_had_cpu = false;
        bool saved_last_h = false;
        const bool use_gspec = (save_spec_snaps && B >= 2u && B <= kMaxLogitsBatch);
        const uint32_t gbi = use_gspec ? (B - 2u) : 0u;

        // 2. Trunk blocks 0..39
        for (uint32_t il = 0; il < cfg.n_layers; il++) {
            const auto& b = m.blocks[il];
            const auto& db = d_blocks[il];

            // Full-VRAM zero-sync path (B=2..8 MTP verify): 0 D2H copies, 0 router_ev syncs!
            if (all_vram_trunk && use_gspec) {
                const bool save_lh = (il + 1u == cfg.n_layers) && mtp_ready && compute_all_logits;
                if (db.is_linear) {
                    const uint32_t cur_lin = lin_i;
                    const bool do_ple = (db.has_ple && ple_pending);
                    launch_or_capture(g_spec_lin_allvram[gbi][il], [&] {
                        if (do_ple) {
                            CUDA_OK(cudaMemcpyAsync(d_ple_emb, h_ple_emb, size_t(B) * hidden * sizeof(float),
                                                    cudaMemcpyHostToDevice, stream));
                            const bool ple_soa = db.ple_key.soa_qs || db.ple_value.soa_qs;
                            if (ple_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                                cu::launch_quantize_q8_1(d_ple_emb, d_cur_q8_1, hidden, B, stream);
                            }
                            gemm_dt_preq(db.ple_key, d_cur_q8_1, d_ple_emb, d_ple_key, hc_dim, hidden, B);
                            gemm_dt_preq(db.ple_value, d_cur_q8_1, d_ple_emb, d_ple_val, hidden, hidden, B);
                            for (uint32_t t = 0; t < B; t++) {
                                cu::launch_ple_mix(d_ple_key + size_t(t) * hc_dim,
                                                   d_ple_val + size_t(t) * hidden,
                                                   db.ple_norm_key, db.ple_norm_query, db.ple_norm_conv, db.ple_conv1d,
                                                   d_ple_conv, d_res_hc + size_t(t) * hc_dim,
                                                   hc_cnt, hidden, cfg.ple.conv_kernel, cfg.ple.ngram_size,
                                                   cfg.rms_eps, stream);
                                if (t + 1 < B && t < kMaxSpecDepth) {
                                    CUDA_OK(cudaMemcpyAsync(d_ple_conv_snap[t], d_ple_conv,
                                                            ple_conv_floats * sizeof(float),
                                                            cudaMemcpyDeviceToDevice, stream));
                                }
                            }
                        }
                        run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                        const bool gdn_soa = db.attn_qkv_gate.soa_qs || db.ssm_beta_alpha.soa_qs;
                        if (gdn_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                            cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                        }
                        gemm_dt_preq(db.attn_qkv_gate, d_cur_q8_1, d_cur, d_gdn_proj, conv_dim + value_dim, hidden, B);
                        cu::launch_gdn_conv_silu_batch(
                            d_gdn_proj, db.ssm_conv1d, d_gdn_conv[cur_lin],
                            d_gdn_qkv, conv_dim, conv_dim + value_dim,
                            cfg.linear.conv_kernel, B, stream,
                            d_gdn_conv_snaps[cur_lin], gdn_conv_floats);
                        gemm_dt_preq(db.ssm_beta_alpha, d_cur_q8_1, d_cur, d_gdn_ba, 2 * H_v, hidden, B);
                        if (B >= 3) {
                            CUDA_OK(cudaMemcpyAsync(d_gdn_qkv_save[cur_lin], d_gdn_qkv + conv_dim,
                                                    size_t(B - 2) * conv_dim * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, stream));
                            CUDA_OK(cudaMemcpyAsync(d_gdn_ba_save[cur_lin], d_gdn_ba + 2 * H_v,
                                                    size_t(B - 2) * 2 * H_v * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, stream));
                        }
                        cu::launch_gdn_recurrent_gated_batch(
                            d_gdn_qkv, d_gdn_proj, conv_dim + value_dim, conv_dim,
                            d_gdn_ba, db.ssm_dt_bias, db.ssm_a, db.ssm_norm,
                            d_gdn_S[cur_lin], d_gdn_att, H_k, H_v, K_lin, B, cfg.rms_eps, stream,
                            d_gdn_S_snap0[cur_lin], nullptr);
                        gemm_dt(db.ssm_out, d_gdn_att, d_sub_out, hidden, value_dim, B);
                        cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                        emit_allvram_ffn_ops(il, B, save_lh);
                    });
                    if (do_ple) ple_pending = false;
                    lin_i++;
                } else if (db.idx_k_proj.ptr && db.idx_q_proj.ptr && D_sp == 256u && H_q == H_kv * 8u) {
                    const uint32_t cur_sp = sp_i;
                    const uint32_t end_tok = start_pos + B;
                    const bool fits_direct = (end_tok <= gpu_kv_cap) && ((end_tok / pool_sz) <= max_k_pools);
                    if (fits_direct) {
                        launch_or_capture(g_spec_qsa_direct_allvram[gbi][cur_sp], [&] {
                            run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                            const bool qsa_soa = db.idx_k_proj.soa_qs || db.attn_q.soa_qs ||
                                                 db.attn_k.soa_qs || db.attn_v.soa_qs;
                            if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                                cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                            }
                            gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                            cu::launch_qsa_idx_tail_update_batch(
                                d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                                d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                                d_idx_tail_snaps[cur_sp], size_t(pool_sz) * idx_dim,
                                0u, B, idx_dim, pool_sz, cfg.sparse.rotary_dim,
                                cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                            gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                            gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                            gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                            cu::launch_qsa_qk_norm_rope_batch(
                                d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                                H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                                0, B, cfg.rms_eps, stream, d_step_pos);
                            launch_quantize_kv_direct_dp(
                                d_sp_k, d_sp_v, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                                d_step_pos, kv_dim, B, stream);
                            launch_qsa_attn_kv_causal_batch(
                                d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                                d_sp_att, 0u, B, H_q, H_kv, D_sp, stream, d_step_pos);
                            gemm_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp, B);
                            cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                            emit_allvram_ffn_ops(il, B, save_lh);
                        });
                    } else {
                        if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                        ensure_kv_pages_mapped(cur_sp, start_pos + B - 1);
                        launch_or_capture(g_spec_qsa_sparse_allvram[gbi][cur_sp], [&] {
                            run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                            const bool qsa_soa = db.idx_k_proj.soa_qs || db.idx_q_proj.soa_qs ||
                                                 db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                            if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                                cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                            }
                            gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                            gemm_dt_preq(db.idx_q_proj, d_cur_q8_1, d_cur, d_idx_q, idx_h * idx_dim, hidden, B);
                            cu::launch_qsa_idx_tail_update_batch(
                                d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                                d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                                d_idx_tail_snaps[cur_sp], size_t(pool_sz) * idx_dim,
                                0u, B, idx_dim, pool_sz, cfg.sparse.rotary_dim,
                                cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                            cu::launch_qsa_indexer_score_and_topk_union_gpu(
                                d_idx_q, db.idx_q_norm, d_idx_pool_q8[cur_sp], d_idx_scores,
                                max_pools, 0u, 0u, pool_sz, B,
                                idx_h, idx_dim, cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps,
                                max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                                d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                                d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                                d_u_info, stream, d_step_pos);
                            CUDA_OK(cudaEventRecord(qsa_ev, stream));

                            CUDA_OK(cudaStreamWaitEvent(copy_stream, qsa_ev, 0));
                            cu::launch_qsa_cache_plan_and_gather_hist(
                                d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                                d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                                d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                                d_kv_cache_tags[cur_sp], kv_cache_n_pools,
                                B * max_k_pools, 0u, pool_sz, uint32_t(kv_row_bytes), copy_stream, d_step_pos);
                            CUDA_OK(cudaEventRecord(qsa_copy_ev, copy_stream));

                            gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                            gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                            gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                            cu::launch_qsa_qk_norm_rope_batch(
                                d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                                H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                                0, B, cfg.rms_eps, stream, d_step_pos);
                            launch_quantize_kv_to_paged(
                                d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                                0u, kv_dim, B, stream, d_step_pos);

                            CUDA_OK(cudaStreamWaitEvent(stream, qsa_copy_ev, 0));
                            cu::launch_qsa_gather_mapped_tail(
                                d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                                d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                                0u, pool_sz, uint32_t(kv_row_bytes), stream, d_step_pos);
                            launch_qsa_attn_kv_indexed(
                                d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                                d_qsa_map, max_sel_cap, d_qsa_nsel,
                                d_sp_att, B, H_q, H_kv, D_sp, stream);
                            gemm_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp, B);
                            cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                            emit_allvram_ffn_ops(il, B, save_lh);
                        });
                    }
                    sp_i++;
                } else {
                    const uint32_t cur_sp = sp_i;
                    const bool preq_qsa = (db.idx_k_proj.soa_qs || db.idx_q_proj.soa_qs ||
                                           db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs) &&
                                          (hidden <= 8192u) && ((hidden & 31u) == 0u);
                    launch_or_capture(g_spec_qsa_hc[gbi][cur_sp], [&] {
                        run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                        if (preq_qsa) cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                        if (db.idx_k_proj.ptr) gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                        if (db.idx_q_proj.ptr) gemm_dt_preq(db.idx_q_proj, d_cur_q8_1, d_cur, d_idx_q, idx_h * idx_dim, hidden, B);
                    });
                    if (db.idx_k_proj.ptr) {
                        cu::launch_qsa_idx_tail_update_batch(
                            d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                            d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                            d_idx_tail_snaps[cur_sp], size_t(pool_sz) * idx_dim,
                            start_pos, B, idx_dim, pool_sz, cfg.sparse.rotary_dim,
                            cfg.sparse.rope_theta, cfg.rms_eps, stream);
                    }
                    const uint32_t end_tok = start_pos + B;
                    const bool fits_direct = (end_tok <= gpu_kv_cap) &&
                                             ((end_tok / pool_sz) <= max_k_pools || !db.idx_q_proj.ptr);
                    if (fits_direct) {
                        launch_or_capture(g_spec_qsa_qkv[gbi][cur_sp], [&] {
                            gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                            gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                            gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                        });
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            int32_t(start_pos), B, cfg.rms_eps, stream);
                        if (is_q4_kv) {
                            cu::launch_quantize_q4_0(
                                d_sp_k, d_k_direct_q8[cur_sp] + size_t(start_pos) * kv_row_bytes,
                                B * kv_dim, stream);
                            cu::launch_quantize_q4_0(
                                d_sp_v, d_v_direct_q8[cur_sp] + size_t(start_pos) * kv_row_bytes,
                                B * kv_dim, stream);
                        } else {
                            cu::launch_quantize_q8_0(
                                d_sp_k, d_k_direct_q8[cur_sp] + size_t(start_pos) * kv_row_bytes,
                                B * kv_dim, stream);
                            cu::launch_quantize_q8_0(
                                d_sp_v, d_v_direct_q8[cur_sp] + size_t(start_pos) * kv_row_bytes,
                                B * kv_dim, stream);
                        }
                        launch_qsa_attn_kv_causal_batch(
                            d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_sp_att, start_pos, B, H_q, H_kv, D_sp, stream);
                    } else if (db.idx_q_proj.ptr) {
                        if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                        ensure_kv_pages_mapped(cur_sp, start_pos + B - 1);
                        const uint32_t max_np = (start_pos + B) / pool_sz;
                        const uint32_t hist_pool_lim = start_pos / pool_sz;
                        const uint32_t max_u = std::min<uint32_t>(max_np, B * max_k_pools);
                        cu::launch_qsa_indexer_score_and_topk_union_gpu(
                            d_idx_q, db.idx_q_norm, d_idx_pool_q8[cur_sp], d_idx_scores,
                            max_pools, max_np, start_pos, pool_sz, B,
                            idx_h, idx_dim, cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps,
                            max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                            d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                            d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                            d_u_info, stream);
                        CUDA_OK(cudaEventRecord(qsa_ev, stream));
                        CUDA_OK(cudaStreamWaitEvent(copy_stream, qsa_ev, 0));
                        cu::launch_qsa_cache_plan_and_gather_hist(
                            d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_kv_cache_tags[cur_sp], kv_cache_n_pools,
                            max_u, hist_pool_lim, pool_sz, uint32_t(kv_row_bytes), copy_stream);
                        CUDA_OK(cudaEventRecord(qsa_copy_ev, copy_stream));
                        (void)cudaStreamQuery(copy_stream);
                        launch_or_capture(g_spec_qsa_qkv[gbi][cur_sp], [&] {
                            gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                            gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                            gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                        });
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            int32_t(start_pos), B, cfg.rms_eps, stream);
                        launch_quantize_kv_to_paged(
                            d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            start_pos, kv_dim, B, stream);
                        CUDA_OK(cudaStreamWaitEvent(stream, qsa_copy_ev, 0));
                        cu::launch_qsa_gather_mapped_tail(
                            d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            hist_pool_lim, pool_sz, uint32_t(kv_row_bytes), stream);
                        launch_qsa_attn_kv_indexed(
                            d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                            d_qsa_map, max_sel_cap, d_qsa_nsel,
                            d_sp_att, B, H_q, H_kv, D_sp, stream);
                    } else {
                        if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                        ensure_kv_pages_mapped(cur_sp, start_pos + B - 1);
                        launch_or_capture(g_spec_qsa_qkv[gbi][cur_sp], [&] {
                            gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                            gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                            gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                        });
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            int32_t(start_pos), B, cfg.rms_eps, stream);
                        launch_quantize_kv_to_paged(
                            d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            start_pos, kv_dim, B, stream);
                        CUDA_OK(cudaStreamSynchronize(stream));
                        for (uint32_t t = 0; t < B; t++) {
                            const uint32_t n_sel = std::min(start_pos + t + 1, max_sel_cap);
                            for (uint32_t j = 0; j < n_sel; j++) {
                                const size_t doff = size_t(j) * kv_row_bytes;
                                copy_kv_row_to_host(cur_sp, j, h_k_sel_q8 + doff, h_v_sel_q8 + doff);
                            }
                            CUDA_OK(cudaMemcpyAsync(d_k_sel_q8, h_k_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                    cudaMemcpyHostToDevice, stream));
                            CUDA_OK(cudaMemcpyAsync(d_v_sel_q8, h_v_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                    cudaMemcpyHostToDevice, stream));
                            launch_qsa_attn_kv(d_sp_q + size_t(t) * H_q * D_sp,
                                               d_sp_gate + size_t(t) * H_q * D_sp,
                                               d_k_sel_q8, d_v_sel_q8,
                                               d_sp_att + size_t(t) * H_q * D_sp,
                                               n_sel, H_q, H_kv, D_sp, stream);
                        }
                    }
                    launch_or_capture(g_spec_qsa_ffn_allvram[gbi][il], [&] {
                        gemm_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp, B);
                        cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                        emit_allvram_ffn_ops(il, B, save_lh);
                    });
                    sp_i++;
                }
                if (il == 0u && defer_ple) {
                    (void)cudaStreamQuery(stream);
                    Timer t_ple;
                    gather_ple_batch(toks, B, save_spec_snaps);
                    ple_pending = true;
                    if (profile_enabled && save_spec_snaps) bp_engram += t_ple.ms();
                }
                st.moe_hits += size_t(B) * cfg.moe.n_active;
                if (save_lh) saved_last_h = true;
                continue;
            }

            // Non-graphed PLE (prefill B > 4 only; for B in {2,3,4} PLE is fused inside g_spec_gdn[1]!)
            if (!use_gspec && db.has_ple && ple_pending) {
                CUDA_OK(cudaMemcpyAsync(d_ple_emb, h_ple_emb, size_t(B) * hidden * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
                CUDA_OK(cudaEventRecord(ple_ev, stream));
                ple_copy_pending = true;
                if (B <= kMaxLogitsBatch && (db.ple_key.soa_qs || db.ple_value.soa_qs) &&
                    hidden <= 8192u && (hidden & 31u) == 0u) {
                    cu::launch_quantize_q8_1(d_ple_emb, d_cur_q8_1, hidden, B, stream);
                    gemm_dt_preq(db.ple_key, d_cur_q8_1, d_ple_emb, d_ple_key, hc_dim, hidden, B);
                    gemm_dt_preq(db.ple_value, d_cur_q8_1, d_ple_emb, d_ple_val, hidden, hidden, B);
                } else {
                    gemm_dt(db.ple_key, d_ple_emb, d_ple_key, hc_dim, hidden, B);
                    gemm_dt(db.ple_value, d_ple_emb, d_ple_val, hidden, hidden, B);
                }
                if (B > 1u && !save_spec_snaps) {
                    cu::launch_ple_mix_batch(
                        d_ple_key, d_ple_val,
                        db.ple_norm_key, db.ple_norm_query, db.ple_norm_conv, db.ple_conv1d,
                        d_ple_conv, d_res_hc,
                        hc_cnt, hidden, cfg.ple.conv_kernel, cfg.ple.ngram_size,
                        B, cfg.rms_eps, stream);
                } else {
                    for (uint32_t t = 0; t < B; t++) {
                        cu::launch_ple_mix(d_ple_key + size_t(t) * hc_dim,
                                           d_ple_val + size_t(t) * hidden,
                                           db.ple_norm_key, db.ple_norm_query, db.ple_norm_conv, db.ple_conv1d,
                                           d_ple_conv, d_res_hc + size_t(t) * hc_dim,
                                           hc_cnt, hidden, cfg.ple.conv_kernel, cfg.ple.ngram_size,
                                           cfg.rms_eps, stream);
                        if (save_spec_snaps && t + 1 < B && t < kMaxSpecDepth) {
                            CUDA_OK(cudaMemcpyAsync(d_ple_conv_snap[t], d_ple_conv,
                                                    ple_conv_floats * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                }
                ple_pending = false;
            }

            // Attention HC mix + Attention + FFN router (ALL 40/40 layers = 1 Mega-Graph for B in {2,3,4}!)
            Timer t_ba;
            if (use_gspec && db.is_linear) {
                const uint32_t cur_lin = lin_i;
                const bool chained = prev_had_cpu;
                const bool do_ple = (db.has_ple && ple_pending);
                prev_had_cpu = false;
                cudaGraphExec_t& gslot = chained ? g_spec_gdn_chained[gbi][il] : g_spec_gdn_pre[gbi][il];
                launch_or_capture(gslot, [&] {
                    if (chained) {
                        CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, size_t(B) * hidden * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        cu::launch_hc_combine_add_batch(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, B, stream);
                    }
                    if (do_ple) {
                        CUDA_OK(cudaMemcpyAsync(d_ple_emb, h_ple_emb, size_t(B) * hidden * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        const bool ple_soa = db.ple_key.soa_qs || db.ple_value.soa_qs;
                        if (ple_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                            cu::launch_quantize_q8_1(d_ple_emb, d_cur_q8_1, hidden, B, stream);
                        }
                        gemm_dt_preq(db.ple_key, d_cur_q8_1, d_ple_emb, d_ple_key, hc_dim, hidden, B);
                        gemm_dt_preq(db.ple_value, d_cur_q8_1, d_ple_emb, d_ple_val, hidden, hidden, B);
                        for (uint32_t t = 0; t < B; t++) {
                            cu::launch_ple_mix(d_ple_key + size_t(t) * hc_dim,
                                               d_ple_val + size_t(t) * hidden,
                                               db.ple_norm_key, db.ple_norm_query, db.ple_norm_conv, db.ple_conv1d,
                                               d_ple_conv, d_res_hc + size_t(t) * hc_dim,
                                               hc_cnt, hidden, cfg.ple.conv_kernel, cfg.ple.ngram_size,
                                               cfg.rms_eps, stream);
                            if (t + 1 < B && t < kMaxSpecDepth) {
                                CUDA_OK(cudaMemcpyAsync(d_ple_conv_snap[t], d_ple_conv,
                                                        ple_conv_floats * sizeof(float),
                                                        cudaMemcpyDeviceToDevice, stream));
                            }
                        }
                    }
                    run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                    const bool gdn_soa = db.attn_qkv_gate.soa_qs || db.ssm_beta_alpha.soa_qs;
                    if (gdn_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                        cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                    }
                    gemm_dt_preq(db.attn_qkv_gate, d_cur_q8_1, d_cur, d_gdn_proj, conv_dim + value_dim, hidden, B);
                    cu::launch_gdn_conv_silu_batch(
                        d_gdn_proj, db.ssm_conv1d, d_gdn_conv[cur_lin],
                        d_gdn_qkv, conv_dim, conv_dim + value_dim,
                        cfg.linear.conv_kernel, B, stream,
                        d_gdn_conv_snaps[cur_lin], gdn_conv_floats);
                    gemm_dt_preq(db.ssm_beta_alpha, d_cur_q8_1, d_cur, d_gdn_ba, 2 * H_v, hidden, B);
                    if (B >= 3) {
                        CUDA_OK(cudaMemcpyAsync(d_gdn_qkv_save[cur_lin], d_gdn_qkv + conv_dim,
                                                size_t(B - 2) * conv_dim * sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream));
                        CUDA_OK(cudaMemcpyAsync(d_gdn_ba_save[cur_lin], d_gdn_ba + 2 * H_v,
                                                size_t(B - 2) * 2 * H_v * sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream));
                    }
                    cu::launch_gdn_recurrent_gated_batch(
                        d_gdn_qkv, d_gdn_proj, conv_dim + value_dim, conv_dim,
                        d_gdn_ba, db.ssm_dt_bias, db.ssm_a, db.ssm_norm,
                        d_gdn_S[cur_lin], d_gdn_att, H_k, H_v, K_lin, B, cfg.rms_eps, stream,
                        d_gdn_S_snap0[cur_lin], nullptr);
                    gemm_dt(db.ssm_out, d_gdn_att, d_sub_out, hidden, value_dim, B);
                    cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                    run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
                    gemm_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden, B);
                    cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                               cfg.moe.n_experts, cfg.moe.n_active,
                                               cfg.moe.norm_topk, B, stream);
                    CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, size_t(B) * cfg.moe.n_active * sizeof(uint32_t),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, size_t(B) * cfg.moe.n_active * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, size_t(B) * hidden * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    if (fuse_shexp_graph) {
                        CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                        emit_shexp_ops(db, B);
                    }
                });
                if (do_ple) ple_pending = false;
                lin_i++;
                if (profile_enabled && save_spec_snaps) bp_attn += t_ba.ms();
                if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
            } else if (use_gspec && !db.is_linear && db.idx_k_proj.ptr && db.idx_q_proj.ptr &&
                       D_sp == 256u && H_q == H_kv * 8u) {
                // 100% GRAPHED SPARSE LAYER (1 single cudaGraphLaunch for BOTH 0K-2K direct AND 2K-256K multi-stream!)
                const uint32_t cur_sp = sp_i;
                const uint32_t end_tok = start_pos + B;
                const bool fits_direct = (end_tok <= gpu_kv_cap) && ((end_tok / pool_sz) <= max_k_pools);
                const bool chained = prev_had_cpu;
                prev_had_cpu = false;

                if (fits_direct) {
                    cudaGraphExec_t& gslot = chained ? g_spec_qsa_direct_chained[gbi][cur_sp]
                                                     : g_spec_qsa_direct[gbi][cur_sp];
                    launch_or_capture(gslot, [&] {
                        if (chained) {
                            CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, size_t(B) * hidden * sizeof(float),
                                                    cudaMemcpyHostToDevice, stream));
                            cu::launch_hc_combine_add_batch(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, B, stream);
                        }
                        run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                        const bool qsa_soa = db.idx_k_proj.soa_qs || db.attn_q.soa_qs ||
                                             db.attn_k.soa_qs || db.attn_v.soa_qs;
                        if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                            cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                        }
                        gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                        cu::launch_qsa_idx_tail_update_batch(
                            d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                            d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                            d_idx_tail_snaps[cur_sp], size_t(pool_sz) * idx_dim,
                            0u, B, idx_dim, pool_sz, cfg.sparse.rotary_dim,
                            cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            0, B, cfg.rms_eps, stream, d_step_pos);
                        launch_quantize_kv_direct_dp(
                            d_sp_k, d_sp_v, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_step_pos, kv_dim, B, stream);
                        launch_qsa_attn_kv_causal_batch(
                            d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_sp_att, 0u, B, H_q, H_kv, D_sp, stream, d_step_pos);
                        gemm_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp, B);
                        cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                        run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
                        gemm_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden, B);
                        cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                                   cfg.moe.n_experts, cfg.moe.n_active,
                                                   cfg.moe.norm_topk, B, stream);
                        CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, size_t(B) * cfg.moe.n_active * sizeof(uint32_t),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, size_t(B) * cfg.moe.n_active * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, size_t(B) * hidden * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        if (fuse_shexp_graph) {
                            CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                            emit_shexp_ops(db, B);
                        }
                    });
                } else {
                    if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                    ensure_kv_pages_mapped(cur_sp, start_pos + B - 1);
                    cudaGraphExec_t& gslot = chained ? g_spec_qsa_sparse_chained[gbi][cur_sp]
                                                     : g_spec_qsa_sparse[gbi][cur_sp];
                    launch_or_capture(gslot, [&] {
                        if (chained) {
                            CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, size_t(B) * hidden * sizeof(float),
                                                    cudaMemcpyHostToDevice, stream));
                            cu::launch_hc_combine_add_batch(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, B, stream);
                        }
                        run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                        const bool qsa_soa = db.idx_k_proj.soa_qs || db.idx_q_proj.soa_qs ||
                                             db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                        if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                            cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                        }
                        gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                        gemm_dt_preq(db.idx_q_proj, d_cur_q8_1, d_cur, d_idx_q, idx_h * idx_dim, hidden, B);
                        cu::launch_qsa_idx_tail_update_batch(
                            d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                            d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                            d_idx_tail_snaps[cur_sp], size_t(pool_sz) * idx_dim,
                            0u, B, idx_dim, pool_sz, cfg.sparse.rotary_dim,
                            cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                        cu::launch_qsa_indexer_score_and_topk_union_gpu(
                            d_idx_q, db.idx_q_norm, d_idx_pool_q8[cur_sp], d_idx_scores,
                            max_pools, 0u, 0u, pool_sz, B,
                            idx_h, idx_dim, cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps,
                            max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                            d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                            d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                            d_u_info, stream, d_step_pos);
                        CUDA_OK(cudaEventRecord(qsa_ev, stream));

                        CUDA_OK(cudaStreamWaitEvent(copy_stream, qsa_ev, 0));
                        cu::launch_qsa_cache_plan_and_gather_hist(
                            d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_kv_cache_tags[cur_sp], kv_cache_n_pools,
                            B * max_k_pools, 0u, pool_sz, uint32_t(kv_row_bytes), copy_stream, d_step_pos);
                        CUDA_OK(cudaEventRecord(qsa_copy_ev, copy_stream));

                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            0, B, cfg.rms_eps, stream, d_step_pos);
                        launch_quantize_kv_to_paged(
                            d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            0u, kv_dim, B, stream, d_step_pos);

                        CUDA_OK(cudaStreamWaitEvent(stream, qsa_copy_ev, 0));
                        cu::launch_qsa_gather_mapped_tail(
                            d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            0u, pool_sz, uint32_t(kv_row_bytes), stream, d_step_pos);
                        launch_qsa_attn_kv_indexed(
                            d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                            d_qsa_map, max_sel_cap, d_qsa_nsel,
                            d_sp_att, B, H_q, H_kv, D_sp, stream);
                        gemm_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp, B);
                        cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                        run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
                        gemm_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden, B);
                        cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                                   cfg.moe.n_experts, cfg.moe.n_active,
                                                   cfg.moe.norm_topk, B, stream);
                        CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, size_t(B) * cfg.moe.n_active * sizeof(uint32_t),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, size_t(B) * cfg.moe.n_active * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, size_t(B) * hidden * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        if (fuse_shexp_graph) {
                            CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                            emit_shexp_ops(db, B);
                        }
                    });
                }
                sp_i++;
                if (profile_enabled && save_spec_snaps) bp_attn += t_ba.ms();
                if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
            } else {
                if (db.is_linear) {
                    run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                    const bool preq_gdn = (B <= kMaxLogitsBatch) &&
                                          (db.attn_qkv_gate.soa_qs || db.ssm_beta_alpha.soa_qs) &&
                                          (hidden <= 8192u) && ((hidden & 31u) == 0u);
                    if (preq_gdn) {
                        cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                        gemm_dt_preq(db.attn_qkv_gate, d_cur_q8_1, d_cur, d_gdn_proj, conv_dim + value_dim, hidden, B);
                    } else {
                        gemm_dt(db.attn_qkv_gate, d_cur, d_gdn_proj, conv_dim + value_dim, hidden, B);
                    }
                    cu::launch_gdn_conv_silu_batch(
                        d_gdn_proj, db.ssm_conv1d, d_gdn_conv[lin_i],
                        d_gdn_qkv, conv_dim, conv_dim + value_dim,
                        cfg.linear.conv_kernel, B, stream,
                        save_spec_snaps ? d_gdn_conv_snaps[lin_i] : nullptr,
                        save_spec_snaps ? gdn_conv_floats : 0u);
                    if (preq_gdn) {
                        gemm_dt_preq(db.ssm_beta_alpha, d_cur_q8_1, d_cur, d_gdn_ba, 2 * H_v, hidden, B);
                    } else {
                        gemm_dt(db.ssm_beta_alpha, d_cur, d_gdn_ba, 2 * H_v, hidden, B);
                    }
                    if (save_spec_snaps && B >= 3) {
                        CUDA_OK(cudaMemcpyAsync(d_gdn_qkv_save[lin_i], d_gdn_qkv + conv_dim,
                                                size_t(B - 2) * conv_dim * sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream));
                        CUDA_OK(cudaMemcpyAsync(d_gdn_ba_save[lin_i], d_gdn_ba + 2 * H_v,
                                                size_t(B - 2) * 2 * H_v * sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream));
                    }
                    cu::launch_gdn_recurrent_gated_batch(
                        d_gdn_qkv, d_gdn_proj, conv_dim + value_dim, conv_dim,
                        d_gdn_ba, db.ssm_dt_bias, db.ssm_a, db.ssm_norm,
                        d_gdn_S[lin_i], d_gdn_att, H_k, H_v, K_lin, B, cfg.rms_eps, stream,
                        save_spec_snaps ? d_gdn_S_snap0[lin_i] : nullptr, nullptr);
                    gemm_dt(db.ssm_out, d_gdn_att, d_sub_out, hidden, value_dim, B);
                    lin_i++;
                } else {
                    const bool preq_qsa = (B <= kMaxLogitsBatch) &&
                                          (db.idx_k_proj.soa_qs || db.idx_q_proj.soa_qs ||
                                           db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs) &&
                                          (hidden <= 8192u) && ((hidden & 31u) == 0u);
                    if (use_gspec) {
                        const bool chained = prev_had_cpu;
                        prev_had_cpu = false;
                        cudaGraphExec_t& gslot = chained ? g_spec_qsa_hc_chained[gbi][sp_i] : g_spec_qsa_hc[gbi][sp_i];
                        launch_or_capture(gslot, [&] {
                            if (chained) {
                                CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, size_t(B) * hidden * sizeof(float),
                                                        cudaMemcpyHostToDevice, stream));
                                cu::launch_hc_combine_add_batch(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, B, stream);
                            }
                            run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                            if (preq_qsa) {
                                cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                            }
                            if (db.idx_k_proj.ptr) {
                                gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                            }
                            if (db.idx_q_proj.ptr) {
                                gemm_dt_preq(db.idx_q_proj, d_cur_q8_1, d_cur, d_idx_q, idx_h * idx_dim, hidden, B);
                            }
                        });
                    } else {
                        run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                        if (preq_qsa) {
                            cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                        }
                        if (db.idx_k_proj.ptr) {
                            if (preq_qsa) gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                            else gemm_dt(db.idx_k_proj, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                        }
                    }
                    if (db.idx_k_proj.ptr) {
                        cu::launch_qsa_idx_tail_update_batch(
                            d_idx_k_raw, d_idx_raw_tail[sp_i], db.idx_k_norm,
                            d_idx_pool_q8[sp_i], idx_pool_row_bytes,
                            save_spec_snaps ? d_idx_tail_snaps[sp_i] : nullptr,
                            save_spec_snaps ? (size_t(pool_sz) * idx_dim) : 0u,
                            start_pos, B, idx_dim, pool_sz, cfg.sparse.rotary_dim,
                            cfg.sparse.rope_theta, cfg.rms_eps, stream);
                    }

                    auto emit_qsa_qkv = [&] {
                        if (use_gspec) {
                            launch_or_capture(g_spec_qsa_qkv[gbi][sp_i], [&] {
                                gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                                gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                                gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                            });
                        } else if (preq_qsa) {
                            gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                            gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                            gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                        } else {
                            gemm_dt(db.attn_q, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                            gemm_dt(db.attn_k, d_cur, d_sp_k, kv_dim, hidden, B);
                            gemm_dt(db.attn_v, d_cur, d_sp_v, kv_dim, hidden, B);
                        }
                    };

                    const uint32_t end_tok = start_pos + B;
                    const bool fits_direct = (end_tok <= gpu_kv_cap) &&
                                             ((end_tok / pool_sz) <= max_k_pools || !db.idx_q_proj.ptr);
                    if (fits_direct) {
                        emit_qsa_qkv();
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            int32_t(start_pos), B, cfg.rms_eps, stream);
                        if (is_q4_kv) {
                            cu::launch_quantize_q4_0(
                                d_sp_k, d_k_direct_q8[sp_i] + size_t(start_pos) * kv_row_bytes,
                                B * kv_dim, stream);
                            cu::launch_quantize_q4_0(
                                d_sp_v, d_v_direct_q8[sp_i] + size_t(start_pos) * kv_row_bytes,
                                B * kv_dim, stream);
                        } else {
                            cu::launch_quantize_q8_0(
                                d_sp_k, d_k_direct_q8[sp_i] + size_t(start_pos) * kv_row_bytes,
                                B * kv_dim, stream);
                            cu::launch_quantize_q8_0(
                                d_sp_v, d_v_direct_q8[sp_i] + size_t(start_pos) * kv_row_bytes,
                                B * kv_dim, stream);
                        }
                        launch_qsa_attn_kv_causal_batch(
                            d_sp_q, d_sp_gate, d_k_direct_q8[sp_i], d_v_direct_q8[sp_i],
                            d_sp_att, start_pos, B, H_q, H_kv, D_sp, stream);
                    } else if (db.idx_q_proj.ptr && B <= kMaxLogitsBatch) {
                        // OVERLAPPED 100% GPU-Autonomous 256K QSA for MTP verify (B <= 8):
                        //   1) Fused Score+Histogram + Top-K/Union -> record qsa_ev
                        //   2) copy_stream runs VRAM pool-cache plan + gather_hist CONCURRENTLY with attn_q/k/v!
                        //   3) stream runs attn_q/k/v + qk_norm_rope + quantize_to_paged -> wait qsa_copy_ev -> tail + GQA-8!
                        if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                        ensure_kv_pages_mapped(sp_i, start_pos + B - 1);
                        if (!use_gspec) {
                            if (preq_qsa) gemm_dt_preq(db.idx_q_proj, d_cur_q8_1, d_cur, d_idx_q, idx_h * idx_dim, hidden, B);
                            else gemm_dt(db.idx_q_proj, d_cur, d_idx_q, idx_h * idx_dim, hidden, B);
                        }
                        const uint32_t max_np = (start_pos + B) / pool_sz;
                        const uint32_t hist_pool_lim = start_pos / pool_sz;
                        const uint32_t max_u = std::min<uint32_t>(max_np, B * max_k_pools);
                        cu::launch_qsa_indexer_score_and_topk_union_gpu(
                            d_idx_q, db.idx_q_norm, d_idx_pool_q8[sp_i], d_idx_scores,
                            max_pools, max_np, start_pos, pool_sz, B,
                            idx_h, idx_dim, cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps,
                            max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                            d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                            d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                            d_u_info, stream);
                        CUDA_OK(cudaEventRecord(qsa_ev, stream));

                        CUDA_OK(cudaStreamWaitEvent(copy_stream, qsa_ev, 0));
                        cu::launch_qsa_cache_plan_and_gather_hist(
                            d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            d_k_direct_q8[sp_i], d_v_direct_q8[sp_i],
                            d_kv_cache_tags[sp_i], kv_cache_n_pools,
                            max_u, hist_pool_lim, pool_sz, uint32_t(kv_row_bytes), copy_stream);
                        CUDA_OK(cudaEventRecord(qsa_copy_ev, copy_stream));
                        (void)cudaStreamQuery(copy_stream);

                        emit_qsa_qkv();
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            int32_t(start_pos), B, cfg.rms_eps, stream);
                        launch_quantize_kv_to_paged(
                            d_sp_k, d_sp_v, d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                            start_pos, kv_dim, B, stream);

                        CUDA_OK(cudaStreamWaitEvent(stream, qsa_copy_ev, 0));
                        cu::launch_qsa_gather_mapped_tail(
                            d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            hist_pool_lim, pool_sz, uint32_t(kv_row_bytes), stream);
                        launch_qsa_attn_kv_indexed(
                            d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                            d_qsa_map, max_sel_cap, d_qsa_nsel,
                            d_sp_att, B, H_q, H_kv, D_sp, stream);
                    } else {
                        // 100% GPU-Autonomous 256K QSA for large-batch prefill (B <= max_batch) or no-indexer test
                        if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                        ensure_kv_pages_mapped(sp_i, start_pos + B - 1);
                        emit_qsa_qkv();
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            int32_t(start_pos), B, cfg.rms_eps, stream);
                        launch_quantize_kv_to_paged(
                            d_sp_k, d_sp_v, d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                            start_pos, kv_dim, B, stream);
                        if (db.idx_q_proj.ptr) {
                            gemm_dt(db.idx_q_proj, d_cur, d_idx_q, idx_h * idx_dim, hidden, B);
                            if (all_kv_pages_vram(sp_i, start_pos + B - 1) &&
                                D_sp == 256u && H_q == H_kv * 8u && idx_h == 4u && idx_dim == 128u) {
                                cu::launch_qsa_prefill_paged_direct(
                                    d_idx_q, db.idx_q_norm, d_idx_pool_q8[sp_i],
                                    d_sp_q, d_sp_gate,
                                    d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                                    d_sp_att,
                                    start_pos, B, pool_sz, max_k_pools,
                                    idx_h, idx_dim, H_q, H_kv, D_sp,
                                    uint32_t(kv_row_bytes),
                                    cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps,
                                    stream, is_q4_kv);
                            } else {
                                for (uint32_t t0 = 0; t0 < B; t0 += kMaxLogitsBatch) {
                                    const uint32_t cb = std::min<uint32_t>(kMaxLogitsBatch, B - t0);
                                    const uint32_t s_pos = start_pos + t0;
                                    const uint32_t max_np = (s_pos + cb) / pool_sz;
                                    cu::launch_qsa_indexer_score_and_topk_union_gpu(
                                        d_idx_q + size_t(t0) * idx_h * idx_dim, db.idx_q_norm,
                                        d_idx_pool_q8[sp_i], d_idx_scores, max_pools, max_np,
                                        s_pos, pool_sz, cb, idx_h, idx_dim,
                                        cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps,
                                        max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                                        d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                                        d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                                        d_u_info, stream);
                                    const uint32_t max_u = std::min<uint32_t>(max_np, cb * max_k_pools);
                                    cu::launch_qsa_gather_mapped(
                                        d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                                        d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                                        max_u, pool_sz, uint32_t(kv_row_bytes), stream);
                                    launch_qsa_attn_kv_indexed(
                                        d_sp_q + size_t(t0) * H_q * D_sp,
                                        d_sp_gate + size_t(t0) * H_q * D_sp,
                                        d_k_sel_q8, d_v_sel_q8,
                                        d_qsa_map, max_sel_cap, d_qsa_nsel,
                                        d_sp_att + size_t(t0) * H_q * D_sp,
                                        cb, H_q, H_kv, D_sp, stream);
                                }
                            }
                        } else {
                            // Fallback only for synthetic unit-test models without QSA indexer
                            CUDA_OK(cudaStreamSynchronize(stream));
                            for (uint32_t t = 0; t < B; t++) {
                                const uint32_t n_sel = std::min(start_pos + t + 1, max_sel_cap);
                                for (uint32_t j = 0; j < n_sel; j++) {
                                    const size_t doff = size_t(j) * kv_row_bytes;
                                    copy_kv_row_to_host(sp_i, j, h_k_sel_q8 + doff, h_v_sel_q8 + doff);
                                }
                                CUDA_OK(cudaMemcpyAsync(d_k_sel_q8, h_k_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                        cudaMemcpyHostToDevice, stream));
                                CUDA_OK(cudaMemcpyAsync(d_v_sel_q8, h_v_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                        cudaMemcpyHostToDevice, stream));
                                launch_qsa_attn_kv(d_sp_q + size_t(t) * H_q * D_sp,
                                                   d_sp_gate + size_t(t) * H_q * D_sp,
                                                   d_k_sel_q8, d_v_sel_q8,
                                                   d_sp_att + size_t(t) * H_q * D_sp,
                                                   n_sel, H_q, H_kv, D_sp, stream);
                            }
                        }
                    }

                    sp_i++;
                }

                if (use_gspec) {
                    launch_or_capture(g_spec_qsa_ffn_pre[gbi][il], [&] {
                        if (!db.is_linear) {
                            gemm_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp, B);
                        }
                        cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                        run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
                        gemm_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden, B);
                        cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                                   cfg.moe.n_experts, cfg.moe.n_active,
                                                   cfg.moe.norm_topk, B, stream);
                        CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, size_t(B) * cfg.moe.n_active * sizeof(uint32_t),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, size_t(B) * cfg.moe.n_active * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, size_t(B) * hidden * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        if (fuse_shexp_graph) {
                            CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                            emit_shexp_ops(db, B);
                        }
                    });
                    if (profile_enabled && save_spec_snaps) bp_attn += t_ba.ms();
                    if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
                } else {
                    if (!db.is_linear) {
                        gemm_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp, B);
                    }
                    cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                    if (profile_enabled && save_spec_snaps) bp_attn += t_ba.ms();

                    run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
                    gemm_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden, B);
                    cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                               cfg.moe.n_experts, cfg.moe.n_active,
                                               cfg.moe.norm_topk, B, stream);
                    const bool can_wmma_prefill = ((hidden & 255u) == 0u) &&
                                                  ((cfg.moe.expert_ff & 255u) == 0u) &&
                                                  is_wmma_moe_type(b.ffn_gate_exps.type) &&
                                                  is_wmma_moe_type(b.ffn_up_exps.type) &&
                                                  is_wmma_moe_type(b.ffn_down_exps.type);
                    const bool layer_all_vram_prefill = (B >= 16u) &&
                                                        (moe_cache[il].n_slots >= cfg.moe.n_experts) &&
                                                        (moe_cache[il].next_free_slot >= cfg.moe.n_experts) &&
                                                        (moe_cache[il].d_pool != nullptr) &&
                                                        can_wmma_prefill &&
                                                        (cfg.moe.n_experts <= 256u) &&
                                                        (cfg.moe.n_active <= 8u);
                    if (layer_all_vram_prefill) {
                        emit_shexp_ops(db, B);
                        if ((db.is_linear && !pending_promotes.empty()) || (il == 0u && defer_ple)) {
                            (void)cudaStreamQuery(stream);
                        }
                        if (db.is_linear) flush_pending_promotes();
                        if (il == 0u && defer_ple) {
                            Timer t_ple;
                            gather_ple_batch(toks, B, save_spec_snaps);
                            ple_pending = true;
                            if (profile_enabled && save_spec_snaps) bp_engram += t_ple.ms();
                        }
                        if (layer_prom_pending[il]) {
                            CUDA_OK(cudaStreamWaitEvent(stream, layer_prom_ev[il], 0));
                            layer_prom_pending[il] = false;
                        }
                        Timer t_bgm;
                        cu::launch_moe_gpu_wmma_grouped_dp(
                            moe_cache[il].d_pool, d_top_idx, d_top_w,
                            B, cfg.moe.n_experts, cfg.moe.n_active, db.exp_total_bytes,
                            b.ffn_gate_exps.type, db.exp_gate_bytes,
                            b.ffn_up_exps.type, db.exp_up_bytes,
                            b.ffn_down_exps.type,
                            d_cur, d_moe_act, d_sub_out,
                            hidden, cfg.moe.expert_ff, stream);
                        cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                        prev_had_cpu = false;
                        st.moe_hits += size_t(B) * cfg.moe.n_active;
                        if (profile_enabled) bp_gmoe += t_bgm.ms();
                        continue;
                    }
                    CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, size_t(B) * cfg.moe.n_active * sizeof(uint32_t),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, size_t(B) * cfg.moe.n_active * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    const bool layer_all_vram = (moe_cache[il].n_slots >= cfg.moe.n_experts) &&
                                                (moe_cache[il].next_free_slot >= cfg.moe.n_experts) &&
                                                (moe_cache[il].d_pool != nullptr);
                    if (!(B >= 16u && layer_all_vram)) {
                        CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, size_t(B) * hidden * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                    }
                    CUDA_OK(cudaEventRecord(router_ev, stream));
                }
            }

            // Launch Batched Shared Expert if not already fused into Mega-Graph
            if (use_gspec) {
                if (!fuse_shexp_graph) {
                    launch_or_capture(g_spec_shexp[gbi][il], [&] { emit_shexp_ops(db, B); });
                }
            } else {
                emit_shexp_ops(db, B);
            }

            // Kick WDDM immediately so GPU runs Mega-Graph concurrently with CPU shadow work!
            if ((db.is_linear && !pending_promotes.empty()) || (il == 0u && defer_ple)) {
                (void)cudaStreamQuery(stream);
            }
            // Hide deferred async promotions & Layer 1 Engram gather inside router_wait shadow!
            if (db.is_linear) flush_pending_promotes();
            if (il == 0u && defer_ple) {
                Timer t_ple;
                gather_ple_batch(toks, B, save_spec_snaps);
                ple_pending = true;
                if (profile_enabled && save_spec_snaps) bp_engram += t_ple.ms();
            }

            Timer t_brw;
            CUDA_OK(cudaEventSynchronize(router_ev));
            emb_copy_pending = false;
            if (profile_enabled) bp_router += t_brw.ms();

            Timer t_bgm;
            // Partition B * 8 active experts into GPU hits vs CPU misses
            auto& mc = moe_cache[il];
            const bool can_wmma_layer = ((hidden & 255u) == 0u) &&
                                        ((cfg.moe.expert_ff & 255u) == 0u) &&
                                        is_wmma_moe_type(b.ffn_gate_exps.type) &&
                                        is_wmma_moe_type(b.ffn_up_exps.type) &&
                                        is_wmma_moe_type(b.ffn_down_exps.type);
            const bool use_wmma_hits = (B >= 16u) && can_wmma_layer && (mc.n_slots <= 256u);
            uint32_t n_gpu_tasks = 0;
            uint8_t slot_hit_now[256] = {};
            cpu_tasks.clear();
            for (uint32_t t = 0; t < B; t++) {
                uint32_t nh = 0;
                for (uint32_t k = 0; k < cfg.moe.n_active; k++) {
                    const uint32_t eid = h_top_idx[size_t(t) * cfg.moe.n_active + k];
                    const float w = h_top_w[size_t(t) * cfg.moe.n_active + k];
                    mc.freq[eid]++;
                    int32_t slot = mc.n_slots > 0 ? mc.expert_to_slot[eid] : -1;
                    if (slot >= 0) {
                        st.moe_hits++;
                        if (uint32_t(slot) < 256u) slot_hit_now[slot] = 1u;
                        const size_t soff = size_t(slot) * db.exp_total_bytes;
                        h_bt_task_tok[n_gpu_tasks] = t;
                        h_bt_task_off[n_gpu_tasks] = soff;
                        if (use_wmma_hits) hit_slot_buf[n_gpu_tasks] = uint16_t(slot);
                        const uint32_t idx8 = t * 8 + nh;
                        h_bt_tok_tid[idx8] = n_gpu_tasks;
                        h_bt_tok_off[idx8] = soff;
                        h_bt_tok_w[idx8] = w;
                        nh++;
                        n_gpu_tasks++;
                    } else {
                        st.moe_misses++;
                        cpu_tasks.push_back({eid, t, w});
                    }
                }
                h_bt_tok_nhits[t] = nh;
            }

            if (n_gpu_tasks > 0) {
                if (layer_prom_pending[il]) {
                    CUDA_OK(cudaStreamWaitEvent(stream, layer_prom_ev[il], 0));
                    layer_prom_pending[il] = false;
                }
                bool launched_wmma = false;
                if (use_wmma_hits) {
                    uint32_t slot_cnt[256] = {};
                    for (uint32_t i = 0; i < n_gpu_tasks; i++) slot_cnt[hit_slot_buf[i]]++;
                    uint32_t slot_cur[256];
                    uint32_t ns = 0;
                    uint32_t n_tiles = 0;
                    uint32_t off = 0;
                    for (uint32_t sl = 0; sl < mc.n_slots; sl++) {
                        const uint32_t cnt = slot_cnt[sl];
                        if (cnt == 0u) continue;
                        slot_cur[sl] = off;
                        h_wmma_slot_off[ns] = size_t(sl) * db.exp_total_bytes;
                        for (uint32_t j = 0; j < cnt; j += cu::kMoeWmmaTileM) {
                            if (n_tiles < 1024u) {
                                h_wmma_tiles[n_tiles] = cu::MoeWmmaTile{
                                    ns, off + j, std::min<uint32_t>(cu::kMoeWmmaTileM, cnt - j)};
                            }
                            n_tiles++;
                        }
                        off += cnt;
                        ns++;
                    }
                    if (n_tiles <= 1024u) {
                        for (uint32_t t = 0; t < B; t++) {
                            const uint32_t nh = h_bt_tok_nhits[t];
                            for (uint32_t k = 0; k < nh; k++) {
                                const uint32_t idx8 = t * 8u + k;
                                const uint32_t tid = h_bt_tok_tid[idx8];
                                const uint32_t dst = slot_cur[hit_slot_buf[tid]]++;
                                h_wmma_toks[dst] = t;
                                h_wmma_w[dst] = h_bt_tok_w[idx8];
                            }
                        }
                        CUDA_OK(cudaMemcpyAsync(d_wmma_slot_off, h_wmma_slot_off,
                                                size_t(ns) * sizeof(size_t),
                                                cudaMemcpyHostToDevice, stream));
                        CUDA_OK(cudaMemcpyAsync(d_wmma_tiles, h_wmma_tiles,
                                                size_t(n_tiles) * sizeof(cu::MoeWmmaTile),
                                                cudaMemcpyHostToDevice, stream));
                        CUDA_OK(cudaMemcpyAsync(d_wmma_toks, h_wmma_toks,
                                                size_t(n_gpu_tasks) * sizeof(uint32_t),
                                                cudaMemcpyHostToDevice, stream));
                        CUDA_OK(cudaMemcpyAsync(d_wmma_w, h_wmma_w,
                                                size_t(n_gpu_tasks) * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        cu::launch_moe_gpu_wmma_grouped(
                            mc.d_pool, d_wmma_slot_off, d_wmma_tiles, n_tiles,
                            d_wmma_toks, d_wmma_w,
                            b.ffn_gate_exps.type, db.exp_gate_bytes,
                            b.ffn_up_exps.type, db.exp_up_bytes,
                            b.ffn_down_exps.type,
                            d_cur, d_moe_act, d_sub_out,
                            hidden, cfg.moe.expert_ff, stream);
                        launched_wmma = true;
                    }
                }
                if (!launched_wmma) {
                    const void* d_x_preq = (B <= kMaxLogitsBatch && hidden <= 8192u && (hidden & 31u) == 0u)
                        ? d_cur_q8_1 : nullptr;
                    if (B <= kMaxLogitsBatch && n_gpu_tasks <= 64u && use_grouped_gpu_moe) {
                        // Slot-grouped zero-memcpy GPU MoE: reads each shared VRAM expert ONCE across all B tokens!
                        cu::GpuGroupedHitBatch gb;
                        for (uint32_t t = 0; t < B; t++) {
                            const uint32_t nh = h_bt_tok_nhits[t];
                            for (uint32_t k = 0; k < nh; k++) {
                                const uint32_t idx8 = t * 8 + k;
                                const size_t soff = h_bt_tok_off[idx8];
                                const float w = h_bt_tok_w[idx8];
                                uint32_t si = 0;
                                while (si < gb.n_slots && gb.slot_off[si] != soff) si++;
                                if (si == gb.n_slots) {
                                    gb.slot_off[si] = soff;
                                    gb.slot_n_toks[si] = 0;
                                    gb.n_slots++;
                                }
                                const uint32_t p = gb.slot_n_toks[si]++;
                                gb.slot_tok[si * 8u + p] = uint8_t(t);
                                gb.slot_w[si * 8u + p] = w;
                            }
                        }
                        cu::launch_moe_gpu_hits_grouped(
                            mc.d_pool, gb,
                            b.ffn_gate_exps.type, db.exp_gate_bytes,
                            b.ffn_up_exps.type, db.exp_up_bytes,
                            b.ffn_down_exps.type,
                            d_cur, d_moe_act, d_sub_out,
                            hidden, cfg.moe.expert_ff, stream, d_x_preq, true);
                    } else if (B <= kMaxLogitsBatch && n_gpu_tasks <= 64u) {
                        // ZERO-MEMCPY fast path for MTP verify (B=2..8): pass by value!
                        cu::GpuSmallHitBatch sb;
                        sb.n_tasks = n_gpu_tasks;
                        for (uint32_t i = 0; i < n_gpu_tasks; i++) {
                            sb.task_tok[i] = h_bt_task_tok[i];
                            sb.task_off[i] = h_bt_task_off[i];
                        }
                        for (uint32_t t = 0; t < B; t++) {
                            sb.tok_n_hits[t] = h_bt_tok_nhits[t];
                            for (uint32_t k = 0; k < h_bt_tok_nhits[t]; k++) {
                                const uint32_t idx8 = t * 8 + k;
                                sb.tok_tid[idx8] = h_bt_tok_tid[idx8];
                                sb.tok_off[idx8] = h_bt_tok_off[idx8];
                                sb.tok_w[idx8] = h_bt_tok_w[idx8];
                            }
                        }
                        cu::launch_moe_gpu_hits_small(
                            mc.d_pool, sb,
                            b.ffn_gate_exps.type, db.exp_gate_bytes,
                            b.ffn_up_exps.type, db.exp_up_bytes,
                            b.ffn_down_exps.type,
                            d_cur, d_moe_act, d_sub_out,
                            hidden, cfg.moe.expert_ff, B, stream, d_x_preq);
                    } else {
                        CUDA_OK(cudaMemcpyAsync(d_bt_task_tok, h_bt_task_tok, n_gpu_tasks * sizeof(uint32_t),
                                                cudaMemcpyHostToDevice, stream));
                        CUDA_OK(cudaMemcpyAsync(d_bt_task_off, h_bt_task_off, n_gpu_tasks * sizeof(size_t),
                                                cudaMemcpyHostToDevice, stream));
                        CUDA_OK(cudaMemcpyAsync(d_bt_tok_nhits, h_bt_tok_nhits, B * sizeof(uint32_t),
                                                cudaMemcpyHostToDevice, stream));
                        CUDA_OK(cudaMemcpyAsync(d_bt_tok_tid, h_bt_tok_tid, B * 8 * sizeof(uint32_t),
                                                cudaMemcpyHostToDevice, stream));
                        CUDA_OK(cudaMemcpyAsync(d_bt_tok_off, h_bt_tok_off, B * 8 * sizeof(size_t),
                                                cudaMemcpyHostToDevice, stream));
                        CUDA_OK(cudaMemcpyAsync(d_bt_tok_w, h_bt_tok_w, B * 8 * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        cu::launch_moe_gpu_hits_batch(
                            mc.d_pool, d_bt_task_tok, d_bt_task_off, n_gpu_tasks,
                            d_bt_tok_nhits, d_bt_tok_tid, d_bt_tok_off, d_bt_tok_w,
                            b.ffn_gate_exps.type, db.exp_gate_bytes,
                            b.ffn_up_exps.type, db.exp_up_bytes,
                            b.ffn_down_exps.type,
                            d_cur, d_moe_act, d_sub_out,
                            hidden, cfg.moe.expert_ff, B, stream);
                    }
                }
            }
            if (profile_enabled && save_spec_snaps) bp_gmoe += t_bgm.ms();

            // Force Windows WDDM command buffer flush so GPU runs shexp + gpu_moe CONCURRENTLY with CPU MoE!
            if (!cpu_tasks.empty()) (void)cudaStreamQuery(stream);

            if (!cpu_tasks.empty()) {
                Timer t_bcm;
                bool has_cpu_out = true;
                bool ran_offload = false;
                const bool try_offload = (B >= 64u) && (prefill_offload_min > 0u) &&
                                         offload_worker_.joinable() && (d_offload_buf[0] != nullptr) &&
                                         can_wmma_layer && (cfg.moe.n_experts <= 256u);
                if (try_offload) {
                    uint32_t miss_cnt[256] = {};
                    for (const auto& tk : cpu_tasks) miss_cnt[tk.expert_id]++;
                    offload_eids_buf.clear();
                    if (!prefill_offload_auto) {
                        for (uint32_t e = 0; e < cfg.moe.n_experts; e++) {
                            if (miss_cnt[e] >= prefill_offload_min) offload_eids_buf.push_back(e);
                        }
                        if (!offload_eids_buf.empty()) {
                            std::sort(offload_eids_buf.begin(), offload_eids_buf.end(),
                                      [&](uint32_t a, uint32_t c) { return miss_cnt[a] > miss_cnt[c]; });
                        }
                    } else {
                        // Dynamic equilibrium CPU vs PCIe-GPU split per layer
                        const bool is_iq3 = (b.ffn_gate_exps.type == GGML_IQ3_S);
                        const float cpu_base = is_iq3 ? 0.055f : 0.045f;
                        const float cpu_per_tok = is_iq3 ? 0.0085f : 0.0065f;
                        const float pcie_per_exp = 0.145f;
                        float est_cpu_ms = 0.0f;
                        for (uint32_t e = 0; e < cfg.moe.n_experts; e++) {
                            const uint32_t cnt = miss_cnt[e];
                            if (cnt > 0u) {
                                est_cpu_ms += cpu_base + cpu_per_tok * float(cnt);
                                if (cnt >= 10u) offload_eids_buf.push_back(e);
                            }
                        }
                        if (!offload_eids_buf.empty()) {
                            std::sort(offload_eids_buf.begin(), offload_eids_buf.end(),
                                      [&](uint32_t a, uint32_t c) { return miss_cnt[a] > miss_cnt[c]; });
                            float est_off_ms = 0.0f;
                            size_t n_pick = 0;
                            while (n_pick < offload_eids_buf.size() && est_off_ms + pcie_per_exp < est_cpu_ms) {
                                const uint32_t e = offload_eids_buf[n_pick];
                                est_off_ms += pcie_per_exp;
                                est_cpu_ms -= (cpu_base + cpu_per_tok * float(miss_cnt[e]));
                                n_pick++;
                            }
                            offload_eids_buf.resize(n_pick);
                        }
                    }
                    if (!offload_eids_buf.empty()) {
                        int32_t eid_to_idx[256];
                        std::fill(eid_to_idx, eid_to_idx + cfg.moe.n_experts, -1);
                        const uint32_t n_off = uint32_t(offload_eids_buf.size());
                        offload_cnt_buf.resize(n_off);
                        offload_off_buf.resize(n_off);
                        uint32_t total_off_tk = 0;
                        bool meta_ok = true;
                        for (uint32_t i = 0; i < n_off; i++) {
                            const uint32_t e = offload_eids_buf[i];
                            eid_to_idx[e] = int32_t(i);
                            offload_off_buf[i] = total_off_tk;
                            offload_cnt_buf[i] = miss_cnt[e];
                            total_off_tk += miss_cnt[e];
                        }
                        for (uint32_t c0 = 0; c0 < n_off; c0 += kOffloadExps) {
                            const uint32_t n_ce = std::min<uint32_t>(kOffloadExps, n_off - c0);
                            uint32_t ch_tk = 0, ch_tiles = 0;
                            for (uint32_t s = 0; s < n_ce; s++) {
                                const uint32_t cnt = offload_cnt_buf[c0 + s];
                                ch_tk += cnt;
                                ch_tiles += (cnt + cu::kMoeWmmaTileM - 1u) / cu::kMoeWmmaTileM;
                            }
                            if (ch_tk > max_batch * kOffloadExps || ch_tiles > 512u) {
                                meta_ok = false;
                                break;
                            }
                        }
                        if (meta_ok) {
                            offload_toks_buf.resize(total_off_tk);
                            offload_w_buf.resize(total_off_tk);
                            uint32_t cur_off[256];
                            for (uint32_t i = 0; i < n_off; i++) cur_off[i] = offload_off_buf[i];
                            cpu_light_tasks_buf.clear();
                            for (const auto& tk : cpu_tasks) {
                                const int32_t oi = eid_to_idx[tk.expert_id];
                                if (oi >= 0) {
                                    const uint32_t p = cur_off[oi]++;
                                    offload_toks_buf[p] = tk.tok_idx;
                                    offload_w_buf[p] = tk.weight;
                                } else {
                                    cpu_light_tasks_buf.push_back(tk);
                                }
                            }
                            {
                                std::lock_guard<std::mutex> lk(offload_mtx_);
                                offload_job_ = OffloadJob{
                                    il, n_off,
                                    offload_eids_buf.data(), offload_off_buf.data(), offload_cnt_buf.data(),
                                    offload_toks_buf.data(), offload_w_buf.data(),
                                    b.ffn_gate_exps.type, b.ffn_up_exps.type, b.ffn_down_exps.type,
                                    db.exp_gate_bytes, db.exp_up_bytes, db.exp_down_bytes, db.exp_total_bytes,
                                    hidden, cfg.moe.expert_ff
                                };
                                offload_err_ = nullptr;
                                offload_busy_ = true;
                            }
                            offload_cv_.notify_one();

                            has_cpu_out = !cpu_light_tasks_buf.empty();
                            if (has_cpu_out) {
                                moe_cpu_experts_batch(
                                    cpu_light_tasks_buf.data(), uint32_t(cpu_light_tasks_buf.size()), B,
                                    b.ffn_gate_exps.data, b.ffn_gate_exps.type,
                                    b.ffn_up_exps.data, b.ffn_up_exps.type,
                                    b.ffn_down_exps.data, b.ffn_down_exps.type,
                                    h_cur, h_cpu_y, hidden, cfg.moe.expert_ff, &pool);
                            }

                            std::exception_ptr worker_err = nullptr;
                            {
                                std::unique_lock<std::mutex> lk(offload_mtx_);
                                offload_cv_.wait(lk, [&] { return !offload_busy_; });
                                worker_err = offload_err_;
                                offload_err_ = nullptr;
                            }
                            if (worker_err) std::rethrow_exception(worker_err);
                            ran_offload = true;
                        }
                    }
                }
                if (!ran_offload && B >= 2u && B <= kMaxLogitsBatch &&
                    !all_vram_trunk && use_pcie_split && d_pcie_miss_pool != nullptr &&
                    db.exp_total_bytes <= max_pcie_exp_bytes && cfg.moe.n_experts <= 256u) {
                    // Hybrid CPU + PCIe miss split (Basalt rule): stream heaviest missed experts
                    // to GPU concurrently while CPU computes lighter missed experts.
                    uint32_t miss_cnt[256] = {};
                    uint32_t miss_eids[64] = {};
                    uint32_t n_unique_misses = 0u;
                    for (const auto& tk : cpu_tasks) {
                        if (miss_cnt[tk.expert_id] == 0u && n_unique_misses < 64u) {
                            miss_eids[n_unique_misses++] = tk.expert_id;
                        }
                        miss_cnt[tk.expert_id]++;
                    }
                    if (n_unique_misses >= 4u) {
                        std::sort(miss_eids, miss_eids + n_unique_misses,
                                  [&](uint32_t a, uint32_t c) { return miss_cnt[a] > miss_cnt[c]; });
                        const uint32_t max_pick = std::min<uint32_t>(kPcieMissSlots, n_unique_misses / 3u);
                        uint32_t k_pcie = 0u;
                        while (k_pcie < max_pick &&
                               (n_unique_misses >= 6u || miss_cnt[miss_eids[k_pcie]] >= 2u)) {
                            k_pcie++;
                        }
                        if (k_pcie > 0u) {
                            if (pcie_miss_pending) {
                                CUDA_OK(cudaEventSynchronize(ev_pcie_miss));
                                pcie_miss_pending = false;
                            }
                            const auto* g_base = static_cast<const uint8_t*>(b.ffn_gate_exps.data);
                            const auto* u_base = static_cast<const uint8_t*>(b.ffn_up_exps.data);
                            const auto* d_base = static_cast<const uint8_t*>(b.ffn_down_exps.data);
                            auto pack_slot = [&](uint32_t s) {
                                const uint32_t eid = miss_eids[s];
                                uint8_t* dst = h_pcie_miss_stage + size_t(s) * db.exp_total_bytes;
                                std::memcpy(dst, g_base + size_t(eid) * db.exp_gate_bytes, db.exp_gate_bytes);
                                std::memcpy(dst + db.exp_gate_bytes,
                                            u_base + size_t(eid) * db.exp_up_bytes, db.exp_up_bytes);
                                std::memcpy(dst + db.exp_gate_bytes + db.exp_up_bytes,
                                            d_base + size_t(eid) * db.exp_down_bytes, db.exp_down_bytes);
                            };
                            if (k_pcie >= 2u) {
                                pool.parallel_range(k_pcie, [&](uint32_t s0, uint32_t s1) {
                                    for (uint32_t s = s0; s < s1; s++) pack_slot(s);
                                });
                            } else {
                                pack_slot(0u);
                            }

                            int32_t eid_to_slot[256];
                            std::fill(eid_to_slot, eid_to_slot + cfg.moe.n_experts, -1);
                            cu::GpuGroupedHitBatch pcie_batch;
                            pcie_batch.n_slots = k_pcie;
                            for (uint32_t s = 0u; s < k_pcie; s++) {
                                eid_to_slot[miss_eids[s]] = int32_t(s);
                                pcie_batch.slot_off[s] = size_t(s) * db.exp_total_bytes;
                                pcie_batch.slot_n_toks[s] = 0u;
                            }
                            cpu_light_tasks_buf.clear();
                            for (const auto& tk : cpu_tasks) {
                                const int32_t sl = eid_to_slot[tk.expert_id];
                                if (sl >= 0 && pcie_batch.slot_n_toks[sl] < 8u && tk.tok_idx < 8u) {
                                    const uint32_t p = pcie_batch.slot_n_toks[sl]++;
                                    pcie_batch.slot_tok[uint32_t(sl) * 8u + p] = uint8_t(tk.tok_idx);
                                    pcie_batch.slot_w[uint32_t(sl) * 8u + p] = tk.weight;
                                } else {
                                    cpu_light_tasks_buf.push_back(tk);
                                }
                            }

                            if (pcie_miss_done_pending) {
                                CUDA_OK(cudaStreamWaitEvent(copy_stream, ev_pcie_miss_done, 0));
                                pcie_miss_done_pending = false;
                            }
                            const size_t copy_bytes = size_t(k_pcie) * db.exp_total_bytes;
                            CUDA_OK(cudaMemcpyAsync(d_pcie_miss_pool, h_pcie_miss_stage, copy_bytes,
                                                    cudaMemcpyHostToDevice, copy_stream));
                            CUDA_OK(cudaEventRecord(ev_pcie_miss, copy_stream));
                            pcie_miss_pending = true;
                            (void)cudaStreamQuery(copy_stream);

                            CUDA_OK(cudaStreamWaitEvent(stream, ev_pcie_miss, 0));
                            const void* d_x_preq = (hidden <= 8192u && (hidden & 31u) == 0u)
                                ? d_cur_q8_1 : nullptr;
                            cu::launch_moe_gpu_hits_grouped(
                                d_pcie_miss_pool, pcie_batch,
                                b.ffn_gate_exps.type, db.exp_gate_bytes,
                                b.ffn_up_exps.type, db.exp_up_bytes,
                                b.ffn_down_exps.type,
                                d_cur, d_moe_act, d_sub_out,
                                hidden, cfg.moe.expert_ff, stream, d_x_preq, true);
                            CUDA_OK(cudaEventRecord(ev_pcie_miss_done, stream));
                            pcie_miss_done_pending = true;
                            (void)cudaStreamQuery(stream);

                            has_cpu_out = !cpu_light_tasks_buf.empty();
                            if (has_cpu_out) {
                                moe_cpu_experts_batch(
                                    cpu_light_tasks_buf.data(), uint32_t(cpu_light_tasks_buf.size()), B,
                                    b.ffn_gate_exps.data, b.ffn_gate_exps.type,
                                    b.ffn_up_exps.data, b.ffn_up_exps.type,
                                    b.ffn_down_exps.data, b.ffn_down_exps.type,
                                    h_cur, h_cpu_y, hidden, cfg.moe.expert_ff, &pool);
                            }
                            ran_offload = true;
                        }
                    }
                }
                if (!ran_offload) {
                    moe_cpu_experts_batch(
                        cpu_tasks.data(), uint32_t(cpu_tasks.size()), B,
                        b.ffn_gate_exps.data, b.ffn_gate_exps.type,
                        b.ffn_up_exps.data, b.ffn_up_exps.type,
                        b.ffn_down_exps.data, b.ffn_down_exps.type,
                        h_cur, h_cpu_y, hidden, cfg.moe.expert_ff, &pool);
                }
                if (profile_enabled) bp_cpu_moe += t_bcm.ms();
                if (!has_cpu_out) {
                    cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                    prev_had_cpu = false;
                } else {
                    // Chain H2D(d_cpu_y) + hc_combine_add_batch into NEXT layer's (or head's) Mega-Graph!
                    const bool can_chain_next = use_gspec && (
                        (il + 1 < cfg.n_layers) ||
                        (il + 1 == cfg.n_layers && compute_all_logits && !logits_out && mtp_ready));
                    if (can_chain_next) {
                        prev_had_cpu = true;
                    } else {
                        CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, size_t(B) * hidden * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        cu::launch_hc_combine_add_batch(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, B, stream);
                        prev_had_cpu = false;
                    }
                }

                // Warm empty MoE cache slots (or deferred async copy_stream evictions during B<=4 MTP decode!)
                Timer t_bpr;
                if (ecfg.enable_dynamic_cache && mc.n_slots > 0) {
                    if (mc.next_free_slot < mc.n_slots) {
                        uint32_t cand[256];
                        uint32_t nc = 0;
                        for (uint32_t e = 0; e < cfg.moe.n_experts; e++) {
                            if (mc.expert_to_slot[e] < 0 && mc.freq[e] >= 2) cand[nc++] = e;
                        }
                        std::sort(cand, cand + nc, [&](uint32_t a, uint32_t c) {
                            return mc.freq[a] > mc.freq[c];
                        });
                        for (uint32_t ci = 0; ci < nc && mc.next_free_slot < mc.n_slots; ci++) {
                            const uint32_t sl = mc.next_free_slot++;
                            if (B <= kMaxLogitsBatch) {
                                if (sl < 256u) slot_hit_now[sl] = 1u;
                                defer_promote_expert(il, cand[ci], sl, false);
                            } else {
                                upload_expert_to_slot(il, cand[ci], sl, true);
                            }
                            st.moe_promotions++;
                        }
                    } else if (B <= kMaxLogitsBatch) {
                        const uint32_t prom_lim = (post_prefill_warm_steps > 0)
                            ? std::max<uint32_t>(ecfg.max_promotions_per_tok, 16u)
                            : ecfg.max_promotions_per_tok;
                        for (size_t ci = 0; ci < cpu_tasks.size() && promotions_this_batch < prom_lim; ci++) {
                            uint32_t eid = cpu_tasks[ci].expert_id;
                            if (mc.expert_to_slot[eid] >= 0 || mc.freq[eid] < 2) continue;
                            uint32_t min_f = mc.freq[eid];
                            int32_t victim = -1;
                            for (uint32_t sl = 0; sl < mc.n_slots; sl++) {
                                if (sl < 256u && slot_hit_now[sl]) continue;
                                int32_t ce = mc.slot_to_expert[sl];
                                if (ce >= 0 && mc.freq[ce] < min_f) {
                                    min_f = mc.freq[ce];
                                    victim = int32_t(sl);
                                    if (min_f <= 1) break;
                                }
                            }
                            if (victim >= 0) {
                                if (uint32_t(victim) < 256u) slot_hit_now[victim] = 1u;
                                defer_promote_expert(il, eid, uint32_t(victim), false);
                                st.moe_promotions++;
                                promotions_this_batch++;
                            }
                        }
                    }
                }
                if (profile_enabled && save_spec_snaps) bp_prom += t_bpr.ms();
            } else {
                // FFN HC combine (100% GPU hits!)
                cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                prev_had_cpu = false;
            }
        }

        if (mtp_ready && !prev_had_cpu && !saved_last_h) {
            if (compute_all_logits) {
                CUDA_OK(cudaMemcpyAsync(d_last_h_trunk, d_res_hc,
                                        size_t(B) * hc_dim * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
            } else if (compute_last_logits) {
                CUDA_OK(cudaMemcpyAsync(d_last_h_trunk, d_res_hc + size_t(B - 1) * hc_dim,
                                        size_t(hc_dim) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
                // Warm blk.40 MTP KV cache on the last min(B-1, 32) prompt tokens (attention-only, ~3ms ONCE!)
                // so MTP has full prompt context from token 0 of decode!
                const uint32_t warm_n = std::min<uint32_t>(B - 1, 32u);
                const uint32_t t_start = (B - 1) - warm_n;
                for (uint32_t ti = t_start; ti < B - 1; ti++) {
                    const uint32_t kv_slot = mtp_kv_count % kMtpKvCap;
                    const uint32_t kv_nsel = std::min<uint32_t>(mtp_kv_count + 1, kMtpKvCap);
                    CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur, d_res_hc + size_t(ti) * hc_dim,
                                            size_t(hc_dim) * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream));
                    step_mtp_token(toks[ti + 1], d_mtp_h_cur,
                                   int32_t(start_pos + ti), kv_slot, kv_nsel, nullptr, false);
                    mtp_kv_count++;
                }
            }
        }

        for (uint32_t t = 0; t < B; t++) {
            token_history.push_back(toks[t]);
            note_shortlist_token(toks[t]);
        }
        pos += B;
        maybe_decay_freq(B);

        if (profile_enabled && B >= 32) {
            CUDA_OK(cudaStreamSynchronize(stream));
            bp_tail = t_batch_all.ms();
            fprintf(stderr, "[batch profile B=%u pos=%u] total=%.1fms (%.1f tok/s) | gpu_wait=%.1fms | cpu_moe=%.1fms\n",
                    B, pos, bp_tail, B * 1000.0 / bp_tail, bp_router, bp_cpu_moe);
        } else if (profile_enabled && save_spec_snaps) {
            last_spec_gpu_wait_ms = bp_router;
            last_spec_cpu_moe_ms = bp_cpu_moe;
            last_spec_qsa_ms = bp_qsa;
            last_spec_trunk_ms = t_batch_all.ms();
            if (sp_cycles == 8) {
                fprintf(stderr,
                        "[B=%u pos=%u single-cyc breakdown] total=%.1fms | engram=%.2fms attn_launch=%.2fms qsa_gpu=%.2fms router_wait=%.2fms gmoe_launch=%.2fms cpu_moe=%.2fms prom=%.2fms\n",
                        B, pos, last_spec_trunk_ms, bp_engram, bp_attn, bp_qsa, bp_router, bp_gmoe, bp_cpu_moe, bp_prom);
            }
        }

        if (!compute_all_logits && !compute_last_logits) {
            flush_pending_promotes();
            return -1;
        }

        if (B <= kMaxLogitsBatch && post_prefill_warm_steps > 0) post_prefill_warm_steps--;

        if (compute_all_logits) {
            if (!logits_out && want_topk64 && B >= 2u && B <= kMaxLogitsBatch) {
                const bool chained = prev_had_cpu;
                cudaGraphExec_t& hslot = chained ? g_spec_head_topk_chained[B - 2] : g_spec_head_topk[B - 2];
                launch_or_capture(hslot, [&] {
                    if (chained) {
                        CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, size_t(B) * hidden * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        cu::launch_hc_combine_add_batch(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, B, stream);
                        CUDA_OK(cudaMemcpyAsync(d_last_h_trunk, d_res_hc,
                                                size_t(B) * hc_dim * sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream));
                    }
                    run_hc_mix_batch(d_output_hc, d_res_hc, d_cur, nullptr, B);
                    gemm_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden, B);
                    cu::launch_topk64_batch(d_logits, d_topk64_vals, d_topk64_ids, cfg.vocab, B, stream);
                    CUDA_OK(cudaMemcpyAsync(h_topk64_vals, d_topk64_vals, size_t(B) * 64u * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_topk64_ids, d_topk64_ids, size_t(B) * 64u * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, stream));
                });
                flush_pending_promotes();
                CUDA_OK(cudaStreamSynchronize(stream));
                emb_copy_pending = false;
                if (argmax_out) {
                    for (uint32_t t = 0; t < B; t++) argmax_out[t] = h_topk64_ids[t * 64u];
                }
                return h_topk64_ids[(B - 1) * 64u];
            } else if (!logits_out && B >= 2u && B <= kMaxLogitsBatch) {
                const bool chained = prev_had_cpu;
                cudaGraphExec_t& hslot = chained ? g_spec_head_chained[B - 2] : g_spec_head[B - 2];
                launch_or_capture(hslot, [&] {
                    if (chained) {
                        CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, size_t(B) * hidden * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        cu::launch_hc_combine_add_batch(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, B, stream);
                        CUDA_OK(cudaMemcpyAsync(d_last_h_trunk, d_res_hc,
                                                size_t(B) * hc_dim * sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream));
                    }
                    run_hc_mix_batch(d_output_hc, d_res_hc, d_cur, nullptr, B);
                    gemm_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden, B);
                    cu::launch_argmax_batch(d_logits, d_argmax_id, cfg.vocab, B, stream);
                    CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, B * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, stream));
                });
            } else {
                run_hc_mix_batch(d_output_hc, d_res_hc, d_cur, nullptr, B);
                gemm_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden, B);
                cu::launch_argmax_batch(d_logits, d_argmax_id, cfg.vocab, B, stream);
                CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, B * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
                if (logits_out) {
                    CUDA_OK(cudaMemcpyAsync(logits_out, d_logits, size_t(B) * cfg.vocab * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                }
            }
            flush_pending_promotes();
            CUDA_OK(cudaStreamSynchronize(stream));
            emb_copy_pending = false;
            if (argmax_out) {
                for (uint32_t t = 0; t < B; t++) argmax_out[t] = h_argmax_id[t];
            }
            return h_argmax_id[B - 1];
        } else {
            // Only compute LM head for the final token (B - 1)!
            run_hc_mix(d_output_hc, d_res_hc + size_t(B - 1) * hc_dim, d_cur, nullptr);
            gemv_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden);
            cu::launch_argmax(d_logits, d_argmax_id, cfg.vocab, stream);
            CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
            if (logits_out) {
                CUDA_OK(cudaMemcpyAsync(logits_out, d_logits, size_t(cfg.vocab) * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
            }
            flush_pending_promotes();
            CUDA_OK(cudaStreamSynchronize(stream));
            emb_copy_pending = false;
            if (argmax_out) argmax_out[B - 1] = *h_argmax_id;
            return *h_argmax_id;
        }
    }

    void rollback_to_snap(uint32_t snap_idx, uint32_t target_pos) {
        const ModelConfig& cfg = m.cfg;
        const uint32_t conv_dim = cfg.conv_dim();
        const uint32_t H_k = cfg.linear.n_k_heads;
        const uint32_t H_v = cfg.linear.n_v_heads;
        const uint32_t K_lin = cfg.linear.head_dim;
        const size_t n_lin = d_gdn_S.size();
        const size_t tail_floats = size_t(cfg.sparse.indexer_compress) *
                                   cfg.sparse.indexer_head_dim;
        const size_t tail_bytes = tail_floats * sizeof(float);
        auto emit_rb = [&] {
            for (size_t i = 0; i < n_lin; i++) {
                if (snap_idx == 0) {
                    CUDA_OK(cudaMemcpyAsync(d_gdn_S[i], d_gdn_S_snap0[i],
                                            gdn_S_floats * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream));
                } else {
                    const auto& db = d_blocks[lin_to_block[i]];
                    cu::launch_gdn_state_replay(
                        d_gdn_S_snap0[i], d_gdn_S[i],
                        d_gdn_qkv_save[i], d_gdn_ba_save[i],
                        db.ssm_dt_bias, db.ssm_a,
                        conv_dim, H_k, H_v, K_lin, snap_idx, cfg.rms_eps, stream);
                }
                CUDA_OK(cudaMemcpyAsync(d_gdn_conv[i],
                                        d_gdn_conv_snaps[i] + size_t(snap_idx) * gdn_conv_floats,
                                        gdn_conv_floats * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
            }
            if (d_ple_conv && d_ple_conv_snap[snap_idx]) {
                CUDA_OK(cudaMemcpyAsync(d_ple_conv, d_ple_conv_snap[snap_idx],
                                        ple_conv_floats * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
            }
            for (uint32_t sp = 0; sp < n_sparse; sp++) {
                CUDA_OK(cudaMemcpyAsync(d_idx_raw_tail[sp],
                                        d_idx_tail_snaps[sp] + size_t(snap_idx) * tail_floats,
                                        tail_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        };
        if (snap_idx < kSpecGraphSlots) launch_or_capture(g_rollback[snap_idx], emit_rb);
        else emit_rb();

        if (d_ple_conv && d_ple_conv_snap[snap_idx]) {
            for (int k = 0; k < 4; k++) ple_prev[k] = ple_prev_snap[snap_idx][k];
        }
        pos = target_pos;
        if (token_history.size() > target_pos) token_history.resize(target_pos);
    }

    // Native Qwen4 MTP single draft step (blk.40):
    //   takes (tok_id, d_h_in[8192]) at rope_pos, writes its own sliding Q8_0 KV at kv_slot,
    //   optionally saves output residual to d_h_out[8192], and returns greedy drafted token id.
    int32_t step_mtp_token(int32_t tok_id, const float* d_h_in, int32_t rope_pos,
                           uint32_t kv_slot, uint32_t kv_n_sel,
                           float* d_h_out, bool compute_logits) {
        const ModelConfig& cfg = m.cfg;
        const auto& mb = m.blocks[cfg.n_layers];
        const auto& db = d_mtp_block;
        const uint32_t hidden = cfg.hidden;
        const uint32_t hc_cnt = cfg.hc.count;
        const uint32_t hc_dim = cfg.hc_dim();
        const uint32_t H_q = cfg.sparse.n_heads;
        const uint32_t H_kv = cfg.sparse.n_kv_heads;
        const uint32_t D_sp = cfg.sparse.head_dim;
        const uint32_t kv_dim = H_kv * D_sp;

        const bool fast_mtp_kv_push = (!compute_logits && !d_h_out && d_h_in == d_mtp_h_cur &&
                                       D_sp == 256u && H_q == H_kv * 8u);
        if (fast_mtp_kv_push) {
            dequant_tok_to_h_emb(tok_id);
            h_mtp_meta[0] = uint32_t(tok_id);
            h_mtp_meta[1] = uint32_t(rope_pos);
            h_mtp_meta[2] = kv_slot;
            h_mtp_meta[3] = kv_n_sel;
            CUDA_OK(cudaMemcpyAsync(d_mtp_meta, h_mtp_meta, 4 * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, stream));
            launch_or_capture(g_mtp_kv_push, [&] {
                CUDA_OK(cudaMemcpyAsync(d_emb, h_emb, hidden * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
                cu::launch_mtp_eh_prep(d_emb, d_mtp_enorm, d_mtp_h_cur, d_mtp_hnorm,
                                       d_mtp_eh_in, hc_cnt, hidden, cfg.rms_eps, stream);
                gemm_dt(d_mtp_eh_proj, d_mtp_eh_in, d_mtp_res_hc, hidden, 2 * hidden, hc_cnt);
                run_hc_mix(db.hc_attn, d_mtp_res_hc, d_cur, d_inject);
                const bool qsa_soa = db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                    cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                }
                gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                cu::launch_qsa_qk_norm_rope_batch(
                    d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                    H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                    0, 1u, cfg.rms_eps, stream, d_mtp_meta + 1);
                cu::launch_quantize_q8_0_kv_direct_dp(
                    d_sp_k, d_sp_v, d_mtp_k_q8, d_mtp_v_q8,
                    d_mtp_meta + 2, kv_dim, uint32_t(mtp_kv_row_bytes), 1u, stream);
            });
            CUDA_OK(cudaEventRecord(emb_ev, stream));
            emb_copy_pending = true;
            return -1;
        }

        const bool use_shortlist = (d_output_weight.soa_ql != nullptr) &&
                                   (mtp_shortlist_prefix > 0u) &&
                                   (mtp_shortlist_prefix + kMaxShortlistExtra <= cfg.vocab);
        const bool fast_mtp_graph = compute_logits &&
                                    (d_h_in == d_last_h_trunk || d_h_in == d_mtp_h_cur) &&
                                    D_sp == 256u && H_q == H_kv * 8u;
        if (all_vram_mtp && fast_mtp_graph && (d_h_out == nullptr || d_h_out == d_mtp_h_cur)) {
            // 1 SINGLE CUDA GRAPH for all of blk.40 (embedding -> attention -> router -> shexp -> grouped_dp -> shortlist LM head -> argmax D2H)!
            dequant_tok_to_h_emb(tok_id);
            h_mtp_meta[0] = uint32_t(tok_id);
            h_mtp_meta[1] = uint32_t(rope_pos);
            h_mtp_meta[2] = kv_slot;
            h_mtp_meta[3] = kv_n_sel;
            CUDA_OK(cudaMemcpyAsync(d_mtp_meta, h_mtp_meta, 4 * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
            if (use_shortlist) sync_shortlist_to_gpu();
            const int gidx = (d_h_in == d_last_h_trunk) ? 0 : 1;
            const int hi = (d_h_out != nullptr) ? 1 : 0;
            const void* d_x_preq = (hidden <= 8192u && (hidden & 31u) == 0u) ? d_cur_q8_1 : nullptr;
            launch_or_capture(g_mtp_allvram[gidx][hi], [&] {
                CUDA_OK(cudaMemcpyAsync(d_emb, h_emb, hidden * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
                cu::launch_mtp_eh_prep(d_emb, d_mtp_enorm, d_h_in, d_mtp_hnorm,
                                       d_mtp_eh_in, hc_cnt, hidden, cfg.rms_eps, stream);
                gemm_dt(d_mtp_eh_proj, d_mtp_eh_in, d_mtp_res_hc, hidden, 2 * hidden, hc_cnt);
                run_hc_mix(db.hc_attn, d_mtp_res_hc, d_cur, d_inject);
                const bool qsa_soa = db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                    cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                }
                gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                cu::launch_qsa_qk_norm_rope_batch(
                    d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                    H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                    0, 1u, cfg.rms_eps, stream, d_mtp_meta + 1);
                cu::launch_quantize_q8_0_kv_direct_dp(
                    d_sp_k, d_sp_v, d_mtp_k_q8, d_mtp_v_q8,
                    d_mtp_meta + 2, kv_dim, uint32_t(mtp_kv_row_bytes), 1u, stream);
                cu::launch_qsa_attn_q8_dp(
                    d_sp_q, d_sp_gate, d_mtp_k_q8, d_mtp_v_q8,
                    d_sp_att, d_mtp_meta + 3, H_q, H_kv, D_sp, stream);
                gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
                cu::launch_hc_combine(d_mtp_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                run_hc_mix(db.hc_ffn, d_mtp_res_hc, d_cur, d_inject);
                gemv_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden);
                cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                     cfg.moe.n_experts, cfg.moe.n_active,
                                     cfg.moe.norm_topk, stream);
                emit_shexp_ops(db, 1u);
                cu::launch_moe_gpu_hits_grouped_dp(
                    mtp_moe_cache.d_pool, d_top_idx, d_top_w,
                    1u, cfg.moe.n_active, db.exp_total_bytes,
                    mb.ffn_gate_exps.type, db.exp_gate_bytes,
                    mb.ffn_up_exps.type, db.exp_up_bytes,
                    mb.ffn_down_exps.type,
                    d_cur, d_moe_act, d_sub_out,
                    hidden, cfg.moe.expert_ff, stream, d_x_preq);
                cu::launch_hc_combine(d_mtp_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                if (hi) {
                    CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur, d_mtp_res_hc, size_t(hc_dim) * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream));
                }
                run_hc_mix(d_mtp_hc_head, d_mtp_res_hc, d_cur, nullptr);
                if (use_shortlist) {
                    cu::launch_gemm_q6_k_soa_shortlist(
                        d_output_weight.soa_ql, d_output_weight.soa_qh,
                        d_output_weight.soa_q6_sc, d_output_weight.soa_q6_d,
                        d_cur, d_logits, mtp_shortlist_prefix,
                        d_shortlist_extra, d_shortlist_n_extra, kMaxShortlistExtra,
                        hidden, stream);
                    cu::launch_argmax_with_margin_shortlist(
                        d_logits, mtp_shortlist_prefix,
                        d_shortlist_extra, d_shortlist_n_extra, kMaxShortlistExtra,
                        d_argmax_id, d_argmax_margin, stream);
                } else {
                    gemv_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden);
                    cu::launch_argmax_with_margin(d_logits, d_argmax_id, d_argmax_margin, cfg.vocab, stream);
                }
                CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(h_argmax_margin, d_argmax_margin, sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
            });
            CUDA_OK(cudaStreamSynchronize(stream));
            emb_copy_pending = false;
            last_mtp_margin = *h_argmax_margin;
            return *h_argmax_id;
        }
        if (fast_mtp_graph) {
            // 1 single Mega-Graph from pinned h_emb ALL the way through attention + MoE router + 3x D2H!
            dequant_tok_to_h_emb(tok_id);
            h_mtp_meta[0] = uint32_t(tok_id);
            h_mtp_meta[1] = uint32_t(rope_pos);
            h_mtp_meta[2] = kv_slot;
            h_mtp_meta[3] = kv_n_sel;
            CUDA_OK(cudaMemcpyAsync(d_mtp_meta, h_mtp_meta, 4 * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
            const int gidx = (d_h_in == d_last_h_trunk) ? 0 : 1;
            launch_or_capture(g_mtp_full_pre[gidx], [&] {
                CUDA_OK(cudaMemcpyAsync(d_emb, h_emb, hidden * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
                cu::launch_mtp_eh_prep(d_emb, d_mtp_enorm, d_h_in, d_mtp_hnorm,
                                       d_mtp_eh_in, hc_cnt, hidden, cfg.rms_eps, stream);
                gemm_dt(d_mtp_eh_proj, d_mtp_eh_in, d_mtp_res_hc, hidden, 2 * hidden, hc_cnt);
                run_hc_mix(db.hc_attn, d_mtp_res_hc, d_cur, d_inject);
                const bool qsa_soa = db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                    cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                }
                gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                cu::launch_qsa_qk_norm_rope_batch(
                    d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                    H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                    0, 1u, cfg.rms_eps, stream, d_mtp_meta + 1);
                cu::launch_quantize_q8_0_kv_direct_dp(
                    d_sp_k, d_sp_v, d_mtp_k_q8, d_mtp_v_q8,
                    d_mtp_meta + 2, kv_dim, uint32_t(mtp_kv_row_bytes), 1u, stream);
                cu::launch_qsa_attn_q8_dp(
                    d_sp_q, d_sp_gate, d_mtp_k_q8, d_mtp_v_q8,
                    d_sp_att, d_mtp_meta + 3, H_q, H_kv, D_sp, stream);
                gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
                cu::launch_hc_combine(d_mtp_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                run_hc_mix(db.hc_ffn, d_mtp_res_hc, d_cur, d_inject);
                gemv_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden);
                cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                     cfg.moe.n_experts, cfg.moe.n_active,
                                     cfg.moe.norm_topk, stream);
                CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, cfg.moe.n_active * sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, cfg.moe.n_active * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, hidden * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
                if (fuse_shexp_graph) {
                    CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                    emit_shexp_ops(db, 1u);
                }
            });
            if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
        } else {
            // KV-warm or non-standard head_dim fallback path
            dequant_tok_to_h_emb(tok_id);
            CUDA_OK(cudaMemcpyAsync(d_emb, h_emb, hidden * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaEventRecord(emb_ev, stream));
            emb_copy_pending = true;
            if (d_h_in == d_last_h_trunk || d_h_in == d_mtp_h_cur) {
                const int gidx = (d_h_in == d_last_h_trunk) ? 0 : 1;
                launch_or_capture(g_mtp_pre[gidx], [&] {
                    cu::launch_mtp_eh_prep(d_emb, d_mtp_enorm, d_h_in, d_mtp_hnorm,
                                           d_mtp_eh_in, hc_cnt, hidden, cfg.rms_eps, stream);
                    gemm_dt(d_mtp_eh_proj, d_mtp_eh_in, d_mtp_res_hc, hidden, 2 * hidden, hc_cnt);
                    run_hc_mix(db.hc_attn, d_mtp_res_hc, d_cur, d_inject);
                    const bool qsa_soa = db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                    if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                        cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                    }
                    gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                    gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                    gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                });
            } else {
                cu::launch_mtp_eh_prep(d_emb, d_mtp_enorm, d_h_in, d_mtp_hnorm,
                                       d_mtp_eh_in, hc_cnt, hidden, cfg.rms_eps, stream);
                gemm_dt(d_mtp_eh_proj, d_mtp_eh_in, d_mtp_res_hc, hidden, 2 * hidden, hc_cnt);
                launch_or_capture(g_mtp_attn_qkv, [&] {
                    run_hc_mix(db.hc_attn, d_mtp_res_hc, d_cur, d_inject);
                    const bool qsa_soa = db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                    if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                        cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                    }
                    gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                    gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                    gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                });
            }
            cu::launch_qsa_qk_norm_rope(
                d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                rope_pos, cfg.rms_eps, stream);
            cu::launch_quantize_q8_0(d_sp_k, d_mtp_k_q8 + size_t(kv_slot) * mtp_kv_row_bytes, kv_dim, stream);
            cu::launch_quantize_q8_0(d_sp_v, d_mtp_v_q8 + size_t(kv_slot) * mtp_kv_row_bytes, kv_dim, stream);
            if (!compute_logits && !d_h_out) return -1;

            cu::launch_qsa_attn_q8(d_sp_q, d_sp_gate, d_mtp_k_q8, d_mtp_v_q8,
                                   d_sp_att, kv_n_sel, H_q, H_kv, D_sp, stream);

            launch_or_capture(g_mtp_ffn_pre, [&] {
                gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
                cu::launch_hc_combine(d_mtp_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                run_hc_mix(db.hc_ffn, d_mtp_res_hc, d_cur, d_inject);
                gemv_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden);
                cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                     cfg.moe.n_experts, cfg.moe.n_active,
                                     cfg.moe.norm_topk, stream);
                CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, cfg.moe.n_active * sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, cfg.moe.n_active * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, hidden * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
                if (fuse_shexp_graph) {
                    CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                    emit_shexp_ops(db, 1u);
                }
            });
            if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
        }

        if (!fuse_shexp_graph) {
            launch_or_capture(g_mtp_shexp, [&] { emit_shexp_ops(db, 1u); });
        }

        CUDA_OK(cudaEventSynchronize(router_ev));
        emb_copy_pending = false;
        auto& mc = mtp_moe_cache;
        cu::GpuHitBatch gpu_batch;
        uint32_t cpu_ids[kMaxActiveExperts];
        float cpu_w[kMaxActiveExperts];
        uint32_t n_cpu = 0;
        uint8_t slot_hit_now[256] = {};
        for (uint32_t i = 0; i < cfg.moe.n_active; i++) {
            const uint32_t eid = h_top_idx[i];
            const float w = h_top_w[i];
            if (mc.n_slots > 0) mc.freq[eid]++;
            int32_t slot = mc.n_slots > 0 ? mc.expert_to_slot[eid] : -1;
            if (slot >= 0) {
                if (uint32_t(slot) < 256u) slot_hit_now[slot] = 1u;
                gpu_batch.slot_off[gpu_batch.n_hits] = size_t(slot) * db.exp_total_bytes;
                gpu_batch.weight[gpu_batch.n_hits] = w;
                gpu_batch.n_hits++;
            } else {
                cpu_ids[n_cpu] = eid;
                cpu_w[n_cpu] = w;
                n_cpu++;
            }
        }
        if (gpu_batch.n_hits > 0) {
            if (layer_prom_pending[cfg.n_layers]) {
                CUDA_OK(cudaStreamWaitEvent(stream, layer_prom_ev[cfg.n_layers], 0));
                layer_prom_pending[cfg.n_layers] = false;
            }
            const void* d_x_preq = (hidden <= 8192u && (hidden & 31u) == 0u) ? d_cur_q8_1 : nullptr;
            cu::launch_moe_gpu_hits_fused(
                mc.d_pool, gpu_batch,
                mb.ffn_gate_exps.type, db.exp_gate_bytes,
                mb.ffn_up_exps.type, db.exp_up_bytes,
                mb.ffn_down_exps.type,
                d_cur, d_moe_act, d_sub_out,
                hidden, cfg.moe.expert_ff, stream, d_x_preq);
        }
        if (n_cpu > 0) (void)cudaStreamQuery(stream);
        if (n_cpu > 0) {
            moe_cpu_experts_fused(cpu_ids, cpu_w, n_cpu,
                                  mb.ffn_gate_exps.data, mb.ffn_gate_exps.type,
                                  mb.ffn_up_exps.data, mb.ffn_up_exps.type,
                                  mb.ffn_down_exps.data, mb.ffn_down_exps.type,
                                  h_cur, h_cpu_y, hidden, cfg.moe.expert_ff,
                                  cpu_moe_act.data(), &pool, false);
        }

        const bool graph_tail = compute_logits && (d_h_out == nullptr || d_h_out == d_mtp_h_cur);
        if (graph_tail) {
            if (use_shortlist) sync_shortlist_to_gpu();
            const int ci = (n_cpu > 0) ? 1 : 0;
            const int hi = (d_h_out != nullptr) ? 1 : 0;
            launch_or_capture(g_mtp_tail[ci][hi], [&] {
                if (ci) {
                    CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
                    cu::launch_hc_combine_add(d_mtp_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
                } else {
                    cu::launch_hc_combine(d_mtp_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                }
                if (hi) {
                    CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur, d_mtp_res_hc, size_t(hc_dim) * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream));
                }
                run_hc_mix(d_mtp_hc_head, d_mtp_res_hc, d_cur, nullptr);
                if (use_shortlist) {
                    cu::launch_gemm_q6_k_soa_shortlist(
                        d_output_weight.soa_ql, d_output_weight.soa_qh,
                        d_output_weight.soa_q6_sc, d_output_weight.soa_q6_d,
                        d_cur, d_logits, mtp_shortlist_prefix,
                        d_shortlist_extra, d_shortlist_n_extra, kMaxShortlistExtra,
                        hidden, stream);
                    cu::launch_argmax_with_margin_shortlist(
                        d_logits, mtp_shortlist_prefix,
                        d_shortlist_extra, d_shortlist_n_extra, kMaxShortlistExtra,
                        d_argmax_id, d_argmax_margin, stream);
                } else {
                    gemv_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden);
                    cu::launch_argmax_with_margin(d_logits, d_argmax_id, d_argmax_margin, cfg.vocab, stream);
                }
                CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(h_argmax_margin, d_argmax_margin, sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
            });
        } else {
            if (n_cpu > 0) {
                CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
                cu::launch_hc_combine_add(d_mtp_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
            } else {
                cu::launch_hc_combine(d_mtp_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
            }
            if (d_h_out) {
                CUDA_OK(cudaMemcpyAsync(d_h_out, d_mtp_res_hc, size_t(hc_dim) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
            }
        }

        // Deferred async copy_stream warming of blk.40 slots overlapped with MTP lm_head!
        if (n_cpu > 0 && ecfg.enable_dynamic_cache && mc.n_slots > 0) {
            uint32_t prom_lim = (mc.next_free_slot < mc.n_slots) ? 8u : 1u;
            uint32_t promoted = 0;
            for (uint32_t ci = 0; ci < n_cpu && promoted < prom_lim; ci++) {
                uint32_t eid = cpu_ids[ci];
                if (mc.next_free_slot < mc.n_slots) {
                    const uint32_t sl = mc.next_free_slot++;
                    if (sl < 256u) slot_hit_now[sl] = 1u;
                    defer_promote_expert(0u, eid, sl, true);
                    promoted++;
                } else if (mc.freq[eid] >= 2) {
                    uint32_t min_f = mc.freq[eid];
                    int32_t victim = -1;
                    for (uint32_t sl = 0; sl < mc.n_slots; sl++) {
                        if (sl < 256u && slot_hit_now[sl]) continue;
                        int32_t ce = mc.slot_to_expert[sl];
                        if (ce >= 0 && mc.freq[ce] < min_f) {
                            min_f = mc.freq[ce];
                            victim = int32_t(sl);
                            if (min_f <= 1) break;
                        }
                    }
                    if (victim >= 0) {
                        if (uint32_t(victim) < 256u) slot_hit_now[victim] = 1u;
                        defer_promote_expert(0u, eid, uint32_t(victim), true);
                        promoted++;
                    }
                }
            }
        }
        if (!compute_logits) {
            flush_pending_promotes();
            return -1;
        }
        if (!graph_tail) {
            if (use_shortlist) sync_shortlist_to_gpu();
            launch_or_capture(g_mtp_head, [&] {
                run_hc_mix(d_mtp_hc_head, d_mtp_res_hc, d_cur, nullptr);
                if (use_shortlist) {
                    cu::launch_gemm_q6_k_soa_shortlist(
                        d_output_weight.soa_ql, d_output_weight.soa_qh,
                        d_output_weight.soa_q6_sc, d_output_weight.soa_q6_d,
                        d_cur, d_logits, mtp_shortlist_prefix,
                        d_shortlist_extra, d_shortlist_n_extra, kMaxShortlistExtra,
                        hidden, stream);
                    cu::launch_argmax_with_margin_shortlist(
                        d_logits, mtp_shortlist_prefix,
                        d_shortlist_extra, d_shortlist_n_extra, kMaxShortlistExtra,
                        d_argmax_id, d_argmax_margin, stream);
                } else {
                    gemv_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden);
                    cu::launch_argmax_with_margin(d_logits, d_argmax_id, d_argmax_margin, cfg.vocab, stream);
                }
                CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(h_argmax_margin, d_argmax_margin, sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
            });
        }
        flush_pending_promotes();
        CUDA_OK(cudaStreamSynchronize(stream));
        emb_copy_pending = false;
        last_mtp_margin = *h_argmax_margin;
        return *h_argmax_id;
    }

    uint32_t draft_mtp_tokens(int32_t token_id, uint32_t start_pos, uint32_t max_emit,
                              int32_t d[8]) {
        d[0] = token_id;
        for (uint32_t i = 1u; i < 8u; i++) d[i] = 0;
        const int32_t mtp_pos0 = int32_t(start_pos) - 1;
        const uint32_t max_d = std::min<uint32_t>(
            std::min<uint32_t>(ecfg.mtp_draft_steps, kMaxSpecDepth), max_emit - 1u);
        if (max_d == 0u) return 0u;
        if (adaptive_mtp && max_d >= 2u) {
            uint32_t drafted = 0u;
            float min_m = 1e9f;
            for (uint32_t s = 0u; s < max_d; s++) {
                const uint32_t kv_pos = mtp_kv_count + s;
                const bool can_more = (s + 1u < max_d) && (pos + (s + 2u) + 2u < ecfg.max_ctx);
                d[s + 1u] = step_mtp_token(
                    d[s], (s == 0u) ? d_last_h_trunk : d_mtp_h_cur,
                    mtp_pos0 + int32_t(s),
                    kv_pos % kMtpKvCap, std::min<uint32_t>(kv_pos + 1u, kMtpKvCap),
                    can_more ? d_mtp_h_cur : nullptr, true);
                drafted = s + 1u;
                const float m = last_mtp_margin;
                if (m < min_m) min_m = m;
                if (!can_more) break;
                if (s == 0u && min_m < 0.75f) break;
                if (s == 1u && min_m < 2.80f) break;
                if (s == 2u && min_m < 3.50f) break;
                if (s == 3u && min_m < 4.50f) break;
                if (s >= 4u && min_m < 5.50f) break;
            }
            return drafted;
        }
        for (uint32_t s = 0u; s < max_d; s++) {
            const uint32_t kv_pos = mtp_kv_count + s;
            const uint32_t kv_slot = kv_pos % kMtpKvCap;
            const uint32_t kv_nsel = std::min<uint32_t>(kv_pos + 1u, kMtpKvCap);
            d[s + 1u] = step_mtp_token(d[s], (s == 0u) ? d_last_h_trunk : d_mtp_h_cur,
                                       mtp_pos0 + int32_t(s), kv_slot, kv_nsel,
                                       (s + 1u < max_d) ? d_mtp_h_cur : nullptr, true);
        }
        return max_d;
    }

    std::vector<int32_t> step_speculative_greedy(int32_t token_id, uint32_t max_emit) {
        if (!mtp_ready || ecfg.mtp_draft_steps == 0 || max_emit <= 1 ||
            pos == 0 || pos + 9u >= ecfg.max_ctx) {
            return {step_token(token_id, true, nullptr)};
        }

        const uint32_t start_pos = pos;
        const uint32_t hc_dim = m.cfg.hc_dim();

        // 1. Try O(1) Suffix/N-gram draft (<0.01ms) before falling back to FR-Spec blk.40 MTP!
        Timer t_sp_d;
        int32_t d[8] = {};
        uint32_t depth = 0u;
        bool used_suffix = false;
        bool from_3g = false;
        if (use_suffix_draft && max_emit >= 3u && pos + 9u < ecfg.max_ctx) {
            depth = try_suffix_draft(token_id, std::min<uint32_t>(kMaxSpecDepth, max_emit - 1u), d, from_3g);
            if (depth >= 2u) {
                used_suffix = true;
                // Keep blk.40 KV aligned before step_batch overwrites d_last_h_trunk[0]
                const uint32_t kv_slot0 = mtp_kv_count % kMtpKvCap;
                const uint32_t kv_nsel0 = std::min<uint32_t>(mtp_kv_count + 1u, kMtpKvCap);
                CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur, d_last_h_trunk,
                                        size_t(hc_dim) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
                step_mtp_token(d[0], d_mtp_h_cur, int32_t(start_pos) - 1,
                               kv_slot0, kv_nsel0, nullptr, false);
                mtp_kv_count++;
            }
        }
        if (!used_suffix) {
            depth = draft_mtp_tokens(token_id, start_pos, max_emit, d);
        }
        const uint32_t B = depth + 1;
        double d_ms = t_sp_d.ms();

        // 2. Verify all B = depth+1 tokens in ONE batched trunk pass!
        Timer t_sp_v;
        int32_t pred[8] = {};
        step_batch(d, B, true, false, pred, nullptr, true);
        double v_ms = t_sp_v.ms();

        // 3. Exact lossless greedy verification (works for depth = 1..7!)
        std::vector<int32_t> out;
        out.reserve(B);
        out.push_back(pred[0]);
        uint32_t n_keep = 1;
        st.mtp_drafted += depth;

        for (uint32_t s = 0; s < depth; s++) {
            if (pred[s] == d[s + 1]) {
                st.mtp_accepted++;
                n_keep = s + 2;
                out.push_back(pred[s + 1]);
            } else {
                break;
            }
        }

        // 4. Roll back rejected tail states on GPU (copy snap0 or 1..2-step state replay!)
        Timer t_sp_rb;
        if (n_keep < B) {
            rollback_to_snap(n_keep - 1, start_pos + n_keep);
        }

        // Keep MTP KV count aligned with accepted tokens!
        if (used_suffix) {
            for (uint32_t s = 1u; s < n_keep; s++) {
                const uint32_t kv_slot = mtp_kv_count % kMtpKvCap;
                const uint32_t kv_nsel = std::min<uint32_t>(mtp_kv_count + 1u, kMtpKvCap);
                CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur,
                                        d_last_h_trunk + size_t(s - 1u) * hc_dim,
                                        size_t(hc_dim) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
                step_mtp_token(d[s], d_mtp_h_cur, int32_t(start_pos + s - 1u),
                               kv_slot, kv_nsel, nullptr, false);
                mtp_kv_count++;
            }
            if (from_3g && n_keep == 1u) suffix_3g_cooldown = 2u;
            else if (suffix_3g_cooldown > 0u) suffix_3g_cooldown--;
        } else {
            if (n_keep < B) {
                mtp_kv_count += n_keep;
            } else {
                mtp_kv_count += depth;
                const uint32_t kv_slot = mtp_kv_count % kMtpKvCap;
                const uint32_t kv_nsel = std::min<uint32_t>(mtp_kv_count + 1, kMtpKvCap);
                // Push (d[depth], h_trunk[depth-1]) via graphed g_mtp_kv_push (1 launch!)
                CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur,
                                        d_last_h_trunk + size_t(depth - 1) * hc_dim,
                                        size_t(hc_dim) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
                step_mtp_token(d[depth], d_mtp_h_cur,
                               int32_t(start_pos + depth - 1), kv_slot, kv_nsel, nullptr, false);
                mtp_kv_count += 1;
            }
            if (suffix_3g_cooldown > 0u) suffix_3g_cooldown--;
        }

        // Keep last accepted trunk residual in d_last_h_trunk[0] for next draft!
        if (n_keep > 1) {
            CUDA_OK(cudaMemcpyAsync(d_last_h_trunk,
                                    d_last_h_trunk + size_t(n_keep - 1) * hc_dim,
                                    size_t(hc_dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
        }
        if (profile_enabled) {
            sp_draft_ms += d_ms;
            sp_verify_ms += v_ms;
            sp_gpu_ms += last_spec_gpu_wait_ms;
            sp_cpu_ms += last_spec_cpu_moe_ms;
            sp_qsa_ms += last_spec_qsa_ms;
            sp_head_ms += (v_ms - last_spec_trunk_ms);
            sp_rb_ms += t_sp_rb.ms();
            sp_cycles++;
            sp_emitted += out.size();
            if (sp_cycles % 16 == 0) {
                double c = double(sp_cycles);
                double avg_u = qsa_u_pools_cnt ? double(qsa_u_pools_sum) / double(qsa_u_pools_cnt) : 0.0;
                fprintf(stderr,
                        "[MTP-%u profile/cycle over %llu cyc, %.2f tok/cyc] draft=%.1fms verify=%.1fms (gpu_wait=%.1fms cpu_moe=%.1fms qsa=%.1fms[U=%.0f] head=%.1fms) rb=%.1fms\n",
                        depth, (unsigned long long)sp_cycles, double(sp_emitted) / c,
                        sp_draft_ms / c, sp_verify_ms / c, sp_gpu_ms / c,
                        sp_cpu_ms / c, sp_qsa_ms / c, avg_u, sp_head_ms / c, sp_rb_ms / c);
            }
        }
        return out;
    }

    std::vector<int32_t> step_speculative_sampled(
        int32_t token_id, uint32_t max_emit,
        const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const float*)>& verify_fn) {
        const uint32_t vocab = m.cfg.vocab;
        static std::vector<float> logits_buf;
        if (logits_buf.size() < size_t(kMaxLogitsBatch) * vocab) {
            logits_buf.resize(size_t(kMaxLogitsBatch) * vocab);
        }
        if (!mtp_ready || ecfg.mtp_draft_steps == 0 || max_emit <= 1 ||
            pos == 0 || pos + 9u >= ecfg.max_ctx) {
            step_token(token_id, true, logits_buf.data());
            auto [ok, chosen] = verify_fn(0, -1, logits_buf.data());
            return {chosen};
        }

        const uint32_t depth = std::min<uint32_t>(std::min<uint32_t>(ecfg.mtp_draft_steps, kMaxSpecDepth),
                                                  max_emit - 1);
        const uint32_t B = depth + 1;
        const uint32_t start_pos = pos;
        const uint32_t hc_dim = m.cfg.hc_dim();

        int32_t d[8] = {};
        d[0] = token_id;
        const int32_t mtp_pos0 = int32_t(start_pos) - 1;
        for (uint32_t s = 0; s < depth; s++) {
            const uint32_t kv_pos = mtp_kv_count + s;
            const uint32_t kv_slot = kv_pos % kMtpKvCap;
            const uint32_t kv_nsel = std::min<uint32_t>(kv_pos + 1, kMtpKvCap);
            d[s + 1] = step_mtp_token(d[s], (s == 0) ? d_last_h_trunk : d_mtp_h_cur,
                                      mtp_pos0 + int32_t(s), kv_slot, kv_nsel,
                                      (s + 1 < depth) ? d_mtp_h_cur : nullptr, true);
        }

        step_batch(d, B, true, false, nullptr, logits_buf.data(), true);

        std::vector<int32_t> out;
        out.reserve(B);
        uint32_t n_keep = 1;
        st.mtp_drafted += depth;

        for (uint32_t s = 0; s < depth; s++) {
            auto [acc, tok] = verify_fn(s, d[s + 1], logits_buf.data() + size_t(s) * vocab);
            out.push_back(tok);
            if (acc) {
                st.mtp_accepted++;
                n_keep = s + 2;
            } else {
                break;
            }
        }
        if (n_keep == B) {
            auto [acc_b, tok_b] = verify_fn(depth, -1, logits_buf.data() + size_t(depth) * vocab);
            out.push_back(tok_b);
        }

        if (n_keep < B) {
            rollback_to_snap(n_keep - 1, start_pos + n_keep);
        }

        if (n_keep < B) {
            mtp_kv_count += n_keep;
        } else {
            mtp_kv_count += depth;
            const uint32_t kv_slot = mtp_kv_count % kMtpKvCap;
            const uint32_t kv_nsel = std::min<uint32_t>(mtp_kv_count + 1, kMtpKvCap);
            CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur,
                                    d_last_h_trunk + size_t(depth - 1) * hc_dim,
                                    size_t(hc_dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
            step_mtp_token(d[depth], d_mtp_h_cur,
                           int32_t(start_pos + depth - 1), kv_slot, kv_nsel, nullptr, false);
            mtp_kv_count += 1;
        }

        if (n_keep > 1) {
            CUDA_OK(cudaMemcpyAsync(d_last_h_trunk,
                                    d_last_h_trunk + size_t(n_keep - 1) * hc_dim,
                                    size_t(hc_dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
        }
        return out;
    }

    std::vector<int32_t> step_speculative_topk(
        int32_t token_id, uint32_t max_emit,
        const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const int32_t*, const float*, uint32_t)>& verify_topk_fn) {
        const uint32_t vocab = m.cfg.vocab;
        if (!mtp_ready || ecfg.mtp_draft_steps == 0 || max_emit <= 1 ||
            pos == 0 || pos + 9u >= ecfg.max_ctx) {
            step_token(token_id, true, nullptr);
            cu::launch_topk64_batch(d_logits, d_topk64_vals, d_topk64_ids, vocab, 1u, stream);
            CUDA_OK(cudaMemcpyAsync(h_topk64_vals, d_topk64_vals, 64u * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(h_topk64_ids, d_topk64_ids, 64u * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            auto [ok, chosen] = verify_topk_fn(0, -1, h_topk64_ids, h_topk64_vals, 64u);
            return {chosen};
        }

        const uint32_t start_pos = pos;
        const uint32_t hc_dim = m.cfg.hc_dim();

        int32_t d[8] = {};
        uint32_t depth = 0u;
        bool used_suffix = false;
        bool from_3g = false;
        if (use_suffix_draft && max_emit >= 3u && pos + 9u < ecfg.max_ctx) {
            depth = try_suffix_draft(token_id, std::min<uint32_t>(kMaxSpecDepth, max_emit - 1u), d, from_3g);
            if (depth >= 2u) {
                used_suffix = true;
                const uint32_t kv_slot0 = mtp_kv_count % kMtpKvCap;
                const uint32_t kv_nsel0 = std::min<uint32_t>(mtp_kv_count + 1u, kMtpKvCap);
                CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur, d_last_h_trunk,
                                        size_t(hc_dim) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
                step_mtp_token(d[0], d_mtp_h_cur, int32_t(start_pos) - 1,
                               kv_slot0, kv_nsel0, nullptr, false);
                mtp_kv_count++;
            }
        }
        if (!used_suffix) {
            depth = draft_mtp_tokens(token_id, start_pos, max_emit, d);
        }
        const uint32_t B = depth + 1;

        // 100%-graphed batched trunk + GPU Top-64 (1.5 KB D2H instead of 3 MB!)
        step_batch(d, B, true, false, nullptr, nullptr, true, true);

        std::vector<int32_t> out;
        out.reserve(B);
        uint32_t n_keep = 1;
        st.mtp_drafted += depth;

        for (uint32_t s = 0; s < depth; s++) {
            auto [acc, tok] = verify_topk_fn(s, d[s + 1],
                                             h_topk64_ids + size_t(s) * 64u,
                                             h_topk64_vals + size_t(s) * 64u, 64u);
            out.push_back(tok);
            if (acc) {
                st.mtp_accepted++;
                n_keep = s + 2;
            } else {
                break;
            }
        }
        if (n_keep == B) {
            auto [acc_b, tok_b] = verify_topk_fn(depth, -1,
                                                 h_topk64_ids + size_t(depth) * 64u,
                                                 h_topk64_vals + size_t(depth) * 64u, 64u);
            out.push_back(tok_b);
        }

        if (n_keep < B) {
            rollback_to_snap(n_keep - 1, start_pos + n_keep);
        }

        if (used_suffix) {
            for (uint32_t s = 1u; s < n_keep; s++) {
                const uint32_t kv_slot = mtp_kv_count % kMtpKvCap;
                const uint32_t kv_nsel = std::min<uint32_t>(mtp_kv_count + 1u, kMtpKvCap);
                CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur,
                                        d_last_h_trunk + size_t(s - 1u) * hc_dim,
                                        size_t(hc_dim) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
                step_mtp_token(d[s], d_mtp_h_cur, int32_t(start_pos + s - 1u),
                               kv_slot, kv_nsel, nullptr, false);
                mtp_kv_count++;
            }
            if (from_3g && n_keep == 1u) suffix_3g_cooldown = 2u;
            else if (suffix_3g_cooldown > 0u) suffix_3g_cooldown--;
        } else {
            if (n_keep < B) {
                mtp_kv_count += n_keep;
            } else {
                mtp_kv_count += depth;
                const uint32_t kv_slot = mtp_kv_count % kMtpKvCap;
                const uint32_t kv_nsel = std::min<uint32_t>(mtp_kv_count + 1, kMtpKvCap);
                CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur,
                                        d_last_h_trunk + size_t(depth - 1) * hc_dim,
                                        size_t(hc_dim) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
                step_mtp_token(d[depth], d_mtp_h_cur,
                               int32_t(start_pos + depth - 1), kv_slot, kv_nsel, nullptr, false);
                mtp_kv_count += 1;
            }
            if (suffix_3g_cooldown > 0u) suffix_3g_cooldown--;
        }

        if (n_keep > 1) {
            CUDA_OK(cudaMemcpyAsync(d_last_h_trunk,
                                    d_last_h_trunk + size_t(n_keep - 1) * hc_dim,
                                    size_t(hc_dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
        }
        return out;
    }

    // Softly rescale MoE frequencies into [0..6] after large prefill so decode experts
    // can swiftly replace stale system-prompt/JSON experts (47% -> 65%+ hit rate!).
    void rescale_moe_freq_after_prefill() {
        for (auto& mc : moe_cache) {
            uint32_t max_f = 0;
            for (uint32_t f : mc.freq) if (f > max_f) max_f = f;
            if (max_f > 6u) {
                for (uint32_t& f : mc.freq) {
                    if (f > 0) f = uint32_t((uint64_t(f) * 6u + max_f - 1u) / max_f);
                }
            }
        }
        post_prefill_warm_steps = 32;
    }
};

// ---- Public wrapper ---------------------------------------------------------

Qwen4CudaEngine::Qwen4CudaEngine(const Qwen4Model& model, const CudaEngineConfig& cfg)
    : impl_(std::make_unique<Impl>(model, cfg)) {}

Qwen4CudaEngine::~Qwen4CudaEngine() = default;

void Qwen4CudaEngine::reset() { impl_->reset_state(); }

int32_t Qwen4CudaEngine::forward_token(int32_t token_id, bool compute_logits,
                                       float* logits_out) {
    return impl_->step_token(token_id, compute_logits, logits_out);
}

int32_t Qwen4CudaEngine::prefill(const std::vector<int32_t>& tokens,
                                 bool reuse_prefix, float* logits_out,
                                 const std::function<void(size_t, size_t)>& progress_cb,
                                 bool compute_logits) {
    F8_CHECK(!tokens.empty(), "prefill requires at least one token");
    size_t start = 0;
    if (reuse_prefix && !impl_->token_history.empty()) {
        size_t common = 0;
        const size_t lim = std::min(tokens.size(), impl_->token_history.size());
        while (common < lim && tokens[common] == impl_->token_history[common]) common++;
        if (common == impl_->token_history.size() && common < tokens.size()) {
            // Exact prefix match! Continue right where state already is!
            start = common;
        } else if (common == tokens.size() && common == impl_->token_history.size() && !compute_logits) {
            return -1;
        } else {
            impl_->reset_state();
        }
    } else {
        impl_->reset_state();
    }

    int32_t next_id = -1;
    const size_t total_new = tokens.size() - start;
    size_t i = start;
    while (i < tokens.size()) {
        const uint32_t chunk = uint32_t(std::min<size_t>(impl_->prefill_batch, tokens.size() - i));
        const bool is_last = (i + chunk == tokens.size());
        const bool want_logits = is_last && compute_logits;
        next_id = impl_->step_batch(tokens.data() + i, chunk, false, want_logits, nullptr,
                                    want_logits ? logits_out : nullptr);
        i += chunk;
        if (progress_cb) {
            CUDA_OK(cudaStreamSynchronize(impl_->stream));
            impl_->emb_copy_pending = false;
            impl_->ple_copy_pending = false;
            progress_cb(i - start, total_new);
        } else if (is_last && !want_logits) {
            CUDA_OK(cudaStreamSynchronize(impl_->stream));
            impl_->emb_copy_pending = false;
            impl_->ple_copy_pending = false;
        }
    }
    if (total_new >= 64) {
        impl_->rescale_moe_freq_after_prefill();
    }
    return next_id;
}

bool Qwen4CudaEngine::has_mtp() const { return impl_->mtp_ready; }

std::vector<int32_t> Qwen4CudaEngine::forward_speculative_greedy(int32_t token_id, uint32_t max_emit) {
    return impl_->step_speculative_greedy(token_id, max_emit);
}

std::vector<int32_t> Qwen4CudaEngine::forward_speculative(
    int32_t token_id, uint32_t max_emit,
    const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const float*)>& verify_fn) {
    return impl_->step_speculative_sampled(token_id, max_emit, verify_fn);
}

std::vector<int32_t> Qwen4CudaEngine::forward_speculative_topk(
    int32_t token_id, uint32_t max_emit,
    const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const int32_t*, const float*, uint32_t)>& verify_topk_fn) {
    return impl_->step_speculative_topk(token_id, max_emit, verify_topk_fn);
}

StateSnapshot Qwen4CudaEngine::save_snapshot() const {
    StateSnapshot s;
    s.pos = impl_->pos;
    s.mtp_kv_count = impl_->mtp_kv_count;
    s.kv_direct_mirrored = impl_->kv_direct_mirrored;
    s.tokens = impl_->token_history;
    for (int i = 0; i < 4; i++) s.ple_prev[i] = impl_->ple_prev[i];
    const size_t n_lin = impl_->d_gdn_conv.size();
    s.gdn_conv.resize(n_lin * impl_->gdn_conv_floats);
    s.gdn_S.resize(n_lin * impl_->gdn_S_floats);
    const size_t tail_floats = size_t(impl_->m.cfg.sparse.indexer_compress) *
                               impl_->m.cfg.sparse.indexer_head_dim;
    s.idx_raw_tail.resize(size_t(impl_->n_sparse) * tail_floats);
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    for (size_t i = 0; i < n_lin; i++) {
        CUDA_OK(cudaMemcpy(s.gdn_conv.data() + i * impl_->gdn_conv_floats,
                           impl_->d_gdn_conv[i], impl_->gdn_conv_floats * sizeof(float),
                           cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(s.gdn_S.data() + i * impl_->gdn_S_floats,
                           impl_->d_gdn_S[i], impl_->gdn_S_floats * sizeof(float),
                           cudaMemcpyDeviceToHost));
    }
    if (impl_->d_ple_conv) {
        s.ple_conv.resize(impl_->ple_conv_floats);
        CUDA_OK(cudaMemcpy(s.ple_conv.data(), impl_->d_ple_conv,
                           impl_->ple_conv_floats * sizeof(float),
                           cudaMemcpyDeviceToHost));
    }
    for (uint32_t sp = 0; sp < impl_->n_sparse; sp++) {
        CUDA_OK(cudaMemcpy(s.idx_raw_tail.data() + size_t(sp) * tail_floats,
                           impl_->d_idx_raw_tail[sp], tail_floats * sizeof(float),
                           cudaMemcpyDeviceToHost));
    }
    return s;
}

void Qwen4CudaEngine::restore_snapshot(const StateSnapshot& s) {
    impl_->pos = s.pos;
    impl_->mtp_kv_count = 0;  // MTP KV will re-warm cleanly on next suffix/turn!
    impl_->kv_direct_mirrored = s.kv_direct_mirrored;
    impl_->token_history = s.tokens;
    impl_->rebuild_shortlist_from_history();
    impl_->ngram_reset();
    for (int i = 0; i < 4; i++) impl_->ple_prev[i] = s.ple_prev[i];
    const size_t n_lin = impl_->d_gdn_conv.size();
    for (size_t i = 0; i < n_lin; i++) {
        CUDA_OK(cudaMemcpyAsync(impl_->d_gdn_conv[i],
                                s.gdn_conv.data() + i * impl_->gdn_conv_floats,
                                impl_->gdn_conv_floats * sizeof(float),
                                cudaMemcpyHostToDevice, impl_->stream));
        CUDA_OK(cudaMemcpyAsync(impl_->d_gdn_S[i],
                                s.gdn_S.data() + i * impl_->gdn_S_floats,
                                impl_->gdn_S_floats * sizeof(float),
                                cudaMemcpyHostToDevice, impl_->stream));
    }
    if (impl_->d_ple_conv && !s.ple_conv.empty()) {
        CUDA_OK(cudaMemcpyAsync(impl_->d_ple_conv, s.ple_conv.data(),
                                impl_->ple_conv_floats * sizeof(float),
                                cudaMemcpyHostToDevice, impl_->stream));
    }
    const size_t tail_floats = size_t(impl_->m.cfg.sparse.indexer_compress) *
                               impl_->m.cfg.sparse.indexer_head_dim;
    if (s.idx_raw_tail.size() == size_t(impl_->n_sparse) * tail_floats) {
        for (uint32_t sp = 0; sp < impl_->n_sparse; sp++) {
            CUDA_OK(cudaMemcpyAsync(impl_->d_idx_raw_tail[sp],
                                    s.idx_raw_tail.data() + size_t(sp) * tail_floats,
                                    tail_floats * sizeof(float),
                                    cudaMemcpyHostToDevice, impl_->stream));
        }
    }
    impl_->reset_kv_cache_tags();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
}

namespace {
struct SessionFileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t pos;
    uint32_t n_lin;
    uint32_t n_sparse;
    uint32_t n_pools;
    uint32_t kv_row_bytes;
    uint32_t idx_pool_row_bytes;
    uint32_t gdn_conv_floats;
    uint32_t gdn_S_floats;
    uint32_t ple_conv_floats;
    uint32_t tail_floats;
    uint32_t kv_direct_mirrored;
    uint32_t reserved;
    int32_t ple_prev[4];
};
static constexpr uint32_t kSessionMagic = 0x31533846u;  // "F8S1"
}  // namespace

bool Qwen4CudaEngine::save_full_session(const std::string& file_path) const {
    const uint32_t cur_pos = impl_->pos;
    if (cur_pos == 0 || impl_->token_history.size() != cur_pos) return false;
    FILE* f = std::fopen(file_path.c_str(), "wb");
    if (!f) return false;
    std::vector<char> io_buf(1u << 20);
    std::setvbuf(f, io_buf.data(), _IOFBF, io_buf.size());

    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    CUDA_OK(cudaStreamSynchronize(impl_->copy_stream));

    const uint32_t pool_sz = impl_->m.cfg.sparse.indexer_compress;
    const uint32_t n_pools = cur_pos / pool_sz;
    const uint32_t tail_floats = pool_sz * impl_->m.cfg.sparse.indexer_head_dim;

    SessionFileHeader hdr{};
    hdr.magic = kSessionMagic;
    hdr.version = 1;
    hdr.pos = cur_pos;
    hdr.n_lin = uint32_t(impl_->d_gdn_conv.size());
    hdr.n_sparse = impl_->n_sparse;
    hdr.n_pools = n_pools;
    hdr.kv_row_bytes = uint32_t(impl_->kv_row_bytes);
    hdr.idx_pool_row_bytes = uint32_t(impl_->idx_pool_row_bytes);
    hdr.gdn_conv_floats = uint32_t(impl_->gdn_conv_floats);
    hdr.gdn_S_floats = uint32_t(impl_->gdn_S_floats);
    hdr.ple_conv_floats = impl_->d_ple_conv ? uint32_t(impl_->ple_conv_floats) : 0u;
    hdr.tail_floats = tail_floats;
    hdr.kv_direct_mirrored = impl_->kv_direct_mirrored ? 1u : 0u;
    for (int i = 0; i < 4; i++) hdr.ple_prev[i] = impl_->ple_prev[i];

    auto write_all = [&](const void* ptr, size_t bytes) -> bool {
        return bytes == 0 || std::fwrite(ptr, 1, bytes, f) == bytes;
    };
    void* pin_buf = impl_->h_cur;
    const size_t pin_cap = size_t(impl_->max_batch) * impl_->m.cfg.hidden * sizeof(float);
    auto dump_dev = [&](const void* d_src, size_t total_bytes) -> bool {
        const auto* src = static_cast<const uint8_t*>(d_src);
        size_t off = 0;
        while (off < total_bytes) {
            const size_t chunk = std::min(pin_cap, total_bytes - off);
            CUDA_OK(cudaMemcpy(pin_buf, src + off, chunk, cudaMemcpyDeviceToHost));
            if (!write_all(pin_buf, chunk)) return false;
            off += chunk;
        }
        return true;
    };

    bool ok = write_all(&hdr, sizeof(hdr));
    if (ok) ok = write_all(impl_->token_history.data(), size_t(cur_pos) * sizeof(int32_t));

    // Recurrent GDN states (conv + S) via pinned 4 MiB h_cur staging buffer
    if (ok && hdr.n_lin > 0) {
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = dump_dev(impl_->d_gdn_conv[i], impl_->gdn_conv_floats * sizeof(float));
        }
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = dump_dev(impl_->d_gdn_S[i], impl_->gdn_S_floats * sizeof(float));
        }
    }
    if (ok && hdr.ple_conv_floats > 0) {
        ok = dump_dev(impl_->d_ple_conv, size_t(hdr.ple_conv_floats) * sizeof(float));
    }
    if (ok && hdr.n_sparse > 0) {
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = dump_dev(impl_->d_idx_raw_tail[sp], size_t(tail_floats) * sizeof(float));
        }
    }

    // QSA Q8_0 pooled indexer keys [n_sparse][n_pools * idx_pool_row_bytes] via pinned h_cur
    if (ok && hdr.n_sparse > 0 && n_pools > 0) {
        const size_t pbytes = size_t(n_pools) * impl_->idx_pool_row_bytes;
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = dump_dev(impl_->d_idx_pool_q8[sp], pbytes);
        }
    }

    // Full Q8_0 KV cache [n_sparse][K then V, pos * kv_row_bytes each] via pinned h_cur
    if (ok && hdr.n_sparse > 0) {
        const size_t total_kv_b = size_t(cur_pos) * impl_->kv_row_bytes;
        if (!impl_->kv_direct_mirrored) {
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                ok = dump_dev(impl_->d_k_direct_q8[sp], total_kv_b);
                if (!ok) break;
                ok = dump_dev(impl_->d_v_direct_q8[sp], total_kv_b);
            }
        } else {
            const uint32_t n_pages = (cur_pos + Impl::kKvPageTokens - 1) / Impl::kKvPageTokens;
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, cur_pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? dump_dev(impl_->ram_k_dev_pages[sp][pg], bytes)
                        : write_all(impl_->ram_k_host_pages[sp][pg], bytes);
                }
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, cur_pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? dump_dev(impl_->ram_v_dev_pages[sp][pg], bytes)
                        : write_all(impl_->ram_v_host_pages[sp][pg], bytes);
                }
            }
        }
    }

    std::fclose(f);
    return ok;
}

bool Qwen4CudaEngine::restore_full_session(const std::string& file_path) {
    FILE* f = std::fopen(file_path.c_str(), "rb");
    if (!f) return false;
    std::vector<char> io_buf(1u << 20);
    std::setvbuf(f, io_buf.data(), _IOFBF, io_buf.size());

    auto read_all = [&](void* ptr, size_t bytes) -> bool {
        return bytes == 0 || std::fread(ptr, 1, bytes, f) == bytes;
    };

    SessionFileHeader hdr{};
    if (!read_all(&hdr, sizeof(hdr))) { std::fclose(f); return false; }
    const uint32_t pool_sz = impl_->m.cfg.sparse.indexer_compress;
    const uint32_t tail_floats = pool_sz * impl_->m.cfg.sparse.indexer_head_dim;
    if (hdr.magic != kSessionMagic || hdr.version != 1 ||
        hdr.pos == 0 || hdr.pos >= impl_->ecfg.max_ctx ||
        hdr.n_lin != impl_->d_gdn_conv.size() ||
        hdr.n_sparse != impl_->n_sparse ||
        hdr.kv_row_bytes != impl_->kv_row_bytes ||
        hdr.idx_pool_row_bytes != impl_->idx_pool_row_bytes ||
        hdr.gdn_conv_floats != impl_->gdn_conv_floats ||
        hdr.gdn_S_floats != impl_->gdn_S_floats ||
        hdr.tail_floats != tail_floats) {
        std::fclose(f);
        return false;
    }

    impl_->flush_pending_promotes();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    CUDA_OK(cudaStreamSynchronize(impl_->copy_stream));
    std::fill(impl_->layer_prom_pending.begin(), impl_->layer_prom_pending.end(), false);

    void* pin_buf = impl_->h_cur;
    const size_t pin_cap = size_t(impl_->max_batch) * impl_->m.cfg.hidden * sizeof(float);
    auto load_dev = [&](void* d_dst, size_t total_bytes) -> bool {
        auto* dst = static_cast<uint8_t*>(d_dst);
        size_t off = 0;
        while (off < total_bytes) {
            const size_t chunk = std::min(pin_cap, total_bytes - off);
            if (!read_all(pin_buf, chunk)) return false;
            CUDA_OK(cudaMemcpy(dst + off, pin_buf, chunk, cudaMemcpyHostToDevice));
            off += chunk;
        }
        return true;
    };

    std::vector<int32_t> toks(hdr.pos);
    bool ok = read_all(toks.data(), size_t(hdr.pos) * sizeof(int32_t));

    if (ok && hdr.n_lin > 0) {
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = load_dev(impl_->d_gdn_conv[i], impl_->gdn_conv_floats * sizeof(float));
        }
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = load_dev(impl_->d_gdn_S[i], impl_->gdn_S_floats * sizeof(float));
        }
    }
    if (ok && hdr.ple_conv_floats > 0 && impl_->d_ple_conv) {
        ok = (hdr.ple_conv_floats == impl_->ple_conv_floats) &&
             load_dev(impl_->d_ple_conv, size_t(hdr.ple_conv_floats) * sizeof(float));
    }
    if (ok && hdr.n_sparse > 0) {
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = load_dev(impl_->d_idx_raw_tail[sp], size_t(tail_floats) * sizeof(float));
        }
    }

    if (ok && hdr.n_sparse > 0 && hdr.n_pools > 0) {
        const size_t pbytes = size_t(hdr.n_pools) * impl_->idx_pool_row_bytes;
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = load_dev(impl_->d_idx_pool_q8[sp], pbytes);
        }
    }

    if (ok && hdr.n_sparse > 0) {
        const size_t total_kv_b = size_t(hdr.pos) * impl_->kv_row_bytes;
        if (!hdr.kv_direct_mirrored && hdr.pos <= impl_->gpu_kv_cap) {
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                ok = load_dev(impl_->d_k_direct_q8[sp], total_kv_b);
                if (!ok) break;
                ok = load_dev(impl_->d_v_direct_q8[sp], total_kv_b);
            }
        } else {
            const uint32_t n_pages = (hdr.pos + Impl::kKvPageTokens - 1) / Impl::kKvPageTokens;
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                impl_->ensure_kv_pages_mapped(sp, hdr.pos - 1);
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, hdr.pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? load_dev(impl_->ram_k_dev_pages[sp][pg], bytes)
                        : read_all(impl_->ram_k_host_pages[sp][pg], bytes);
                }
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, hdr.pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? load_dev(impl_->ram_v_dev_pages[sp][pg], bytes)
                        : read_all(impl_->ram_v_host_pages[sp][pg], bytes);
                }
                if (ok && hdr.pos <= impl_->gpu_kv_cap) {
                    if (impl_->ram_k_is_vram[sp][0]) {
                        CUDA_OK(cudaMemcpy(impl_->d_k_direct_q8[sp], impl_->ram_k_dev_pages[sp][0],
                                           total_kv_b, cudaMemcpyDeviceToDevice));
                        CUDA_OK(cudaMemcpy(impl_->d_v_direct_q8[sp], impl_->ram_v_dev_pages[sp][0],
                                           total_kv_b, cudaMemcpyDeviceToDevice));
                    } else {
                        CUDA_OK(cudaMemcpy(impl_->d_k_direct_q8[sp], impl_->ram_k_host_pages[sp][0],
                                           total_kv_b, cudaMemcpyHostToDevice));
                        CUDA_OK(cudaMemcpy(impl_->d_v_direct_q8[sp], impl_->ram_v_host_pages[sp][0],
                                           total_kv_b, cudaMemcpyHostToDevice));
                    }
                }
            }
        }
    }

    std::fclose(f);
    if (!ok) return false;

    impl_->pos = hdr.pos;
    impl_->mtp_kv_count = 0;
    impl_->emb_copy_pending = false;
    impl_->ple_copy_pending = false;
    impl_->kv_direct_mirrored = (hdr.kv_direct_mirrored != 0);
    impl_->token_history = std::move(toks);
    impl_->rebuild_shortlist_from_history();
    impl_->ngram_reset();
    for (int i = 0; i < 4; i++) impl_->ple_prev[i] = hdr.ple_prev[i];
    impl_->reset_kv_cache_tags();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    return true;
}

size_t Qwen4CudaEngine::estimate_full_session_bytes() const {
    const uint32_t cur_pos = impl_->pos;
    if (cur_pos == 0u) return 0u;
    const uint32_t pool_sz = impl_->m.cfg.sparse.indexer_compress;
    const uint32_t n_pools = cur_pos / pool_sz;
    const uint32_t tail_floats = pool_sz * impl_->m.cfg.sparse.indexer_head_dim;
    const size_t n_lin = impl_->d_gdn_conv.size();
    const size_t n_sp = impl_->n_sparse;

    size_t total = sizeof(SessionFileHeader);
    total += size_t(cur_pos) * sizeof(int32_t);
    if (n_lin > 0u) {
        total += n_lin * impl_->gdn_conv_floats * sizeof(float);
        total += n_lin * impl_->gdn_S_floats * sizeof(float);
    }
    if (impl_->d_ple_conv && impl_->ple_conv_floats > 0u) {
        total += size_t(impl_->ple_conv_floats) * sizeof(float);
    }
    if (n_sp > 0u) {
        total += n_sp * size_t(tail_floats) * sizeof(float);
        if (n_pools > 0u) {
            total += n_sp * size_t(n_pools) * impl_->idx_pool_row_bytes;
        }
        total += n_sp * 2u * size_t(cur_pos) * impl_->kv_row_bytes;
    }
    return total;
}

bool Qwen4CudaEngine::save_full_session_mem(std::vector<uint8_t>& out_buf) const {
    const uint32_t cur_pos = impl_->pos;
    if (cur_pos == 0u || impl_->token_history.size() != cur_pos) return false;

    const_cast<Impl*>(impl_.get())->flush_pending_promotes();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    CUDA_OK(cudaStreamSynchronize(impl_->copy_stream));

    const uint32_t pool_sz = impl_->m.cfg.sparse.indexer_compress;
    const uint32_t n_pools = cur_pos / pool_sz;
    const uint32_t tail_floats = pool_sz * impl_->m.cfg.sparse.indexer_head_dim;

    SessionFileHeader hdr{};
    hdr.magic = kSessionMagic;
    hdr.version = 1;
    hdr.pos = cur_pos;
    hdr.n_lin = uint32_t(impl_->d_gdn_conv.size());
    hdr.n_sparse = impl_->n_sparse;
    hdr.n_pools = n_pools;
    hdr.kv_row_bytes = uint32_t(impl_->kv_row_bytes);
    hdr.idx_pool_row_bytes = uint32_t(impl_->idx_pool_row_bytes);
    hdr.gdn_conv_floats = uint32_t(impl_->gdn_conv_floats);
    hdr.gdn_S_floats = uint32_t(impl_->gdn_S_floats);
    hdr.ple_conv_floats = impl_->d_ple_conv ? uint32_t(impl_->ple_conv_floats) : 0u;
    hdr.tail_floats = tail_floats;
    hdr.kv_direct_mirrored = impl_->kv_direct_mirrored ? 1u : 0u;
    for (int i = 0; i < 4; i++) hdr.ple_prev[i] = impl_->ple_prev[i];

    const size_t total = estimate_full_session_bytes();
    out_buf.resize(total);
    uint8_t* dst = out_buf.data();
    size_t off = 0;

    auto write_mem = [&](const void* src, size_t bytes) -> bool {
        if (bytes == 0u) return true;
        if (bytes > total - off) return false;
        std::memcpy(dst + off, src, bytes);
        off += bytes;
        return true;
    };
    auto dump_dev_mem = [&](const void* d_src, size_t bytes) -> bool {
        if (bytes == 0u) return true;
        if (bytes > total - off) return false;
        CUDA_OK(cudaMemcpy(dst + off, d_src, bytes, cudaMemcpyDeviceToHost));
        off += bytes;
        return true;
    };

    bool ok = write_mem(&hdr, sizeof(hdr));
    if (ok) ok = write_mem(impl_->token_history.data(), size_t(cur_pos) * sizeof(int32_t));

    if (ok && hdr.n_lin > 0u) {
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = dump_dev_mem(impl_->d_gdn_conv[i], impl_->gdn_conv_floats * sizeof(float));
        }
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = dump_dev_mem(impl_->d_gdn_S[i], impl_->gdn_S_floats * sizeof(float));
        }
    }
    if (ok && hdr.ple_conv_floats > 0u) {
        ok = dump_dev_mem(impl_->d_ple_conv, size_t(hdr.ple_conv_floats) * sizeof(float));
    }
    if (ok && hdr.n_sparse > 0u) {
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = dump_dev_mem(impl_->d_idx_raw_tail[sp], size_t(tail_floats) * sizeof(float));
        }
    }
    if (ok && hdr.n_sparse > 0u && n_pools > 0u) {
        const size_t pbytes = size_t(n_pools) * impl_->idx_pool_row_bytes;
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = dump_dev_mem(impl_->d_idx_pool_q8[sp], pbytes);
        }
    }
    if (ok && hdr.n_sparse > 0u) {
        const size_t total_kv_b = size_t(cur_pos) * impl_->kv_row_bytes;
        if (!impl_->kv_direct_mirrored) {
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                ok = dump_dev_mem(impl_->d_k_direct_q8[sp], total_kv_b);
                if (!ok) break;
                ok = dump_dev_mem(impl_->d_v_direct_q8[sp], total_kv_b);
            }
        } else {
            const uint32_t n_pages = (cur_pos + Impl::kKvPageTokens - 1u) / Impl::kKvPageTokens;
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, cur_pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? dump_dev_mem(impl_->ram_k_dev_pages[sp][pg], bytes)
                        : write_mem(impl_->ram_k_host_pages[sp][pg], bytes);
                }
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, cur_pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? dump_dev_mem(impl_->ram_v_dev_pages[sp][pg], bytes)
                        : write_mem(impl_->ram_v_host_pages[sp][pg], bytes);
                }
            }
        }
    }
    return ok && (off == total);
}

bool Qwen4CudaEngine::restore_full_session_mem(const std::vector<uint8_t>& in_buf) {
    if (in_buf.size() < sizeof(SessionFileHeader)) return false;
    SessionFileHeader hdr{};
    std::memcpy(&hdr, in_buf.data(), sizeof(hdr));
    const uint32_t pool_sz = impl_->m.cfg.sparse.indexer_compress;
    const uint32_t tail_floats = pool_sz * impl_->m.cfg.sparse.indexer_head_dim;
    if (hdr.magic != kSessionMagic || hdr.version != 1 ||
        hdr.pos == 0u || hdr.pos >= impl_->ecfg.max_ctx ||
        hdr.n_lin != impl_->d_gdn_conv.size() ||
        hdr.n_sparse != impl_->n_sparse ||
        hdr.n_pools != (hdr.pos / pool_sz) ||
        hdr.kv_row_bytes != impl_->kv_row_bytes ||
        hdr.idx_pool_row_bytes != impl_->idx_pool_row_bytes ||
        hdr.gdn_conv_floats != impl_->gdn_conv_floats ||
        hdr.gdn_S_floats != impl_->gdn_S_floats ||
        hdr.tail_floats != tail_floats ||
        (hdr.ple_conv_floats > 0u &&
         (!impl_->d_ple_conv || hdr.ple_conv_floats != impl_->ple_conv_floats))) {
        return false;
    }

    size_t expected = sizeof(SessionFileHeader);
    expected += size_t(hdr.pos) * sizeof(int32_t);
    if (hdr.n_lin > 0u) {
        expected += size_t(hdr.n_lin) * impl_->gdn_conv_floats * sizeof(float);
        expected += size_t(hdr.n_lin) * impl_->gdn_S_floats * sizeof(float);
    }
    if (hdr.ple_conv_floats > 0u) {
        expected += size_t(hdr.ple_conv_floats) * sizeof(float);
    }
    if (hdr.n_sparse > 0u) {
        expected += size_t(hdr.n_sparse) * size_t(tail_floats) * sizeof(float);
        if (hdr.n_pools > 0u) {
            expected += size_t(hdr.n_sparse) * size_t(hdr.n_pools) * impl_->idx_pool_row_bytes;
        }
        expected += size_t(hdr.n_sparse) * 2u * size_t(hdr.pos) * impl_->kv_row_bytes;
    }
    if (in_buf.size() < expected) return false;

    impl_->flush_pending_promotes();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    CUDA_OK(cudaStreamSynchronize(impl_->copy_stream));
    std::fill(impl_->layer_prom_pending.begin(), impl_->layer_prom_pending.end(), false);

    const uint8_t* src = in_buf.data();
    size_t off = sizeof(SessionFileHeader);
    auto read_mem = [&](void* dst, size_t bytes) -> bool {
        if (bytes == 0u) return true;
        if (bytes > in_buf.size() - off) return false;
        std::memcpy(dst, src + off, bytes);
        off += bytes;
        return true;
    };
    auto load_dev_mem = [&](void* d_dst, size_t bytes) -> bool {
        if (bytes == 0u) return true;
        if (bytes > in_buf.size() - off) return false;
        CUDA_OK(cudaMemcpy(d_dst, src + off, bytes, cudaMemcpyHostToDevice));
        off += bytes;
        return true;
    };

    std::vector<int32_t> toks(hdr.pos);
    bool ok = read_mem(toks.data(), size_t(hdr.pos) * sizeof(int32_t));

    if (ok && hdr.n_lin > 0u) {
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = load_dev_mem(impl_->d_gdn_conv[i], impl_->gdn_conv_floats * sizeof(float));
        }
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = load_dev_mem(impl_->d_gdn_S[i], impl_->gdn_S_floats * sizeof(float));
        }
    }
    if (ok && hdr.ple_conv_floats > 0u && impl_->d_ple_conv) {
        ok = load_dev_mem(impl_->d_ple_conv, size_t(hdr.ple_conv_floats) * sizeof(float));
    }
    if (ok && hdr.n_sparse > 0u) {
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = load_dev_mem(impl_->d_idx_raw_tail[sp], size_t(tail_floats) * sizeof(float));
        }
    }
    if (ok && hdr.n_sparse > 0u && hdr.n_pools > 0u) {
        const size_t pbytes = size_t(hdr.n_pools) * impl_->idx_pool_row_bytes;
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = load_dev_mem(impl_->d_idx_pool_q8[sp], pbytes);
        }
    }
    if (ok && hdr.n_sparse > 0u) {
        const size_t total_kv_b = size_t(hdr.pos) * impl_->kv_row_bytes;
        if (!hdr.kv_direct_mirrored && hdr.pos <= impl_->gpu_kv_cap) {
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                ok = load_dev_mem(impl_->d_k_direct_q8[sp], total_kv_b);
                if (!ok) break;
                ok = load_dev_mem(impl_->d_v_direct_q8[sp], total_kv_b);
            }
        } else {
            const uint32_t n_pages = (hdr.pos + Impl::kKvPageTokens - 1u) / Impl::kKvPageTokens;
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                impl_->ensure_kv_pages_mapped(sp, hdr.pos - 1u);
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, hdr.pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? load_dev_mem(impl_->ram_k_dev_pages[sp][pg], bytes)
                        : read_mem(impl_->ram_k_host_pages[sp][pg], bytes);
                }
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, hdr.pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? load_dev_mem(impl_->ram_v_dev_pages[sp][pg], bytes)
                        : read_mem(impl_->ram_v_host_pages[sp][pg], bytes);
                }
                if (ok && hdr.pos <= impl_->gpu_kv_cap) {
                    if (impl_->ram_k_is_vram[sp][0]) {
                        CUDA_OK(cudaMemcpy(impl_->d_k_direct_q8[sp], impl_->ram_k_dev_pages[sp][0],
                                           total_kv_b, cudaMemcpyDeviceToDevice));
                        CUDA_OK(cudaMemcpy(impl_->d_v_direct_q8[sp], impl_->ram_v_dev_pages[sp][0],
                                           total_kv_b, cudaMemcpyDeviceToDevice));
                    } else {
                        CUDA_OK(cudaMemcpy(impl_->d_k_direct_q8[sp], impl_->ram_k_host_pages[sp][0],
                                           total_kv_b, cudaMemcpyHostToDevice));
                        CUDA_OK(cudaMemcpy(impl_->d_v_direct_q8[sp], impl_->ram_v_host_pages[sp][0],
                                           total_kv_b, cudaMemcpyHostToDevice));
                    }
                }
            }
        }
    }
    if (!ok) return false;

    impl_->pos = hdr.pos;
    impl_->mtp_kv_count = 0;
    impl_->emb_copy_pending = false;
    impl_->ple_copy_pending = false;
    impl_->kv_direct_mirrored = (hdr.kv_direct_mirrored != 0u);
    impl_->token_history = std::move(toks);
    impl_->rebuild_shortlist_from_history();
    impl_->ngram_reset();
    for (int i = 0; i < 4; i++) impl_->ple_prev[i] = hdr.ple_prev[i];
    impl_->reset_kv_cache_tags();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    return true;
}

namespace {
struct MoeProfileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t hidden;
    uint32_t expert_ff;
    uint32_t has_mtp;
    uint32_t reserved;
};
static constexpr uint32_t kMoeProfMagic = 0x31504D38u;
}  // namespace

bool Qwen4CudaEngine::save_moe_profile(const std::string& file_path) const {
    const std::string tmp_path = file_path + ".tmp";
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) return false;

    const auto& cfg = impl_->m.cfg;
    MoeProfileHeader hdr{};
    hdr.magic = kMoeProfMagic;
    hdr.version = 1u;
    hdr.n_layers = cfg.n_layers;
    hdr.n_experts = cfg.moe.n_experts;
    hdr.hidden = cfg.hidden;
    hdr.expert_ff = cfg.moe.expert_ff;
    hdr.has_mtp = (impl_->mtp_ready && impl_->mtp_moe_cache.n_slots > 0u) ? 1u : 0u;
    hdr.reserved = 0u;

    auto write_all = [&](const void* ptr, size_t bytes) -> bool {
        return bytes == 0 || std::fwrite(ptr, 1, bytes, f) == bytes;
    };
    struct Pair { uint32_t eid; uint32_t freq; };
    std::vector<Pair> pairs;
    pairs.reserve(cfg.moe.n_experts);

    auto write_cache = [&](const LayerMoeCache& mc) -> bool {
        pairs.clear();
        for (uint32_t e = 0; e < uint32_t(mc.freq.size()); e++) {
            if (mc.freq[e] > 0u) pairs.push_back({e, mc.freq[e]});
        }
        std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
            if (a.freq != b.freq) return a.freq > b.freq;
            return a.eid < b.eid;
        });
        const uint32_t cnt = uint32_t(pairs.size());
        if (!write_all(&cnt, sizeof(cnt))) return false;
        return write_all(pairs.data(), size_t(cnt) * sizeof(Pair));
    };

    bool ok = write_all(&hdr, sizeof(hdr));
    for (uint32_t il = 0; il < cfg.n_layers && ok; il++) {
        ok = write_cache(impl_->moe_cache[il]);
    }
    if (ok && hdr.has_mtp) {
        ok = write_cache(impl_->mtp_moe_cache);
    }

    if (std::fflush(f) != 0 || std::ferror(f)) ok = false;
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        std::remove(tmp_path.c_str());
        return false;
    }
    std::remove(file_path.c_str());
    return std::rename(tmp_path.c_str(), file_path.c_str()) == 0;
}

bool Qwen4CudaEngine::load_moe_profile(const std::string& file_path) {
    FILE* f = std::fopen(file_path.c_str(), "rb");
    if (!f) return false;

    auto read_all = [&](void* ptr, size_t bytes) -> bool {
        return bytes == 0 || std::fread(ptr, 1, bytes, f) == bytes;
    };

    const auto& cfg = impl_->m.cfg;
    MoeProfileHeader hdr{};
    if (!read_all(&hdr, sizeof(hdr)) ||
        hdr.magic != kMoeProfMagic || hdr.version != 1u ||
        hdr.n_layers != cfg.n_layers ||
        hdr.n_experts != cfg.moe.n_experts ||
        hdr.hidden != cfg.hidden ||
        hdr.expert_ff != cfg.moe.expert_ff) {
        std::fclose(f);
        return false;
    }

    impl_->flush_pending_promotes();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    CUDA_OK(cudaStreamSynchronize(impl_->copy_stream));
    std::fill(impl_->layer_prom_pending.begin(), impl_->layer_prom_pending.end(), false);

    struct Pair { uint32_t eid; uint32_t freq; };
    std::vector<Pair> pairs;
    pairs.reserve(cfg.moe.n_experts);

    auto load_cache = [&](LayerMoeCache& mc, const Qwen4BlockWeights& b, const DeviceBlock& db) -> bool {
        uint32_t cnt = 0u;
        if (!read_all(&cnt, sizeof(cnt)) || cnt > cfg.moe.n_experts) return false;
        pairs.resize(cnt);
        if (!read_all(pairs.data(), size_t(cnt) * sizeof(Pair))) return false;
        // If all experts of this layer are already 100% preloaded in VRAM, preserve them intact!
        if (mc.n_slots >= cfg.moe.n_experts && mc.next_free_slot >= cfg.moe.n_experts) {
            return true;
        }
        uint32_t max_f = 0u;
        for (const auto& p : pairs) {
            if (p.eid >= cfg.moe.n_experts) return false;
            if (p.freq > max_f) max_f = p.freq;
        }
        std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& c) {
            if (a.freq != c.freq) return a.freq > c.freq;
            return a.eid < c.eid;
        });

        std::fill(mc.expert_to_slot.begin(), mc.expert_to_slot.end(), -1);
        std::fill(mc.slot_to_expert.begin(), mc.slot_to_expert.end(), -1);
        std::fill(mc.freq.begin(), mc.freq.end(), 0u);
        mc.next_free_slot = 0u;

        // Normalize frequencies gently into [1..8] so live session traffic adapts smoothly
        for (const auto& p : pairs) {
            if (p.freq == 0u) continue;
            const uint32_t nf = (max_f > 8u)
                ? std::max<uint32_t>(1u, uint32_t((uint64_t(p.freq) * 8u + max_f - 1u) / max_f))
                : p.freq;
            mc.freq[p.eid] = nf;
        }

        if (mc.n_slots == 0u || !mc.d_pool) return true;
        const auto* g_base = static_cast<const uint8_t*>(b.ffn_gate_exps.data);
        const auto* u_base = static_cast<const uint8_t*>(b.ffn_up_exps.data);
        const auto* d_base = static_cast<const uint8_t*>(b.ffn_down_exps.data);

        for (uint32_t i = 0; i < cnt && mc.next_free_slot < mc.n_slots; i++) {
            const uint32_t eid = pairs[i].eid;
            if (mc.expert_to_slot[eid] >= 0) continue;
            const uint32_t sl = mc.next_free_slot++;
            uint8_t* dst = mc.d_pool + size_t(sl) * db.exp_total_bytes;
            const uint8_t* src_g = g_base + size_t(eid) * db.exp_gate_bytes;
            const uint8_t* src_u = u_base + size_t(eid) * db.exp_up_bytes;
            const uint8_t* src_d = d_base + size_t(eid) * db.exp_down_bytes;

            if (db.exp_total_bytes <= impl_->h_promote_cap) {
                const uint32_t ridx = impl_->promote_ring_idx++ % Impl::kPromoteRing;
                CUDA_OK(cudaEventSynchronize(impl_->promote_ev[ridx]));
                uint8_t* buf = impl_->h_promote_ring[ridx];
                std::memcpy(buf, src_g, db.exp_gate_bytes);
                std::memcpy(buf + db.exp_gate_bytes, src_u, db.exp_up_bytes);
                std::memcpy(buf + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes);
                CUDA_OK(cudaMemcpyAsync(dst, buf, db.exp_total_bytes,
                                        cudaMemcpyHostToDevice, impl_->copy_stream));
                CUDA_OK(cudaEventRecord(impl_->promote_ev[ridx], impl_->copy_stream));
            } else {
                CUDA_OK(cudaMemcpy(dst, src_g, db.exp_gate_bytes, cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes, src_u, db.exp_up_bytes, cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes, cudaMemcpyHostToDevice));
            }
            mc.expert_to_slot[eid] = int32_t(sl);
            mc.slot_to_expert[sl] = int32_t(eid);
        }
        return true;
    };

    bool ok = true;
    for (uint32_t il = 0; il < cfg.n_layers && ok; il++) {
        ok = load_cache(impl_->moe_cache[il], impl_->m.blocks[il], impl_->d_blocks[il]);
    }
    if (ok && hdr.has_mtp) {
        if (impl_->mtp_ready && impl_->mtp_moe_cache.n_slots > 0u) {
            ok = load_cache(impl_->mtp_moe_cache, impl_->m.blocks[cfg.n_layers], impl_->d_mtp_block);
        } else {
            uint32_t cnt = 0u;
            if (!read_all(&cnt, sizeof(cnt)) || cnt > cfg.moe.n_experts) {
                ok = false;
            } else if (cnt > 0u) {
                pairs.resize(cnt);
                ok = read_all(pairs.data(), size_t(cnt) * sizeof(Pair));
            }
        }
    }

    std::fclose(f);
    CUDA_OK(cudaStreamSynchronize(impl_->copy_stream));
    return ok;
}

const std::vector<int32_t>& Qwen4CudaEngine::token_history() const {
    return impl_->token_history;
}

void Qwen4CudaEngine::populate_synthetic_context(uint32_t target_pos) {
    F8_CHECK(target_pos < impl_->ecfg.max_ctx, "target_pos >= max_ctx");
    const auto& cfg = impl_->m.cfg;
    const uint32_t pool_sz = cfg.sparse.indexer_compress;
    const uint32_t idx_dim = cfg.sparse.indexer_head_dim;
    const uint32_t n_pools = target_pos / pool_sz;
    const uint32_t n_pages = (target_pos + Impl::kKvPageTokens - 1) / Impl::kKvPageTokens;

    // Fill RAM Q8_0 KV pages with deterministic non-zero Q8_0 data so pages are resident in RAM,
    // and quantize synthetic pooled indexer keys to Q8_0!
    std::vector<uint8_t> q8_buf(size_t(n_pools) * impl_->idx_pool_row_bytes);
    std::vector<float> ftmp(idx_dim);
    uint32_t rng = 0x12345678u;
    for (uint32_t p = 0; p < n_pools; p++) {
        for (uint32_t d = 0; d < idx_dim; d++) {
            rng = rng * 1664525u + 1013904223u;
            // Small values in [-0.5, 0.5] so indexer scores vary realistically across 62,500 pools!
            ftmp[d] = (float(int32_t(rng >> 16) - 32768) / 65536.0f);
        }
        cu::quantize_row_q8_0_cpu(ftmp.data(), q8_buf.data() + size_t(p) * impl_->idx_pool_row_bytes, idx_dim);
    }
    const size_t page_bytes = size_t(Impl::kKvPageTokens) * impl_->kv_row_bytes;
    for (uint32_t sp = 0; sp < impl_->n_sparse; sp++) {
        if (target_pos > 0) {
            impl_->ensure_kv_pages_mapped(sp, target_pos - 1);
            for (uint32_t pg = 0; pg < n_pages; pg++) {
                if (impl_->ram_k_is_vram[sp][pg]) {
                    CUDA_OK(cudaMemset(impl_->ram_k_dev_pages[sp][pg], 0x11, page_bytes));
                    CUDA_OK(cudaMemset(impl_->ram_v_dev_pages[sp][pg], 0x11, page_bytes));
                } else {
                    std::memset(impl_->ram_k_host_pages[sp][pg], 0x11, page_bytes);
                    std::memset(impl_->ram_v_host_pages[sp][pg], 0x11, page_bytes);
                }
            }
        }
        if (n_pools > 0) {
            CUDA_OK(cudaMemcpy(impl_->d_idx_pool_q8[sp], q8_buf.data(),
                               q8_buf.size(), cudaMemcpyHostToDevice));
        }
    }
    impl_->pos = target_pos;
    impl_->kv_direct_mirrored = true;
    impl_->reset_kv_cache_tags();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    impl_->token_history.assign(target_pos, 220);
    impl_->reset_shortlist_extras();
    impl_->ngram_reset();
}

uint32_t Qwen4CudaEngine::pos() const { return impl_->pos; }
uint32_t Qwen4CudaEngine::max_ctx() const { return impl_->ecfg.max_ctx; }
EngineStats Qwen4CudaEngine::stats() const { return impl_->st; }
void Qwen4CudaEngine::reset_stats() {
    impl_->st.moe_hits = 0;
    impl_->st.moe_misses = 0;
    impl_->st.moe_promotions = 0;
    impl_->st.mtp_drafted = 0;
    impl_->st.mtp_accepted = 0;
    impl_->prof_engram_ms = 0;
    impl_->prof_qsa_ms = 0;
    impl_->prof_router_wait_ms = 0;
    impl_->prof_cpu_moe_ms = 0;
    impl_->prof_promote_ms = 0;
    impl_->prof_head_ms = 0;
    impl_->prof_tokens = 0;
    impl_->sp_draft_ms = 0;
    impl_->sp_verify_ms = 0;
    impl_->sp_gpu_ms = 0;
    impl_->sp_cpu_ms = 0;
    impl_->sp_qsa_ms = 0;
    impl_->sp_head_ms = 0;
    impl_->sp_rb_ms = 0;
    impl_->sp_cycles = 0;
    impl_->sp_emitted = 0;
    impl_->qsa_u_pools_sum = 0;
    impl_->qsa_u_pools_cnt = 0;
}

}  // namespace f8
