#include "model/cuda_engine.hpp"

#include "core/common.hpp"
#include "format/gguf.hpp"
#include "ops/cpu/moe.hpp"
#include "ops/cpu/ple.hpp"
#include "ops/cpu/quant.hpp"
#include "ops/cuda/quant_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>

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
    uint32_t type = 0;
    size_t size = 0;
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

    std::vector<void*> all_d_allocs;
    std::vector<void*> all_h_pinned;

    // Global GPU weights
    DeviceTensor d_token_embd;
    DeviceTensor d_output_weight;
    DeviceHc d_output_hc;
    std::vector<DeviceBlock> d_blocks;  // size = cfg.n_layers (40)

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

    // 256K Q8_0 KV store in Zero-Copy Mapped Pinned Host RAM (4096 tok/page on demand!)
    // GPU reads/writes directly over PCIe 4.0 x8 at 13 GB/s with ZERO host syncs & ZERO CPU memcpy!
    static constexpr uint32_t kKvPageTokens = 4096;
    size_t kv_row_bytes = 0;                 // 512 / 32 * 34 = 544 bytes
    uint32_t max_sel_cap = 0;                // indexer_top_k + compress = 2052
    std::vector<std::vector<uint8_t*>> ram_k_host_pages; // [n_sparse][n_pages] host ptr (cudaHostAllocMapped)
    std::vector<std::vector<uint8_t*>> ram_v_host_pages;
    std::vector<std::vector<uint8_t*>> ram_k_dev_pages;  // [n_sparse][n_pages] GPU device ptr
    std::vector<std::vector<uint8_t*>> ram_v_dev_pages;
    std::vector<uint8_t**> d_ram_k_ptrs;                 // [n_sparse] device table [n_pages]
    std::vector<uint8_t**> d_ram_v_ptrs;

    void ensure_kv_pages_mapped(uint32_t sp, uint32_t max_tok_inclusive) {
        const uint32_t need_pg = max_tok_inclusive / kKvPageTokens;
        if (ram_k_host_pages[sp][need_pg] != nullptr) return;
        const size_t page_bytes = size_t(kKvPageTokens) * kv_row_bytes;
        for (uint32_t pg = 0; pg <= need_pg; pg++) {
            if (!ram_k_host_pages[sp][pg]) {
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
                all_h_pinned.push_back(hk);
                all_h_pinned.push_back(hv);
            }
        }
        CUDA_OK(cudaMemcpy(d_ram_k_ptrs[sp], ram_k_dev_pages[sp].data(),
                           ram_k_dev_pages[sp].size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_ram_v_ptrs[sp], ram_v_dev_pages[sp].data(),
                           ram_v_dev_pages[sp].size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    }
    const uint8_t* kv_k_cptr(uint32_t sp, uint32_t tok_pos) const {
        return ram_k_host_pages[sp][tok_pos / kKvPageTokens] +
               size_t(tok_pos % kKvPageTokens) * kv_row_bytes;
    }
    const uint8_t* kv_v_cptr(uint32_t sp, uint32_t tok_pos) const {
        return ram_v_host_pages[sp][tok_pos / kKvPageTokens] +
               size_t(tok_pos % kKvPageTokens) * kv_row_bytes;
    }
    // Keep up to `gpu_kv_cap` (2056) slots directly in VRAM per sparse layer so
    // short sequences (< 2048) never even copy KV over PCIe!
    uint32_t gpu_kv_cap = 0;
    bool kv_direct_mirrored = false;
    std::vector<uint8_t*> d_k_direct_q8;     // [n_sparse][gpu_kv_cap * kv_row_bytes]
    std::vector<uint8_t*> d_v_direct_q8;     // [n_sparse][gpu_kv_cap * kv_row_bytes]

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

    // Max batch size for chunked prefill (512) & MTP speculative verify (3)
    static constexpr uint32_t kMaxBatch = 512;
    static constexpr uint32_t kMaxLogitsBatch = 4;
    uint32_t prefill_batch = kMaxBatch;

    // GPU scratch buffers (sized for kMaxBatch tokens)
    int32_t* d_tok_ids = nullptr;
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
    float* d_topk64_vals = nullptr;  // [kMaxLogitsBatch * 64]
    int32_t* d_topk64_ids = nullptr; // [kMaxLogitsBatch * 64]
    float* h_topk64_vals = nullptr;  // pinned [kMaxLogitsBatch * 64]
    int32_t* h_topk64_ids = nullptr; // pinned [kMaxLogitsBatch * 64]
    uint32_t post_prefill_warm_steps = 0;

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
    float* h_cur = nullptr;
    float* h_cpu_y = nullptr;
    uint32_t* h_top_idx = nullptr;
    float* h_top_w = nullptr;
    float* h_sp_k = nullptr;
    float* h_sp_v = nullptr;
    float* h_idx_scores = nullptr;
    float* h_ple_emb = nullptr;
    int32_t* h_argmax_id = nullptr;
    int32_t* h_tok_ids = nullptr;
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
    int64_t ple_all_rows_buf[kMaxBatch * 32] = {};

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
        // Gentle decay only every 8192 tokens so warm coding-session experts never thrash!
        const uint64_t prev_bucket = freq_decay_tick >> 13;
        freq_decay_tick += n_toks;
        if ((freq_decay_tick >> 13) > prev_bucket) {
            for (auto& mc : moe_cache) {
                for (uint32_t& f : mc.freq) {
                    if (f > 1) f = (f + 1u) >> 1;
                }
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
    uint8_t* d_mtp_k_q8 = nullptr;           // [kMtpKvCap * kv_row_bytes]
    uint8_t* d_mtp_v_q8 = nullptr;           // [kMtpKvCap * kv_row_bytes]
    uint32_t mtp_kv_count = 0;
    float* d_last_h_trunk = nullptr;         // [kMaxLogitsBatch * hc_dim]
    float* d_mtp_eh_in = nullptr;            // [hc * 2 * hidden]
    float* d_mtp_h_cur = nullptr;            // [hc_dim]
    float* d_mtp_res_hc = nullptr;           // [hc_dim]

    // Single 63 MiB S_snap0 + tiny (qkv, ba) replay buffers support MTP depth 1, 2, AND 3!
    std::vector<float*> d_gdn_S_snap0;       // [n_lin] state after t=0 (63 MiB total!)
    std::vector<float*> d_gdn_qkv_save;      // [n_lin] saved t=1,t=2 qkv (1.9 MiB total!)
    std::vector<float*> d_gdn_ba_save;       // [n_lin] saved t=1,t=2 ba (15 KB total!)
    std::vector<float*> d_gdn_conv_snap[3];  // snap 0, 1, 2 (after t=0, 1, 2)
    float* d_ple_conv_snap[3] = {nullptr, nullptr, nullptr};
    std::vector<float*> d_idx_tail_snap[3];
    int32_t ple_prev_snap[3][4] = {};

    // Per-layer CUDA Graphs (100% of all 40 trunk layers + MTP + rollback graphed -> zero WDDM bubbles!)
    std::vector<cudaGraphExec_t> g1_gdn_pre;            // [40] (all linear layers, incl. Layer 1 PLE+GDN)
    std::vector<cudaGraphExec_t> g1_gdn_chained;        // [40] [H2D(d_cpu_y) + hc_combine_add(il-1) + gdn_pre(il)]
    std::vector<cudaGraphExec_t> g1_qsa_direct;         // [n_sparse] 0K-2K full sparse layer graph (B=1)
    std::vector<cudaGraphExec_t> g1_qsa_direct_chained; // [n_sparse] chained 0K-2K full sparse layer graph (B=1)
    std::vector<cudaGraphExec_t> g1_qsa_sparse;         // [n_sparse] 2K-256K full multi-stream sparse graph (B=1)
    std::vector<cudaGraphExec_t> g1_qsa_sparse_chained; // [n_sparse] chained 2K-256K full multi-stream sparse graph (B=1)
    std::vector<cudaGraphExec_t> g1_qsa_ffn_pre;        // [40] fallback for non-indexer tests
    std::vector<cudaGraphExec_t> g1_shexp;              // [40]
    cudaGraphExec_t g1_head = nullptr;
    cudaGraphExec_t g1_head_chained = nullptr;
    std::vector<cudaGraphExec_t> g_spec_gdn_pre[3];     // index bi = B - 2 for B in {2, 3, 4} (incl. Layer 1 PLE+GDN)
    std::vector<cudaGraphExec_t> g_spec_gdn_chained[3]; // [H2D(d_cpu_y) + hc_combine_add(il-1) + gdn_pre(il)]
    std::vector<cudaGraphExec_t> g_spec_qsa_direct[3];         // [n_sparse] 0K-2K full sparse layer graph (B=2..4)
    std::vector<cudaGraphExec_t> g_spec_qsa_direct_chained[3]; // [n_sparse] chained 0K-2K full sparse graph (B=2..4)
    std::vector<cudaGraphExec_t> g_spec_qsa_sparse[3];         // [n_sparse] 2K-256K full multi-stream sparse graph (B=2..4)
    std::vector<cudaGraphExec_t> g_spec_qsa_sparse_chained[3]; // [n_sparse] chained 2K-256K multi-stream sparse graph (B=2..4)
    std::vector<cudaGraphExec_t> g_spec_qsa_hc[3];
    std::vector<cudaGraphExec_t> g_spec_qsa_hc_chained[3];
    std::vector<cudaGraphExec_t> g_spec_qsa_qkv[3];
    std::vector<cudaGraphExec_t> g_spec_qsa_ffn_pre[3];
    std::vector<cudaGraphExec_t> g_spec_shexp[3];
    cudaGraphExec_t g_spec_head[3] = {nullptr, nullptr, nullptr};
    cudaGraphExec_t g_spec_head_chained[3] = {nullptr, nullptr, nullptr};
    cudaGraphExec_t g_spec_head_topk[3] = {nullptr, nullptr, nullptr};
    cudaGraphExec_t g_spec_head_topk_chained[3] = {nullptr, nullptr, nullptr};
    cudaGraphExec_t g_rollback[3] = {nullptr, nullptr, nullptr};
    cudaGraphExec_t g_mtp_attn_qkv = nullptr;
    cudaGraphExec_t g_mtp_pre[2] = {nullptr, nullptr};
    cudaGraphExec_t g_mtp_full_pre[2] = {nullptr, nullptr};
    cudaGraphExec_t g_mtp_ffn_pre = nullptr;
    cudaGraphExec_t g_mtp_shexp = nullptr;
    cudaGraphExec_t g_mtp_head = nullptr;
    cudaGraphExec_t g_mtp_tail[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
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
        for (uint32_t i = 0; i < kPromoteRing; i++) {
            CUDA_OK(cudaEventCreateWithFlags(&promote_ev[i], cudaEventDisableTiming));
        }
        init_all();
    }

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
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
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (stream) cudaStreamDestroy(stream);
        for (void* p : all_d_allocs) cudaFree(p);
        for (void* p : all_h_pinned) cudaFreeHost(p);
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

    float* upload_f32(const std::vector<float>& v) {
        if (v.empty()) return nullptr;
        auto* p = static_cast<float*>(d_alloc(v.size() * sizeof(float)));
        CUDA_OK(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
        return p;
    }

    DeviceHc upload_hc(const Qwen4HcWeights& hc) {
        DeviceHc d;
        d.norm_w = upload_f32(hc.norm_w);
        d.down_inject = upload_qtensor(hc.down_inject);
        d.down = upload_qtensor(hc.down);
        d.inject = upload_qtensor(hc.inject);
        d.up = upload_qtensor(hc.up);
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

    void upload_mtp_expert_to_slot(uint32_t expert_id, uint32_t slot) {
        const auto& b = m.blocks[m.cfg.n_layers];
        const auto& db = d_mtp_block;
        auto& mc = mtp_moe_cache;
        uint8_t* dst = mc.d_pool + size_t(slot) * db.exp_total_bytes;

        const uint8_t* src_g = static_cast<const uint8_t*>(b.ffn_gate_exps.data) + size_t(expert_id) * db.exp_gate_bytes;
        const uint8_t* src_u = static_cast<const uint8_t*>(b.ffn_up_exps.data) + size_t(expert_id) * db.exp_up_bytes;
        const uint8_t* src_d = static_cast<const uint8_t*>(b.ffn_down_exps.data) + size_t(expert_id) * db.exp_down_bytes;

        if (db.exp_total_bytes <= h_promote_cap) {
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

        // 1. Upload global non-expert weights to VRAM
        d_token_embd = upload_qtensor(m.token_embd);
        d_output_weight = upload_qtensor(m.output_weight);
        d_output_hc = upload_hc(m.output_hc);

        d_blocks.resize(cfg.n_layers);
        g1_gdn_pre.assign(cfg.n_layers, nullptr);
        g1_gdn_chained.assign(cfg.n_layers, nullptr);
        g1_qsa_ffn_pre.assign(cfg.n_layers, nullptr);
        g1_shexp.assign(cfg.n_layers, nullptr);
        for (int bi = 0; bi < 3; bi++) {
            g_spec_gdn_pre[bi].assign(cfg.n_layers, nullptr);
            g_spec_gdn_chained[bi].assign(cfg.n_layers, nullptr);
            g_spec_qsa_ffn_pre[bi].assign(cfg.n_layers, nullptr);
            g_spec_shexp[bi].assign(cfg.n_layers, nullptr);
        }
        lin_to_block.clear();
        uint32_t n_lin = 0;
        n_sparse = 0;
        for (uint32_t il = 0; il < cfg.n_layers; il++) {
            const auto& b = m.blocks[il];
            auto& db = d_blocks[il];
            db.is_linear = b.is_linear;
            db.has_ple = b.has_ple;
            db.hc_attn = upload_hc(b.hc_attn);
            db.hc_ffn = upload_hc(b.hc_ffn);

            if (b.is_linear) {
                db.attn_qkv_gate = upload_qtensor(b.attn_qkv_gate);
                db.ssm_conv1d = upload_f32(b.ssm_conv1d);
                db.ssm_dt_bias = upload_f32(b.ssm_dt_bias);
                db.ssm_a = upload_f32(b.ssm_a);
                db.ssm_beta_alpha = upload_qtensor(b.ssm_beta_alpha);
                db.ssm_norm = upload_f32(b.ssm_norm);
                db.ssm_out = upload_qtensor(b.ssm_out);
                lin_to_block.push_back(il);
                n_lin++;
            } else {
                db.attn_q = upload_qtensor(b.attn_q);
                db.attn_k = upload_qtensor(b.attn_k);
                db.attn_v = upload_qtensor(b.attn_v);
                db.attn_output = upload_qtensor(b.attn_output);
                db.attn_q_norm = upload_f32(b.attn_q_norm);
                db.attn_k_norm = upload_f32(b.attn_k_norm);
                db.idx_q_proj = upload_qtensor(b.idx_q_proj);
                db.idx_k_proj = upload_qtensor(b.idx_k_proj);
                db.idx_q_norm = upload_f32(b.idx_q_norm);
                db.idx_k_norm = upload_f32(b.idx_k_norm);
                n_sparse++;
            }

            if (b.has_ple) {
                db.ple_key = upload_qtensor(b.ple_key);
                db.ple_value = upload_qtensor(b.ple_value);
                db.ple_norm_key = upload_f32(b.ple_norm_key);
                db.ple_norm_query = upload_f32(b.ple_norm_query);
                db.ple_norm_conv = upload_f32(b.ple_norm_conv);
                db.ple_conv1d = upload_f32(b.ple_conv1d);
            }

            db.ffn_gate_inp = upload_qtensor(b.ffn_gate_inp);
            db.ffn_gate_inp_shexp = upload_f32(b.ffn_gate_inp_shexp);
            db.ffn_gate_shexp = upload_qtensor(b.ffn_gate_shexp);
            db.ffn_up_shexp = upload_qtensor(b.ffn_up_shexp);
            db.ffn_down_shexp = upload_qtensor(b.ffn_down_shexp);

            db.exp_gate_bytes = row_nbytes(b.ffn_gate_exps.type, hidden) * cfg.moe.expert_ff;
            db.exp_up_bytes = row_nbytes(b.ffn_up_exps.type, hidden) * cfg.moe.expert_ff;
            db.exp_down_bytes = row_nbytes(b.ffn_down_exps.type, cfg.moe.expert_ff) * hidden;
            db.exp_total_bytes = db.exp_gate_bytes + db.exp_up_bytes + db.exp_down_bytes;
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

        // 3. Allocate 256K QSA Indexer pooled keys (Q8_0 in VRAM: 85 MiB vs 160 MiB FP16!) + 256K Q8_0 KV in RAM
        max_pools = ecfg.max_ctx / pool_sz + 1;
        idx_pool_row_bytes = row_nbytes(GGML_Q8_0, idx_dim);  // 136 B/pool
        kv_row_bytes = row_nbytes(GGML_Q8_0, kv_dim);         // 544 B
        max_sel_cap = cfg.sparse.indexer_top_k + pool_sz + 4;
        gpu_kv_cap = std::min<uint32_t>(ecfg.max_ctx, max_sel_cap);

        d_idx_pool_q8.resize(n_sparse);
        d_idx_raw_tail.resize(n_sparse);
        g1_qsa_direct.assign(n_sparse, nullptr);
        g1_qsa_direct_chained.assign(n_sparse, nullptr);
        g1_qsa_sparse.assign(n_sparse, nullptr);
        g1_qsa_sparse_chained.assign(n_sparse, nullptr);
        for (int bi = 0; bi < 3; bi++) {
            g_spec_qsa_direct[bi].assign(n_sparse, nullptr);
            g_spec_qsa_direct_chained[bi].assign(n_sparse, nullptr);
            g_spec_qsa_sparse[bi].assign(n_sparse, nullptr);
            g_spec_qsa_sparse_chained[bi].assign(n_sparse, nullptr);
            g_spec_qsa_hc[bi].assign(n_sparse, nullptr);
            g_spec_qsa_hc_chained[bi].assign(n_sparse, nullptr);
            g_spec_qsa_qkv[bi].assign(n_sparse, nullptr);
        }
        const uint32_t n_pages = (ecfg.max_ctx + kKvPageTokens - 1) / kKvPageTokens;
        ram_k_host_pages.resize(n_sparse);
        ram_v_host_pages.resize(n_sparse);
        ram_k_dev_pages.resize(n_sparse);
        ram_v_dev_pages.resize(n_sparse);
        d_ram_k_ptrs.resize(n_sparse);
        d_ram_v_ptrs.resize(n_sparse);
        d_k_direct_q8.resize(n_sparse);
        d_v_direct_q8.resize(n_sparse);
        for (uint32_t i = 0; i < n_sparse; i++) {
            d_idx_pool_q8[i] = static_cast<uint8_t*>(d_alloc(size_t(max_pools) * idx_pool_row_bytes));
            d_idx_raw_tail[i] = static_cast<float*>(d_alloc(size_t(pool_sz) * idx_dim * sizeof(float)));
            ram_k_host_pages[i].assign(n_pages, nullptr);
            ram_v_host_pages[i].assign(n_pages, nullptr);
            ram_k_dev_pages[i].assign(n_pages, nullptr);
            ram_v_dev_pages[i].assign(n_pages, nullptr);
            d_ram_k_ptrs[i] = static_cast<uint8_t**>(d_alloc(size_t(n_pages) * sizeof(uint8_t*)));
            d_ram_v_ptrs[i] = static_cast<uint8_t**>(d_alloc(size_t(n_pages) * sizeof(uint8_t*)));
            d_k_direct_q8[i] = static_cast<uint8_t*>(d_alloc(size_t(gpu_kv_cap) * kv_row_bytes));
            d_v_direct_q8[i] = static_cast<uint8_t*>(d_alloc(size_t(gpu_kv_cap) * kv_row_bytes));
        }

        const size_t union_sel_cap = size_t(kMaxLogitsBatch) * max_sel_cap;
        d_k_sel_q8 = static_cast<uint8_t*>(d_alloc(union_sel_cap * kv_row_bytes));
        d_v_sel_q8 = static_cast<uint8_t*>(d_alloc(union_sel_cap * kv_row_bytes));
        h_k_sel_q8 = static_cast<uint8_t*>(h_alloc_pinned(size_t(max_sel_cap) * kv_row_bytes));
        h_v_sel_q8 = static_cast<uint8_t*>(h_alloc_pinned(size_t(max_sel_cap) * kv_row_bytes));
        d_qsa_map = static_cast<uint32_t*>(d_alloc(union_sel_cap * sizeof(uint32_t)));
        d_qsa_nsel = static_cast<uint32_t*>(d_alloc(size_t(kMaxLogitsBatch) * sizeof(uint32_t)));
        h_qsa_map = static_cast<uint32_t*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * sizeof(uint32_t)));
        h_qsa_nsel = static_cast<uint32_t*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * sizeof(uint32_t)));
        pool_to_u.assign(max_pools, -1);

        max_kp_stride = cfg.sparse.indexer_top_k / pool_sz + 4;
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

        // 4. Allocate GPU & pinned host scratch buffers (sized for kMaxBatch = 512,
        //    with formally disjoint phase aliasing across Embed/PLE/HC/GDN/QSA/FFN!)
        auto df = [&](size_t n) { return static_cast<float*>(d_alloc(n * sizeof(float))); };
        const size_t MB = kMaxBatch;
        const uint32_t max_ff = std::max(cfg.moe.expert_ff, cfg.moe.shared_ff);
        d_tok_ids = static_cast<int32_t*>(d_alloc(MB * sizeof(int32_t)));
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

        h_cur = static_cast<float*>(h_alloc_pinned(MB * hidden * sizeof(float)));
        h_cpu_y = static_cast<float*>(h_alloc_pinned(MB * hidden * sizeof(float)));
        h_top_idx = static_cast<uint32_t*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(uint32_t)));
        h_top_w = static_cast<float*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(float)));
        h_sp_k = static_cast<float*>(h_alloc_pinned(kv_dim * sizeof(float)));
        h_sp_v = static_cast<float*>(h_alloc_pinned(kv_dim * sizeof(float)));
        h_idx_scores = static_cast<float*>(h_alloc_pinned(size_t(max_pools) * sizeof(float)));
        h_ple_emb = static_cast<float*>(h_alloc_pinned(MB * hidden * sizeof(float)));
        h_argmax_id = static_cast<int32_t*>(h_alloc_pinned(kMaxLogitsBatch * sizeof(int32_t)));
        h_tok_ids = static_cast<int32_t*>(h_alloc_pinned(MB * sizeof(int32_t)));
        d_step_pos = static_cast<uint32_t*>(d_alloc(sizeof(uint32_t)));
        h_step_pos = static_cast<uint32_t*>(h_alloc_pinned(sizeof(uint32_t)));
        d_mtp_meta = static_cast<uint32_t*>(d_alloc(4 * sizeof(uint32_t)));
        h_mtp_meta = static_cast<uint32_t*>(h_alloc_pinned(4 * sizeof(uint32_t)));
        h_promote_cap = 2 * 1024 * 1024;
        for (uint32_t i = 0; i < kPromoteRing; i++) {
            h_promote_ring[i] = static_cast<uint8_t*>(h_alloc_pinned(h_promote_cap));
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
            d_mtp_block.hc_attn = upload_hc(mb.hc_attn);
            d_mtp_block.hc_ffn = upload_hc(mb.hc_ffn);
            d_mtp_block.attn_q = upload_qtensor(mb.attn_q);
            d_mtp_block.attn_k = upload_qtensor(mb.attn_k);
            d_mtp_block.attn_v = upload_qtensor(mb.attn_v);
            d_mtp_block.attn_output = upload_qtensor(mb.attn_output);
            d_mtp_block.attn_q_norm = upload_f32(mb.attn_q_norm);
            d_mtp_block.attn_k_norm = upload_f32(mb.attn_k_norm);
            d_mtp_block.ffn_gate_inp = upload_qtensor(mb.ffn_gate_inp);
            d_mtp_block.ffn_gate_inp_shexp = upload_f32(mb.ffn_gate_inp_shexp);
            d_mtp_block.ffn_gate_shexp = upload_qtensor(mb.ffn_gate_shexp);
            d_mtp_block.ffn_up_shexp = upload_qtensor(mb.ffn_up_shexp);
            d_mtp_block.ffn_down_shexp = upload_qtensor(mb.ffn_down_shexp);
            d_mtp_block.exp_gate_bytes = row_nbytes(mb.ffn_gate_exps.type, hidden) * cfg.moe.expert_ff;
            d_mtp_block.exp_up_bytes = row_nbytes(mb.ffn_up_exps.type, hidden) * cfg.moe.expert_ff;
            d_mtp_block.exp_down_bytes = row_nbytes(mb.ffn_down_exps.type, cfg.moe.expert_ff) * hidden;
            d_mtp_block.exp_total_bytes = d_mtp_block.exp_gate_bytes + d_mtp_block.exp_up_bytes + d_mtp_block.exp_down_bytes;

            d_mtp_eh_proj = upload_qtensor(mb.nextn_eh_proj);
            d_mtp_enorm = upload_f32(mb.nextn_enorm);
            d_mtp_hnorm = upload_f32(mb.nextn_hnorm);
            d_mtp_hc_head = upload_hc(mb.nextn_hc_head);

            d_mtp_k_q8 = static_cast<uint8_t*>(d_alloc(size_t(kMtpKvCap) * kv_row_bytes));
            d_mtp_v_q8 = static_cast<uint8_t*>(d_alloc(size_t(kMtpKvCap) * kv_row_bytes));
            d_last_h_trunk = df(size_t(kMaxLogitsBatch) * hc_dim);
            d_mtp_eh_in = df(size_t(hc) * 2 * hidden);
            d_mtp_h_cur = df(hc_dim);
            d_mtp_res_hc = df(hc_dim);

            // Single 63 MiB d_gdn_S_snap0 + 2 MiB (qkv, ba) replay buffers (saves 61 MiB VRAM!)
            d_gdn_S_snap0.resize(n_lin);
            d_gdn_qkv_save.resize(n_lin);
            d_gdn_ba_save.resize(n_lin);
            for (uint32_t i = 0; i < n_lin; i++) {
                d_gdn_S_snap0[i] = df(gdn_S_floats);
                d_gdn_qkv_save[i] = df(size_t(2) * conv_dim);
                d_gdn_ba_save[i] = df(size_t(2) * 2 * H_v);
            }
            for (int si = 0; si < 3; si++) {
                d_gdn_conv_snap[si].resize(n_lin);
                for (uint32_t i = 0; i < n_lin; i++) {
                    d_gdn_conv_snap[si][i] = df(gdn_conv_floats);
                }
                if (cfg.ple.present) d_ple_conv_snap[si] = df(ple_conv_floats);
                d_idx_tail_snap[si].resize(n_sparse);
                for (uint32_t i = 0; i < n_sparse; i++) {
                    d_idx_tail_snap[si][i] = df(size_t(pool_sz) * idx_dim);
                }
            }
        }

        // 5. Auto-size Hot MoE Expert Cache in remaining VRAM!
        size_t free_b = 0, total_b = 0;
        CUDA_OK(cudaMemGetInfo(&free_b, &total_b));
        const size_t headroom_b = size_t(ecfg.vram_headroom_mib) << 20;
        size_t budget_b = (free_b > headroom_b) ? (free_b - headroom_b) : 0;
        if (ecfg.max_moe_cache_mib > 0) {
            budget_b = std::min(budget_b, size_t(ecfg.max_moe_cache_mib) << 20);
        }

        // Reserve hot VRAM slots for blk.40 MTP (runs 2x serially per cycle -> highest ROI/MiB!)
        if (mtp_ready && d_mtp_block.exp_total_bytes > 0 && budget_b > (512ull << 20)) {
            uint32_t want_mtp = 48u;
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

        CUDA_OK(cudaMemGetInfo(&free_b, &total_b));
        st.vram_free_bytes = free_b;
        st.vram_used_bytes = total_b - free_b;
        profile_enabled = (std::getenv("F8_PROFILE") != nullptr);
        use_grouped_gpu_moe = (std::getenv("F8_GROUPED_MOE") != nullptr);
        if (const char* epb = std::getenv("F8_PREFILL_BATCH")) {
            int v = std::atoi(epb);
            if (v >= 16 && v <= int(kMaxBatch)) prefill_batch = uint32_t(v);
        }

        reset_state();
    }

    void reset_state() {
        pos = 0;
        kv_direct_mirrored = false;
        mtp_kv_count = 0;
        token_history.clear();
        for (auto* p : d_gdn_conv) CUDA_OK(cudaMemsetAsync(p, 0, gdn_conv_floats * sizeof(float), stream));
        for (auto* p : d_gdn_S) CUDA_OK(cudaMemsetAsync(p, 0, gdn_S_floats * sizeof(float), stream));
        if (d_ple_conv) CUDA_OK(cudaMemsetAsync(d_ple_conv, 0, ple_conv_floats * sizeof(float), stream));
        for (int i = 0; i < 4; i++) ple_prev[i] = -1;
        CUDA_OK(cudaStreamSynchronize(stream));
    }

    // One-time bulk copy of direct GPU KV (0..pos-1) into Zero-Copy Mapped 256K RAM when sequence
    // crosses gpu_kv_cap (~2056 tokens). Eliminates ALL per-token D2H syncs on short ctx!
    void mirror_direct_kv_to_ram() {
        if (kv_direct_mirrored || pos == 0) {
            kv_direct_mirrored = true;
            return;
        }
        const uint32_t n_copy = std::min(pos, gpu_kv_cap);
        CUDA_OK(cudaStreamSynchronize(stream));
        for (uint32_t sp = 0; sp < n_sparse; sp++) {
            ensure_kv_pages_mapped(sp, n_copy - 1);
            // n_copy <= gpu_kv_cap (~2056) < kKvPageTokens (4096) -> fits completely in page 0!
            CUDA_OK(cudaMemcpy(ram_k_host_pages[sp][0], d_k_direct_q8[sp], size_t(n_copy) * kv_row_bytes,
                               cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(ram_v_host_pages[sp][0], d_v_direct_q8[sp], size_t(n_copy) * kv_row_bytes,
                               cudaMemcpyDeviceToHost));
        }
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
            cu::launch_gemv_q(hc.down_inject.type, hc.down_inject.ptr, d_hc_xn,
                              d_hc_lo, lr + hc_cnt, hc_dim, stream);
            cu::launch_hc_lo_silu_split(d_hc_lo, d_inj, lr, hc_cnt, stream);
        } else {
            cu::launch_gemv_q(hc.down.type, hc.down.ptr, d_hc_xn, d_hc_lo, lr, hc_dim, stream);
            cu::launch_hc_lo_silu_split(d_hc_lo, nullptr, lr, hc_cnt, stream);
            if (hc.inject.ptr && d_inj) {
                cu::launch_gemv_q(hc.inject.type, hc.inject.ptr, d_hc_xn, d_inj,
                                  hc_cnt, hc_dim, stream, false, 1.0f / float(hc_cnt));
            }
        }
        cu::launch_gemv_q(hc.up.type, hc.up.ptr, d_hc_lo, d_hc_gate, hc_dim, lr, stream);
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
            cu::launch_gemm_q(hc.down_inject.type, hc.down_inject.ptr, d_hc_xn,
                              d_hc_lo, lr + hc_cnt, hc_dim, B, stream);
            // Fused silu + compact lr cols directly into d_exp_u (ZERO cudaMemcpy2DAsync!)
            cu::launch_hc_lo_silu_split_batch(d_hc_lo, d_exp_u, d_inj, lr, hc_cnt, B, stream);
            cu::launch_gemm_q(hc.up.type, hc.up.ptr, d_exp_u, d_hc_gate, hc_dim, lr, B, stream);
        } else {
            cu::launch_gemm_q(hc.down.type, hc.down.ptr, d_hc_xn, d_hc_lo, lr, hc_dim, B, stream);
            cu::launch_hc_lo_silu_split_batch(d_hc_lo, nullptr, nullptr, lr, hc_cnt, B, stream);
            if (hc.inject.ptr && d_inj) {
                cu::launch_gemm_q(hc.inject.type, hc.inject.ptr, d_hc_xn, d_inj,
                                  hc_cnt, hc_dim, B, stream, false, 1.0f / float(hc_cnt));
            }
            cu::launch_gemm_q(hc.up.type, hc.up.ptr, d_hc_lo, d_hc_gate, hc_dim, lr, B, stream);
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

        // 1. Token embedding on GPU + upload current pos for 100% graphable 256K QSA layers!
        *h_step_pos = pos;
        CUDA_OK(cudaMemcpyAsync(d_step_pos, h_step_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        const size_t emb_row_b = row_nbytes(d_token_embd.type, hidden);
        cu::launch_dequant_row(
            d_token_embd.type,
            static_cast<const uint8_t*>(d_token_embd.ptr) + size_t(token_id) * emb_row_b,
            d_emb, hidden, stream);
        cu::launch_hc_init(d_emb, d_res_hc, hc_cnt, hidden, stream);

        // Start lazy SSD Engram gather on CPU right away (overlaps with Block 0!)
        bool ple_pending = false;
        Timer t_engram;
        if (cfg.ple.present) {
            const uint32_t n_heads = cfg.ple.n_heads();
            const uint32_t hd = cfg.ple.head_dim;
            int64_t rows[32];
            ple_hash_rows(cfg.ple, token_id, ple_prev, rows);
            const size_t ple_rb = row_nbytes(m.per_layer_token_embd.type, hd);
            const auto* ple_base = static_cast<const uint8_t*>(m.per_layer_token_embd.data);
            // 16 parallel row reads across CPU threads (hits NVMe QD=16 if uncached)
            pool.parallel_range(n_heads, [&](uint32_t b0, uint32_t b1) {
                for (uint32_t h = b0; h < b1; h++) {
                    dequant_row(m.per_layer_token_embd.type,
                                ple_base + size_t(rows[h]) * ple_rb,
                                h_ple_emb + size_t(h) * hd, hd);
                }
            });
            ple_pending = true;
        }
        if (profile_enabled) prof_engram_ms += t_engram.ms();

        uint32_t lin_i = 0;
        uint32_t sp_i = 0;
        uint32_t promotions_this_tok = 0;
        bool prev_had_cpu = false;

        // 2. Trunk blocks 0..39 (ALL 40 layers execute as 1 single CUDA Graph launch/layer!)
        for (uint32_t il = 0; il < cfg.n_layers; il++) {
            const auto& b = m.blocks[il];
            const auto& db = d_blocks[il];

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
                        cu::launch_gemv_q(db.ple_key.type, db.ple_key.ptr, d_ple_emb,
                                          d_ple_key, hc_dim, hidden, stream);
                        cu::launch_gemv_q(db.ple_value.type, db.ple_value.ptr, d_ple_emb,
                                          d_ple_val, hidden, hidden, stream);
                        cu::launch_ple_mix(d_ple_key, d_ple_val, db.ple_norm_key,
                                           db.ple_norm_query, db.ple_norm_conv, db.ple_conv1d,
                                           d_ple_conv, d_res_hc, hc_cnt, hidden,
                                           cfg.ple.conv_kernel, cfg.ple.ngram_size,
                                           cfg.rms_eps, stream);
                    }
                    run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                    cu::launch_gemv_q(db.attn_qkv_gate.type, db.attn_qkv_gate.ptr,
                                      d_cur, d_gdn_proj, conv_dim + value_dim, hidden, stream);
                    cu::launch_gdn_conv_silu(d_gdn_proj, db.ssm_conv1d, d_gdn_conv[cur_lin],
                                             d_gdn_qkv, conv_dim, cfg.linear.conv_kernel, stream);
                    cu::launch_gemv_q(db.ssm_beta_alpha.type, db.ssm_beta_alpha.ptr,
                                      d_cur, d_gdn_ba, 2 * H_v, hidden, stream);
                    cu::launch_gdn_recurrent_gated(
                        d_gdn_qkv, d_gdn_proj + conv_dim, d_gdn_ba, db.ssm_dt_bias,
                        db.ssm_a, db.ssm_norm, d_gdn_S[cur_lin], d_gdn_att,
                        H_k, H_v, K_lin, cfg.rms_eps, stream);
                    cu::launch_gemv_q(db.ssm_out.type, db.ssm_out.ptr, d_gdn_att,
                                      d_sub_out, hidden, value_dim, stream);
                    cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                    run_hc_mix(db.hc_ffn, d_res_hc, d_cur, d_inject);
                    cu::launch_gemv_q(db.ffn_gate_inp.type, db.ffn_gate_inp.ptr, d_cur,
                                      d_router_logits, cfg.moe.n_experts, hidden, stream);
                    cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                         cfg.moe.n_experts, cfg.moe.n_active,
                                         cfg.moe.norm_topk, stream);
                    CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, cfg.moe.n_active * sizeof(uint32_t),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, cfg.moe.n_active * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, hidden * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                });
                if (do_ple) ple_pending = false;
                lin_i++;
                CUDA_OK(cudaEventRecord(router_ev, stream));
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
                        cu::launch_gemv_q(db.idx_k_proj.type, db.idx_k_proj.ptr, d_cur,
                                          d_idx_k_raw, idx_dim, hidden, stream);
                        cu::launch_qsa_idx_tail_update_batch(
                            d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                            d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                            nullptr, nullptr, nullptr, 0u, 1u, idx_dim, pool_sz,
                            cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                        cu::launch_gemv_q(db.attn_q.type, db.attn_q.ptr, d_cur, d_sp_qg,
                                          H_q * 2 * D_sp, hidden, stream);
                        cu::launch_gemv_q(db.attn_k.type, db.attn_k.ptr, d_cur, d_sp_k,
                                          kv_dim, hidden, stream);
                        cu::launch_gemv_q(db.attn_v.type, db.attn_v.ptr, d_cur, d_sp_v,
                                          kv_dim, hidden, stream);
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            0, 1u, cfg.rms_eps, stream, d_step_pos);
                        cu::launch_quantize_q8_0_kv_direct_dp(
                            d_sp_k, d_sp_v, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_step_pos, kv_dim, uint32_t(kv_row_bytes), 1u, stream);
                        cu::launch_qsa_attn_q8_causal_batch(
                            d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_sp_att, 0u, 1u, H_q, H_kv, D_sp, stream, d_step_pos);
                        cu::launch_gemv_q(db.attn_output.type, db.attn_output.ptr, d_sp_att,
                                          d_sub_out, hidden, H_q * D_sp, stream);
                        cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                        run_hc_mix(db.hc_ffn, d_res_hc, d_cur, d_inject);
                        cu::launch_gemv_q(db.ffn_gate_inp.type, db.ffn_gate_inp.ptr, d_cur,
                                          d_router_logits, cfg.moe.n_experts, hidden, stream);
                        cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                             cfg.moe.n_experts, cfg.moe.n_active,
                                             cfg.moe.norm_topk, stream);
                        CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, cfg.moe.n_active * sizeof(uint32_t),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, cfg.moe.n_active * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, hidden * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                    });
                    sp_i++;
                    CUDA_OK(cudaEventRecord(router_ev, stream));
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
                        cu::launch_gemv_q(db.idx_k_proj.type, db.idx_k_proj.ptr, d_cur,
                                          d_idx_k_raw, idx_dim, hidden, stream);
                        cu::launch_gemv_q(db.idx_q_proj.type, db.idx_q_proj.ptr, d_cur,
                                          d_idx_q, idx_h * idx_dim, hidden, stream);
                        cu::launch_qsa_idx_tail_update_batch(
                            d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                            d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                            nullptr, nullptr, nullptr, 0u, 1u, idx_dim, pool_sz,
                            cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                        cu::launch_qsa_indexer_score_q8_batch(
                            d_idx_q, db.idx_q_norm, d_idx_pool_q8[cur_sp], d_idx_scores,
                            max_pools, 0u, 0u, pool_sz, 1u,
                            idx_h, idx_dim, cfg.sparse.rotary_dim,
                            cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                        cu::launch_qsa_topk_union_gpu(
                            d_idx_scores, max_pools, 0u, pool_sz, 1u,
                            max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                            d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                            d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                            d_u_info, stream, d_step_pos);
                        CUDA_OK(cudaEventRecord(qsa_ev, stream));

                        CUDA_OK(cudaStreamWaitEvent(copy_stream, qsa_ev, 0));
                        cu::launch_qsa_gather_mapped_hist(
                            d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            max_k_pools, 0u, pool_sz, uint32_t(kv_row_bytes), copy_stream, d_step_pos);
                        CUDA_OK(cudaEventRecord(qsa_copy_ev, copy_stream));

                        cu::launch_gemv_q(db.attn_q.type, db.attn_q.ptr, d_cur, d_sp_qg,
                                          H_q * 2 * D_sp, hidden, stream);
                        cu::launch_gemv_q(db.attn_k.type, db.attn_k.ptr, d_cur, d_sp_k,
                                          kv_dim, hidden, stream);
                        cu::launch_gemv_q(db.attn_v.type, db.attn_v.ptr, d_cur, d_sp_v,
                                          kv_dim, hidden, stream);
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            0, 1u, cfg.rms_eps, stream, d_step_pos);
                        cu::launch_quantize_q8_0_to_paged(
                            d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            0u, kv_dim, uint32_t(kv_row_bytes), 1u, stream, d_step_pos);

                        CUDA_OK(cudaStreamWaitEvent(stream, qsa_copy_ev, 0));
                        cu::launch_qsa_gather_mapped_tail(
                            d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            0u, pool_sz, uint32_t(kv_row_bytes), stream, d_step_pos);
                        cu::launch_qsa_attn_q8_indexed(
                            d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                            d_qsa_map, max_sel_cap, d_qsa_nsel,
                            d_sp_att, 1u, H_q, H_kv, D_sp, stream);
                        cu::launch_gemv_q(db.attn_output.type, db.attn_output.ptr, d_sp_att,
                                          d_sub_out, hidden, H_q * D_sp, stream);
                        cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                        run_hc_mix(db.hc_ffn, d_res_hc, d_cur, d_inject);
                        cu::launch_gemv_q(db.ffn_gate_inp.type, db.ffn_gate_inp.ptr, d_cur,
                                          d_router_logits, cfg.moe.n_experts, hidden, stream);
                        cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                             cfg.moe.n_experts, cfg.moe.n_active,
                                             cfg.moe.norm_topk, stream);
                        CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, cfg.moe.n_active * sizeof(uint32_t),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, cfg.moe.n_active * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, hidden * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                    });
                    sp_i++;
                    CUDA_OK(cudaEventRecord(router_ev, stream));
                } else {
                    // Fallback only for synthetic models without QSA indexer
                    if (prev_had_cpu) {
                        CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        cu::launch_hc_combine_add(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
                        prev_had_cpu = false;
                    }
                    run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                    if (n_tok <= gpu_kv_cap && !need_sparse_select) {
                        cu::launch_gemv_q(db.attn_q.type, db.attn_q.ptr, d_cur, d_sp_qg,
                                          H_q * 2 * D_sp, hidden, stream);
                        cu::launch_gemv_q(db.attn_k.type, db.attn_k.ptr, d_cur, d_sp_k,
                                          kv_dim, hidden, stream);
                        cu::launch_gemv_q(db.attn_v.type, db.attn_v.ptr, d_cur, d_sp_v,
                                          kv_dim, hidden, stream);
                        cu::launch_qsa_qk_norm_rope(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            int32_t(pos), cfg.rms_eps, stream);
                        uint8_t* dk_dst = d_k_direct_q8[cur_sp] + size_t(pos) * kv_row_bytes;
                        uint8_t* dv_dst = d_v_direct_q8[cur_sp] + size_t(pos) * kv_row_bytes;
                        cu::launch_quantize_q8_0(d_sp_k, dk_dst, kv_dim, stream);
                        cu::launch_quantize_q8_0(d_sp_v, dv_dst, kv_dim, stream);
                        cu::launch_qsa_attn_q8(d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp],
                                               d_v_direct_q8[cur_sp], d_sp_att, n_tok,
                                               H_q, H_kv, D_sp, stream);
                    } else {
                        if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                        ensure_kv_pages_mapped(cur_sp, pos);
                        cu::launch_gemv_q(db.attn_q.type, db.attn_q.ptr, d_cur, d_sp_qg,
                                          H_q * 2 * D_sp, hidden, stream);
                        cu::launch_gemv_q(db.attn_k.type, db.attn_k.ptr, d_cur, d_sp_k,
                                          kv_dim, hidden, stream);
                        cu::launch_gemv_q(db.attn_v.type, db.attn_v.ptr, d_cur, d_sp_v,
                                          kv_dim, hidden, stream);
                        cu::launch_qsa_qk_norm_rope(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            int32_t(pos), cfg.rms_eps, stream);
                        cu::launch_quantize_q8_0_to_paged(
                            d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            pos, kv_dim, uint32_t(kv_row_bytes), 1, stream);
                        CUDA_OK(cudaStreamSynchronize(stream));
                        const uint32_t n_sel = std::min(n_tok, max_sel_cap);
                        for (uint32_t j = 0; j < n_sel; j++) {
                            const size_t dst_off = size_t(j) * kv_row_bytes;
                            std::memcpy(h_k_sel_q8 + dst_off, kv_k_cptr(cur_sp, j), kv_row_bytes);
                            std::memcpy(h_v_sel_q8 + dst_off, kv_v_cptr(cur_sp, j), kv_row_bytes);
                        }
                        CUDA_OK(cudaMemcpyAsync(d_k_sel_q8, h_k_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                cudaMemcpyHostToDevice, stream));
                        CUDA_OK(cudaMemcpyAsync(d_v_sel_q8, h_v_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                cudaMemcpyHostToDevice, stream));
                        cu::launch_qsa_attn_q8(d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                                               d_sp_att, n_sel, H_q, H_kv, D_sp, stream);
                    }
                    sp_i++;
                    launch_or_capture(g1_qsa_ffn_pre[il], [&] {
                        cu::launch_gemv_q(db.attn_output.type, db.attn_output.ptr, d_sp_att,
                                          d_sub_out, hidden, H_q * D_sp, stream);
                        cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                        run_hc_mix(db.hc_ffn, d_res_hc, d_cur, d_inject);
                        cu::launch_gemv_q(db.ffn_gate_inp.type, db.ffn_gate_inp.ptr, d_cur,
                                          d_router_logits, cfg.moe.n_experts, hidden, stream);
                        cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                             cfg.moe.n_experts, cfg.moe.n_active,
                                             cfg.moe.norm_topk, stream);
                        CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, cfg.moe.n_active * sizeof(uint32_t),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, cfg.moe.n_active * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, hidden * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                    });
                    CUDA_OK(cudaEventRecord(router_ev, stream));
                }
            }

            // IMMEDIATELY start Shared Expert on GPU via CUDA Graph (6 calls -> 1 call!)
            launch_or_capture(g1_shexp[il], [&] {
                CUDA_OK(cudaMemsetAsync(d_sub_out, 0, hidden * sizeof(float), stream));
                cu::launch_gemv_q(db.ffn_gate_shexp.type, db.ffn_gate_shexp.ptr,
                                  d_cur, d_exp_g, cfg.moe.shared_ff, hidden, stream);
                cu::launch_gemv_q(db.ffn_up_shexp.type, db.ffn_up_shexp.ptr,
                                  d_cur, d_exp_u, cfg.moe.shared_ff, hidden, stream);
                cu::launch_silu_mul(d_exp_g, d_exp_u, cfg.moe.shared_ff, stream);
                cu::launch_gemv_q(db.ffn_down_shexp.type, db.ffn_down_shexp.ptr,
                                  d_exp_g, d_sh_out, hidden, cfg.moe.shared_ff, stream);
                cu::launch_shared_gate_add(db.ffn_gate_inp_shexp, d_cur, d_sh_out,
                                           d_sub_out, hidden, stream);
            });

            // Wait for tiny router result (8 KB D2H)
            Timer t_rw;
            CUDA_OK(cudaEventSynchronize(router_ev));
            if (profile_enabled) prof_router_wait_ms += t_rw.ms();

            // Partition active experts into VRAM-hits (fused 2-kernel GPU batch) vs RAM-misses (CPU)
            auto& mc = moe_cache[il];
            cu::GpuHitBatch gpu_batch;
            uint32_t cpu_ids[kMaxActiveExperts];
            float cpu_w[kMaxActiveExperts];
            uint32_t n_cpu = 0;

            for (uint32_t i = 0; i < cfg.moe.n_active; i++) {
                const uint32_t eid = h_top_idx[i];
                const float w = h_top_w[i];
                mc.freq[eid]++;
                int32_t slot = mc.n_slots > 0 ? mc.expert_to_slot[eid] : -1;
                if (slot >= 0) {
                    st.moe_hits++;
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
                cu::launch_moe_gpu_hits_fused(
                    mc.d_pool, gpu_batch,
                    b.ffn_gate_exps.type, db.exp_gate_bytes,
                    b.ffn_up_exps.type, db.exp_up_bytes,
                    b.ffn_down_exps.type,
                    d_cur, d_moe_act, d_sub_out,
                    hidden, cfg.moe.expert_ff, stream);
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

                // Dynamic hot-expert promotion: fill empty slots fast, then bounded evictions!
                Timer t_pr;
                if (ecfg.enable_dynamic_cache && mc.n_slots > 0) {
                    const uint32_t lim = (mc.next_free_slot < mc.n_slots) ? 40u : ecfg.max_promotions_per_tok;
                    for (uint32_t ci = 0; ci < n_cpu && promotions_this_tok < lim; ci++) {
                        uint32_t eid = cpu_ids[ci];
                        if (mc.next_free_slot < mc.n_slots) {
                            upload_expert_to_slot(il, eid, mc.next_free_slot++, true);
                            st.moe_promotions++;
                            promotions_this_tok++;
                        } else if (mc.freq[eid] >= 2) {
                            // Find coldest slot in this layer
                            uint32_t min_f = mc.freq[eid];
                            int32_t victim = -1;
                            for (uint32_t sl = 0; sl < mc.n_slots; sl++) {
                                int32_t ce = mc.slot_to_expert[sl];
                                if (ce >= 0 && mc.freq[ce] < min_f) {
                                    min_f = mc.freq[ce];
                                    victim = int32_t(sl);
                                    if (min_f <= 1) break;
                                }
                            }
                            if (victim >= 0) {
                                upload_expert_to_slot(il, eid, uint32_t(victim), true);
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

        if (mtp_ready && !prev_had_cpu) {
            CUDA_OK(cudaMemcpyAsync(d_last_h_trunk, d_res_hc, size_t(hc_dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
        }

        token_history.push_back(token_id);
        pos++;
        maybe_decay_freq(1);

        if (!compute_logits) return -1;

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
                cu::launch_gemv_q(d_output_weight.type, d_output_weight.ptr, d_cur,
                                  d_logits, cfg.vocab, hidden, stream);
                cu::launch_argmax(d_logits, d_argmax_id, cfg.vocab, stream);
                CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
            });
        } else {
            run_hc_mix(d_output_hc, d_res_hc, d_cur, nullptr);
            cu::launch_gemv_q(d_output_weight.type, d_output_weight.ptr, d_cur,
                              d_logits, cfg.vocab, hidden, stream);
            cu::launch_argmax(d_logits, d_argmax_id, cfg.vocab, stream);
            CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(logits_out, d_logits, size_t(cfg.vocab) * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
        }
        CUDA_OK(cudaStreamSynchronize(stream));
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

    // Batched forward pass for B tokens (1 <= B <= kMaxBatch).
    // Used by BOTH chunked prefill (B=128) and MTP speculative verify (B=3)!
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
        F8_CHECK(B <= kMaxBatch, "step_batch: B > kMaxBatch");
        F8_CHECK(pos + B <= ecfg.max_ctx, "Qwen4CudaEngine: sequence exceeded max_ctx");
        if (compute_all_logits) F8_CHECK(B <= kMaxLogitsBatch, "compute_all_logits requires B <= 4");
        if (save_spec_snaps) F8_CHECK(mtp_ready && B <= kMaxLogitsBatch, "save_spec_snaps requires mtp_ready and B <= 4");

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

        // 1. Batch token embedding lookup + upload start_pos for 100% graphable 256K QSA layers!
        *h_step_pos = start_pos;
        CUDA_OK(cudaMemcpyAsync(d_step_pos, h_step_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        std::memcpy(h_tok_ids, toks, B * sizeof(int32_t));
        CUDA_OK(cudaMemcpyAsync(d_tok_ids, h_tok_ids, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        cu::launch_dequant_rows_batch(d_token_embd.type, d_token_embd.ptr, d_tok_ids, d_emb, hidden, B, stream);
        cu::launch_hc_init_batch(d_emb, d_res_hc, hc_cnt, hidden, B, stream);

        // Lazy SSD Engram gather for all B tokens (sequential hash update -> parallel NVMe read!)
        bool ple_pending = false;
        if (cfg.ple.present) {
            const uint32_t n_heads = cfg.ple.n_heads();
            const uint32_t hd = cfg.ple.head_dim;
            int64_t* all_rows = ple_all_rows_buf;
            for (uint32_t t = 0; t < B; t++) {
                ple_hash_rows(cfg.ple, toks[t], ple_prev, all_rows + size_t(t) * n_heads);
                if (save_spec_snaps && t + 1 < B && t < 3) {
                    for (int k = 0; k < 4; k++) ple_prev_snap[t][k] = ple_prev[k];
                }
            }
            const size_t ple_rb = row_nbytes(m.per_layer_token_embd.type, hd);
            const auto* ple_base = static_cast<const uint8_t*>(m.per_layer_token_embd.data);
            pool.parallel_range(B * n_heads, [&](uint32_t b0, uint32_t b1) {
                for (uint32_t idx = b0; idx < b1; idx++) {
                    const uint32_t t = idx / n_heads;
                    const uint32_t h = idx % n_heads;
                    dequant_row(m.per_layer_token_embd.type,
                                ple_base + size_t(all_rows[idx]) * ple_rb,
                                h_ple_emb + size_t(t) * hidden + size_t(h) * hd, hd);
                }
            });
            ple_pending = true;
        }
        if (profile_enabled && save_spec_snaps) bp_engram = t_batch_all.ms();

        uint32_t lin_i = 0;
        uint32_t sp_i = 0;
        uint32_t promotions_this_batch = 0;
        auto& cpu_tasks = cpu_tasks_buf;
        if (cpu_tasks.capacity() < size_t(B) * cfg.moe.n_active) {
            cpu_tasks.reserve(size_t(B) * cfg.moe.n_active);
        }
        bool prev_had_cpu = false;
        const bool use_gspec = (save_spec_snaps && B >= 2 && B <= 4);
        const uint32_t gbi = use_gspec ? (B - 2) : 0;

        // 2. Trunk blocks 0..39
        for (uint32_t il = 0; il < cfg.n_layers; il++) {
            const auto& b = m.blocks[il];
            const auto& db = d_blocks[il];

            // Non-graphed PLE (prefill B > 4 only; for B in {2,3,4} PLE is fused inside g_spec_gdn[1]!)
            if (!use_gspec && db.has_ple && ple_pending) {
                CUDA_OK(cudaMemcpyAsync(d_ple_emb, h_ple_emb, size_t(B) * hidden * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
                cu::launch_gemm_q(db.ple_key.type, db.ple_key.ptr, d_ple_emb, d_ple_key, hc_dim, hidden, B, stream);
                cu::launch_gemm_q(db.ple_value.type, db.ple_value.ptr, d_ple_emb, d_ple_val, hidden, hidden, B, stream);
                for (uint32_t t = 0; t < B; t++) {
                    cu::launch_ple_mix(d_ple_key + size_t(t) * hc_dim,
                                       d_ple_val + size_t(t) * hidden,
                                       db.ple_norm_key, db.ple_norm_query, db.ple_norm_conv, db.ple_conv1d,
                                       d_ple_conv, d_res_hc + size_t(t) * hc_dim,
                                       hc_cnt, hidden, cfg.ple.conv_kernel, cfg.ple.ngram_size,
                                       cfg.rms_eps, stream);
                    if (save_spec_snaps && t + 1 < B && t < 3) {
                        CUDA_OK(cudaMemcpyAsync(d_ple_conv_snap[t], d_ple_conv,
                                                ple_conv_floats * sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream));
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
                        cu::launch_gemm_q(db.ple_key.type, db.ple_key.ptr, d_ple_emb, d_ple_key, hc_dim, hidden, B, stream);
                        cu::launch_gemm_q(db.ple_value.type, db.ple_value.ptr, d_ple_emb, d_ple_val, hidden, hidden, B, stream);
                        for (uint32_t t = 0; t < B; t++) {
                            cu::launch_ple_mix(d_ple_key + size_t(t) * hc_dim,
                                               d_ple_val + size_t(t) * hidden,
                                               db.ple_norm_key, db.ple_norm_query, db.ple_norm_conv, db.ple_conv1d,
                                               d_ple_conv, d_res_hc + size_t(t) * hc_dim,
                                               hc_cnt, hidden, cfg.ple.conv_kernel, cfg.ple.ngram_size,
                                               cfg.rms_eps, stream);
                            if (t + 1 < B && t < 3) {
                                CUDA_OK(cudaMemcpyAsync(d_ple_conv_snap[t], d_ple_conv,
                                                        ple_conv_floats * sizeof(float),
                                                        cudaMemcpyDeviceToDevice, stream));
                            }
                        }
                    }
                    run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                    cu::launch_gemm_q(db.attn_qkv_gate.type, db.attn_qkv_gate.ptr,
                                      d_cur, d_gdn_proj, conv_dim + value_dim, hidden, B, stream);
                    cu::launch_gdn_conv_silu_batch(
                        d_gdn_proj, db.ssm_conv1d, d_gdn_conv[cur_lin],
                        d_gdn_qkv, conv_dim, conv_dim + value_dim,
                        cfg.linear.conv_kernel, B, stream,
                        d_gdn_conv_snap[0][cur_lin],
                        (B >= 3) ? d_gdn_conv_snap[1][cur_lin] : nullptr,
                        (B >= 4) ? d_gdn_conv_snap[2][cur_lin] : nullptr);
                    cu::launch_gemm_q(db.ssm_beta_alpha.type, db.ssm_beta_alpha.ptr,
                                      d_cur, d_gdn_ba, 2 * H_v, hidden, B, stream);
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
                    cu::launch_gemm_q(db.ssm_out.type, db.ssm_out.ptr, d_gdn_att,
                                      d_sub_out, hidden, value_dim, B, stream);
                    cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                    run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
                    cu::launch_gemm_q(db.ffn_gate_inp.type, db.ffn_gate_inp.ptr, d_cur,
                                      d_router_logits, cfg.moe.n_experts, hidden, B, stream);
                    cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                               cfg.moe.n_experts, cfg.moe.n_active,
                                               cfg.moe.norm_topk, B, stream);
                    CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, size_t(B) * cfg.moe.n_active * sizeof(uint32_t),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, size_t(B) * cfg.moe.n_active * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, size_t(B) * hidden * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                });
                if (do_ple) ple_pending = false;
                lin_i++;
                if (profile_enabled && save_spec_snaps) bp_attn += t_ba.ms();
                CUDA_OK(cudaEventRecord(router_ev, stream));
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
                        cu::launch_gemm_q(db.idx_k_proj.type, db.idx_k_proj.ptr,
                                          d_cur, d_idx_k_raw, idx_dim, hidden, B, stream);
                        cu::launch_qsa_idx_tail_update_batch(
                            d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                            d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                            d_idx_tail_snap[0][cur_sp],
                            (B >= 3) ? d_idx_tail_snap[1][cur_sp] : nullptr,
                            (B >= 4) ? d_idx_tail_snap[2][cur_sp] : nullptr,
                            0u, B, idx_dim, pool_sz, cfg.sparse.rotary_dim,
                            cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                        cu::launch_gemm_q(db.attn_q.type, db.attn_q.ptr, d_cur, d_sp_qg,
                                          H_q * 2 * D_sp, hidden, B, stream);
                        cu::launch_gemm_q(db.attn_k.type, db.attn_k.ptr, d_cur, d_sp_k,
                                          kv_dim, hidden, B, stream);
                        cu::launch_gemm_q(db.attn_v.type, db.attn_v.ptr, d_cur, d_sp_v,
                                          kv_dim, hidden, B, stream);
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            0, B, cfg.rms_eps, stream, d_step_pos);
                        cu::launch_quantize_q8_0_kv_direct_dp(
                            d_sp_k, d_sp_v, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_step_pos, kv_dim, uint32_t(kv_row_bytes), B, stream);
                        cu::launch_qsa_attn_q8_causal_batch(
                            d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_sp_att, 0u, B, H_q, H_kv, D_sp, stream, d_step_pos);
                        cu::launch_gemm_q(db.attn_output.type, db.attn_output.ptr, d_sp_att,
                                          d_sub_out, hidden, H_q * D_sp, B, stream);
                        cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                        run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
                        cu::launch_gemm_q(db.ffn_gate_inp.type, db.ffn_gate_inp.ptr, d_cur,
                                          d_router_logits, cfg.moe.n_experts, hidden, B, stream);
                        cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                                   cfg.moe.n_experts, cfg.moe.n_active,
                                                   cfg.moe.norm_topk, B, stream);
                        CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, size_t(B) * cfg.moe.n_active * sizeof(uint32_t),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, size_t(B) * cfg.moe.n_active * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, size_t(B) * hidden * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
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
                        cu::launch_gemm_q(db.idx_k_proj.type, db.idx_k_proj.ptr,
                                          d_cur, d_idx_k_raw, idx_dim, hidden, B, stream);
                        cu::launch_gemm_q(db.idx_q_proj.type, db.idx_q_proj.ptr,
                                          d_cur, d_idx_q, idx_h * idx_dim, hidden, B, stream);
                        cu::launch_qsa_idx_tail_update_batch(
                            d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                            d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                            d_idx_tail_snap[0][cur_sp],
                            (B >= 3) ? d_idx_tail_snap[1][cur_sp] : nullptr,
                            (B >= 4) ? d_idx_tail_snap[2][cur_sp] : nullptr,
                            0u, B, idx_dim, pool_sz, cfg.sparse.rotary_dim,
                            cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                        cu::launch_qsa_indexer_score_q8_batch(
                            d_idx_q, db.idx_q_norm,
                            d_idx_pool_q8[cur_sp], d_idx_scores, max_pools, 0u,
                            0u, pool_sz, B, idx_h, idx_dim,
                            cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            cfg.rms_eps, stream, d_step_pos);
                        cu::launch_qsa_topk_union_gpu(
                            d_idx_scores, max_pools, 0u, pool_sz, B,
                            max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                            d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                            d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                            d_u_info, stream, d_step_pos);
                        CUDA_OK(cudaEventRecord(qsa_ev, stream));

                        CUDA_OK(cudaStreamWaitEvent(copy_stream, qsa_ev, 0));
                        cu::launch_qsa_gather_mapped_hist(
                            d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            B * max_k_pools, 0u, pool_sz, uint32_t(kv_row_bytes), copy_stream, d_step_pos);
                        CUDA_OK(cudaEventRecord(qsa_copy_ev, copy_stream));

                        cu::launch_gemm_q(db.attn_q.type, db.attn_q.ptr, d_cur, d_sp_qg,
                                          H_q * 2 * D_sp, hidden, B, stream);
                        cu::launch_gemm_q(db.attn_k.type, db.attn_k.ptr, d_cur, d_sp_k,
                                          kv_dim, hidden, B, stream);
                        cu::launch_gemm_q(db.attn_v.type, db.attn_v.ptr, d_cur, d_sp_v,
                                          kv_dim, hidden, B, stream);
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            0, B, cfg.rms_eps, stream, d_step_pos);
                        cu::launch_quantize_q8_0_to_paged(
                            d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            0u, kv_dim, uint32_t(kv_row_bytes), B, stream, d_step_pos);

                        CUDA_OK(cudaStreamWaitEvent(stream, qsa_copy_ev, 0));
                        cu::launch_qsa_gather_mapped_tail(
                            d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            0u, pool_sz, uint32_t(kv_row_bytes), stream, d_step_pos);
                        cu::launch_qsa_attn_q8_indexed(
                            d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                            d_qsa_map, max_sel_cap, d_qsa_nsel,
                            d_sp_att, B, H_q, H_kv, D_sp, stream);
                        cu::launch_gemm_q(db.attn_output.type, db.attn_output.ptr, d_sp_att,
                                          d_sub_out, hidden, H_q * D_sp, B, stream);
                        cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                        run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
                        cu::launch_gemm_q(db.ffn_gate_inp.type, db.ffn_gate_inp.ptr, d_cur,
                                          d_router_logits, cfg.moe.n_experts, hidden, B, stream);
                        cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                                   cfg.moe.n_experts, cfg.moe.n_active,
                                                   cfg.moe.norm_topk, B, stream);
                        CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, size_t(B) * cfg.moe.n_active * sizeof(uint32_t),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, size_t(B) * cfg.moe.n_active * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, size_t(B) * hidden * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                    });
                }
                sp_i++;
                if (profile_enabled && save_spec_snaps) bp_attn += t_ba.ms();
                CUDA_OK(cudaEventRecord(router_ev, stream));
            } else {
                if (db.is_linear) {
                    run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                    cu::launch_gemm_q(db.attn_qkv_gate.type, db.attn_qkv_gate.ptr,
                                      d_cur, d_gdn_proj, conv_dim + value_dim, hidden, B, stream);
                    cu::launch_gdn_conv_silu_batch(
                        d_gdn_proj, db.ssm_conv1d, d_gdn_conv[lin_i],
                        d_gdn_qkv, conv_dim, conv_dim + value_dim,
                        cfg.linear.conv_kernel, B, stream,
                        save_spec_snaps ? d_gdn_conv_snap[0][lin_i] : nullptr,
                        (save_spec_snaps && B >= 3) ? d_gdn_conv_snap[1][lin_i] : nullptr,
                        (save_spec_snaps && B >= 4) ? d_gdn_conv_snap[2][lin_i] : nullptr);
                    cu::launch_gemm_q(db.ssm_beta_alpha.type, db.ssm_beta_alpha.ptr,
                                      d_cur, d_gdn_ba, 2 * H_v, hidden, B, stream);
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
                    cu::launch_gemm_q(db.ssm_out.type, db.ssm_out.ptr, d_gdn_att,
                                      d_sub_out, hidden, value_dim, B, stream);
                    lin_i++;
                } else {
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
                            if (db.idx_k_proj.ptr) {
                                cu::launch_gemm_q(db.idx_k_proj.type, db.idx_k_proj.ptr,
                                                  d_cur, d_idx_k_raw, idx_dim, hidden, B, stream);
                            }
                            if (db.idx_q_proj.ptr) {
                                cu::launch_gemm_q(db.idx_q_proj.type, db.idx_q_proj.ptr,
                                                  d_cur, d_idx_q, idx_h * idx_dim, hidden, B, stream);
                            }
                        });
                    } else {
                        run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                        if (db.idx_k_proj.ptr) {
                            cu::launch_gemm_q(db.idx_k_proj.type, db.idx_k_proj.ptr,
                                              d_cur, d_idx_k_raw, idx_dim, hidden, B, stream);
                        }
                    }
                    if (db.idx_k_proj.ptr) {
                        cu::launch_qsa_idx_tail_update_batch(
                            d_idx_k_raw, d_idx_raw_tail[sp_i], db.idx_k_norm,
                            d_idx_pool_q8[sp_i], idx_pool_row_bytes,
                            save_spec_snaps ? d_idx_tail_snap[0][sp_i] : nullptr,
                            (save_spec_snaps && B >= 3) ? d_idx_tail_snap[1][sp_i] : nullptr,
                            (save_spec_snaps && B >= 4) ? d_idx_tail_snap[2][sp_i] : nullptr,
                            start_pos, B, idx_dim, pool_sz, cfg.sparse.rotary_dim,
                            cfg.sparse.rope_theta, cfg.rms_eps, stream);
                    }

                    auto emit_qsa_qkv = [&] {
                        if (use_gspec) {
                            launch_or_capture(g_spec_qsa_qkv[gbi][sp_i], [&] {
                                cu::launch_gemm_q(db.attn_q.type, db.attn_q.ptr, d_cur, d_sp_qg,
                                                  H_q * 2 * D_sp, hidden, B, stream);
                                cu::launch_gemm_q(db.attn_k.type, db.attn_k.ptr, d_cur, d_sp_k,
                                                  kv_dim, hidden, B, stream);
                                cu::launch_gemm_q(db.attn_v.type, db.attn_v.ptr, d_cur, d_sp_v,
                                                  kv_dim, hidden, B, stream);
                            });
                        } else {
                            cu::launch_gemm_q(db.attn_q.type, db.attn_q.ptr, d_cur, d_sp_qg,
                                              H_q * 2 * D_sp, hidden, B, stream);
                            cu::launch_gemm_q(db.attn_k.type, db.attn_k.ptr, d_cur, d_sp_k,
                                              kv_dim, hidden, B, stream);
                            cu::launch_gemm_q(db.attn_v.type, db.attn_v.ptr, d_cur, d_sp_v,
                                              kv_dim, hidden, B, stream);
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
                        cu::launch_quantize_q8_0(
                            d_sp_k, d_k_direct_q8[sp_i] + size_t(start_pos) * kv_row_bytes,
                            B * kv_dim, stream);
                        cu::launch_quantize_q8_0(
                            d_sp_v, d_v_direct_q8[sp_i] + size_t(start_pos) * kv_row_bytes,
                            B * kv_dim, stream);
                        cu::launch_qsa_attn_q8_causal_batch(
                            d_sp_q, d_sp_gate, d_k_direct_q8[sp_i], d_v_direct_q8[sp_i],
                            d_sp_att, start_pos, B, H_q, H_kv, D_sp, stream);
                    } else if (db.idx_q_proj.ptr && B <= kMaxLogitsBatch) {
                        // OVERLAPPED 100% GPU-Autonomous 256K QSA for MTP verify (B <= 4):
                        //   1) Score 256K Q8_0 pools + Parallel Shared-Mem Top-K/Union -> record qsa_ev
                        //   2) copy_stream gathers 99.9% historical pools over PCIe CONCURRENTLY with attn_q/k/v!
                        //   3) stream runs attn_q/k/v + qk_norm_rope + quantize_to_paged -> wait qsa_copy_ev -> tail + GQA-8!
                        if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                        ensure_kv_pages_mapped(sp_i, start_pos + B - 1);
                        if (!use_gspec) {
                            cu::launch_gemm_q(db.idx_q_proj.type, db.idx_q_proj.ptr, d_cur,
                                              d_idx_q, idx_h * idx_dim, hidden, B, stream);
                        }
                        const uint32_t max_np = (start_pos + B) / pool_sz;
                        const uint32_t hist_pool_lim = start_pos / pool_sz;
                        const uint32_t max_u = std::min<uint32_t>(max_np, B * max_k_pools);
                        cu::launch_qsa_indexer_score_q8_batch(
                            d_idx_q, db.idx_q_norm,
                            d_idx_pool_q8[sp_i], d_idx_scores, max_pools, max_np,
                            start_pos, pool_sz, B, idx_h, idx_dim,
                            cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            cfg.rms_eps, stream);
                        cu::launch_qsa_topk_union_gpu(
                            d_idx_scores, max_pools, start_pos, pool_sz, B,
                            max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                            d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                            d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                            d_u_info, stream);
                        CUDA_OK(cudaEventRecord(qsa_ev, stream));

                        CUDA_OK(cudaStreamWaitEvent(copy_stream, qsa_ev, 0));
                        cu::launch_qsa_gather_mapped_hist(
                            d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            max_u, hist_pool_lim, pool_sz, uint32_t(kv_row_bytes), copy_stream);
                        CUDA_OK(cudaEventRecord(qsa_copy_ev, copy_stream));
                        (void)cudaStreamQuery(copy_stream);

                        emit_qsa_qkv();
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            int32_t(start_pos), B, cfg.rms_eps, stream);
                        cu::launch_quantize_q8_0_to_paged(
                            d_sp_k, d_sp_v, d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                            start_pos, kv_dim, uint32_t(kv_row_bytes), B, stream);

                        CUDA_OK(cudaStreamWaitEvent(stream, qsa_copy_ev, 0));
                        cu::launch_qsa_gather_mapped_tail(
                            d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            hist_pool_lim, pool_sz, uint32_t(kv_row_bytes), stream);
                        cu::launch_qsa_attn_q8_indexed(
                            d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                            d_qsa_map, max_sel_cap, d_qsa_nsel,
                            d_sp_att, B, H_q, H_kv, D_sp, stream);
                    } else {
                        // 100% GPU-Autonomous 256K QSA for large-batch prefill (B <= 128) or no-indexer test
                        if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                        ensure_kv_pages_mapped(sp_i, start_pos + B - 1);
                        emit_qsa_qkv();
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            int32_t(start_pos), B, cfg.rms_eps, stream);
                        cu::launch_quantize_q8_0_to_paged(
                            d_sp_k, d_sp_v, d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                            start_pos, kv_dim, uint32_t(kv_row_bytes), B, stream);
                        if (db.idx_q_proj.ptr) {
                            cu::launch_gemm_q(db.idx_q_proj.type, db.idx_q_proj.ptr, d_cur,
                                              d_idx_q, idx_h * idx_dim, hidden, B, stream);
                            for (uint32_t t0 = 0; t0 < B; t0 += kMaxLogitsBatch) {
                                const uint32_t cb = std::min<uint32_t>(kMaxLogitsBatch, B - t0);
                                const uint32_t s_pos = start_pos + t0;
                                const uint32_t max_np = (s_pos + cb) / pool_sz;
                                cu::launch_qsa_indexer_score_q8_batch(
                                    d_idx_q + size_t(t0) * idx_h * idx_dim, db.idx_q_norm,
                                    d_idx_pool_q8[sp_i], d_idx_scores, max_pools, max_np,
                                    s_pos, pool_sz, cb, idx_h, idx_dim,
                                    cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                                    cfg.rms_eps, stream);
                                cu::launch_qsa_topk_union_gpu(
                                    d_idx_scores, max_pools, s_pos, pool_sz, cb,
                                    max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                                    d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                                    d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                                    d_u_info, stream);
                                const uint32_t max_u = std::min<uint32_t>(max_np, cb * max_k_pools);
                                cu::launch_qsa_gather_mapped(
                                    d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                                    d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                                    max_u, pool_sz, uint32_t(kv_row_bytes), stream);
                                cu::launch_qsa_attn_q8_indexed(
                                    d_sp_q + size_t(t0) * H_q * D_sp,
                                    d_sp_gate + size_t(t0) * H_q * D_sp,
                                    d_k_sel_q8, d_v_sel_q8,
                                    d_qsa_map, max_sel_cap, d_qsa_nsel,
                                    d_sp_att + size_t(t0) * H_q * D_sp,
                                    cb, H_q, H_kv, D_sp, stream);
                            }
                        } else {
                            // Fallback only for synthetic unit-test models without QSA indexer
                            CUDA_OK(cudaStreamSynchronize(stream));
                            for (uint32_t t = 0; t < B; t++) {
                                const uint32_t n_sel = std::min(start_pos + t + 1, max_sel_cap);
                                for (uint32_t j = 0; j < n_sel; j++) {
                                    const size_t doff = size_t(j) * kv_row_bytes;
                                    std::memcpy(h_k_sel_q8 + doff, kv_k_cptr(sp_i, j), kv_row_bytes);
                                    std::memcpy(h_v_sel_q8 + doff, kv_v_cptr(sp_i, j), kv_row_bytes);
                                }
                                CUDA_OK(cudaMemcpyAsync(d_k_sel_q8, h_k_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                        cudaMemcpyHostToDevice, stream));
                                CUDA_OK(cudaMemcpyAsync(d_v_sel_q8, h_v_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                        cudaMemcpyHostToDevice, stream));
                                cu::launch_qsa_attn_q8(d_sp_q + size_t(t) * H_q * D_sp,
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
                            cu::launch_gemm_q(db.attn_output.type, db.attn_output.ptr, d_sp_att,
                                              d_sub_out, hidden, H_q * D_sp, B, stream);
                        }
                        cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                        run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
                        cu::launch_gemm_q(db.ffn_gate_inp.type, db.ffn_gate_inp.ptr, d_cur,
                                          d_router_logits, cfg.moe.n_experts, hidden, B, stream);
                        cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                                   cfg.moe.n_experts, cfg.moe.n_active,
                                                   cfg.moe.norm_topk, B, stream);
                        CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, size_t(B) * cfg.moe.n_active * sizeof(uint32_t),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, size_t(B) * cfg.moe.n_active * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, size_t(B) * hidden * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
                    });
                    if (profile_enabled && save_spec_snaps) bp_attn += t_ba.ms();
                    CUDA_OK(cudaEventRecord(router_ev, stream));
                } else {
                    if (!db.is_linear) {
                        cu::launch_gemm_q(db.attn_output.type, db.attn_output.ptr, d_sp_att,
                                          d_sub_out, hidden, H_q * D_sp, B, stream);
                    }
                    cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                    if (profile_enabled && save_spec_snaps) bp_attn += t_ba.ms();

                    run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
                    cu::launch_gemm_q(db.ffn_gate_inp.type, db.ffn_gate_inp.ptr, d_cur,
                                      d_router_logits, cfg.moe.n_experts, hidden, B, stream);
                    cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                               cfg.moe.n_experts, cfg.moe.n_active,
                                               cfg.moe.norm_topk, B, stream);
                    CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, size_t(B) * cfg.moe.n_active * sizeof(uint32_t),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, size_t(B) * cfg.moe.n_active * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, size_t(B) * hidden * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaEventRecord(router_ev, stream));
                }
            }

            // Immediately start Batched Shared Expert on GPU (CUDA Graph when B in {2,3,4}!)
            if (use_gspec) {
                launch_or_capture(g_spec_shexp[gbi][il], [&] {
                    CUDA_OK(cudaMemsetAsync(d_sub_out, 0, size_t(B) * hidden * sizeof(float), stream));
                    cu::launch_gemm_q(db.ffn_gate_shexp.type, db.ffn_gate_shexp.ptr,
                                      d_cur, d_exp_g, cfg.moe.shared_ff, hidden, B, stream);
                    cu::launch_gemm_q(db.ffn_up_shexp.type, db.ffn_up_shexp.ptr,
                                      d_cur, d_exp_u, cfg.moe.shared_ff, hidden, B, stream);
                    cu::launch_silu_mul(d_exp_g, d_exp_u, B * cfg.moe.shared_ff, stream);
                    cu::launch_gemm_q(db.ffn_down_shexp.type, db.ffn_down_shexp.ptr,
                                      d_exp_g, d_sh_out, hidden, cfg.moe.shared_ff, B, stream);
                    cu::launch_shared_gate_add_batch(db.ffn_gate_inp_shexp, d_cur, d_sh_out,
                                                     d_sub_out, hidden, B, stream);
                });
            } else {
                CUDA_OK(cudaMemsetAsync(d_sub_out, 0, size_t(B) * hidden * sizeof(float), stream));
                cu::launch_gemm_q(db.ffn_gate_shexp.type, db.ffn_gate_shexp.ptr,
                                  d_cur, d_exp_g, cfg.moe.shared_ff, hidden, B, stream);
                cu::launch_gemm_q(db.ffn_up_shexp.type, db.ffn_up_shexp.ptr,
                                  d_cur, d_exp_u, cfg.moe.shared_ff, hidden, B, stream);
                cu::launch_silu_mul(d_exp_g, d_exp_u, B * cfg.moe.shared_ff, stream);
                cu::launch_gemm_q(db.ffn_down_shexp.type, db.ffn_down_shexp.ptr,
                                  d_exp_g, d_sh_out, hidden, cfg.moe.shared_ff, B, stream);
                cu::launch_shared_gate_add_batch(db.ffn_gate_inp_shexp, d_cur, d_sh_out,
                                                 d_sub_out, hidden, B, stream);
            }

            Timer t_brw;
            CUDA_OK(cudaEventSynchronize(router_ev));
            if (profile_enabled) bp_router += t_brw.ms();

            Timer t_bgm;
            // Partition B * 8 active experts into GPU hits vs CPU misses
            auto& mc = moe_cache[il];
            uint32_t n_gpu_tasks = 0;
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
                        const size_t soff = size_t(slot) * db.exp_total_bytes;
                        h_bt_task_tok[n_gpu_tasks] = t;
                        h_bt_task_off[n_gpu_tasks] = soff;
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
                if (B <= 4 && n_gpu_tasks <= 32 && use_grouped_gpu_moe) {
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
                            gb.slot_tok[si * 4 + p] = uint8_t(t);
                            gb.slot_w[si * 4 + p] = w;
                        }
                    }
                    cu::launch_moe_gpu_hits_grouped(
                        mc.d_pool, gb,
                        b.ffn_gate_exps.type, db.exp_gate_bytes,
                        b.ffn_up_exps.type, db.exp_up_bytes,
                        b.ffn_down_exps.type,
                        d_cur, d_moe_act, d_sub_out,
                        hidden, cfg.moe.expert_ff, stream);
                } else if (B <= 4 && n_gpu_tasks <= 32) {
                    // ZERO-MEMCPY fast path for MTP verify (B=2..4): pass by value!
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
                        hidden, cfg.moe.expert_ff, B, stream);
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
            if (profile_enabled && save_spec_snaps) bp_gmoe += t_bgm.ms();

            // Force Windows WDDM command buffer flush so GPU runs shexp + gpu_moe CONCURRENTLY with CPU MoE!
            if (!cpu_tasks.empty()) (void)cudaStreamQuery(stream);

            if (!cpu_tasks.empty()) {
                Timer t_bcm;
                moe_cpu_experts_batch(
                    cpu_tasks.data(), uint32_t(cpu_tasks.size()), B,
                    b.ffn_gate_exps.data, b.ffn_gate_exps.type,
                    b.ffn_up_exps.data, b.ffn_up_exps.type,
                    b.ffn_down_exps.data, b.ffn_down_exps.type,
                    h_cur, h_cpu_y, hidden, cfg.moe.expert_ff, &pool);
                if (profile_enabled) bp_cpu_moe += t_bcm.ms();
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

                // Warm empty MoE cache slots (or bounded evictions during B<=4 MTP decode!)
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
                            upload_expert_to_slot(il, cand[ci], mc.next_free_slot++, true);
                            st.moe_promotions++;
                        }
                    } else if (B <= 4) {
                        const uint32_t prom_lim = (post_prefill_warm_steps > 0)
                            ? std::max<uint32_t>(ecfg.max_promotions_per_tok, 10u)
                            : ecfg.max_promotions_per_tok;
                        for (size_t ci = 0; ci < cpu_tasks.size() && promotions_this_batch < prom_lim; ci++) {
                            uint32_t eid = cpu_tasks[ci].expert_id;
                            if (mc.expert_to_slot[eid] >= 0 || mc.freq[eid] < 2) continue;
                            uint32_t min_f = mc.freq[eid];
                            int32_t victim = -1;
                            for (uint32_t sl = 0; sl < mc.n_slots; sl++) {
                                int32_t ce = mc.slot_to_expert[sl];
                                if (ce >= 0 && mc.freq[ce] < min_f) {
                                    min_f = mc.freq[ce];
                                    victim = int32_t(sl);
                                    if (min_f <= 1) break;
                                }
                            }
                            if (victim >= 0) {
                                upload_expert_to_slot(il, eid, uint32_t(victim), true);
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

        if (mtp_ready && !prev_had_cpu) {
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
                    step_mtp_token(toks[ti + 1], d_res_hc + size_t(ti) * hc_dim,
                                   int32_t(start_pos + ti), kv_slot, kv_nsel, nullptr, false);
                    mtp_kv_count++;
                }
            }
        }

        for (uint32_t t = 0; t < B; t++) token_history.push_back(toks[t]);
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

        if (!compute_all_logits && !compute_last_logits) return -1;

        if (B <= 4 && post_prefill_warm_steps > 0) post_prefill_warm_steps--;

        if (compute_all_logits) {
            if (!logits_out && want_topk64 && B >= 2 && B <= 4) {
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
                    cu::launch_gemm_q(d_output_weight.type, d_output_weight.ptr, d_cur,
                                      d_logits, cfg.vocab, hidden, B, stream);
                    cu::launch_topk64_batch(d_logits, d_topk64_vals, d_topk64_ids, cfg.vocab, B, stream);
                    CUDA_OK(cudaMemcpyAsync(h_topk64_vals, d_topk64_vals, size_t(B) * 64u * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_topk64_ids, d_topk64_ids, size_t(B) * 64u * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, stream));
                });
                CUDA_OK(cudaStreamSynchronize(stream));
                if (argmax_out) {
                    for (uint32_t t = 0; t < B; t++) argmax_out[t] = h_topk64_ids[t * 64u];
                }
                return h_topk64_ids[(B - 1) * 64u];
            } else if (!logits_out && B >= 2 && B <= 4) {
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
                    cu::launch_gemm_q(d_output_weight.type, d_output_weight.ptr, d_cur,
                                      d_logits, cfg.vocab, hidden, B, stream);
                    cu::launch_argmax_batch(d_logits, d_argmax_id, cfg.vocab, B, stream);
                    CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, B * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, stream));
                });
            } else {
                run_hc_mix_batch(d_output_hc, d_res_hc, d_cur, nullptr, B);
                cu::launch_gemm_q(d_output_weight.type, d_output_weight.ptr, d_cur,
                                  d_logits, cfg.vocab, hidden, B, stream);
                cu::launch_argmax_batch(d_logits, d_argmax_id, cfg.vocab, B, stream);
                CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, B * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
                if (logits_out) {
                    CUDA_OK(cudaMemcpyAsync(logits_out, d_logits, size_t(B) * cfg.vocab * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                }
            }
            CUDA_OK(cudaStreamSynchronize(stream));
            if (argmax_out) {
                for (uint32_t t = 0; t < B; t++) argmax_out[t] = h_argmax_id[t];
            }
            return h_argmax_id[B - 1];
        } else {
            // Only compute LM head for the final token (B - 1)!
            run_hc_mix(d_output_hc, d_res_hc + size_t(B - 1) * hc_dim, d_cur, nullptr);
            cu::launch_gemv_q(d_output_weight.type, d_output_weight.ptr, d_cur,
                              d_logits, cfg.vocab, hidden, stream);
            cu::launch_argmax(d_logits, d_argmax_id, cfg.vocab, stream);
            CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
            if (logits_out) {
                CUDA_OK(cudaMemcpyAsync(logits_out, d_logits, size_t(cfg.vocab) * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
            }
            CUDA_OK(cudaStreamSynchronize(stream));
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
        const size_t tail_bytes = size_t(cfg.sparse.indexer_compress) *
                                  cfg.sparse.indexer_head_dim * sizeof(float);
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
                CUDA_OK(cudaMemcpyAsync(d_gdn_conv[i], d_gdn_conv_snap[snap_idx][i],
                                        gdn_conv_floats * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
            }
            if (d_ple_conv && d_ple_conv_snap[snap_idx]) {
                CUDA_OK(cudaMemcpyAsync(d_ple_conv, d_ple_conv_snap[snap_idx],
                                        ple_conv_floats * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
            }
            for (uint32_t sp = 0; sp < n_sparse; sp++) {
                CUDA_OK(cudaMemcpyAsync(d_idx_raw_tail[sp], d_idx_tail_snap[snap_idx][sp],
                                        tail_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        };
        if (snap_idx < 3u) launch_or_capture(g_rollback[snap_idx], emit_rb);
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

        const bool fast_mtp_graph = compute_logits &&
                                    (d_h_in == d_last_h_trunk || d_h_in == d_mtp_h_cur) &&
                                    D_sp == 256u && H_q == H_kv * 8u;
        if (fast_mtp_graph) {
            // 1 single Mega-Graph from token embedding ALL the way through attention + MoE router + 3x D2H!
            h_mtp_meta[0] = uint32_t(tok_id);
            h_mtp_meta[1] = uint32_t(rope_pos);
            h_mtp_meta[2] = kv_slot;
            h_mtp_meta[3] = kv_n_sel;
            CUDA_OK(cudaMemcpyAsync(d_mtp_meta, h_mtp_meta, 4 * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
            const int gidx = (d_h_in == d_last_h_trunk) ? 0 : 1;
            launch_or_capture(g_mtp_full_pre[gidx], [&] {
                cu::launch_dequant_rows_batch(d_token_embd.type, d_token_embd.ptr,
                                              reinterpret_cast<const int32_t*>(d_mtp_meta),
                                              d_emb, hidden, 1u, stream);
                cu::launch_mtp_eh_prep(d_emb, d_mtp_enorm, d_h_in, d_mtp_hnorm,
                                       d_mtp_eh_in, hc_cnt, hidden, cfg.rms_eps, stream);
                cu::launch_gemm_q(d_mtp_eh_proj.type, d_mtp_eh_proj.ptr,
                                  d_mtp_eh_in, d_mtp_res_hc, hidden, 2 * hidden, hc_cnt, stream);
                run_hc_mix(db.hc_attn, d_mtp_res_hc, d_cur, d_inject);
                cu::launch_gemv_q(db.attn_q.type, db.attn_q.ptr, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, stream);
                cu::launch_gemv_q(db.attn_k.type, db.attn_k.ptr, d_cur, d_sp_k, kv_dim, hidden, stream);
                cu::launch_gemv_q(db.attn_v.type, db.attn_v.ptr, d_cur, d_sp_v, kv_dim, hidden, stream);
                cu::launch_qsa_qk_norm_rope_batch(
                    d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                    H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                    0, 1u, cfg.rms_eps, stream, d_mtp_meta + 1);
                cu::launch_quantize_q8_0_kv_direct_dp(
                    d_sp_k, d_sp_v, d_mtp_k_q8, d_mtp_v_q8,
                    d_mtp_meta + 2, kv_dim, uint32_t(kv_row_bytes), 1u, stream);
                cu::launch_qsa_attn_q8_dp(
                    d_sp_q, d_sp_gate, d_mtp_k_q8, d_mtp_v_q8,
                    d_sp_att, d_mtp_meta + 3, H_q, H_kv, D_sp, stream);
                cu::launch_gemv_q(db.attn_output.type, db.attn_output.ptr, d_sp_att,
                                  d_sub_out, hidden, H_q * D_sp, stream);
                cu::launch_hc_combine(d_mtp_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                run_hc_mix(db.hc_ffn, d_mtp_res_hc, d_cur, d_inject);
                cu::launch_gemv_q(db.ffn_gate_inp.type, db.ffn_gate_inp.ptr, d_cur,
                                  d_router_logits, cfg.moe.n_experts, hidden, stream);
                cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                     cfg.moe.n_experts, cfg.moe.n_active,
                                     cfg.moe.norm_topk, stream);
                CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, cfg.moe.n_active * sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, cfg.moe.n_active * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, hidden * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
            });
            CUDA_OK(cudaEventRecord(router_ev, stream));
        } else {
            // KV-warm or non-standard head_dim fallback path
            const size_t emb_rb = row_nbytes(d_token_embd.type, hidden);
            cu::launch_dequant_row(
                d_token_embd.type,
                static_cast<const uint8_t*>(d_token_embd.ptr) + size_t(tok_id) * emb_rb,
                d_emb, hidden, stream);
            if (d_h_in == d_last_h_trunk || d_h_in == d_mtp_h_cur) {
                const int gidx = (d_h_in == d_last_h_trunk) ? 0 : 1;
                launch_or_capture(g_mtp_pre[gidx], [&] {
                    cu::launch_mtp_eh_prep(d_emb, d_mtp_enorm, d_h_in, d_mtp_hnorm,
                                           d_mtp_eh_in, hc_cnt, hidden, cfg.rms_eps, stream);
                    cu::launch_gemm_q(d_mtp_eh_proj.type, d_mtp_eh_proj.ptr,
                                      d_mtp_eh_in, d_mtp_res_hc, hidden, 2 * hidden, hc_cnt, stream);
                    run_hc_mix(db.hc_attn, d_mtp_res_hc, d_cur, d_inject);
                    cu::launch_gemv_q(db.attn_q.type, db.attn_q.ptr, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, stream);
                    cu::launch_gemv_q(db.attn_k.type, db.attn_k.ptr, d_cur, d_sp_k, kv_dim, hidden, stream);
                    cu::launch_gemv_q(db.attn_v.type, db.attn_v.ptr, d_cur, d_sp_v, kv_dim, hidden, stream);
                });
            } else {
                cu::launch_mtp_eh_prep(d_emb, d_mtp_enorm, d_h_in, d_mtp_hnorm,
                                       d_mtp_eh_in, hc_cnt, hidden, cfg.rms_eps, stream);
                cu::launch_gemm_q(d_mtp_eh_proj.type, d_mtp_eh_proj.ptr,
                                  d_mtp_eh_in, d_mtp_res_hc, hidden, 2 * hidden, hc_cnt, stream);
                launch_or_capture(g_mtp_attn_qkv, [&] {
                    run_hc_mix(db.hc_attn, d_mtp_res_hc, d_cur, d_inject);
                    cu::launch_gemv_q(db.attn_q.type, db.attn_q.ptr, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, stream);
                    cu::launch_gemv_q(db.attn_k.type, db.attn_k.ptr, d_cur, d_sp_k, kv_dim, hidden, stream);
                    cu::launch_gemv_q(db.attn_v.type, db.attn_v.ptr, d_cur, d_sp_v, kv_dim, hidden, stream);
                });
            }
            cu::launch_qsa_qk_norm_rope(
                d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                rope_pos, cfg.rms_eps, stream);
            cu::launch_quantize_q8_0(d_sp_k, d_mtp_k_q8 + size_t(kv_slot) * kv_row_bytes, kv_dim, stream);
            cu::launch_quantize_q8_0(d_sp_v, d_mtp_v_q8 + size_t(kv_slot) * kv_row_bytes, kv_dim, stream);
            if (!compute_logits && !d_h_out) return -1;

            cu::launch_qsa_attn_q8(d_sp_q, d_sp_gate, d_mtp_k_q8, d_mtp_v_q8,
                                   d_sp_att, kv_n_sel, H_q, H_kv, D_sp, stream);

            launch_or_capture(g_mtp_ffn_pre, [&] {
                cu::launch_gemv_q(db.attn_output.type, db.attn_output.ptr, d_sp_att,
                                  d_sub_out, hidden, H_q * D_sp, stream);
                cu::launch_hc_combine(d_mtp_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                run_hc_mix(db.hc_ffn, d_mtp_res_hc, d_cur, d_inject);
                cu::launch_gemv_q(db.ffn_gate_inp.type, db.ffn_gate_inp.ptr, d_cur,
                                  d_router_logits, cfg.moe.n_experts, hidden, stream);
                cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                     cfg.moe.n_experts, cfg.moe.n_active,
                                     cfg.moe.norm_topk, stream);
                CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, cfg.moe.n_active * sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, cfg.moe.n_active * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, hidden * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
            });
            CUDA_OK(cudaEventRecord(router_ev, stream));
        }

        launch_or_capture(g_mtp_shexp, [&] {
            CUDA_OK(cudaMemsetAsync(d_sub_out, 0, hidden * sizeof(float), stream));
            cu::launch_gemv_q(db.ffn_gate_shexp.type, db.ffn_gate_shexp.ptr,
                              d_cur, d_exp_g, cfg.moe.shared_ff, hidden, stream);
            cu::launch_gemv_q(db.ffn_up_shexp.type, db.ffn_up_shexp.ptr,
                              d_cur, d_exp_u, cfg.moe.shared_ff, hidden, stream);
            cu::launch_silu_mul(d_exp_g, d_exp_u, cfg.moe.shared_ff, stream);
            cu::launch_gemv_q(db.ffn_down_shexp.type, db.ffn_down_shexp.ptr,
                              d_exp_g, d_sh_out, hidden, cfg.moe.shared_ff, stream);
            cu::launch_shared_gate_add(db.ffn_gate_inp_shexp, d_cur, d_sh_out,
                                       d_sub_out, hidden, stream);
        });

        CUDA_OK(cudaEventSynchronize(router_ev));
        auto& mc = mtp_moe_cache;
        cu::GpuHitBatch gpu_batch;
        uint32_t cpu_ids[kMaxActiveExperts];
        float cpu_w[kMaxActiveExperts];
        uint32_t n_cpu = 0;
        for (uint32_t i = 0; i < cfg.moe.n_active; i++) {
            const uint32_t eid = h_top_idx[i];
            const float w = h_top_w[i];
            if (mc.n_slots > 0) mc.freq[eid]++;
            int32_t slot = mc.n_slots > 0 ? mc.expert_to_slot[eid] : -1;
            if (slot >= 0) {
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
            cu::launch_moe_gpu_hits_fused(
                mc.d_pool, gpu_batch,
                mb.ffn_gate_exps.type, db.exp_gate_bytes,
                mb.ffn_up_exps.type, db.exp_up_bytes,
                mb.ffn_down_exps.type,
                d_cur, d_moe_act, d_sub_out,
                hidden, cfg.moe.expert_ff, stream);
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
                cu::launch_gemv_q(d_output_weight.type, d_output_weight.ptr, d_cur,
                                  d_logits, cfg.vocab, hidden, stream);
                cu::launch_argmax(d_logits, d_argmax_id, cfg.vocab, stream);
                CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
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

        // Dynamically warm blk.40's VRAM slots OVERLAPPED with MTP lm_head on GPU!
        if (n_cpu > 0 && ecfg.enable_dynamic_cache && mc.n_slots > 0) {
            uint32_t prom_lim = (mc.next_free_slot < mc.n_slots) ? 8u : 1u;
            uint32_t promoted = 0;
            for (uint32_t ci = 0; ci < n_cpu && promoted < prom_lim; ci++) {
                uint32_t eid = cpu_ids[ci];
                if (mc.next_free_slot < mc.n_slots) {
                    upload_mtp_expert_to_slot(eid, mc.next_free_slot++);
                    promoted++;
                } else if (mc.freq[eid] >= 2) {
                    uint32_t min_f = mc.freq[eid];
                    int32_t victim = -1;
                    for (uint32_t sl = 0; sl < mc.n_slots; sl++) {
                        int32_t ce = mc.slot_to_expert[sl];
                        if (ce >= 0 && mc.freq[ce] < min_f) {
                            min_f = mc.freq[ce];
                            victim = int32_t(sl);
                            if (min_f <= 1) break;
                        }
                    }
                    if (victim >= 0) {
                        upload_mtp_expert_to_slot(eid, uint32_t(victim));
                        promoted++;
                    }
                }
            }
        }
        if (!compute_logits) return -1;
        if (!graph_tail) {
            launch_or_capture(g_mtp_head, [&] {
                run_hc_mix(d_mtp_hc_head, d_mtp_res_hc, d_cur, nullptr);
                cu::launch_gemv_q(d_output_weight.type, d_output_weight.ptr, d_cur,
                                  d_logits, cfg.vocab, hidden, stream);
                cu::launch_argmax(d_logits, d_argmax_id, cfg.vocab, stream);
                CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
            });
        }
        CUDA_OK(cudaStreamSynchronize(stream));
        return *h_argmax_id;
    }

    std::vector<int32_t> step_speculative_greedy(int32_t token_id, uint32_t max_emit) {
        if (!mtp_ready || ecfg.mtp_draft_steps == 0 || max_emit <= 1 ||
            pos == 0 || pos + 5 >= ecfg.max_ctx) {
            return {step_token(token_id, true, nullptr)};
        }

        const uint32_t depth = std::min<uint32_t>(std::min<uint32_t>(ecfg.mtp_draft_steps, 3u),
                                                  max_emit - 1);
        const uint32_t B = depth + 1;
        const uint32_t start_pos = pos;
        const uint32_t hc_dim = m.cfg.hc_dim();

        // 1. Draft d[1..depth] autoregressively with native blk.40
        Timer t_sp_d;
        int32_t d[4] = {token_id, 0, 0, 0};
        const int32_t mtp_pos0 = int32_t(start_pos) - 1;
        for (uint32_t s = 0; s < depth; s++) {
            const uint32_t kv_pos = mtp_kv_count + s;
            const uint32_t kv_slot = kv_pos % kMtpKvCap;
            const uint32_t kv_nsel = std::min<uint32_t>(kv_pos + 1, kMtpKvCap);
            d[s + 1] = step_mtp_token(d[s], (s == 0) ? d_last_h_trunk : d_mtp_h_cur,
                                      mtp_pos0 + int32_t(s), kv_slot, kv_nsel,
                                      (s + 1 < depth) ? d_mtp_h_cur : nullptr, true);
        }
        double d_ms = t_sp_d.ms();

        // 2. Verify all B = depth+1 tokens in ONE batched trunk pass!
        Timer t_sp_v;
        int32_t pred[4] = {};
        step_batch(d, B, true, false, pred, nullptr, true);
        double v_ms = t_sp_v.ms();

        // 3. Exact lossless greedy verification (works for depth = 1, 2, 3!)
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
        if (n_keep < B) {
            mtp_kv_count += n_keep;
        } else {
            mtp_kv_count += depth;
            const uint32_t kv_slot = mtp_kv_count % kMtpKvCap;
            const uint32_t kv_nsel = std::min<uint32_t>(mtp_kv_count + 1, kMtpKvCap);
            // Push (d[depth], h_trunk[depth-1]) KV entry without running FFN or LM head!
            step_mtp_token(d[depth], d_last_h_trunk + size_t(depth - 1) * hc_dim,
                           int32_t(start_pos + depth - 1), kv_slot, kv_nsel, nullptr, false);
            mtp_kv_count += 1;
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
            pos == 0 || pos + 5 >= ecfg.max_ctx) {
            step_token(token_id, true, logits_buf.data());
            auto [ok, chosen] = verify_fn(0, -1, logits_buf.data());
            return {chosen};
        }

        const uint32_t depth = std::min<uint32_t>(std::min<uint32_t>(ecfg.mtp_draft_steps, 3u),
                                                  max_emit - 1);
        const uint32_t B = depth + 1;
        const uint32_t start_pos = pos;
        const uint32_t hc_dim = m.cfg.hc_dim();

        int32_t d[4] = {token_id, 0, 0, 0};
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
            step_mtp_token(d[depth], d_last_h_trunk + size_t(depth - 1) * hc_dim,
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
            pos == 0 || pos + 5 >= ecfg.max_ctx) {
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

        const uint32_t depth = std::min<uint32_t>(std::min<uint32_t>(ecfg.mtp_draft_steps, 3u),
                                                  max_emit - 1);
        const uint32_t B = depth + 1;
        const uint32_t start_pos = pos;
        const uint32_t hc_dim = m.cfg.hc_dim();

        int32_t d[4] = {token_id, 0, 0, 0};
        const int32_t mtp_pos0 = int32_t(start_pos) - 1;
        for (uint32_t s = 0; s < depth; s++) {
            const uint32_t kv_pos = mtp_kv_count + s;
            const uint32_t kv_slot = kv_pos % kMtpKvCap;
            const uint32_t kv_nsel = std::min<uint32_t>(kv_pos + 1, kMtpKvCap);
            d[s + 1] = step_mtp_token(d[s], (s == 0) ? d_last_h_trunk : d_mtp_h_cur,
                                      mtp_pos0 + int32_t(s), kv_slot, kv_nsel,
                                      (s + 1 < depth) ? d_mtp_h_cur : nullptr, true);
        }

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

        if (n_keep < B) {
            mtp_kv_count += n_keep;
        } else {
            mtp_kv_count += depth;
            const uint32_t kv_slot = mtp_kv_count % kMtpKvCap;
            const uint32_t kv_nsel = std::min<uint32_t>(mtp_kv_count + 1, kMtpKvCap);
            step_mtp_token(d[depth], d_last_h_trunk + size_t(depth - 1) * hc_dim,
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
        if (progress_cb) progress_cb(i - start, total_new);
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

    bool ok = write_all(&hdr, sizeof(hdr));
    if (ok) ok = write_all(impl_->token_history.data(), size_t(cur_pos) * sizeof(int32_t));

    // Recurrent GDN states (conv + S)
    std::vector<float> tmp_f;
    if (ok && hdr.n_lin > 0) {
        tmp_f.resize(std::max(impl_->gdn_conv_floats, impl_->gdn_S_floats));
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            CUDA_OK(cudaMemcpy(tmp_f.data(), impl_->d_gdn_conv[i],
                               impl_->gdn_conv_floats * sizeof(float), cudaMemcpyDeviceToHost));
            ok = write_all(tmp_f.data(), impl_->gdn_conv_floats * sizeof(float));
        }
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            CUDA_OK(cudaMemcpy(tmp_f.data(), impl_->d_gdn_S[i],
                               impl_->gdn_S_floats * sizeof(float), cudaMemcpyDeviceToHost));
            ok = write_all(tmp_f.data(), impl_->gdn_S_floats * sizeof(float));
        }
    }
    if (ok && hdr.ple_conv_floats > 0) {
        tmp_f.resize(hdr.ple_conv_floats);
        CUDA_OK(cudaMemcpy(tmp_f.data(), impl_->d_ple_conv,
                           size_t(hdr.ple_conv_floats) * sizeof(float), cudaMemcpyDeviceToHost));
        ok = write_all(tmp_f.data(), size_t(hdr.ple_conv_floats) * sizeof(float));
    }
    if (ok && hdr.n_sparse > 0) {
        tmp_f.resize(tail_floats);
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            CUDA_OK(cudaMemcpy(tmp_f.data(), impl_->d_idx_raw_tail[sp],
                               size_t(tail_floats) * sizeof(float), cudaMemcpyDeviceToHost));
            ok = write_all(tmp_f.data(), size_t(tail_floats) * sizeof(float));
        }
    }

    // QSA Q8_0 pooled indexer keys [n_sparse][n_pools * idx_pool_row_bytes]
    std::vector<uint8_t> tmp_b;
    if (ok && hdr.n_sparse > 0 && n_pools > 0) {
        const size_t pbytes = size_t(n_pools) * impl_->idx_pool_row_bytes;
        tmp_b.resize(pbytes);
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            CUDA_OK(cudaMemcpy(tmp_b.data(), impl_->d_idx_pool_q8[sp], pbytes, cudaMemcpyDeviceToHost));
            ok = write_all(tmp_b.data(), pbytes);
        }
    }

    // Full Q8_0 KV cache [n_sparse][K then V, pos * kv_row_bytes each]
    if (ok && hdr.n_sparse > 0) {
        const size_t total_kv_b = size_t(cur_pos) * impl_->kv_row_bytes;
        if (!impl_->kv_direct_mirrored) {
            tmp_b.resize(total_kv_b);
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                CUDA_OK(cudaMemcpy(tmp_b.data(), impl_->d_k_direct_q8[sp], total_kv_b, cudaMemcpyDeviceToHost));
                ok = write_all(tmp_b.data(), total_kv_b);
                if (!ok) break;
                CUDA_OK(cudaMemcpy(tmp_b.data(), impl_->d_v_direct_q8[sp], total_kv_b, cudaMemcpyDeviceToHost));
                ok = write_all(tmp_b.data(), total_kv_b);
            }
        } else {
            const uint32_t n_pages = (cur_pos + Impl::kKvPageTokens - 1) / Impl::kKvPageTokens;
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, cur_pos - pg * Impl::kKvPageTokens);
                    ok = write_all(impl_->ram_k_host_pages[sp][pg], size_t(n_tok_pg) * impl_->kv_row_bytes);
                }
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, cur_pos - pg * Impl::kKvPageTokens);
                    ok = write_all(impl_->ram_v_host_pages[sp][pg], size_t(n_tok_pg) * impl_->kv_row_bytes);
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

    std::vector<int32_t> toks(hdr.pos);
    bool ok = read_all(toks.data(), size_t(hdr.pos) * sizeof(int32_t));

    std::vector<float> tmp_f;
    if (ok && hdr.n_lin > 0) {
        tmp_f.resize(std::max(impl_->gdn_conv_floats, impl_->gdn_S_floats));
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = read_all(tmp_f.data(), impl_->gdn_conv_floats * sizeof(float));
            if (ok) CUDA_OK(cudaMemcpy(impl_->d_gdn_conv[i], tmp_f.data(),
                                       impl_->gdn_conv_floats * sizeof(float), cudaMemcpyHostToDevice));
        }
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = read_all(tmp_f.data(), impl_->gdn_S_floats * sizeof(float));
            if (ok) CUDA_OK(cudaMemcpy(impl_->d_gdn_S[i], tmp_f.data(),
                                       impl_->gdn_S_floats * sizeof(float), cudaMemcpyHostToDevice));
        }
    }
    if (ok && hdr.ple_conv_floats > 0 && impl_->d_ple_conv) {
        tmp_f.resize(hdr.ple_conv_floats);
        ok = read_all(tmp_f.data(), size_t(hdr.ple_conv_floats) * sizeof(float));
        if (ok) CUDA_OK(cudaMemcpy(impl_->d_ple_conv, tmp_f.data(),
                                   size_t(hdr.ple_conv_floats) * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (ok && hdr.n_sparse > 0) {
        tmp_f.resize(tail_floats);
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = read_all(tmp_f.data(), size_t(tail_floats) * sizeof(float));
            if (ok) CUDA_OK(cudaMemcpy(impl_->d_idx_raw_tail[sp], tmp_f.data(),
                                       size_t(tail_floats) * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    std::vector<uint8_t> tmp_b;
    if (ok && hdr.n_sparse > 0 && hdr.n_pools > 0) {
        const size_t pbytes = size_t(hdr.n_pools) * impl_->idx_pool_row_bytes;
        tmp_b.resize(pbytes);
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = read_all(tmp_b.data(), pbytes);
            if (ok) CUDA_OK(cudaMemcpy(impl_->d_idx_pool_q8[sp], tmp_b.data(), pbytes, cudaMemcpyHostToDevice));
        }
    }

    if (ok && hdr.n_sparse > 0) {
        const size_t total_kv_b = size_t(hdr.pos) * impl_->kv_row_bytes;
        if (!hdr.kv_direct_mirrored && hdr.pos <= impl_->gpu_kv_cap) {
            tmp_b.resize(total_kv_b);
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                ok = read_all(tmp_b.data(), total_kv_b);
                if (ok) CUDA_OK(cudaMemcpy(impl_->d_k_direct_q8[sp], tmp_b.data(), total_kv_b, cudaMemcpyHostToDevice));
                if (!ok) break;
                ok = read_all(tmp_b.data(), total_kv_b);
                if (ok) CUDA_OK(cudaMemcpy(impl_->d_v_direct_q8[sp], tmp_b.data(), total_kv_b, cudaMemcpyHostToDevice));
            }
        } else {
            const uint32_t n_pages = (hdr.pos + Impl::kKvPageTokens - 1) / Impl::kKvPageTokens;
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                impl_->ensure_kv_pages_mapped(sp, hdr.pos - 1);
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, hdr.pos - pg * Impl::kKvPageTokens);
                    ok = read_all(impl_->ram_k_host_pages[sp][pg], size_t(n_tok_pg) * impl_->kv_row_bytes);
                }
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, hdr.pos - pg * Impl::kKvPageTokens);
                    ok = read_all(impl_->ram_v_host_pages[sp][pg], size_t(n_tok_pg) * impl_->kv_row_bytes);
                }
                if (ok && hdr.pos <= impl_->gpu_kv_cap) {
                    CUDA_OK(cudaMemcpy(impl_->d_k_direct_q8[sp], impl_->ram_k_host_pages[sp][0],
                                       total_kv_b, cudaMemcpyHostToDevice));
                    CUDA_OK(cudaMemcpy(impl_->d_v_direct_q8[sp], impl_->ram_v_host_pages[sp][0],
                                       total_kv_b, cudaMemcpyHostToDevice));
                }
            }
        }
    }

    std::fclose(f);
    if (!ok) return false;

    impl_->pos = hdr.pos;
    impl_->mtp_kv_count = 0;
    impl_->kv_direct_mirrored = (hdr.kv_direct_mirrored != 0);
    impl_->token_history = std::move(toks);
    for (int i = 0; i < 4; i++) impl_->ple_prev[i] = hdr.ple_prev[i];
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    return true;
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
                std::memset(impl_->ram_k_host_pages[sp][pg], 0x11, page_bytes);
                std::memset(impl_->ram_v_host_pages[sp][pg], 0x11, page_bytes);
            }
        }
        if (n_pools > 0) {
            CUDA_OK(cudaMemcpy(impl_->d_idx_pool_q8[sp], q8_buf.data(),
                               q8_buf.size(), cudaMemcpyHostToDevice));
        }
    }
    impl_->pos = target_pos;
    impl_->kv_direct_mirrored = true;
    impl_->token_history.assign(target_pos, 220);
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
