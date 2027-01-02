#pragma once
// 256K-Native Hybrid GPU+CPU Inference Engine for Qwen4-35B-A3B on 8 GB VRAM.
//
// Memory architecture (RTX 4060 8 GB + 32 GB DDR5-5600 + NVMe):
//   VRAM (~7.2 GiB):
//     - All non-expert trunk weights (2.54 GiB, native GGML quants)
//     - GDN recurrent states S + conv (63 MiB)
//     - FULL 256K QSA 4:1 pooled indexer keys in Q8_0 (85 MiB)
//     - Hot MoE expert cache (~3.9 GiB, IQ3_S-weighted + 48 blk.40 MTP slots)
//     - Scratch + active top-2048 KV buffer + recent KV ring
//   Pinned / System RAM (~18 GiB):
//     - All MoE routed experts (15.03 GiB via mmap, computed on 8 AVX-512 cores)
//     - Full 256K Q8_0 KV cache (2.65 GiB at 262,144 tokens)
//   NVMe SSD (zero RAM):
//     - 11.52 GiB Engram table (per_layer_token_embd), 16 lazy row reads/token

#include "core/threadpool.hpp"
#include "model/engine.hpp"
#include "model/model.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace f8 {

class Qwen4CudaEngine final : public InferenceEngine {
public:
    Qwen4CudaEngine(const Qwen4Model& model, const CudaEngineConfig& cfg = {});
    ~Qwen4CudaEngine() override;

    Qwen4CudaEngine(const Qwen4CudaEngine&) = delete;
    Qwen4CudaEngine& operator=(const Qwen4CudaEngine&) = delete;

    // Reset sequence state to position 0 (keeps hot MoE VRAM cache warm!).
    void reset() override;

    // Forward one token. If `compute_logits` is true, computes vocab logits on GPU
    // and returns the greedy argmax token id (and optionally copies fp32 logits
    // to `logits_out` when non-null). When `compute_logits` is false (prompt
    // prefill before the last token), skips output head and returns -1.
    int32_t forward_token(int32_t token_id, bool compute_logits = true,
                          float* logits_out = nullptr) override;

    // Prefill a sequence of tokens (reusing matching prefix when `reuse_prefix`
    // is true), computing logits only for the final token when `compute_logits` is true.
    // Optional `progress_cb(done_new_tokens, total_new_tokens)` is called after each chunk.
    // Optional `should_abort()` is polled between chunks to stop early cleanly.
    int32_t prefill(const std::vector<int32_t>& tokens, bool reuse_prefix = true,
                    float* logits_out = nullptr,
                    const std::function<void(size_t, size_t)>& progress_cb = nullptr,
                    bool compute_logits = true,
                    const std::function<bool()>& should_abort = nullptr) override;

    // Lossless MTP speculative greedy decode step (uses native blk.40 head).
    // Feeds `token_id` + up to 7 drafted tokens into trunk in one batched B<=8 pass,
    // rolls back rejected tail states on GPU, and returns 1..8 verified tokens.
    bool has_mtp() const override;
    uint32_t max_spec_emit() const override { return 8u; }
    std::vector<int32_t> forward_speculative_greedy(int32_t token_id, uint32_t max_emit = 8) override;

    // Lossless MTP speculative decoding with custom sampling callback (temperature > 0):
    //   verify_fn(step_idx, draft_id_or_neg1, logits_ptr) -> {accepted, emitted_token_id}
    // For the final bonus position (step_idx == depth), draft_id is -1 and accepted is ignored.
    std::vector<int32_t> forward_speculative(
        int32_t token_id, uint32_t max_emit,
        const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const float*)>& verify_fn) override;

    // 100%-graphed GPU Top-64 MTP speculative decoding (temperature > 0, top_k <= 64):
    // Copies only B*64 (id, val) pairs (1.5 KB) inside the chained CUDA Graph!
    //   verify_topk_fn(step_idx, draft_id_or_neg1, ids, vals, n_cand) -> {accepted, emitted_token_id}
    std::vector<int32_t> forward_speculative_topk(
        int32_t token_id, uint32_t max_emit,
        const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const int32_t*, const float*, uint32_t)>& verify_topk_fn) override;

    // Save/restore recurrent + PLE state snapshot for fast in-RAM same-chat prefix reuse.
    StateSnapshot save_snapshot() const override;
    void restore_snapshot(const StateSnapshot& snap) override;

    // Save/restore COMPLETE 256K session state (GDN + PLE + QSA indexer pools + full Q8_0 KV)
    // to/from an NVMe binary file for instant multi-session switching & shared system-prompt cache.
    bool save_full_session(const std::string& file_path) const override;
    bool restore_full_session(const std::string& file_path) override;

    // Direct in-memory session serialization for RAM slot store (same binary layout as file API).
    size_t estimate_full_session_bytes() const override;
    bool save_full_session_mem(std::vector<uint8_t>& out_buf) const override;
    bool restore_full_session_mem(const std::vector<uint8_t>& in_buf) override;

    // Save/load persistent warm MoE expert cache profile (hot expert IDs + frequencies
    // for all trunk layers + blk.40) so server restarts skip cold-cache warmup (~270ms load).
    bool save_moe_profile(const std::string& file_path) const override;
    bool load_moe_profile(const std::string& file_path) override;

    // Current live sequence token history.
    const std::vector<int32_t>& token_history() const override;

    // Benchmark helper: populate synthetic Q8_0 KV pages + FP16 indexer pools up to
    // `target_pos` so long-context decode speed (32K, 128K, 250K) can be measured directly.
    void populate_synthetic_context(uint32_t target_pos) override;

    uint32_t pos() const override;
    uint32_t max_ctx() const override;
    EngineStats stats() const override;
    void reset_stats() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace f8
