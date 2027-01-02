#pragma once
// Common architecture-agnostic CUDA inference engine interface shared across
// Qwen4-35B-A3B and Muse-Glimmer-1.5-30B (+ DFlash-2) backends.

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace f8 {

enum class KvQuantType : uint8_t {
    Q8_0 = 0,  // exact default
    Q4_0 = 1,  // ~1.89x smaller KV, ~2x more VRAM-resident context
};

struct CudaEngineConfig {
    uint32_t max_ctx = 262144;         // 256K default for coding agents
    uint32_t cpu_threads = 12;         // 12 threads = DDR5 sweet spot on 8C/16T AVX-512 CPUs
    uint32_t vram_headroom_mib = 830;  // strictly avoid Windows WDDM shared-VRAM spill!
    uint32_t max_moe_cache_mib = 0;    // 0 = auto-fill up to headroom
    uint32_t max_promotions_per_tok = 8;
    bool enable_dynamic_cache = true;
    bool enable_mtp = true;
    uint32_t mtp_draft_steps = 2;      // Qwen4 MTP depth 1..7, or DFlash-2 max draft tokens 1..15
    KvQuantType kv_type = KvQuantType::Q8_0;
    std::string draft_path;            // optional external speculative drafter GGUF (e.g. DFlash-2)
    float dflash_p_min = 0.0f;         // optional confidence cutoff for DFlash-2 lattice walk
};

struct EngineStats {
    uint64_t moe_hits = 0;
    uint64_t moe_misses = 0;
    uint64_t moe_promotions = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint32_t cached_experts_total = 0;
    uint32_t slots_per_layer = 0;
    size_t vram_used_bytes = 0;
    size_t vram_free_bytes = 0;
    double hit_rate() const {
        uint64_t tot = moe_hits + moe_misses;
        return tot ? (100.0 * double(moe_hits) / double(tot)) : 0.0;
    }
    double mtp_accept_rate() const {
        return mtp_drafted ? (100.0 * double(mtp_accepted) / double(mtp_drafted)) : 0.0;
    }
};

struct StateSnapshot {
    uint32_t pos = 0;
    uint32_t mtp_kv_count = 0;
    bool kv_direct_mirrored = false;
    std::vector<int32_t> tokens;

    // Qwen4 recurrent + PLE + indexer tail state
    std::vector<float> gdn_conv;
    std::vector<float> gdn_S;
    std::vector<float> ple_conv;
    std::vector<float> idx_raw_tail;
    std::vector<float> last_h_trunk;
    int32_t ple_prev[4] = {-1, -1, -1, -1};

    // Muse-Glimmer SWA ring + optional DFlash-2 ring snapshot for exact prefix rollback
    uint32_t muse_swa_valid = 0;
    std::vector<uint8_t> muse_swa_k;
    std::vector<uint8_t> muse_swa_v;
    uint32_t dflash_valid = 0;
    std::vector<uint8_t> dflash_k;
    std::vector<uint8_t> dflash_v;
    std::vector<int32_t> dflash_ring_pos;
};

class InferenceEngine {
public:
    virtual ~InferenceEngine() = default;

    // Reset sequence state to position 0 (keeps weight/expert caches warm).
    virtual void reset() = 0;

    // Forward one token. When compute_logits is true, computes vocab logits on GPU
    // and returns the greedy argmax token id (optionally copying fp32 logits to logits_out).
    virtual int32_t forward_token(int32_t token_id, bool compute_logits = true,
                                  float* logits_out = nullptr) = 0;

    // Prefill a sequence of tokens (reusing matching prefix when reuse_prefix is true).
    virtual int32_t prefill(const std::vector<int32_t>& tokens, bool reuse_prefix = true,
                            float* logits_out = nullptr,
                            const std::function<void(size_t, size_t)>& progress_cb = nullptr,
                            bool compute_logits = true,
                            const std::function<bool()>& should_abort = nullptr) = 0;

    // Speculative decoding (native blk.40 MTP for Qwen4, or DFlash-2 / N-gram for Muse-Glimmer).
    virtual bool has_mtp() const = 0;
    virtual uint32_t max_spec_emit() const { return 8u; }

    virtual std::vector<int32_t> forward_speculative_greedy(int32_t token_id,
                                                            uint32_t max_emit = 8) = 0;

    virtual std::vector<int32_t> forward_speculative(
        int32_t token_id, uint32_t max_emit,
        const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const float*)>& verify_fn) = 0;

    virtual std::vector<int32_t> forward_speculative_topk(
        int32_t token_id, uint32_t max_emit,
        const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const int32_t*, const float*, uint32_t)>& verify_topk_fn) = 0;

    // Same-chat fast prefix snapshot/restore.
    virtual StateSnapshot save_snapshot() const = 0;
    virtual void restore_snapshot(const StateSnapshot& snap) = 0;

    // Complete multi-session serialization (NVMe file & in-RAM blob).
    virtual bool save_full_session(const std::string& file_path) const = 0;
    virtual bool restore_full_session(const std::string& file_path) = 0;

    virtual size_t estimate_full_session_bytes() const = 0;
    virtual bool save_full_session_mem(std::vector<uint8_t>& out_buf) const = 0;
    virtual bool restore_full_session_mem(const std::vector<uint8_t>& in_buf) = 0;

    // Optional warm MoE profile persistence (no-op returning false for dense models).
    virtual bool save_moe_profile(const std::string& file_path) const { (void)file_path; return false; }
    virtual bool load_moe_profile(const std::string& file_path) { (void)file_path; return false; }

    virtual const std::vector<int32_t>& token_history() const = 0;
    virtual void populate_synthetic_context(uint32_t target_pos) = 0;

    virtual uint32_t pos() const = 0;
    virtual uint32_t max_ctx() const = 0;
    virtual EngineStats stats() const = 0;
    virtual void reset_stats() = 0;
};

}  // namespace f8
