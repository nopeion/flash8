#pragma once
// Full-VRAM CUDA inference engine for Meta's Muse-Glimmer-1.5-30B (dense 52-layer
// 3:1 SWA/Global transformer with attention output gating, QK-Norm, NORM RoPE on
// SWA layers, NoPE on global layers, and optional DFlash-2 block-diffusion drafter).

#include "model/engine.hpp"
#include "model/muse_model.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace f8 {

class MuseGlimmerCudaEngine final : public InferenceEngine {
public:
    MuseGlimmerCudaEngine(const MuseModel& model,
                          const CudaEngineConfig& cfg = {},
                          const DFlashModel* dflash = nullptr);
    ~MuseGlimmerCudaEngine() override;

    MuseGlimmerCudaEngine(const MuseGlimmerCudaEngine&) = delete;
    MuseGlimmerCudaEngine& operator=(const MuseGlimmerCudaEngine&) = delete;

    void reset() override;

    int32_t forward_token(int32_t token_id, bool compute_logits = true,
                          float* logits_out = nullptr) override;

    int32_t prefill(const std::vector<int32_t>& tokens, bool reuse_prefix = true,
                    float* logits_out = nullptr,
                    const std::function<void(size_t, size_t)>& progress_cb = nullptr,
                    bool compute_logits = true,
                    const std::function<bool()>& should_abort = nullptr) override;

    bool has_mtp() const override;
    bool has_dflash() const;
    uint32_t max_spec_emit() const override;

    std::vector<int32_t> forward_speculative_greedy(int32_t token_id,
                                                    uint32_t max_emit = 16) override;

    std::vector<int32_t> forward_speculative(
        int32_t token_id, uint32_t max_emit,
        const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const float*)>& verify_fn) override;

    std::vector<int32_t> forward_speculative_topk(
        int32_t token_id, uint32_t max_emit,
        const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const int32_t*, const float*, uint32_t)>& verify_topk_fn) override;

    StateSnapshot save_snapshot() const override;
    void restore_snapshot(const StateSnapshot& snap) override;

    bool save_full_session(const std::string& file_path) const override;
    bool restore_full_session(const std::string& file_path) override;

    size_t estimate_full_session_bytes() const override;
    bool save_full_session_mem(std::vector<uint8_t>& out_buf) const override;
    bool restore_full_session_mem(const std::vector<uint8_t>& in_buf) override;

    const std::vector<int32_t>& token_history() const override;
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
