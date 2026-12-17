#pragma once
// MoE of qwen4exp, fp32: softmax router with top-k selection and renormalised
// weights, SwiGLU experts, plus a sigmoid-gated shared expert.
//
//   probs = softmax(router @ x)          fp32
//   idx   = top k of probs, ties keep the lower expert id
//   w     = probs[idx] / sum             (norm_topk_prob)
//   y     = sum_i w_i * down_i(silu(gate_i x) * up_i x)
//         + sigmoid(shared_gate . x) * shared_down(silu(shared_gate x) * shared_up x)
//
// The weight layouts follow the GGUF tensors, which follow ggml: a matrix with
// dims {in, out} is stored row-major as [out][in].

#include "model/config.hpp"

#include <cstdint>

namespace f8 {

constexpr uint32_t kMaxActiveExperts = 8;

struct RouterParams {
    const float* linear;    // [n_experts, hidden]
    bool norm_topk = true;
    uint32_t hidden = 2048;
};

// Top-k experts of one token, ordered by descending probability.
//   x       : [hidden]
//   out_idx : [k] expert ids, out_w: [k] mixture weights
void moe_route(const float* x, const RouterParams& p, uint32_t n_experts,
               uint32_t k, uint32_t* out_idx, float* out_w);

// One SwiGLU expert: y = down @ (silu(gate @ x) * (up @ x)).
//   gate, up : [ff][hidden];  down: [hidden][ff];  scratch: [2*ff]
void expert_ffn(const float* gate, const float* up, const float* down,
                const float* x, float* y, uint32_t hidden, uint32_t ff,
                float* scratch);

struct MoeWeights {
    const float* router;      // [n_experts][hidden]
    const float* gate_exps;   // [n_experts][ff][hidden]
    const float* up_exps;     // [n_experts][ff][hidden]
    const float* down_exps;   // [n_experts][hidden][ff]
    const float* shared_gate; // [hidden], null when the file has no shared expert
    const float* shared_ffn;  // gate [ff][hidden], up [ff][hidden], down [hidden][ff]
};

struct MoeScratch {
    float* expert;  // [2*ff]
    float* acc;     // [hidden]
};

// Routed experts plus the shared expert of one token: x[hidden] -> y[hidden].
// scratch must hold 2 * max(expert_ff, shared_ff) and hidden floats.
void moe_ffn(const float* x, const MoeWeights& w, const MoeConfig& cfg,
             uint32_t hidden, MoeScratch& sc, float* y);

}  // namespace f8
