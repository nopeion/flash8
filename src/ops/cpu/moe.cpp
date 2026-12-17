#include "ops/cpu/moe.hpp"

#include "core/common.hpp"
#include "ops/cpu/basic.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace f8 {

void moe_route(const float* x, const RouterParams& p, uint32_t n_experts,
               uint32_t k, uint32_t* out_idx, float* out_w) {
    F8_CHECK(k <= kMaxActiveExperts, "k exceeds kMaxActiveExperts");
    F8_CHECK(k <= n_experts, "k exceeds the expert count");

    std::vector<float> logits(n_experts);
    gemv_f32(p.linear, x, logits.data(), n_experts, p.hidden);

    float top = logits[0];
    for (uint32_t e = 1; e < n_experts; e++) top = std::max(top, logits[e]);
    float sum = 0.f;
    for (uint32_t e = 0; e < n_experts; e++) {
        logits[e] = expf(logits[e] - top);
        sum += logits[e];
    }
    const float inv_sum = 1.f / sum;

    std::vector<uint32_t> order(n_experts);
    for (uint32_t e = 0; e < n_experts; e++) order[e] = e;
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](uint32_t a, uint32_t b) {
                          if (logits[a] != logits[b]) return logits[a] > logits[b];
                          return a < b;
                      });

    float top_sum = 0.f;
    for (uint32_t i = 0; i < k; i++) {
        out_idx[i] = order[i];
        out_w[i] = logits[order[i]] * inv_sum;
        top_sum += out_w[i];
    }
    if (p.norm_topk) {
        const float inv = 1.f / std::max(top_sum, 1e-20f);
        for (uint32_t i = 0; i < k; i++) out_w[i] *= inv;
    }
}

void expert_ffn(const float* gate, const float* up, const float* down,
                const float* x, float* y, uint32_t hidden, uint32_t ff,
                float* scratch) {
    float* h = scratch;
    float* u = scratch + ff;
    gemv_f32(gate, x, h, ff, hidden);
    gemv_f32(up, x, u, ff, hidden);
    for (uint32_t d = 0; d < ff; d++) h[d] = silu(h[d]) * u[d];
    gemv_f32(down, h, y, hidden, ff);
}

void moe_ffn(const float* x, const MoeWeights& w, const MoeConfig& cfg,
             uint32_t hidden, MoeScratch& sc, float* y) {
    const uint32_t ff = cfg.expert_ff;
    const uint32_t k = cfg.n_active;
    F8_CHECK(k <= kMaxActiveExperts, "the active expert count exceeds kMaxActiveExperts");

    uint32_t idx[kMaxActiveExperts];
    float weight[kMaxActiveExperts];
    RouterParams rp{w.router, cfg.norm_topk, hidden};
    moe_route(x, rp, cfg.n_experts, k, idx, weight);

    std::fill(y, y + hidden, 0.f);
    for (uint32_t i = 0; i < k; i++) {
        const size_t e = idx[i];
        expert_ffn(w.gate_exps + e * ff * hidden, w.up_exps + e * ff * hidden,
                   w.down_exps + e * hidden * ff, x, sc.acc, hidden, ff, sc.expert);
        for (uint32_t j = 0; j < hidden; j++) y[j] += weight[i] * sc.acc[j];
    }

    if (w.shared_ffn) {
        const float gate = sigmoid(dot_f32(w.shared_gate, x, hidden));
        const uint32_t sff = cfg.shared_ff;
        expert_ffn(w.shared_ffn, w.shared_ffn + sff * hidden,
                   w.shared_ffn + 2 * sff * hidden, x, sc.acc, hidden, sff, sc.expert);
        for (uint32_t j = 0; j < hidden; j++) y[j] += gate * sc.acc[j];
    }
}

}  // namespace f8
