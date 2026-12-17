#include "ops/cpu/conv.hpp"

#include <cmath>

namespace f8 {

void causal_conv1d_update(const float* x, const float* w, const float* b,
                          float* state, float* y, uint32_t ch,
                          uint32_t kernel) {
    // taps: state[0] (oldest) .. state[k-2], then x
    for (uint32_t c = 0; c < ch; c++) {
        float acc = b ? b[c] : 0.f;
        for (uint32_t d = 0; d < kernel - 1; d++)
            acc += w[d * ch + c] * state[size_t(d) * ch + c];
        acc += w[(kernel - 1) * ch + c] * x[c];
        y[c] = acc;
    }
    // shift state: drop oldest, append current
    for (uint32_t d = 0; d < kernel - 2; d++)
        for (uint32_t c = 0; c < ch; c++)
            state[size_t(d) * ch + c] = state[size_t(d + 1) * ch + c];
    for (uint32_t c = 0; c < ch; c++)
        state[(kernel - 2) * ch + c] = x[c];
}

void causal_conv1d_prefill(const float* x, const float* w, const float* b,
                           float* state, float* y, uint32_t n_tokens,
                           uint32_t ch, uint32_t kernel) {
    for (uint32_t t = 0; t < n_tokens; t++)
        causal_conv1d_update(x + size_t(t) * ch, w, b, state,
                             y + size_t(t) * ch, ch, kernel);
}

void grouped_rmsnorm_gate(const float* x, const float* gw, const float* gate,
                          float* y, uint32_t n_heads, uint32_t head_dim,
                          float eps) {
    for (uint32_t h = 0; h < n_heads; h++) {
        const float* xh = x + size_t(h) * head_dim;
        float sq = 0.f;
        for (uint32_t i = 0; i < head_dim; i++) sq += xh[i] * xh[i];
        float inv = 1.f / std::sqrt(sq / float(head_dim) + eps);
        for (uint32_t i = 0; i < head_dim; i++) {
            size_t idx = size_t(h) * head_dim + i;
            y[idx] = xh[i] * inv * gw[idx] * gate[idx];
        }
    }
}

}  // namespace f8
