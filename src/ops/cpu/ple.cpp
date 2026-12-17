#include "ops/cpu/ple.hpp"

#include "core/common.hpp"
#include "ops/cpu/basic.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace f8 {

void ple_hash_rows(const PleConfig& p, int32_t token, int32_t* prev_tokens,
                   int64_t* out_rows) {
    const uint32_t ngram = p.ngram_size;
    const uint32_t per_gram = p.heads_per_ngram;
    const uint32_t n_prev = ngram - 1;
    const int64_t eos = int64_t(p.eos_token_id);
    F8_CHECK(ngram >= 2 && ngram <= 5, "ple ngram_size out of supported range");

    int64_t ctx[5];
    ctx[0] = int64_t(token);
    bool cut = false;
    for (uint32_t s = 1; s < ngram; s++) {
        const int32_t t = cut ? -1 : prev_tokens[n_prev - s];
        cut = cut || t < 0 || int64_t(t) == eos;
        ctx[s] = cut ? eos : int64_t(t);
    }

    for (uint32_t n = 2; n <= ngram; n++) {
        uint64_t mixed = uint64_t(ctx[0]) * uint64_t(p.multipliers[0]);
        for (uint32_t j = 1; j < n; j++) {
            mixed ^= uint64_t(ctx[j]) * uint64_t(p.multipliers[j]);
        }
        const uint32_t base = (n - 2) * per_gram;
        for (uint32_t g = 0; g < per_gram; g++) {
            const uint32_t h = base + g;
            out_rows[h] = int64_t(mixed % uint64_t(p.head_vocab_sizes[h])) +
                          p.head_offsets[h];
        }
    }

    // Advance sliding predecessor window (oldest first).
    for (uint32_t i = 0; i + 1 < n_prev; i++) prev_tokens[i] = prev_tokens[i + 1];
    if (n_prev > 0) prev_tokens[n_prev - 1] = token;
}

void ple_mix_step(const PleWeights& w, const ModelConfig& cfg, PleState& st,
                  PleScratch& sc, const float* emb, const float* res_hc,
                  float* out_hc) {
    const uint32_t hidden = cfg.hidden;
    const uint32_t hc = cfg.hc.count;
    const uint32_t hc_dim = cfg.hc_dim();
    const uint32_t kern = cfg.ple.conv_kernel;
    const uint32_t dil = cfg.ple.ngram_size;
    const uint32_t hist = (kern - 1) * dil;

    gemv_f32(w.key, emb, sc.key, hc_dim, hidden);
    gemv_f32(w.value, emb, sc.value, hidden, hidden);

    for (uint32_t s = 0; s < hc; s++) {
        const size_t off = size_t(s) * hidden;
        rmsnorm(sc.key + off, w.norm_key + off, sc.key + off, hidden, w.eps);
        rmsnorm(res_hc + off, w.norm_query + off, sc.query + off, hidden, w.eps);
    }

    const float inv_sqrt = 1.0f / std::sqrt(float(hidden));
    for (uint32_t s = 0; s < hc; s++) {
        const size_t off = size_t(s) * hidden;
        const float dot = dot_f32(sc.key + off, sc.query + off, hidden) * inv_sqrt;
        const float sgn = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);
        const float mag = std::sqrt(std::max(std::fabs(dot), 1e-6f));
        const float g = sigmoid(sgn * mag);
        for (uint32_t i = 0; i < hidden; i++) sc.gated[off + i] = sc.value[i] * g;
        rmsnorm(sc.gated + off, w.norm_conv + off, sc.normed + off, hidden, w.eps);
    }

    // Dilated causal depthwise conv1d over sc.normed with dilation = ngram_size.
    for (uint32_t c = 0; c < hc_dim; c++) {
        float acc = 0.0f;
        for (uint32_t k = 0; k + 1 < kern; k++) {
            const uint32_t row = k * dil;
            acc += w.conv1d[size_t(k) * hc_dim + c] * st.conv[size_t(row) * hc_dim + c];
        }
        acc += w.conv1d[size_t(kern - 1) * hc_dim + c] * sc.normed[c];
        sc.conv_out[c] = silu(acc);
    }

    // Advance conv history by 1 token.
    if (hist > 1) {
        std::memmove(st.conv, st.conv + hc_dim, size_t(hist - 1) * hc_dim * sizeof(float));
    }
    if (hist > 0) {
        std::memcpy(st.conv + size_t(hist - 1) * hc_dim, sc.normed, hc_dim * sizeof(float));
    }

    for (uint32_t c = 0; c < hc_dim; c++) {
        out_hc[c] = res_hc[c] + sc.gated[c] + sc.conv_out[c];
    }
}

}  // namespace f8
