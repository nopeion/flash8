#include "ops/cpu/attn.hpp"

#include "core/common.hpp"
#include "ops/cpu/basic.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace f8 {

void apply_partial_rope(float* x, uint32_t n_heads, uint32_t head_dim,
                        uint32_t rotary_dim, double theta, int32_t pos) {
    F8_CHECK(rotary_dim <= head_dim && (rotary_dim % 2) == 0,
             "rotary_dim must be even and <= head_dim");
    const uint32_t half = rotary_dim / 2;
    for (uint32_t h = 0; h < n_heads; h++) {
        float* v = x + size_t(h) * head_dim;
        for (uint32_t i = 0; i < half; i++) {
            const double inv_freq =
                std::pow(theta, -2.0 * double(i) / double(rotary_dim));
            const double ang = double(pos) * inv_freq;
            const float c = float(std::cos(ang));
            const float s = float(std::sin(ang));
            const float x0 = v[i];
            const float x1 = v[i + half];
            v[i] = x0 * c - x1 * s;
            v[i + half] = x0 * s + x1 * c;
        }
    }
}

void sparse_attn_step(const SparseAttnWeights& w, const ModelConfig& cfg,
                      const float* x, int32_t pos, float* k_cache,
                      float* v_cache, uint32_t new_idx, const int32_t* sel,
                      uint32_t n_sel, SparseAttnScratch& sc, float* y) {
    const uint32_t hidden = cfg.hidden;
    const uint32_t H = cfg.sparse.n_heads;
    const uint32_t HKV = cfg.sparse.n_kv_heads;
    const uint32_t D = cfg.sparse.head_dim;
    const uint32_t kv_dim = HKV * D;
    F8_CHECK(H % HKV == 0, "n_heads must be a multiple of n_kv_heads");
    F8_CHECK(n_sel > 0, "sparse_attn_step needs at least one selected token");
    const uint32_t gqa = H / HKV;

    // 1. Project interleaved [q | gate] per head, plus k and v.
    gemv_f32(w.wq, x, sc.q_gate, H * 2 * D, hidden);
    gemv_f32(w.wk, x, sc.k, kv_dim, hidden);
    gemv_f32(w.wv, x, sc.v, kv_dim, hidden);

    for (uint32_t h = 0; h < H; h++) {
        const float* src = sc.q_gate + size_t(h) * 2 * D;
        std::memcpy(sc.q + size_t(h) * D, src, D * sizeof(float));
        std::memcpy(sc.gate + size_t(h) * D, src + D, D * sizeof(float));
        rmsnorm(sc.q + size_t(h) * D, w.q_norm, sc.q + size_t(h) * D, D, w.eps);
    }
    for (uint32_t kh = 0; kh < HKV; kh++) {
        rmsnorm(sc.k + size_t(kh) * D, w.k_norm, sc.k + size_t(kh) * D, D, w.eps);
    }

    // 2. Partial NeoX RoPE on q and k.
    apply_partial_rope(sc.q, H, D, cfg.sparse.rotary_dim, cfg.sparse.rope_theta, pos);
    apply_partial_rope(sc.k, HKV, D, cfg.sparse.rotary_dim, cfg.sparse.rope_theta, pos);

    // 3. Store into KV cache.
    std::memcpy(k_cache + size_t(new_idx) * kv_dim, sc.k, kv_dim * sizeof(float));
    std::memcpy(v_cache + size_t(new_idx) * kv_dim, sc.v, kv_dim * sizeof(float));

    // 4. GQA over selected KV slots + output sigmoid gate.
    const float scale = 1.0f / std::sqrt(float(D));
    for (uint32_t h = 0; h < H; h++) {
        const uint32_t kh = h / gqa;
        const float* qh = sc.q + size_t(h) * D;
        float mx = -1e30f;
        for (uint32_t j = 0; j < n_sel; j++) {
            const float* kslot = k_cache + size_t(sel[j]) * kv_dim + size_t(kh) * D;
            float s = dot_f32(qh, kslot, D) * scale;
            sc.scores[j] = s;
            if (s > mx) mx = s;
        }
        float sum = 0.0f;
        for (uint32_t j = 0; j < n_sel; j++) {
            sc.scores[j] = std::exp(sc.scores[j] - mx);
            sum += sc.scores[j];
        }
        const float inv = 1.0f / sum;

        float* ah = sc.att + size_t(h) * D;
        std::fill(ah, ah + D, 0.0f);
        for (uint32_t j = 0; j < n_sel; j++) {
            const float p = sc.scores[j] * inv;
            const float* vslot = v_cache + size_t(sel[j]) * kv_dim + size_t(kh) * D;
            for (uint32_t d = 0; d < D; d++) ah[d] += p * vslot[d];
        }
        const float* gh = sc.gate + size_t(h) * D;
        for (uint32_t d = 0; d < D; d++) ah[d] *= sigmoid(gh[d]);
    }

    // 5. Output projection.
    gemv_f32(w.wo, sc.att, y, hidden, H * D);
}

}  // namespace f8
