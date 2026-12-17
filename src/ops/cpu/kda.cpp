#include "ops/cpu/kda.hpp"

#include <cmath>

namespace f8 {

void l2_normalize(float* x, uint32_t rows, uint32_t dim, float eps) {
    for (uint32_t r = 0; r < rows; r++) {
        float* row = x + size_t(r) * dim;
        float sq = 0.f;
        for (uint32_t i = 0; i < dim; i++) sq += row[i] * row[i];
        float inv = 1.f / std::sqrt(sq + eps);
        for (uint32_t i = 0; i < dim; i++) row[i] *= inv;
    }
}

void kda_recurrent_step(const float* q, const float* k, const float* v,
                        const float* g, const float* beta, float* S,
                        float* out, uint32_t n_heads, uint32_t k_dim,
                        uint32_t v_dim) {
    const size_t plane = size_t(k_dim) * v_dim;
    for (uint32_t h = 0; h < n_heads; h++) {
        float* Sh = S + size_t(h) * plane;
        const float* qh = q + size_t(h) * k_dim;
        const float* kh = k + size_t(h) * k_dim;
        const float* vh = v + size_t(h) * v_dim;
        const float* gh = g + size_t(h) * k_dim;

        // 1) decay by per-key-dim gate
        for (uint32_t kk = 0; kk < k_dim; kk++) {
            float e = std::exp(gh[kk]);
            float* Srow = Sh + size_t(kk) * v_dim;
            for (uint32_t vv = 0; vv < v_dim; vv++) Srow[vv] *= e;
        }
        // 2) kv_mem[vv] = sum_kk k*state
        // 3) delta[vv] = (v - kv_mem) * beta
        // 4) S += k ⊗ delta
        // 5) out[vv] = sum_kk q*state   (after update — same state is final)
        for (uint32_t vv = 0; vv < v_dim; vv++) {
            float kv_mem = 0.f;
            for (uint32_t kk = 0; kk < k_dim; kk++)
                kv_mem += kh[kk] * Sh[size_t(kk) * v_dim + vv];
            float d = (vh[vv] - kv_mem) * beta[h];
            for (uint32_t kk = 0; kk < k_dim; kk++)
                Sh[size_t(kk) * v_dim + vv] += kh[kk] * d;
            float o = 0.f;
            for (uint32_t kk = 0; kk < k_dim; kk++)
                o += qh[kk] * Sh[size_t(kk) * v_dim + vv];
            out[size_t(h) * v_dim + vv] = o;
        }
    }
}

void kda_recurrent_prefill(const float* q, const float* k, const float* v,
                           const float* g, const float* beta, float* S,
                           float* out, uint32_t seq_len, uint32_t n_heads,
                           uint32_t k_dim, uint32_t v_dim) {
    const size_t q_stride = size_t(n_heads) * k_dim;
    const size_t v_stride = size_t(n_heads) * v_dim;
    const size_t g_stride = size_t(n_heads) * k_dim;
    for (uint32_t t = 0; t < seq_len; t++) {
        kda_recurrent_step(q + t * q_stride, k + t * q_stride, v + t * v_stride,
                           g + t * g_stride, beta + t * n_heads, S,
                           out + t * v_stride, n_heads, k_dim, v_dim);
    }
}

}  // namespace f8
