#include "ops/cpu/indexer.hpp"

#include "core/common.hpp"
#include "ops/cpu/attn.hpp"
#include "ops/cpu/basic.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace f8 {

void qsa_indexer_push(const IndexerWeights& w, const ModelConfig& cfg,
                      const float* x, int32_t pos, IndexerCache& cache) {
    const uint32_t D = cfg.sparse.indexer_head_dim;
    const uint32_t pool = cfg.sparse.indexer_compress;
    const uint32_t idx = cache.n_tokens;

    gemv_f32(w.k_proj, x, cache.raw_k + size_t(idx) * D, D, cfg.hidden);
    cache.n_tokens++;

    if (cache.n_tokens % pool == 0) {
        const uint32_t b = (cache.n_tokens / pool) - 1;
        float* dst = cache.pooled_k + size_t(b) * D;
        std::fill(dst, dst + D, 0.0f);
        const float inv = 1.0f / float(pool);
        for (uint32_t m = 0; m < pool; m++) {
            const float* rk = cache.raw_k + size_t(b * pool + m) * D;
            for (uint32_t d = 0; d < D; d++) dst[d] += rk[d] * inv;
        }
        rmsnorm(dst, w.k_norm, dst, D, w.eps);
        const int32_t first_pos = pos - int32_t(pool) + 1;
        apply_partial_rope(dst, 1, D, cfg.sparse.rotary_dim,
                           cfg.sparse.rope_theta, first_pos);
    }
}

void qsa_indexer_select(const IndexerWeights& w, const ModelConfig& cfg,
                        const float* x, int32_t pos, const IndexerCache& cache,
                        int32_t* out_sel, uint32_t* out_n) {
    const uint32_t H = cfg.sparse.indexer_heads;
    const uint32_t D = cfg.sparse.indexer_head_dim;
    const uint32_t pool = cfg.sparse.indexer_compress;
    const uint32_t max_pools = cfg.sparse.indexer_top_k / pool;
    const uint32_t n_pools = cache.n_tokens / pool;
    const uint32_t tail_start = n_pools * pool;

    // Short sequence: every cached token fits inside the budget.
    if (n_pools <= max_pools) {
        for (uint32_t i = 0; i < cache.n_tokens; i++) out_sel[i] = int32_t(i);
        *out_n = cache.n_tokens;
        return;
    }

    std::vector<float> q(size_t(H) * D);
    gemv_f32(w.q_proj, x, q.data(), H * D, cfg.hidden);
    for (uint32_t h = 0; h < H; h++) {
        rmsnorm(q.data() + size_t(h) * D, w.q_norm, q.data() + size_t(h) * D, D, w.eps);
    }
    apply_partial_rope(q.data(), H, D, cfg.sparse.rotary_dim, cfg.sparse.rope_theta, pos);

    const float inv_sqrt_d = 1.0f / std::sqrt(float(D));
    std::vector<float> scores(n_pools, 0.0f);
    for (uint32_t b = 0; b < n_pools; b++) {
        const float* kb = cache.pooled_k + size_t(b) * D;
        float acc = 0.0f;
        for (uint32_t h = 0; h < H; h++) {
            float d = dot_f32(q.data() + size_t(h) * D, kb, D);
            if (d > 0.0f) acc += d;
        }
        scores[b] = acc * inv_sqrt_d;
    }

    std::vector<uint32_t> order(n_pools);
    for (uint32_t b = 0; b < n_pools; b++) order[b] = b;
    std::partial_sort(order.begin(), order.begin() + max_pools, order.end(),
                      [&](uint32_t a, uint32_t b) {
                          if (scores[a] != scores[b]) return scores[a] > scores[b];
                          return a < b;
                      });
    std::sort(order.begin(), order.begin() + max_pools);

    uint32_t cnt = 0;
    for (uint32_t i = 0; i < max_pools; i++) {
        const uint32_t base = order[i] * pool;
        for (uint32_t m = 0; m < pool; m++) out_sel[cnt++] = int32_t(base + m);
    }
    for (uint32_t t = tail_start; t < cache.n_tokens; t++) {
        out_sel[cnt++] = int32_t(t);
    }
    *out_n = cnt;
}

}  // namespace f8
