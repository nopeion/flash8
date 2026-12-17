#pragma once
// Qwen4 QSA K-Pool indexer, fp32 CPU reference.
//
// Each token stores its raw pre-norm indexer key:
//   k_raw[t] = k_proj @ x_t                           [idx_dim]
// Every full block b of `compress` (4) consecutive tokens produces one pooled key:
//   k_pool[b] = RoPE(rmsnorm(mean(k_raw[4b..4b+3]), k_norm), pos = 4b)
// Query for token at `pos`:
//   q = RoPE(rmsnorm(q_proj @ x, q_norm), pos)        [n_idx_heads, idx_dim]
// Block score:
//   score[b] = sum_{h=0..n_idx_heads-1} ReLU(q_h . k_pool[b]) / sqrt(idx_dim)
// Selection:
//   top (top_k / compress) blocks (<= 512 blocks = 2048 tokens) plus the
//   incomplete trailing tokens (n_tokens % compress, 0..3 tokens).

#include "model/config.hpp"

#include <cstdint>

namespace f8 {

struct IndexerWeights {
    const float* q_proj;  // [n_idx_heads * idx_dim, hidden]
    const float* k_proj;  // [idx_dim, hidden]
    const float* q_norm;  // [idx_dim]
    const float* k_norm;  // [idx_dim]
    float eps = 1e-6f;
};

struct IndexerCache {
    // Caller-owned flat buffers:
    //   raw_k    : [max_tokens, idx_dim]
    //   pooled_k : [max_tokens / compress, idx_dim]
    //   n_tokens : total tokens pushed so far
    float* raw_k = nullptr;
    float* pooled_k = nullptr;
    uint32_t n_tokens = 0;
};

// Push token at index `pos` (expected == cache.n_tokens) into the indexer cache.
// When a full block of `compress` tokens completes, computes and stores its
// pooled, normed, RoPE-rotated key at position `pos - compress + 1`.
void qsa_indexer_push(const IndexerWeights& w, const ModelConfig& cfg,
                      const float* x, int32_t pos, IndexerCache& cache);

// Score all completed pools for query token `x` at `pos` and write the selected
// token indices (ascending) to `out_sel`, returning the count in `*out_n`.
// `out_sel` must have space for at least `indexer_top_k + indexer_compress`.
void qsa_indexer_select(const IndexerWeights& w, const ModelConfig& cfg,
                        const float* x, int32_t pos, const IndexerCache& cache,
                        int32_t* out_sel, uint32_t* out_n);

}  // namespace f8
