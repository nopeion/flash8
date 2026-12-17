#pragma once
// Qwen4 gated sparse grouped-query attention (QSA/GQA), fp32 CPU reference.
//
// Per token at position `pos`:
//   q_gate = wq @ x      [n_heads, 2, head_dim] -> interleaved [q | gate] per head
//   q      = rmsnorm(q, q_norm)   per head, then partial NeoX RoPE (first rotary_dim)
//   k      = rmsnorm(wk @ x, k_norm) per kv head, then partial NeoX RoPE
//   v      = wv @ x      [n_kv_heads, head_dim]
//   store (k, v) at cache slot `new_idx`
//   att    = GQA softmax(q . k[sel] / sqrt(head_dim)) @ v[sel]
//   y      = wo @ (att * sigmoid(gate))

#include "model/config.hpp"

#include <cstdint>

namespace f8 {

struct SparseAttnWeights {
    const float* wq;      // [n_heads * 2 * head_dim, hidden]
    const float* wk;      // [n_kv_heads * head_dim, hidden]
    const float* wv;      // [n_kv_heads * head_dim, hidden]
    const float* wo;      // [hidden, n_heads * head_dim]
    const float* q_norm;  // [head_dim], (1 + w) folded
    const float* k_norm;  // [head_dim], (1 + w) folded
    float eps = 1e-6f;
};

struct SparseAttnScratch {
    float* q_gate;  // [n_heads * 2 * head_dim]
    float* q;       // [n_heads * head_dim]
    float* gate;    // [n_heads * head_dim]
    float* k;       // [n_kv_heads * head_dim]
    float* v;       // [n_kv_heads * head_dim]
    float* scores;  // [max_sel]
    float* att;     // [n_heads * head_dim]
};

// Partial NeoX RoPE in place on `n_heads` vectors of length `head_dim`:
// rotates pairs (i, i + rotary_dim/2) for i < rotary_dim/2.
void apply_partial_rope(float* x, uint32_t n_heads, uint32_t head_dim,
                        uint32_t rotary_dim, double theta, int32_t pos);

// Decode step for one query token at `pos`.
//   k_cache, v_cache : [capacity, n_kv_heads * head_dim]
//   sel[0..n_sel)    : selected cache indices (should include new_idx)
void sparse_attn_step(const SparseAttnWeights& w, const ModelConfig& cfg,
                      const float* x, int32_t pos, float* k_cache,
                      float* v_cache, uint32_t new_idx, const int32_t* sel,
                      uint32_t n_sel, SparseAttnScratch& sc, float* y);

}  // namespace f8
