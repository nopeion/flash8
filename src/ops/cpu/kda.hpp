#pragma once
// Kimi Delta Attention (KDA) CPU kernels, fp32.
//
// Decode-time recurrence (matches flash-linear-attention naive.py):
//   S[h][kk][vv] *= exp(g[h][kk])            per-key-dim decay
//   kv_mem[h][vv]  = sum_kk k[h][kk]*S[h][kk][vv]
//   delta[h][vv]   = (v[h][vv] - kv_mem[h][vv]) * beta[h]
//   S[h][kk][vv]  += k[h][kk] * delta[h][vv]
//   out[h][vv]     = sum_kk q[h][kk] * S[h][kk][vv]
//
// q/k L2 normalization (FLA style) is a separate helper applied by the layer
// before calling the step, matching HF's modeling order.

#include <cstdint>

namespace f8 {

// Apply FLA-style L2 normalization in place: x /= sqrt(sum(x^2) + eps)
// over `dim` contiguous elements, repeated `rows` times.
void l2_normalize(float* x, uint32_t rows, uint32_t dim, float eps = 1e-6f);

// One KDA recurrent step. Layouts (all contiguous, fp32):
//   q, k : [n_heads, k_dim]     (already L2-normalized for q,k if the layer does so)
//   v    : [n_heads, v_dim]
//   g    : [n_heads, k_dim]     negative log-decay (per key dim)
//   beta : [n_heads]            delta rate in (0,1]
//   S    : [n_heads, k_dim, v_dim]  recurrent state, updated in place
//   out  : [n_heads, v_dim]
void kda_recurrent_step(const float* q, const float* k, const float* v,
                        const float* g, const float* beta, float* S,
                        float* out, uint32_t n_heads, uint32_t k_dim,
                        uint32_t v_dim);

// Recurrent prefill: apply the step over `seq_len` tokens. Inputs are
// token-major: q[t], k[t], v[t] pointers advance by strides (n_heads*k_dim
// etc.). This is the naive O(T) path — correctness baseline; the chunked
// kernel replaces it later.
void kda_recurrent_prefill(const float* q, const float* k, const float* v,
                           const float* g, const float* beta, float* S,
                           float* out, uint32_t seq_len, uint32_t n_heads,
                           uint32_t k_dim, uint32_t v_dim);

}  // namespace f8
