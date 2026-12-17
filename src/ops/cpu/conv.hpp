#pragma once
// Depthwise causal conv1d (KDA short conv, kernel 4) + gated RMSNorm helpers.

#include <cstdint>

namespace f8 {

// Depthwise causal conv over one token, using persistent state of the last
// (kernel-1) tokens. Layouts:
//   x     : [ch]                current token input
//   w     : [kernel, ch]        weight, w[d*ch + c] taps depthwise
//   b     : [ch]                bias (may be null)
//   state : [kernel-1, ch]      previous tokens (oldest first), updated
//   y     : [ch]                output for the current token
void causal_conv1d_update(const float* x, const float* w, const float* b,
                          float* state, float* y, uint32_t ch,
                          uint32_t kernel);

// Full-sequence prefill: x[t] advances by ch. State (kernel-1 tokens) is used
// for the first outputs and updated to the last tokens at return.
void causal_conv1d_prefill(const float* x, const float* w, const float* b,
                           float* state, float* y, uint32_t n_tokens,
                           uint32_t ch, uint32_t kernel);

// Gated RMSNorm as used after KDA attention: per-head RMSNorm over head_dim
// for each of n_heads groups, then multiplied by gate [n_heads*head_dim].
//   x    : [n_heads, head_dim]  attention output (pre-norm)
//   gw   : [n_heads, head_dim]  norm weights
//   gate : [n_heads, head_dim]  (post-sigmoid) multiplicative gate
//   y    : [n_heads, head_dim]
void grouped_rmsnorm_gate(const float* x, const float* gw, const float* gate,
                          float* y, uint32_t n_heads, uint32_t head_dim,
                          float eps);

}  // namespace f8
