#pragma once
// Gated DeltaNet block of qwen4exp (30 of the 40 trunk blocks), fp32 CPU
// reference. Per token:
//   proj = attn_qkv_gate @ x      [q key_dim | k key_dim | v value_dim | z value_dim]
//   q,k,v = silu(causal depthwise conv over q|k|v, kernel 4, no bias)
//   g     = ssm_a * softplus(alpha + dt_bias)     ssm_a is -exp(A_log), folded
//   beta  = sigmoid(beta_logit)
//   q,k   = l2norm per k head;  q /= sqrt(head_dim)
//   S     = S*exp(g);  S += k (v - S^T k)^T beta;  att = S^T q
//           v heads 2j and 2j+1 share q/k head j
//   att   = rmsnorm(att) * norm_w * sigmoid(z)    per v head
//   y     = ssm_out @ att

#include "model/config.hpp"

#include <cstdint>

namespace f8 {

struct GdnWeights {
    const float* qkv_z;      // [2*key_dim + 2*value_dim][hidden]
    const float* conv_w;     // [kernel][conv_dim], depthwise, no bias
    const float* dt_bias;    // [n_v_heads]
    const float* a;          // [n_v_heads], -exp(A_log)
    const float* beta_alpha; // [2*n_v_heads][hidden]: beta logits, then alpha logits
    const float* norm_w;     // [head_dim]
    const float* out;        // [hidden][value_dim]
    float eps = 1e-6f;
};

struct GdnState {
    float* conv;  // [(kernel-1)*conv_dim] previous conv inputs, oldest first
    float* S;     // [n_v_heads][head_dim][head_dim] fp32
};

struct GdnScratch {
    float* proj;  // [2*key_dim + 2*value_dim]
    float* qkv;   // [conv_dim] conv output after silu, with q and k l2-normalised
    float* qx;    // [n_v_heads][head_dim]
    float* kx;    // [n_v_heads][head_dim]
    float* g;     // [n_v_heads][head_dim] scalar gate repeated over the key dim
    float* beta;  // [n_v_heads]
    float* ba;    // [2*n_v_heads]
    float* att;   // [value_dim]
};

// One token: x[hidden] -> y[hidden], state updated in place.
void gdn_layer_step(const GdnWeights& w, const ModelConfig& cfg, GdnState& st,
                    GdnScratch& sc, const float* x, float* y);

// T tokens, x and y token-major; state is used and advanced.
void gdn_layer_prefill(const GdnWeights& w, const ModelConfig& cfg, GdnState& st,
                       GdnScratch& sc, const float* x, float* y, uint32_t T);

}  // namespace f8
