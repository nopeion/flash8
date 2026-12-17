#pragma once
// Qwen4 Per-Layer Embedding (PLE / Engram) module, fp32 CPU reference.
//
// Each token hashes its (bigram, trigram) token window into `ple.n_heads()`
// (16) row indices of `per_layer_token_embd.weight` [128, 160003584], gathers
// and concatenates them to [2048], then mixes into the 4-stream HC residual:
//   key   = grouped_rmsnorm(ple_key @ emb, ple_norm_key)         [hc, hidden]
//   query = grouped_rmsnorm(res_hc, ple_norm_query)              [hc, hidden]
//   s_h   = dot(key_h, query_h) / sqrt(hidden)
//   g_h   = sigmoid(sign(s_h) * sqrt(max(|s_h|, 1e-6)))
//   gated = (ple_value @ emb) * g_h                              [hc, hidden]
//   conv  = silu(dilated_causal_conv1d(grouped_rmsnorm(gated, ple_norm_conv)))
//   out   = res_hc + gated + conv

#include "model/config.hpp"

#include <cstdint>

namespace f8 {

struct PleWeights {
    const float* key;         // [hc*hidden, hidden]
    const float* value;       // [hidden, hidden]
    const float* norm_key;    // [hc*hidden]
    const float* norm_query;  // [hc*hidden]
    const float* norm_conv;   // [hc*hidden]
    const float* conv1d;      // [conv_kernel, hc*hidden]  (stored [k][c] or ggml [c][k], see impl)
    float eps = 1e-6f;
};

struct PleState {
    // Dilated conv history: [(conv_kernel - 1) * ngram_size, hc * hidden], oldest first.
    float* conv;
    // Most recent (ngram_size - 1) token ids, oldest first; -1 means absent.
    int32_t prev_tokens[4] = {-1, -1, -1, -1};
};

struct PleScratch {
    float* key;     // [hc*hidden]
    float* query;   // [hc*hidden]
    float* value;   // [hidden]
    float* gated;   // [hc*hidden]
    float* normed;  // [hc*hidden]
    float* conv_out;// [hc*hidden]
};

// Compute the `ple.n_heads()` table row indices for `token` given `prev_tokens`
// (oldest-first array of length `ngram_size - 1`, -1 for missing), and advance
// `prev_tokens` in place.
void ple_hash_rows(const PleConfig& p, int32_t token, int32_t* prev_tokens,
                   int64_t* out_rows);

// Mix the gathered per-layer embedding `emb` [hidden] into `res_hc` [hc*hidden]
// (may update in place when out_hc == res_hc), advancing `st.conv`.
// `w.conv1d` is laid out [conv_kernel][hc*hidden] (tap k, channel c).
void ple_mix_step(const PleWeights& w, const ModelConfig& cfg, PleState& st,
                  PleScratch& sc, const float* emb, const float* res_hc,
                  float* out_hc);

}  // namespace f8
