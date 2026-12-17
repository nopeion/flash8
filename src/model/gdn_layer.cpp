#include "model/gdn_layer.hpp"

#include "core/common.hpp"
#include "ops/cpu/basic.hpp"
#include "ops/cpu/conv.hpp"
#include "ops/cpu/kda.hpp"

#include <cmath>

namespace f8 {

void gdn_layer_step(const GdnWeights& w, const ModelConfig& cfg, GdnState& st,
                    GdnScratch& sc, const float* x, float* y) {
    const uint32_t hidden = cfg.hidden;
    const uint32_t H = cfg.linear.n_v_heads;
    const uint32_t KH = cfg.linear.n_k_heads;
    const uint32_t K = cfg.linear.head_dim;
    const uint32_t V = K;
    const uint32_t key_dim = cfg.key_dim();
    const uint32_t value_dim = cfg.value_dim();
    const uint32_t conv_dim = cfg.conv_dim();
    const uint32_t kernel = cfg.linear.conv_kernel;
    F8_CHECK(H % KH == 0, "the v head count must be a multiple of the k head count");
    const uint32_t rep = H / KH;

    gemv_f32(w.qkv_z, x, sc.proj, 2 * key_dim + 2 * value_dim, hidden);
    const float* z = sc.proj + conv_dim;

    // The conv reads the raw projection, so its state keeps the pre-activation
    // values; the activated result goes to qkv.
    causal_conv1d_update(sc.proj, w.conv_w, nullptr, st.conv, sc.qkv, conv_dim, kernel);
    for (uint32_t i = 0; i < conv_dim; i++) sc.qkv[i] = silu(sc.qkv[i]);

    gemv_f32(w.beta_alpha, x, sc.ba, 2 * H, hidden);
    for (uint32_t h = 0; h < H; h++) {
        sc.beta[h] = sigmoid(sc.ba[h]);
        const float g = w.a[h] * softplus(sc.ba[H + h] + w.dt_bias[h]);
        for (uint32_t d = 0; d < K; d++) sc.g[h * K + d] = g;
    }

    for (uint32_t kh = 0; kh < KH; kh++) {
        l2_normalize(sc.qkv + kh * K, 1, K, 1e-6f);
        l2_normalize(sc.qkv + key_dim + kh * K, 1, K, 1e-6f);
    }
    const float q_scale = 1.f / std::sqrt(float(K));
    for (uint32_t h = 0; h < H; h++) {
        const uint32_t kh = h % KH;
        for (uint32_t d = 0; d < K; d++) {
            sc.qx[h * K + d] = sc.qkv[kh * K + d] * q_scale;
            sc.kx[h * K + d] = sc.qkv[key_dim + kh * K + d];
        }
    }

    kda_recurrent_step(sc.qx, sc.kx, sc.qkv + 2 * key_dim, sc.g, sc.beta, st.S, sc.att,
                       H, K, V);

    for (uint32_t h = 0; h < H; h++) {
        float* att = sc.att + h * V;
        rmsnorm(att, w.norm_w, att, V, w.eps);
        for (uint32_t d = 0; d < V; d++) att[d] *= sigmoid(z[h * V + d]);
    }

    gemv_f32(w.out, sc.att, y, hidden, value_dim);
}

void gdn_layer_prefill(const GdnWeights& w, const ModelConfig& cfg, GdnState& st,
                       GdnScratch& sc, const float* x, float* y, uint32_t T) {
    for (uint32_t t = 0; t < T; t++)
        gdn_layer_step(w, cfg, st, sc, x + size_t(t) * cfg.hidden,
                       y + size_t(t) * cfg.hidden);
}

}  // namespace f8
