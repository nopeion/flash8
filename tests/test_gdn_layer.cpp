// Full Qwen4 Gated DeltaNet (GDN) layer vs numpy reference (scripts/dump_gdn_layer_ref.py).
#include "model/gdn_layer.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

using namespace f8;

static bool close(float a, float b, float rel = 5e-4f, float abs_tol = 2e-5f) {
    float d = std::fabs(a - b);
    return d <= abs_tol || d <= rel * std::fabs(b);
}

static uint32_t ru32(std::ifstream& f) {
    uint32_t v;
    f.read(reinterpret_cast<char*>(&v), 4);
    return v;
}
static float rf32(std::ifstream& f) {
    float v;
    f.read(reinterpret_cast<char*>(&v), 4);
    return v;
}
static std::vector<float> rv(std::ifstream& f, size_t n) {
    std::vector<float> v(n);
    f.read(reinterpret_cast<char*>(v.data()), n * 4);
    return v;
}

int main() {
    std::ifstream f("tests/gdn_layer_ref.bin", std::ios::binary);
    if (!f) {
        printf("SKIP: tests/gdn_layer_ref.bin missing\n");
        return 0;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);

    uint32_t KH = ru32(f), H = ru32(f), K = ru32(f);
    uint32_t hidden = ru32(f), kernel = ru32(f), T = ru32(f);
    float eps = rf32(f);

    ModelConfig cfg;
    cfg.hidden = hidden;
    cfg.linear.n_k_heads = KH;
    cfg.linear.n_v_heads = H;
    cfg.linear.head_dim = K;
    cfg.linear.conv_kernel = kernel;

    uint32_t key_dim = cfg.key_dim();
    uint32_t value_dim = cfg.value_dim();
    uint32_t conv_dim = cfg.conv_dim();
    uint32_t proj_dim = conv_dim + value_dim;

    auto qkv_z = rv(f, proj_dim * hidden);
    auto conv_w = rv(f, kernel * conv_dim);
    auto dt_bias = rv(f, H);
    auto a = rv(f, H);
    auto beta_alpha = rv(f, 2 * H * hidden);
    auto norm_w = rv(f, K);
    auto out_w = rv(f, hidden * value_dim);
    auto conv0 = rv(f, (kernel - 1) * conv_dim);
    auto S0 = rv(f, H * K * K);
    auto x = rv(f, T * hidden);
    auto y_ref = rv(f, T * hidden);
    auto S1_ref = rv(f, H * K * K);

    GdnWeights w{qkv_z.data(), conv_w.data(), dt_bias.data(), a.data(),
                 beta_alpha.data(), norm_w.data(), out_w.data(), eps};

    std::vector<float> conv = conv0, S = S0;
    GdnState st{conv.data(), S.data()};

    std::vector<float> proj(proj_dim), qkv(conv_dim), qx(H * K), kx(H * K),
        g(H * K), beta(H), ba(2 * H), att(value_dim);
    GdnScratch sc{proj.data(), qkv.data(), qx.data(), kx.data(),
                  g.data(), beta.data(), ba.data(), att.data()};

    std::vector<float> y(T * hidden);
    gdn_layer_prefill(w, cfg, st, sc, x.data(), y.data(), T);

    size_t bad_y = 0, bad_s = 0;
    for (size_t i = 0; i < y.size(); i++) {
        if (!close(y[i], y_ref[i])) {
            bad_y++;
            if (bad_y <= 5) printf("  y[%zu]: got %g ref %g\n", i, y[i], y_ref[i]);
        }
    }
    for (size_t i = 0; i < S.size(); i++) {
        if (!close(S[i], S1_ref[i])) {
            bad_s++;
            if (bad_s <= 5) printf("  S[%zu]: got %g ref %g\n", i, S[i], S1_ref[i]);
        }
    }
    printf("gdn_layer: y %zu bad / %zu, S %zu bad / %zu\n",
           bad_y, y.size(), bad_s, S.size());
    if (bad_y == 0 && bad_s == 0) {
        printf("gdn_layer test: OK\n");
        return 0;
    }
    printf("gdn_layer test: FAILED\n");
    return 1;
}
