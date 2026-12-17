// Layer tests vs numpy reference: causal conv1d, Qwen4 HC mix/combine, MoE route+FFN.
#include "ops/cpu/basic.hpp"
#include "ops/cpu/conv.hpp"
#include "ops/cpu/hc.hpp"
#include "ops/cpu/moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

using namespace f8;

static int failures = 0;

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
static std::vector<float> rf32v(std::ifstream& f, size_t n) {
    std::vector<float> v(n);
    f.read(reinterpret_cast<char*>(v.data()), n * 4);
    return v;
}

static void test_conv(std::ifstream& f, uint32_t n) {
    for (uint32_t c = 0; c < n; c++) {
        uint32_t ch = ru32(f), kernel = ru32(f), T = ru32(f);
        auto w = rf32v(f, kernel * ch);
        auto b = rf32v(f, ch);
        auto st0 = rf32v(f, (kernel - 1) * ch);
        auto x = rf32v(f, T * ch);
        auto y_ref = rf32v(f, T * ch);
        auto st1_ref = rf32v(f, (kernel - 1) * ch);

        std::vector<float> st = st0, y(T * ch);
        causal_conv1d_prefill(x.data(), w.data(), b.data(), st.data(),
                              y.data(), T, ch, kernel);
        size_t bad = 0;
        for (size_t i = 0; i < y.size(); i++)
            if (!close(y[i], y_ref[i])) bad++;
        for (size_t i = 0; i < st.size(); i++)
            if (!close(st[i], st1_ref[i])) bad++;
        printf("conv %u: %zu bad / %zu\n", c, bad, y.size() + st.size());
        if (bad) failures++;
    }
}

static void test_hc(std::ifstream& f, uint32_t n) {
    for (uint32_t c = 0; c < n; c++) {
        uint32_t hc = ru32(f), hidden = ru32(f), low_rank = ru32(f);
        float eps = rf32(f);
        uint32_t hc_dim = hc * hidden;
        auto streams = rf32v(f, hc_dim);
        auto norm_w = rf32v(f, hc_dim);
        auto down_inject = rf32v(f, (low_rank + hc) * hc_dim);
        auto up = rf32v(f, hc_dim * low_rank);
        auto block_out = rf32v(f, hidden);
        auto mixed_ref = rf32v(f, hidden);
        auto inject_ref = rf32v(f, hc);
        auto out_ref = rf32v(f, hc_dim);

        HcParams p{norm_w.data(), up.data(), nullptr, nullptr, down_inject.data(),
                   eps, hc, low_rank};
        std::vector<float> xn(hc_dim), lo(low_rank + hc), gate(hc_dim);
        HcScratch sc{xn.data(), lo.data(), gate.data()};
        std::vector<float> mixed(hidden), inject(hc), out(hc_dim);

        hc_mix(p, streams.data(), sc, hidden, mixed.data(), inject.data());
        hc_combine(streams.data(), block_out.data(), inject.data(), hc, hidden, out.data());

        size_t b1 = 0, b2 = 0, b3 = 0;
        for (size_t i = 0; i < hidden; i++) if (!close(mixed[i], mixed_ref[i])) b1++;
        for (size_t i = 0; i < hc; i++) if (!close(inject[i], inject_ref[i])) b2++;
        for (size_t i = 0; i < hc_dim; i++) if (!close(out[i], out_ref[i])) b3++;
        size_t bad = b1 + b2 + b3;
        printf("hc %u: %zu bad (mixed %zu inject %zu out %zu)\n", c, bad, b1, b2, b3);
        if (bad) failures++;
    }
}

static void test_moe(std::ifstream& f, uint32_t n) {
    for (uint32_t c = 0; c < n; c++) {
        uint32_t hidden = ru32(f), n_experts = ru32(f), k = ru32(f);
        uint32_t ff = ru32(f), sff = ru32(f);
        auto router = rf32v(f, n_experts * hidden);
        auto gate_exps = rf32v(f, n_experts * ff * hidden);
        auto up_exps = rf32v(f, n_experts * ff * hidden);
        auto down_exps = rf32v(f, n_experts * hidden * ff);
        auto shared_gate = rf32v(f, hidden);
        auto shared_ffn = rf32v(f, 2 * sff * hidden + hidden * sff);
        auto x = rf32v(f, hidden);
        std::vector<uint32_t> idx_ref(k);
        for (uint32_t i = 0; i < k; i++) idx_ref[i] = ru32(f);
        auto w_ref = rf32v(f, k);
        auto y_ref = rf32v(f, hidden);

        RouterParams rp{router.data(), true, hidden};
        std::vector<uint32_t> idx(k);
        std::vector<float> rw(k);
        moe_route(x.data(), rp, n_experts, k, idx.data(), rw.data());

        MoeWeights mw{router.data(), gate_exps.data(), up_exps.data(),
                      down_exps.data(), shared_gate.data(), shared_ffn.data()};
        MoeConfig mcfg{n_experts, k, ff, sff, true};
        std::vector<float> exp_sc(2 * std::max(ff, sff)), acc_sc(hidden), y(hidden);
        MoeScratch msc{exp_sc.data(), acc_sc.data()};
        moe_ffn(x.data(), mw, mcfg, hidden, msc, y.data());

        size_t b_idx = 0, b_w = 0, b_y = 0;
        for (uint32_t i = 0; i < k; i++) if (idx[i] != idx_ref[i]) b_idx++;
        for (uint32_t i = 0; i < k; i++) if (!close(rw[i], w_ref[i])) b_w++;
        for (uint32_t i = 0; i < hidden; i++) if (!close(y[i], y_ref[i])) b_y++;
        size_t bad = b_idx + b_w + b_y;
        printf("moe %u: %zu bad (idx %zu w %zu y %zu)\n", c, bad, b_idx, b_w, b_y);
        if (bad) failures++;
    }
}

int main() {
    std::ifstream f("tests/layer_ref.bin", std::ios::binary);
    if (!f) {
        printf("SKIP: tests/layer_ref.bin missing\n");
        return 0;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    char magic[4];
    f.read(magic, 4);
    if (memcmp(magic, "LAY4", 4) != 0) {
        printf("FAIL bad magic\n");
        return 1;
    }
    test_conv(f, ru32(f));
    test_hc(f, ru32(f));
    test_moe(f, ru32(f));
    if (failures == 0) printf("layers test: OK\n");
    else printf("layers test: %d FAILURES\n", failures);
    return failures ? 1 : 0;
}
