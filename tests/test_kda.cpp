// KDA kernel vs numpy reference (scripts/dump_kda_ref.py).
// fp32 comparison with small tolerances; the numpy path accumulates in the
// same key-dim order, so agreement should be ~1e-6.
#include "ops/cpu/kda.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

using namespace f8;

static int failures = 0;

static bool close(float a, float b, float rel = 2e-5f, float abs_tol = 1e-6f) {
    float d = std::fabs(a - b);
    return d <= abs_tol || d <= rel * std::fabs(b);
}

static uint32_t read_u32(std::ifstream& f) {
    uint32_t v;
    f.read(reinterpret_cast<char*>(&v), 4);
    return v;
}
static std::vector<float> read_f32(std::ifstream& f, size_t n) {
    std::vector<float> v(n);
    f.read(reinterpret_cast<char*>(v.data()), n * 4);
    return v;
}

static void test_kda_cases(std::ifstream& f, uint32_t n_cases) {
    for (uint32_t c = 0; c < n_cases; c++) {
        uint32_t H = read_u32(f), K = read_u32(f), V = read_u32(f), T = read_u32(f);
        auto q = read_f32(f, size_t(T) * H * K);
        auto k = read_f32(f, size_t(T) * H * K);
        auto v = read_f32(f, size_t(T) * H * V);
        auto g = read_f32(f, size_t(T) * H * K);
        auto beta = read_f32(f, size_t(T) * H);
        auto S0 = read_f32(f, size_t(H) * K * V);
        auto S1_ref = read_f32(f, size_t(H) * K * V);
        auto out_ref = read_f32(f, size_t(T) * H * V);

        std::vector<float> S = S0;
        std::vector<float> out(out_ref.size());
        kda_recurrent_prefill(q.data(), k.data(), v.data(), g.data(),
                              beta.data(), S.data(), out.data(), T, H, K, V);

        size_t bad_s = 0, bad_o = 0;
        for (size_t i = 0; i < S.size(); i++)
            if (!close(S[i], S1_ref[i])) bad_s++;
        for (size_t i = 0; i < out.size(); i++)
            if (!close(out[i], out_ref[i])) bad_o++;
        printf("case %u (H=%u K=%u V=%u T=%u): state %zu/%zu bad, out %zu/%zu bad\n",
               c, H, K, V, T, bad_s, S.size(), bad_o, out.size());
        if (bad_s || bad_o) failures++;
    }
}

static void test_norm_cases(std::ifstream& f, uint32_t n_cases) {
    for (uint32_t c = 0; c < n_cases; c++) {
        uint32_t rows = read_u32(f), dim = read_u32(f);
        auto x = read_f32(f, size_t(rows) * dim);
        auto xn_ref = read_f32(f, size_t(rows) * dim);
        std::vector<float> xn = x;
        l2_normalize(xn.data(), rows, dim);
        size_t bad = 0;
        for (size_t i = 0; i < xn.size(); i++)
            if (!close(xn[i], xn_ref[i])) bad++;
        printf("norm case %u (rows=%u dim=%u): %zu/%zu bad\n", c, rows, dim,
               bad, xn.size());
        if (bad) failures++;
    }
}

int main() {
    std::ifstream f("tests/kda_ref.bin", std::ios::binary);
    if (!f) {
        printf("SKIP: tests/kda_ref.bin missing (run scripts/dump_kda_ref.py)\n");
        return 0;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    uint32_t n_cases = read_u32(f);
    test_kda_cases(f, n_cases);
    uint32_t n_norm = read_u32(f);
    test_norm_cases(f, n_norm);
    if (failures == 0) printf("kda test: OK\n");
    else printf("kda test: %d FAILURES\n", failures);
    return failures ? 1 : 0;
}
