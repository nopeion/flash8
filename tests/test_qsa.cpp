// Qwen4 QSA (gated sparse GQA + K-pool indexer) & PLE reference tests.
#include "ops/cpu/attn.hpp"
#include "ops/cpu/indexer.hpp"
#include "ops/cpu/ple.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

using namespace f8;

static bool close(float a, float b, float rel = 5e-4f, float abs_tol = 2e-5f) {
    float d = std::fabs(a - b);
    return d <= abs_tol || d <= rel * std::fabs(b);
}

static uint32_t ru32(std::ifstream& f) { uint32_t v; f.read(reinterpret_cast<char*>(&v), 4); return v; }
static int32_t ri32(std::ifstream& f) { int32_t v; f.read(reinterpret_cast<char*>(&v), 4); return v; }
static float rf32(std::ifstream& f) { float v; f.read(reinterpret_cast<char*>(&v), 4); return v; }
static double rf64(std::ifstream& f) { double v; f.read(reinterpret_cast<char*>(&v), 8); return v; }
static std::vector<float> rv(std::ifstream& f, size_t n) {
    std::vector<float> v(n);
    f.read(reinterpret_cast<char*>(v.data()), n * 4);
    return v;
}

int main() {
    std::ifstream f("tests/qsa_ref.bin", std::ios::binary);
    if (!f) {
        printf("SKIP: tests/qsa_ref.bin missing\n");
        return 0;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    char magic[4];
    f.read(magic, 4);
    if (memcmp(magic, "QSA4", 4) != 0) {
        printf("FAIL bad magic\n");
        return 1;
    }

    int failures = 0;

    // --- QSA + Indexer ---
    uint32_t hidden = ru32(f), H = ru32(f), HKV = ru32(f), D = ru32(f);
    uint32_t rot_dim = ru32(f), idx_h = ru32(f), idx_d = ru32(f);
    uint32_t pool = ru32(f), topk = ru32(f), T = ru32(f);
    double theta = rf64(f);
    float eps = rf32(f);

    auto wq = rv(f, H * 2 * D * hidden);
    auto wk = rv(f, HKV * D * hidden);
    auto wv = rv(f, HKV * D * hidden);
    auto wo = rv(f, hidden * H * D);
    auto q_norm = rv(f, D);
    auto k_norm = rv(f, D);
    auto iq_proj = rv(f, idx_h * idx_d * hidden);
    auto ik_proj = rv(f, idx_d * hidden);
    auto iq_norm = rv(f, idx_d);
    auto ik_norm = rv(f, idx_d);
    auto xs = rv(f, T * hidden);
    auto ys_ref = rv(f, T * hidden);
    uint32_t last_sel_n = ru32(f);
    std::vector<int32_t> last_sel_ref(last_sel_n);
    for (uint32_t i = 0; i < last_sel_n; i++) last_sel_ref[i] = ri32(f);

    ModelConfig cfg;
    cfg.hidden = hidden;
    cfg.sparse.n_heads = H;
    cfg.sparse.n_kv_heads = HKV;
    cfg.sparse.head_dim = D;
    cfg.sparse.rotary_dim = rot_dim;
    cfg.sparse.rope_theta = theta;
    cfg.sparse.indexer_heads = idx_h;
    cfg.sparse.indexer_head_dim = idx_d;
    cfg.sparse.indexer_compress = pool;
    cfg.sparse.indexer_top_k = topk;

    SparseAttnWeights aw{wq.data(), wk.data(), wv.data(), wo.data(), q_norm.data(), k_norm.data(), eps};
    IndexerWeights iw{iq_proj.data(), ik_proj.data(), iq_norm.data(), ik_norm.data(), eps};

    std::vector<float> k_cache(T * HKV * D, 0.0f), v_cache(T * HKV * D, 0.0f);
    std::vector<float> raw_k(T * idx_d, 0.0f), pooled_k((T / pool + 1) * idx_d, 0.0f);
    IndexerCache icache{raw_k.data(), pooled_k.data(), 0};

    std::vector<float> q_gate(H * 2 * D), q(H * D), gate(H * D), k(HKV * D), v(HKV * D),
        scores(topk + pool + T), att(H * D);
    SparseAttnScratch asc{q_gate.data(), q.data(), gate.data(), k.data(), v.data(), scores.data(), att.data()};

    std::vector<int32_t> sel(topk + pool + T);
    std::vector<float> ys(T * hidden);
    uint32_t n_sel = 0;
    for (uint32_t t = 0; t < T; t++) {
        const float* x = xs.data() + size_t(t) * hidden;
        qsa_indexer_push(iw, cfg, x, int32_t(t), icache);
        qsa_indexer_select(iw, cfg, x, int32_t(t), icache, sel.data(), &n_sel);
        sparse_attn_step(aw, cfg, x, int32_t(t), k_cache.data(), v_cache.data(),
                         t, sel.data(), n_sel, asc, ys.data() + size_t(t) * hidden);
    }

    size_t bad_sel = (n_sel != last_sel_n) ? 1 : 0;
    for (uint32_t i = 0; i < std::min(n_sel, last_sel_n); i++)
        if (sel[i] != last_sel_ref[i]) bad_sel++;
    size_t bad_y = 0;
    for (size_t i = 0; i < ys.size(); i++)
        if (!close(ys[i], ys_ref[i])) bad_y++;
    printf("qsa: sel %zu bad (n=%u ref=%u), y %zu bad / %zu\n",
           bad_sel, n_sel, last_sel_n, bad_y, ys.size());
    if (bad_sel || bad_y) failures++;

    // --- PLE ---
    uint32_t hc = ru32(f), phidden = ru32(f), kern = ru32(f), dil = ru32(f), Tp = ru32(f);
    uint32_t hc_dim = hc * phidden;
    uint32_t hist = (kern - 1) * dil;
    auto ple_key = rv(f, hc_dim * phidden);
    auto ple_val = rv(f, phidden * phidden);
    auto ple_nk = rv(f, hc_dim);
    auto ple_nq = rv(f, hc_dim);
    auto ple_nc = rv(f, hc_dim);
    auto ple_conv = rv(f, kern * hc_dim);
    auto conv_st = rv(f, hist * hc_dim);
    auto embs = rv(f, Tp * phidden);
    auto res_in = rv(f, Tp * hc_dim);
    auto res_ref = rv(f, Tp * hc_dim);

    ModelConfig pcfg;
    pcfg.hidden = phidden;
    pcfg.hc.count = hc;
    pcfg.ple.present = true;
    pcfg.ple.conv_kernel = kern;
    pcfg.ple.ngram_size = dil;

    PleWeights pw{ple_key.data(), ple_val.data(), ple_nk.data(), ple_nq.data(),
                  ple_nc.data(), ple_conv.data(), eps};
    PleState pst{conv_st.data()};
    std::vector<float> s_key(hc_dim), s_qry(hc_dim), s_val(phidden), s_gat(hc_dim),
        s_nrm(hc_dim), s_co(hc_dim), res_out(Tp * hc_dim);
    PleScratch psc{s_key.data(), s_qry.data(), s_val.data(), s_gat.data(), s_nrm.data(), s_co.data()};

    for (uint32_t t = 0; t < Tp; t++) {
        ple_mix_step(pw, pcfg, pst, psc, embs.data() + size_t(t) * phidden,
                     res_in.data() + size_t(t) * hc_dim, res_out.data() + size_t(t) * hc_dim);
    }

    size_t bad_ple = 0;
    for (size_t i = 0; i < res_out.size(); i++)
        if (!close(res_out[i], res_ref[i])) bad_ple++;
    printf("ple: %zu bad / %zu\n", bad_ple, res_out.size());
    if (bad_ple) failures++;

    if (failures == 0) printf("qsa+ple test: OK\n");
    else printf("qsa+ple test: %d FAILURES\n", failures);
    return failures ? 1 : 0;
}
