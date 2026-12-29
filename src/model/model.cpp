#include "model/model.hpp"

#include "core/common.hpp"
#include "ops/cpu/attn.hpp"
#include "ops/cpu/basic.hpp"
#include "ops/cpu/conv.hpp"
#include "ops/cpu/hc.hpp"
#include "ops/cpu/indexer.hpp"
#include "ops/cpu/kda.hpp"
#include "ops/cpu/moe.hpp"
#include "ops/cpu/ple.hpp"
#include "ops/cpu/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace f8 {

namespace {

QTensor bind_tensor(const GgufFile& g, const std::string& name, bool required = true) {
    const TensorInfo* t = g.find_tensor(name);
    if (!t) {
        F8_CHECK(!required, "missing required GGUF tensor: " + name);
        return {};
    }
    QTensor qt;
    qt.data = g.tensor_data(*t);
    qt.type = t->type;
    qt.size = t->size;
    qt.dims = t->dims;
    return qt;
}

std::vector<float> load_f32_vec(const GgufFile& g, const std::string& name, bool required = true) {
    const TensorInfo* t = g.find_tensor(name);
    if (!t) {
        F8_CHECK(!required, "missing required GGUF tensor: " + name);
        return {};
    }
    uint64_t n = 1;
    for (auto d : t->dims) n *= d;
    std::vector<float> out(static_cast<size_t>(n));
    dequant_row(t->type, g.tensor_data(*t), out.data(), uint32_t(n));
    return out;
}

// GGML conv1d weights have dims [kernel, channels] -> memory [channels][kernel].
// Transpose to [kernel][channels] for causal_conv1d_update / ple_mix_step.
std::vector<float> load_conv1d_transposed(const GgufFile& g, const std::string& name,
                                          uint32_t kernel, uint32_t channels) {
    auto raw = load_f32_vec(g, name, true);
    F8_CHECK(raw.size() == size_t(kernel) * channels, "conv1d shape mismatch for " + name);
    std::vector<float> tr(raw.size());
    for (uint32_t c = 0; c < channels; c++) {
        for (uint32_t k = 0; k < kernel; k++) {
            tr[size_t(k) * channels + c] = raw[size_t(c) * kernel + k];
        }
    }
    return tr;
}

Qwen4HcWeights load_hc(const GgufFile& g, const std::string& prefix, bool has_inject) {
    Qwen4HcWeights hc;
    hc.norm_w = load_f32_vec(g, prefix + "_norm.weight", true);
    hc.up = bind_tensor(g, prefix + "_up.weight", true);
    if (has_inject) {
        hc.down_inject = bind_tensor(g, prefix + "_down_inject.weight", false);
        if (!hc.down_inject.valid()) {
            hc.down = bind_tensor(g, prefix + "_down.weight", true);
            hc.inject = bind_tensor(g, prefix + "_inject.weight", true);
        }
    } else {
        hc.down = bind_tensor(g, prefix + "_down.weight", true);
    }
    return hc;
}

void hc_mix_q(const Qwen4HcWeights& w, const ModelConfig& cfg,
              const float* streams, float* mixed, float* inject,
              float* xn, float* lo, float* gate, ThreadPool* pool) {
    const uint32_t hc = cfg.hc.count;
    const uint32_t hidden = cfg.hidden;
    const uint32_t hc_dim = cfg.hc_dim();
    const uint32_t lr = cfg.hc.low_rank;
    const float inv_hc = 1.0f / float(hc);

    for (uint32_t s = 0; s < hc; s++) {
        rmsnorm(streams + size_t(s) * hidden, w.norm_w.data() + size_t(s) * hidden,
                xn + size_t(s) * hidden, hidden, cfg.rms_eps);
    }

    if (w.down_inject.valid()) {
        gemv_q(w.down_inject.type, w.down_inject.data, xn, lo, lr + hc, hc_dim, pool);
        for (uint32_t i = 0; i < lr + hc; i++) lo[i] *= inv_hc;
        if (inject) {
            for (uint32_t s = 0; s < hc; s++) inject[s] = lo[lr + s];
        }
    } else {
        gemv_q(w.down.type, w.down.data, xn, lo, lr, hc_dim, pool);
        for (uint32_t i = 0; i < lr; i++) lo[i] *= inv_hc;
        if (w.inject.valid() && inject) {
            gemv_q(w.inject.type, w.inject.data, xn, inject, hc, hc_dim, pool);
            for (uint32_t s = 0; s < hc; s++) inject[s] *= inv_hc;
        }
    }

    for (uint32_t i = 0; i < lr; i++) lo[i] = silu(lo[i]);
    gemv_q(w.up.type, w.up.data, lo, gate, hc_dim, lr, pool);

    for (uint32_t i = 0; i < hidden; i++) mixed[i] = xn[i] * sigmoid(gate[i]);
    for (uint32_t s = 1; s < hc; s++) {
        const float* xns = xn + size_t(s) * hidden;
        const float* gs = gate + size_t(s) * hidden;
        for (uint32_t i = 0; i < hidden; i++) mixed[i] += xns[i] * sigmoid(gs[i]);
    }
    for (uint32_t i = 0; i < hidden; i++) mixed[i] *= inv_hc;
}

}  // namespace

Qwen4Model Qwen4Model::load(const std::string& gguf_path, bool load_tokenizer,
                            const std::string& ple_path) {
    Qwen4Model m;
    m.gguf = std::make_unique<GgufFile>(gguf_path, ple_path);
    const GgufFile& g = *m.gguf;
    m.cfg = load_config(g);
    if (load_tokenizer) {
        m.tokenizer = Tokenizer::from_gguf(g);
    }

    m.token_embd = bind_tensor(g, "token_embd.weight", true);
    m.output_weight = bind_tensor(g, "output.weight", true);
    m.output_hc = load_hc(g, "output_hc", false);
    if (m.cfg.ple.present) {
        m.per_layer_token_embd = bind_tensor(g, "per_layer_token_embd.weight", true);
    }

    const uint32_t n_all = m.cfg.n_layers_all();
    m.blocks.resize(n_all);
    for (uint32_t il = 0; il < n_all; il++) {
        auto& b = m.blocks[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        b.is_linear = m.cfg.is_recurrent(il);
        b.has_ple = m.cfg.ple.present && (il == m.cfg.ple.layer);
        b.is_mtp = (il >= m.cfg.n_layers);

        b.hc_attn = load_hc(g, p + "hc_attn", true);
        b.hc_ffn = load_hc(g, p + "hc_ffn", true);

        if (b.is_linear) {
            b.attn_qkv_gate = bind_tensor(g, p + "attn_qkv_gate.weight", true);
            b.ssm_conv1d = load_conv1d_transposed(g, p + "ssm_conv1d.weight",
                                                  m.cfg.linear.conv_kernel, m.cfg.conv_dim());
            b.ssm_dt_bias = load_f32_vec(g, p + "ssm_dt.bias", true);
            b.ssm_a = load_f32_vec(g, p + "ssm_a", true);
            b.ssm_beta_alpha = bind_tensor(g, p + "ssm_beta_alpha.weight", true);
            b.ssm_norm = load_f32_vec(g, p + "ssm_norm.weight", true);
            b.ssm_out = bind_tensor(g, p + "ssm_out.weight", true);
        } else {
            b.attn_q = bind_tensor(g, p + "attn_q.weight", true);
            b.attn_k = bind_tensor(g, p + "attn_k.weight", true);
            b.attn_v = bind_tensor(g, p + "attn_v.weight", true);
            b.attn_output = bind_tensor(g, p + "attn_output.weight", true);
            b.attn_q_norm = load_f32_vec(g, p + "attn_q_norm.weight", true);
            b.attn_k_norm = load_f32_vec(g, p + "attn_k_norm.weight", true);
            b.idx_q_proj = bind_tensor(g, p + "indexer.q_proj.weight", false);
            b.idx_k_proj = bind_tensor(g, p + "indexer.k_proj.weight", false);
            b.idx_q_norm = load_f32_vec(g, p + "indexer.q_norm.weight", false);
            b.idx_k_norm = load_f32_vec(g, p + "indexer.k_norm.weight", false);
        }

        if (b.has_ple) {
            b.ple_key = bind_tensor(g, p + "ple_key.weight", true);
            b.ple_value = bind_tensor(g, p + "ple_value.weight", true);
            b.ple_norm_key = load_f32_vec(g, p + "ple_norm_key.weight", true);
            b.ple_norm_query = load_f32_vec(g, p + "ple_norm_query.weight", true);
            b.ple_norm_conv = load_f32_vec(g, p + "ple_norm_conv.weight", true);
            b.ple_conv1d = load_conv1d_transposed(g, p + "ple_conv1d.weight",
                                                  m.cfg.ple.conv_kernel, m.cfg.hc_dim());
        }

        b.ffn_gate_inp = bind_tensor(g, p + "ffn_gate_inp.weight", true);
        b.ffn_gate_exps = bind_tensor(g, p + "ffn_gate_exps.weight", true);
        b.ffn_up_exps = bind_tensor(g, p + "ffn_up_exps.weight", true);
        b.ffn_down_exps = bind_tensor(g, p + "ffn_down_exps.weight", true);
        b.ffn_gate_inp_shexp = load_f32_vec(g, p + "ffn_gate_inp_shexp.weight", true);
        b.ffn_gate_shexp = bind_tensor(g, p + "ffn_gate_shexp.weight", true);
        b.ffn_up_shexp = bind_tensor(g, p + "ffn_up_shexp.weight", true);
        b.ffn_down_shexp = bind_tensor(g, p + "ffn_down_shexp.weight", true);

        if (b.is_mtp) {
            b.nextn_eh_proj = bind_tensor(g, p + "nextn.eh_proj.weight", true);
            b.nextn_enorm = load_f32_vec(g, p + "nextn.enorm.weight", true);
            b.nextn_hnorm = load_f32_vec(g, p + "nextn.hnorm.weight", true);
            b.nextn_hc_head = load_hc(g, p + "nextn.hc_head", false);
        }
    }
    return m;
}

void Qwen4CpuState::init(const ModelConfig& cfg, uint32_t max_context) {
    max_ctx = max_context;
    pos = 0;

    const uint32_t n_lin = cfg.n_linear_layers();
    const uint32_t n_sp = cfg.n_sparse_layers() - cfg.n_mtp_layers;

    gdn_conv.assign(n_lin, std::vector<float>(size_t(cfg.linear.conv_kernel - 1) * cfg.conv_dim(), 0.0f));
    gdn_S.assign(n_lin, std::vector<float>(size_t(cfg.linear.n_v_heads) * cfg.linear.head_dim * cfg.linear.head_dim, 0.0f));

    const uint32_t kv_dim = cfg.sparse.n_kv_heads * cfg.sparse.head_dim;
    const uint32_t idx_dim = cfg.sparse.indexer_head_dim;
    const uint32_t pool = cfg.sparse.indexer_compress;

    k_cache.assign(n_sp, std::vector<float>(size_t(max_ctx) * kv_dim, 0.0f));
    v_cache.assign(n_sp, std::vector<float>(size_t(max_ctx) * kv_dim, 0.0f));
    idx_raw_k.assign(n_sp, std::vector<float>(size_t(max_ctx) * idx_dim, 0.0f));
    idx_pool_k.assign(n_sp, std::vector<float>(size_t(max_ctx / pool + 1) * idx_dim, 0.0f));
    idx_n_tokens.assign(n_sp, 0u);

    if (cfg.ple.present) {
        const uint32_t hist = (cfg.ple.conv_kernel - 1) * cfg.ple.ngram_size;
        ple_conv.assign(size_t(hist) * cfg.hc_dim(), 0.0f);
    }
    for (int i = 0; i < 4; i++) ple_prev[i] = -1;
    last_res_hc.assign(cfg.hc_dim(), 0.0f);
}

void Qwen4CpuState::reset() {
    pos = 0;
    for (auto& v : gdn_conv) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : gdn_S) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : k_cache) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : v_cache) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : idx_raw_k) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : idx_pool_k) std::fill(v.begin(), v.end(), 0.0f);
    std::fill(idx_n_tokens.begin(), idx_n_tokens.end(), 0u);
    std::fill(ple_conv.begin(), ple_conv.end(), 0.0f);
    for (int i = 0; i < 4; i++) ple_prev[i] = -1;
}

void qwen4_cpu_forward_token(const Qwen4Model& m, Qwen4CpuState& st,
                             int32_t token_id, float* logits_out,
                             ThreadPool* pool) {
    const ModelConfig& cfg = m.cfg;
    F8_CHECK(st.pos < st.max_ctx, "sequence exceeded max_ctx");
    F8_CHECK(token_id >= 0 && uint32_t(token_id) < cfg.vocab, "token_id out of vocab range");

    const uint32_t hidden = cfg.hidden;
    const uint32_t hc = cfg.hc.count;
    const uint32_t hc_dim = cfg.hc_dim();
    const uint32_t lr = cfg.hc.low_rank;
    const uint32_t key_dim = cfg.key_dim();
    const uint32_t value_dim = cfg.value_dim();
    const uint32_t conv_dim = cfg.conv_dim();
    const uint32_t H_v = cfg.linear.n_v_heads;
    const uint32_t H_k = cfg.linear.n_k_heads;
    const uint32_t K_lin = cfg.linear.head_dim;
    const uint32_t H_q = cfg.sparse.n_heads;
    const uint32_t H_kv = cfg.sparse.n_kv_heads;
    const uint32_t D_sp = cfg.sparse.head_dim;
    const uint32_t kv_dim = H_kv * D_sp;

    // Scratch buffers
    std::vector<float> emb(hidden);
    std::vector<float> res_hc(hc_dim);
    std::vector<float> cur(hidden), sub_out(hidden);
    std::vector<float> hc_xn(hc_dim), hc_lo(lr + hc), hc_gate(hc_dim), inject(hc);

    // GDN scratch
    std::vector<float> gdn_proj(conv_dim + value_dim), gdn_qkv(conv_dim),
        gdn_qx(H_v * K_lin), gdn_kx(H_v * K_lin), gdn_g(H_v * K_lin),
        gdn_beta(H_v), gdn_ba(2 * H_v), gdn_att(value_dim);

    // Sparse attn scratch
    std::vector<float> sp_qg(H_q * 2 * D_sp), sp_q(H_q * D_sp), sp_gate(H_q * D_sp),
        sp_k(kv_dim), sp_v(kv_dim), sp_att(H_q * D_sp);
    std::vector<float> sp_scores(cfg.sparse.indexer_top_k + cfg.sparse.indexer_compress + 8);
    std::vector<int32_t> sp_sel(cfg.sparse.indexer_top_k + cfg.sparse.indexer_compress + 8);

    // MoE scratch
    std::vector<float> router_logits(cfg.moe.n_experts);
    std::vector<float> moe_act(cfg.moe.n_active * cfg.moe.expert_ff);
    std::vector<float> sh_g(cfg.moe.shared_ff), sh_u(cfg.moe.shared_ff), sh_out(hidden);

    // 1. Token embedding -> replicate into 4 HC streams.
    const size_t emb_row_bytes = row_nbytes(m.token_embd.type, hidden);
    dequant_row(m.token_embd.type,
                static_cast<const uint8_t*>(m.token_embd.data) + size_t(token_id) * emb_row_bytes,
                emb.data(), hidden);
    for (uint32_t s = 0; s < hc; s++) {
        std::memcpy(res_hc.data() + size_t(s) * hidden, emb.data(), hidden * sizeof(float));
    }

    // Precompute PLE embedding (gather 16 rows lazily from per_layer_token_embd).
    std::vector<float> ple_emb;
    if (cfg.ple.present) {
        const uint32_t n_heads = cfg.ple.n_heads();
        const uint32_t hd = cfg.ple.head_dim;
        std::vector<int64_t> rows(n_heads);
        ple_hash_rows(cfg.ple, token_id, st.ple_prev, rows.data());
        ple_emb.resize(size_t(n_heads) * hd);
        const size_t ple_row_bytes = row_nbytes(m.per_layer_token_embd.type, hd);
        const auto* ple_base = static_cast<const uint8_t*>(m.per_layer_token_embd.data);
        for (uint32_t h = 0; h < n_heads; h++) {
            dequant_row(m.per_layer_token_embd.type,
                        ple_base + size_t(rows[h]) * ple_row_bytes,
                        ple_emb.data() + size_t(h) * hd, hd);
        }
    }

    uint32_t lin_i = 0;
    uint32_t sp_i = 0;

    // 2. Trunk blocks 0..n_layers-1
    for (uint32_t il = 0; il < cfg.n_layers; il++) {
        const auto& b = m.blocks[il];

        // PLE mixing before attention mixer at block 1
        if (b.has_ple) {
            std::vector<float> pk(hc_dim), pq(hc_dim), pv(hidden),
                pg(hc_dim), pn(hc_dim), pco(hc_dim);
            gemv_q(b.ple_key.type, b.ple_key.data, ple_emb.data(), pk.data(), hc_dim, hidden, pool);
            gemv_q(b.ple_value.type, b.ple_value.data, ple_emb.data(), pv.data(), hidden, hidden, pool);

            for (uint32_t s = 0; s < hc; s++) {
                const size_t off = size_t(s) * hidden;
                rmsnorm(pk.data() + off, b.ple_norm_key.data() + off, pk.data() + off, hidden, cfg.rms_eps);
                rmsnorm(res_hc.data() + off, b.ple_norm_query.data() + off, pq.data() + off, hidden, cfg.rms_eps);
            }
            const float inv_sqrt = 1.0f / std::sqrt(float(hidden));
            for (uint32_t s = 0; s < hc; s++) {
                const size_t off = size_t(s) * hidden;
                const float dot = dot_f32(pk.data() + off, pq.data() + off, hidden) * inv_sqrt;
                const float sgn = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);
                const float g = sigmoid(sgn * std::sqrt(std::max(std::fabs(dot), 1e-6f)));
                for (uint32_t i = 0; i < hidden; i++) pg[off + i] = pv[i] * g;
                rmsnorm(pg.data() + off, b.ple_norm_conv.data() + off, pn.data() + off, hidden, cfg.rms_eps);
            }

            const uint32_t kern = cfg.ple.conv_kernel;
            const uint32_t dil = cfg.ple.ngram_size;
            const uint32_t hist = (kern - 1) * dil;
            for (uint32_t c = 0; c < hc_dim; c++) {
                float acc = 0.0f;
                for (uint32_t k = 0; k + 1 < kern; k++) {
                    acc += b.ple_conv1d[size_t(k) * hc_dim + c] * st.ple_conv[size_t(k * dil) * hc_dim + c];
                }
                acc += b.ple_conv1d[size_t(kern - 1) * hc_dim + c] * pn[c];
                pco[c] = silu(acc);
            }
            if (hist > 1) {
                std::memmove(st.ple_conv.data(), st.ple_conv.data() + hc_dim,
                             size_t(hist - 1) * hc_dim * sizeof(float));
            }
            std::memcpy(st.ple_conv.data() + size_t(hist - 1) * hc_dim, pn.data(), hc_dim * sizeof(float));
            for (uint32_t c = 0; c < hc_dim; c++) res_hc[c] += pg[c] + pco[c];
        }

        // Attention HC mix
        hc_mix_q(b.hc_attn, cfg, res_hc.data(), cur.data(), inject.data(),
                 hc_xn.data(), hc_lo.data(), hc_gate.data(), pool);

        if (b.is_linear) {
            // Gated DeltaNet step
            gemv_q(b.attn_qkv_gate.type, b.attn_qkv_gate.data, cur.data(),
                   gdn_proj.data(), conv_dim + value_dim, hidden, pool);
            const float* z = gdn_proj.data() + conv_dim;

            causal_conv1d_update(gdn_proj.data(), b.ssm_conv1d.data(), nullptr,
                                 st.gdn_conv[lin_i].data(), gdn_qkv.data(),
                                 conv_dim, cfg.linear.conv_kernel);
            for (uint32_t i = 0; i < conv_dim; i++) gdn_qkv[i] = silu(gdn_qkv[i]);

            gemv_q(b.ssm_beta_alpha.type, b.ssm_beta_alpha.data, cur.data(),
                   gdn_ba.data(), 2 * H_v, hidden, nullptr);
            for (uint32_t h = 0; h < H_v; h++) {
                gdn_beta[h] = sigmoid(gdn_ba[h]);
                const float g = b.ssm_a[h] * softplus(gdn_ba[H_v + h] + b.ssm_dt_bias[h]);
                for (uint32_t d = 0; d < K_lin; d++) gdn_g[h * K_lin + d] = g;
            }

            for (uint32_t kh = 0; kh < H_k; kh++) {
                l2_normalize(gdn_qkv.data() + kh * K_lin, 1, K_lin, cfg.rms_eps);
                l2_normalize(gdn_qkv.data() + key_dim + kh * K_lin, 1, K_lin, cfg.rms_eps);
            }
            const float q_scale = 1.0f / std::sqrt(float(K_lin));
            for (uint32_t h = 0; h < H_v; h++) {
                const uint32_t kh = h % H_k;
                for (uint32_t d = 0; d < K_lin; d++) {
                    gdn_qx[h * K_lin + d] = gdn_qkv[kh * K_lin + d] * q_scale;
                    gdn_kx[h * K_lin + d] = gdn_qkv[key_dim + kh * K_lin + d];
                }
            }

            kda_recurrent_step(gdn_qx.data(), gdn_kx.data(), gdn_qkv.data() + 2 * key_dim,
                               gdn_g.data(), gdn_beta.data(), st.gdn_S[lin_i].data(),
                               gdn_att.data(), H_v, K_lin, K_lin);

            for (uint32_t h = 0; h < H_v; h++) {
                float* att = gdn_att.data() + h * K_lin;
                rmsnorm(att, b.ssm_norm.data(), att, K_lin, cfg.rms_eps);
                for (uint32_t d = 0; d < K_lin; d++) att[d] *= sigmoid(z[h * K_lin + d]);
            }

            gemv_q(b.ssm_out.type, b.ssm_out.data, gdn_att.data(), sub_out.data(),
                   hidden, value_dim, pool);
            lin_i++;
        } else {
            // QSA Indexer + Gated GQA
            const uint32_t idx_dim = cfg.sparse.indexer_head_dim;
            const uint32_t idx_h = cfg.sparse.indexer_heads;
            const uint32_t pool_sz = cfg.sparse.indexer_compress;
            const uint32_t max_pools = cfg.sparse.indexer_top_k / pool_sz;

            uint32_t n_sel = 0;
            if (b.idx_k_proj.valid()) {
                gemv_q(b.idx_k_proj.type, b.idx_k_proj.data, cur.data(),
                       st.idx_raw_k[sp_i].data() + size_t(st.pos) * idx_dim, idx_dim, hidden, nullptr);
                st.idx_n_tokens[sp_i] = st.pos + 1;
                if (st.idx_n_tokens[sp_i] % pool_sz == 0) {
                    const uint32_t bi = (st.idx_n_tokens[sp_i] / pool_sz) - 1;
                    float* dst = st.idx_pool_k[sp_i].data() + size_t(bi) * idx_dim;
                    std::fill(dst, dst + idx_dim, 0.0f);
                    const float inv = 1.0f / float(pool_sz);
                    for (uint32_t mi = 0; mi < pool_sz; mi++) {
                        const float* rk = st.idx_raw_k[sp_i].data() + size_t(bi * pool_sz + mi) * idx_dim;
                        for (uint32_t d = 0; d < idx_dim; d++) dst[d] += rk[d] * inv;
                    }
                    rmsnorm(dst, b.idx_k_norm.data(), dst, idx_dim, cfg.rms_eps);
                    apply_partial_rope(dst, 1, idx_dim, cfg.sparse.rotary_dim,
                                       cfg.sparse.rope_theta, int32_t(st.pos) - int32_t(pool_sz) + 1);
                }

                const uint32_t n_pools = st.idx_n_tokens[sp_i] / pool_sz;
                if (n_pools <= max_pools) {
                    n_sel = st.idx_n_tokens[sp_i];
                    for (uint32_t j = 0; j < n_sel; j++) sp_sel[j] = int32_t(j);
                } else {
                    std::vector<float> iq(idx_h * idx_dim);
                    gemv_q(b.idx_q_proj.type, b.idx_q_proj.data, cur.data(),
                           iq.data(), idx_h * idx_dim, hidden, nullptr);
                    for (uint32_t h = 0; h < idx_h; h++) {
                        rmsnorm(iq.data() + h * idx_dim, b.idx_q_norm.data(),
                                iq.data() + h * idx_dim, idx_dim, cfg.rms_eps);
                    }
                    apply_partial_rope(iq.data(), idx_h, idx_dim, cfg.sparse.rotary_dim,
                                       cfg.sparse.rope_theta, int32_t(st.pos));
                    const float inv_s = 1.0f / std::sqrt(float(idx_dim));
                    std::vector<float> bsc(n_pools, 0.0f);
                    for (uint32_t bi = 0; bi < n_pools; bi++) {
                        const float* kb = st.idx_pool_k[sp_i].data() + size_t(bi) * idx_dim;
                        float acc = 0.0f;
                        for (uint32_t h = 0; h < idx_h; h++) {
                            float d = dot_f32(iq.data() + h * idx_dim, kb, idx_dim);
                            if (d > 0.0f) acc += d;
                        }
                        bsc[bi] = acc * inv_s;
                    }
                    std::vector<uint32_t> ord(n_pools);
                    for (uint32_t bi = 0; bi < n_pools; bi++) ord[bi] = bi;
                    std::partial_sort(ord.begin(), ord.begin() + max_pools, ord.end(),
                                      [&](uint32_t a, uint32_t c) {
                                          return bsc[a] != bsc[c] ? bsc[a] > bsc[c] : a < c;
                                      });
                    std::sort(ord.begin(), ord.begin() + max_pools);
                    for (uint32_t i = 0; i < max_pools; i++) {
                        for (uint32_t mi = 0; mi < pool_sz; mi++)
                            sp_sel[n_sel++] = int32_t(ord[i] * pool_sz + mi);
                    }
                    for (uint32_t t = n_pools * pool_sz; t < st.idx_n_tokens[sp_i]; t++)
                        sp_sel[n_sel++] = int32_t(t);
                }
            } else {
                n_sel = st.pos + 1;
                for (uint32_t j = 0; j < n_sel; j++) sp_sel[j] = int32_t(j);
            }

            gemv_q(b.attn_q.type, b.attn_q.data, cur.data(), sp_qg.data(), H_q * 2 * D_sp, hidden, pool);
            gemv_q(b.attn_k.type, b.attn_k.data, cur.data(), sp_k.data(), kv_dim, hidden, nullptr);
            gemv_q(b.attn_v.type, b.attn_v.data, cur.data(), sp_v.data(), kv_dim, hidden, nullptr);

            for (uint32_t h = 0; h < H_q; h++) {
                const float* src = sp_qg.data() + size_t(h) * 2 * D_sp;
                std::memcpy(sp_q.data() + size_t(h) * D_sp, src, D_sp * sizeof(float));
                std::memcpy(sp_gate.data() + size_t(h) * D_sp, src + D_sp, D_sp * sizeof(float));
                rmsnorm(sp_q.data() + size_t(h) * D_sp, b.attn_q_norm.data(),
                        sp_q.data() + size_t(h) * D_sp, D_sp, cfg.rms_eps);
            }
            for (uint32_t kh = 0; kh < H_kv; kh++) {
                rmsnorm(sp_k.data() + size_t(kh) * D_sp, b.attn_k_norm.data(),
                        sp_k.data() + size_t(kh) * D_sp, D_sp, cfg.rms_eps);
            }
            apply_partial_rope(sp_q.data(), H_q, D_sp, cfg.sparse.rotary_dim,
                               cfg.sparse.rope_theta, int32_t(st.pos));
            apply_partial_rope(sp_k.data(), H_kv, D_sp, cfg.sparse.rotary_dim,
                               cfg.sparse.rope_theta, int32_t(st.pos));

            float* kc = st.k_cache[sp_i].data();
            float* vc = st.v_cache[sp_i].data();
            std::memcpy(kc + size_t(st.pos) * kv_dim, sp_k.data(), kv_dim * sizeof(float));
            std::memcpy(vc + size_t(st.pos) * kv_dim, sp_v.data(), kv_dim * sizeof(float));

            const uint32_t gqa = H_q / H_kv;
            const float scale = 1.0f / std::sqrt(float(D_sp));
            for (uint32_t h = 0; h < H_q; h++) {
                const uint32_t kh = h / gqa;
                const float* qh = sp_q.data() + size_t(h) * D_sp;
                float mx = -1e30f;
                for (uint32_t j = 0; j < n_sel; j++) {
                    const float* ks = kc + size_t(sp_sel[j]) * kv_dim + size_t(kh) * D_sp;
                    float sc = dot_f32(qh, ks, D_sp) * scale;
                    sp_scores[j] = sc;
                    if (sc > mx) mx = sc;
                }
                float sum = 0.0f;
                for (uint32_t j = 0; j < n_sel; j++) {
                    sp_scores[j] = std::exp(sp_scores[j] - mx);
                    sum += sp_scores[j];
                }
                const float inv = 1.0f / sum;
                float* ah = sp_att.data() + size_t(h) * D_sp;
                std::fill(ah, ah + D_sp, 0.0f);
                for (uint32_t j = 0; j < n_sel; j++) {
                    const float p = sp_scores[j] * inv;
                    const float* vs = vc + size_t(sp_sel[j]) * kv_dim + size_t(kh) * D_sp;
                    for (uint32_t d = 0; d < D_sp; d++) ah[d] += p * vs[d];
                }
                const float* gh = sp_gate.data() + size_t(h) * D_sp;
                for (uint32_t d = 0; d < D_sp; d++) ah[d] *= sigmoid(gh[d]);
            }
            gemv_q(b.attn_output.type, b.attn_output.data, sp_att.data(), sub_out.data(),
                   hidden, H_q * D_sp, pool);
            sp_i++;
        }

        // Attention HC combine
        hc_combine(res_hc.data(), sub_out.data(), inject.data(), hc, hidden, res_hc.data());

        // FFN HC mix
        hc_mix_q(b.hc_ffn, cfg, res_hc.data(), cur.data(), inject.data(),
                 hc_xn.data(), hc_lo.data(), hc_gate.data(), pool);

        // MoE routing (softmax top-8, norm_topk_prob)
        gemv_q(b.ffn_gate_inp.type, b.ffn_gate_inp.data, cur.data(),
               router_logits.data(), cfg.moe.n_experts, hidden, nullptr);
        float rmax = router_logits[0];
        for (uint32_t e = 1; e < cfg.moe.n_experts; e++) rmax = std::max(rmax, router_logits[e]);
        float rsum = 0.0f;
        for (uint32_t e = 0; e < cfg.moe.n_experts; e++) {
            router_logits[e] = std::exp(router_logits[e] - rmax);
            rsum += router_logits[e];
        }
        const float rinv = 1.0f / rsum;

        uint32_t top_idx[kMaxActiveExperts];
        float top_w[kMaxActiveExperts];
        std::vector<uint32_t> ord(cfg.moe.n_experts);
        for (uint32_t e = 0; e < cfg.moe.n_experts; e++) ord[e] = e;
        const uint32_t k = cfg.moe.n_active;
        std::partial_sort(ord.begin(), ord.begin() + k, ord.end(), [&](uint32_t a, uint32_t c) {
            return router_logits[a] != router_logits[c] ? router_logits[a] > router_logits[c] : a < c;
        });
        float wsum = 0.0f;
        for (uint32_t i = 0; i < k; i++) {
            top_idx[i] = ord[i];
            top_w[i] = router_logits[ord[i]] * rinv;
            wsum += top_w[i];
        }
        if (cfg.moe.norm_topk) {
            const float inv = 1.0f / std::max(wsum, 1e-20f);
            for (uint32_t i = 0; i < k; i++) top_w[i] *= inv;
        }

        // Routed experts (fused across ThreadPool)
        moe_cpu_experts_fused(top_idx, top_w, k,
                              b.ffn_gate_exps.data, b.ffn_gate_exps.type,
                              b.ffn_up_exps.data, b.ffn_up_exps.type,
                              b.ffn_down_exps.data, b.ffn_down_exps.type,
                              cur.data(), sub_out.data(), hidden, cfg.moe.expert_ff,
                              moe_act.data(), pool, false);

        // Shared expert + sigmoid gate
        const float sh_gate = sigmoid(dot_f32(b.ffn_gate_inp_shexp.data(), cur.data(), hidden));
        gemv_q(b.ffn_gate_shexp.type, b.ffn_gate_shexp.data, cur.data(),
               sh_g.data(), cfg.moe.shared_ff, hidden, pool);
        gemv_q(b.ffn_up_shexp.type, b.ffn_up_shexp.data, cur.data(),
               sh_u.data(), cfg.moe.shared_ff, hidden, pool);
        for (uint32_t d = 0; d < cfg.moe.shared_ff; d++) sh_g[d] = silu(sh_g[d]) * sh_u[d];
        gemv_q(b.ffn_down_shexp.type, b.ffn_down_shexp.data, sh_g.data(),
               sh_out.data(), hidden, cfg.moe.shared_ff, pool);
        for (uint32_t i = 0; i < hidden; i++) sub_out[i] += sh_gate * sh_out[i];

        // FFN HC combine
        hc_combine(res_hc.data(), sub_out.data(), inject.data(), hc, hidden, res_hc.data());
        if (std::getenv("F8_TRACE")) {
            float nr = std::sqrt(dot_f32(res_hc.data(), res_hc.data(), hc_dim));
            float na = std::sqrt(dot_f32(sub_out.data(), sub_out.data(), hidden));
            fprintf(stderr, "  blk.%2u (%s%s): ||ffn||=%8.3f ||res_hc||=%8.3f top0=%u(%.3f) sh_g=%.3f inj=[%.2f,%.2f,%.2f,%.2f]\n",
                    il, b.is_linear ? "GDN" : "QSA", b.has_ple ? "+PLE" : "",
                    na, nr, top_idx[0], top_w[0], sh_gate, inject[0], inject[1], inject[2], inject[3]);
        }
    }

    st.last_res_hc = res_hc;
    st.pos++;

    if (!logits_out) return;

    // 3. Output HC mixer + LM head
    hc_mix_q(m.output_hc, cfg, res_hc.data(), cur.data(), nullptr,
             hc_xn.data(), hc_lo.data(), hc_gate.data(), pool);
    gemv_q(m.output_weight.type, m.output_weight.data, cur.data(),
           logits_out, cfg.vocab, hidden, pool);
}

}  // namespace f8
