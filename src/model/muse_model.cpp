#include "model/muse_model.hpp"

#include "core/common.hpp"
#include "ops/cpu/quant.hpp"

#include <limits>
#include <sstream>
#include <variant>

namespace f8 {

namespace {

bool kv_exists(const GgufFile& g, const std::string& key) {
    return g.kvs().find(key) != g.kvs().end();
}

uint32_t tokenizer_vocab_size(const GgufFile& g) {
    auto it = g.kvs().find("tokenizer.ggml.tokens");
    if (it == g.kvs().end()) return 0;
    const auto* toks = std::get_if<std::vector<std::string>>(&it->second.v);
    if (!toks || toks->empty()) return 0;
    F8_CHECK(toks->size() <= (std::numeric_limits<uint32_t>::max)(),
             "tokenizer.ggml.tokens exceeds uint32_t range");
    return uint32_t(toks->size());
}

uint32_t resolve_vocab(const GgufFile& g, const char* weight_name,
                       const std::string& arch_prefix, uint32_t def) {
    if (const TensorInfo* t = g.find_tensor(weight_name)) {
        if (t->dims.size() >= 2 && t->dims[1] > 0) {
            F8_CHECK(t->dims[1] <= (std::numeric_limits<uint32_t>::max)(),
                     std::string(weight_name) + " vocab dimension exceeds uint32_t range");
            return uint32_t(t->dims[1]);
        }
    }
    const uint32_t tok_vocab = tokenizer_vocab_size(g);
    if (tok_vocab > 0) return tok_vocab;
    const uint64_t kv_vocab = kv_u64(g, arch_prefix + "vocab_size", 0);
    if (kv_vocab > 0) {
        F8_CHECK(kv_vocab <= (std::numeric_limits<uint32_t>::max)(),
                 arch_prefix + "vocab_size exceeds uint32_t range");
        return uint32_t(kv_vocab);
    }
    return def;
}

uint64_t checked_elem_count(const TensorInfo& t) {
    uint64_t n = 1;
    for (uint64_t d : t.dims) {
        F8_CHECK(d == 0 || n <= (std::numeric_limits<uint64_t>::max)() / d,
                 "tensor element count overflow: " + t.name);
        n *= d;
    }
    return n;
}

QTensor bind_tensor_2d(const GgufFile& g, const std::string& name,
                       uint64_t expected_in, uint64_t expected_out,
                       bool required = true) {
    const TensorInfo* t = g.find_tensor(name);
    if (!t) {
        F8_CHECK(!required, "missing required GGUF tensor: " + name);
        return {};
    }
    F8_CHECK(t->dims.size() == 2 && t->dims[0] == expected_in && t->dims[1] == expected_out,
             "unexpected 2D tensor shape for " + name);
    QTensor qt;
    qt.data = g.tensor_data(*t);
    qt.type = t->type;
    qt.size = t->size;
    qt.dims = t->dims;
    return qt;
}

std::vector<float> load_f32_vec(const GgufFile& g, const std::string& name,
                                uint64_t expected_n, bool required = true) {
    const TensorInfo* t = g.find_tensor(name);
    if (!t) {
        F8_CHECK(!required, "missing required GGUF tensor: " + name);
        return {};
    }
    const uint64_t n = checked_elem_count(*t);
    F8_CHECK(n == expected_n, "unexpected element count for " + name);
    F8_CHECK(n <= (std::numeric_limits<uint32_t>::max)(),
             "tensor exceeds dequant_row uint32_t limit: " + name);
    std::vector<float> out(static_cast<size_t>(n));
    if (n > 0) {
        dequant_row(t->type, g.tensor_data(*t), out.data(), uint32_t(n));
    }
    return out;
}

}  // namespace

MuseConfig load_muse_config(const GgufFile& g) {
    MuseConfig c;
    const std::string arch = g.arch();
    F8_CHECK(arch.empty() || arch == "muse-glimmer",
             "expected GGUF architecture 'muse-glimmer', got '" + arch + "'");
    c.arch = arch.empty() ? "muse-glimmer" : arch;
    const std::string a = c.arch + ".";

    c.n_layers = uint32_t(kv_u64(g, a + "block_count", c.n_layers));
    c.hidden = uint32_t(kv_u64(g, a + "embedding_length", c.hidden));
    c.ff = uint32_t(kv_u64(g, a + "feed_forward_length", c.ff));
    c.n_heads = uint32_t(kv_u64(g, a + "attention.head_count", c.n_heads));
    c.n_kv_heads = uint32_t(kv_u64(g, a + "attention.head_count_kv", c.n_kv_heads));
    F8_CHECK(c.n_layers > 0, "muse-glimmer.block_count must be positive");
    F8_CHECK(c.hidden > 0, "muse-glimmer.embedding_length must be positive");
    F8_CHECK(c.ff > 0, "muse-glimmer.feed_forward_length must be positive");
    F8_CHECK(c.n_heads > 0, "muse-glimmer.attention.head_count must be positive");
    F8_CHECK(c.n_kv_heads > 0, "muse-glimmer.attention.head_count_kv must be positive");
    F8_CHECK(c.n_heads % c.n_kv_heads == 0,
             "muse-glimmer head_count must be divisible by head_count_kv");

    const uint32_t key_len = uint32_t(kv_u64(g, a + "attention.key_length", 0));
    c.head_dim = key_len > 0 ? key_len : (c.hidden / c.n_heads);
    F8_CHECK(c.head_dim > 0, "muse-glimmer head_dim must be positive");
    const uint32_t val_len = uint32_t(kv_u64(g, a + "attention.value_length", 0));
    F8_CHECK(val_len == 0 || val_len == c.head_dim,
             "muse-glimmer attention.value_length must match key_length");

    c.vocab = resolve_vocab(g, "token_embd.weight", a, c.vocab);
    F8_CHECK(c.vocab > 0, "muse-glimmer vocab size must be positive");

    c.n_ctx = uint32_t(kv_u64(g, a + "context_length", c.n_ctx));
    c.rms_eps = float(kv_f64(g, a + "attention.layer_norm_rms_epsilon", c.rms_eps));
    // Matches llama.cpp muse-glimmer.cpp hardcoded post-norm epsilon.
    c.post_norm_eps = 1e-8f;
    c.logit_scale = float(kv_f64(g, a + "logit_scale", c.logit_scale));
    c.final_logit_softcapping =
        float(kv_f64(g, a + "final_logit_softcapping", c.final_logit_softcapping));
    c.sliding_window = uint32_t(kv_u64(g, a + "attention.sliding_window", c.sliding_window));

    double swa_theta = kv_f64(g, a + "rope.freq_base_swa", 0.0);
    if (swa_theta <= 0.0) {
        swa_theta = kv_f64(g, a + "rope.freq_base", 0.0);
    }
    if (swa_theta > 0.0) {
        c.rope_theta_swa = swa_theta;
    }

    const auto pat = kv_bool_arr(g, a + "attention.sliding_window_pattern");
    c.is_swa.resize(c.n_layers);
    if (pat.empty()) {
        // Default 3:1 interleaved pattern: 39 SWA and 13 global layers for 52 blocks.
        for (uint32_t i = 0; i < c.n_layers; i++) {
            c.is_swa[i] = ((i % 4u) != 3u) ? uint8_t(1) : uint8_t(0);
        }
    } else {
        for (uint32_t i = 0; i < c.n_layers; i++) {
            c.is_swa[i] = pat[i % pat.size()] ? uint8_t(1) : uint8_t(0);
        }
    }

    return c;
}

DFlashConfig load_dflash_config(const GgufFile& g) {
    DFlashConfig c;
    const std::string arch = g.arch();
    F8_CHECK(arch.empty() || arch == "dflash",
             "expected GGUF architecture 'dflash', got '" + arch + "'");
    c.arch = arch.empty() ? "dflash" : arch;
    const std::string a = c.arch + ".";

    c.n_layers = uint32_t(kv_u64(g, a + "block_count", c.n_layers));
    c.hidden = uint32_t(kv_u64(g, a + "embedding_length", c.hidden));
    c.ff = uint32_t(kv_u64(g, a + "feed_forward_length", c.ff));
    c.n_heads = uint32_t(kv_u64(g, a + "attention.head_count", c.n_heads));
    c.n_kv_heads = uint32_t(kv_u64(g, a + "attention.head_count_kv", c.n_kv_heads));
    F8_CHECK(c.n_layers > 0, "dflash.block_count must be positive");
    F8_CHECK(c.hidden > 0, "dflash.embedding_length must be positive");
    F8_CHECK(c.ff > 0, "dflash.feed_forward_length must be positive");
    F8_CHECK(c.n_heads > 0, "dflash.attention.head_count must be positive");
    F8_CHECK(c.n_kv_heads > 0, "dflash.attention.head_count_kv must be positive");
    F8_CHECK(c.n_heads % c.n_kv_heads == 0,
             "dflash head_count must be divisible by head_count_kv");

    const uint32_t key_len = uint32_t(kv_u64(g, a + "attention.key_length", 0));
    c.head_dim = key_len > 0 ? key_len : (c.hidden / c.n_heads);
    F8_CHECK(c.head_dim > 0, "dflash head_dim must be positive");
    const uint32_t val_len = uint32_t(kv_u64(g, a + "attention.value_length", 0));
    F8_CHECK(val_len == 0 || val_len == c.head_dim,
             "dflash attention.value_length must match key_length");

    c.vocab = resolve_vocab(g, "selector_predecessor.weight", a, c.vocab);
    F8_CHECK(c.vocab > 0, "dflash vocab size must be positive");

    c.rms_eps = float(kv_f64(g, a + "attention.layer_norm_rms_epsilon", c.rms_eps));
    c.rope_theta = kv_f64(g, a + "rope.freq_base", c.rope_theta);
    c.sliding_window = uint32_t(kv_u64(g, a + "attention.sliding_window", c.sliding_window));
    c.causal = kv_bool(g, a + "attention.causal", c.causal);

    const auto pat = kv_bool_arr(g, a + "attention.sliding_window_pattern");
    c.is_swa.resize(c.n_layers);
    if (pat.empty()) {
        const uint8_t def_swa = c.sliding_window > 0 ? uint8_t(1) : uint8_t(0);
        for (uint32_t i = 0; i < c.n_layers; i++) {
            c.is_swa[i] = def_swa;
        }
    } else {
        for (uint32_t i = 0; i < c.n_layers; i++) {
            c.is_swa[i] = pat[i % pat.size()] ? uint8_t(1) : uint8_t(0);
        }
    }

    c.block_size = uint32_t(kv_u64(g, a + "block_size", c.block_size));
    c.conv_kernel_size = uint32_t(kv_u64(g, a + "conv_kernel_size", c.conv_kernel_size));
    c.conv_group_size = uint32_t(kv_u64(g, a + "conv_group_size", c.conv_group_size));
    F8_CHECK(c.conv_kernel_size > 0, "dflash.conv_kernel_size must be positive");
    F8_CHECK(c.conv_group_size > 0, "dflash.conv_group_size must be positive");
    F8_CHECK(c.hidden % c.conv_group_size == 0,
             "dflash.embedding_length must be divisible by conv_group_size");

    c.selector_rank = uint32_t(kv_u64(g, a + "selector_rank", c.selector_rank));
    c.selector_top_k = uint32_t(kv_u64(g, a + "selector_top_k", c.selector_top_k));
    F8_CHECK(c.selector_rank > 0, "dflash.selector_rank must be positive");

    const auto raw_layers = kv_i32_arr(g, a + "target_layers");
    c.target_layers.reserve(raw_layers.size());
    for (int32_t idx : raw_layers) {
        F8_CHECK(idx >= 0, "dflash.target_layers contains a negative layer index");
        c.target_layers.push_back(uint32_t(idx));
    }

    if (kv_exists(g, "tokenizer.ggml.mask_token_id")) {
        c.mask_token_id = static_cast<int32_t>(
            static_cast<int64_t>(kv_u64(g, "tokenizer.ggml.mask_token_id", uint64_t(c.mask_token_id))));
    } else if (kv_exists(g, a + "mask_token_id")) {
        c.mask_token_id = static_cast<int32_t>(
            static_cast<int64_t>(kv_u64(g, a + "mask_token_id", uint64_t(c.mask_token_id))));
    }

    c.logit_scale = float(kv_f64(g, a + "logit_scale", c.logit_scale));
    c.final_logit_softcapping =
        float(kv_f64(g, a + "final_logit_softcapping", c.final_logit_softcapping));
    c.softcap_post = kv_bool(g, a + "selector.softcap_after_correction", c.softcap_post);

    return c;
}

std::string describe(const MuseConfig& c) {
    std::ostringstream s;
    s << "arch " << c.arch << ": hidden " << c.hidden << ", ff " << c.ff
      << ", blocks " << c.n_layers << " (" << c.n_swa_layers() << " swa, "
      << c.n_global_layers() << " global), vocab " << c.vocab
      << ", context " << c.n_ctx << "\n";
    s << "  attention: " << c.n_heads << " heads, " << c.n_kv_heads
      << " kv heads, head dim " << c.head_dim
      << ", sliding window " << c.sliding_window
      << ", swa rope theta " << c.rope_theta_swa << "\n";
    s << "  norms/logits: rms eps " << c.rms_eps
      << ", post norm eps " << c.post_norm_eps
      << ", logit scale " << c.logit_scale
      << ", final softcap " << c.final_logit_softcapping << "\n";
    return s.str();
}

std::string describe(const DFlashConfig& c) {
    std::ostringstream s;
    s << "arch " << c.arch << ": hidden " << c.hidden << ", ff " << c.ff
      << ", blocks " << c.n_layers << ", vocab " << c.vocab
      << ", block size " << c.block_size << ", causal " << (c.causal ? "true" : "false") << "\n";
    s << "  attention: " << c.n_heads << " heads, " << c.n_kv_heads
      << " kv heads, head dim " << c.head_dim
      << ", sliding window " << c.sliding_window
      << ", rope theta " << c.rope_theta << "\n";
    s << "  conv: kernel " << c.conv_kernel_size
      << ", group size " << c.conv_group_size
      << ", proj dim " << c.conv_proj_dim() << "\n";
    s << "  selector: rank " << c.selector_rank
      << ", top k " << c.selector_top_k
      << ", mask token " << c.mask_token_id
      << ", softcap post " << (c.softcap_post ? "true" : "false") << "\n";
    s << "  target layers (" << c.target_layers.size() << "): [";
    for (size_t i = 0; i < c.target_layers.size(); i++) {
        if (i > 0) s << ", ";
        s << c.target_layers[i];
    }
    s << "], enc in dim " << c.enc_in_dim() << "\n";
    return s.str();
}

MuseModel MuseModel::load(const std::string& gguf_path, bool load_tokenizer) {
    MuseModel m;
    m.gguf = std::make_unique<GgufFile>(gguf_path);
    const GgufFile& g = *m.gguf;
    m.cfg = load_muse_config(g);
    if (load_tokenizer) {
        m.tokenizer = Tokenizer::from_gguf(g);
    }

    const uint64_t h = m.cfg.hidden;
    const uint64_t ff = m.cfg.ff;
    const uint64_t qd = m.cfg.q_dim();
    const uint64_t kvd = m.cfg.kv_dim();
    const uint64_t hd = m.cfg.head_dim;
    const uint64_t v = m.cfg.vocab;

    m.token_embd = bind_tensor_2d(g, "token_embd.weight", h, v, true);
    m.output_norm = load_f32_vec(g, "output_norm.weight", h, true);
    m.output_weight = bind_tensor_2d(g, "output.weight", h, v, false);
    if (!m.output_weight.valid()) {
        m.output_weight = m.token_embd;
    }

    m.blocks.resize(m.cfg.n_layers);
    for (uint32_t il = 0; il < m.cfg.n_layers; il++) {
        auto& b = m.blocks[il];
        const std::string p = "blk." + std::to_string(il) + ".";

        b.is_swa = m.cfg.is_swa[il] != 0;
        b.attn_norm = load_f32_vec(g, p + "attn_norm.weight", h, true);
        b.attn_post_norm = load_f32_vec(g, p + "post_attention_norm.weight", h, true);
        b.attn_q = bind_tensor_2d(g, p + "attn_q.weight", h, qd, true);
        b.attn_k = bind_tensor_2d(g, p + "attn_k.weight", h, kvd, true);
        b.attn_v = bind_tensor_2d(g, p + "attn_v.weight", h, kvd, true);
        b.attn_gate = bind_tensor_2d(g, p + "attn_gate.weight", h, qd, true);
        b.attn_output = bind_tensor_2d(g, p + "attn_output.weight", qd, h, true);
        b.attn_q_norm = load_f32_vec(g, p + "attn_q_norm.weight", hd, true);
        b.attn_k_norm = load_f32_vec(g, p + "attn_k_norm.weight", hd, true);
        b.ffn_norm = load_f32_vec(g, p + "ffn_norm.weight", h, true);
        b.ffn_post_norm = load_f32_vec(g, p + "post_ffw_norm.weight", h, true);
        b.ffn_gate = bind_tensor_2d(g, p + "ffn_gate.weight", h, ff, true);
        b.ffn_up = bind_tensor_2d(g, p + "ffn_up.weight", h, ff, true);
        b.ffn_down = bind_tensor_2d(g, p + "ffn_down.weight", ff, h, true);
    }

    return m;
}

DFlashModel DFlashModel::load(const std::string& gguf_path) {
    DFlashModel m;
    m.gguf = std::make_unique<GgufFile>(gguf_path);
    const GgufFile& g = *m.gguf;
    m.cfg = load_dflash_config(g);

    F8_CHECK(!m.cfg.target_layers.empty(), "dflash.target_layers must not be empty");
    const uint64_t enc_in_u64 = uint64_t(m.cfg.target_layers.size()) * m.cfg.hidden;
    F8_CHECK(enc_in_u64 <= (std::numeric_limits<uint32_t>::max)(),
             "dflash enc_in_dim exceeds uint32_t range");

    const uint64_t h = m.cfg.hidden;
    const uint64_t ff = m.cfg.ff;
    const uint64_t qd = uint64_t(m.cfg.n_heads) * m.cfg.head_dim;
    const uint64_t kvd = uint64_t(m.cfg.n_kv_heads) * m.cfg.head_dim;
    const uint64_t hd = m.cfg.head_dim;
    const uint64_t v = m.cfg.vocab;
    const uint64_t rank = m.cfg.selector_rank;
    const uint64_t enc_in = enc_in_u64;
    const uint64_t conv_proj_dim = m.cfg.conv_proj_dim();
    const uint64_t conv_base_n = h * m.cfg.conv_kernel_size * 2u;

    m.fc = bind_tensor_2d(g, "fc.weight", enc_in, h, true);
    m.enc_output_norm = load_f32_vec(g, "enc.output_norm.weight", h, true);
    m.output_norm = load_f32_vec(g, "output_norm.weight", h, true);
    m.selector_hidden = bind_tensor_2d(g, "selector_hidden.weight", h, rank, true);
    m.selector_predecessor = bind_tensor_2d(g, "selector_predecessor.weight", rank, v, true);
    m.selector_successor = bind_tensor_2d(g, "selector_successor.weight", rank, v, true);
    m.token_embd = bind_tensor_2d(g, "token_embd.weight", h, v, false);
    m.output_weight = bind_tensor_2d(g, "output.weight", h, v, false);

    m.blocks.resize(m.cfg.n_layers);
    for (uint32_t il = 0; il < m.cfg.n_layers; il++) {
        auto& b = m.blocks[il];
        const std::string p = "blk." + std::to_string(il) + ".";

        b.attn_norm = load_f32_vec(g, p + "attn_norm.weight", h, true);
        b.attn_conv_proj = bind_tensor_2d(g, p + "attn_conv_proj.weight", h, conv_proj_dim, true);
        b.attn_conv_base = load_f32_vec(g, p + "attn_conv_base", conv_base_n, true);
        b.attn_q = bind_tensor_2d(g, p + "attn_q.weight", h, qd, true);
        b.attn_k = bind_tensor_2d(g, p + "attn_k.weight", h, kvd, true);
        b.attn_v = bind_tensor_2d(g, p + "attn_v.weight", h, kvd, true);
        b.attn_output = bind_tensor_2d(g, p + "attn_output.weight", qd, h, true);
        b.attn_q_norm = load_f32_vec(g, p + "attn_q_norm.weight", hd, false);
        b.attn_k_norm = load_f32_vec(g, p + "attn_k_norm.weight", hd, false);
        b.ffn_norm = load_f32_vec(g, p + "ffn_norm.weight", h, true);
        b.ffn_conv_proj = bind_tensor_2d(g, p + "ffn_conv_proj.weight", h, conv_proj_dim, true);
        b.ffn_conv_base = load_f32_vec(g, p + "ffn_conv_base", conv_base_n, true);
        b.ffn_gate = bind_tensor_2d(g, p + "ffn_gate.weight", h, ff, true);
        b.ffn_up = bind_tensor_2d(g, p + "ffn_up.weight", h, ff, true);
        b.ffn_down = bind_tensor_2d(g, p + "ffn_down.weight", ff, h, true);
    }

    return m;
}

}  // namespace f8
