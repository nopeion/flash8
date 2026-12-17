#include "model/config.hpp"

#include "core/common.hpp"

#include <sstream>

namespace f8 {

uint32_t ModelConfig::n_linear_layers() const {
    uint32_t n = 0;
    for (uint32_t i = 0; i < n_layers && i < layer_kinds.size(); i++)
        if (layer_kinds[i] == LayerKind::LinearAttn) n++;
    return n;
}

uint32_t ModelConfig::n_sparse_layers() const {
    // counts trunk and draft blocks: a draft block is sparse attention too
    uint32_t n = 0;
    for (auto k : layer_kinds)
        if (k == LayerKind::SparseAttn) n++;
    return n;
}

namespace {

const std::vector<uint64_t>* kv_arr(const GgufFile& g, const std::string& key) {
    auto it = g.kvs().find(key);
    if (it == g.kvs().end() || it->second.type != GGUF_ARRAY) return nullptr;
    return &it->second.arr;
}

// A key that llama.cpp may write either as a scalar or as a per-layer array.
uint32_t scalar_or_first(const GgufFile& g, const std::string& key, uint32_t def) {
    if (const auto* a = kv_arr(g, key)) return a->empty() ? def : uint32_t((*a)[0]);
    return uint32_t(kv_u64(g, key, def));
}

}  // namespace

ModelConfig load_config(const GgufFile& g) {
    ModelConfig c;
    c.arch = g.arch().empty() ? "qwen4exp" : g.arch();
    const std::string a = c.arch + ".";

    c.hidden = uint32_t(kv_u64(g, a + "embedding_length", c.hidden));
    c.vocab = uint32_t(kv_u64(g, a + "vocab_size", c.vocab));
    const uint32_t block_count = uint32_t(kv_u64(g, a + "block_count", c.n_layers));
    c.n_ctx = uint32_t(kv_u64(g, a + "context_length", c.n_ctx));
    c.n_mtp_layers = uint32_t(kv_u64(g, a + "nextn_predict_layers", c.n_mtp_layers));
    // In llama.cpp GGUF files, block_count includes nextn_predict_layers (e.g. 41 = 40 trunk + 1 MTP).
    // Verify against recurrent_layers length or blk.<block_count-1>.nextn.* if present.
    const auto* recurrent_probe = kv_arr(g, a + "attention.recurrent_layers");
    if (c.n_mtp_layers > 0 && block_count > c.n_mtp_layers &&
        ((recurrent_probe && recurrent_probe->size() == block_count) ||
         g.find_tensor("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight"))) {
        c.n_layers = block_count - c.n_mtp_layers;
    } else {
        c.n_layers = block_count;
    }
    c.rms_eps = float(kv_f64(g, a + "attention.layer_norm_rms_epsilon", c.rms_eps));

    c.hc.count = uint32_t(kv_u64(g, a + "hyper_connection.count", c.hc.count));
    c.hc.low_rank = uint32_t(kv_u64(g, a + "hyper_connection.low_rank", c.hc.low_rank));
    F8_CHECK(c.hc.count > 1, "hyper_connection.count must be greater than one");

    // llama.cpp reuses the Mamba-2 names for the linear attention dimensions:
    // group_count is the k-head count, time_step_rank the v-head count and
    // state_size the head width.
    c.linear.n_k_heads = uint32_t(kv_u64(g, a + "ssm.group_count", c.linear.n_k_heads));
    c.linear.n_v_heads = uint32_t(kv_u64(g, a + "ssm.time_step_rank", c.linear.n_v_heads));
    c.linear.head_dim = uint32_t(kv_u64(g, a + "ssm.state_size", c.linear.head_dim));
    c.linear.conv_kernel = uint32_t(kv_u64(g, a + "ssm.conv_kernel", c.linear.conv_kernel));

    c.sparse.n_heads = uint32_t(kv_u64(g, a + "attention.head_count", c.sparse.n_heads));
    c.sparse.n_kv_heads = uint32_t(kv_u64(g, a + "attention.head_count_kv", c.sparse.n_kv_heads));
    c.sparse.head_dim = uint32_t(kv_u64(g, a + "attention.key_length", c.sparse.head_dim));
    const uint32_t v_dim = uint32_t(kv_u64(g, a + "attention.value_length", c.sparse.head_dim));
    F8_CHECK(v_dim == c.sparse.head_dim, "sparse attention needs key and value widths to match");
    c.sparse.rope_theta = kv_f64(g, a + "rope.freq_base", c.sparse.rope_theta);
    // The mrope sections split the frequency slots between the three
    // positions; a text-only model uses the same position for all of them.
    if (const auto* sections = kv_arr(g, a + "rope.dimension_sections")) {
        uint64_t slots = 0;
        for (size_t i = 0; i < sections->size() && i < 3; i++) slots += (*sections)[i];
        if (slots > 0) c.sparse.rotary_dim = uint32_t(slots * 2);
    }
    c.sparse.indexer_heads =
        uint32_t(kv_u64(g, a + "attention.indexer.head_count", c.sparse.indexer_heads));
    c.sparse.indexer_head_dim =
        uint32_t(kv_u64(g, a + "attention.indexer.key_length", c.sparse.indexer_head_dim));
    c.sparse.indexer_top_k =
        uint32_t(kv_u64(g, a + "attention.indexer.top_k", c.sparse.indexer_top_k));
    if (const auto* ratios = kv_arr(g, a + "attention.compress_ratios")) {
        uint32_t pool = 0;
        for (uint64_t r : *ratios) {
            if (r == 0) continue;
            F8_CHECK(pool == 0 || pool == r,
                     "sparse blocks must share one indexer compress ratio");
            pool = uint32_t(r);
        }
        if (pool) c.sparse.indexer_compress = pool;
    }
    F8_CHECK(c.sparse.indexer_top_k % c.sparse.indexer_compress == 0,
             "indexer compress ratio must divide the token budget");

    // Block kinds: an explicit recurrent-layers array wins, otherwise every
    // full_attention_interval-th trunk block attends (1-based counting).
    c.layer_kinds.assign(c.n_layers_all(), LayerKind::LinearAttn);
    const auto* recurrent = kv_arr(g, a + "attention.recurrent_layers");
    if (recurrent && recurrent->size() >= c.n_layers_all()) {
        for (uint32_t i = 0; i < c.n_layers_all(); i++)
            c.layer_kinds[i] = (*recurrent)[i] ? LayerKind::LinearAttn : LayerKind::SparseAttn;
    } else {
        const uint32_t interval =
            uint32_t(kv_u64(g, a + "full_attention_interval", 4));
        F8_CHECK(interval > 0, "full_attention_interval must be greater than zero");
        for (uint32_t i = 0; i < c.n_layers_all(); i++)
            c.layer_kinds[i] = (i < c.n_layers && (i + 1) % interval != 0)
                                   ? LayerKind::LinearAttn
                                   : LayerKind::SparseAttn;
    }

    c.moe.n_experts = uint32_t(kv_u64(g, a + "expert_count", c.moe.n_experts));
    c.moe.n_active = uint32_t(kv_u64(g, a + "expert_used_count", c.moe.n_active));
    c.moe.expert_ff = scalar_or_first(g, a + "expert_feed_forward_length", c.moe.expert_ff);
    c.moe.shared_ff =
        uint32_t(kv_u64(g, a + "expert_shared_feed_forward_length", c.moe.shared_ff));

    // The n-gram table is optional: a file without the key group has no ple.
    const auto* ple_layers = kv_arr(g, a + "ple.layers");
    if (ple_layers && !ple_layers->empty()) {
        F8_CHECK(ple_layers->size() == 1, "only one ple block is supported");
        PleConfig& p = c.ple;
        p.present = true;
        p.layer = uint32_t((*ple_layers)[0]);
        p.ngram_size = uint32_t(kv_u64(g, a + "ple.ngram_size", p.ngram_size));
        p.heads_per_ngram = uint32_t(kv_u64(g, a + "ple.heads_per_ngram", p.heads_per_ngram));
        p.conv_kernel = uint32_t(kv_u64(g, a + "ple.conv_kernel", p.conv_kernel));
        p.eos_token_id = uint32_t(kv_u64(g, a + "ple.eos_token_id", p.eos_token_id));
        p.image_token_id = uint32_t(kv_u64(g, a + "ple.image_token_id", 0));
        p.head_dim = uint32_t(kv_u64(g, a + "embedding_length_per_layer_input", p.head_dim));
        F8_CHECK(p.ngram_size >= 2, "ple.ngram_size must be at least two");

        auto read_i64 = [&](const char* key, std::vector<int64_t>& dst, size_t n_min) {
            const auto* arr = kv_arr(g, a + "ple." + key);
            F8_CHECK(arr && arr->size() >= n_min,
                     std::string("ple.") + key + " is missing or too short");
            dst.assign(arr->begin(), arr->end());
        };
        read_i64("layer_multipliers", p.multipliers, p.ngram_size);
        read_i64("head_offsets", p.head_offsets, p.n_heads());
        read_i64("head_vocab_sizes", p.head_vocab_sizes, p.n_heads());
        for (size_t h = 0; h < p.head_vocab_sizes.size(); h++) {
            F8_CHECK(p.head_vocab_sizes[h] > 0, "a ple head has an empty vocabulary");
            F8_CHECK(h == 0 || p.head_offsets[h] >= p.head_offsets[h - 1],
                     "ple head offsets must not decrease");
        }
        if (const TensorInfo* t = g.find_tensor("per_layer_token_embd.weight")) {
            F8_CHECK(t->dims.size() == 2, "per_layer_token_embd.weight must be a matrix");
            p.n_rows = t->dims[1];
        }
    }

    return c;
}

std::string describe(const ModelConfig& c) {
    std::ostringstream s;
    s << "arch " << c.arch << ": hidden " << c.hidden << ", blocks " << c.n_layers
      << " (" << c.n_linear_layers() << " linear attention, " << c.n_sparse_layers() - c.n_mtp_layers
      << " sparse attention)";
    if (c.n_mtp_layers) s << " + " << c.n_mtp_layers << " draft block(s)";
    s << ", vocab " << c.vocab << ", context " << c.n_ctx << "\n";
    s << "  hyper-connections: " << c.hc.count << " streams, low rank " << c.hc.low_rank
      << " (residual width " << c.hc_dim() << ")\n";
    s << "  linear attention: " << c.linear.n_k_heads << " k heads, " << c.linear.n_v_heads
      << " v heads, head dim " << c.linear.head_dim << ", conv kernel " << c.linear.conv_kernel
      << "; recurrent state " << (c.linear_state_bytes() >> 20) << " MiB per sequence\n";
    s << "  sparse attention: " << c.sparse.n_heads << " heads, " << c.sparse.n_kv_heads
      << " kv heads, head dim " << c.sparse.head_dim << ", rotary dim " << c.sparse.rotary_dim
      << ", theta " << c.sparse.rope_theta << "; indexer " << c.sparse.indexer_heads << "x"
      << c.sparse.indexer_head_dim << ", top " << c.sparse.indexer_top_k << " tokens in blocks of "
      << c.sparse.indexer_compress << "\n";
    s << "  kv cache (bf16): " << (c.kv_bytes_per_token() / 1024.0) << " KiB per token\n";
    s << "  moe: " << c.moe.n_experts << " experts, top " << c.moe.n_active << ", expert ff "
      << c.moe.expert_ff << ", shared ff " << c.moe.shared_ff << "\n";
    if (c.ple.present) {
        s << "  ple (engram): block " << c.ple.layer << ", ngram " << c.ple.ngram_size << ", "
          << c.ple.n_heads() << " heads x " << c.ple.head_dim << ", " << c.ple.n_rows << " rows\n";
    }
    return s.str();
}

}  // namespace f8
