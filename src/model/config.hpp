#pragma once
// Qwen4-35B-A3B text decoder configuration (llama.cpp arch "qwen4exp"), read
// from GGUF metadata with "qwen4exp.*" keys.
//
// Shape of the model (defaults are the shipped 35B-A3B values):
//   residual   `hc.count` hyper-connection streams of `hidden`; there are no
//              layer norms, each sublayer is wrapped by a hyper-connection mixer
//   blocks     `n_layers` trunk blocks: linear attention (Gated DeltaNet)
//              everywhere except every `full_attention_interval`-th block,
//              which is gated sparse attention with an indexer
//   ffn        MoE in every block: 256 routed experts, top-8, softmax router,
//              plus a sigmoid-gated shared expert
//   engram     a hashed n-gram embedding table ("ple") read at one block
//   mtp        `n_mtp_layers` extra blocks used as a speculative draft head

#include "format/gguf.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace f8 {

enum class LayerKind : uint8_t { LinearAttn, SparseAttn };

struct HyperConnectionConfig {
    uint32_t count = 4;      // parallel residual streams
    uint32_t low_rank = 256; // bottleneck of the mixing gate
};

struct LinearAttnConfig {
    uint32_t n_k_heads = 16; // q and k heads
    uint32_t n_v_heads = 32; // state heads; each k head serves n_v/n_k of them
    uint32_t head_dim = 128; // also the state size per head
    uint32_t conv_kernel = 4;
};

struct SparseAttnConfig {
    uint32_t n_heads = 16;
    uint32_t n_kv_heads = 2;
    uint32_t head_dim = 256;
    uint32_t rotary_dim = 64;        // only the first dims of each head rotate
    double rope_theta = 1e7;
    uint32_t indexer_heads = 4;
    uint32_t indexer_head_dim = 128;
    uint32_t indexer_top_k = 2048;   // token budget per query
    uint32_t indexer_compress = 4;   // tokens pooled into one indexer key
};

struct MoeConfig {
    uint32_t n_experts = 256;
    uint32_t n_active = 8;
    uint32_t expert_ff = 512;
    uint32_t shared_ff = 512;
    bool norm_topk = true;           // renormalise the top-k probabilities
};

struct PleConfig {
    bool present = false;
    uint32_t layer = 1;              // block that reads the table
    uint32_t ngram_size = 3;
    uint32_t heads_per_ngram = 8;
    uint32_t conv_kernel = 4;
    uint32_t eos_token_id = 248044;
    uint32_t image_token_id = 248056;
    uint32_t head_dim = 128;
    uint64_t n_rows = 0;             // rows of per_layer_token_embd
    std::vector<int64_t> multipliers;   // [ngram_size] hash multipliers
    std::vector<int64_t> head_offsets;  // [n_heads] first row of each head
    std::vector<int64_t> head_vocab_sizes;  // [n_heads] rows of each head

    uint32_t n_heads() const { return (ngram_size - 1) * heads_per_ngram; }
};

struct ModelConfig {
    std::string arch;
    uint32_t n_layers = 40;          // trunk blocks
    uint32_t n_mtp_layers = 0;       // extra draft blocks
    uint32_t hidden = 2048;
    uint32_t vocab = 248320;
    uint32_t n_ctx = 1048576;
    float rms_eps = 1e-6f;
    std::vector<LayerKind> layer_kinds;  // trunk blocks, then the draft blocks
    HyperConnectionConfig hc;
    LinearAttnConfig linear;
    SparseAttnConfig sparse;
    MoeConfig moe;
    PleConfig ple;

    uint32_t n_layers_all() const { return n_layers + n_mtp_layers; }
    bool is_recurrent(uint32_t layer) const {
        return layer < layer_kinds.size() && layer_kinds[layer] == LayerKind::LinearAttn;
    }

    // linear attention
    uint32_t key_dim() const { return linear.n_k_heads * linear.head_dim; }
    uint32_t value_dim() const { return linear.n_v_heads * linear.head_dim; }
    uint32_t conv_dim() const { return 2 * key_dim() + value_dim(); }
    uint32_t n_linear_layers() const;

    // sparse attention: K and V of one token in bf16, summed over its blocks
    uint64_t kv_bytes_per_token() const {
        return uint64_t(n_sparse_layers()) * sparse.n_kv_heads * sparse.head_dim * 2 * 2;
    }
    uint32_t n_sparse_layers() const;

    // hyper-connections
    uint32_t hc_dim() const { return hc.count * hidden; }

    // recurrent state of one sequence, fp32
    uint64_t linear_state_bytes() const {
        return uint64_t(n_linear_layers()) * linear.n_v_heads * linear.head_dim *
               linear.head_dim * 4;
    }
};

// Build the config from GGUF metadata. Unknown keys keep their defaults, so a
// hand-made file that only carries the basic keys still loads.
ModelConfig load_config(const GgufFile& g);

// Compact human-readable summary, used by tools and logs.
std::string describe(const ModelConfig& c);

}  // namespace f8
