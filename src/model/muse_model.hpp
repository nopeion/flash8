#pragma once
// Muse-Glimmer-1.5-30B and DFlash-2 model loaders (zero-copy mmap over GGUF).

#include "format/gguf.hpp"
#include "format/tokenizer.hpp"
#include "model/model.hpp"
#include "model/muse_config.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace f8 {

struct MuseBlockWeights {
    bool is_swa = true;
    std::vector<float> attn_norm;       // [hidden]
    std::vector<float> attn_post_norm;  // [hidden]
    QTensor attn_q;                     // [hidden, n_heads * head_dim]
    QTensor attn_k;                     // [hidden, n_kv_heads * head_dim]
    QTensor attn_v;                     // [hidden, n_kv_heads * head_dim]
    QTensor attn_gate;                  // [hidden, n_heads * head_dim]
    QTensor attn_output;                // [n_heads * head_dim, hidden]
    std::vector<float> attn_q_norm;     // [head_dim]
    std::vector<float> attn_k_norm;     // [head_dim]
    std::vector<float> ffn_norm;        // [hidden]
    std::vector<float> ffn_post_norm;   // [hidden]
    QTensor ffn_gate;                   // [hidden, ff]
    QTensor ffn_up;                     // [hidden, ff]
    QTensor ffn_down;                   // [ff, hidden]
};

struct MuseModel {
    std::unique_ptr<GgufFile> gguf;
    MuseConfig cfg;
    Tokenizer tokenizer;

    QTensor token_embd;              // [hidden, vocab]
    std::vector<float> output_norm;  // [hidden]
    QTensor output_weight;           // [hidden, vocab] (tied to token_embd if absent)

    std::vector<MuseBlockWeights> blocks;

    static MuseModel load(const std::string& gguf_path, bool load_tokenizer = true);
};

struct DFlashBlockWeights {
    std::vector<float> attn_norm;       // [hidden]
    QTensor attn_conv_proj;             // [hidden, conv_proj_dim]
    std::vector<float> attn_conv_base;  // [hidden * conv_kernel_size * 2]
    QTensor attn_q;                     // [hidden, n_heads * head_dim]
    QTensor attn_k;                     // [hidden, n_kv_heads * head_dim]
    QTensor attn_v;                     // [hidden, n_kv_heads * head_dim]
    QTensor attn_output;                // [n_heads * head_dim, hidden]
    std::vector<float> attn_q_norm;     // [head_dim] (optional)
    std::vector<float> attn_k_norm;     // [head_dim] (optional)
    std::vector<float> ffn_norm;        // [hidden]
    QTensor ffn_conv_proj;              // [hidden, conv_proj_dim]
    std::vector<float> ffn_conv_base;   // [hidden * conv_kernel_size * 2]
    QTensor ffn_gate;                   // [hidden, ff]
    QTensor ffn_up;                     // [hidden, ff]
    QTensor ffn_down;                   // [ff, hidden]
};

struct DFlashModel {
    std::unique_ptr<GgufFile> gguf;
    DFlashConfig cfg;

    QTensor fc;                          // [enc_in_dim, hidden]
    std::vector<float> enc_output_norm;  // [hidden]
    std::vector<float> output_norm;      // [hidden]
    QTensor selector_hidden;             // [hidden, selector_rank]
    QTensor selector_predecessor;        // [selector_rank, vocab]
    QTensor selector_successor;          // [selector_rank, vocab]
    QTensor token_embd;                  // optional [hidden, vocab]
    QTensor output_weight;               // optional [hidden, vocab]

    std::vector<DFlashBlockWeights> blocks;

    static DFlashModel load(const std::string& gguf_path);
};

}  // namespace f8
