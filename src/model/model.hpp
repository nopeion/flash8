#pragma once
// Full Qwen4-35B-A3B model loader (zero-copy mmap over GGUF) and quantized CPU
// reference forward pass (40 trunk blocks + PLE/Engram + QSA + GDN + HC + MoE +
// output head + optional MTP block 40).

#include "core/threadpool.hpp"
#include "format/gguf.hpp"
#include "format/tokenizer.hpp"
#include "model/config.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace f8 {

struct QTensor {
    const void* data = nullptr;
    uint32_t type = 0;
    uint64_t size = 0;
    std::vector<uint64_t> dims;
    bool valid() const { return data != nullptr; }
};

struct Qwen4HcWeights {
    std::vector<float> norm_w;  // [hc * hidden]
    QTensor down_inject;        // [hc*hidden, low_rank + hc] (optional merged)
    QTensor down;               // [hc*hidden, low_rank]      (unmerged fallback)
    QTensor inject;             // [hc*hidden, hc]            (unmerged fallback)
    QTensor up;                 // [low_rank, hc*hidden]
};

struct Qwen4BlockWeights {
    bool is_linear = true;
    bool has_ple = false;
    bool is_mtp = false;

    // Hyper-connection mixers
    Qwen4HcWeights hc_attn;
    Qwen4HcWeights hc_ffn;

    // Linear attention (Gated DeltaNet)
    QTensor attn_qkv_gate;      // [hidden, 2*key_dim + 2*value_dim]
    std::vector<float> ssm_conv1d;  // transposed to [kernel][conv_dim]
    std::vector<float> ssm_dt_bias; // [n_v_heads]
    std::vector<float> ssm_a;       // [n_v_heads]
    QTensor ssm_beta_alpha;     // [hidden, 2*n_v_heads]
    std::vector<float> ssm_norm;    // [head_dim]
    QTensor ssm_out;            // [value_dim, hidden]

    // Sparse attention (Gated GQA + QSA K-Pool Indexer)
    QTensor attn_q;             // [hidden, n_heads * 2 * head_dim]
    QTensor attn_k;             // [hidden, n_kv_heads * head_dim]
    QTensor attn_v;             // [hidden, n_kv_heads * head_dim]
    QTensor attn_output;        // [n_heads * head_dim, hidden]
    std::vector<float> attn_q_norm;  // [head_dim]
    std::vector<float> attn_k_norm;  // [head_dim]
    QTensor idx_q_proj;         // [hidden, idx_heads * idx_dim]
    QTensor idx_k_proj;         // [hidden, idx_dim]
    std::vector<float> idx_q_norm;   // [idx_dim]
    std::vector<float> idx_k_norm;   // [idx_dim]

    // PLE / Engram mixing (block 1)
    QTensor ple_key;            // [hidden, hc*hidden]
    QTensor ple_value;          // [hidden, hidden]
    std::vector<float> ple_norm_key;   // [hc*hidden]
    std::vector<float> ple_norm_query; // [hc*hidden]
    std::vector<float> ple_norm_conv;  // [hc*hidden]
    std::vector<float> ple_conv1d;     // transposed to [conv_kernel][hc*hidden]

    // MoE
    QTensor ffn_gate_inp;       // [hidden, n_experts]
    QTensor ffn_gate_exps;      // [hidden, expert_ff, n_experts]
    QTensor ffn_up_exps;        // [hidden, expert_ff, n_experts]
    QTensor ffn_down_exps;      // [expert_ff, hidden, n_experts]
    std::vector<float> ffn_gate_inp_shexp;  // [hidden]
    QTensor ffn_gate_shexp;     // [hidden, shared_ff]
    QTensor ffn_up_shexp;       // [hidden, shared_ff]
    QTensor ffn_down_shexp;     // [shared_ff, hidden]

    // MTP extras (blk.40)
    QTensor nextn_eh_proj;      // [2*hidden, hidden]
    std::vector<float> nextn_enorm;    // [hidden]
    std::vector<float> nextn_hnorm;    // [hc*hidden]
    Qwen4HcWeights nextn_hc_head;
};

struct Qwen4Model {
    std::unique_ptr<GgufFile> gguf;
    ModelConfig cfg;
    Tokenizer tokenizer;

    QTensor token_embd;           // [hidden, vocab]
    QTensor per_layer_token_embd; // [ple_head_dim, n_rows] (lazily read from mmap/SSD)
    QTensor output_weight;        // [hidden, vocab]
    Qwen4HcWeights output_hc;

    std::vector<Qwen4BlockWeights> blocks;  // size = n_layers_all()

    static Qwen4Model load(const std::string& gguf_path, bool load_tokenizer = true,
                           const std::string& ple_path = "");
};

// CPU reference sequence state (supports arbitrary context up to max_ctx).
struct Qwen4CpuState {
    uint32_t max_ctx = 4096;
    uint32_t pos = 0;

    // Linear attention states: indexed by linear_idx in [0, n_linear_layers)
    std::vector<std::vector<float>> gdn_conv;  // [(kernel-1)*conv_dim]
    std::vector<std::vector<float>> gdn_S;     // [n_v_heads * head_dim * head_dim]

    // Sparse attention KV & indexer caches: indexed by sparse_idx in [0, n_sparse_trunk)
    std::vector<std::vector<float>> k_cache;   // [max_ctx * n_kv_heads * head_dim]
    std::vector<std::vector<float>> v_cache;   // [max_ctx * n_kv_heads * head_dim]
    std::vector<std::vector<float>> idx_raw_k; // [max_ctx * idx_dim]
    std::vector<std::vector<float>> idx_pool_k;// [(max_ctx/pool + 1) * idx_dim]
    std::vector<uint32_t> idx_n_tokens;

    // PLE state
    std::vector<float> ple_conv;
    int32_t ple_prev[4] = {-1, -1, -1, -1};

    // Last trunk residual before output_hc (for MTP if needed)
    std::vector<float> last_res_hc;

    void init(const ModelConfig& cfg, uint32_t max_context);
    void reset();
};

// Forward one token on CPU (exact quantized math using ThreadPool).
// If `logits_out` is non-null, writes `cfg.vocab` fp32 logits; if null, skips
// the output head matmul (faster during prompt prefill before the final token).
void qwen4_cpu_forward_token(const Qwen4Model& m, Qwen4CpuState& st,
                             int32_t token_id, float* logits_out,
                             ThreadPool* pool = nullptr);

}  // namespace f8
