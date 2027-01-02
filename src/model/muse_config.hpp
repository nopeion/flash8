#pragma once
// Muse-Glimmer-1.5-30B (llama.cpp arch "muse-glimmer") and DFlash-2 speculative
// draft model (arch "dflash") configurations, read from GGUF metadata.

#include "format/gguf.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace f8 {

struct MuseConfig {
    std::string arch;
    uint32_t n_layers = 52;
    uint32_t hidden = 6656;
    uint32_t ff = 19968;
    uint32_t n_heads = 32;
    uint32_t n_kv_heads = 2;
    uint32_t head_dim = 128;
    uint32_t vocab = 202048;
    uint32_t n_ctx = 1048576;
    float rms_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float logit_scale = 0.1961161345243454f;
    float final_logit_softcapping = 20.0f;
    uint32_t sliding_window = 2048;
    double rope_theta_swa = 500000.0;
    std::vector<uint8_t> is_swa;

    uint32_t q_dim() const { return n_heads * head_dim; }
    uint32_t kv_dim() const { return n_kv_heads * head_dim; }
    uint32_t n_swa_layers() const {
        uint32_t n = 0;
        for (uint32_t i = 0; i < n_layers && i < is_swa.size(); i++) {
            if (is_swa[i]) n++;
        }
        return n;
    }
    uint32_t n_global_layers() const {
        uint32_t n = 0;
        for (uint32_t i = 0; i < n_layers && i < is_swa.size(); i++) {
            if (!is_swa[i]) n++;
        }
        return n;
    }
};

struct DFlashConfig {
    std::string arch;
    uint32_t n_layers = 5;
    uint32_t hidden = 6656;
    uint32_t ff = 19968;
    uint32_t n_heads = 32;
    uint32_t n_kv_heads = 8;
    uint32_t head_dim = 128;
    uint32_t vocab = 202048;
    float rms_eps = 1e-5f;
    double rope_theta = 500000.0;
    uint32_t sliding_window = 2048;
    std::vector<uint8_t> is_swa;
    bool causal = false;
    uint32_t block_size = 16;
    uint32_t conv_kernel_size = 2;
    uint32_t conv_group_size = 16;
    uint32_t selector_rank = 256;
    uint32_t selector_top_k = 16;
    std::vector<uint32_t> target_layers;
    int32_t mask_token_id = 201818;
    float logit_scale = 0.0f;
    float final_logit_softcapping = 0.0f;
    bool softcap_post = false;

    uint32_t enc_in_dim() const {
        return uint32_t(target_layers.size()) * hidden;
    }
    uint32_t conv_proj_dim() const {
        return conv_group_size ? 2u * conv_kernel_size * (hidden / conv_group_size) : 0u;
    }
};

MuseConfig load_muse_config(const GgufFile& g);
DFlashConfig load_dflash_config(const GgufFile& g);

std::string describe(const MuseConfig& c);
std::string describe(const DFlashConfig& c);

}  // namespace f8
