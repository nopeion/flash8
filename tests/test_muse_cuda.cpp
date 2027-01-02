// CUDA numerical parity tests for Muse-Glimmer-1.5-30B and DFlash-2 kernels:
//   - Weightless & weighted RMSNorm (eps=1e-5, 1e-8)
//   - NORM RoPE (SWA) vs NoPE (Global) + Q8_0 / Q4_0 KV store & Split-K / Prefill GQA-16 Attention + Gate
//   - SWA ring wrap-around + speculative non-clobbering rollback safety (ring_cap = window + 64)
//   - Logit scale + tanh softcap + target layer extraction
//   - 16x64x32 WMMA (B=16) & 64x64x32 WMMA (B=32) for Q4_K / IQ3_S / IQ4_XS / BF16 + wide in_cols=19968 Q4_K GEMV
//   - DFlash-2 dynamic grouped causal conv (sides 0 & 1), NEOX RoPE, non-causal block-diffusion attention,
//     and bilinear Top-16 selector lattice (both pre- and post-softcap).
#include "core/common.hpp"
#include "format/gguf.hpp"
#include "model/muse_cuda_engine.hpp"
#include "model/muse_model.hpp"
#include "ops/cpu/quant.hpp"
#include "ops/cuda/quant_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <vector>

using namespace f8;

static int g_failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            printf("FAIL: %s\n", msg);                                         \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

#define CUDA_OK(call)                                                          \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            printf("CUDA ERROR %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
            g_failures++;                                                      \
            return;                                                            \
        }                                                                      \
    } while (0)

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

static uint16_t float_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t((u + round_bias) >> 16);
}

static float bf16_to_float(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static void cpu_rmsnorm_row(const float* in, const float* w, float* out, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += double(in[i]) * double(in[i]);
    const double inv = 1.0 / std::sqrt(ss / double(n) + double(eps));
    for (uint32_t i = 0; i < n; i++) {
        double v = double(in[i]) * inv;
        if (w) v *= double(w[i]);
        out[i] = float(v);
    }
}

static void cpu_rope_norm(float* vec, uint32_t head_dim, int32_t pos, double theta) {
    for (uint32_t d = 0; d < head_dim / 2; d++) {
        const double ang = double(pos) * std::pow(theta, -2.0 * double(d) / double(head_dim));
        const double cs = std::cos(ang), sn = std::sin(ang);
        const double x0 = vec[2 * d], x1 = vec[2 * d + 1];
        vec[2 * d] = float(x0 * cs - x1 * sn);
        vec[2 * d + 1] = float(x0 * sn + x1 * cs);
    }
}

static void cpu_rope_neox(float* vec, uint32_t head_dim, int32_t pos, double theta) {
    const uint32_t half = head_dim / 2;
    for (uint32_t d = 0; d < half; d++) {
        const double ang = double(pos) * std::pow(theta, -2.0 * double(d) / double(head_dim));
        const double cs = std::cos(ang), sn = std::sin(ang);
        const double x0 = vec[d], x1 = vec[d + half];
        vec[d] = float(x0 * cs - x1 * sn);
        vec[d + half] = float(x0 * sn + x1 * cs);
    }
}

static void test_rmsnorm_and_softcap() {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const uint32_t B = 7, H = 6656;
    std::vector<float> h_in(B * H), h_w(H), h_ref(B * H), h_gpu(B * H);
    for (auto& v : h_in) v = dist(rng);
    for (auto& v : h_w) v = dist(rng);

    float *d_in = nullptr, *d_w = nullptr, *d_out = nullptr;
    CUDA_OK(cudaMalloc(&d_in, h_in.size() * 4));
    CUDA_OK(cudaMalloc(&d_w, h_w.size() * 4));
    CUDA_OK(cudaMalloc(&d_out, h_in.size() * 4));
    CUDA_OK(cudaMemcpy(d_in, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));

    // Weightless RMSNorm (embd_norm)
    for (uint32_t t = 0; t < B; t++) cpu_rmsnorm_row(h_in.data() + t * H, nullptr, h_ref.data() + t * H, H, 1e-5f);
    cu::launch_rmsnorm(d_in, nullptr, d_out, H, B, 1e-5f, nullptr);
    CUDA_OK(cudaMemcpy(h_gpu.data(), d_out, h_gpu.size() * 4, cudaMemcpyDeviceToHost));
    CHECK(max_abs_diff(h_ref, h_gpu) < 1e-5f, "weightless rmsnorm max_abs < 1e-5");

    // Weighted in-place RMSNorm with post_norm_eps = 1e-8
    for (uint32_t t = 0; t < B; t++) cpu_rmsnorm_row(h_in.data() + t * H, h_w.data(), h_ref.data() + t * H, H, 1e-8f);
    CUDA_OK(cudaMemcpy(d_out, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice));
    cu::launch_rmsnorm(d_out, d_w, d_out, H, B, 1e-8f, nullptr);
    CUDA_OK(cudaMemcpy(h_gpu.data(), d_out, h_gpu.size() * 4, cudaMemcpyDeviceToHost));
    CHECK(max_abs_diff(h_ref, h_gpu) < 1e-5f, "weighted in-place rmsnorm 1e-8 max_abs < 1e-5");

    // Logit scale + tanh softcap
    const float sc = 0.1961161345243454f, cap = 20.0f;
    for (size_t i = 0; i < h_in.size(); i++) {
        h_ref[i] = float(double(cap) * std::tanh(double(h_in[i]) * double(sc) / double(cap)));
    }
    CUDA_OK(cudaMemcpy(d_out, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice));
    cu::launch_logit_scale_softcap(d_out, H, B, sc, cap, nullptr);
    CUDA_OK(cudaMemcpy(h_gpu.data(), d_out, h_gpu.size() * 4, cudaMemcpyDeviceToHost));
    CHECK(max_abs_diff(h_ref, h_gpu) < 1e-5f, "logit scale + tanh softcap max_abs < 1e-5");

    // Extract target layer
    const uint32_t n_taps = 5, tap_idx = 3;
    float* d_feats = nullptr;
    CUDA_OK(cudaMalloc(&d_feats, size_t(B) * n_taps * H * 4));
    CUDA_OK(cudaMemset(d_feats, 0, size_t(B) * n_taps * H * 4));
    cu::launch_extract_target_layer(d_in, d_feats, H, B, tap_idx, n_taps, nullptr);
    std::vector<float> h_feats(size_t(B) * n_taps * H);
    CUDA_OK(cudaMemcpy(h_feats.data(), d_feats, h_feats.size() * 4, cudaMemcpyDeviceToHost));
    bool tap_ok = true;
    for (uint32_t t = 0; t < B && tap_ok; t++) {
        for (uint32_t i = 0; i < H; i++) {
            if (h_feats[(size_t(t) * n_taps + tap_idx) * H + i] != h_in[size_t(t) * H + i]) {
                tap_ok = false;
                break;
            }
        }
    }
    CHECK(tap_ok, "extract_target_layer exact copy");

    cudaFree(d_feats);
    cudaFree(d_in);
    cudaFree(d_w);
    cudaFree(d_out);
}

static void test_muse_attention_swa_and_global() {
    std::mt19937 rng(456);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    const uint32_t n_heads = 32, n_kv_heads = 2, head_dim = 128;
    const uint32_t q_dim = n_heads * head_dim, kv_dim = n_kv_heads * head_dim;
    const uint32_t window = 64, ring_cap = window + 64;
    const uint32_t total_len = 96;  // exceeds window -> tests SWA ring wrap-around!
    const double theta = 500000.0;
    const float eps = 1e-5f;

    std::vector<float> q_all(total_len * q_dim), k_all(total_len * kv_dim),
        v_all(total_len * kv_dim), g_all(total_len * q_dim);
    std::vector<float> qn(head_dim), kn(head_dim);
    for (auto& x : q_all) x = dist(rng);
    for (auto& x : k_all) x = dist(rng);
    for (auto& x : v_all) x = dist(rng);
    for (auto& x : g_all) x = dist(rng);
    for (auto& x : qn) x = 1.0f + 0.2f * dist(rng);
    for (auto& x : kn) x = 1.0f + 0.2f * dist(rng);

    for (bool is_swa : {true, false}) {
        for (bool is_q4 : {false, true}) {
            // CPU exact reference (FP32 Q/K/V, NORM RoPE if SWA else NoPE)
            std::vector<float> q_cpu = q_all, k_cpu = k_all;
            for (uint32_t p = 0; p < total_len; p++) {
                for (uint32_t h = 0; h < n_heads; h++) {
                    float* qp = q_cpu.data() + p * q_dim + h * head_dim;
                    cpu_rmsnorm_row(qp, qn.data(), qp, head_dim, eps);
                    if (is_swa) cpu_rope_norm(qp, head_dim, int32_t(p), theta);
                }
                for (uint32_t h = 0; h < n_kv_heads; h++) {
                    float* kp = k_cpu.data() + p * kv_dim + h * head_dim;
                    cpu_rmsnorm_row(kp, kn.data(), kp, head_dim, eps);
                    if (is_swa) cpu_rope_norm(kp, head_dim, int32_t(p), theta);
                }
            }

            std::vector<float> ref_att(total_len * q_dim, 0.0f);
            const double scale = 1.0 / std::sqrt(double(head_dim));
            for (uint32_t qp = 0; qp < total_len; qp++) {
                const uint32_t k0 = (is_swa && qp + 1 > window) ? (qp + 1 - window) : 0u;
                for (uint32_t h = 0; h < n_heads; h++) {
                    const uint32_t kvh = h / (n_heads / n_kv_heads);
                    const float* qv = q_cpu.data() + qp * q_dim + h * head_dim;
                    std::vector<double> scores(qp + 1 - k0);
                    double mx = -1e30;
                    for (uint32_t kp = k0; kp <= qp; kp++) {
                        const float* kv = k_cpu.data() + kp * kv_dim + kvh * head_dim;
                        double d = 0.0;
                        for (uint32_t i = 0; i < head_dim; i++) d += double(qv[i]) * double(kv[i]);
                        d *= scale;
                        scores[kp - k0] = d;
                        mx = std::max(mx, d);
                    }
                    double sum = 0.0;
                    for (auto& s : scores) { s = std::exp(s - mx); sum += s; }
                    float* out = ref_att.data() + qp * q_dim + h * head_dim;
                    const float* gv = g_all.data() + qp * q_dim + h * head_dim;
                    for (uint32_t i = 0; i < head_dim; i++) {
                        double acc = 0.0;
                        for (uint32_t kp = k0; kp <= qp; kp++) {
                            acc += scores[kp - k0] * double(v_all[kp * kv_dim + kvh * head_dim + i]);
                        }
                        const double gate = 1.0 / (1.0 + std::exp(-double(gv[i])));
                        out[i] = float((acc / sum) * gate);
                    }
                }
            }

            // GPU: prefill first 80 tokens via prefill kernel, then verify last 16 via decode kernel (with d_pos_ptr)!
            const uint32_t kv_row_b = (kv_dim / 32) * (is_q4 ? 18u : 34u);
            const uint32_t cap = is_swa ? ring_cap : total_len;
            float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr, *d_att = nullptr;
            float *d_qn = nullptr, *d_kn = nullptr;
            void *d_kc = nullptr, *d_vc = nullptr;
            uint32_t* d_pos = nullptr;
            CUDA_OK(cudaMalloc(&d_q, total_len * q_dim * 4));
            CUDA_OK(cudaMalloc(&d_k, total_len * kv_dim * 4));
            CUDA_OK(cudaMalloc(&d_v, total_len * kv_dim * 4));
            CUDA_OK(cudaMalloc(&d_g, total_len * q_dim * 4));
            CUDA_OK(cudaMalloc(&d_att, total_len * q_dim * 4));
            CUDA_OK(cudaMalloc(&d_qn, head_dim * 4));
            CUDA_OK(cudaMalloc(&d_kn, head_dim * 4));
            CUDA_OK(cudaMalloc(&d_kc, size_t(cap) * kv_row_b));
            CUDA_OK(cudaMalloc(&d_vc, size_t(cap) * kv_row_b));
            CUDA_OK(cudaMalloc(&d_pos, sizeof(uint32_t)));

            CUDA_OK(cudaMemcpy(d_q, q_all.data(), q_all.size() * 4, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_k, k_all.data(), k_all.size() * 4, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_v, v_all.data(), v_all.size() * 4, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_g, g_all.data(), g_all.size() * 4, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_qn, qn.data(), head_dim * 4, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_kn, kn.data(), head_dim * 4, cudaMemcpyHostToDevice));

            // Prefill 0..79 (B=80)
            cu::launch_muse_qk_norm_rope_kv_store(
                d_q, d_k, d_v, d_qn, d_kn, d_kc, d_vc,
                80u, 0u, nullptr, n_heads, n_kv_heads, head_dim,
                is_swa, ring_cap, theta, eps, is_q4, nullptr);
            cu::launch_muse_attn_prefill(
                d_q, d_g, d_kc, d_vc, d_att, 80u, 0u,
                n_heads, n_kv_heads, head_dim, is_swa, window, ring_cap, is_q4, nullptr);

            // Verify 80..95 (B=16) using d_pos_ptr
            uint32_t pos80 = 80u;
            CUDA_OK(cudaMemcpy(d_pos, &pos80, sizeof(uint32_t), cudaMemcpyHostToDevice));
            cu::launch_muse_qk_norm_rope_kv_store(
                d_q + 80u * q_dim, d_k + 80u * kv_dim, d_v + 80u * kv_dim,
                d_qn, d_kn, d_kc, d_vc,
                16u, 0u, d_pos, n_heads, n_kv_heads, head_dim,
                is_swa, ring_cap, theta, eps, is_q4, nullptr);
            cu::launch_muse_attn_decode(
                d_q + 80u * q_dim, d_g + 80u * q_dim, d_kc, d_vc, d_att + 80u * q_dim,
                16u, 0u, d_pos, n_heads, n_kv_heads, head_dim,
                is_swa, window, ring_cap, is_q4, nullptr);

            std::vector<float> gpu_att(total_len * q_dim);
            CUDA_OK(cudaMemcpy(gpu_att.data(), d_att, gpu_att.size() * 4, cudaMemcpyDeviceToHost));

            // Compare prefill slice (0..79) and decode/verify slice (80..95)
            std::vector<float> ref_pf(ref_att.begin(), ref_att.begin() + 80 * q_dim);
            std::vector<float> gpu_pf(gpu_att.begin(), gpu_att.begin() + 80 * q_dim);
            std::vector<float> ref_dc(ref_att.begin() + 80 * q_dim, ref_att.end());
            std::vector<float> gpu_dc(gpu_att.begin() + 80 * q_dim, gpu_att.end());
            const double c_pf = cosine_sim(ref_pf, gpu_pf);
            const double c_dc = cosine_sim(ref_dc, gpu_dc);
            const double min_cos = is_q4 ? 0.992 : 0.9999;
            printf("  muse attn (swa=%d, q4=%d): prefill cos=%.6f, decode16 cos=%.6f\n",
                   int(is_swa), int(is_q4), c_pf, c_dc);
            CHECK(c_pf >= min_cos, "muse prefill attention cosine");
            CHECK(c_dc >= min_cos, "muse decode16 attention cosine");

            // Verify B=4 decode path (NWarps=4 Tensor Core batch-shared Split-K)
            if (!is_q4) {
                std::vector<float> gpu_b4(4u * q_dim);
                cu::launch_muse_attn_decode(
                    d_q + 80u * q_dim, d_g + 80u * q_dim, d_kc, d_vc, d_att + 80u * q_dim,
                    4u, 80u, nullptr, n_heads, n_kv_heads, head_dim,
                    is_swa, window, ring_cap, false, nullptr);
                CUDA_OK(cudaMemcpy(gpu_b4.data(), d_att + 80u * q_dim, 4u * q_dim * 4, cudaMemcpyDeviceToHost));
                std::vector<float> ref_b4(ref_att.begin() + 80 * q_dim, ref_att.begin() + 84 * q_dim);
                const double c_b4 = cosine_sim(ref_b4, gpu_b4);
                printf("  muse attn B=4 (swa=%d): cos=%.6f\n", int(is_swa), c_b4);
                CHECK(c_b4 >= 0.9999, "muse decode4 attention cosine");
            }

            // Rollback safety test for SWA: after writing speculative tokens 80..95,
            // re-running B=1 decode at pos=80 (simulating 0/15 acceptance!) must match ref[80]!
            if (!is_q4) {
                std::vector<float> gpu_rb(q_dim);
                cu::launch_muse_attn_decode(
                    d_q + 80u * q_dim, d_g + 80u * q_dim, d_kc, d_vc, d_att + 80u * q_dim,
                    1u, 80u, nullptr, n_heads, n_kv_heads, head_dim,
                    is_swa, window, ring_cap, false, nullptr);
                CUDA_OK(cudaMemcpy(gpu_rb.data(), d_att + 80u * q_dim, q_dim * 4, cudaMemcpyDeviceToHost));
                std::vector<float> ref80(ref_att.begin() + 80 * q_dim, ref_att.begin() + 81 * q_dim);
                const double c_rb = cosine_sim(ref80, gpu_rb);
                printf("  muse B=1 decode (swa=%d) cos=%.6f\n", int(is_swa), c_rb);
                CHECK(c_rb >= 0.9999, "muse B=1 decode & SWA rollback safety");
            }

            cudaFree(d_pos);
            cudaFree(d_kc); cudaFree(d_vc);
            cudaFree(d_qn); cudaFree(d_kn);
            cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g); cudaFree(d_att);
        }
    }
}

static void test_gemm_m16_and_wide_q4k() {
    std::mt19937 rng(789);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1. BF16 GEMM at B=16 (16x64x32 WMMA) and B=32 (64x64x32 WMMA)
    for (uint32_t B : {1u, 16u, 32u}) {
        const uint32_t out_r = 256, in_c = 512;
        std::vector<uint16_t> h_w(out_r * in_c);
        std::vector<float> h_x(B * in_c), h_ref(B * out_r, 0.0f), h_gpu(B * out_r);
        for (auto& w : h_w) w = float_to_bf16(dist(rng));
        for (auto& x : h_x) x = dist(rng);
        for (uint32_t t = 0; t < B; t++) {
            for (uint32_t r = 0; r < out_r; r++) {
                double s = 0.0;
                for (uint32_t k = 0; k < in_c; k++) {
                    s += double(bf16_to_float(h_w[r * in_c + k])) * double(h_x[t * in_c + k]);
                }
                h_ref[t * out_r + r] = float(s);
            }
        }
        uint16_t* d_w = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        CUDA_OK(cudaMalloc(&d_w, h_w.size() * 2));
        CUDA_OK(cudaMalloc(&d_x, h_x.size() * 4));
        CUDA_OK(cudaMalloc(&d_y, h_gpu.size() * 4));
        CUDA_OK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        cu::launch_gemm_q(GGML_BF16, d_w, d_x, d_y, out_r, in_c, B, nullptr);
        CUDA_OK(cudaMemcpy(h_gpu.data(), d_y, h_gpu.size() * 4, cudaMemcpyDeviceToHost));
        const double cs = cosine_sim(h_ref, h_gpu);
        printf("  BF16 GEMM B=%u: cos=%.6f\n", B, cs);
        CHECK(cs >= 0.99999, "BF16 GEMM parity");
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
    }

    // 2. Wide in_cols = 19968 Q4_K GEMV, B=5/12/16 INT8 TC m16, and B=32/70 INT8 TC 64x64 (Muse-Glimmer ffn_down exact width!)
    {
        const uint32_t out_r = 70, in_c = 19968;
        const size_t row_b = (in_c / 256) * 144;
        std::vector<uint8_t> h_w(out_r * row_b);
        for (size_t r = 0; r < out_r; r++) {
            for (size_t b = 0; b < in_c / 256; b++) {
                uint8_t* blk = h_w.data() + r * row_b + b * 144;
                uint16_t d16 = 0x2C00u;     // small positive fp16 (0.0625)
                uint16_t dm16 = 0x2800u;    // 0.03125
                std::memcpy(blk + 0, &d16, 2);
                std::memcpy(blk + 2, &dm16, 2);
                for (int i = 4; i < 144; i++) blk[i] = uint8_t(rng() & 0xFFu);
            }
        }
        std::vector<float> h_w_f32(out_r * in_c);
        for (uint32_t r = 0; r < out_r; r++) {
            dequant_row(GGML_Q4_K, h_w.data() + r * row_b, h_w_f32.data() + r * in_c, in_c);
        }
        for (uint32_t B : {1u, 5u, 8u, 12u, 16u, 32u, 70u, 140u}) {
            std::vector<float> h_x(B * in_c), h_ref(B * out_r, 0.0f), h_gpu(B * out_r);
            for (auto& x : h_x) x = dist(rng);
            for (uint32_t t = 0; t < B; t++) {
                for (uint32_t r = 0; r < out_r; r++) {
                    double s = 0.0;
                    for (uint32_t k = 0; k < in_c; k++) {
                        s += double(h_w_f32[r * in_c + k]) * double(h_x[t * in_c + k]);
                    }
                    h_ref[t * out_r + r] = float(s);
                }
            }
            void* d_w = nullptr;
            float *d_x = nullptr, *d_y = nullptr;
            CUDA_OK(cudaMalloc(&d_w, h_w.size()));
            CUDA_OK(cudaMalloc(&d_x, h_x.size() * 4));
            CUDA_OK(cudaMalloc(&d_y, h_gpu.size() * 4));
            CUDA_OK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
            cu::launch_gemm_q(GGML_Q4_K, d_w, d_x, d_y, out_r, in_c, B, nullptr);
            CUDA_OK(cudaMemcpy(h_gpu.data(), d_y, h_gpu.size() * 4, cudaMemcpyDeviceToHost));
            const double cs = cosine_sim(h_ref, h_gpu);
            printf("  Q4_K wide (in_cols=%u) B=%u: cos=%.6f\n", in_c, B, cs);
            CHECK(cs >= 0.9995, "Q4_K wide ffn_down parity");

            // Verify launch_prepare_x_q8_1 + launch_gemm_q_preq matches launch_gemm_q bit-for-bit!
            if (cu::gemm_q_uses_q8_1(GGML_Q4_K, in_c, B)) {
                std::vector<float> h_preq(B * out_r, 0.0f);
                CUDA_OK(cudaMemset(d_y, 0, h_preq.size() * 4));
                const bool pq = cu::launch_prepare_x_q8_1(d_x, in_c, B, nullptr);
                CHECK(pq, "launch_prepare_x_q8_1 returns true for Q4_K");
                cu::launch_gemm_q_preq(GGML_Q4_K, d_w, d_x, d_y, out_r, in_c, B, nullptr, pq);
                CUDA_OK(cudaMemcpy(h_preq.data(), d_y, h_preq.size() * 4, cudaMemcpyDeviceToHost));
                CHECK(max_abs_diff(h_gpu, h_preq) == 0.0f, "launch_gemm_q_preq exact bitwise match");
            }
            cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
        }
    }
}

static void test_dflash2_kernels() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1. DFlash-2 dynamic grouped causal conv (side 0 & side 1)
    {
        const uint32_t B = 16, hidden = 256, ks = 2, gs = 16, ng = hidden / gs;
        const uint32_t dyn_stride = 2 * ks * ng;
        std::vector<float> h_in(B * hidden), h_dyn(B * dyn_stride), h_base(2 * ks * hidden);
        for (auto& v : h_in) v = dist(rng);
        for (auto& v : h_dyn) v = dist(rng);
        for (auto& v : h_base) v = dist(rng);

        float *d_in = nullptr, *d_dyn = nullptr, *d_base = nullptr, *d_out = nullptr;
        CUDA_OK(cudaMalloc(&d_in, h_in.size() * 4));
        CUDA_OK(cudaMalloc(&d_dyn, h_dyn.size() * 4));
        CUDA_OK(cudaMalloc(&d_base, h_base.size() * 4));
        CUDA_OK(cudaMalloc(&d_out, h_in.size() * 4));
        CUDA_OK(cudaMemcpy(d_in, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_dyn, h_dyn.data(), h_dyn.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_base, h_base.data(), h_base.size() * 4, cudaMemcpyHostToDevice));

        for (uint32_t side : {0u, 1u}) {
            std::vector<float> h_ref(B * hidden, 0.0f), h_gpu(B * hidden);
            for (uint32_t t = 0; t < B; t++) {
                for (uint32_t c = 0; c < hidden; c++) {
                    const uint32_t g = c / gs;
                    double acc = 0.0;
                    for (uint32_t tap = 0; tap < std::min(ks, t + 1u); tap++) {
                        const double w = double(h_dyn[t * dyn_stride + (side * ks + tap) * ng + g]) +
                                         double(h_base[(side * ks + tap) * hidden + c]);
                        acc += w * double(h_in[(t - tap) * hidden + c]);
                    }
                    h_ref[t * hidden + c] = float(acc);
                }
            }
            cu::launch_dflash2_conv(d_in, d_dyn, d_base, d_out, hidden, B, ks, gs, side, nullptr);
            CUDA_OK(cudaMemcpy(h_gpu.data(), d_out, h_gpu.size() * 4, cudaMemcpyDeviceToHost));
            const float mad = max_abs_diff(h_ref, h_gpu);
            printf("  dflash2_conv side=%u: max_abs=%.2e\n", side, mad);
            CHECK(mad < 1e-5f, "dflash2_conv exact parity");
        }
        cudaFree(d_in); cudaFree(d_dyn); cudaFree(d_base); cudaFree(d_out);
    }

    // 2. DFlash-2 NEOX RoPE + context ring injection + non-causal block-diffusion attention
    {
        const uint32_t n_heads = 32, n_kv_heads = 8, head_dim = 128;
        const uint32_t q_dim = n_heads * head_dim, kv_dim = n_kv_heads * head_dim;
        const uint32_t window = 64, ring_cap = 128;
        const uint32_t ctx_len = 80, B = 16;  // ctx_len > window tests SWA boundary!
        const double theta = 500000.0;
        const float eps = 1e-5f;

        std::vector<float> ctx_k(ctx_len * kv_dim), ctx_v(ctx_len * kv_dim);
        std::vector<float> blk_q(B * q_dim), blk_k(B * kv_dim), blk_v(B * kv_dim);
        std::vector<float> qn(head_dim), kn(head_dim);
        for (auto& x : ctx_k) x = dist(rng);
        for (auto& x : ctx_v) x = dist(rng);
        for (auto& x : blk_q) x = dist(rng);
        for (auto& x : blk_k) x = dist(rng);
        for (auto& x : blk_v) x = dist(rng);
        for (auto& x : qn) x = 1.0f + 0.1f * dist(rng);
        for (auto& x : kn) x = 1.0f + 0.1f * dist(rng);

        // CPU reference
        std::vector<float> ck_ref = ctx_k, bq_ref = blk_q, bk_ref = blk_k;
        for (uint32_t p = 0; p < ctx_len; p++) {
            for (uint32_t h = 0; h < n_kv_heads; h++) {
                float* kp = ck_ref.data() + p * kv_dim + h * head_dim;
                cpu_rmsnorm_row(kp, kn.data(), kp, head_dim, eps);
                cpu_rope_neox(kp, head_dim, int32_t(p), theta);
            }
        }
        for (uint32_t t = 0; t < B; t++) {
            for (uint32_t h = 0; h < n_heads; h++) {
                float* qp = bq_ref.data() + t * q_dim + h * head_dim;
                cpu_rmsnorm_row(qp, qn.data(), qp, head_dim, eps);
                cpu_rope_neox(qp, head_dim, int32_t(ctx_len + t), theta);
            }
            for (uint32_t h = 0; h < n_kv_heads; h++) {
                float* kp = bk_ref.data() + t * kv_dim + h * head_dim;
                cpu_rmsnorm_row(kp, kn.data(), kp, head_dim, eps);
                cpu_rope_neox(kp, head_dim, int32_t(ctx_len + t), theta);
            }
        }

        std::vector<float> ref_att(B * q_dim, 0.0f);
        const double scale = 1.0 / std::sqrt(double(head_dim));
        for (uint32_t t = 0; t < B; t++) {
            const int32_t q_pos = int32_t(ctx_len + t);
            const uint32_t k_lo = (q_pos + 1 > int32_t(window)) ? uint32_t(q_pos + 1 - int32_t(window)) : 0u;
            for (uint32_t h = 0; h < n_heads; h++) {
                const uint32_t kvh = h / (n_heads / n_kv_heads);
                const float* qv = bq_ref.data() + t * q_dim + h * head_dim;
                const uint32_t n_ctx = (ctx_len > k_lo) ? (ctx_len - k_lo) : 0u;
                std::vector<double> scores(n_ctx + B);
                double mx = -1e30;
                for (uint32_t i = 0; i < n_ctx; i++) {
                    const float* kv = ck_ref.data() + (k_lo + i) * kv_dim + kvh * head_dim;
                    double d = 0.0;
                    for (uint32_t j = 0; j < head_dim; j++) d += double(qv[j]) * double(kv[j]);
                    scores[i] = d * scale;
                    mx = std::max(mx, scores[i]);
                }
                for (uint32_t u = 0; u < B; u++) {
                    const float* kv = bk_ref.data() + u * kv_dim + kvh * head_dim;
                    double d = 0.0;
                    for (uint32_t j = 0; j < head_dim; j++) d += double(qv[j]) * double(kv[j]);
                    scores[n_ctx + u] = d * scale;
                    mx = std::max(mx, scores[n_ctx + u]);
                }
                double sum = 0.0;
                for (auto& s : scores) { s = std::exp(s - mx); sum += s; }
                float* out = ref_att.data() + t * q_dim + h * head_dim;
                for (uint32_t j = 0; j < head_dim; j++) {
                    double acc = 0.0;
                    for (uint32_t i = 0; i < n_ctx; i++) {
                        acc += scores[i] * double(ctx_v[(k_lo + i) * kv_dim + kvh * head_dim + j]);
                    }
                    for (uint32_t u = 0; u < B; u++) {
                        acc += scores[n_ctx + u] * double(blk_v[u * kv_dim + kvh * head_dim + j]);
                    }
                    out[j] = float(acc / sum);
                }
            }
        }

        // GPU
        float *d_ck = nullptr, *d_cv = nullptr, *d_bq = nullptr, *d_bk = nullptr, *d_bv = nullptr;
        float *d_qn = nullptr, *d_kn = nullptr, *d_att = nullptr;
        uint16_t *d_kr = nullptr, *d_vr = nullptr;
        int32_t* d_rp = nullptr;
        CUDA_OK(cudaMalloc(&d_ck, ctx_k.size() * 4));
        CUDA_OK(cudaMalloc(&d_cv, ctx_v.size() * 4));
        CUDA_OK(cudaMalloc(&d_bq, blk_q.size() * 4));
        CUDA_OK(cudaMalloc(&d_bk, blk_k.size() * 4));
        CUDA_OK(cudaMalloc(&d_bv, blk_v.size() * 4));
        CUDA_OK(cudaMalloc(&d_qn, head_dim * 4));
        CUDA_OK(cudaMalloc(&d_kn, head_dim * 4));
        CUDA_OK(cudaMalloc(&d_att, ref_att.size() * 4));
        CUDA_OK(cudaMalloc(&d_kr, ring_cap * kv_dim * 2));
        CUDA_OK(cudaMalloc(&d_vr, ring_cap * kv_dim * 2));
        CUDA_OK(cudaMalloc(&d_rp, ring_cap * sizeof(int32_t)));
        CUDA_OK(cudaMemset(d_rp, 0xFF, ring_cap * sizeof(int32_t)));
        CUDA_OK(cudaMemcpy(d_ck, ctx_k.data(), ctx_k.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_cv, ctx_v.data(), ctx_v.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_bq, blk_q.data(), blk_q.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_bk, blk_k.data(), blk_k.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_bv, blk_v.data(), blk_v.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_qn, qn.data(), head_dim * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_kn, kn.data(), head_dim * 4, cudaMemcpyHostToDevice));

        cu::launch_dflash_inject_kv(d_ck, d_cv, d_kn, d_kr, d_vr, d_rp,
                                    ctx_len, 0u, n_kv_heads, head_dim, ring_cap, theta, eps, nullptr);
        cu::launch_dflash_qk_norm_rope_neox(d_bq, d_bk, d_qn, d_kn, B, ctx_len,
                                            n_heads, n_kv_heads, head_dim, theta, eps, nullptr);
        cu::launch_dflash_attn_noncausal(d_bq, d_kr, d_vr, d_rp, d_bk, d_bv, d_att,
                                         B, ctx_len, n_heads, n_kv_heads, head_dim,
                                         window, ring_cap, nullptr);
        std::vector<float> gpu_att(ref_att.size());
        CUDA_OK(cudaMemcpy(gpu_att.data(), d_att, gpu_att.size() * 4, cudaMemcpyDeviceToHost));
        const double cs = cosine_sim(ref_att, gpu_att);
        printf("  dflash non-causal attn (NEOX + SWA ring): cos=%.6f\n", cs);
        CHECK(cs >= 0.99995, "dflash non-causal attention parity");

        cudaFree(d_rp); cudaFree(d_kr); cudaFree(d_vr);
        cudaFree(d_ck); cudaFree(d_cv); cudaFree(d_bq); cudaFree(d_bk); cudaFree(d_bv);
        cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_att);
    }

    // 3. DFlash-2 bilinear selector lattice (rank=256, top_k=16, B=16, vocab=4096)
    {
        const uint32_t B = 16, vocab = 4096, rank = 256, top_k = 16;
        const int32_t anchor_tok = 77;
        std::vector<float> h_logits(B * vocab), h_gate(B * rank);
        std::vector<uint16_t> h_prev(vocab * rank), h_next(vocab * rank);
        for (auto& v : h_logits) v = dist(rng) * 5.0f;
        for (auto& v : h_gate) v = dist(rng);
        for (auto& v : h_prev) v = float_to_bf16(dist(rng) * 0.25f);
        for (auto& v : h_next) v = float_to_bf16(dist(rng) * 0.25f);

        float *d_logits = nullptr, *d_gate = nullptr, *d_scores = nullptr;
        uint16_t *d_prev = nullptr, *d_next = nullptr;
        int32_t* d_cands = nullptr;
        CUDA_OK(cudaMalloc(&d_logits, h_logits.size() * 4));
        CUDA_OK(cudaMalloc(&d_gate, h_gate.size() * 4));
        CUDA_OK(cudaMalloc(&d_prev, h_prev.size() * 2));
        CUDA_OK(cudaMalloc(&d_next, h_next.size() * 2));
        CUDA_OK(cudaMalloc(&d_cands, (B - 1) * top_k * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_scores, (B - 1) * top_k * top_k * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_prev, h_prev.data(), h_prev.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_next, h_next.data(), h_next.size() * 2, cudaMemcpyHostToDevice));

        for (bool softcap_post : {false, true}) {
            const float cap = 20.0f;
            cu::launch_dflash2_selector_lattice(
                d_logits, d_gate, d_prev, d_next, anchor_tok,
                B, vocab, rank, top_k, softcap_post, cap, d_cands, d_scores, nullptr);

            std::vector<int32_t> gpu_cands((B - 1) * top_k);
            std::vector<float> gpu_scores((B - 1) * top_k * top_k);
            CUDA_OK(cudaMemcpy(gpu_cands.data(), d_cands, gpu_cands.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(gpu_scores.data(), d_scores, gpu_scores.size() * 4, cudaMemcpyDeviceToHost));

            // CPU exact reference
            std::vector<int32_t> ref_cands((B - 1) * top_k);
            std::vector<float> ref_unary((B - 1) * top_k);
            for (uint32_t p = 0; p < B - 1; p++) {
                std::vector<int32_t> idx(vocab);
                for (uint32_t i = 0; i < vocab; i++) idx[i] = int32_t(i);
                const float* row = h_logits.data() + size_t(p + 1) * vocab;
                std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int32_t a, int32_t b) {
                    if (row[a] != row[b]) return row[a] > row[b];
                    return a < b;
                });
                for (uint32_t k = 0; k < top_k; k++) {
                    ref_cands[p * top_k + k] = idx[k];
                    ref_unary[p * top_k + k] = row[idx[k]];
                }
            }
            CHECK(ref_cands == gpu_cands, "dflash2 selector top-16 candidate ids exact match");

            std::vector<float> ref_scores((B - 1) * top_k * top_k);
            for (uint32_t pos_i = 0; pos_i < B - 1; pos_i++) {
                const float* gt = h_gate.data() + size_t(pos_i + 1) * rank;
                for (uint32_t pr = 0; pr < top_k; pr++) {
                    const int32_t pred_tok = (pos_i == 0) ? anchor_tok : ref_cands[(pos_i - 1) * top_k + pr];
                    for (uint32_t sc = 0; sc < top_k; sc++) {
                        const int32_t succ_tok = ref_cands[pos_i * top_k + sc];
                        double dot = 0.0;
                        for (uint32_t r = 0; r < rank; r++) {
                            dot += double(bf16_to_float(h_prev[size_t(pred_tok) * rank + r])) *
                                   double(gt[r]) *
                                   double(bf16_to_float(h_next[size_t(succ_tok) * rank + r]));
                        }
                        double val = dot + double(ref_unary[pos_i * top_k + sc]);
                        if (softcap_post) val = double(cap) * std::tanh(val / double(cap));
                        ref_scores[(pos_i * top_k + pr) * top_k + sc] = float(val);
                    }
                }
            }
            const float mad = max_abs_diff(ref_scores, gpu_scores);
            printf("  dflash2 selector lattice (softcap_post=%d): max_abs=%.2e\n", int(softcap_post), mad);
            CHECK(mad < 1e-4f, "dflash2 selector lattice scores exact parity");

            // Verify 1-warp GPU greedy lattice walk matches CPU walk (both p_min=0 and p_min=0.4)!
            int32_t* d_walk_out = nullptr;
            CUDA_OK(cudaMalloc(&d_walk_out, B * sizeof(int32_t)));
            for (float p_min : {0.0f, 0.4f}) {
                cu::launch_dflash2_lattice_walk_greedy(
                    d_cands, d_scores, B - 1u, top_k, p_min, vocab, d_walk_out, nullptr);
                std::vector<int32_t> gpu_walk(B, 0);
                CUDA_OK(cudaMemcpy(gpu_walk.data(), d_walk_out, B * sizeof(int32_t), cudaMemcpyDeviceToHost));
                std::vector<int32_t> ref_walk;
                uint32_t pred = 0u;
                for (uint32_t i = 0u; i < B - 1u; i++) {
                    const float* sc = gpu_scores.data() + (size_t(i) * top_k + pred) * top_k;
                    uint32_t best_k = 0u;
                    for (uint32_t k = 1u; k < top_k; k++) {
                        if (sc[k] > sc[best_k]) best_k = k;
                    }
                    if (p_min > 0.0f) {
                        float sum = 0.0f;
                        for (uint32_t k = 0u; k < top_k; k++) sum += std::exp(sc[k] - sc[best_k]);
                        if (1.0f / sum < p_min) break;
                    }
                    pred = best_k;
                    ref_walk.push_back(gpu_cands[size_t(i) * top_k + best_k]);
                }
                CHECK(uint32_t(gpu_walk[0]) == ref_walk.size(), "gpu lattice walk count matches CPU");
                bool tok_match = (uint32_t(gpu_walk[0]) == ref_walk.size());
                for (size_t i = 0; i < ref_walk.size() && tok_match; i++) {
                    if (gpu_walk[1 + i] != ref_walk[i]) tok_match = false;
                }
                CHECK(tok_match, "gpu lattice walk tokens match CPU verbatim");
            }
            cudaFree(d_walk_out);
        }

        // 4. Verify MoE GPU router handles NaN logits safely without negative/NaN weights
        {
            const uint32_t E = 256, K = 8;
            std::vector<float> h_rlog(E, std::numeric_limits<float>::quiet_NaN());
            h_rlog[7] = 2.0f;
            h_rlog[42] = 5.0f;
            float *d_rlog = nullptr, *d_rw = nullptr;
            uint32_t* d_ri = nullptr;
            CUDA_OK(cudaMalloc(&d_rlog, E * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_rw, K * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_ri, K * sizeof(uint32_t)));
            CUDA_OK(cudaMemcpy(d_rlog, h_rlog.data(), E * sizeof(float), cudaMemcpyHostToDevice));
            cu::launch_moe_route(d_rlog, d_ri, d_rw, E, K, true, nullptr);
            std::vector<uint32_t> h_ri(K);
            std::vector<float> h_rw(K);
            CUDA_OK(cudaMemcpy(h_ri.data(), d_ri, K * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(h_rw.data(), d_rw, K * sizeof(float), cudaMemcpyDeviceToHost));
            bool ok_router = (h_ri[0] == 42u && h_ri[1] == 7u);
            for (uint32_t j = 0; j < K; j++) {
                if (!std::isfinite(h_rw[j]) || h_rw[j] < 0.0f) ok_router = false;
            }
            CHECK(ok_router, "moe router handles NaN logits with finite non-negative weights");
            cudaFree(d_rlog); cudaFree(d_rw); cudaFree(d_ri);
        }

        cudaFree(d_logits); cudaFree(d_gate); cudaFree(d_prev); cudaFree(d_next);
        cudaFree(d_cands); cudaFree(d_scores);
    }
}

namespace {

// Minimal GGUF v3 writer for synthetic end-to-end engine testing.
struct MiniGgufWriter {
    struct Kv {
        std::string key;
        uint32_t type;
        std::vector<uint8_t> payload;
    };
    struct Tens {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        std::vector<uint8_t> data;
    };
    std::vector<Kv> kvs;
    std::vector<Tens> tensors;

    static void append_u32(std::vector<uint8_t>& b, uint32_t v) {
        const size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4);
    }
    static void append_i32(std::vector<uint8_t>& b, int32_t v) {
        const size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4);
    }
    static void append_u64(std::vector<uint8_t>& b, uint64_t v) {
        const size_t o = b.size(); b.resize(o + 8); std::memcpy(b.data() + o, &v, 8);
    }
    static void append_f32(std::vector<uint8_t>& b, float v) {
        const size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4);
    }
    static void append_str(std::vector<uint8_t>& b, const std::string& s) {
        append_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }

    void add_str(const std::string& k, const std::string& v) {
        Kv kv{k, GGUF_STRING, {}}; append_str(kv.payload, v); kvs.push_back(std::move(kv));
    }
    void add_u32(const std::string& k, uint32_t v) {
        Kv kv{k, GGUF_UINT32, {}}; append_u32(kv.payload, v); kvs.push_back(std::move(kv));
    }
    void add_i32(const std::string& k, int32_t v) {
        Kv kv{k, GGUF_INT32, {}}; append_i32(kv.payload, v); kvs.push_back(std::move(kv));
    }
    void add_f32(const std::string& k, float v) {
        Kv kv{k, GGUF_FLOAT32, {}}; append_f32(kv.payload, v); kvs.push_back(std::move(kv));
    }
    void add_bool(const std::string& k, bool v) {
        Kv kv{k, GGUF_BOOL, {uint8_t(v ? 1 : 0)}}; kvs.push_back(std::move(kv));
    }
    void add_i32_arr(const std::string& k, const std::vector<int32_t>& arr) {
        Kv kv{k, GGUF_ARRAY, {}};
        append_u32(kv.payload, GGUF_INT32);
        append_u64(kv.payload, arr.size());
        for (int32_t x : arr) append_i32(kv.payload, x);
        kvs.push_back(std::move(kv));
    }
    void add_bool_arr(const std::string& k, const std::vector<uint8_t>& arr) {
        Kv kv{k, GGUF_ARRAY, {}};
        append_u32(kv.payload, GGUF_BOOL);
        append_u64(kv.payload, arr.size());
        for (uint8_t x : arr) kv.payload.push_back(x ? 1 : 0);
        kvs.push_back(std::move(kv));
    }

    void add_f32_tensor(const std::string& name, std::vector<uint64_t> dims,
                        const std::vector<float>& vals) {
        Tens t{name, std::move(dims), GGML_F32, {}};
        t.data.resize(vals.size() * 4);
        std::memcpy(t.data.data(), vals.data(), t.data.size());
        tensors.push_back(std::move(t));
    }
    void add_bf16_tensor(const std::string& name, std::vector<uint64_t> dims,
                         const std::vector<float>& vals) {
        Tens t{name, std::move(dims), GGML_BF16, {}};
        t.data.resize(vals.size() * 2);
        for (size_t i = 0; i < vals.size(); i++) {
            uint16_t h = float_to_bf16(vals[i]);
            std::memcpy(t.data.data() + i * 2, &h, 2);
        }
        tensors.push_back(std::move(t));
    }

    void write(const std::string& path) const {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        append_u32(hdr, 3u);
        append_u64(hdr, tensors.size());
        append_u64(hdr, kvs.size());
        for (const auto& kv : kvs) {
            append_str(hdr, kv.key);
            append_u32(hdr, kv.type);
            hdr.insert(hdr.end(), kv.payload.begin(), kv.payload.end());
        }
        uint64_t off = 0;
        std::vector<uint64_t> offs(tensors.size());
        for (size_t i = 0; i < tensors.size(); i++) {
            off = (off + 31ull) & ~31ull;
            offs[i] = off;
            off += tensors[i].data.size();
        }
        for (size_t i = 0; i < tensors.size(); i++) {
            append_str(hdr, tensors[i].name);
            append_u32(hdr, uint32_t(tensors[i].dims.size()));
            for (uint64_t d : tensors[i].dims) append_u64(hdr, d);
            append_u32(hdr, tensors[i].type);
            append_u64(hdr, offs[i]);
        }
        const size_t data_base = (hdr.size() + 31u) & ~size_t(31u);
        hdr.resize(data_base, 0);
        std::ofstream out(path, std::ios::binary);
        F8_CHECK(bool(out), "failed to write synthetic GGUF");
        out.write(reinterpret_cast<const char*>(hdr.data()), std::streamsize(hdr.size()));
        uint64_t cur = 0;
        for (size_t i = 0; i < tensors.size(); i++) {
            while (cur < offs[i]) { char z = 0; out.write(&z, 1); cur++; }
            out.write(reinterpret_cast<const char*>(tensors[i].data.data()),
                      std::streamsize(tensors[i].data.size()));
            cur += tensors[i].data.size();
        }
    }
};

}  // namespace

static void test_muse_engine_e2e_synthetic() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "f8_muse_e2e_test";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    const std::string target_path = (tmp_dir / "mini_muse.gguf").string();
    const std::string dflash_path = (tmp_dir / "mini_dflash.gguf").string();
    const std::string sess_path = (tmp_dir / "mini_sess.bin").string();

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng);
        return v;
    };
    auto ones_vec = [&](size_t n) { return std::vector<float>(n, 1.0f); };

    const uint32_t H = 256, FF = 512, V = 256, L = 4;
    const uint32_t n_heads = 4, n_kv = 2, hd = 128;
    const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd;
    const uint32_t win = 32;

    // Build synthetic 4-layer Muse-Glimmer GGUF (3 SWA + 1 global)
    {
        MiniGgufWriter w;
        w.add_str("general.architecture", "muse-glimmer");
        w.add_u32("muse-glimmer.block_count", L);
        w.add_u32("muse-glimmer.context_length", 512);
        w.add_u32("muse-glimmer.embedding_length", H);
        w.add_u32("muse-glimmer.feed_forward_length", FF);
        w.add_u32("muse-glimmer.attention.head_count", n_heads);
        w.add_u32("muse-glimmer.attention.head_count_kv", n_kv);
        w.add_u32("muse-glimmer.attention.key_length", hd);
        w.add_u32("muse-glimmer.attention.value_length", hd);
        w.add_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
        w.add_f32("muse-glimmer.logit_scale", 0.1961161345243454f);
        w.add_f32("muse-glimmer.final_logit_softcapping", 20.0f);
        w.add_u32("muse-glimmer.attention.sliding_window", win);
        w.add_f32("muse-glimmer.rope.freq_base_swa", 500000.0f);
        w.add_bool_arr("muse-glimmer.attention.sliding_window_pattern", {1, 1, 1, 0});

        w.add_bf16_tensor("token_embd.weight", {H, V}, rand_vec(size_t(H) * V));
        w.add_f32_tensor("output_norm.weight", {H}, ones_vec(H));
        w.add_bf16_tensor("output.weight", {H, V}, rand_vec(size_t(H) * V));
        for (uint32_t il = 0; il < L; il++) {
            const std::string p = "blk." + std::to_string(il) + ".";
            w.add_f32_tensor(p + "attn_norm.weight", {H}, ones_vec(H));
            w.add_f32_tensor(p + "post_attention_norm.weight", {H}, ones_vec(H));
            w.add_f32_tensor(p + "attn_q_norm.weight", {hd}, ones_vec(hd));
            w.add_f32_tensor(p + "attn_k_norm.weight", {hd}, ones_vec(hd));
            w.add_bf16_tensor(p + "attn_q.weight", {H, q_dim}, rand_vec(size_t(H) * q_dim));
            w.add_bf16_tensor(p + "attn_k.weight", {H, kv_dim}, rand_vec(size_t(H) * kv_dim));
            w.add_bf16_tensor(p + "attn_v.weight", {H, kv_dim}, rand_vec(size_t(H) * kv_dim));
            w.add_bf16_tensor(p + "attn_gate.weight", {H, q_dim}, rand_vec(size_t(H) * q_dim));
            w.add_bf16_tensor(p + "attn_output.weight", {q_dim, H}, rand_vec(size_t(q_dim) * H));
            w.add_f32_tensor(p + "ffn_norm.weight", {H}, ones_vec(H));
            w.add_f32_tensor(p + "post_ffw_norm.weight", {H}, ones_vec(H));
            w.add_bf16_tensor(p + "ffn_gate.weight", {H, FF}, rand_vec(size_t(H) * FF));
            w.add_bf16_tensor(p + "ffn_up.weight", {H, FF}, rand_vec(size_t(H) * FF));
            w.add_bf16_tensor(p + "ffn_down.weight", {FF, H}, rand_vec(size_t(FF) * H));
        }
        w.write(target_path);
    }

    // Build synthetic 2-layer DFlash-2 drafter GGUF
    {
        const uint32_t df_L = 2, df_kv = 2, df_kv_dim = df_kv * hd;
        const uint32_t rank = 64, top_k = 8, ks = 2, gs = 16;
        const uint32_t conv_proj = 2 * ks * (H / gs);
        const std::vector<int32_t> taps = {0, 2};
        const uint32_t enc_in = uint32_t(taps.size()) * H;
        MiniGgufWriter w;
        w.add_str("general.architecture", "dflash");
        w.add_u32("dflash.block_count", df_L);
        w.add_u32("dflash.embedding_length", H);
        w.add_u32("dflash.feed_forward_length", FF);
        w.add_u32("dflash.attention.head_count", n_heads);
        w.add_u32("dflash.attention.head_count_kv", df_kv);
        w.add_u32("dflash.attention.key_length", hd);
        w.add_u32("dflash.attention.value_length", hd);
        w.add_bool("dflash.attention.causal", false);
        w.add_f32("dflash.rope.freq_base", 500000.0f);
        w.add_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5f);
        w.add_u32("dflash.block_size", 8);
        w.add_u32("dflash.conv_kernel_size", ks);
        w.add_u32("dflash.conv_group_size", gs);
        w.add_u32("dflash.selector_rank", rank);
        w.add_u32("dflash.selector_top_k", top_k);
        w.add_i32_arr("dflash.target_layers", taps);
        w.add_u32("dflash.attention.sliding_window", win);
        w.add_bool_arr("dflash.attention.sliding_window_pattern", {1, 1});
        w.add_i32("tokenizer.ggml.mask_token_id", 250);

        w.add_bf16_tensor("fc.weight", {enc_in, H}, rand_vec(size_t(enc_in) * H));
        w.add_f32_tensor("enc.output_norm.weight", {H}, ones_vec(H));
        w.add_f32_tensor("output_norm.weight", {H}, ones_vec(H));
        w.add_bf16_tensor("selector_hidden.weight", {H, rank}, rand_vec(size_t(H) * rank));
        w.add_bf16_tensor("selector_predecessor.weight", {rank, V}, rand_vec(size_t(rank) * V));
        w.add_bf16_tensor("selector_successor.weight", {rank, V}, rand_vec(size_t(rank) * V));
        for (uint32_t il = 0; il < df_L; il++) {
            const std::string p = "blk." + std::to_string(il) + ".";
            w.add_f32_tensor(p + "attn_norm.weight", {H}, ones_vec(H));
            w.add_bf16_tensor(p + "attn_conv_proj.weight", {H, conv_proj}, rand_vec(size_t(H) * conv_proj));
            w.add_f32_tensor(p + "attn_conv_base", {H, ks, 2}, rand_vec(size_t(H) * ks * 2));
            w.add_f32_tensor(p + "attn_q_norm.weight", {hd}, ones_vec(hd));
            w.add_f32_tensor(p + "attn_k_norm.weight", {hd}, ones_vec(hd));
            w.add_bf16_tensor(p + "attn_q.weight", {H, q_dim}, rand_vec(size_t(H) * q_dim));
            w.add_bf16_tensor(p + "attn_k.weight", {H, df_kv_dim}, rand_vec(size_t(H) * df_kv_dim));
            w.add_bf16_tensor(p + "attn_v.weight", {H, df_kv_dim}, rand_vec(size_t(H) * df_kv_dim));
            w.add_bf16_tensor(p + "attn_output.weight", {q_dim, H}, rand_vec(size_t(q_dim) * H));
            w.add_f32_tensor(p + "ffn_norm.weight", {H}, ones_vec(H));
            w.add_bf16_tensor(p + "ffn_conv_proj.weight", {H, conv_proj}, rand_vec(size_t(H) * conv_proj));
            w.add_f32_tensor(p + "ffn_conv_base", {H, ks, 2}, rand_vec(size_t(H) * ks * 2));
            w.add_bf16_tensor(p + "ffn_gate.weight", {H, FF}, rand_vec(size_t(H) * FF));
            w.add_bf16_tensor(p + "ffn_up.weight", {H, FF}, rand_vec(size_t(H) * FF));
            w.add_bf16_tensor(p + "ffn_down.weight", {FF, H}, rand_vec(size_t(FF) * H));
        }
        w.write(dflash_path);
    }

    MuseModel muse = MuseModel::load(target_path, false);
    DFlashModel dflash = DFlashModel::load(dflash_path);

    CudaEngineConfig ecfg;
    ecfg.max_ctx = 512;
    ecfg.enable_mtp = true;
    ecfg.mtp_draft_steps = 7;
    ecfg.kv_type = KvQuantType::Q8_0;
    MuseGlimmerCudaEngine eng(muse, ecfg, &dflash);

    CHECK(eng.has_mtp() && eng.has_dflash(), "e2e engine reports DFlash active");
    CHECK(eng.max_spec_emit() == 8u, "e2e max_spec_emit matches block_size=8");

    // Long enough prompt (> win=32) to wrap SWA ring AND exercise DFlash tail injection
    std::vector<int32_t> prompt(44);
    for (size_t i = 0; i < prompt.size(); i++) prompt[i] = int32_t((i * 17 + 3) % V);

    // 1. Reference greedy generation via prefill + forward_token (CUDA Graph B=1)
    int32_t tok = eng.prefill(prompt, false);
    std::vector<int32_t> ref_gen = {tok};
    for (int i = 1; i < 20; i++) {
        tok = eng.forward_token(tok, true);
        ref_gen.push_back(tok);
    }
    CHECK(eng.pos() == prompt.size() + 19, "e2e pos after 20 greedy steps");

    // 2. Speculative greedy generation via DFlash-2 (CUDA Graph B=8 verify!) -> MUST match 100% verbatim!
    eng.reset();
    int32_t st = eng.prefill(prompt, false);
    std::vector<int32_t> spec_gen = {st};
    while (spec_gen.size() < ref_gen.size()) {
        uint32_t rem = uint32_t(ref_gen.size() - spec_gen.size());
        auto out = eng.forward_speculative_greedy(st, std::min<uint32_t>(eng.max_spec_emit(), rem));
        CHECK(!out.empty(), "e2e spec greedy emitted >= 1 token");
        for (int32_t x : out) {
            spec_gen.push_back(x);
            st = x;
        }
    }
    CHECK(spec_gen == ref_gen, "e2e DFlash-2 speculative greedy matches B=1 greedy 100% verbatim");
    CHECK(eng.stats().mtp_drafted > 0, "e2e DFlash-2 drafted tokens");

    // 3. Snapshot save/restore exact parity after further generation
    eng.reset();
    int32_t t_base = eng.prefill(prompt, false);
    StateSnapshot snap = eng.save_snapshot();
    std::vector<int32_t> after_snap = {t_base};
    for (int i = 1; i < 10; i++) {
        t_base = eng.forward_token(t_base, true);
        after_snap.push_back(t_base);
    }
    eng.restore_snapshot(snap);
    int32_t t_rest = after_snap[0];
    std::vector<int32_t> after_rest = {t_rest};
    for (int i = 1; i < 10; i++) {
        t_rest = eng.forward_token(t_rest, true);
        after_rest.push_back(t_rest);
    }
    CHECK(after_rest == after_snap, "e2e snapshot restore matches verbatim");

    // 4. Full session RAM + file roundtrip parity
    eng.restore_snapshot(snap);
    std::vector<uint8_t> blob;
    CHECK(eng.save_full_session_mem(blob), "e2e save_full_session_mem");
    CHECK(eng.save_full_session(sess_path), "e2e save_full_session file");
    eng.reset();
    CHECK(eng.restore_full_session_mem(blob), "e2e restore_full_session_mem");
    int32_t t_mem = after_snap[0];
    std::vector<int32_t> after_mem = {t_mem};
    for (int i = 1; i < 10; i++) {
        t_mem = eng.forward_token(t_mem, true);
        after_mem.push_back(t_mem);
    }
    CHECK(after_mem == after_snap, "e2e RAM session restore matches verbatim");

    eng.reset();
    CHECK(eng.restore_full_session(sess_path), "e2e restore_full_session file");
    int32_t t_file = after_snap[0];
    std::vector<int32_t> after_file = {t_file};
    for (int i = 1; i < 10; i++) {
        t_file = eng.forward_token(t_file, true);
        after_file.push_back(t_file);
    }
    CHECK(after_file == after_snap, "e2e file session restore matches verbatim");

    // 5. Top-64 speculative verify path
    eng.restore_snapshot(snap);
    auto topk_out = eng.forward_speculative_topk(
        after_snap[0], 6u,
        [](uint32_t, int32_t draft_id, const int32_t* ids, const float*, uint32_t nc) -> std::pair<bool, int32_t> {
            int32_t top0 = nc > 0 ? ids[0] : 0;
            return {draft_id >= 0 && draft_id == top0, top0};
        });
    CHECK(!topk_out.empty() && topk_out[0] == after_snap[1], "e2e topk speculative verify matches greedy");

    // 6. DFlash-2 desync fallback to N-gram + automatic resync after sliding_window tokens
    {
        StateSnapshot desync_snap = snap;
        desync_snap.dflash_valid = 0u;
        desync_snap.dflash_k.clear();
        desync_snap.dflash_v.clear();
        desync_snap.dflash_ring_pos.clear();

        // Build 40-token greedy reference starting from snap (> win=32 to trigger full DFlash resync)
        eng.restore_snapshot(snap);
        int32_t rt = after_snap[0];
        std::vector<int32_t> long_ref = {rt};
        for (int i = 1; i < 40; i++) {
            rt = eng.forward_token(rt, true);
            long_ref.push_back(rt);
        }

        // Restore without DFlash state -> starts desynced (N-gram fallback), injects tokens, then auto-resyncs DFlash-2!
        eng.restore_snapshot(desync_snap);
        eng.reset_stats();
        int32_t dt = long_ref[0];
        std::vector<int32_t> resync_gen = {dt};
        while (resync_gen.size() < long_ref.size()) {
            uint32_t rem = uint32_t(long_ref.size() - resync_gen.size());
            auto out = eng.forward_speculative_greedy(dt, std::min<uint32_t>(eng.max_spec_emit(), rem));
            CHECK(!out.empty(), "e2e desynced spec emitted >= 1 token");
            for (int32_t x : out) {
                resync_gen.push_back(x);
                dt = x;
            }
        }
        CHECK(resync_gen == long_ref, "e2e desynced N-gram fallback + DFlash-2 auto-resync matches greedy 100%");
        CHECK(eng.stats().mtp_drafted > 0, "e2e DFlash-2 resumed drafting after sliding_window tokens");
    }

    // 7. Synthetic long-context populate
    eng.reset();
    eng.populate_synthetic_context(128u);
    CHECK(eng.pos() == 128u, "e2e populate_synthetic_context sets pos=128");
    int32_t syn_next = eng.forward_token(5, true);
    CHECK(syn_next >= 0 && uint32_t(syn_next) < V, "e2e decode after synthetic context succeeds");

    printf("  e2e synthetic Muse+DFlash2 (4L+2L, B=1/B=8 graphs, snap, RAM/file sessions): OK\n");
    fs::remove_all(tmp_dir, ec);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        printf("SKIP test_muse_cuda (no CUDA GPU)\n");
        return 0;
    }
    cu::prealloc_cuda_scratch();
    printf("test_rmsnorm_and_softcap...\n");
    test_rmsnorm_and_softcap();
    printf("test_muse_attention_swa_and_global...\n");
    test_muse_attention_swa_and_global();
    printf("test_gemm_m16_and_wide_q4k...\n");
    test_gemm_m16_and_wide_q4k();
    printf("test_dflash2_kernels...\n");
    test_dflash2_kernels();
    printf("test_muse_engine_e2e_synthetic...\n");
    test_muse_engine_e2e_synthetic();
    if (g_failures == 0) printf("muse_cuda test: OK\n");
    else printf("muse_cuda test: %d FAILURES\n", g_failures);
    return g_failures ? 1 : 0;
}
