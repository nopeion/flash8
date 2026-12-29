#pragma once
// Quantized weight dequantization and fused SIMD GEMV for all GGML types used
// by Qwen4-35B-A3B GGUF files:
//   F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_S.
//
// Weight layout follows GGML/GGUF: a 2D tensor with dims {in, out} has `out`
// contiguous rows, each of `in` quantized elements (row_bytes = row_nbytes).

#include "core/threadpool.hpp"

#include <cstddef>
#include <cstdint>

namespace f8 {

// Convert IEEE-754 binary16 / bfloat16 bit patterns to float32.
float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);
float bf16_to_fp32(uint16_t b);

// Bytes occupied by one row of `k` elements of `ggml_type`.
size_t row_nbytes(uint32_t ggml_type, uint32_t k);

// Exact dequantization of one row (`k` elements) into `dst[0..k)`.
void dequant_row(uint32_t ggml_type, const void* src, float* dst, uint32_t k);

// Fused dot product of one quantized row (`k` elements) against fp32 `x[0..k)`.
float vec_dot_q(uint32_t ggml_type, const void* w_row, const float* x, uint32_t k);

// y[r] = dot(W[r], x) for r in [0, out_rows). Runs on `pool` when non-null.
void gemv_q(uint32_t ggml_type, const void* W, const float* x, float* y,
            uint32_t out_rows, uint32_t in_cols, ThreadPool* pool = nullptr);

// Fused multi-expert CPU MoE evaluation for a batch of `n_exp` experts:
//   gate_exps[e], up_exps[e] : [ff, hidden] of gate_type / up_type
//   down_exps[e]             : [hidden, ff] of down_type
//   weights[i]               : routing weight of expert_ids[i]
// Writes weighted sum across all `n_exp` experts into `y_out[0..hidden)` (or
// adds into `y_out` when `accumulate` is true). Only 2 thread-pool barriers.
void moe_cpu_experts_fused(
    const uint32_t* expert_ids, const float* weights, uint32_t n_exp,
    const void* gate_exps, uint32_t gate_type,
    const void* up_exps, uint32_t up_type,
    const void* down_exps, uint32_t down_type,
    const float* x, float* y_out, uint32_t hidden, uint32_t ff,
    float* act_buf,  // [n_exp * ff]
    ThreadPool* pool = nullptr, bool accumulate = false);

// Batched multi-token CPU MoE evaluation (for fast prefill B=32..128 AND MTP verify B=3).
// Groups tasks by expert_id and unpacks each quantized weight row ONCE across up to
// 4 tokens simultaneously using AVX-512BW Q8_K integer SIMD!
struct CpuMoeTask {
    uint32_t expert_id;
    uint32_t tok_idx;
    float weight;
};

void moe_cpu_experts_batch(
    const CpuMoeTask* tasks, uint32_t n_tasks, uint32_t B,
    const void* gate_exps, uint32_t gate_type,
    const void* up_exps, uint32_t up_type,
    const void* down_exps, uint32_t down_type,
    const float* X, float* Y_out, uint32_t hidden, uint32_t ff,
    ThreadPool* pool = nullptr);

// Lookup tables exposed for CUDA mirror kernels.
extern const int8_t kIq4NlValues[16];
extern const uint32_t kIq3sGrid[512];

}  // namespace f8
