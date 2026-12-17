#pragma once
// fp32 CPU primitives: matmul (row-major weights, ggml [in,out] layout),
// activations, norms. Naive loops first; AVX2 versions replace the hot ones.

#include <cmath>
#include <cstdint>

namespace f8 {

// y[out] = W[out,in] * x[in]. W is contiguous [out][in] (ggml: dims {in,out}).
void gemv_f32(const float* w, const float* x, float* y, uint32_t out,
              uint32_t in);

// y[nc][out] = x[nc][in] * W^T for each column vector. W is [out][in].
void gemm_f32(const float* w, const float* x, float* y, uint32_t out,
              uint32_t in, uint32_t nc);

float dot_f32(const float* a, const float* b, uint32_t n);

void rmsnorm(const float* x, const float* weight, float* y, uint32_t dim,
             float eps);
void layernorm(const float* x, const float* weight, const float* bias,
               float* y, uint32_t dim, float eps);

inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
inline float silu(float x) { return x * sigmoid(x); }
inline float softplus(float x) { return x > 20.f ? x : logf(1.f + expf(x)); }

// in-place elementwise sigmoid on a buffer
void sigmoid_inplace(float* x, uint32_t n);
// out = silu(x), elementwise
void silu(const float* x, float* out, uint32_t n);
// out[i] = min(max(x[i], -lim), lim)
void clamp_inplace(float* x, uint32_t n, float lim);

}  // namespace f8
