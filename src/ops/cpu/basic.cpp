#include "ops/cpu/basic.hpp"

#include <cmath>

namespace f8 {

void gemv_f32(const float* w, const float* x, float* y, uint32_t out,
              uint32_t in) {
    for (uint32_t o = 0; o < out; o++) {
        const float* row = w + size_t(o) * in;
        float acc = 0.f;
        for (uint32_t i = 0; i < in; i++) acc += row[i] * x[i];
        y[o] = acc;
    }
}

void gemm_f32(const float* w, const float* x, float* y, uint32_t out,
              uint32_t in, uint32_t nc) {
    for (uint32_t c = 0; c < nc; c++)
        gemv_f32(w, x + size_t(c) * in, y + size_t(c) * out, out, in);
}

float dot_f32(const float* a, const float* b, uint32_t n) {
    float acc = 0.f;
    for (uint32_t i = 0; i < n; i++) acc += a[i] * b[i];
    return acc;
}

void rmsnorm(const float* x, const float* weight, float* y, uint32_t dim,
             float eps) {
    float sq = 0.f;
    for (uint32_t i = 0; i < dim; i++) sq += x[i] * x[i];
    float inv = 1.f / std::sqrt(sq / float(dim) + eps);
    for (uint32_t i = 0; i < dim; i++)
        y[i] = x[i] * inv * (weight ? weight[i] : 1.f);
}

void layernorm(const float* x, const float* weight, const float* bias,
               float* y, uint32_t dim, float eps) {
    float mean = 0.f;
    for (uint32_t i = 0; i < dim; i++) mean += x[i];
    mean /= float(dim);
    float var = 0.f;
    for (uint32_t i = 0; i < dim; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= float(dim);
    float inv = 1.f / std::sqrt(var + eps);
    for (uint32_t i = 0; i < dim; i++) {
        float v = (x[i] - mean) * inv;
        y[i] = v * (weight ? weight[i] : 1.f) + (bias ? bias[i] : 0.f);
    }
}

void sigmoid_inplace(float* x, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) x[i] = sigmoid(x[i]);
}

void silu(const float* x, float* out, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) out[i] = silu(x[i]);
}

void clamp_inplace(float* x, uint32_t n, float lim) {
    for (uint32_t i = 0; i < n; i++) {
        if (x[i] > lim) x[i] = lim;
        else if (x[i] < -lim) x[i] = -lim;
    }
}

}  // namespace f8
