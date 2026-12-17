#include "ops/cpu/hc.hpp"

#include "ops/cpu/basic.hpp"

namespace f8 {

void hc_mix(const HcParams& p, const float* streams, HcScratch& sc,
            uint32_t hidden, float* mixed, float* inject) {
    const uint32_t hc = p.hc;
    const uint32_t hc_dim = hc * hidden;
    const float inv_hc = 1.f / float(hc);

    for (uint32_t s = 0; s < hc; s++)
        rmsnorm(streams + s * hidden, p.norm_w + s * hidden, sc.xn + s * hidden,
                hidden, p.eps);

    if (p.down_inject) {
        // one matmul feeds both: the low-rank rows, then the inject rows
        const uint32_t n_lo = p.low_rank;
        gemv_f32(p.down_inject, sc.xn, sc.lo, n_lo + hc, hc_dim);
        for (uint32_t i = 0; i < n_lo + hc; i++) sc.lo[i] *= inv_hc;
        if (inject)
            for (uint32_t s = 0; s < hc; s++) inject[s] = sc.lo[n_lo + s];
    } else {
        gemv_f32(p.down, sc.xn, sc.lo, p.low_rank, hc_dim);
        for (uint32_t i = 0; i < p.low_rank; i++) sc.lo[i] *= inv_hc;
        if (p.inject && inject) {
            gemv_f32(p.inject, sc.xn, inject, hc, hc_dim);
            for (uint32_t s = 0; s < hc; s++) inject[s] *= inv_hc;
        }
    }

    for (uint32_t i = 0; i < p.low_rank; i++) sc.lo[i] = silu(sc.lo[i]);
    gemv_f32(p.up, sc.lo, sc.gate, hc_dim, p.low_rank);

    // the first stream seeds the sum, the others accumulate into it
    const float* xn = sc.xn;
    const float* gate = sc.gate;
    for (uint32_t i = 0; i < hidden; i++) mixed[i] = xn[i] * sigmoid(gate[i]);
    for (uint32_t s = 1; s < hc; s++) {
        xn += hidden;
        gate += hidden;
        for (uint32_t i = 0; i < hidden; i++) mixed[i] += xn[i] * sigmoid(gate[i]);
    }
    for (uint32_t i = 0; i < hidden; i++) mixed[i] *= inv_hc;
}

void hc_combine(const float* streams_in, const float* block_out,
                const float* inject, uint32_t hc, uint32_t hidden,
                float* streams_out) {
    for (uint32_t s = 0; s < hc; s++) {
        // 2*sigmoid centres the weights on 1, so a zero injection is a plain add
        const float w = 2.f * sigmoid(inject[s]);
        const float* in = streams_in + s * hidden;
        float* out = streams_out + s * hidden;
        for (uint32_t i = 0; i < hidden; i++) out[i] = in[i] + block_out[i] * w;
    }
}

}  // namespace f8
