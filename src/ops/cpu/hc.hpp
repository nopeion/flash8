#pragma once
// Hyper-connection mixers of qwen4exp, fp32. The residual is `hc` parallel
// streams of `hidden`; each sublayer is wrapped by a mixer before it and a
// scatter after it.
//
// mix:     xn      = rmsnorm(stream_s) * norm_w_s        per stream, norm_w is (1 + w)
//          lo_inj  = (down_inject @ flatten(xn)) / hc    low_rank values, then hc
//          gate    = sigmoid(up @ silu(lo))
//          mixed   = mean over the streams of xn_s * sigmoid(gate_s)
// combine: streams[s] += block_out * 2*sigmoid(inject[s])
//
// The final head mixer has no inject rows: it returns the mixed stream only.

#include <cstdint>

namespace f8 {

struct HcParams {
    const float* norm_w;       // [hc*hidden], (1 + w)
    const float* up;           // [hc*hidden][low_rank]
    const float* down;         // [low_rank][hc*hidden]        (null when merged)
    const float* inject;       // [hc][hc*hidden]              (null when merged or a head mixer)
    const float* down_inject;  // [low_rank + hc][hc*hidden]   merged form, wins when set
    float eps = 1e-6f;
    uint32_t hc = 4;
    uint32_t low_rank = 256;
};

struct HcScratch {
    float* xn;    // [hc*hidden]
    float* lo;    // [low_rank + hc]
    float* gate;  // [hc*hidden]
};

// streams: [hc][hidden] in, mixed: [hidden] out. inject: [hc] out, may be null
// when the mixer has no inject rows.
void hc_mix(const HcParams& p, const float* streams, HcScratch& sc,
            uint32_t hidden, float* mixed, float* inject);

// streams_out[s] = streams_in[s] + block_out * 2*sigmoid(inject[s]); the
// streams may be updated in place.
void hc_combine(const float* streams_in, const float* block_out,
                const float* inject, uint32_t hc, uint32_t hidden,
                float* streams_out);

}  // namespace f8
