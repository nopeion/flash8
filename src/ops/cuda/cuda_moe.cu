#include "ops/cuda/cuda_common.cuh"

namespace f8::cu {

// ---- MoE Router, SiLU*Mul, Shared Gate, Vec Add, Argmax ---------------------

// Parallel 256-thread warp-shuffle MoE softmax + top-k router (exact lower-tid tie-breaking).
__device__ __forceinline__ void d_moe_route_row(const float* __restrict__ logits,
                                                uint32_t* __restrict__ top_idx,
                                                float* __restrict__ top_w,
                                                uint32_t n_experts, uint32_t k,
                                                bool norm_topk,
                                                float* sh_val, uint32_t* sh_idx,
                                                float& sh_mx, float& sh_inv,
                                                uint32_t& sh_win_tid) {
    if (n_experts == 0u || k == 0u) return;
    const uint32_t tid = threadIdx.x;   // 0..255
    const uint32_t wid = tid >> 5;      // 0..7
    const uint32_t lane = tid & 31u;

    if (n_experts <= 256u) {
        const float raw_v = (tid < n_experts) ? logits[tid] : -1e30f;
        const float v = isfinite(raw_v) ? raw_v : -1e30f;

        // 1. Block-wide max via warp shuffle + 8-float shared memory
        float wmax = v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            wmax = fmaxf(wmax, __shfl_down_sync(0xFFFFFFFFu, wmax, off));
        if (lane == 0u) sh_val[wid] = wmax;
        __syncthreads();
        if (wid == 0u) {
            float bm = (lane < 8u) ? sh_val[lane] : -1e30f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                bm = fmaxf(bm, __shfl_down_sync(0xFFFFFFFFu, bm, off));
            if (lane == 0u) sh_mx = bm;
        }
        __syncthreads();
        const float mx = sh_mx;

        // 2. Parallel exp + block-wide sum -> normalized probabilities in registers
        float p = (tid < n_experts) ? __expf(v - mx) : 0.0f;
        float wsum = warp_sum(p);
        if (lane == 0u) sh_val[wid] = wsum;
        __syncthreads();
        if (wid == 0u) {
            float bs = (lane < 8u) ? sh_val[lane] : 0.0f;
            bs = warp_sum(bs);
            if (lane == 0u) sh_inv = (bs > 0.0f && isfinite(bs)) ? (1.0f / bs) : 0.0f;
        }
        __syncthreads();
        p = (tid < n_experts) ? (p * sh_inv) : -2.0f;

        // 3. Top-k parallel argmax in registers (smaller tid wins exact ties)
        float topk_sum = 0.0f;
        for (uint32_t j = 0; j < k; j++) {
            float bv = p;
            uint32_t bi = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { sh_val[wid] = bv; sh_idx[wid] = bi; }
            __syncthreads();
            if (wid == 0u) {
                float cv = (lane < 8u) ? sh_val[lane] : -2.0f;
                uint32_t ci = (lane < 8u) ? sh_idx[lane] : 0xFFFFFFFFu;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, cv, off);
                    const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ci, off);
                    if (ov > cv || (ov == cv && oi < ci)) { cv = ov; ci = oi; }
                }
                if (lane == 0u) {
                    const uint32_t win_i = (cv >= 0.0f) ? ci : 0u;
                    const float win_v = (cv >= 0.0f) ? cv : 0.0f;
                    top_idx[j] = win_i;
                    top_w[j] = win_v;
                    topk_sum += win_v;
                    sh_win_tid = ci;
                }
            }
            __syncthreads();
            if (tid == sh_win_tid) p = -2.0f;
        }
        if (norm_topk && tid == 0u) {
            const float winv = (topk_sum > 0.0f) ? (1.0f / fmaxf(topk_sum, 1e-20f)) : 0.0f;
            for (uint32_t j = 0; j < k; j++) top_w[j] *= winv;
        }
        return;
    }

    // Generic parallel fallback for n_experts > 256 (zero extra global/shared memory).
    float lmax = -1e30f;
    for (uint32_t i = tid; i < n_experts; i += 256u) {
        const float lv = logits[i];
        if (isfinite(lv)) lmax = fmaxf(lmax, lv);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        lmax = fmaxf(lmax, __shfl_down_sync(0xFFFFFFFFu, lmax, off));
    if (lane == 0u) sh_val[wid] = lmax;
    __syncthreads();
    if (wid == 0u) {
        float bm = (lane < 8u) ? sh_val[lane] : -1e30f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            bm = fmaxf(bm, __shfl_down_sync(0xFFFFFFFFu, bm, off));
        if (lane == 0u) sh_mx = bm;
    }
    __syncthreads();
    const float mx = sh_mx;

    float lsum = 0.0f;
    for (uint32_t i = tid; i < n_experts; i += 256u) {
        const float lv = logits[i];
        lsum += isfinite(lv) ? __expf(lv - mx) : 0.0f;
    }
    lsum = warp_sum(lsum);
    if (lane == 0u) sh_val[wid] = lsum;
    __syncthreads();
    if (wid == 0u) {
        float bs = (lane < 8u) ? sh_val[lane] : 0.0f;
        bs = warp_sum(bs);
        if (lane == 0u) sh_inv = (bs > 0.0f && isfinite(bs)) ? (1.0f / bs) : 0.0f;
    }
    __syncthreads();
    const float inv = sh_inv;

    float topk_sum = 0.0f;
    for (uint32_t j = 0; j < k; j++) {
        float bv = -2.0f;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t i = tid; i < n_experts; i += 256u) {
            bool used = false;
            for (uint32_t m = 0; m < j; m++) {
                if (top_idx[m] == i) { used = true; break; }
            }
            if (!used) {
                const float lv = logits[i];
                const float pv = isfinite(lv) ? (__expf(lv - mx) * inv) : 0.0f;
                if (pv > bv || (pv == bv && i < bi)) { bv = pv; bi = i; }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sh_val[wid] = bv; sh_idx[wid] = bi; }
        __syncthreads();
        if (wid == 0u) {
            float cv = (lane < 8u) ? sh_val[lane] : -2.0f;
            uint32_t ci = (lane < 8u) ? sh_idx[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, cv, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ci, off);
                if (ov > cv || (ov == cv && oi < ci)) { cv = ov; ci = oi; }
            }
            if (lane == 0u) {
                const uint32_t win_i = (cv >= 0.0f) ? ci : 0u;
                const float win_v = (cv >= 0.0f) ? cv : 0.0f;
                top_idx[j] = win_i;
                top_w[j] = win_v;
                topk_sum += win_v;
            }
        }
        __syncthreads();
    }
    if (norm_topk && tid == 0u) {
        const float winv = 1.0f / fmaxf(topk_sum, 1e-20f);
        for (uint32_t j = 0; j < k; j++) top_w[j] *= winv;
    }
}

__global__ void k_moe_route(const float* __restrict__ logits,
                            uint32_t* __restrict__ top_idx,
                            float* __restrict__ top_w,
                            uint32_t n_experts, uint32_t k, bool norm_topk) {
    __shared__ float sh_val[8];
    __shared__ uint32_t sh_idx[8];
    __shared__ float sh_mx, sh_inv;
    __shared__ uint32_t sh_win_tid;
    d_moe_route_row(logits, top_idx, top_w, n_experts, k, norm_topk,
                    sh_val, sh_idx, sh_mx, sh_inv, sh_win_tid);
}

void launch_moe_route(const float* d_logits, uint32_t* d_top_idx, float* d_top_w,
                      uint32_t n_experts, uint32_t k, bool norm_topk,
                      cudaStream_t stream) {
    k_moe_route<<<1, 256, 0, stream>>>(d_logits, d_top_idx, d_top_w, n_experts, k, norm_topk);
}


__global__ void k_moe_route_batch(const float* __restrict__ logits,
                                  uint32_t* __restrict__ top_idx,
                                  float* __restrict__ top_w,
                                  uint32_t n_experts, uint32_t k, bool norm_topk) {
    const uint32_t t = blockIdx.x;
    __shared__ float sh_val[8];
    __shared__ uint32_t sh_idx[8];
    __shared__ float sh_mx, sh_inv;
    __shared__ uint32_t sh_win_tid;
    d_moe_route_row(logits + size_t(t) * n_experts,
                    top_idx + size_t(t) * k,
                    top_w + size_t(t) * k,
                    n_experts, k, norm_topk,
                    sh_val, sh_idx, sh_mx, sh_inv, sh_win_tid);
}

void launch_moe_route_batch(const float* d_logits, uint32_t* d_top_idx, float* d_top_w,
                            uint32_t n_experts, uint32_t k, bool norm_topk,
                            uint32_t B, cudaStream_t stream) {
    k_moe_route_batch<<<B, 256, 0, stream>>>(d_logits, d_top_idx, d_top_w, n_experts, k, norm_topk);
}


// ---- Fused 2-kernel batched GPU MoE hits + GPU Q8_0 KV quantizer ------------

__device__ __forceinline__ float d_warp_dot_iq3_s(const DBlockIq3S* wr, const float* x, uint32_t in_cols, uint32_t lane) {
    const uint32_t nb = in_cols >> 8;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const uint8_t sc_byte = wr[b].scales[ib32 >> 1];
        const float db = d * float(1 + 2 * ((ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0xF)));
        const uint8_t qh = wr[b].qh[ib32];
        const uint8_t* qs = wr[b].qs + ib32 * 8;
        const uint8_t sg = wr[b].signs[ib32 * 4 + l];
        const uint32_t g1 = c_iq3s_grid[qs[2 * l + 0] | ((uint32_t(qh) << (8 - 2 * l)) & 256u)];
        const uint32_t g2 = c_iq3s_grid[qs[2 * l + 1] | ((uint32_t(qh) << (7 - 2 * l)) & 256u)];
        const float* xl = x + size_t(b) * 256 + ib32 * 32 + l * 8;
        float4 x0 = *reinterpret_cast<const float4*>(xl);
        float4 x1 = *reinterpret_cast<const float4*>(xl + 4);
        float p = 0.0f;
        p = fmaf((sg & 0x01u) ? -x0.x : x0.x, float((g1 >>  0) & 0xFFu), p);
        p = fmaf((sg & 0x02u) ? -x0.y : x0.y, float((g1 >>  8) & 0xFFu), p);
        p = fmaf((sg & 0x04u) ? -x0.z : x0.z, float((g1 >> 16) & 0xFFu), p);
        p = fmaf((sg & 0x08u) ? -x0.w : x0.w, float((g1 >> 24) & 0xFFu), p);
        p = fmaf((sg & 0x10u) ? -x1.x : x1.x, float((g2 >>  0) & 0xFFu), p);
        p = fmaf((sg & 0x20u) ? -x1.y : x1.y, float((g2 >>  8) & 0xFFu), p);
        p = fmaf((sg & 0x40u) ? -x1.z : x1.z, float((g2 >> 16) & 0xFFu), p);
        p = fmaf((sg & 0x80u) ? -x1.w : x1.w, float((g2 >> 24) & 0xFFu), p);
        acc = fmaf(db, p, acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float d_warp_dot_iq4_xs(const DBlockIq4Xs* wr, const float* x, uint32_t in_cols, uint32_t lane) {
    const uint32_t nb = in_cols >> 8;
    const int sub = lane >> 4;
    const int j = lane & 15;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const uint16_t sh = wr[b].scales_h;
        const float* xb = x + size_t(b) * 256;
        #pragma unroll
        for (int ib0 = 0; ib0 < 8; ib0 += 2) {
            const int ib = ib0 + sub;
            const int ls = ((wr[b].scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) |
                           (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * float(ls - 32);
            const uint8_t q = wr[b].qs[ib * 16 + j];
            const float p = float(c_iq4nl[q & 0xF]) * xb[ib * 32 + j] +
                            float(c_iq4nl[q >> 4])  * xb[ib * 32 + 16 + j];
            acc = fmaf(dl, p, acc);
        }
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float d_warp_dot_q4_k(const DBlockQ4_K* wr, const float* x, uint32_t in_cols, uint32_t lane) {
    const uint32_t nb = in_cols >> 8;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const float mn = d_half_to_float(wr[b].dmin);
        const uint8_t* sc_ptr = wr[b].scales;
        const uint8_t* qs = wr[b].qs;
        const float* xb = x + size_t(b) * 256;
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint8_t s1, m1, s2, m2;
            d_get_scale_min_k4(g * 2 + 0, sc_ptr, s1, m1);
            d_get_scale_min_k4(g * 2 + 1, sc_ptr, s2, m2);
            const uint8_t q = qs[g * 32 + lane];
            const float v1 = d * float(s1) * float(q & 0xF) - mn * float(m1);
            const float v2 = d * float(s2) * float(q >> 4) - mn * float(m2);
            acc = fmaf(v1, xb[g * 64 + lane], acc);
            acc = fmaf(v2, xb[g * 64 + 32 + lane], acc);
        }
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float d_warp_dot_q5_k(const DBlockQ5_K* wr, const float* x, uint32_t in_cols, uint32_t lane) {
    const uint32_t nb = in_cols >> 8;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const float mn = d_half_to_float(wr[b].dmin);
        const uint8_t* sc_ptr = wr[b].scales;
        const uint8_t h = wr[b].qh[lane];
        const uint8_t* qs = wr[b].qs;
        const float* xb = x + size_t(b) * 256u;
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            const int ib1 = g * 2;
            const int ib2 = ib1 + 1;
            uint8_t s1, m1, s2, m2;
            d_get_scale_min_k4(ib1, sc_ptr, s1, m1);
            d_get_scale_min_k4(ib2, sc_ptr, s2, m2);
            const uint8_t q = qs[g * 32 + lane];
            const int q1 = int(q & 0xFu) | (((int(h) >> ib1) & 1) << 4);
            const int q2 = int(q >> 4)   | (((int(h) >> ib2) & 1) << 4);
            const float v1 = d * float(s1) * float(q1) - mn * float(m1);
            const float v2 = d * float(s2) * float(q2) - mn * float(m2);
            acc = fmaf(v1, xb[g * 64 + lane], acc);
            acc = fmaf(v2, xb[g * 64 + 32 + lane], acc);
        }
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float d_warp_dot_dispatch(uint32_t type, const void* row_ptr, const float* x, uint32_t in_cols, uint32_t lane) {
    if (type == GGML_IQ3_S)  return d_warp_dot_iq3_s(static_cast<const DBlockIq3S*>(row_ptr), x, in_cols, lane);
    if (type == GGML_IQ4_XS) return d_warp_dot_iq4_xs(static_cast<const DBlockIq4Xs*>(row_ptr), x, in_cols, lane);
    if (type == GGML_Q5_K)   return d_warp_dot_q5_k(static_cast<const DBlockQ5_K*>(row_ptr), x, in_cols, lane);
    return d_warp_dot_q4_k(static_cast<const DBlockQ4_K*>(row_ptr), x, in_cols, lane);
}

// Fast Q8_1 + __dp4a warp dots for decode GPU MoE (IQ3_S, IQ4_XS, Q4_K; in_cols % 256 == 0).
__device__ __forceinline__ float d_warp_dot_iq3_s_q8_1(
    const DBlockIq3S* wr, const DBlockQ8_1* x_q8_1, uint32_t in_cols, uint32_t lane) {
    const uint32_t nb = in_cols >> 8;
    const uint32_t ib32 = lane >> 2;
    const uint32_t l = lane & 3u;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const uint8_t sc_byte = wr[b].scales[ib32 >> 1];
        const float db = d * float(1 + 2 * ((ib32 & 1u) ? (sc_byte >> 4) : (sc_byte & 0xFu)));
        const uint8_t qh = wr[b].qh[ib32];
        const uint8_t* qs = wr[b].qs + ib32 * 8u;
        const uint8_t sg = wr[b].signs[ib32 * 4u + l];
        const uint32_t g1 = __ldg(&c_iq3s_grid[qs[2 * l + 0] | ((uint32_t(qh) << (8 - 2 * l)) & 256u)]);
        const uint32_t g2 = __ldg(&c_iq3s_grid[qs[2 * l + 1] | ((uint32_t(qh) << (7 - 2 * l)) & 256u)]);
        const int32_t w0 = d_apply_sign4(g1, sg & 0xFu);
        const int32_t w1 = d_apply_sign4(g2, sg >> 4);
        const DBlockQ8_1* xb = x_q8_1 + b * 8u + ib32;
        const int32_t idot = __dp4a(w0, xb->qs[2 * l + 0], __dp4a(w1, xb->qs[2 * l + 1], 0));
        acc = fmaf(db * xb->d, float(idot), acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float d_warp_dot_iq4_xs_q8_1(
    const DBlockIq4Xs* wr, const DBlockQ8_1* x_q8_1, uint32_t in_cols, uint32_t lane) {
    const uint32_t nb = in_cols >> 8;
    const uint32_t sub = lane >> 3;     // 0..3
    const uint32_t k4 = lane & 7u;      // 0..7
    const bool hi = (k4 >= 4u);
    const uint32_t j0 = (k4 & 3u) * 4u;
    const uint32_t shift = hi ? 4u : 0u;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const uint16_t sh = wr[b].scales_h;
        #pragma unroll
        for (uint32_t ib0 = 0; ib0 < 8u; ib0 += 4u) {
            const uint32_t ib = ib0 + sub;
            const int ls = ((wr[b].scales_l[ib >> 1] >> (4 * (ib & 1u))) & 0xF) |
                           (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * float(ls - 32);
            const uint32_t q4 = *reinterpret_cast<const uint32_t*>(wr[b].qs + ib * 16u + j0);
            const uint32_t b0 = uint32_t(__ldg(&c_iq4nl[(q4 >> (shift +  0u)) & 0xFu])) & 0xFFu;
            const uint32_t b1 = uint32_t(__ldg(&c_iq4nl[(q4 >> (shift +  8u)) & 0xFu])) & 0xFFu;
            const uint32_t b2 = uint32_t(__ldg(&c_iq4nl[(q4 >> (shift + 16u)) & 0xFu])) & 0xFFu;
            const uint32_t b3 = uint32_t(__ldg(&c_iq4nl[(q4 >> (shift + 24u)) & 0xFu])) & 0xFFu;
            const int32_t wi = int32_t(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            const DBlockQ8_1* xb = x_q8_1 + b * 8u + ib;
            const int32_t idot = __dp4a(wi, xb->qs[k4], 0);
            acc = fmaf(dl * xb->d, float(idot), acc);
        }
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float d_warp_dot_q4_k_q8_1(
    const DBlockQ4_K* wr, const DBlockQ8_1* x_q8_1, uint32_t in_cols, uint32_t lane) {
    const uint32_t nb = in_cols >> 8;
    const uint32_t g = lane >> 3;   // 0..3
    const uint32_t j = lane & 7u;   // 0..7
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const float mn = d_half_to_float(wr[b].dmin);
        uint8_t s1, m1, s2, m2;
        d_get_scale_min_k4(int(g * 2u + 0u), wr[b].scales, s1, m1);
        d_get_scale_min_k4(int(g * 2u + 1u), wr[b].scales, s2, m2);
        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(wr[b].qs + g * 32u + j * 4u);
        const int32_t wl = int32_t(q4 & 0x0F0F0F0Fu);
        const int32_t wh = int32_t((q4 >> 4) & 0x0F0F0F0Fu);
        const DBlockQ8_1* x_lo = x_q8_1 + b * 8u + g * 2u;
        const DBlockQ8_1* x_hi = x_lo + 1;
        const int32_t il = __dp4a(wl, x_lo->qs[j], 0);
        const int32_t ih = __dp4a(wh, x_hi->qs[j], 0);
        acc = fmaf((d * float(s1)) * x_lo->d, float(il),
              fmaf((d * float(s2)) * x_hi->d, float(ih), acc));
        if (j == 0u) {
            acc = fmaf(-(mn * float(m1)), x_lo->s, fmaf(-(mn * float(m2)), x_hi->s, acc));
        }
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float d_warp_dot_q5_k_q8_1(
    const DBlockQ5_K* wr, const DBlockQ8_1* x_q8_1, uint32_t in_cols, uint32_t lane) {
    const uint32_t nb = in_cols >> 8;
    const uint32_t g = lane >> 3;   // 0..3
    const uint32_t j = lane & 7u;   // 0..7
    const uint32_t ib1 = g * 2u;
    const uint32_t ib2 = ib1 + 1u;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const float mn = d_half_to_float(wr[b].dmin);
        uint8_t s1, m1, s2, m2;
        d_get_scale_min_k4(int(ib1), wr[b].scales, s1, m1);
        d_get_scale_min_k4(int(ib2), wr[b].scales, s2, m2);
        const uint32_t qh4 = *reinterpret_cast<const uint32_t*>(wr[b].qh + j * 4u);
        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(wr[b].qs + g * 32u + j * 4u);
        const int32_t wl = int32_t((q4 & 0x0F0F0F0Fu) | (((qh4 >> ib1) & 0x01010101u) << 4));
        const int32_t wh = int32_t(((q4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> ib2) & 0x01010101u) << 4));
        const DBlockQ8_1* x_lo = x_q8_1 + b * 8u + ib1;
        const DBlockQ8_1* x_hi = x_lo + 1;
        const int32_t il = __dp4a(wl, x_lo->qs[j], 0);
        const int32_t ih = __dp4a(wh, x_hi->qs[j], 0);
        acc = fmaf((d * float(s1)) * x_lo->d, float(il),
              fmaf((d * float(s2)) * x_hi->d, float(ih), acc));
        if (j == 0u) {
            acc = fmaf(-(mn * float(m1)), x_lo->s, fmaf(-(mn * float(m2)), x_hi->s, acc));
        }
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float d_warp_dot_q8_1_dispatch(
    uint32_t type, const void* row_ptr, const DBlockQ8_1* x_q8_1, uint32_t in_cols, uint32_t lane) {
    if (type == GGML_IQ3_S)  return d_warp_dot_iq3_s_q8_1(static_cast<const DBlockIq3S*>(row_ptr), x_q8_1, in_cols, lane);
    if (type == GGML_IQ4_XS) return d_warp_dot_iq4_xs_q8_1(static_cast<const DBlockIq4Xs*>(row_ptr), x_q8_1, in_cols, lane);
    if (type == GGML_Q5_K)   return d_warp_dot_q5_k_q8_1(static_cast<const DBlockQ5_K*>(row_ptr), x_q8_1, in_cols, lane);
    return d_warp_dot_q4_k_q8_1(static_cast<const DBlockQ4_K*>(row_ptr), x_q8_1, in_cols, lane);
}

// Warp-level Q8_1 store helper shared by fused MoE gu_silu + Q8_1 kernels.
__device__ __forceinline__ void d_warp_store_q8_1(float v, DBlockQ8_1* dst, uint32_t lane) {
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    int32_t qsum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    const uint32_t qb = uint32_t(int8_t(q)) & 0xFFu;
    const uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, qb, 1);
    const uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, qb, 2);
    const uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, qb, 3);
    if ((lane & 3u) == 0u) {
        dst->qs[lane >> 2] = int32_t(qb | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (lane == 0u) {
        dst->d = d;
        dst->s = d * float(qsum);
    }
}

// Fused gate/up + SiLU + Q8_1 quantizer (8 warps = 32 rows/CTA, eliminates d_act roundtrip + launch!).
__global__ void k_moe_hits_gu_silu_q8_1_dp4a(
    const uint8_t* __restrict__ d_pool, GpuHitBatch batch,
    uint32_t gate_type, size_t gate_bytes, size_t gate_row_b,
    uint32_t up_type, size_t up_row_b,
    const DBlockQ8_1* __restrict__ d_x_q8_1,
    DBlockQ8_1* __restrict__ d_act_q8_1,
    uint32_t hidden, uint32_t ff) {
    __shared__ float sh_act[32];
    const uint32_t r_base = blockIdx.x * 32u;
    const uint32_t ei = blockIdx.y;
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint8_t* ep = d_pool + batch.slot_off[ei];
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; k++) {
        const uint32_t r = r_base + wid * 4u + k;
        const float g = d_warp_dot_q8_1_dispatch(gate_type, ep + size_t(r) * gate_row_b, d_x_q8_1, hidden, lane);
        const float u = d_warp_dot_q8_1_dispatch(up_type, ep + gate_bytes + size_t(r) * up_row_b, d_x_q8_1, hidden, lane);
        if (lane == 0u) sh_act[wid * 4u + k] = d_silu(g) * u;
    }
    __syncthreads();
    if (wid == 0u) {
        d_warp_store_q8_1(sh_act[lane], &d_act_q8_1[size_t(ei) * (ff >> 5) + blockIdx.x], lane);
    }
}

__global__ void k_moe_hits_down_accum_dp4a(
    const uint8_t* __restrict__ d_pool, GpuHitBatch batch,
    size_t down_off_in_slot, uint32_t down_type, size_t down_row_b,
    const DBlockQ8_1* __restrict__ d_act_q8_1, float* __restrict__ d_sub_out,
    uint32_t hidden, uint32_t ff) {
    const uint32_t r = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (r >= hidden) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ff_nb = ff >> 5;
    float sum = 0.0f;
    for (uint32_t ei = 0; ei < batch.n_hits; ei++) {
        const uint8_t* dp = d_pool + batch.slot_off[ei] + down_off_in_slot + size_t(r) * down_row_b;
        const float v = d_warp_dot_q8_1_dispatch(down_type, dp, d_act_q8_1 + size_t(ei) * ff_nb, ff, lane);
        if (lane == 0u) sum = fmaf(batch.weight[ei], v, sum);
    }
    if (lane == 0u) d_sub_out[r] += sum;
}

__global__ void k_moe_hits_gate_up_silu(
    const uint8_t* __restrict__ d_pool, GpuHitBatch batch,
    uint32_t gate_type, size_t gate_bytes, size_t gate_row_b,
    uint32_t up_type, size_t up_row_b,
    const float* __restrict__ d_x, float* __restrict__ d_act,
    uint32_t hidden, uint32_t ff) {
    const uint32_t gid = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    const uint32_t total = batch.n_hits * ff;
    if (gid >= total) return;
    const uint32_t ei = gid / ff;
    const uint32_t r = gid % ff;
    const uint32_t lane = threadIdx.x & 31;
    const uint8_t* ep = d_pool + batch.slot_off[ei];
    const float g = d_warp_dot_dispatch(gate_type, ep + size_t(r) * gate_row_b, d_x, hidden, lane);
    const float u = d_warp_dot_dispatch(up_type, ep + gate_bytes + size_t(r) * up_row_b, d_x, hidden, lane);
    if (lane == 0) d_act[gid] = d_silu(g) * u;
}

__global__ void k_moe_hits_down_accum(
    const uint8_t* __restrict__ d_pool, GpuHitBatch batch,
    size_t down_off_in_slot, uint32_t down_type, size_t down_row_b,
    const float* __restrict__ d_act, float* __restrict__ d_sub_out,
    uint32_t hidden, uint32_t ff) {
    const uint32_t r = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (r >= hidden) return;
    const uint32_t lane = threadIdx.x & 31;
    float sum = 0.0f;
    for (uint32_t ei = 0; ei < batch.n_hits; ei++) {
        const uint8_t* dp = d_pool + batch.slot_off[ei] + down_off_in_slot + size_t(r) * down_row_b;
        float v = d_warp_dot_dispatch(down_type, dp, d_act + size_t(ei) * ff, ff, lane);
        if (lane == 0) sum = fmaf(batch.weight[ei], v, sum);
    }
    if (lane == 0) d_sub_out[r] += sum;
}

void launch_moe_gpu_hits_fused(
    const uint8_t* d_pool, const GpuHitBatch& batch,
    uint32_t gate_type, size_t gate_bytes,
    uint32_t up_type, size_t up_bytes,
    uint32_t down_type,
    const float* d_x, float* d_act_buf, float* d_sub_out,
    uint32_t hidden, uint32_t ff, cudaStream_t stream,
    const void* d_X_q8_1_preq) {
    if (batch.n_hits == 0) return;
    const size_t g_rb = row_nbytes(gate_type, hidden);
    const size_t u_rb = row_nbytes(up_type, hidden);
    const size_t d_rb = row_nbytes(down_type, ff);
    const uint32_t total_ff = batch.n_hits * ff;
    const bool use_dp4a = (batch.n_hits <= 8u) &&
                          ((hidden & 255u) == 0u) && (hidden <= 8192u) &&
                          ((ff & 255u) == 0u) && (ff <= 512u);
    if (use_dp4a) {
        ensure_internal_scratch();
        const DBlockQ8_1* xq;
        if (d_X_q8_1_preq) {
            xq = static_cast<const DBlockQ8_1*>(d_X_q8_1_preq);
        } else {
            launch_quantize_q8_1(d_x, g_x_q8_1, hidden, 1u, stream);
            xq = g_x_q8_1;
        }
        dim3 gu_grid(ff >> 5, batch.n_hits);
        k_moe_hits_gu_silu_q8_1_dp4a<<<gu_grid, 256, 0, stream>>>(
            d_pool, batch, gate_type, gate_bytes, g_rb, up_type, u_rb,
            xq, g_act_q8_1, hidden, ff);
        k_moe_hits_down_accum_dp4a<<<(hidden + kWarpsPerBlock - 1) / kWarpsPerBlock,
                                     kWarpsPerBlock * 32, 0, stream>>>(
            d_pool, batch, gate_bytes + up_bytes, down_type, d_rb,
            g_act_q8_1, d_sub_out, hidden, ff);
        return;
    }
    k_moe_hits_gate_up_silu<<<(total_ff + kWarpsPerBlock - 1) / kWarpsPerBlock,
                              kWarpsPerBlock * 32, 0, stream>>>(
        d_pool, batch, gate_type, gate_bytes, g_rb, up_type, u_rb,
        d_x, d_act_buf, hidden, ff);
    k_moe_hits_down_accum<<<(hidden + kWarpsPerBlock - 1) / kWarpsPerBlock,
                            kWarpsPerBlock * 32, 0, stream>>>(
        d_pool, batch, gate_bytes + up_bytes, down_type, d_rb,
        d_act_buf, d_sub_out, hidden, ff);
}


__global__ void k_moe_batch_gu_silu(
    const uint8_t* __restrict__ d_pool,
    const uint32_t* __restrict__ task_tok, const size_t* __restrict__ task_off, uint32_t n_tasks,
    uint32_t gate_type, size_t gate_bytes, size_t gate_row_b,
    uint32_t up_type, size_t up_row_b,
    const float* __restrict__ d_X, float* __restrict__ d_act,
    uint32_t hidden, uint32_t ff) {
    const uint32_t gid = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    const uint32_t total = n_tasks * ff;
    if (gid >= total) return;
    const uint32_t ti = gid / ff;
    const uint32_t r = gid % ff;
    const uint32_t lane = threadIdx.x & 31;
    const uint8_t* ep = d_pool + task_off[ti];
    const float* xt = d_X + size_t(task_tok[ti]) * hidden;
    const float g = d_warp_dot_dispatch(gate_type, ep + size_t(r) * gate_row_b, xt, hidden, lane);
    const float u = d_warp_dot_dispatch(up_type, ep + gate_bytes + size_t(r) * up_row_b, xt, hidden, lane);
    if (lane == 0) d_act[gid] = d_silu(g) * u;
}

__global__ void k_moe_batch_down_accum(
    const uint8_t* __restrict__ d_pool,
    const uint32_t* __restrict__ tok_n_hits, const uint32_t* __restrict__ tok_task_id,
    const size_t* __restrict__ tok_slot_off, const float* __restrict__ tok_weight,
    size_t down_off_in_slot, uint32_t down_type, size_t down_row_b,
    const float* __restrict__ d_act, float* __restrict__ d_sub_out,
    uint32_t hidden, uint32_t ff) {
    const uint32_t r = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (r >= hidden) return;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t nh = tok_n_hits[t];
    if (nh == 0) return;
    float sum = 0.0f;
    for (uint32_t k = 0; k < nh; k++) {
        const uint32_t idx = t * 8 + k;
        const uint32_t tid = tok_task_id[idx];
        const uint8_t* dp = d_pool + tok_slot_off[idx] + down_off_in_slot + size_t(r) * down_row_b;
        float v = d_warp_dot_dispatch(down_type, dp, d_act + size_t(tid) * ff, ff, lane);
        if (lane == 0) sum = fmaf(tok_weight[idx], v, sum);
    }
    if (lane == 0) d_sub_out[size_t(t) * hidden + r] += sum;
}

void launch_moe_gpu_hits_batch(
    const uint8_t* d_pool,
    const uint32_t* d_task_tok, const size_t* d_task_off, uint32_t n_tasks,
    const uint32_t* d_tok_n_hits, const uint32_t* d_tok_task_id,
    const size_t* d_tok_slot_off, const float* d_tok_weight,
    uint32_t gate_type, size_t gate_bytes,
    uint32_t up_type, size_t up_bytes,
    uint32_t down_type,
    const float* d_X, float* d_act_buf, float* d_sub_out,
    uint32_t hidden, uint32_t ff, uint32_t B, cudaStream_t stream) {
    if (n_tasks == 0 || B == 0) return;
    const size_t g_rb = row_nbytes(gate_type, hidden);
    const size_t u_rb = row_nbytes(up_type, hidden);
    const size_t d_rb = row_nbytes(down_type, ff);
    const uint32_t total_ff = n_tasks * ff;
    k_moe_batch_gu_silu<<<(total_ff + kWarpsPerBlock - 1) / kWarpsPerBlock,
                          kWarpsPerBlock * 32, 0, stream>>>(
        d_pool, d_task_tok, d_task_off, n_tasks,
        gate_type, gate_bytes, g_rb, up_type, u_rb, d_X, d_act_buf, hidden, ff);
    dim3 grid((hidden + kWarpsPerBlock - 1) / kWarpsPerBlock, B);
    k_moe_batch_down_accum<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        d_pool, d_tok_n_hits, d_tok_task_id, d_tok_slot_off, d_tok_weight,
        gate_bytes + up_bytes, down_type, d_rb, d_act_buf, d_sub_out, hidden, ff);
}

__global__ void k_moe_small_gu_silu(
    const uint8_t* __restrict__ d_pool, GpuSmallHitBatch batch,
    uint32_t gate_type, size_t gate_bytes, size_t gate_row_b,
    uint32_t up_type, size_t up_row_b,
    const float* __restrict__ d_X, float* __restrict__ d_act,
    uint32_t hidden, uint32_t ff) {
    const uint32_t gid = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    const uint32_t total = batch.n_tasks * ff;
    if (gid >= total) return;
    const uint32_t ti = gid / ff;
    const uint32_t r = gid % ff;
    const uint32_t lane = threadIdx.x & 31;
    const uint8_t* ep = d_pool + batch.task_off[ti];
    const float* xt = d_X + size_t(batch.task_tok[ti]) * hidden;
    const float g = d_warp_dot_dispatch(gate_type, ep + size_t(r) * gate_row_b, xt, hidden, lane);
    const float u = d_warp_dot_dispatch(up_type, ep + gate_bytes + size_t(r) * up_row_b, xt, hidden, lane);
    if (lane == 0) d_act[gid] = d_silu(g) * u;
}

__global__ void k_moe_small_down_accum(
    const uint8_t* __restrict__ d_pool, GpuSmallHitBatch batch,
    size_t down_off_in_slot, uint32_t down_type, size_t down_row_b,
    const float* __restrict__ d_act, float* __restrict__ d_sub_out,
    uint32_t hidden, uint32_t ff) {
    const uint32_t r = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (r >= hidden) return;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t nh = batch.tok_n_hits[t];
    if (nh == 0) return;
    float sum = 0.0f;
    for (uint32_t k = 0; k < nh; k++) {
        const uint32_t idx = t * 8 + k;
        const uint32_t tid = batch.tok_tid[idx];
        const uint8_t* dp = d_pool + batch.tok_off[idx] + down_off_in_slot + size_t(r) * down_row_b;
        float v = d_warp_dot_dispatch(down_type, dp, d_act + size_t(tid) * ff, ff, lane);
        if (lane == 0) sum = fmaf(batch.tok_w[idx], v, sum);
    }
    if (lane == 0) d_sub_out[size_t(t) * hidden + r] += sum;
}

// Fused small-batch gate/up + SiLU + Q8_1 quantizer (8 warps = 32 rows/CTA).
__global__ void k_moe_small_gu_silu_q8_1_dp4a(
    const uint8_t* __restrict__ d_pool, GpuSmallHitBatch batch,
    uint32_t gate_type, size_t gate_bytes, size_t gate_row_b,
    uint32_t up_type, size_t up_row_b,
    const DBlockQ8_1* __restrict__ d_X_q8_1,
    DBlockQ8_1* __restrict__ d_act_q8_1,
    uint32_t hidden, uint32_t ff) {
    __shared__ float sh_act[32];
    const uint32_t r_base = blockIdx.x * 32u;
    const uint32_t ti = blockIdx.y;
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint8_t* ep = d_pool + batch.task_off[ti];
    const DBlockQ8_1* xt = d_X_q8_1 + size_t(batch.task_tok[ti]) * (hidden >> 5);
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; k++) {
        const uint32_t r = r_base + wid * 4u + k;
        const float g = d_warp_dot_q8_1_dispatch(gate_type, ep + size_t(r) * gate_row_b, xt, hidden, lane);
        const float u = d_warp_dot_q8_1_dispatch(up_type, ep + gate_bytes + size_t(r) * up_row_b, xt, hidden, lane);
        if (lane == 0u) sh_act[wid * 4u + k] = d_silu(g) * u;
    }
    __syncthreads();
    if (wid == 0u) {
        d_warp_store_q8_1(sh_act[lane], &d_act_q8_1[size_t(ti) * (ff >> 5) + blockIdx.x], lane);
    }
}

__global__ void k_moe_small_down_accum_dp4a(
    const uint8_t* __restrict__ d_pool, GpuSmallHitBatch batch,
    size_t down_off_in_slot, uint32_t down_type, size_t down_row_b,
    const DBlockQ8_1* __restrict__ d_act_q8_1, float* __restrict__ d_sub_out,
    uint32_t hidden, uint32_t ff) {
    const uint32_t r = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (r >= hidden) return;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nh = batch.tok_n_hits[t];
    if (nh == 0u) return;
    const uint32_t ff_nb = ff >> 5;
    float sum = 0.0f;
    for (uint32_t k = 0; k < nh; k++) {
        const uint32_t idx = t * 8u + k;
        const uint32_t tid = batch.tok_tid[idx];
        const uint8_t* dp = d_pool + batch.tok_off[idx] + down_off_in_slot + size_t(r) * down_row_b;
        const float v = d_warp_dot_q8_1_dispatch(down_type, dp, d_act_q8_1 + size_t(tid) * ff_nb, ff, lane);
        if (lane == 0u) sum = fmaf(batch.tok_w[idx], v, sum);
    }
    if (lane == 0u) d_sub_out[size_t(t) * hidden + r] += sum;
}

void launch_moe_gpu_hits_small(
    const uint8_t* d_pool, const GpuSmallHitBatch& batch,
    uint32_t gate_type, size_t gate_bytes,
    uint32_t up_type, size_t up_bytes,
    uint32_t down_type,
    const float* d_X, float* d_act_buf, float* d_sub_out,
    uint32_t hidden, uint32_t ff, uint32_t B, cudaStream_t stream,
    const void* d_X_q8_1_preq) {
    if (batch.n_tasks == 0 || B == 0) return;
    const size_t g_rb = row_nbytes(gate_type, hidden);
    const size_t u_rb = row_nbytes(up_type, hidden);
    const size_t d_rb = row_nbytes(down_type, ff);
    const uint32_t total_ff = batch.n_tasks * ff;
    const bool use_dp4a = (B <= 8u) && (batch.n_tasks <= 64u) &&
                          ((hidden & 255u) == 0u) && (hidden <= 8192u) &&
                          ((ff & 255u) == 0u) && (ff <= 512u);
    if (use_dp4a) {
        ensure_internal_scratch();
        const DBlockQ8_1* xq;
        if (d_X_q8_1_preq) {
            xq = static_cast<const DBlockQ8_1*>(d_X_q8_1_preq);
        } else {
            launch_quantize_q8_1(d_X, g_x_q8_1, hidden, B, stream);
            xq = g_x_q8_1;
        }
        dim3 gu_grid(ff >> 5, batch.n_tasks);
        k_moe_small_gu_silu_q8_1_dp4a<<<gu_grid, 256, 0, stream>>>(
            d_pool, batch, gate_type, gate_bytes, g_rb, up_type, u_rb, xq, g_act_q8_1, hidden, ff);
        dim3 grid((hidden + kWarpsPerBlock - 1) / kWarpsPerBlock, B);
        k_moe_small_down_accum_dp4a<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
            d_pool, batch, gate_bytes + up_bytes, down_type, d_rb, g_act_q8_1, d_sub_out, hidden, ff);
        return;
    }
    k_moe_small_gu_silu<<<(total_ff + kWarpsPerBlock - 1) / kWarpsPerBlock,
                          kWarpsPerBlock * 32, 0, stream>>>(
        d_pool, batch, gate_type, gate_bytes, g_rb, up_type, u_rb, d_X, d_act_buf, hidden, ff);
    dim3 grid((hidden + kWarpsPerBlock - 1) / kWarpsPerBlock, B);
    k_moe_small_down_accum<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        d_pool, batch, gate_bytes + up_bytes, down_type, d_rb, d_act_buf, d_sub_out, hidden, ff);
}

// ---- Slot-Grouped Multi-Token GPU MoE (reads each shared VRAM expert ONCE, B <= 8) ----
// Templated on MaxM in {1, 4, 8} so B=1 and B<=4 keep tight register footprints & full occupancy.

template <uint32_t MaxM>
__device__ __forceinline__ void d_warp_dot_iq3_s_m(
    const DBlockIq3S* wr, const float* const* xp, uint32_t m, uint32_t in_cols,
    uint32_t lane, float* out) {
    const uint32_t nb = in_cols >> 8;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    float acc[MaxM];
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) acc[k] = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const uint8_t sc_byte = wr[b].scales[ib32 >> 1];
        const float db = d * float(1 + 2 * ((ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0xF)));
        const uint8_t qh = wr[b].qh[ib32];
        const uint8_t* qs = wr[b].qs + ib32 * 8;
        const uint8_t sg = wr[b].signs[ib32 * 4 + l];
        const uint32_t g1 = c_iq3s_grid[qs[2 * l + 0] | ((uint32_t(qh) << (8 - 2 * l)) & 256u)];
        const uint32_t g2 = c_iq3s_grid[qs[2 * l + 1] | ((uint32_t(qh) << (7 - 2 * l)) & 256u)];
        const float w0 = ((sg & 0x01u) ? -1.0f : 1.0f) * float((g1 >>  0) & 0xFFu);
        const float w1 = ((sg & 0x02u) ? -1.0f : 1.0f) * float((g1 >>  8) & 0xFFu);
        const float w2 = ((sg & 0x04u) ? -1.0f : 1.0f) * float((g1 >> 16) & 0xFFu);
        const float w3 = ((sg & 0x08u) ? -1.0f : 1.0f) * float((g1 >> 24) & 0xFFu);
        const float w4 = ((sg & 0x10u) ? -1.0f : 1.0f) * float((g2 >>  0) & 0xFFu);
        const float w5 = ((sg & 0x20u) ? -1.0f : 1.0f) * float((g2 >>  8) & 0xFFu);
        const float w6 = ((sg & 0x40u) ? -1.0f : 1.0f) * float((g2 >> 16) & 0xFFu);
        const float w7 = ((sg & 0x80u) ? -1.0f : 1.0f) * float((g2 >> 24) & 0xFFu);
        const uint32_t xoff = b * 256 + ib32 * 32 + l * 8;
        #pragma unroll
        for (uint32_t k = 0; k < MaxM; k++) {
            if (MaxM == 1u || k < m) {
                float4 x0 = *reinterpret_cast<const float4*>(xp[k] + xoff);
                float4 x1 = *reinterpret_cast<const float4*>(xp[k] + xoff + 4);
                float p = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w,
                          fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, w7 * x1.w)))))));
                acc[k] = fmaf(db, p, acc[k]);
            }
        }
    }
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) {
        if (MaxM == 1u || k < m) out[k] = warp_sum(acc[k]);
    }
}

template <uint32_t MaxM>
__device__ __forceinline__ void d_warp_dot_iq4_xs_m(
    const DBlockIq4Xs* wr, const float* const* xp, uint32_t m, uint32_t in_cols,
    uint32_t lane, float* out) {
    const uint32_t nb = in_cols >> 8;
    const int sub = lane >> 4;
    const int j = lane & 15;
    float acc[MaxM];
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) acc[k] = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const uint16_t sh = wr[b].scales_h;
        #pragma unroll
        for (int ib0 = 0; ib0 < 8; ib0 += 2) {
            const int ib = ib0 + sub;
            const int ls = ((wr[b].scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) |
                           (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * float(ls - 32);
            const uint8_t q = wr[b].qs[ib * 16 + j];
            const float v0 = dl * float(c_iq4nl[q & 0xF]);
            const float v1 = dl * float(c_iq4nl[q >> 4]);
            const uint32_t o0 = b * 256 + ib * 32 + j;
            const uint32_t o1 = o0 + 16;
            #pragma unroll
            for (uint32_t k = 0; k < MaxM; k++) {
                if (MaxM == 1u || k < m) acc[k] = fmaf(v0, xp[k][o0], fmaf(v1, xp[k][o1], acc[k]));
            }
        }
    }
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) {
        if (MaxM == 1u || k < m) out[k] = warp_sum(acc[k]);
    }
}

template <uint32_t MaxM>
__device__ __forceinline__ void d_warp_dot_q4_k_m(
    const DBlockQ4_K* wr, const float* const* xp, uint32_t m, uint32_t in_cols,
    uint32_t lane, float* out) {
    const uint32_t nb = in_cols >> 8;
    float acc[MaxM];
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) acc[k] = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const float mn = d_half_to_float(wr[b].dmin);
        const uint8_t* sc_ptr = wr[b].scales;
        const uint8_t* qs = wr[b].qs;
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint8_t s1, m1, s2, m2;
            d_get_scale_min_k4(g * 2 + 0, sc_ptr, s1, m1);
            d_get_scale_min_k4(g * 2 + 1, sc_ptr, s2, m2);
            const uint8_t q = qs[g * 32 + lane];
            const float v1 = d * float(s1) * float(q & 0xF) - mn * float(m1);
            const float v2 = d * float(s2) * float(q >> 4) - mn * float(m2);
            const uint32_t o1 = b * 256 + g * 64 + lane;
            const uint32_t o2 = o1 + 32;
            #pragma unroll
            for (uint32_t k = 0; k < MaxM; k++) {
                if (MaxM == 1u || k < m) acc[k] = fmaf(v1, xp[k][o1], fmaf(v2, xp[k][o2], acc[k]));
            }
        }
    }
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) {
        if (MaxM == 1u || k < m) out[k] = warp_sum(acc[k]);
    }
}

template <uint32_t MaxM>
__device__ __forceinline__ void d_warp_dot_q5_k_m(
    const DBlockQ5_K* wr, const float* const* xp, uint32_t m, uint32_t in_cols,
    uint32_t lane, float* out) {
    const uint32_t nb = in_cols >> 8;
    float acc[MaxM];
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) acc[k] = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const float mn = d_half_to_float(wr[b].dmin);
        const uint8_t* sc_ptr = wr[b].scales;
        const uint8_t h = wr[b].qh[lane];
        const uint8_t* qs = wr[b].qs;
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            const int ib1 = g * 2;
            const int ib2 = ib1 + 1;
            uint8_t s1, m1, s2, m2;
            d_get_scale_min_k4(ib1, sc_ptr, s1, m1);
            d_get_scale_min_k4(ib2, sc_ptr, s2, m2);
            const uint8_t q = qs[g * 32 + lane];
            const int q1 = int(q & 0xFu) | (((int(h) >> ib1) & 1) << 4);
            const int q2 = int(q >> 4)   | (((int(h) >> ib2) & 1) << 4);
            const float v1 = d * float(s1) * float(q1) - mn * float(m1);
            const float v2 = d * float(s2) * float(q2) - mn * float(m2);
            const uint32_t o1 = b * 256u + g * 64u + lane;
            const uint32_t o2 = o1 + 32u;
            #pragma unroll
            for (uint32_t k = 0; k < MaxM; k++) {
                if (MaxM == 1u || k < m) acc[k] = fmaf(v1, xp[k][o1], fmaf(v2, xp[k][o2], acc[k]));
            }
        }
    }
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) {
        if (MaxM == 1u || k < m) out[k] = warp_sum(acc[k]);
    }
}

template <uint32_t MaxM>
__device__ __forceinline__ void d_warp_dot_dispatch_m(
    uint32_t type, const void* row_ptr, const float* const* xp, uint32_t m,
    uint32_t in_cols, uint32_t lane, float* out) {
    if (type == GGML_IQ3_S)       d_warp_dot_iq3_s_m<MaxM>(static_cast<const DBlockIq3S*>(row_ptr), xp, m, in_cols, lane, out);
    else if (type == GGML_IQ4_XS) d_warp_dot_iq4_xs_m<MaxM>(static_cast<const DBlockIq4Xs*>(row_ptr), xp, m, in_cols, lane, out);
    else if (type == GGML_Q5_K)   d_warp_dot_q5_k_m<MaxM>(static_cast<const DBlockQ5_K*>(row_ptr), xp, m, in_cols, lane, out);
    else                          d_warp_dot_q4_k_m<MaxM>(static_cast<const DBlockQ4_K*>(row_ptr), xp, m, in_cols, lane, out);
}

template <uint32_t MaxM>
__global__ void k_moe_grouped_gu_silu(
    const uint8_t* __restrict__ d_pool, GpuGroupedHitBatch batch,
    uint32_t gate_type, size_t gate_bytes, size_t gate_row_b,
    uint32_t up_type, size_t up_row_b,
    const float* __restrict__ d_X, float* __restrict__ d_act,
    uint32_t hidden, uint32_t ff) {
    const uint32_t gid = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (gid >= batch.n_slots * ff) return;
    const uint32_t si = gid / ff;
    const uint32_t r = gid % ff;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t m = batch.slot_n_toks[si];
    const float* xp[MaxM];
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) {
        xp[k] = d_X + size_t((MaxM == 1u || k < m) ? batch.slot_tok[si * 8u + k] : 0u) * hidden;
    }
    const uint8_t* ep = d_pool + batch.slot_off[si];
    float gv[MaxM], uv[MaxM];
    d_warp_dot_dispatch_m<MaxM>(gate_type, ep + size_t(r) * gate_row_b, xp, m, hidden, lane, gv);
    d_warp_dot_dispatch_m<MaxM>(up_type, ep + gate_bytes + size_t(r) * up_row_b, xp, m, hidden, lane, uv);
    if (lane == 0) {
        #pragma unroll
        for (uint32_t k = 0; k < MaxM; k++) {
            if (MaxM == 1u || k < m) d_act[size_t(si * 8u + k) * ff + r] = d_silu(gv[k]) * uv[k];
        }
    }
}

template <uint32_t MaxM>
__global__ void k_moe_grouped_down_accum(
    const uint8_t* __restrict__ d_pool, GpuGroupedHitBatch batch,
    size_t down_off_in_slot, uint32_t down_type, size_t down_row_b,
    const float* __restrict__ d_act, float* __restrict__ d_sub_out,
    uint32_t hidden, uint32_t ff) {
    const uint32_t gid = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (gid >= batch.n_slots * hidden) return;
    const uint32_t si = gid / hidden;
    const uint32_t r = gid % hidden;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t m = batch.slot_n_toks[si];
    const float* ap[MaxM];
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) {
        ap[k] = d_act + size_t(si * 8u + ((MaxM == 1u || k < m) ? k : 0u)) * ff;
    }
    const uint8_t* dp = d_pool + batch.slot_off[si] + down_off_in_slot + size_t(r) * down_row_b;
    float dv[MaxM];
    d_warp_dot_dispatch_m<MaxM>(down_type, dp, ap, m, ff, lane, dv);
    if (lane == 0) {
        #pragma unroll
        for (uint32_t k = 0; k < MaxM; k++) {
            if (MaxM == 1u || k < m) {
                uint32_t tok = batch.slot_tok[si * 8u + k];
                atomicAdd(&d_sub_out[size_t(tok) * hidden + r], batch.slot_w[si * 8u + k] * dv[k]);
            }
        }
    }
}

template <uint32_t MaxM>
__device__ __forceinline__ void d_warp_dot_iq3_s_q8_1_m(
    const DBlockIq3S* wr, const DBlockQ8_1* const* xp, uint32_t m, uint32_t in_cols,
    uint32_t lane, float* out) {
    const uint32_t nb = in_cols >> 8;
    const uint32_t ib32 = lane >> 2;
    const uint32_t l = lane & 3u;
    float acc[MaxM];
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) acc[k] = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const uint8_t sc_byte = wr[b].scales[ib32 >> 1];
        const float db = d * float(1 + 2 * ((ib32 & 1u) ? (sc_byte >> 4) : (sc_byte & 0xFu)));
        const uint8_t qh = wr[b].qh[ib32];
        const uint8_t* qs = wr[b].qs + ib32 * 8u;
        const uint8_t sg = wr[b].signs[ib32 * 4u + l];
        const uint32_t g1 = __ldg(&c_iq3s_grid[qs[2 * l + 0] | ((uint32_t(qh) << (8 - 2 * l)) & 256u)]);
        const uint32_t g2 = __ldg(&c_iq3s_grid[qs[2 * l + 1] | ((uint32_t(qh) << (7 - 2 * l)) & 256u)]);
        const int32_t w0 = d_apply_sign4(g1, sg & 0xFu);
        const int32_t w1 = d_apply_sign4(g2, sg >> 4);
        const uint32_t x_blk = b * 8u + ib32;
        #pragma unroll
        for (uint32_t k = 0; k < MaxM; k++) {
            if (MaxM == 1u || k < m) {
                const DBlockQ8_1* xb = xp[k] + x_blk;
                const int32_t idot = __dp4a(w0, xb->qs[2 * l + 0], __dp4a(w1, xb->qs[2 * l + 1], 0));
                acc[k] = fmaf(db * xb->d, float(idot), acc[k]);
            }
        }
    }
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) {
        if (MaxM == 1u || k < m) out[k] = warp_sum(acc[k]);
    }
}

template <uint32_t MaxM>
__device__ __forceinline__ void d_warp_dot_iq4_xs_q8_1_m(
    const DBlockIq4Xs* wr, const DBlockQ8_1* const* xp, uint32_t m, uint32_t in_cols,
    uint32_t lane, float* out) {
    const uint32_t nb = in_cols >> 8;
    const uint32_t sub = lane >> 3;
    const uint32_t k4 = lane & 7u;
    const bool hi = (k4 >= 4u);
    const uint32_t j0 = (k4 & 3u) * 4u;
    const uint32_t shift = hi ? 4u : 0u;
    float acc[MaxM];
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) acc[k] = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const uint16_t sh = wr[b].scales_h;
        #pragma unroll
        for (uint32_t ib0 = 0; ib0 < 8u; ib0 += 4u) {
            const uint32_t ib = ib0 + sub;
            const int ls = ((wr[b].scales_l[ib >> 1] >> (4 * (ib & 1u))) & 0xF) |
                           (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * float(ls - 32);
            const uint32_t q4 = *reinterpret_cast<const uint32_t*>(wr[b].qs + ib * 16u + j0);
            const uint32_t b0 = uint32_t(__ldg(&c_iq4nl[(q4 >> (shift +  0u)) & 0xFu])) & 0xFFu;
            const uint32_t b1 = uint32_t(__ldg(&c_iq4nl[(q4 >> (shift +  8u)) & 0xFu])) & 0xFFu;
            const uint32_t b2 = uint32_t(__ldg(&c_iq4nl[(q4 >> (shift + 16u)) & 0xFu])) & 0xFFu;
            const uint32_t b3 = uint32_t(__ldg(&c_iq4nl[(q4 >> (shift + 24u)) & 0xFu])) & 0xFFu;
            const int32_t wi = int32_t(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            const uint32_t x_blk = b * 8u + ib;
            #pragma unroll
            for (uint32_t k = 0; k < MaxM; k++) {
                if (MaxM == 1u || k < m) {
                    const DBlockQ8_1* xb = xp[k] + x_blk;
                    const int32_t idot = __dp4a(wi, xb->qs[k4], 0);
                    acc[k] = fmaf(dl * xb->d, float(idot), acc[k]);
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) {
        if (MaxM == 1u || k < m) out[k] = warp_sum(acc[k]);
    }
}

template <uint32_t MaxM>
__device__ __forceinline__ void d_warp_dot_q4_k_q8_1_m(
    const DBlockQ4_K* wr, const DBlockQ8_1* const* xp, uint32_t m, uint32_t in_cols,
    uint32_t lane, float* out) {
    const uint32_t nb = in_cols >> 8;
    const uint32_t g = lane >> 3;
    const uint32_t j = lane & 7u;
    float acc[MaxM];
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) acc[k] = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const float mn = d_half_to_float(wr[b].dmin);
        uint8_t s1, m1, s2, m2;
        d_get_scale_min_k4(int(g * 2u + 0u), wr[b].scales, s1, m1);
        d_get_scale_min_k4(int(g * 2u + 1u), wr[b].scales, s2, m2);
        const float ds1 = d * float(s1);
        const float dm1 = mn * float(m1);
        const float ds2 = d * float(s2);
        const float dm2 = mn * float(m2);
        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(wr[b].qs + g * 32u + j * 4u);
        const int32_t wl = int32_t(q4 & 0x0F0F0F0Fu);
        const int32_t wh = int32_t((q4 >> 4) & 0x0F0F0F0Fu);
        const uint32_t x_blk = b * 8u + g * 2u;
        #pragma unroll
        for (uint32_t k = 0; k < MaxM; k++) {
            if (MaxM == 1u || k < m) {
                const DBlockQ8_1* x_lo = xp[k] + x_blk;
                const DBlockQ8_1* x_hi = x_lo + 1;
                const int32_t il = __dp4a(wl, x_lo->qs[j], 0);
                const int32_t ih = __dp4a(wh, x_hi->qs[j], 0);
                acc[k] = fmaf(ds1 * x_lo->d, float(il),
                         fmaf(ds2 * x_hi->d, float(ih), acc[k]));
                if (j == 0u) {
                    acc[k] = fmaf(-dm1, x_lo->s, fmaf(-dm2, x_hi->s, acc[k]));
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) {
        if (MaxM == 1u || k < m) out[k] = warp_sum(acc[k]);
    }
}

template <uint32_t MaxM>
__device__ __forceinline__ void d_warp_dot_q5_k_q8_1_m(
    const DBlockQ5_K* wr, const DBlockQ8_1* const* xp, uint32_t m, uint32_t in_cols,
    uint32_t lane, float* out) {
    const uint32_t nb = in_cols >> 8;
    const uint32_t g = lane >> 3;
    const uint32_t j = lane & 7u;
    const uint32_t ib1 = g * 2u;
    const uint32_t ib2 = ib1 + 1u;
    float acc[MaxM];
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) acc[k] = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const float mn = d_half_to_float(wr[b].dmin);
        uint8_t s1, m1, s2, m2;
        d_get_scale_min_k4(int(ib1), wr[b].scales, s1, m1);
        d_get_scale_min_k4(int(ib2), wr[b].scales, s2, m2);
        const float ds1 = d * float(s1);
        const float dm1 = mn * float(m1);
        const float ds2 = d * float(s2);
        const float dm2 = mn * float(m2);
        const uint32_t qh4 = *reinterpret_cast<const uint32_t*>(wr[b].qh + j * 4u);
        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(wr[b].qs + g * 32u + j * 4u);
        const int32_t wl = int32_t((q4 & 0x0F0F0F0Fu) | (((qh4 >> ib1) & 0x01010101u) << 4));
        const int32_t wh = int32_t(((q4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> ib2) & 0x01010101u) << 4));
        const uint32_t x_blk = b * 8u + ib1;
        #pragma unroll
        for (uint32_t k = 0; k < MaxM; k++) {
            if (MaxM == 1u || k < m) {
                const DBlockQ8_1* x_lo = xp[k] + x_blk;
                const DBlockQ8_1* x_hi = x_lo + 1;
                const int32_t il = __dp4a(wl, x_lo->qs[j], 0);
                const int32_t ih = __dp4a(wh, x_hi->qs[j], 0);
                acc[k] = fmaf(ds1 * x_lo->d, float(il),
                         fmaf(ds2 * x_hi->d, float(ih), acc[k]));
                if (j == 0u) {
                    acc[k] = fmaf(-dm1, x_lo->s, fmaf(-dm2, x_hi->s, acc[k]));
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) {
        if (MaxM == 1u || k < m) out[k] = warp_sum(acc[k]);
    }
}

template <uint32_t MaxM>
__device__ __forceinline__ void d_warp_dot_q8_1_dispatch_m(
    uint32_t type, const void* row_ptr, const DBlockQ8_1* const* xp, uint32_t m,
    uint32_t in_cols, uint32_t lane, float* out) {
    if (type == GGML_IQ3_S)       d_warp_dot_iq3_s_q8_1_m<MaxM>(static_cast<const DBlockIq3S*>(row_ptr), xp, m, in_cols, lane, out);
    else if (type == GGML_IQ4_XS) d_warp_dot_iq4_xs_q8_1_m<MaxM>(static_cast<const DBlockIq4Xs*>(row_ptr), xp, m, in_cols, lane, out);
    else if (type == GGML_Q5_K)   d_warp_dot_q5_k_q8_1_m<MaxM>(static_cast<const DBlockQ5_K*>(row_ptr), xp, m, in_cols, lane, out);
    else                          d_warp_dot_q4_k_q8_1_m<MaxM>(static_cast<const DBlockQ4_K*>(row_ptr), xp, m, in_cols, lane, out);
}

// Fused slot-grouped gate/up + SiLU + parallel multi-token Q8_1 quantizer (8 warps = 32 rows/CTA, B <= 8).
template <uint32_t MaxM>
__global__ void k_moe_grouped_gu_silu_q8_1_dp4a(
    const uint8_t* __restrict__ d_pool, GpuGroupedHitBatch batch,
    uint32_t gate_type, size_t gate_bytes, size_t gate_row_b,
    uint32_t up_type, size_t up_row_b,
    const DBlockQ8_1* __restrict__ d_X_q8_1,
    DBlockQ8_1* __restrict__ d_act_q8_1,
    uint32_t hidden, uint32_t ff) {
    __shared__ float sh_act[MaxM][32];
    const uint32_t si = blockIdx.y;
    const uint32_t m = batch.slot_n_toks[si];
    if (m == 0u) return;
    const uint32_t r_base = blockIdx.x * 32u;
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h_nb = hidden >> 5;
    const DBlockQ8_1* xp[MaxM];
    #pragma unroll
    for (uint32_t t = 0u; t < MaxM; t++) {
        xp[t] = d_X_q8_1 + size_t((MaxM == 1u || t < m) ? batch.slot_tok[si * 8u + t] : 0u) * h_nb;
    }
    const uint8_t* ep = d_pool + batch.slot_off[si];
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; k++) {
        const uint32_t r = r_base + wid * 4u + k;
        float gv[MaxM], uv[MaxM];
        d_warp_dot_q8_1_dispatch_m<MaxM>(gate_type, ep + size_t(r) * gate_row_b, xp, m, hidden, lane, gv);
        d_warp_dot_q8_1_dispatch_m<MaxM>(up_type, ep + gate_bytes + size_t(r) * up_row_b, xp, m, hidden, lane, uv);
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t t = 0u; t < MaxM; t++) {
                if (MaxM == 1u || t < m) sh_act[t][wid * 4u + k] = d_silu(gv[t]) * uv[t];
            }
        }
    }
    __syncthreads();
    if (wid < m && wid < MaxM) {
        d_warp_store_q8_1(sh_act[wid][lane],
                          &d_act_q8_1[size_t(si * 8u + wid) * (ff >> 5) + blockIdx.x], lane);
    }
}

template <uint32_t MaxM>
__global__ void k_moe_grouped_down_accum_dp4a(
    const uint8_t* __restrict__ d_pool, GpuGroupedHitBatch batch,
    size_t down_off_in_slot, uint32_t down_type, size_t down_row_b,
    const DBlockQ8_1* __restrict__ d_act_q8_1, float* __restrict__ d_sub_out,
    uint32_t hidden, uint32_t ff) {
    const uint32_t gid = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (gid >= batch.n_slots * hidden) return;
    const uint32_t si = gid / hidden;
    const uint32_t r = gid % hidden;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t m = batch.slot_n_toks[si];
    const uint32_t ff_nb = ff >> 5;
    const DBlockQ8_1* ap[MaxM];
    #pragma unroll
    for (uint32_t k = 0; k < MaxM; k++) {
        ap[k] = d_act_q8_1 + size_t(si * 8u + ((MaxM == 1u || k < m) ? k : 0u)) * ff_nb;
    }
    const uint8_t* dp = d_pool + batch.slot_off[si] + down_off_in_slot + size_t(r) * down_row_b;
    float dv[MaxM];
    d_warp_dot_q8_1_dispatch_m<MaxM>(down_type, dp, ap, m, ff, lane, dv);
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t k = 0; k < MaxM; k++) {
            if (MaxM == 1u || k < m) {
                const uint32_t tok = batch.slot_tok[si * 8u + k];
                atomicAdd(&d_sub_out[size_t(tok) * hidden + r], batch.slot_w[si * 8u + k] * dv[k]);
            }
        }
    }
}

void launch_moe_gpu_hits_grouped(
    const uint8_t* d_pool, const GpuGroupedHitBatch& batch,
    uint32_t gate_type, size_t gate_bytes,
    uint32_t up_type, size_t up_bytes,
    uint32_t down_type,
    const float* d_X, float* d_act_buf, float* d_sub_out,
    uint32_t hidden, uint32_t ff, cudaStream_t stream,
    const void* d_X_q8_1_preq, bool add_to_out) {
    // d_sub_out already holds shared-expert output in existing callers, so we always
    // accumulate via atomicAdd rather than zeroing when add_to_out defaults to false.
    (void)add_to_out;
    if (batch.n_slots == 0) return;
    const size_t g_rb = row_nbytes(gate_type, hidden);
    const size_t u_rb = row_nbytes(up_type, hidden);
    const size_t d_rb = row_nbytes(down_type, ff);
    const uint32_t total_ff = batch.n_slots * ff;
    const uint32_t total_h = batch.n_slots * hidden;
    uint32_t max_tok = 0u;
    uint32_t max_m = 1u;
    for (uint32_t si = 0; si < batch.n_slots && si < 64u; si++) {
        const uint32_t m = batch.slot_n_toks[si];
        if (m > max_m) max_m = m;
        for (uint32_t k = 0; k < m && k < 8u; k++) {
            const uint32_t tk = batch.slot_tok[si * 8u + k];
            if (tk > max_tok) max_tok = tk;
        }
    }
    const uint32_t B_used = max_tok + 1u;
    const bool use_dp4a = (batch.n_slots <= 64u) && (B_used <= 8u) &&
                          ((hidden & 255u) == 0u) && (hidden <= 8192u) &&
                          ((ff & 255u) == 0u) && (ff <= 512u);
    if (use_dp4a) {
        ensure_internal_scratch();
        const DBlockQ8_1* xq;
        if (d_X_q8_1_preq) {
            xq = static_cast<const DBlockQ8_1*>(d_X_q8_1_preq);
        } else {
            launch_quantize_q8_1(d_X, g_x_q8_1, hidden, B_used, stream);
            xq = g_x_q8_1;
        }
        dim3 gu_grid(ff >> 5, batch.n_slots);
        const uint32_t d_blocks = (total_h + kWarpsPerBlock - 1) / kWarpsPerBlock;
        if (max_m <= 1u) {
            k_moe_grouped_gu_silu_q8_1_dp4a<1><<<gu_grid, 256, 0, stream>>>(
                d_pool, batch, gate_type, gate_bytes, g_rb, up_type, u_rb, xq, g_act_q8_1, hidden, ff);
            k_moe_grouped_down_accum_dp4a<1><<<d_blocks, kWarpsPerBlock * 32, 0, stream>>>(
                d_pool, batch, gate_bytes + up_bytes, down_type, d_rb, g_act_q8_1, d_sub_out, hidden, ff);
        } else if (max_m <= 4u) {
            k_moe_grouped_gu_silu_q8_1_dp4a<4><<<gu_grid, 256, 0, stream>>>(
                d_pool, batch, gate_type, gate_bytes, g_rb, up_type, u_rb, xq, g_act_q8_1, hidden, ff);
            k_moe_grouped_down_accum_dp4a<4><<<d_blocks, kWarpsPerBlock * 32, 0, stream>>>(
                d_pool, batch, gate_bytes + up_bytes, down_type, d_rb, g_act_q8_1, d_sub_out, hidden, ff);
        } else {
            k_moe_grouped_gu_silu_q8_1_dp4a<8><<<gu_grid, 256, 0, stream>>>(
                d_pool, batch, gate_type, gate_bytes, g_rb, up_type, u_rb, xq, g_act_q8_1, hidden, ff);
            k_moe_grouped_down_accum_dp4a<8><<<d_blocks, kWarpsPerBlock * 32, 0, stream>>>(
                d_pool, batch, gate_bytes + up_bytes, down_type, d_rb, g_act_q8_1, d_sub_out, hidden, ff);
        }
        return;
    }
    const uint32_t gu_blocks = (total_ff + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const uint32_t d_blocks = (total_h + kWarpsPerBlock - 1) / kWarpsPerBlock;
    if (max_m <= 1u) {
        k_moe_grouped_gu_silu<1><<<gu_blocks, kWarpsPerBlock * 32, 0, stream>>>(
            d_pool, batch, gate_type, gate_bytes, g_rb, up_type, u_rb, d_X, d_act_buf, hidden, ff);
        k_moe_grouped_down_accum<1><<<d_blocks, kWarpsPerBlock * 32, 0, stream>>>(
            d_pool, batch, gate_bytes + up_bytes, down_type, d_rb, d_act_buf, d_sub_out, hidden, ff);
    } else if (max_m <= 4u) {
        k_moe_grouped_gu_silu<4><<<gu_blocks, kWarpsPerBlock * 32, 0, stream>>>(
            d_pool, batch, gate_type, gate_bytes, g_rb, up_type, u_rb, d_X, d_act_buf, hidden, ff);
        k_moe_grouped_down_accum<4><<<d_blocks, kWarpsPerBlock * 32, 0, stream>>>(
            d_pool, batch, gate_bytes + up_bytes, down_type, d_rb, d_act_buf, d_sub_out, hidden, ff);
    } else {
        k_moe_grouped_gu_silu<8><<<gu_blocks, kWarpsPerBlock * 32, 0, stream>>>(
            d_pool, batch, gate_type, gate_bytes, g_rb, up_type, u_rb, d_X, d_act_buf, hidden, ff);
        k_moe_grouped_down_accum<8><<<d_blocks, kWarpsPerBlock * 32, 0, stream>>>(
            d_pool, batch, gate_bytes + up_bytes, down_type, d_rb, d_act_buf, d_sub_out, hidden, ff);
    }
}

// ---- 100% GPU-Autonomous Device-Pointer Slot-Grouped MoE (slot == eid, B <= 8) ----

__global__ void k_moe_build_grouped_dp(
    const uint32_t* __restrict__ d_top_idx,
    const float* __restrict__ d_top_w,
    uint32_t B, uint32_t n_active, size_t exp_total_bytes,
    GpuGroupedHitBatch* __restrict__ batch_dp) {
    const uint32_t tid = threadIdx.x;  // 0..63
    const uint32_t total = B * n_active;
    __shared__ uint32_t sh_in_eid[64];
    __shared__ float    sh_in_w[64];
    __shared__ uint32_t sh_slot_eid[64];
    __shared__ uint8_t  sh_n_toks[64];
    __shared__ uint8_t  sh_tok[64 * 8];
    __shared__ float    sh_w[64 * 8];
    __shared__ uint32_t sh_n_slots;

    if (tid < total) {
        sh_in_eid[tid] = d_top_idx[tid];
        sh_in_w[tid]   = d_top_w[tid];
    }
    sh_n_toks[tid] = 0u;
    __syncthreads();

    if (tid == 0u) {
        uint32_t n_slots = 0u;
        for (uint32_t t = 0u; t < B; t++) {
            for (uint32_t k = 0u; k < n_active; k++) {
                const uint32_t idx = t * n_active + k;
                const uint32_t eid = sh_in_eid[idx];
                const float w      = sh_in_w[idx];
                uint32_t found = n_slots;
                for (uint32_t si = 0u; si < n_slots; si++) {
                    if (sh_slot_eid[si] == eid) { found = si; break; }
                }
                if (found == n_slots) {
                    if (n_slots >= 64u) continue;
                    sh_slot_eid[n_slots] = eid;
                    sh_n_toks[n_slots] = 0u;
                    n_slots++;
                }
                const uint8_t p = sh_n_toks[found];
                if (p < 8u) {
                    sh_tok[found * 8u + p] = uint8_t(t);
                    sh_w[found * 8u + p]   = w;
                    sh_n_toks[found] = uint8_t(p + 1u);
                }
            }
        }
        sh_n_slots = n_slots;
    }
    __syncthreads();

    const uint32_t n_slots = sh_n_slots;
    if (tid == 0u) batch_dp->n_slots = n_slots;
    if (tid < n_slots) {
        batch_dp->slot_off[tid]    = size_t(sh_slot_eid[tid]) * exp_total_bytes;
        batch_dp->slot_n_toks[tid] = sh_n_toks[tid];
        const uint32_t m = sh_n_toks[tid];
        for (uint32_t p = 0u; p < m; p++) {
            batch_dp->slot_tok[tid * 8u + p] = sh_tok[tid * 8u + p];
            batch_dp->slot_w[tid * 8u + p]   = sh_w[tid * 8u + p];
        }
    }
}

template <uint32_t MaxM>
__global__ void k_moe_grouped_gu_silu_q8_1_dp4a_dp(
    const uint8_t* __restrict__ d_pool,
    const GpuGroupedHitBatch* __restrict__ batch_dp,
    uint32_t gate_type, size_t gate_bytes, size_t gate_row_b,
    uint32_t up_type, size_t up_row_b,
    const DBlockQ8_1* __restrict__ d_X_q8_1,
    DBlockQ8_1* __restrict__ d_act_q8_1,
    uint32_t hidden, uint32_t ff) {
    const uint32_t si = blockIdx.x;
    if (si >= batch_dp->n_slots) return;
    const uint32_t m = batch_dp->slot_n_toks[si];
    if (m == 0u) return;

    __shared__ float sh_act[MaxM][32];
    const uint32_t r_base = blockIdx.y * 32u;
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h_nb = hidden >> 5;
    const DBlockQ8_1* xp[MaxM];
    #pragma unroll
    for (uint32_t t = 0u; t < MaxM; t++) {
        xp[t] = d_X_q8_1 + size_t((MaxM == 1u || t < m) ? batch_dp->slot_tok[si * 8u + t] : 0u) * h_nb;
    }
    const uint8_t* ep = d_pool + batch_dp->slot_off[si];
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; k++) {
        const uint32_t r = r_base + wid * 4u + k;
        float gv[MaxM], uv[MaxM];
        d_warp_dot_q8_1_dispatch_m<MaxM>(gate_type, ep + size_t(r) * gate_row_b, xp, m, hidden, lane, gv);
        d_warp_dot_q8_1_dispatch_m<MaxM>(up_type, ep + gate_bytes + size_t(r) * up_row_b, xp, m, hidden, lane, uv);
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t t = 0u; t < MaxM; t++) {
                if (MaxM == 1u || t < m) sh_act[t][wid * 4u + k] = d_silu(gv[t]) * uv[t];
            }
        }
    }
    __syncthreads();
    if (wid < m && wid < MaxM) {
        d_warp_store_q8_1(sh_act[wid][lane],
                          &d_act_q8_1[size_t(si * 8u + wid) * (ff >> 5) + blockIdx.y], lane);
    }
}

template <uint32_t MaxM>
__global__ void k_moe_grouped_down_accum_dp4a_dp(
    const uint8_t* __restrict__ d_pool,
    const GpuGroupedHitBatch* __restrict__ batch_dp,
    size_t down_off_in_slot, uint32_t down_type, size_t down_row_b,
    const DBlockQ8_1* __restrict__ d_act_q8_1, float* __restrict__ d_sub_out,
    uint32_t hidden, uint32_t ff) {
    const uint32_t si = blockIdx.y;
    if (si >= batch_dp->n_slots) return;
    const uint32_t r = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (r >= hidden) return;
    const uint32_t m = batch_dp->slot_n_toks[si];
    if (m == 0u) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ff_nb = ff >> 5;
    const DBlockQ8_1* ap[MaxM];
    #pragma unroll
    for (uint32_t k = 0u; k < MaxM; k++) {
        ap[k] = d_act_q8_1 + size_t(si * 8u + ((MaxM == 1u || k < m) ? k : 0u)) * ff_nb;
    }
    const uint8_t* dp = d_pool + batch_dp->slot_off[si] + down_off_in_slot + size_t(r) * down_row_b;
    float dv[MaxM];
    d_warp_dot_q8_1_dispatch_m<MaxM>(down_type, dp, ap, m, ff, lane, dv);
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t k = 0u; k < MaxM; k++) {
            if (MaxM == 1u || k < m) {
                const uint32_t tok = batch_dp->slot_tok[si * 8u + k];
                atomicAdd(&d_sub_out[size_t(tok) * hidden + r], batch_dp->slot_w[si * 8u + k] * dv[k]);
            }
        }
    }
}

template <uint32_t MaxM>
__global__ void k_moe_grouped_gu_silu_dp(
    const uint8_t* __restrict__ d_pool,
    const GpuGroupedHitBatch* __restrict__ batch_dp,
    uint32_t gate_type, size_t gate_bytes, size_t gate_row_b,
    uint32_t up_type, size_t up_row_b,
    const float* __restrict__ d_X, float* __restrict__ d_act,
    uint32_t hidden, uint32_t ff) {
    const uint32_t si = blockIdx.x;
    if (si >= batch_dp->n_slots) return;
    const uint32_t r = blockIdx.y * kWarpsPerBlock + (threadIdx.x >> 5);
    if (r >= ff) return;
    const uint32_t m = batch_dp->slot_n_toks[si];
    if (m == 0u) return;
    const uint32_t lane = threadIdx.x & 31u;
    const float* xp[MaxM];
    #pragma unroll
    for (uint32_t k = 0u; k < MaxM; k++) {
        xp[k] = d_X + size_t((MaxM == 1u || k < m) ? batch_dp->slot_tok[si * 8u + k] : 0u) * hidden;
    }
    const uint8_t* ep = d_pool + batch_dp->slot_off[si];
    float gv[MaxM], uv[MaxM];
    d_warp_dot_dispatch_m<MaxM>(gate_type, ep + size_t(r) * gate_row_b, xp, m, hidden, lane, gv);
    d_warp_dot_dispatch_m<MaxM>(up_type, ep + gate_bytes + size_t(r) * up_row_b, xp, m, hidden, lane, uv);
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t k = 0u; k < MaxM; k++) {
            if (MaxM == 1u || k < m) d_act[size_t(si * 8u + k) * ff + r] = d_silu(gv[k]) * uv[k];
        }
    }
}

template <uint32_t MaxM>
__global__ void k_moe_grouped_down_accum_dp(
    const uint8_t* __restrict__ d_pool,
    const GpuGroupedHitBatch* __restrict__ batch_dp,
    size_t down_off_in_slot, uint32_t down_type, size_t down_row_b,
    const float* __restrict__ d_act, float* __restrict__ d_sub_out,
    uint32_t hidden, uint32_t ff) {
    const uint32_t si = blockIdx.y;
    if (si >= batch_dp->n_slots) return;
    const uint32_t r = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (r >= hidden) return;
    const uint32_t m = batch_dp->slot_n_toks[si];
    if (m == 0u) return;
    const uint32_t lane = threadIdx.x & 31u;
    const float* ap[MaxM];
    #pragma unroll
    for (uint32_t k = 0u; k < MaxM; k++) {
        ap[k] = d_act + size_t(si * 8u + ((MaxM == 1u || k < m) ? k : 0u)) * ff;
    }
    const uint8_t* dp = d_pool + batch_dp->slot_off[si] + down_off_in_slot + size_t(r) * down_row_b;
    float dv[MaxM];
    d_warp_dot_dispatch_m<MaxM>(down_type, dp, ap, m, ff, lane, dv);
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t k = 0u; k < MaxM; k++) {
            if (MaxM == 1u || k < m) {
                const uint32_t tok = batch_dp->slot_tok[si * 8u + k];
                atomicAdd(&d_sub_out[size_t(tok) * hidden + r], batch_dp->slot_w[si * 8u + k] * dv[k]);
            }
        }
    }
}

void launch_moe_gpu_hits_grouped_dp(
    const uint8_t* d_pool,
    const uint32_t* d_top_idx, const float* d_top_w,
    uint32_t B, uint32_t n_active, size_t exp_total_bytes,
    uint32_t gate_type, size_t gate_bytes,
    uint32_t up_type, size_t up_bytes,
    uint32_t down_type,
    const float* d_X, float* d_act_buf, float* d_sub_out,
    uint32_t hidden, uint32_t ff, cudaStream_t stream,
    const void* d_X_q8_1_preq) {
    if (B == 0u || n_active == 0u || hidden == 0u || ff == 0u) return;
    const uint32_t max_slots = B * n_active;
    F8_CHECK(B <= 8u && max_slots <= 64u,
             "launch_moe_gpu_hits_grouped_dp: requires B <= 8 and B * n_active <= 64");
    ensure_internal_scratch();
    k_moe_build_grouped_dp<<<1, 64, 0, stream>>>(
        d_top_idx, d_top_w, B, n_active, exp_total_bytes, g_grouped_batch_dp);

    const size_t g_rb = row_nbytes(gate_type, hidden);
    const size_t u_rb = row_nbytes(up_type, hidden);
    const size_t d_rb = row_nbytes(down_type, ff);
    const bool use_dp4a = ((hidden & 255u) == 0u) && (hidden <= 8192u) &&
                          ((ff & 255u) == 0u) && (ff <= 512u);
    if (use_dp4a) {
        const DBlockQ8_1* xq;
        if (d_X_q8_1_preq) {
            xq = static_cast<const DBlockQ8_1*>(d_X_q8_1_preq);
        } else {
            launch_quantize_q8_1(d_X, g_x_q8_1, hidden, B, stream);
            xq = g_x_q8_1;
        }
        dim3 gu_grid(max_slots, ff >> 5);
        dim3 d_grid((hidden + kWarpsPerBlock - 1u) / kWarpsPerBlock, max_slots);
        if (B == 1u) {
            k_moe_grouped_gu_silu_q8_1_dp4a_dp<1><<<gu_grid, 256, 0, stream>>>(
                d_pool, g_grouped_batch_dp, gate_type, gate_bytes, g_rb, up_type, u_rb,
                xq, g_act_q8_1, hidden, ff);
            k_moe_grouped_down_accum_dp4a_dp<1><<<d_grid, kWarpsPerBlock * 32, 0, stream>>>(
                d_pool, g_grouped_batch_dp, gate_bytes + up_bytes, down_type, d_rb,
                g_act_q8_1, d_sub_out, hidden, ff);
        } else if (B <= 4u) {
            k_moe_grouped_gu_silu_q8_1_dp4a_dp<4><<<gu_grid, 256, 0, stream>>>(
                d_pool, g_grouped_batch_dp, gate_type, gate_bytes, g_rb, up_type, u_rb,
                xq, g_act_q8_1, hidden, ff);
            k_moe_grouped_down_accum_dp4a_dp<4><<<d_grid, kWarpsPerBlock * 32, 0, stream>>>(
                d_pool, g_grouped_batch_dp, gate_bytes + up_bytes, down_type, d_rb,
                g_act_q8_1, d_sub_out, hidden, ff);
        } else {
            k_moe_grouped_gu_silu_q8_1_dp4a_dp<8><<<gu_grid, 256, 0, stream>>>(
                d_pool, g_grouped_batch_dp, gate_type, gate_bytes, g_rb, up_type, u_rb,
                xq, g_act_q8_1, hidden, ff);
            k_moe_grouped_down_accum_dp4a_dp<8><<<d_grid, kWarpsPerBlock * 32, 0, stream>>>(
                d_pool, g_grouped_batch_dp, gate_bytes + up_bytes, down_type, d_rb,
                g_act_q8_1, d_sub_out, hidden, ff);
        }
        return;
    }
    dim3 gu_grid(max_slots, (ff + kWarpsPerBlock - 1u) / kWarpsPerBlock);
    dim3 d_grid((hidden + kWarpsPerBlock - 1u) / kWarpsPerBlock, max_slots);
    if (B == 1u) {
        k_moe_grouped_gu_silu_dp<1><<<gu_grid, kWarpsPerBlock * 32, 0, stream>>>(
            d_pool, g_grouped_batch_dp, gate_type, gate_bytes, g_rb, up_type, u_rb,
            d_X, d_act_buf, hidden, ff);
        k_moe_grouped_down_accum_dp<1><<<d_grid, kWarpsPerBlock * 32, 0, stream>>>(
            d_pool, g_grouped_batch_dp, gate_bytes + up_bytes, down_type, d_rb,
            d_act_buf, d_sub_out, hidden, ff);
    } else if (B <= 4u) {
        k_moe_grouped_gu_silu_dp<4><<<gu_grid, kWarpsPerBlock * 32, 0, stream>>>(
            d_pool, g_grouped_batch_dp, gate_type, gate_bytes, g_rb, up_type, u_rb,
            d_X, d_act_buf, hidden, ff);
        k_moe_grouped_down_accum_dp<4><<<d_grid, kWarpsPerBlock * 32, 0, stream>>>(
            d_pool, g_grouped_batch_dp, gate_bytes + up_bytes, down_type, d_rb,
            d_act_buf, d_sub_out, hidden, ff);
    } else {
        k_moe_grouped_gu_silu_dp<8><<<gu_grid, kWarpsPerBlock * 32, 0, stream>>>(
            d_pool, g_grouped_batch_dp, gate_type, gate_bytes, g_rb, up_type, u_rb,
            d_X, d_act_buf, hidden, ff);
        k_moe_grouped_down_accum_dp<8><<<d_grid, kWarpsPerBlock * 32, 0, stream>>>(
            d_pool, g_grouped_batch_dp, gate_bytes + up_bytes, down_type, d_rb,
            d_act_buf, d_sub_out, hidden, ff);
    }
}


// ---- Grouped-Slot WMMA Tensor Core GPU MoE for Prefill (16x128x32 tile) -----

__device__ __forceinline__ __half2 d_apply_half2_signs(__half2 h2, uint32_t s2) {
    uint32_t bits;
    memcpy(&bits, &h2, 4);
    bits ^= ((s2 & 1u) << 15) | ((s2 & 2u) << 30);
    __half2 out;
    memcpy(&out, &bits, 4);
    return out;
}

// 1-thread-per-row 32-element dequantizer: loads block scales/metadata ONCE per 32 elements.
// Alignment: IQ3_S (110B, even -> 2B-aligned uint16 loads), IQ4_XS (136B, qs@8 -> uint2 loads),
//            Q4_K (144B, qs@16 -> uint4 loads). Uses shared-memory LUTs for IQ3_S and IQ4_XS.
template <uint32_t QType>
__device__ __forceinline__ void d_dequant_32_moe(__half* dw32, const uint8_t* row_ptr,
                                                 uint32_t k0,
                                                 const uint32_t* s_iq3s_grid,
                                                 const float* s_iq4nl) {
    __half2* dw2 = reinterpret_cast<__half2*>(dw32);
    if constexpr (QType == GGML_IQ3_S) {
        const DBlockIq3S* blk = reinterpret_cast<const DBlockIq3S*>(row_ptr) + (k0 >> 8);
        const uint32_t ib32 = (k0 >> 5) & 7u;
        const float d = d_half_to_float(blk->d);
        const uint8_t sc_byte = blk->scales[ib32 >> 1];
        const float db = d * float(1 + 2 * ((ib32 & 1u) ? (sc_byte >> 4) : (sc_byte & 0xFu)));
        const uint32_t qh = uint32_t(blk->qh[ib32]);
        const uint16_t* qs16 = reinterpret_cast<const uint16_t*>(blk->qs + ib32 * 8u);
        const uint16_t* sg16 = reinterpret_cast<const uint16_t*>(blk->signs + ib32 * 4u);
        const uint32_t sg_all = uint32_t(sg16[0]) | (uint32_t(sg16[1]) << 16);

        #pragma unroll
        for (uint32_t l = 0u; l < 4u; l++) {
            const uint32_t q16 = uint32_t(qs16[l]);
            const uint32_t sg = sg_all >> (l * 8u);
            const uint32_t g1 = s_iq3s_grid[(q16 & 0xFFu) | ((qh << (8u - 2u * l)) & 256u)];
            const uint32_t g2 = s_iq3s_grid[(q16 >> 8)    | ((qh << (7u - 2u * l)) & 256u)];
            const __half2 h0 = __floats2half2_rn(db * float((g1 >>  0) & 0xFFu),
                                                 db * float((g1 >>  8) & 0xFFu));
            const __half2 h1 = __floats2half2_rn(db * float((g1 >> 16) & 0xFFu),
                                                 db * float((g1 >> 24) & 0xFFu));
            const __half2 h2 = __floats2half2_rn(db * float((g2 >>  0) & 0xFFu),
                                                 db * float((g2 >>  8) & 0xFFu));
            const __half2 h3 = __floats2half2_rn(db * float((g2 >> 16) & 0xFFu),
                                                 db * float((g2 >> 24) & 0xFFu));
            dw2[l * 4u + 0u] = d_apply_half2_signs(h0, sg);
            dw2[l * 4u + 1u] = d_apply_half2_signs(h1, sg >> 2);
            dw2[l * 4u + 2u] = d_apply_half2_signs(h2, sg >> 4);
            dw2[l * 4u + 3u] = d_apply_half2_signs(h3, sg >> 6);
        }
    } else if constexpr (QType == GGML_IQ4_XS) {
        const DBlockIq4Xs* blk = reinterpret_cast<const DBlockIq4Xs*>(row_ptr) + (k0 >> 8);
        const uint32_t ib = (k0 >> 5) & 7u;
        const float d = d_half_to_float(blk->d);
        const uint16_t sh = blk->scales_h;
        const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1u))) & 0xF) |
                       (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * float(ls - 32);
        // 16 bytes -> two 8B uint2 loads (qs is at offset 8 inside 136B block).
        const uint2 q_lo = *reinterpret_cast<const uint2*>(blk->qs + ib * 16u);
        const uint2 q_hi = *reinterpret_cast<const uint2*>(blk->qs + ib * 16u + 8u);
        const uint32_t words[4] = {q_lo.x, q_lo.y, q_hi.x, q_hi.y};
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; w++) {
            const uint32_t u = words[w];
            // Low nibbles -> elements 0..15; high nibbles -> elements 16..31.
            dw2[w * 2u + 0u] = __floats2half2_rn(
                dl * s_iq4nl[u & 0xFu],
                dl * s_iq4nl[(u >> 8) & 0xFu]);
            dw2[w * 2u + 1u] = __floats2half2_rn(
                dl * s_iq4nl[(u >> 16) & 0xFu],
                dl * s_iq4nl[(u >> 24) & 0xFu]);
            dw2[8u + w * 2u + 0u] = __floats2half2_rn(
                dl * s_iq4nl[(u >> 4) & 0xFu],
                dl * s_iq4nl[(u >> 12) & 0xFu]);
            dw2[8u + w * 2u + 1u] = __floats2half2_rn(
                dl * s_iq4nl[(u >> 20) & 0xFu],
                dl * s_iq4nl[(u >> 28) & 0xFu]);
        }
    } else if constexpr (QType == GGML_Q5_K) {
        // GGML_Q5_K: 176B (16B aligned), qh@16 (32B = 2x uint4), qs@48 (32B = 2x uint4).
        const DBlockQ5_K* blk = reinterpret_cast<const DBlockQ5_K*>(row_ptr) + (k0 >> 8);
        const uint32_t ib = (k0 >> 5) & 7u;
        const uint32_t g = ib >> 1;
        const bool is_hi = (ib & 1u) != 0u;
        uint8_t sc, mv;
        d_get_scale_min_k4(int(ib), blk->scales, sc, mv);
        const float ds = d_half_to_float(blk->d) * float(sc);
        const float dm = d_half_to_float(blk->dmin) * float(mv);
        const uint4* hp4 = reinterpret_cast<const uint4*>(blk->qh);
        const uint4 h0 = hp4[0];
        const uint4 h1 = hp4[1];
        const uint4* qp4 = reinterpret_cast<const uint4*>(blk->qs + g * 32u);
        const uint4 q0 = qp4[0];
        const uint4 q1 = qp4[1];
        const uint32_t qwords[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        const uint32_t hwords[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; w++) {
            const uint32_t s = is_hi ? (qwords[w] >> 4) : qwords[w];
            const uint32_t h = hwords[w] >> ib;
            const uint32_t v0 = (s & 0xFu)         | ((h & 1u) << 4);
            const uint32_t v1 = ((s >> 8) & 0xFu)  | (((h >> 8) & 1u) << 4);
            const uint32_t v2 = ((s >> 16) & 0xFu) | (((h >> 16) & 1u) << 4);
            const uint32_t v3 = ((s >> 24) & 0xFu) | (((h >> 24) & 1u) << 4);
            dw2[w * 2u + 0u] = __floats2half2_rn(
                fmaf(ds, float(v0), -dm),
                fmaf(ds, float(v1), -dm));
            dw2[w * 2u + 1u] = __floats2half2_rn(
                fmaf(ds, float(v2), -dm),
                fmaf(ds, float(v3), -dm));
        }
    } else {
        // GGML_Q4_K: 32 bytes -> two 16B uint4 loads (qs is at offset 16 inside 144B block).
        const DBlockQ4_K* blk = reinterpret_cast<const DBlockQ4_K*>(row_ptr) + (k0 >> 8);
        const uint32_t ib = (k0 >> 5) & 7u;
        const uint32_t g = ib >> 1;
        const bool is_hi = (ib & 1u) != 0u;
        uint8_t sc, mv;
        d_get_scale_min_k4(int(ib), blk->scales, sc, mv);
        const float ds = d_half_to_float(blk->d) * float(sc);
        const float dm = d_half_to_float(blk->dmin) * float(mv);
        const uint4* qp4 = reinterpret_cast<const uint4*>(blk->qs + g * 32u);
        const uint4 q0 = qp4[0];
        const uint4 q1 = qp4[1];
        const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; w++) {
            const uint32_t s = is_hi ? (words[w] >> 4) : words[w];
            dw2[w * 2u + 0u] = __floats2half2_rn(
                fmaf(ds, float(s & 0xFu), -dm),
                fmaf(ds, float((s >> 8) & 0xFu), -dm));
            dw2[w * 2u + 1u] = __floats2half2_rn(
                fmaf(ds, float((s >> 16) & 0xFu), -dm),
                fmaf(ds, float((s >> 24) & 0xFu), -dm));
        }
    }
}

// 1-thread-per-row 32-element INT8 dequantizer for sm_80+ m16n8k32 MoE prefill (IQ3_S / IQ4_XS).
// Zero float conversions; packs 32 signed int8 weights directly into 8 uint32_t words.
template <uint32_t QType>
__device__ __forceinline__ void d_dequant_32_moe_i8(
    int8_t* dst32, float& out_scale, const uint8_t* row_ptr, uint32_t k0,
    const uint32_t* s_iq3s_grid, const int8_t* s_iq4nl_i8) {
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst32);
    if constexpr (QType == GGML_IQ3_S) {
        const DBlockIq3S* blk = reinterpret_cast<const DBlockIq3S*>(row_ptr) + (k0 >> 8);
        const uint32_t ib32 = (k0 >> 5) & 7u;
        const float d = d_half_to_float(blk->d);
        const uint8_t sc_byte = blk->scales[ib32 >> 1];
        out_scale = d * float(1 + 2 * ((ib32 & 1u) ? (sc_byte >> 4) : (sc_byte & 0xFu)));
        const uint32_t qh = uint32_t(blk->qh[ib32]);
        const uint16_t* qs16 = reinterpret_cast<const uint16_t*>(blk->qs + ib32 * 8u);
        const uint16_t* sg16 = reinterpret_cast<const uint16_t*>(blk->signs + ib32 * 4u);
        const uint32_t sg_all = uint32_t(sg16[0]) | (uint32_t(sg16[1]) << 16);
        #pragma unroll
        for (uint32_t l = 0u; l < 4u; l++) {
            const uint32_t q16 = uint32_t(qs16[l]);
            const uint32_t sg = sg_all >> (l * 8u);
            const uint32_t g1 = s_iq3s_grid[(q16 & 0xFFu) | ((qh << (8u - 2u * l)) & 256u)];
            const uint32_t g2 = s_iq3s_grid[(q16 >> 8)    | ((qh << (7u - 2u * l)) & 256u)];
            dst_u32[l * 2u + 0u] = uint32_t(d_apply_sign4(g1, sg));
            dst_u32[l * 2u + 1u] = uint32_t(d_apply_sign4(g2, sg >> 4));
        }
    } else if constexpr (QType == GGML_IQ4_XS) {
        const DBlockIq4Xs* blk = reinterpret_cast<const DBlockIq4Xs*>(row_ptr) + (k0 >> 8);
        const uint32_t ib = (k0 >> 5) & 7u;
        const float d = d_half_to_float(blk->d);
        const uint16_t sh = blk->scales_h;
        const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1u))) & 0xF) |
                       (((sh >> (2 * ib)) & 3) << 4);
        out_scale = d * float(ls - 32);
        const uint2 q_lo = *reinterpret_cast<const uint2*>(blk->qs + ib * 16u);
        const uint2 q_hi = *reinterpret_cast<const uint2*>(blk->qs + ib * 16u + 8u);
        const uint32_t words[4] = {q_lo.x, q_lo.y, q_hi.x, q_hi.y};
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; w++) {
            const uint32_t u = words[w];
            // Low nibbles -> elements 0..15; high nibbles -> elements 16..31.
            dst_u32[w] =
                (uint32_t(uint8_t(s_iq4nl_i8[(u >>  0) & 0xFu])) <<  0) |
                (uint32_t(uint8_t(s_iq4nl_i8[(u >>  8) & 0xFu])) <<  8) |
                (uint32_t(uint8_t(s_iq4nl_i8[(u >> 16) & 0xFu])) << 16) |
                (uint32_t(uint8_t(s_iq4nl_i8[(u >> 24) & 0xFu])) << 24);
            dst_u32[4u + w] =
                (uint32_t(uint8_t(s_iq4nl_i8[(u >>  4) & 0xFu])) <<  0) |
                (uint32_t(uint8_t(s_iq4nl_i8[(u >> 12) & 0xFu])) <<  8) |
                (uint32_t(uint8_t(s_iq4nl_i8[(u >> 20) & 0xFu])) << 16) |
                (uint32_t(uint8_t(s_iq4nl_i8[(u >> 28) & 0xFu])) << 24);
        }
    }
}

// Upgraded M=16, N=128, K=32 Gate+Up+SiLU:
//   - sm_80+ INT8 Tensor Core m16n8k32 for IQ3_S/IQ4_XS (~11.6 KB SMEM, zero sOut epilogue)
//   - FP16 WMMA fallback for Q4_K or __CUDA_ARCH__ < 800
template <uint32_t GateType, uint32_t UpType, bool UseDpCount>
__global__ void k_moe_wmma_gu_silu(
    const uint8_t* __restrict__ d_weight_base,
    const size_t* __restrict__ d_slot_off,
    const MoeWmmaTile* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_n_tiles,
    const uint32_t* __restrict__ d_sorted_toks,
    size_t gate_bytes, size_t g_rb, size_t u_rb,
    const float* __restrict__ d_X, float* __restrict__ d_act_buf,
    uint32_t hidden, uint32_t ff) {
    if constexpr (UseDpCount) {
        if (blockIdx.y >= *d_n_tiles) return;
    }
    const MoeWmmaTile tile = d_tiles[blockIdx.y];
    const uint32_t m_cnt = min(tile.m_cnt, 16u);
    if (m_cnt == 0u) return;
    const uint32_t r0 = blockIdx.x * 128u;
    const uint32_t tid = threadIdx.x;   // 0..127 (wy=0, wx=wid in 0..3)
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t xm = tid >> 3;         // 0..15
    const uint32_t xk = (tid & 7u) * 4u;  // 0, 4, ..., 28
    const uint32_t r_abs = r0 + tid;
    const bool valid_r = (r_abs < ff);
    const uint32_t tok_x = (xm < m_cnt) ? d_sorted_toks[tile.task_start + xm] : 0u;
    const uint8_t* ep = d_weight_base + d_slot_off[tile.slot_idx];
    const uint8_t* g_row = ep + size_t(r_abs) * g_rb;
    const uint8_t* u_row = ep + gate_bytes + size_t(r_abs) * u_rb;

    constexpr bool kUseIq3s = (GateType == GGML_IQ3_S || UpType == GGML_IQ3_S);
    constexpr bool kUseIq4xs = (GateType == GGML_IQ4_XS || UpType == GGML_IQ4_XS);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool kUseInt8Tc = (GateType != GGML_Q4_K && GateType != GGML_Q5_K &&
                                 UpType != GGML_Q4_K && UpType != GGML_Q5_K);
#else
    constexpr bool kUseInt8Tc = false;
#endif
    if constexpr (kUseInt8Tc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const uint32_t g = lane >> 2;  // 0..7
        const uint32_t t = lane & 3u;  // 0..3
        alignas(16) __shared__ int8_t sX[16][32];    //   512 B
        __shared__ float sX_sc[16];                  //    64 B
        alignas(16) __shared__ int8_t sWg[128][32];  // 4,096 B
        __shared__ float sWg_sc[128];                //   512 B
        alignas(16) __shared__ int8_t sWu[128][32];  // 4,096 B
        __shared__ float sWu_sc[128];                //   512 B
        __shared__ uint32_t s_iq3s_grid[kUseIq3s ? 512u : 1u];
        __shared__ int8_t   s_iq4nl_i8[kUseIq4xs ? 16u : 4u];

        if constexpr (kUseIq3s) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; i++) {
                s_iq3s_grid[tid + i * 128u] = __ldg(&c_iq3s_grid[tid + i * 128u]);
            }
        }
        if constexpr (kUseIq4xs) {
            if (tid < 16u) s_iq4nl_i8[tid] = __ldg(&c_iq4nl[tid]);
        }
        __syncthreads();

        float cg[4][4], cu[4][4];
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                cg[n][e] = 0.0f;
                cu[n][e] = 0.0f;
            }
        }

        for (uint32_t k0 = 0u; k0 < hidden; k0 += 32u) {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (xm < m_cnt) {
                v = *reinterpret_cast<const float4*>(d_X + size_t(tok_x) * hidden + k0 + xk);
            }
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            const float sc = amax * (1.0f / 127.0f);
            const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q0 = max(-127, min(127, __float2int_rn(v.x * inv_sc)));
            const int q1 = max(-127, min(127, __float2int_rn(v.y * inv_sc)));
            const int q2 = max(-127, min(127, __float2int_rn(v.z * inv_sc)));
            const int q3 = max(-127, min(127, __float2int_rn(v.w * inv_sc)));
            *reinterpret_cast<uint32_t*>(&sX[xm][xk]) =
                (uint32_t(q0) & 0xFFu) | ((uint32_t(q1) & 0xFFu) << 8) |
                ((uint32_t(q2) & 0xFFu) << 16) | ((uint32_t(q3) & 0xFFu) << 24);
            if ((tid & 7u) == 0u) sX_sc[xm] = sc;

            if (valid_r) {
                float gs, us;
                d_dequant_32_moe_i8<GateType>(&sWg[tid][0], gs, g_row, k0, s_iq3s_grid, s_iq4nl_i8);
                d_dequant_32_moe_i8<UpType>(&sWu[tid][0], us, u_row, k0, s_iq3s_grid, s_iq4nl_i8);
                sWg_sc[tid] = gs;
                sWu_sc[tid] = us;
            } else {
                uint4* dg4 = reinterpret_cast<uint4*>(&sWg[tid][0]);
                uint4* du4 = reinterpret_cast<uint4*>(&sWu[tid][0]);
                dg4[0] = make_uint4(0u, 0u, 0u, 0u);
                dg4[1] = make_uint4(0u, 0u, 0u, 0u);
                du4[0] = make_uint4(0u, 0u, 0u, 0u);
                du4[1] = make_uint4(0u, 0u, 0u, 0u);
                sWg_sc[tid] = 0.0f;
                sWu_sc[tid] = 0.0f;
            }
            __syncthreads();

            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[g][t * 4u]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX[g + 8u][t * 4u]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[g][16u + t * 4u]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX[g + 8u][16u + t * 4u]);
            const float xs0 = sX_sc[g];
            const float xs1 = sX_sc[g + 8u];
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                const uint32_t n_row = wid * 32u + uint32_t(n) * 8u;
                int32_t d0, d1, d2, d3;
                const uint32_t bg0 = *reinterpret_cast<const uint32_t*>(&sWg[n_row + g][t * 4u]);
                const uint32_t bg1 = *reinterpret_cast<const uint32_t*>(&sWg[n_row + g][16u + t * 4u]);
                d_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, bg0, bg1);
                const float gws0 = sWg_sc[n_row + t * 2u + 0u];
                const float gws1 = sWg_sc[n_row + t * 2u + 1u];
                cg[n][0] = fmaf(float(d0), xs0 * gws0, cg[n][0]);
                cg[n][1] = fmaf(float(d1), xs0 * gws1, cg[n][1]);
                cg[n][2] = fmaf(float(d2), xs1 * gws0, cg[n][2]);
                cg[n][3] = fmaf(float(d3), xs1 * gws1, cg[n][3]);

                const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&sWu[n_row + g][t * 4u]);
                const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&sWu[n_row + g][16u + t * 4u]);
                d_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, bu0, bu1);
                const float uws0 = sWu_sc[n_row + t * 2u + 0u];
                const float uws1 = sWu_sc[n_row + t * 2u + 1u];
                cu[n][0] = fmaf(float(d0), xs0 * uws0, cu[n][0]);
                cu[n][1] = fmaf(float(d1), xs0 * uws1, cu[n][1]);
                cu[n][2] = fmaf(float(d2), xs1 * uws0, cu[n][2]);
                cu[n][3] = fmaf(float(d3), xs1 * uws1, cu[n][3]);
            }
            __syncthreads();
        }

        const uint32_t tm0 = g;
        const uint32_t tm1 = g + 8u;
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            const uint32_t rn0 = r0 + wid * 32u + uint32_t(n) * 8u + t * 2u;
            const uint32_t rn1 = rn0 + 1u;
            if (tm0 < m_cnt) {
                const size_t row_off = size_t(tile.task_start + tm0) * ff;
                if (rn0 < ff) d_act_buf[row_off + rn0] = d_silu(cg[n][0]) * cu[n][0];
                if (rn1 < ff) d_act_buf[row_off + rn1] = d_silu(cg[n][1]) * cu[n][1];
            }
            if (tm1 < m_cnt) {
                const size_t row_off = size_t(tile.task_start + tm1) * ff;
                if (rn0 < ff) d_act_buf[row_off + rn0] = d_silu(cg[n][2]) * cu[n][2];
                if (rn1 < ff) d_act_buf[row_off + rn1] = d_silu(cg[n][3]) * cu[n][3];
            }
        }
#endif
    } else {
        using namespace nvcuda::wmma;
        alignas(16) __shared__ __half sX[16][40];    //  1,280 B
        union AlignWgOut {
            __half sWg[128][40];                     // 10,240 B
            float  sOut[4][16][16];                  //  4,096 B (epilogue only)
        };
        alignas(16) __shared__ AlignWgOut u_wg_out;  // 10,240 B
        alignas(16) __shared__ __half sWu[128][40];  // 10,240 B
        __shared__ uint32_t s_iq3s_grid[kUseIq3s ? 512u : 1u];
        __shared__ float    s_iq4nl[kUseIq4xs ? 16u : 1u];

        if constexpr (kUseIq3s) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; i++) {
                s_iq3s_grid[tid + i * 128u] = __ldg(&c_iq3s_grid[tid + i * 128u]);
            }
        }
        if constexpr (kUseIq4xs) {
            if (tid < 16u) s_iq4nl[tid] = float(__ldg(&c_iq4nl[tid]));
        }
        if constexpr (kUseIq3s || kUseIq4xs) {
            __syncthreads();
        }

        fragment<accumulator, 16, 16, 16, float> cg[2], cu[2];
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            fill_fragment(cg[n], 0.0f);
            fill_fragment(cu[n], 0.0f);
        }

        for (uint32_t k0 = 0u; k0 < hidden; k0 += 32u) {
            if (xm < m_cnt) {
                const float4 v = *reinterpret_cast<const float4*>(
                    d_X + size_t(tok_x) * hidden + k0 + xk);
                __half2* dst2 = reinterpret_cast<__half2*>(&sX[xm][xk]);
                dst2[0] = __floats2half2_rn(v.x, v.y);
                dst2[1] = __floats2half2_rn(v.z, v.w);
            } else {
                *reinterpret_cast<uint2*>(&sX[xm][xk]) = make_uint2(0u, 0u);
            }

            if (valid_r) {
                d_dequant_32_moe<GateType>(&u_wg_out.sWg[tid][0], g_row, k0, s_iq3s_grid, s_iq4nl);
                d_dequant_32_moe<UpType>(&sWu[tid][0], u_row, k0, s_iq3s_grid, s_iq4nl);
            } else {
                uint4* dg4 = reinterpret_cast<uint4*>(&u_wg_out.sWg[tid][0]);
                uint4* du4 = reinterpret_cast<uint4*>(&sWu[tid][0]);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    dg4[j] = make_uint4(0u, 0u, 0u, 0u);
                    du4[j] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            fragment<matrix_a, 16, 16, 16, __half, row_major> a_frag[2];
            fragment<matrix_b, 16, 16, 16, __half, col_major> b0, b1;
            load_matrix_sync(a_frag[0], &sX[0][0], 40);
            load_matrix_sync(a_frag[1], &sX[0][16], 40);
            #pragma unroll
            for (int s = 0; s < 2; s++) {
                const int ks = s * 16;
                load_matrix_sync(b0, &u_wg_out.sWg[wid * 32u +  0u][ks], 40);
                load_matrix_sync(b1, &u_wg_out.sWg[wid * 32u + 16u][ks], 40);
                mma_sync(cg[0], a_frag[s], b0, cg[0]);
                mma_sync(cg[1], a_frag[s], b1, cg[1]);
                load_matrix_sync(b0, &sWu[wid * 32u +  0u][ks], 40);
                load_matrix_sync(b1, &sWu[wid * 32u + 16u][ks], 40);
                mma_sync(cu[0], a_frag[s], b0, cu[0]);
                mma_sync(cu[1], a_frag[s], b1, cu[1]);
            }
            __syncthreads();
        }

        // Epilogue: u_wg_out.sWg is dead after the final loop __syncthreads(); reuse for sOut.
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            float g_vals[8];
            store_matrix_sync(&u_wg_out.sOut[wid][0][0], cg[n], 16, mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const uint32_t idx = lane + uint32_t(i) * 32u;
                g_vals[i] = u_wg_out.sOut[wid][idx >> 4][idx & 15u];
            }
            __syncwarp();
            store_matrix_sync(&u_wg_out.sOut[wid][0][0], cu[n], 16, mem_row_major);
            __syncwarp();
            const uint32_t rn_base = r0 + wid * 32u + uint32_t(n) * 16u;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const uint32_t idx = lane + uint32_t(i) * 32u;
                const uint32_t tm = idx >> 4;
                const uint32_t ln = idx & 15u;
                const uint32_t rn = rn_base + ln;
                if (tm < m_cnt && rn < ff) {
                    d_act_buf[size_t(tile.task_start + tm) * ff + rn] =
                        d_silu(g_vals[i]) * u_wg_out.sOut[wid][tm][ln];
                }
            }
            __syncwarp();
        }
    }
}

// Upgraded M=16, N=128, K=32 Down + atomicAdd:
//   - sm_80+ INT8 Tensor Core m16n8k32 for IQ3_S/IQ4_XS (~7.4 KB SMEM, zero sOut epilogue)
//   - FP16 WMMA fallback for Q4_K or __CUDA_ARCH__ < 800
template <uint32_t DownType, bool UseDpCount>
__global__ void k_moe_wmma_down_accum(
    const uint8_t* __restrict__ d_weight_base,
    const size_t* __restrict__ d_slot_off,
    const MoeWmmaTile* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_n_tiles,
    const uint32_t* __restrict__ d_sorted_toks,
    const float* __restrict__ d_sorted_w,
    size_t down_off_in_slot, size_t d_rb,
    const float* __restrict__ d_act_buf, float* __restrict__ d_sub_out,
    uint32_t hidden, uint32_t ff) {
    if constexpr (UseDpCount) {
        if (blockIdx.y >= *d_n_tiles) return;
    }
    const MoeWmmaTile tile = d_tiles[blockIdx.y];
    const uint32_t m_cnt = min(tile.m_cnt, 16u);
    if (m_cnt == 0u) return;
    const uint32_t r0 = blockIdx.x * 128u;
    const uint32_t tid = threadIdx.x;   // 0..127 (wy=0, wx=wid in 0..3)
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t xm = tid >> 3;         // 0..15
    const uint32_t xk = (tid & 7u) * 4u;  // 0, 4, ..., 28
    const uint32_t r_abs = r0 + tid;
    const bool valid_r = (r_abs < hidden);
    const uint8_t* d_row = d_weight_base + d_slot_off[tile.slot_idx] +
                           down_off_in_slot + size_t(r_abs) * d_rb;

    constexpr bool kUseIq3s = (DownType == GGML_IQ3_S);
    constexpr bool kUseIq4xs = (DownType == GGML_IQ4_XS);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool kUseInt8Tc = (DownType != GGML_Q4_K && DownType != GGML_Q5_K);
#else
    constexpr bool kUseInt8Tc = false;
#endif
    if constexpr (kUseInt8Tc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const uint32_t g = lane >> 2;  // 0..7
        const uint32_t t = lane & 3u;  // 0..3
        alignas(16) __shared__ int8_t sX[16][32];   //   512 B
        __shared__ float sX_sc[16];                 //    64 B
        alignas(16) __shared__ int8_t sW[128][32];  // 4,096 B
        __shared__ float sW_sc[128];                //   512 B
        __shared__ uint32_t s_tok[16];              //    64 B
        __shared__ float    s_w[16];                //    64 B
        __shared__ uint32_t s_iq3s_grid[kUseIq3s ? 512u : 1u];
        __shared__ int8_t   s_iq4nl_i8[kUseIq4xs ? 16u : 4u];

        if (tid < m_cnt) {
            s_tok[tid] = d_sorted_toks[tile.task_start + tid];
            s_w[tid]   = d_sorted_w[tile.task_start + tid];
        }
        if constexpr (kUseIq3s) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; i++) {
                s_iq3s_grid[tid + i * 128u] = __ldg(&c_iq3s_grid[tid + i * 128u]);
            }
        }
        if constexpr (kUseIq4xs) {
            if (tid < 16u) s_iq4nl_i8[tid] = __ldg(&c_iq4nl[tid]);
        }
        __syncthreads();

        float cd[4][4];
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) cd[n][e] = 0.0f;
        }

        for (uint32_t k0 = 0u; k0 < ff; k0 += 32u) {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (xm < m_cnt) {
                v = *reinterpret_cast<const float4*>(
                    d_act_buf + size_t(tile.task_start + xm) * ff + k0 + xk);
            }
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            const float sc = amax * (1.0f / 127.0f);
            const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q0 = max(-127, min(127, __float2int_rn(v.x * inv_sc)));
            const int q1 = max(-127, min(127, __float2int_rn(v.y * inv_sc)));
            const int q2 = max(-127, min(127, __float2int_rn(v.z * inv_sc)));
            const int q3 = max(-127, min(127, __float2int_rn(v.w * inv_sc)));
            *reinterpret_cast<uint32_t*>(&sX[xm][xk]) =
                (uint32_t(q0) & 0xFFu) | ((uint32_t(q1) & 0xFFu) << 8) |
                ((uint32_t(q2) & 0xFFu) << 16) | ((uint32_t(q3) & 0xFFu) << 24);
            if ((tid & 7u) == 0u) sX_sc[xm] = sc;

            if (valid_r) {
                float ws;
                d_dequant_32_moe_i8<DownType>(&sW[tid][0], ws, d_row, k0, s_iq3s_grid, s_iq4nl_i8);
                sW_sc[tid] = ws;
            } else {
                uint4* dw4 = reinterpret_cast<uint4*>(&sW[tid][0]);
                dw4[0] = make_uint4(0u, 0u, 0u, 0u);
                dw4[1] = make_uint4(0u, 0u, 0u, 0u);
                sW_sc[tid] = 0.0f;
            }
            __syncthreads();

            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[g][t * 4u]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX[g + 8u][t * 4u]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[g][16u + t * 4u]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX[g + 8u][16u + t * 4u]);
            const float xs0 = sX_sc[g];
            const float xs1 = sX_sc[g + 8u];
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                const uint32_t n_row = wid * 32u + uint32_t(n) * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW[n_row + g][t * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW[n_row + g][16u + t * 4u]);
                int32_t d0, d1, d2, d3;
                d_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                const float ws0 = sW_sc[n_row + t * 2u + 0u];
                const float ws1 = sW_sc[n_row + t * 2u + 1u];
                cd[n][0] = fmaf(float(d0), xs0 * ws0, cd[n][0]);
                cd[n][1] = fmaf(float(d1), xs0 * ws1, cd[n][1]);
                cd[n][2] = fmaf(float(d2), xs1 * ws0, cd[n][2]);
                cd[n][3] = fmaf(float(d3), xs1 * ws1, cd[n][3]);
            }
            __syncthreads();
        }

        const uint32_t tm0 = g;
        const uint32_t tm1 = g + 8u;
        const uint32_t tok0 = (tm0 < m_cnt) ? s_tok[tm0] : 0u;
        const float    w0   = (tm0 < m_cnt) ? s_w[tm0]   : 0.0f;
        const uint32_t tok1 = (tm1 < m_cnt) ? s_tok[tm1] : 0u;
        const float    w1   = (tm1 < m_cnt) ? s_w[tm1]   : 0.0f;
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            const uint32_t rn0 = r0 + wid * 32u + uint32_t(n) * 8u + t * 2u;
            const uint32_t rn1 = rn0 + 1u;
            if (tm0 < m_cnt) {
                const size_t row_off = size_t(tok0) * hidden;
                if (rn0 < hidden) atomicAdd(&d_sub_out[row_off + rn0], w0 * cd[n][0]);
                if (rn1 < hidden) atomicAdd(&d_sub_out[row_off + rn1], w0 * cd[n][1]);
            }
            if (tm1 < m_cnt) {
                const size_t row_off = size_t(tok1) * hidden;
                if (rn0 < hidden) atomicAdd(&d_sub_out[row_off + rn0], w1 * cd[n][2]);
                if (rn1 < hidden) atomicAdd(&d_sub_out[row_off + rn1], w1 * cd[n][3]);
            }
        }
#endif
    } else {
        using namespace nvcuda::wmma;
        alignas(16) __shared__ __half sX[16][40];   //  1,280 B
        alignas(16) __shared__ __half sW[128][40];  // 10,240 B
        __shared__ float sOut[4][16][16];           //  4,096 B
        __shared__ uint32_t s_tok[16];              //     64 B
        __shared__ float    s_w[16];                //     64 B
        __shared__ uint32_t s_iq3s_grid[kUseIq3s ? 512u : 1u];
        __shared__ float    s_iq4nl[kUseIq4xs ? 16u : 1u];

        if (tid < m_cnt) {
            s_tok[tid] = d_sorted_toks[tile.task_start + tid];
            s_w[tid]   = d_sorted_w[tile.task_start + tid];
        }
        if constexpr (kUseIq3s) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; i++) {
                s_iq3s_grid[tid + i * 128u] = __ldg(&c_iq3s_grid[tid + i * 128u]);
            }
        }
        if constexpr (kUseIq4xs) {
            if (tid < 16u) s_iq4nl[tid] = float(__ldg(&c_iq4nl[tid]));
        }
        if constexpr (kUseIq3s || kUseIq4xs) {
            __syncthreads();
        }

        fragment<accumulator, 16, 16, 16, float> cd[2];
        fill_fragment(cd[0], 0.0f);
        fill_fragment(cd[1], 0.0f);

        for (uint32_t k0 = 0u; k0 < ff; k0 += 32u) {
            if (xm < m_cnt) {
                const float4 v = *reinterpret_cast<const float4*>(
                    d_act_buf + size_t(tile.task_start + xm) * ff + k0 + xk);
                __half2* dst2 = reinterpret_cast<__half2*>(&sX[xm][xk]);
                dst2[0] = __floats2half2_rn(v.x, v.y);
                dst2[1] = __floats2half2_rn(v.z, v.w);
            } else {
                *reinterpret_cast<uint2*>(&sX[xm][xk]) = make_uint2(0u, 0u);
            }

            if (valid_r) {
                d_dequant_32_moe<DownType>(&sW[tid][0], d_row, k0, s_iq3s_grid, s_iq4nl);
            } else {
                uint4* dw4 = reinterpret_cast<uint4*>(&sW[tid][0]);
                #pragma unroll
                for (int j = 0; j < 4; j++) dw4[j] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            fragment<matrix_a, 16, 16, 16, __half, row_major> a0;
            fragment<matrix_b, 16, 16, 16, __half, col_major> b0, b1;
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                load_matrix_sync(a0, &sX[0][ks], 40);
                load_matrix_sync(b0, &sW[wid * 32u +  0u][ks], 40);
                load_matrix_sync(b1, &sW[wid * 32u + 16u][ks], 40);
                mma_sync(cd[0], a0, b0, cd[0]);
                mma_sync(cd[1], a0, b1, cd[1]);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int n = 0; n < 2; n++) {
            store_matrix_sync(&sOut[wid][0][0], cd[n], 16, mem_row_major);
            __syncwarp();
            const uint32_t rn_base = r0 + wid * 32u + uint32_t(n) * 16u;
            #pragma unroll
            for (uint32_t idx = lane; idx < 256u; idx += 32u) {
                const uint32_t tm = idx >> 4;
                const uint32_t ln = idx & 15u;
                const uint32_t rn = rn_base + ln;
                if (tm < m_cnt && rn < hidden) {
                    atomicAdd(&d_sub_out[size_t(s_tok[tm]) * hidden + rn],
                              s_w[tm] * sOut[wid][tm][ln]);
                }
            }
            __syncwarp();
        }
    }
}

template <uint32_t GateType, uint32_t UpType, bool UseDpCount>
static void dispatch_wmma_gu_pair(
    const uint8_t* d_weight_base, const size_t* d_slot_off,
    const MoeWmmaTile* d_tiles, const uint32_t* d_n_tiles, uint32_t n_tiles,
    const uint32_t* d_sorted_toks,
    size_t gate_bytes, size_t g_rb, size_t u_rb,
    const float* d_X, float* d_act_buf,
    uint32_t hidden, uint32_t ff, cudaStream_t stream) {
    dim3 grid((ff + 127u) / 128u, n_tiles);
    k_moe_wmma_gu_silu<GateType, UpType, UseDpCount><<<grid, 128, 0, stream>>>(
        d_weight_base, d_slot_off, d_tiles, d_n_tiles, d_sorted_toks,
        gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff);
}

template <bool UseDpCount>
static void dispatch_wmma_moe_launch(
    const uint8_t* d_weight_base,
    const size_t* d_slot_off,
    const MoeWmmaTile* d_tiles, const uint32_t* d_n_tiles, uint32_t n_tiles,
    const uint32_t* d_sorted_toks, const float* d_sorted_w,
    uint32_t gate_type, size_t gate_bytes,
    uint32_t up_type, size_t up_bytes,
    uint32_t down_type,
    const float* d_X, float* d_act_buf, float* d_sub_out,
    uint32_t hidden, uint32_t ff, cudaStream_t stream) {
    const size_t g_rb = row_nbytes(gate_type, hidden);
    const size_t u_rb = row_nbytes(up_type, hidden);
    const size_t d_rb = row_nbytes(down_type, ff);

    if (gate_type == GGML_IQ3_S && up_type == GGML_IQ3_S) {
        dispatch_wmma_gu_pair<GGML_IQ3_S, GGML_IQ3_S, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else if (gate_type == GGML_IQ3_S && up_type == GGML_IQ4_XS) {
        dispatch_wmma_gu_pair<GGML_IQ3_S, GGML_IQ4_XS, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else if (gate_type == GGML_IQ3_S && up_type == GGML_Q4_K) {
        dispatch_wmma_gu_pair<GGML_IQ3_S, GGML_Q4_K, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else if (gate_type == GGML_IQ3_S && up_type == GGML_Q5_K) {
        dispatch_wmma_gu_pair<GGML_IQ3_S, GGML_Q5_K, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else if (gate_type == GGML_IQ4_XS && up_type == GGML_IQ3_S) {
        dispatch_wmma_gu_pair<GGML_IQ4_XS, GGML_IQ3_S, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else if (gate_type == GGML_IQ4_XS && up_type == GGML_IQ4_XS) {
        dispatch_wmma_gu_pair<GGML_IQ4_XS, GGML_IQ4_XS, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else if (gate_type == GGML_IQ4_XS && up_type == GGML_Q4_K) {
        dispatch_wmma_gu_pair<GGML_IQ4_XS, GGML_Q4_K, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else if (gate_type == GGML_IQ4_XS && up_type == GGML_Q5_K) {
        dispatch_wmma_gu_pair<GGML_IQ4_XS, GGML_Q5_K, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else if (gate_type == GGML_Q4_K && up_type == GGML_IQ3_S) {
        dispatch_wmma_gu_pair<GGML_Q4_K, GGML_IQ3_S, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else if (gate_type == GGML_Q4_K && up_type == GGML_IQ4_XS) {
        dispatch_wmma_gu_pair<GGML_Q4_K, GGML_IQ4_XS, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else if (gate_type == GGML_Q4_K && up_type == GGML_Q4_K) {
        dispatch_wmma_gu_pair<GGML_Q4_K, GGML_Q4_K, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else if (gate_type == GGML_Q4_K && up_type == GGML_Q5_K) {
        dispatch_wmma_gu_pair<GGML_Q4_K, GGML_Q5_K, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else if (gate_type == GGML_Q5_K && up_type == GGML_IQ3_S) {
        dispatch_wmma_gu_pair<GGML_Q5_K, GGML_IQ3_S, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else if (gate_type == GGML_Q5_K && up_type == GGML_IQ4_XS) {
        dispatch_wmma_gu_pair<GGML_Q5_K, GGML_IQ4_XS, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else if (gate_type == GGML_Q5_K && up_type == GGML_Q4_K) {
        dispatch_wmma_gu_pair<GGML_Q5_K, GGML_Q4_K, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else if (gate_type == GGML_Q5_K && up_type == GGML_Q5_K) {
        dispatch_wmma_gu_pair<GGML_Q5_K, GGML_Q5_K, UseDpCount>(d_weight_base, d_slot_off, d_tiles, d_n_tiles, n_tiles, d_sorted_toks, gate_bytes, g_rb, u_rb, d_X, d_act_buf, hidden, ff, stream);
    } else {
        F8_CHECK(false, "launch_moe_gpu_wmma_grouped: unsupported gate/up type");
    }

    const size_t down_off = gate_bytes + up_bytes;
    dim3 dgrid((hidden + 127u) / 128u, n_tiles);
    if (down_type == GGML_Q4_K) {
        k_moe_wmma_down_accum<GGML_Q4_K, UseDpCount><<<dgrid, 128, 0, stream>>>(
            d_weight_base, d_slot_off, d_tiles, d_n_tiles, d_sorted_toks, d_sorted_w,
            down_off, d_rb, d_act_buf, d_sub_out, hidden, ff);
    } else if (down_type == GGML_Q5_K) {
        k_moe_wmma_down_accum<GGML_Q5_K, UseDpCount><<<dgrid, 128, 0, stream>>>(
            d_weight_base, d_slot_off, d_tiles, d_n_tiles, d_sorted_toks, d_sorted_w,
            down_off, d_rb, d_act_buf, d_sub_out, hidden, ff);
    } else if (down_type == GGML_IQ4_XS) {
        k_moe_wmma_down_accum<GGML_IQ4_XS, UseDpCount><<<dgrid, 128, 0, stream>>>(
            d_weight_base, d_slot_off, d_tiles, d_n_tiles, d_sorted_toks, d_sorted_w,
            down_off, d_rb, d_act_buf, d_sub_out, hidden, ff);
    } else if (down_type == GGML_IQ3_S) {
        k_moe_wmma_down_accum<GGML_IQ3_S, UseDpCount><<<dgrid, 128, 0, stream>>>(
            d_weight_base, d_slot_off, d_tiles, d_n_tiles, d_sorted_toks, d_sorted_w,
            down_off, d_rb, d_act_buf, d_sub_out, hidden, ff);
    } else {
        F8_CHECK(false, "launch_moe_gpu_wmma_grouped: unsupported down type");
    }
}

void launch_moe_gpu_wmma_grouped(
    const uint8_t* d_weight_base,
    const size_t* d_slot_off,
    const MoeWmmaTile* d_tiles, uint32_t n_tiles,
    const uint32_t* d_sorted_toks, const float* d_sorted_w,
    uint32_t gate_type, size_t gate_bytes,
    uint32_t up_type, size_t up_bytes,
    uint32_t down_type,
    const float* d_X, float* d_act_buf, float* d_sub_out,
    uint32_t hidden, uint32_t ff, cudaStream_t stream) {
    if (n_tiles == 0u || hidden == 0u || ff == 0u) return;
    F8_CHECK((hidden & 255u) == 0u && (ff & 255u) == 0u,
             "launch_moe_gpu_wmma_grouped: hidden and ff must be multiples of 256");
    dispatch_wmma_moe_launch<false>(
        d_weight_base, d_slot_off, d_tiles, nullptr, n_tiles,
        d_sorted_toks, d_sorted_w, gate_type, gate_bytes, up_type, up_bytes,
        down_type, d_X, d_act_buf, d_sub_out, hidden, ff, stream);
}

// Lazy internal scratch for zero-sync GPU-autonomous WMMA prefill MoE (0 bytes on 8 GB GPUs).
static constexpr uint32_t kWmmaDpMaxTasks   = 8192u;
static constexpr uint32_t kWmmaDpMaxTiles   = 768u;
static constexpr uint32_t kWmmaDpMaxExperts = 256u;
static size_t*      g_wmma_dp_slot_off = nullptr;
static MoeWmmaTile* g_wmma_dp_tiles    = nullptr;
static uint32_t*    g_wmma_dp_ntiles   = nullptr;
static uint32_t*    g_wmma_dp_toks     = nullptr;
static float*       g_wmma_dp_w        = nullptr;

static bool g_wmma_dp_ready = false;

static void ensure_wmma_dp_scratch() {
    if (g_wmma_dp_ready) return;
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    try {
        cu_malloc_checked(&g_wmma_dp_slot_off, size_t(kWmmaDpMaxExperts) * sizeof(size_t),  "g_wmma_dp_slot_off");
        cu_malloc_checked(&g_wmma_dp_tiles,    size_t(kWmmaDpMaxTiles) * sizeof(MoeWmmaTile), "g_wmma_dp_tiles");
        cu_malloc_checked(&g_wmma_dp_ntiles,   sizeof(uint32_t),                             "g_wmma_dp_ntiles");
        cu_malloc_checked(&g_wmma_dp_toks,     size_t(kWmmaDpMaxTasks) * sizeof(uint32_t),   "g_wmma_dp_toks");
        cu_malloc_checked(&g_wmma_dp_w,        size_t(kWmmaDpMaxTasks) * sizeof(float),      "g_wmma_dp_w");
        g_wmma_dp_ready = true;
    } catch (...) {
        cf(g_wmma_dp_slot_off); cf(g_wmma_dp_tiles); cf(g_wmma_dp_ntiles);
        cf(g_wmma_dp_toks); cf(g_wmma_dp_w);
        throw;
    }
}

__global__ void k_moe_build_wmma_tiles_dp(
    const uint32_t* __restrict__ d_top_idx,
    const float* __restrict__ d_top_w,
    uint32_t n_tasks, uint32_t n_experts, uint32_t n_active,
    size_t exp_total_bytes,
    size_t* __restrict__ d_slot_off,
    MoeWmmaTile* __restrict__ d_tiles,
    uint32_t* __restrict__ d_n_tiles,
    uint32_t* __restrict__ d_sorted_toks,
    float* __restrict__ d_sorted_w) {
    __shared__ uint32_t s_cnt[kWmmaDpMaxExperts];
    __shared__ uint32_t s_off[kWmmaDpMaxExperts];
    __shared__ uint32_t s_tbase[kWmmaDpMaxExperts];
    __shared__ uint32_t s_cur[kWmmaDpMaxExperts];
    const uint32_t tid = threadIdx.x;  // 0..255

    s_cnt[tid] = 0u;
    __syncthreads();

    for (uint32_t i = tid; i < n_tasks; i += 256u) {
        atomicAdd(&s_cnt[d_top_idx[i]], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t off = 0u;
        uint32_t tb = 0u;
        for (uint32_t e = 0u; e < n_experts; e++) {
            const uint32_t c = s_cnt[e];
            s_off[e] = off;
            s_cur[e] = off;
            s_tbase[e] = tb;
            off += c;
            tb += (c + 15u) >> 4;
        }
        *d_n_tiles = min(tb, kWmmaDpMaxTiles);
    }
    __syncthreads();

    if (tid < n_experts) {
        const uint32_t e = tid;
        d_slot_off[e] = size_t(e) * exp_total_bytes;
        const uint32_t c = s_cnt[e];
        const uint32_t nt = (c + 15u) >> 4;
        const uint32_t base = s_tbase[e];
        const uint32_t off = s_off[e];
        for (uint32_t ti = 0u; ti < nt; ti++) {
            const uint32_t out_i = base + ti;
            if (out_i < kWmmaDpMaxTiles) {
                const uint32_t rem = c - ti * 16u;
                MoeWmmaTile tile;
                tile.slot_idx = e;
                tile.task_start = off + ti * 16u;
                tile.m_cnt = (rem < 16u) ? rem : 16u;
                d_tiles[out_i] = tile;
            }
        }
    }

    for (uint32_t i = tid; i < n_tasks; i += 256u) {
        const uint32_t eid = d_top_idx[i];
        const uint32_t dst = atomicAdd(&s_cur[eid], 1u);
        d_sorted_toks[dst] = i / n_active;
        d_sorted_w[dst] = d_top_w[i];
    }
}

void launch_moe_gpu_wmma_grouped_dp(
    const uint8_t* d_pool,
    const uint32_t* d_top_idx, const float* d_top_w,
    uint32_t B, uint32_t n_experts, uint32_t n_active, size_t exp_total_bytes,
    uint32_t gate_type, size_t gate_bytes,
    uint32_t up_type, size_t up_bytes,
    uint32_t down_type,
    const float* d_X, float* d_act_buf, float* d_sub_out,
    uint32_t hidden, uint32_t ff, cudaStream_t stream) {
    if (B == 0u || n_active == 0u || n_experts == 0u || hidden == 0u || ff == 0u) return;
    F8_CHECK((hidden & 255u) == 0u && (ff & 255u) == 0u,
             "launch_moe_gpu_wmma_grouped_dp: hidden and ff must be multiples of 256");
    F8_CHECK(n_experts <= kWmmaDpMaxExperts && n_active <= kWmmaDpMaxTasks,
             "launch_moe_gpu_wmma_grouped_dp: exceeds max experts or tasks");
    ensure_wmma_dp_scratch();

    const uint32_t max_b_chunk = kWmmaDpMaxTasks / n_active;
    for (uint32_t t0 = 0u; t0 < B; t0 += max_b_chunk) {
        const uint32_t cb = std::min<uint32_t>(max_b_chunk, B - t0);
        const uint32_t n_tasks = cb * n_active;
        const uint32_t max_tiles = std::min<uint32_t>(n_experts + n_tasks / 16u, kWmmaDpMaxTiles);
        if (max_tiles == 0u) continue;
        k_moe_build_wmma_tiles_dp<<<1, 256, 0, stream>>>(
            d_top_idx + size_t(t0) * n_active,
            d_top_w + size_t(t0) * n_active,
            n_tasks, n_experts, n_active, exp_total_bytes,
            g_wmma_dp_slot_off, g_wmma_dp_tiles, g_wmma_dp_ntiles,
            g_wmma_dp_toks, g_wmma_dp_w);
        dispatch_wmma_moe_launch<true>(
            d_pool, g_wmma_dp_slot_off, g_wmma_dp_tiles, g_wmma_dp_ntiles, max_tiles,
            g_wmma_dp_toks, g_wmma_dp_w, gate_type, gate_bytes, up_type, up_bytes,
            down_type,
            d_X + size_t(t0) * hidden, d_act_buf, d_sub_out + size_t(t0) * hidden,
            hidden, ff, stream);
    }
}


}  // namespace f8::cu
