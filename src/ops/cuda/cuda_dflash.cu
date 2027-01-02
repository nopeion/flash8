#include "ops/cuda/cuda_common.cuh"

namespace f8::cu {

namespace {

__device__ __forceinline__ float d_warp_all_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint16_t d_float_to_half_bits(float v) {
    return d_float_to_half(v);
}

__device__ __forceinline__ float2 d_half2_bits_to_float2(uint32_t bits) {
    __half2 h2;
    memcpy(&h2, &bits, sizeof(h2));
    return __half22float2(h2);
}

__device__ __forceinline__ float d_neg_inf() {
    return -__int_as_float(0x7F800000);
}

__device__ __forceinline__ float d_pos_inf() {
    return __int_as_float(0x7F800000);
}

__device__ __forceinline__ bool d_topk_better(float av, int32_t ai, float bv, int32_t bi) {
    if (isnan(av)) return false;
    if (isnan(bv)) return true;
    return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ void d_norm_rope_neox_head128(
    float* __restrict__ ptr,
    const float* __restrict__ norm_w,
    int32_t pos,
    double rope_theta,
    float rms_eps,
    uint32_t lane,
    float& r0, float& r1, float& r2, float& r3) {
    float x0 = ptr[lane];
    float x1 = ptr[lane + 32u];
    float x2 = ptr[lane + 64u];
    float x3 = ptr[lane + 96u];

    if (norm_w != nullptr) {
        float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        sq = d_warp_all_sum(sq);
        const float inv = rsqrtf(sq * (1.0f / 128.0f) + rms_eps);
        x0 *= inv * __ldg(&norm_w[lane]);
        x1 *= inv * __ldg(&norm_w[lane + 32u]);
        x2 *= inv * __ldg(&norm_w[lane + 64u]);
        x3 *= inv * __ldg(&norm_w[lane + 96u]);
    }

    float cs0, sn0, cs1, sn1;
    d_rope_sincos(pos, lane, 128u, rope_theta, cs0, sn0);
    d_rope_sincos(pos, lane + 32u, 128u, rope_theta, cs1, sn1);

    r0 = x0 * cs0 - x2 * sn0;
    r2 = x0 * sn0 + x2 * cs0;
    r1 = x1 * cs1 - x3 * sn1;
    r3 = x1 * sn1 + x3 * cs1;

    ptr[lane] = r0;
    ptr[lane + 32u] = r1;
    ptr[lane + 64u] = r2;
    ptr[lane + 96u] = r3;
}

__device__ __forceinline__ void d_norm_rope_neox_generic(
    float* __restrict__ ptr,
    const float* __restrict__ norm_w,
    int32_t pos,
    uint32_t head_dim,
    double rope_theta,
    float rms_eps,
    uint32_t lane,
    uint16_t* __restrict__ f16_dst) {
    float inv = 1.0f;
    if (norm_w != nullptr) {
        float sq = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float x = ptr[d];
            sq = fmaf(x, x, sq);
        }
        sq = d_warp_all_sum(sq);
        inv = rsqrtf(sq / float(head_dim) + rms_eps);
    }

    const uint32_t half_d = head_dim >> 1;
    for (uint32_t d = lane; d < half_d; d += 32u) {
        float x0 = ptr[d];
        float x1 = ptr[d + half_d];
        if (norm_w != nullptr) {
            x0 *= inv * __ldg(&norm_w[d]);
            x1 *= inv * __ldg(&norm_w[d + half_d]);
        }
        float cs, sn;
        d_rope_sincos(pos, d, head_dim, rope_theta, cs, sn);
        const float r0 = x0 * cs - x1 * sn;
        const float r1 = x0 * sn + x1 * cs;
        ptr[d] = r0;
        ptr[d + half_d] = r1;
        if (f16_dst != nullptr) {
            f16_dst[d] = d_float_to_half_bits(r0);
            f16_dst[d + half_d] = d_float_to_half_bits(r1);
        }
    }

    if ((head_dim & 1u) != 0u && lane == 0u) {
        const uint32_t last = head_dim - 1u;
        float x = ptr[last];
        if (norm_w != nullptr) {
            x *= inv * __ldg(&norm_w[last]);
        }
        ptr[last] = x;
        if (f16_dst != nullptr) {
            f16_dst[last] = d_float_to_half_bits(x);
        }
    }
}

}  // namespace

// ---- 1. Inject committed context K/V into DFlash FP16 KV ring ---------------

__global__ void k_dflash_inject_kv(
    float* __restrict__ d_k,
    const float* __restrict__ d_v,
    const float* __restrict__ d_k_norm,
    uint16_t* __restrict__ d_k_ring_f16,
    uint16_t* __restrict__ d_v_ring_f16,
    int32_t* __restrict__ d_ring_pos,
    uint32_t B,
    uint32_t start_pos,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t ring_cap,
    double rope_theta,
    float rms_eps) {
    const uint32_t warp_id = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    const uint32_t total = B * n_kv_heads;
    if (warp_id >= total) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t = warp_id / n_kv_heads;
    const uint32_t h = warp_id - t * n_kv_heads;
    const uint32_t pos = start_pos + t;
    const uint32_t slot = pos % ring_cap;

    const size_t src_off = (size_t(t) * n_kv_heads + h) * head_dim;
    const size_t dst_off = (size_t(slot) * n_kv_heads + h) * head_dim;

    float* k_ptr = d_k + src_off;
    const float* v_ptr = d_v + src_off;
    uint16_t* kr_ptr = d_k_ring_f16 + dst_off;
    uint16_t* vr_ptr = d_v_ring_f16 + dst_off;

    if (head_dim == 128u) {
        float r0, r1, r2, r3;
        d_norm_rope_neox_head128(k_ptr, d_k_norm, int32_t(pos), rope_theta, rms_eps, lane, r0, r1, r2, r3);
        kr_ptr[lane] = d_float_to_half_bits(r0);
        kr_ptr[lane + 32u] = d_float_to_half_bits(r1);
        kr_ptr[lane + 64u] = d_float_to_half_bits(r2);
        kr_ptr[lane + 96u] = d_float_to_half_bits(r3);

        vr_ptr[lane] = d_float_to_half_bits(__ldg(&v_ptr[lane]));
        vr_ptr[lane + 32u] = d_float_to_half_bits(__ldg(&v_ptr[lane + 32u]));
        vr_ptr[lane + 64u] = d_float_to_half_bits(__ldg(&v_ptr[lane + 64u]));
        vr_ptr[lane + 96u] = d_float_to_half_bits(__ldg(&v_ptr[lane + 96u]));
    } else {
        d_norm_rope_neox_generic(k_ptr, d_k_norm, int32_t(pos), head_dim, rope_theta, rms_eps, lane, kr_ptr);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            vr_ptr[d] = d_float_to_half_bits(__ldg(&v_ptr[d]));
        }
    }

    if (h == 0u && lane == 0u) {
        d_ring_pos[slot] = int32_t(pos);
    }
}

void launch_dflash_inject_kv(
    float* d_k, const float* d_v, const float* d_k_norm,
    uint16_t* d_k_ring_f16, uint16_t* d_v_ring_f16, int32_t* d_ring_pos,
    uint32_t B, uint32_t start_pos, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t ring_cap, double rope_theta, float rms_eps, cudaStream_t stream) {
    if (B == 0u || n_kv_heads == 0u || head_dim == 0u || ring_cap == 0u) return;
    const uint32_t total = B * n_kv_heads;
    const uint32_t grid = (total + uint32_t(kWarpsPerBlock) - 1u) / uint32_t(kWarpsPerBlock);
    k_dflash_inject_kv<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        d_k, d_v, d_k_norm, d_k_ring_f16, d_v_ring_f16, d_ring_pos,
        B, start_pos, n_kv_heads, head_dim, ring_cap, rope_theta, rms_eps);
}

// ---- 2. In-place Q/K optional RMSNorm + NEOX RoPE ---------------------------

__global__ void k_dflash_qk_norm_rope_neox(
    float* __restrict__ d_q,
    float* __restrict__ d_k,
    const float* __restrict__ d_q_norm,
    const float* __restrict__ d_k_norm,
    uint32_t B,
    uint32_t start_pos,
    const uint32_t* __restrict__ d_pos_ptr,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    double rope_theta,
    float rms_eps) {
    const uint32_t tot_h = n_heads + n_kv_heads;
    const uint32_t warp_id = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (warp_id >= B * tot_h) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t = warp_id / tot_h;
    const uint32_t hi = warp_id - t * tot_h;
    const uint32_t base_pos = d_pos_ptr ? *d_pos_ptr : start_pos;
    const int32_t pos = int32_t(base_pos + t);

    float* ptr = nullptr;
    const float* norm_w = nullptr;
    if (hi < n_heads) {
        if (d_q == nullptr) return;
        ptr = d_q + (size_t(t) * n_heads + hi) * head_dim;
        norm_w = d_q_norm;
    } else {
        if (d_k == nullptr) return;
        const uint32_t kvh = hi - n_heads;
        ptr = d_k + (size_t(t) * n_kv_heads + kvh) * head_dim;
        norm_w = d_k_norm;
    }

    if (head_dim == 128u) {
        float r0, r1, r2, r3;
        d_norm_rope_neox_head128(ptr, norm_w, pos, rope_theta, rms_eps, lane, r0, r1, r2, r3);
    } else {
        d_norm_rope_neox_generic(ptr, norm_w, pos, head_dim, rope_theta, rms_eps, lane, nullptr);
    }
}

void launch_dflash_qk_norm_rope_neox(
    float* d_q, float* d_k,
    const float* d_q_norm, const float* d_k_norm,
    uint32_t B, uint32_t start_pos,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    double rope_theta, float rms_eps, cudaStream_t stream,
    const uint32_t* d_pos_ptr) {
    const uint32_t tot_h = n_heads + n_kv_heads;
    if (B == 0u || head_dim == 0u || tot_h == 0u) return;
    const uint32_t total = B * tot_h;
    const uint32_t grid = (total + uint32_t(kWarpsPerBlock) - 1u) / uint32_t(kWarpsPerBlock);
    k_dflash_qk_norm_rope_neox<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        d_q, d_k, d_q_norm, d_k_norm,
        B, start_pos, d_pos_ptr, n_heads, n_kv_heads, head_dim, rope_theta, rms_eps);
}

// ---- 3. DFlash-2 dynamic grouped causal conv1d ------------------------------

__global__ void k_dflash2_conv(
    const float* __restrict__ d_hidden,
    const float* __restrict__ d_dynamic,
    const float* __restrict__ d_base,
    float* __restrict__ d_out,
    uint32_t hidden,
    uint32_t kernel_size,
    uint32_t group_size,
    uint32_t n_groups,
    uint32_t dyn_stride,
    uint32_t side) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hidden) return;

    const uint32_t t = blockIdx.y;
    const uint32_t g = c / group_size;
    const uint32_t max_tap = (kernel_size < (t + 1u)) ? kernel_size : (t + 1u);

    const float* dyn_ptr = d_dynamic + size_t(t) * dyn_stride + size_t(side) * kernel_size * n_groups + g;
    const float* base_ptr = d_base + size_t(side) * kernel_size * hidden + c;

    float acc = 0.0f;
    for (uint32_t tap = 0u; tap < max_tap; ++tap) {
        const float w = __ldg(&dyn_ptr[size_t(tap) * n_groups]) + __ldg(&base_ptr[size_t(tap) * hidden]);
        acc = fmaf(w, __ldg(&d_hidden[size_t(t - tap) * hidden + c]), acc);
    }
    d_out[size_t(t) * hidden + c] = acc;
}

void launch_dflash2_conv(
    const float* d_hidden, const float* d_dynamic, const float* d_base,
    float* d_out, uint32_t hidden, uint32_t B,
    uint32_t kernel_size, uint32_t group_size, uint32_t side,
    cudaStream_t stream) {
    if (B == 0u || hidden == 0u || kernel_size == 0u || group_size == 0u || side > 1u) return;
    if (hidden % group_size != 0u) return;
    const uint32_t n_groups = hidden / group_size;
    const uint32_t dyn_stride = 2u * kernel_size * n_groups;
    const dim3 grid((hidden + 255u) / 256u, B);
    k_dflash2_conv<<<grid, 256, 0, stream>>>(
        d_hidden, d_dynamic, d_base, d_out,
        hidden, kernel_size, group_size, n_groups, dyn_stride, side);
}

// ---- 4. Non-causal DFlash-2 block-diffusion attention -----------------------

__global__ void k_dflash_attn_noncausal_128(
    const float* __restrict__ d_q,
    const uint16_t* __restrict__ d_k_ring_f16,
    const uint16_t* __restrict__ d_v_ring_f16,
    const int32_t* __restrict__ d_ring_pos,
    const float* __restrict__ d_k_noise,
    const float* __restrict__ d_v_noise,
    float* __restrict__ d_att,
    uint32_t B,
    uint32_t block_pos0_val,
    const uint32_t* __restrict__ d_pos_ptr,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t sliding_window,
    uint32_t ring_cap) {
    const uint32_t block_pos0 = d_pos_ptr ? *d_pos_ptr : block_pos0_val;
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t gqa = n_heads / n_kv_heads;
    const uint32_t kvh = h / gqa;
    const size_t kv_stride = size_t(n_kv_heads) * 128u;
    const size_t kvh_off = size_t(kvh) * 128u;

    const float scale = rsqrtf(128.0f);
    const float2* q_f2 = reinterpret_cast<const float2*>(d_q + (size_t(t) * n_heads + h) * 128u);
    const float2 q01 = __ldg(&q_f2[lane]);
    const float2 q23 = __ldg(&q_f2[lane + 32u]);
    const float q0 = q01.x * scale;
    const float q1 = q01.y * scale;
    const float q2 = q23.x * scale;
    const float q3 = q23.y * scale;

    float m = d_neg_inf();
    float l_acc = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    // 1) Committed context keys from the sliding-window FP16 ring.
    if (sliding_window > 0u && ring_cap > 0u && block_pos0 > 0u) {
        const int64_t q_pos = int64_t(block_pos0) + int64_t(t);
        int64_t k_lo = q_pos + 1 - int64_t(sliding_window);
        if (k_lo < 0) k_lo = 0;
        const int64_t k_hi = int64_t(block_pos0);
        if (k_hi - k_lo > int64_t(ring_cap)) {
            k_lo = k_hi - int64_t(ring_cap);
        }
        if (k_lo < k_hi) {
            const uint32_t n_ctx = uint32_t(k_hi - k_lo);
            if (wid < n_ctx) {
                uint32_t s = uint32_t(uint64_t(k_lo + wid) % uint64_t(ring_cap));
                for (uint32_t i = wid; i < n_ctx; i += 4u) {
                    const int32_t kp = int32_t(k_lo + i);
                    if (__ldg(&d_ring_pos[s]) == kp) {
                        const size_t base = size_t(s) * kv_stride + kvh_off;
                        const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(d_k_ring_f16 + base);
                        const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(d_v_ring_f16 + base);

                        const float2 k01 = d_half2_bits_to_float2(__ldg(&k_u32[lane]));
                        const float2 k23 = d_half2_bits_to_float2(__ldg(&k_u32[lane + 32u]));
                        const uint32_t vr01 = __ldg(&v_u32[lane]);
                        const uint32_t vr23 = __ldg(&v_u32[lane + 32u]);

                        float dot = fmaf(q0, k01.x, fmaf(q1, k01.y, fmaf(q2, k23.x, q3 * k23.y)));
                        dot = d_warp_all_sum(dot);

                        const float2 v01 = d_half2_bits_to_float2(vr01);
                        const float2 v23 = d_half2_bits_to_float2(vr23);
                        if (dot > m) {
                            const float alpha = (l_acc > 0.0f) ? __expf(m - dot) : 0.0f;
                            o0 = fmaf(alpha, o0, v01.x);
                            o1 = fmaf(alpha, o1, v01.y);
                            o2 = fmaf(alpha, o2, v23.x);
                            o3 = fmaf(alpha, o3, v23.y);
                            l_acc = l_acc * alpha + 1.0f;
                            m = dot;
                        } else if (l_acc > 0.0f && !isnan(dot)) {
                            const float w = __expf(dot - m);
                            o0 = fmaf(w, v01.x, o0);
                            o1 = fmaf(w, v01.y, o1);
                            o2 = fmaf(w, v23.x, o2);
                            o3 = fmaf(w, v23.y, o3);
                            l_acc += w;
                        }
                    }
                    s += 4u;
                    while (s >= ring_cap) s -= ring_cap;
                }
            }
        }
    }

    // 2) Ephemeral noise-block keys bidirectionally across u in [0..B).
    if (d_k_noise != nullptr && d_v_noise != nullptr) {
        for (uint32_t u = wid; u < B; u += 4u) {
            const size_t base = size_t(u) * kv_stride + kvh_off;
            const float2* k_f2 = reinterpret_cast<const float2*>(d_k_noise + base);
            const float2* v_f2 = reinterpret_cast<const float2*>(d_v_noise + base);

            const float2 k01 = __ldg(&k_f2[lane]);
            const float2 k23 = __ldg(&k_f2[lane + 32u]);
            const float2 v01 = __ldg(&v_f2[lane]);
            const float2 v23 = __ldg(&v_f2[lane + 32u]);

            float dot = fmaf(q0, k01.x, fmaf(q1, k01.y, fmaf(q2, k23.x, q3 * k23.y)));
            dot = d_warp_all_sum(dot);

            if (dot > m) {
                const float alpha = (l_acc > 0.0f) ? __expf(m - dot) : 0.0f;
                o0 = fmaf(alpha, o0, v01.x);
                o1 = fmaf(alpha, o1, v01.y);
                o2 = fmaf(alpha, o2, v23.x);
                o3 = fmaf(alpha, o3, v23.y);
                l_acc = l_acc * alpha + 1.0f;
                m = dot;
            } else if (l_acc > 0.0f && !isnan(dot)) {
                const float w = __expf(dot - m);
                o0 = fmaf(w, v01.x, o0);
                o1 = fmaf(w, v01.y, o1);
                o2 = fmaf(w, v23.x, o2);
                o3 = fmaf(w, v23.y, o3);
                l_acc += w;
            }
        }
    }

    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_o[4][4][32];

    if (lane == 0u) {
        sh_m[wid] = m;
        sh_l[wid] = l_acc;
    }
    sh_o[wid][0][lane] = o0;
    sh_o[wid][1][lane] = o1;
    sh_o[wid][2][lane] = o2;
    sh_o[wid][3][lane] = o3;
    __syncthreads();

    if (wid == 0u) {
        float gm = d_neg_inf();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sh_l[w] > 0.0f && sh_m[w] > gm) {
                gm = sh_m[w];
            }
        }
        float gl = 0.0f;
        float go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float wl = sh_l[w];
            if (wl > 0.0f) {
                const float alpha = __expf(sh_m[w] - gm);
                gl = fmaf(wl, alpha, gl);
                go0 = fmaf(alpha, sh_o[w][0][lane], go0);
                go1 = fmaf(alpha, sh_o[w][1][lane], go1);
                go2 = fmaf(alpha, sh_o[w][2][lane], go2);
                go3 = fmaf(alpha, sh_o[w][3][lane], go3);
            }
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float2* out_f2 = reinterpret_cast<float2*>(d_att + (size_t(t) * n_heads + h) * 128u);
        out_f2[lane] = make_float2(go0 * inv_l, go1 * inv_l);
        out_f2[lane + 32u] = make_float2(go2 * inv_l, go3 * inv_l);
    }
}

__global__ void k_dflash_attn_noncausal_generic(
    const float* __restrict__ d_q,
    const uint16_t* __restrict__ d_k_ring_f16,
    const uint16_t* __restrict__ d_v_ring_f16,
    const int32_t* __restrict__ d_ring_pos,
    const float* __restrict__ d_k_noise,
    const float* __restrict__ d_v_noise,
    float* __restrict__ d_att,
    uint32_t B,
    uint32_t block_pos0_val,
    const uint32_t* __restrict__ d_pos_ptr,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t sliding_window,
    uint32_t ring_cap) {
    const uint32_t block_pos0 = d_pos_ptr ? *d_pos_ptr : block_pos0_val;
    extern __shared__ float smem[];
    float* sh_q = smem;
    float* sh_o = smem + head_dim;

    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x;

    const uint32_t gqa = n_heads / n_kv_heads;
    const uint32_t kvh = h / gqa;
    const size_t kv_stride = size_t(n_kv_heads) * head_dim;
    const size_t kvh_off = size_t(kvh) * head_dim;

    const float scale = rsqrtf(float(head_dim));
    const float* q_ptr = d_q + (size_t(t) * n_heads + h) * head_dim;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        sh_q[d] = __ldg(&q_ptr[d]) * scale;
        sh_o[d] = 0.0f;
    }
    __syncwarp();

    float m = d_neg_inf();
    float l_acc = 0.0f;

    if (sliding_window > 0u && ring_cap > 0u && block_pos0 > 0u) {
        const int64_t q_pos = int64_t(block_pos0) + int64_t(t);
        int64_t k_lo = q_pos + 1 - int64_t(sliding_window);
        if (k_lo < 0) k_lo = 0;
        const int64_t k_hi = int64_t(block_pos0);
        if (k_hi - k_lo > int64_t(ring_cap)) {
            k_lo = k_hi - int64_t(ring_cap);
        }
        if (k_lo < k_hi) {
            const uint32_t n_ctx = uint32_t(k_hi - k_lo);
            uint32_t s = uint32_t(uint64_t(k_lo) % uint64_t(ring_cap));
            for (uint32_t i = 0u; i < n_ctx; ++i) {
                const int32_t kp = int32_t(k_lo + i);
                if (__ldg(&d_ring_pos[s]) == kp) {
                    const size_t base = size_t(s) * kv_stride + kvh_off;
                    float dot = 0.0f;
                    for (uint32_t d = lane; d < head_dim; d += 32u) {
                        dot = fmaf(sh_q[d], d_half_to_float(__ldg(&d_k_ring_f16[base + d])), dot);
                    }
                    dot = d_warp_all_sum(dot);
                    if (dot > m) {
                        const float alpha = (l_acc > 0.0f) ? __expf(m - dot) : 0.0f;
                        for (uint32_t d = lane; d < head_dim; d += 32u) {
                            sh_o[d] = fmaf(alpha, sh_o[d], d_half_to_float(__ldg(&d_v_ring_f16[base + d])));
                        }
                        l_acc = l_acc * alpha + 1.0f;
                        m = dot;
                    } else if (l_acc > 0.0f && !isnan(dot)) {
                        const float w = __expf(dot - m);
                        for (uint32_t d = lane; d < head_dim; d += 32u) {
                            sh_o[d] = fmaf(w, d_half_to_float(__ldg(&d_v_ring_f16[base + d])), sh_o[d]);
                        }
                        l_acc += w;
                    }
                }
                s += 1u;
                if (s == ring_cap) s = 0u;
            }
        }
    }

    if (d_k_noise != nullptr && d_v_noise != nullptr) {
        for (uint32_t u = 0u; u < B; ++u) {
            const size_t base = size_t(u) * kv_stride + kvh_off;
            float dot = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                dot = fmaf(sh_q[d], __ldg(&d_k_noise[base + d]), dot);
            }
            dot = d_warp_all_sum(dot);
            if (dot > m) {
                const float alpha = (l_acc > 0.0f) ? __expf(m - dot) : 0.0f;
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    sh_o[d] = fmaf(alpha, sh_o[d], __ldg(&d_v_noise[base + d]));
                }
                l_acc = l_acc * alpha + 1.0f;
                m = dot;
            } else if (l_acc > 0.0f && !isnan(dot)) {
                const float w = __expf(dot - m);
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    sh_o[d] = fmaf(w, __ldg(&d_v_noise[base + d]), sh_o[d]);
                }
                l_acc += w;
            }
        }
    }

    const float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    float* out_ptr = d_att + (size_t(t) * n_heads + h) * head_dim;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        out_ptr[d] = sh_o[d] * inv_l;
    }
}

void launch_dflash_attn_noncausal(
    const float* d_q,
    const uint16_t* d_k_ring_f16, const uint16_t* d_v_ring_f16, const int32_t* d_ring_pos,
    const float* d_k_noise, const float* d_v_noise,
    float* d_att, uint32_t B, uint32_t block_pos0,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t sliding_window, uint32_t ring_cap, cudaStream_t stream,
    const uint32_t* d_pos_ptr) {
    if (B == 0u || n_heads == 0u || n_kv_heads == 0u || head_dim == 0u) return;
    const dim3 grid(n_heads, B);
    if (head_dim == 128u) {
        k_dflash_attn_noncausal_128<<<grid, 128, 0, stream>>>(
            d_q, d_k_ring_f16, d_v_ring_f16, d_ring_pos,
            d_k_noise, d_v_noise, d_att,
            B, block_pos0, d_pos_ptr, n_heads, n_kv_heads, sliding_window, ring_cap);
    } else {
        const size_t smem_bytes = size_t(head_dim) * 2u * sizeof(float);
        k_dflash_attn_noncausal_generic<<<grid, 32, smem_bytes, stream>>>(
            d_q, d_k_ring_f16, d_v_ring_f16, d_ring_pos,
            d_k_noise, d_v_noise, d_att,
            B, block_pos0, d_pos_ptr, n_heads, n_kv_heads, head_dim, sliding_window, ring_cap);
    }
}

// ---- 5. Exact DFlash-2 selector lattice on GPU ------------------------------

__global__ void k_dflash_topk_stage1(
    const float* __restrict__ logits,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_idx,
    uint32_t vocab,
    uint32_t top_k) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row_idx = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* row = logits + size_t(row_idx) * vocab;

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_t[8];
    __shared__ int32_t sh_win_tid;
    __shared__ float sh_prev_v;
    __shared__ int32_t sh_prev_i;

    const float neg_inf = d_neg_inf();
    const size_t obase = (size_t(row_idx) * kTopk64Blks + blk) * 64u;

    float lv[8];
    int32_t li[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        lv[j] = neg_inf;
        li[j] = 0x7FFFFFFF;
    }

    uint32_t cnt = 0u;
    int overflowed = 0;
    for (uint32_t idx = blk * 256u + tid; idx < vocab; idx += kTopk64Blks * 256u) {
        if (cnt < 8u) {
            lv[cnt] = __ldg(&row[idx]);
            li[cnt] = int32_t(idx);
            cnt++;
        } else {
            overflowed = 1;
            break;
        }
    }

    // For vocab > 262,144 (more than 8 items per thread), run exact tie-safe scans.
    if (__syncthreads_or(overflowed)) {
        float prev_v = d_pos_inf();
        int32_t prev_i = -1;
        for (uint32_t k = 0u; k < top_k; ++k) {
            float cv = neg_inf;
            int32_t ci = 0x7FFFFFFF;
            for (uint32_t idx = blk * 256u + tid; idx < vocab; idx += kTopk64Blks * 256u) {
                const float v = __ldg(&row[idx]);
                const int32_t id = int32_t(idx);
                if (d_topk_better(prev_v, prev_i, v, id) && d_topk_better(v, id, cv, ci)) {
                    cv = v;
                    ci = id;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, cv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ci, off);
                if (d_topk_better(ov, oi, cv, ci)) {
                    cv = ov;
                    ci = oi;
                }
            }
            if (lane == 0u) {
                sh_v[wid] = cv;
                sh_i[wid] = ci;
            }
            __syncthreads();
            if (tid == 0u) {
                float bv = sh_v[0];
                int32_t bi = sh_i[0];
                #pragma unroll
                for (int w = 1; w < 8; ++w) {
                    if (d_topk_better(sh_v[w], sh_i[w], bv, bi)) {
                        bv = sh_v[w];
                        bi = sh_i[w];
                    }
                }
                out_val[obase + k] = bv;
                out_idx[obase + k] = bi;
                sh_prev_v = bv;
                sh_prev_i = bi;
            }
            __syncthreads();
            prev_v = sh_prev_v;
            prev_i = sh_prev_i;
        }
        return;
    }

    // Fast exact register path (covers all vocab <= 262,144 with zero eviction).
    int best_j = 0;
    float cur_v = lv[0];
    int32_t cur_i = li[0];
    #pragma unroll
    for (int j = 1; j < 8; ++j) {
        if (d_topk_better(lv[j], li[j], cur_v, cur_i)) {
            cur_v = lv[j];
            cur_i = li[j];
            best_j = j;
        }
    }

    for (uint32_t k = 0u; k < top_k; ++k) {
        float wv = cur_v;
        int32_t wi = cur_i;
        int32_t wt = int32_t(tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            const int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, wt, off);
            if (d_topk_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
                wt = ot;
            }
        }
        if (lane == 0u) {
            sh_v[wid] = wv;
            sh_i[wid] = wi;
            sh_t[wid] = wt;
        }
        __syncthreads();
        if (tid == 0u) {
            float bv = sh_v[0];
            int32_t bi = sh_i[0];
            int32_t bt = sh_t[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (d_topk_better(sh_v[w], sh_i[w], bv, bi)) {
                    bv = sh_v[w];
                    bi = sh_i[w];
                    bt = sh_t[w];
                }
            }
            out_val[obase + k] = bv;
            out_idx[obase + k] = bi;
            sh_win_tid = bt;
        }
        __syncthreads();
        if (int32_t(tid) == sh_win_tid) {
            lv[best_j] = neg_inf;
            li[best_j] = 0x7FFFFFFF;
            best_j = 0;
            cur_v = lv[0];
            cur_i = li[0];
            #pragma unroll
            for (int j = 1; j < 8; ++j) {
                if (d_topk_better(lv[j], li[j], cur_v, cur_i)) {
                    cur_v = lv[j];
                    cur_i = li[j];
                    best_j = j;
                }
            }
        }
    }
}

__global__ void k_dflash_topk_stage2(
    const float* __restrict__ in_val,
    const int32_t* __restrict__ in_idx,
    float* __restrict__ out_unary,
    int32_t* __restrict__ out_cand_ids,
    uint32_t top_k) {
    const uint32_t row_idx = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const size_t ibase = (size_t(row_idx) * kTopk64Blks + tid) * 64u;
    const float neg_inf = d_neg_inf();
    uint32_t ptr = 0u;
    float cur_v = in_val[ibase];
    int32_t cur_i = in_idx[ibase];

    __shared__ float sh_v[4];
    __shared__ int32_t sh_i[4];
    __shared__ int32_t sh_t[4];
    __shared__ int32_t sh_win_tid;

    const size_t obase = size_t(row_idx) * top_k;
    for (uint32_t k = 0u; k < top_k; ++k) {
        float wv = cur_v;
        int32_t wi = cur_i;
        int32_t wt = int32_t(tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            const int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, wt, off);
            if (d_topk_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
                wt = ot;
            }
        }
        if (lane == 0u) {
            sh_v[wid] = wv;
            sh_i[wid] = wi;
            sh_t[wid] = wt;
        }
        __syncthreads();
        if (tid == 0u) {
            float bv = sh_v[0];
            int32_t bi = sh_i[0];
            int32_t bt = sh_t[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (d_topk_better(sh_v[w], sh_i[w], bv, bi)) {
                    bv = sh_v[w];
                    bi = sh_i[w];
                    bt = sh_t[w];
                }
            }
            out_unary[obase + k] = bv;
            out_cand_ids[obase + k] = (bi == 0x7FFFFFFF) ? -1 : bi;
            sh_win_tid = bt;
        }
        __syncthreads();
        if (int32_t(tid) == sh_win_tid) {
            ptr++;
            if (ptr < top_k) {
                cur_v = in_val[ibase + ptr];
                cur_i = in_idx[ibase + ptr];
            } else {
                cur_v = neg_inf;
                cur_i = 0x7FFFFFFF;
            }
        }
    }
}

__global__ void k_dflash2_selector_score(
    const float* __restrict__ d_gate,
    const uint16_t* __restrict__ d_selector_prev_bf16,
    const uint16_t* __restrict__ d_selector_next_bf16,
    const int32_t* __restrict__ d_cand_ids,
    const float* __restrict__ d_unary,
    float* __restrict__ d_scores,
    int32_t anchor_tok_val,
    const int32_t* __restrict__ d_anchor_ptr,
    uint32_t pos0,
    uint32_t vocab,
    uint32_t rank,
    uint32_t top_k,
    bool softcap_post,
    float softcap) {
    const uint32_t p = blockIdx.x;
    const uint32_t local_pos = blockIdx.y;
    const uint32_t global_pos = pos0 + local_pos;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Position 0 (block t=1) has a single anchor predecessor; block p=0 writes all top_k rows.
    if (global_pos == 0u && p != 0u) return;

    const int32_t anchor_tok = d_anchor_ptr ? *d_anchor_ptr : anchor_tok_val;
    const int32_t pred_tok = (global_pos == 0u)
        ? anchor_tok
        : __ldg(&d_cand_ids[(size_t(global_pos) - 1u) * top_k + p]);
    const bool pred_valid = (pred_tok >= 0 && uint32_t(pred_tok) < vocab);

    const uint16_t* prev_row = pred_valid ? (d_selector_prev_bf16 + size_t(pred_tok) * rank) : nullptr;
    const float* gate_row = d_gate + size_t(global_pos + 1u) * rank;

    float acc[8];
    #pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
        acc[ki] = 0.0f;
    }

    __shared__ float sh_cond[256];
    for (uint32_t r0 = 0u; r0 < rank; r0 += 256u) {
        const uint32_t tile_len = (rank - r0 < 256u) ? (rank - r0) : 256u;
        if (tid < tile_len) {
            const uint32_t r = r0 + tid;
            sh_cond[tid] = pred_valid
                ? (d_bf16_to_float(__ldg(&prev_row[r])) * __ldg(&gate_row[r]))
                : 0.0f;
        }
        __syncthreads();

        if (pred_valid) {
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                const uint32_t k = wid + uint32_t(ki) * 8u;
                if (k >= top_k) break;
                const int32_t succ_tok = __ldg(&d_cand_ids[size_t(global_pos) * top_k + k]);
                if (succ_tok >= 0 && uint32_t(succ_tok) < vocab) {
                    const uint16_t* next_row = d_selector_next_bf16 + size_t(succ_tok) * rank + r0;
                    float sum = acc[ki];
                    for (uint32_t r = lane; r < tile_len; r += 32u) {
                        sum = fmaf(sh_cond[r], d_bf16_to_float(__ldg(&next_row[r])), sum);
                    }
                    acc[ki] = sum;
                }
            }
        }
        __syncthreads();
    }

    const bool apply_cap = softcap_post && (softcap > 0.0f);
    const float inv_cap = apply_cap ? (1.0f / softcap) : 0.0f;
    const size_t pos_score_base = size_t(global_pos) * top_k * top_k;

    #pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
        const uint32_t k = wid + uint32_t(ki) * 8u;
        if (k >= top_k) break;
        float s = warp_sum(acc[ki]);
        if (lane == 0u) {
            s += __ldg(&d_unary[size_t(local_pos) * top_k + k]);
            if (apply_cap) {
                s = softcap * tanhf(s * inv_cap);
            }
            if (global_pos == 0u) {
                for (uint32_t pp = 0u; pp < top_k; ++pp) {
                    d_scores[pos_score_base + size_t(pp) * top_k + k] = s;
                }
            } else {
                d_scores[pos_score_base + size_t(p) * top_k + k] = s;
            }
        }
    }
}

void launch_dflash2_selector_lattice(
    const float* d_logits,
    const float* d_gate,
    const uint16_t* d_selector_prev_bf16,
    const uint16_t* d_selector_next_bf16,
    int32_t anchor_tok,
    uint32_t B, uint32_t vocab, uint32_t rank, uint32_t top_k,
    bool softcap_post, float softcap,
    int32_t* d_cand_ids, float* d_scores,
    cudaStream_t stream,
    const int32_t* d_anchor_ptr) {
    if (B < 2u || vocab == 0u || top_k == 0u || top_k > 64u) return;

    ensure_internal_scratch();

    const uint32_t n_pred_pos = B - 1u;
    for (uint32_t pos0 = 0u; pos0 < n_pred_pos; pos0 += kMaxBatchScratch) {
        const uint32_t rem = n_pred_pos - pos0;
        const uint32_t c_b = (rem < kMaxBatchScratch) ? rem : kMaxBatchScratch;

        const float* logits_chunk = d_logits + size_t(pos0 + 1u) * vocab;
        int32_t* cand_chunk = d_cand_ids + size_t(pos0) * top_k;
        float* unary_scratch = g_argmax_val;

        const dim3 g1(kTopk64Blks, c_b);
        k_dflash_topk_stage1<<<g1, 256, 0, stream>>>(
            logits_chunk, g_topk64_val, g_topk64_idx, vocab, top_k);
        k_dflash_topk_stage2<<<c_b, kTopk64Blks, 0, stream>>>(
            g_topk64_val, g_topk64_idx, unary_scratch, cand_chunk, top_k);

        const dim3 g2(top_k, c_b);
        k_dflash2_selector_score<<<g2, 256, 0, stream>>>(
            d_gate, d_selector_prev_bf16, d_selector_next_bf16,
            d_cand_ids, unary_scratch, d_scores,
            anchor_tok, d_anchor_ptr, pos0, vocab, rank, top_k, softcap_post, softcap);
    }
}

__global__ void k_dflash2_lattice_walk_greedy(
    const int32_t* __restrict__ d_cand_ids,
    const float* __restrict__ d_scores,
    uint32_t n_draft, uint32_t top_k,
    float p_min, uint32_t vocab,
    int32_t* __restrict__ d_out_toks) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t pred = 0u;
    uint32_t count = 0u;

    for (uint32_t i = 0u; i < n_draft; ++i) {
        const float* sc = d_scores + (size_t(i) * top_k + size_t(pred)) * top_k;
        float bv = d_neg_inf();
        uint32_t bi = 0u;
        int has_any = 0;

        if (lane < top_k) {
            const float v = __ldg(&sc[lane]);
            if (!isnan(v)) {
                bv = v;
                bi = lane;
                has_any = 1;
            }
        }
        if (lane + 32u < top_k) {
            const float v = __ldg(&sc[lane + 32u]);
            if (!isnan(v) && (!has_any || v > bv || (v == bv && (lane + 32u) < bi))) {
                bv = v;
                bi = lane + 32u;
                has_any = 1;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int o_any = __shfl_xor_sync(0xFFFFFFFFu, has_any, off);
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (o_any && (!has_any || ov > bv || (ov == bv && oi < bi))) {
                has_any = 1;
                bv = ov;
                bi = oi;
            }
        }
        if (!has_any) break;

        if (p_min > 0.0f) {
            float ls = 0.0f;
            if (lane < top_k) {
                const float v = __ldg(&sc[lane]);
                if (!isnan(v)) ls += expf(v - bv);
            }
            if (lane + 32u < top_k) {
                const float v = __ldg(&sc[lane + 32u]);
                if (!isnan(v)) ls += expf(v - bv);
            }
            const float sum = d_warp_all_sum(ls);
            if (!(sum > 0.0f) || (1.0f / sum) < p_min) break;
        }

        const int32_t tok = __ldg(&d_cand_ids[size_t(i) * top_k + bi]);
        if (tok < 0 || uint32_t(tok) >= vocab) break;
        if (lane == 0u) d_out_toks[1u + count] = tok;
        count++;
        pred = bi;
    }
    if (lane == 0u) d_out_toks[0] = int32_t(count);
}

void launch_dflash2_lattice_walk_greedy(
    const int32_t* d_cand_ids,
    const float* d_scores,
    uint32_t n_draft, uint32_t top_k,
    float p_min, uint32_t vocab,
    int32_t* d_out_toks,
    cudaStream_t stream) {
    if (d_out_toks == nullptr) return;
    if (n_draft == 0u || top_k == 0u || top_k > 64u || vocab == 0u) {
        (void)cudaMemsetAsync(d_out_toks, 0, sizeof(int32_t), stream);
        return;
    }
    k_dflash2_lattice_walk_greedy<<<1, 32, 0, stream>>>(
        d_cand_ids, d_scores, n_draft, top_k, p_min, vocab, d_out_toks);
}

}  // namespace f8::cu
