#include "ops/cuda/cuda_common.cuh"

namespace f8::cu {

// ---- QSA Sparse Attention + 256K Pooled Indexer kernels ---------------------

__global__ void k_qsa_qk_norm_rope(const float* __restrict__ q_gate,
                                   float* __restrict__ k,
                                   const float* __restrict__ q_norm,
                                   const float* __restrict__ k_norm,
                                   float* __restrict__ q,
                                   float* __restrict__ gate,
                                   uint32_t n_heads, uint32_t n_kv_heads,
                                   uint32_t head_dim, uint32_t rotary_dim,
                                   double theta, int32_t pos, float eps) {
    const uint32_t b = blockIdx.x;
    const uint32_t d = threadIdx.x;  // 0..head_dim-1 (256)
    __shared__ float smem[32];
    __shared__ float buf[256];
    __shared__ float s_inv;

    if (b < n_heads) {
        const float* src = q_gate + size_t(b) * 2 * head_dim;
        float qv = src[d];
        gate[size_t(b) * head_dim + d] = src[head_dim + d];
        float sq = block_sum(qv * qv, smem);
        if (d == 0) s_inv = rsqrtf(sq / float(head_dim) + eps);
        __syncthreads();
        buf[d] = qv * s_inv * q_norm[d];
        __syncthreads();
        const uint32_t half = rotary_dim >> 1;
        if (d < half) {
            float cs, sn;
            d_rope_sincos(pos, d, rotary_dim, theta, cs, sn);
            float x0 = buf[d], x1 = buf[d + half];
            q[size_t(b) * head_dim + d] = x0 * cs - x1 * sn;
            q[size_t(b) * head_dim + d + half] = x0 * sn + x1 * cs;
        } else if (d >= rotary_dim) {
            q[size_t(b) * head_dim + d] = buf[d];
        }
    } else {
        const uint32_t kh = b - n_heads;
        if (kh >= n_kv_heads) return;
        float* kr = k + size_t(kh) * head_dim;
        float kv = kr[d];
        float sq = block_sum(kv * kv, smem);
        if (d == 0) s_inv = rsqrtf(sq / float(head_dim) + eps);
        __syncthreads();
        buf[d] = kv * s_inv * k_norm[d];
        __syncthreads();
        const uint32_t half = rotary_dim >> 1;
        if (d < half) {
            float cs, sn;
            d_rope_sincos(pos, d, rotary_dim, theta, cs, sn);
            float x0 = buf[d], x1 = buf[d + half];
            kr[d] = x0 * cs - x1 * sn;
            kr[d + half] = x0 * sn + x1 * cs;
        } else if (d >= rotary_dim) {
            kr[d] = buf[d];
        }
    }
}

void launch_qsa_qk_norm_rope(const float* d_q_gate, float* d_k,
                             const float* d_q_norm, const float* d_k_norm,
                             float* d_q, float* d_gate,
                             uint32_t n_heads, uint32_t n_kv_heads,
                             uint32_t head_dim, uint32_t rotary_dim,
                             double theta, int32_t pos, float eps, cudaStream_t stream) {
    k_qsa_qk_norm_rope<<<n_heads + n_kv_heads, head_dim, 0, stream>>>(
        d_q_gate, d_k, d_q_norm, d_k_norm, d_q, d_gate,
        n_heads, n_kv_heads, head_dim, rotary_dim, theta, pos, eps);
}

__global__ void k_qsa_pool_key(const float* __restrict__ raw_k4,
                               const float* __restrict__ k_norm,
                               uint16_t* __restrict__ pooled_fp16_dst,
                               uint32_t idx_dim, uint32_t pool_sz,
                               uint32_t rotary_dim, double theta,
                               int32_t first_pos, float eps) {
    const uint32_t d = threadIdx.x;  // 0..127
    __shared__ float smem[32];
    __shared__ float buf[128];
    __shared__ float s_inv;

    float mean = 0.0f;
    for (uint32_t m = 0; m < pool_sz; m++) mean += raw_k4[m * idx_dim + d];
    mean /= float(pool_sz);
    float sq = block_sum(mean * mean, smem);
    if (d == 0) s_inv = rsqrtf(sq / float(idx_dim) + eps);
    __syncthreads();
    buf[d] = mean * s_inv * k_norm[d];
    __syncthreads();
    const uint32_t half = rotary_dim >> 1;
    float out_v = buf[d];
    if (d < half) {
        float cs, sn;
        d_rope_sincos(first_pos, d, rotary_dim, theta, cs, sn);
        out_v = buf[d] * cs - buf[d + half] * sn;
    } else if (d < rotary_dim) {
        uint32_t j = d - half;
        float cs, sn;
        d_rope_sincos(first_pos, j, rotary_dim, theta, cs, sn);
        out_v = buf[j] * sn + buf[d] * cs;
    }
    pooled_fp16_dst[d] = d_float_to_half(out_v);
}

void launch_qsa_pool_key(const float* d_raw_k4, const float* d_k_norm,
                         uint16_t* d_pooled_fp16_dst, uint32_t idx_dim,
                         uint32_t pool_sz, uint32_t rotary_dim, double theta,
                         int32_t first_pos, float eps, cudaStream_t stream) {
    k_qsa_pool_key<<<1, idx_dim, 0, stream>>>(
        d_raw_k4, d_k_norm, d_pooled_fp16_dst, idx_dim, pool_sz, rotary_dim, theta, first_pos, eps);
}

// Q8_0 pooled indexer key (128 floats -> 4 Q8_0 blocks = 136 bytes vs 256 bytes FP16!)
__global__ void k_qsa_pool_key_q8(const float* __restrict__ raw_k4,
                                  const float* __restrict__ k_norm,
                                  DBlockQ8_0* __restrict__ pooled_q8_dst,
                                  uint32_t idx_dim, uint32_t pool_sz,
                                  uint32_t rotary_dim, double theta,
                                  int32_t first_pos, float eps) {
    const uint32_t d = threadIdx.x;  // 0..127 (4 warps = 4 Q8_0 blocks of 32!)
    __shared__ float smem[32];
    __shared__ float buf[128];
    __shared__ float s_inv;

    float mean = 0.0f;
    for (uint32_t m = 0; m < pool_sz; m++) mean += raw_k4[m * idx_dim + d];
    mean /= float(pool_sz);
    float sq = block_sum(mean * mean, smem);
    if (d == 0) s_inv = rsqrtf(sq / float(idx_dim) + eps);
    __syncthreads();
    buf[d] = mean * s_inv * k_norm[d];
    __syncthreads();
    const uint32_t half = rotary_dim >> 1;
    float out_v = buf[d];
    if (d < half) {
        float cs, sn;
        d_rope_sincos(first_pos, d, rotary_dim, theta, cs, sn);
        out_v = buf[d] * cs - buf[d + half] * sn;
    } else if (d < rotary_dim) {
        uint32_t j = d - half;
        float cs, sn;
        d_rope_sincos(first_pos, j, rotary_dim, theta, cs, sn);
        out_v = buf[j] * sn + buf[d] * cs;
    }
    // Warp-level Q8_0 quantization: each warp (32 lanes) quantizes 1 block of 32!
    const uint32_t b = d >> 5;
    const uint32_t lane = d & 31;
    float amax = fabsf(out_v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float sc = amax / 127.0f;
    float isc = sc > 0.0f ? (1.0f / sc) : 0.0f;
    if (lane == 0) {
        pooled_q8_dst[b].d = d_float_to_half(sc);
    }
    int q = __float2int_rn(out_v * isc);
    q = max(-127, min(127, q));
    pooled_q8_dst[b].qs[lane] = int8_t(q);
}

void launch_qsa_pool_key_q8(const float* d_raw_k4, const float* d_k_norm,
                            void* d_pooled_q8_dst, uint32_t idx_dim,
                            uint32_t pool_sz, uint32_t rotary_dim, double theta,
                            int32_t first_pos, float eps, cudaStream_t stream) {
    k_qsa_pool_key_q8<<<1, idx_dim, 0, stream>>>(
        d_raw_k4, d_k_norm, static_cast<DBlockQ8_0*>(d_pooled_q8_dst),
        idx_dim, pool_sz, rotary_dim, theta, first_pos, eps);
}

__global__ void k_qsa_idx_tail_update_batch(const float* __restrict__ idx_k_raw,
                                            float* __restrict__ idx_raw_tail,
                                            const float* __restrict__ k_norm,
                                            uint8_t* __restrict__ idx_pool_q8,
                                            size_t idx_pool_row_bytes,
                                            float* __restrict__ snap_base,
                                            size_t snap_stride,
                                            uint32_t start_pos_val, uint32_t B,
                                            uint32_t idx_dim, uint32_t pool_sz,
                                            uint32_t rotary_dim, double theta,
                                            float eps,
                                            const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t start_pos = d_pos_ptr ? *d_pos_ptr : start_pos_val;
    const uint32_t d = threadIdx.x;  // 0..127
    __shared__ float smem[32];
    __shared__ float buf[128];
    __shared__ float s_inv;
    const uint32_t half = rotary_dim >> 1;
    const uint32_t b = d >> 5;
    const uint32_t lane = d & 31;

    for (uint32_t t = 0; t < B; t++) {
        const uint32_t cp = start_pos + t;
        const uint32_t nt = cp + 1;
        const uint32_t tail_slot = cp % pool_sz;
        idx_raw_tail[size_t(tail_slot) * idx_dim + d] = idx_k_raw[size_t(t) * idx_dim + d];
        __syncthreads();

        if (nt % pool_sz == 0) {
            const uint32_t bi = nt / pool_sz - 1;
            const int32_t first_pos = int32_t(cp) - int32_t(pool_sz) + 1;
            float mean = 0.0f;
            for (uint32_t m = 0; m < pool_sz; m++) mean += idx_raw_tail[size_t(m) * idx_dim + d];
            mean /= float(pool_sz);
            float sq = block_sum(mean * mean, smem);
            if (d == 0) s_inv = rsqrtf(sq / float(idx_dim) + eps);
            __syncthreads();
            buf[d] = mean * s_inv * k_norm[d];
            __syncthreads();
            float out_v = buf[d];
            if (d < half) {
                float cs, sn;
                d_rope_sincos(first_pos, d, rotary_dim, theta, cs, sn);
                out_v = buf[d] * cs - buf[d + half] * sn;
            } else if (d < rotary_dim) {
                uint32_t j = d - half;
                float cs, sn;
                d_rope_sincos(first_pos, j, rotary_dim, theta, cs, sn);
                out_v = buf[j] * sn + buf[d] * cs;
            }
            float amax = fabsf(out_v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float sc = amax / 127.0f;
            float isc = sc > 0.0f ? (1.0f / sc) : 0.0f;
            auto* dst = reinterpret_cast<DBlockQ8_0*>(idx_pool_q8 + size_t(bi) * idx_pool_row_bytes);
            if (lane == 0) {
                dst[b].d = d_float_to_half(sc);
            }
            int q = __float2int_rn(out_v * isc);
            q = max(-127, min(127, q));
            dst[b].qs[lane] = int8_t(q);
            __syncthreads();
        }

        if (snap_base && t + 1u < B) {
            float* sn = snap_base + size_t(t) * snap_stride;
            for (uint32_t m = 0; m < pool_sz; m++) {
                sn[size_t(m) * idx_dim + d] = idx_raw_tail[size_t(m) * idx_dim + d];
            }
        }
        __syncthreads();
    }
}

void launch_qsa_idx_tail_update_batch(const float* d_idx_k_raw, float* d_idx_raw_tail,
                                      const float* d_k_norm, uint8_t* d_idx_pool_q8,
                                      size_t idx_pool_row_bytes,
                                      float* d_snap_base, size_t snap_stride,
                                      uint32_t start_pos, uint32_t B, uint32_t idx_dim,
                                      uint32_t pool_sz, uint32_t rotary_dim, double theta,
                                      float eps, cudaStream_t stream,
                                      const uint32_t* d_pos_ptr) {
    k_qsa_idx_tail_update_batch<<<1, idx_dim, 0, stream>>>(
        d_idx_k_raw, d_idx_raw_tail, d_k_norm, d_idx_pool_q8, idx_pool_row_bytes,
        d_snap_base, snap_stride, start_pos, B, idx_dim, pool_sz, rotary_dim, theta, eps, d_pos_ptr);
}

// Preallocated small internal scratch buffers (zero lazy cudaMalloc after init_all!)

__global__ void k_qsa_iq_norm_rope_batch(float* __restrict__ iq,
                                         const float* __restrict__ q_norm,
                                         int32_t* __restrict__ iq_i8,
                                         float* __restrict__ iq_sc,
                                         uint32_t idx_heads, uint32_t idx_dim,
                                         uint32_t rotary_dim, double theta,
                                         int32_t start_pos_val, float eps,
                                         const uint32_t* __restrict__ d_pos_ptr) {
    const int32_t start_pos = d_pos_ptr ? int32_t(*d_pos_ptr) : start_pos_val;
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const int32_t pos = start_pos + int32_t(t);
    const uint32_t d = threadIdx.x;  // 0..127
    __shared__ float smem[32];
    __shared__ float buf[128];
    __shared__ float s_inv;
    float* qh = iq + (size_t(t) * idx_heads + h) * idx_dim;
    float v = qh[d];
    float sq = block_sum(v * v, smem);
    if (d == 0) s_inv = rsqrtf(sq / float(idx_dim) + eps);
    __syncthreads();
    buf[d] = v * s_inv * q_norm[d];
    __syncthreads();
    const uint32_t half = rotary_dim >> 1;
    if (d < half) {
        float cs, sn;
        d_rope_sincos(pos, d, rotary_dim, theta, cs, sn);
        float x0 = buf[d], x1 = buf[d + half];
        float r0 = x0 * cs - x1 * sn;
        float r1 = x0 * sn + x1 * cs;
        qh[d] = r0;
        qh[d + half] = r1;
        buf[d] = r0;
        buf[d + half] = r1;
    } else if (d >= rotary_dim) {
        qh[d] = buf[d];
    }
    if (iq_i8 && idx_dim == 128u) {
        __syncthreads();
        const uint32_t b = d >> 5;
        const uint32_t lane = d & 31u;
        const float rv = buf[d];
        float amax = fabsf(rv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float sc = amax / 127.0f;
        const float id = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int q = __float2int_rn(rv * id);
        q = max(-127, min(127, q));
        const uint32_t qb = uint32_t(int8_t(q)) & 0xFFu;
        const uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, qb, 1);
        const uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, qb, 2);
        const uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, qb, 3);
        const uint32_t idx_thb = (t * idx_heads + h) * 4u + b;
        if ((lane & 3u) == 0u) {
            iq_i8[idx_thb * 8u + (lane >> 2)] =
                int32_t(qb | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
        if (lane == 0u) iq_sc[idx_thb] = sc;
    }
}

// 4-lane-per-pool __dp4a 256K Q8_0 Indexer Score (32 pools/block, 2 shuffles/dot, ~237 GB/s hardware peak!)
template <uint32_t TB>
__global__ void k_qsa_indexer_score_dp4a_4t(const int32_t* __restrict__ iq_i8,
                                            const float* __restrict__ iq_sc,
                                            const DBlockQ8_0* __restrict__ pooled_q8,
                                            float* __restrict__ scores,
                                            uint32_t scores_stride,
                                            uint32_t max_n_pools_val,
                                            uint32_t start_pos_val, uint32_t pool_sz,
                                            const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t start_pos = d_pos_ptr ? *d_pos_ptr : start_pos_val;
    const uint32_t max_n_pools = d_pos_ptr ? ((start_pos + TB) / pool_sz) : max_n_pools_val;
    __shared__ int32_t sh_q[TB][4][4][8];
    __shared__ float sh_qs[TB][4][4];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < TB * 4u * 4u * 8u; i += blockDim.x) {
        reinterpret_cast<int32_t*>(sh_q)[i] = iq_i8[i];
    }
    if (tid < TB * 4u * 4u) {
        reinterpret_cast<float*>(sh_qs)[tid] = iq_sc[tid];
    }
    __syncthreads();

    const uint32_t pool_id0 = (blockIdx.x * blockDim.x + tid) >> 2;
    const uint32_t stride_p = (gridDim.x * blockDim.x) >> 2;
    const uint32_t b = tid & 3u;
    const uint32_t lane4_mask = 0xFu << (tid & 28u);
    const float inv_s = rsqrtf(128.0f);

    for (uint32_t p = pool_id0; p < max_n_pools; p += stride_p) {
        const DBlockQ8_0* kb = pooled_q8 + size_t(p) * 4u + b;
        const float kd = d_half_to_float(kb->d) * inv_s;
        int32_t kw[8];
        const uint16_t* k16 = reinterpret_cast<const uint16_t*>(kb->qs);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            kw[j] = int32_t(uint32_t(k16[2 * j]) | (uint32_t(k16[2 * j + 1]) << 16));
        }

        #pragma unroll
        for (uint32_t t = 0; t < TB; t++) {
            float total = 0.0f;
            #pragma unroll
            for (uint32_t h = 0; h < 4; h++) {
                int32_t acc = 0;
                #pragma unroll
                for (int j = 0; j < 8; j++) acc = __dp4a(kw[j], sh_q[t][h][b][j], acc);
                float v = float(acc) * (kd * sh_qs[t][h][b]);
                v += __shfl_xor_sync(lane4_mask, v, 1);
                v += __shfl_xor_sync(lane4_mask, v, 2);
                if (v > 0.0f) total += v;
            }
            if (b == 0u && p < (start_pos + t + 1u) / pool_sz) {
                scores[size_t(t) * scores_stride + p] = total;
            }
        }
    }
}

// Fused Q8_0 Indexer Score + 2048-bin Histogram (eliminates separate hist pass & 7.5 MB score read!)
template <uint32_t TB>
__global__ void k_qsa_indexer_score_dp4a_4t_hist(const int32_t* __restrict__ iq_i8,
                                                 const float* __restrict__ iq_sc,
                                                 const DBlockQ8_0* __restrict__ pooled_q8,
                                                 float* __restrict__ scores,
                                                 uint32_t scores_stride,
                                                 uint32_t max_n_pools_val,
                                                 uint32_t start_pos_val, uint32_t pool_sz,
                                                 uint32_t* __restrict__ hist_all,
                                                 const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t start_pos = d_pos_ptr ? *d_pos_ptr : start_pos_val;
    const uint32_t max_n_pools = d_pos_ptr ? ((start_pos + TB) / pool_sz) : max_n_pools_val;
    __shared__ int32_t sh_q[TB][4][4][8];
    __shared__ float sh_qs[TB][4][4];
    __shared__ uint32_t sh_hist[TB][kTopkBinsConst];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < TB * 4u * 4u * 8u; i += blockDim.x) {
        reinterpret_cast<int32_t*>(sh_q)[i] = iq_i8[i];
    }
    if (tid < TB * 4u * 4u) {
        reinterpret_cast<float*>(sh_qs)[tid] = iq_sc[tid];
    }
    for (uint32_t i = tid; i < TB * kTopkBinsConst; i += blockDim.x) {
        reinterpret_cast<uint32_t*>(sh_hist)[i] = 0u;
    }
    __syncthreads();

    const uint32_t pool_id0 = (blockIdx.x * blockDim.x + tid) >> 2;
    const uint32_t stride_p = (gridDim.x * blockDim.x) >> 2;
    const uint32_t b = tid & 3u;
    const uint32_t lane4_mask = 0xFu << (tid & 28u);
    const float inv_s = rsqrtf(128.0f);

    for (uint32_t p = pool_id0; p < max_n_pools; p += stride_p) {
        const DBlockQ8_0* kb = pooled_q8 + size_t(p) * 4u + b;
        const float kd = d_half_to_float(kb->d) * inv_s;
        int32_t kw[8];
        const uint16_t* k16 = reinterpret_cast<const uint16_t*>(kb->qs);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            kw[j] = int32_t(uint32_t(k16[2 * j]) | (uint32_t(k16[2 * j + 1]) << 16));
        }

        #pragma unroll
        for (uint32_t t = 0; t < TB; t++) {
            float total = 0.0f;
            #pragma unroll
            for (uint32_t h = 0; h < 4; h++) {
                int32_t acc = 0;
                #pragma unroll
                for (int j = 0; j < 8; j++) acc = __dp4a(kw[j], sh_q[t][h][b][j], acc);
                float v = float(acc) * (kd * sh_qs[t][h][b]);
                v += __shfl_xor_sync(lane4_mask, v, 1);
                v += __shfl_xor_sync(lane4_mask, v, 2);
                if (v > 0.0f) total += v;
            }
            if (b == 0u && p < (start_pos + t + 1u) / pool_sz) {
                const float s = fmaxf(total, 0.0f);
                scores[size_t(t) * scores_stride + p] = total;
                const uint32_t bin = (__float_as_uint(s) >> 20) & (kTopkBinsConst - 1u);
                atomicAdd(&sh_hist[t][bin], 1u);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) {
        uint32_t* gh = hist_all + size_t(t) * kTopkBinsConst;
        for (uint32_t i = tid; i < kTopkBinsConst; i += blockDim.x) {
            const uint32_t c = sh_hist[t][i];
            if (c) atomicAdd(&gh[i], c);
        }
    }
}

void configure_hist_smem() {
    cudaFuncSetAttribute(k_qsa_indexer_score_dp4a_4t_hist<1>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(k_qsa_indexer_score_dp4a_4t_hist<2>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(k_qsa_indexer_score_dp4a_4t_hist<3>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(k_qsa_indexer_score_dp4a_4t_hist<4>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
}

// Generic fallback: reads each 256K Q8_0 pooled key ONCE and scores ALL B <= 8 tokens simultaneously
template <uint32_t TB>
__global__ void k_qsa_indexer_score_q8_batch(const float* __restrict__ iq,
                                             const DBlockQ8_0* __restrict__ pooled_q8,
                                             float* __restrict__ scores,
                                             uint32_t scores_stride,
                                             uint32_t max_n_pools,
                                             uint32_t start_pos, uint32_t pool_sz,
                                             uint32_t B, uint32_t idx_heads,
                                             uint32_t idx_dim) {
    const uint32_t p = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (p >= max_n_pools) return;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t blk_per_pool = idx_dim >> 5;  // 4
    const DBlockQ8_0* kb = pooled_q8 + size_t(p) * blk_per_pool;
    // 32 lanes * 4 elems = 128 = idx_dim -> 8 lanes per Q8_0 block!
    const uint32_t sb = lane >> 3;
    const uint32_t so = (lane & 7) * 4;
    const float sc = d_half_to_float(kb[sb].d);
    const uint16_t* qp = reinterpret_cast<const uint16_t*>(kb[sb].qs + so);
    const uint16_t p0 = qp[0], p1 = qp[1];
    const float k0 = sc * float(int8_t(p0 & 0xFF));
    const float k1 = sc * float(int8_t(p0 >> 8));
    const float k2 = sc * float(int8_t(p1 & 0xFF));
    const float k3 = sc * float(int8_t(p1 >> 8));

    const float inv_s = rsqrtf(float(idx_dim));
    const uint32_t xoff = sb * 32 + so;
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) {
        if (t < B) {
            const uint32_t np_t = (start_pos + t + 1) / pool_sz;
            if (p < np_t) {
                const float* iqt = iq + size_t(t) * idx_heads * idx_dim;
                float total = 0.0f;
                for (uint32_t h = 0; h < idx_heads; h++) {
                    float4 qv = *reinterpret_cast<const float4*>(iqt + h * idx_dim + xoff);
                    float d = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
                    d = warp_sum(d);
                    if (lane == 0 && d > 0.0f) total += d;
                }
                if (lane == 0) scores[size_t(t) * scores_stride + p] = total * inv_s;
            }
        }
    }
}

void launch_qsa_indexer_score_q8_batch(float* d_iq, const float* d_q_norm,
                                       const void* d_pooled_q8, float* d_scores,
                                       uint32_t scores_stride,
                                       uint32_t max_n_pools, uint32_t start_pos,
                                       uint32_t pool_sz, uint32_t B,
                                       uint32_t idx_heads, uint32_t idx_dim,
                                       uint32_t rotary_dim, double theta,
                                       float eps, cudaStream_t stream,
                                       const uint32_t* d_pos_ptr) {
    const bool fast_dp4a = (idx_heads == 4u && idx_dim == 128u && B >= 1u && B <= 8u);
    if (fast_dp4a) ensure_internal_scratch();
    dim3 qgrid(idx_heads, B);
    k_qsa_iq_norm_rope_batch<<<qgrid, idx_dim, 0, stream>>>(
        d_iq, d_q_norm, fast_dp4a ? g_iq_i8 : nullptr, fast_dp4a ? g_iq_sc : nullptr,
        idx_heads, idx_dim, rotary_dim, theta, int32_t(start_pos), eps, d_pos_ptr);
    if (max_n_pools > 0 || d_pos_ptr != nullptr) {
        if (fast_dp4a) {
            const uint32_t gx = d_pos_ptr ? 192u : min(192u, (max_n_pools + 31u) >> 5);
            if (B == 1) {
                k_qsa_indexer_score_dp4a_4t<1><<<gx, 128, 0, stream>>>(
                    g_iq_i8, g_iq_sc, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                    scores_stride, max_n_pools, start_pos, pool_sz, d_pos_ptr);
            } else if (B == 2) {
                k_qsa_indexer_score_dp4a_4t<2><<<gx, 128, 0, stream>>>(
                    g_iq_i8, g_iq_sc, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                    scores_stride, max_n_pools, start_pos, pool_sz, d_pos_ptr);
            } else if (B == 3) {
                k_qsa_indexer_score_dp4a_4t<3><<<gx, 128, 0, stream>>>(
                    g_iq_i8, g_iq_sc, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                    scores_stride, max_n_pools, start_pos, pool_sz, d_pos_ptr);
            } else if (B == 4) {
                k_qsa_indexer_score_dp4a_4t<4><<<gx, 128, 0, stream>>>(
                    g_iq_i8, g_iq_sc, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                    scores_stride, max_n_pools, start_pos, pool_sz, d_pos_ptr);
            } else if (B == 5) {
                k_qsa_indexer_score_dp4a_4t<5><<<gx, 128, 0, stream>>>(
                    g_iq_i8, g_iq_sc, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                    scores_stride, max_n_pools, start_pos, pool_sz, d_pos_ptr);
            } else if (B == 6) {
                k_qsa_indexer_score_dp4a_4t<6><<<gx, 128, 0, stream>>>(
                    g_iq_i8, g_iq_sc, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                    scores_stride, max_n_pools, start_pos, pool_sz, d_pos_ptr);
            } else if (B == 7) {
                k_qsa_indexer_score_dp4a_4t<7><<<gx, 128, 0, stream>>>(
                    g_iq_i8, g_iq_sc, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                    scores_stride, max_n_pools, start_pos, pool_sz, d_pos_ptr);
            } else {
                k_qsa_indexer_score_dp4a_4t<8><<<gx, 128, 0, stream>>>(
                    g_iq_i8, g_iq_sc, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                    scores_stride, max_n_pools, start_pos, pool_sz, d_pos_ptr);
            }
            return;
        }
        const uint32_t gx = (max_n_pools + kWarpsPerBlock - 1) / kWarpsPerBlock;
        if (B == 1) {
            k_qsa_indexer_score_q8_batch<1><<<gx, kWarpsPerBlock * 32, 0, stream>>>(
                d_iq, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                scores_stride, max_n_pools, start_pos, pool_sz, 1, idx_heads, idx_dim);
        } else if (B == 2) {
            k_qsa_indexer_score_q8_batch<2><<<gx, kWarpsPerBlock * 32, 0, stream>>>(
                d_iq, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                scores_stride, max_n_pools, start_pos, pool_sz, 2, idx_heads, idx_dim);
        } else if (B == 3) {
            k_qsa_indexer_score_q8_batch<3><<<gx, kWarpsPerBlock * 32, 0, stream>>>(
                d_iq, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                scores_stride, max_n_pools, start_pos, pool_sz, 3, idx_heads, idx_dim);
        } else if (B <= 4) {
            k_qsa_indexer_score_q8_batch<4><<<gx, kWarpsPerBlock * 32, 0, stream>>>(
                d_iq, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                scores_stride, max_n_pools, start_pos, pool_sz, B, idx_heads, idx_dim);
        } else {
            k_qsa_indexer_score_q8_batch<8><<<gx, kWarpsPerBlock * 32, 0, stream>>>(
                d_iq, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                scores_stride, max_n_pools, start_pos, pool_sz, B, idx_heads, idx_dim);
        }
    }
}

__device__ __forceinline__ int32_t d_q4_0_unpack4(const uint8_t* qs, uint32_t sub) {
    const uint32_t j0 = (sub & 3u) * 4u;
    const uint32_t sh = (sub >= 4u) ? 4u : 0u;
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(qs + j0);
    const uint32_t raw = uint32_t(p16[0]) | (uint32_t(p16[1]) << 16);
    const uint32_t v = (raw >> sh) & 0x0F0F0F0Fu;
    // Branch-free, borrow-free signed int8 subtract-8 for nibbles in [0..15] -> [-8..7].
    return int32_t((v & 0x07070707u) | (((~v) & 0x08080808u) * 0x1Fu));
}

__device__ __forceinline__ float d_q4_0_val(const DBlockQ4_0& blk, uint32_t dj) {
    const uint8_t b = blk.qs[dj & 15u];
    const int q = int((dj < 16u) ? (b & 0xFu) : (b >> 4)) - 8;
    return d_half_to_float(blk.d) * float(q);
}

// 64-Thread (2-Warp, 4 elems/thread, float4 + uint16_t) Tile-4 GQA-8 Split-K Flash-Decoding!
// Supports both Q8_0 (IsQ4Kv=false) and Q4_0 (IsQ4Kv=true) KV caches.
// grid = (n_kv_heads=2, B, kGqaSplits=24)
template <bool Indexed, bool IsQ4Kv = false>
__global__ void k_qsa_attn_q8_gqa8_splitk(
    const float* __restrict__ q,
    const void* __restrict__ k_kv,
    const void* __restrict__ v_kv,
    const uint32_t* __restrict__ tok_kv_map, uint32_t map_stride,
    const uint32_t* __restrict__ tok_n_sel, const uint32_t* __restrict__ d_pos_causal,
    uint32_t n_sel_flat,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    uint32_t n_heads, uint32_t n_kv_heads) {
    constexpr uint32_t D = 256;
    constexpr float kLog2E = 1.4426950408889634f;
    const uint32_t kh = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    const uint32_t tid = threadIdx.x;       // 0..63 (4 consecutive elements per thread)
    const uint32_t wid = tid >> 5;          // 0 or 1
    const uint32_t lane = tid & 31u;
    const uint32_t db = tid >> 3;           // 0..7 (block index in head)
    const uint32_t sub = tid & 7u;          // 0..7 (4-element group inside 32-elem block)
    const uint32_t doff = sub * 4u;         // 0, 4, ..., 28
    const uint32_t d4 = tid * 4u;           // 0, 4, ..., 252
    const uint32_t n_sel = Indexed ? tok_n_sel[t]
                                   : (d_pos_causal ? (*d_pos_causal + t + 1u)
                                                   : (tok_n_sel ? tok_n_sel[0] : n_sel_flat));
    const uint32_t kv_blks_per_tok = n_kv_heads * 8u;

    const uint32_t chunk = (n_sel + kGqaSplits - 1u) / kGqaSplits;
    const uint32_t j0 = sp * chunk;
    const uint32_t j1 = min(j0 + chunk, n_sel);
    const uint32_t* map_t = Indexed ? (tok_kv_map + size_t(t) * map_stride) : nullptr;

    const float inv_s = rsqrtf(float(D)) * kLog2E;
    int32_t qi[8];
    float q_sc[8];
    float4 acc[8];
    const size_t q_base = (size_t(t) * n_heads + kh * 8u) * D + d4;
    #pragma unroll
    for (uint32_t g = 0; g < 8; g++) {
        const float4 qv = *reinterpret_cast<const float4*>(q + q_base + size_t(g) * D);
        float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float sc = amax / 127.0f;
        const float id = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(qv.x * id)));
        const int q1 = max(-127, min(127, __float2int_rn(qv.y * id)));
        const int q2 = max(-127, min(127, __float2int_rn(qv.z * id)));
        const int q3 = max(-127, min(127, __float2int_rn(qv.w * id)));
        qi[g] = int32_t((uint32_t(q0) & 0xFFu) | ((uint32_t(q1) & 0xFFu) << 8) |
                        ((uint32_t(q2) & 0xFFu) << 16) | ((uint32_t(q3) & 0xFFu) << 24));
        q_sc[g] = sc * inv_s;
        acc[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __shared__ float sh_warp[4][8][2];
    __shared__ float sh_alpha[8], sh_p[4][8], sh_m[8], sh_l[8];
    if (tid < 8u) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; }
    __syncthreads();

    for (uint32_t jb = j0; jb < j1; jb += 4u) {
        const uint32_t cnt = min(4u, j1 - jb);
        uint32_t us[4];
        #pragma unroll
        for (uint32_t k = 0; k < 4; k++) {
            if (k < cnt) {
                const uint32_t u = Indexed ? map_t[jb + k] : (jb + k);
                us[k] = u;
                float kd_sc;
                int32_t kw;
                if constexpr (IsQ4Kv) {
                    const DBlockQ4_0* kb = static_cast<const DBlockQ4_0*>(k_kv) + size_t(u) * kv_blks_per_tok + kh * 8u;
                    kd_sc = d_half_to_float(kb[db].d);
                    kw = d_q4_0_unpack4(kb[db].qs, sub);
                } else {
                    const DBlockQ8_0* kb = static_cast<const DBlockQ8_0*>(k_kv) + size_t(u) * kv_blks_per_tok + kh * 8u;
                    kd_sc = d_half_to_float(kb[db].d);
                    const uint16_t* kp = reinterpret_cast<const uint16_t*>(kb[db].qs + doff);
                    kw = int32_t(uint32_t(kp[0]) | (uint32_t(kp[1]) << 16));
                }
                #pragma unroll
                for (uint32_t g = 0; g < 8; g++) {
                    int32_t idot = __dp4a(qi[g], kw, 0);
                    idot += __shfl_down_sync(0xFFFFFFFFu, idot, 4);
                    idot += __shfl_down_sync(0xFFFFFFFFu, idot, 2);
                    idot += __shfl_down_sync(0xFFFFFFFFu, idot, 1);
                    float dot = float(idot) * (kd_sc * q_sc[g]);
                    dot += __shfl_down_sync(0xFFFFFFFFu, dot, 16);
                    dot += __shfl_down_sync(0xFFFFFFFFu, dot, 8);
                    if (lane == 0u) sh_warp[k][g][wid] = dot;
                }
            }
        }
        __syncthreads();

        if (tid < 8u) {
            float sc[4];
            float m_tile = sh_m[tid];
            #pragma unroll
            for (uint32_t k = 0; k < 4; k++) {
                if (k < cnt) {
                    float s = sh_warp[k][tid][0] + sh_warp[k][tid][1];
                    sc[k] = s;
                    m_tile = fmaxf(m_tile, s);
                }
            }
            const float alpha = exp2f(sh_m[tid] - m_tile);
            sh_alpha[tid] = alpha;
            float l_new = sh_l[tid] * alpha;
            #pragma unroll
            for (uint32_t k = 0; k < 4; k++) {
                if (k < cnt) {
                    float pv = exp2f(sc[k] - m_tile);
                    sh_p[k][tid] = pv;
                    l_new += pv;
                }
            }
            sh_m[tid] = m_tile;
            sh_l[tid] = l_new;
        }
        float4 vd_t[4];
        #pragma unroll
        for (uint32_t k = 0; k < 4; k++) {
            if (k < cnt) {
                if constexpr (IsQ4Kv) {
                    const DBlockQ4_0* vb = static_cast<const DBlockQ4_0*>(v_kv) + size_t(us[k]) * kv_blks_per_tok + kh * 8u;
                    const float vs = d_half_to_float(vb[db].d);
                    const uint32_t vw = uint32_t(d_q4_0_unpack4(vb[db].qs, sub));
                    vd_t[k] = make_float4(vs * float(int8_t(vw & 0xFFu)),
                                          vs * float(int8_t((vw >> 8) & 0xFFu)),
                                          vs * float(int8_t((vw >> 16) & 0xFFu)),
                                          vs * float(int8_t((vw >> 24) & 0xFFu)));
                } else {
                    const DBlockQ8_0* vb = static_cast<const DBlockQ8_0*>(v_kv) + size_t(us[k]) * kv_blks_per_tok + kh * 8u;
                    const float vs = d_half_to_float(vb[db].d);
                    const uint16_t* vp = reinterpret_cast<const uint16_t*>(vb[db].qs + doff);
                    const uint16_t p0 = vp[0], p1 = vp[1];
                    vd_t[k] = make_float4(vs * float(int8_t(p0 & 0xFF)), vs * float(int8_t(p0 >> 8)),
                                          vs * float(int8_t(p1 & 0xFF)), vs * float(int8_t(p1 >> 8)));
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t g = 0; g < 8; g++) {
            const float al = sh_alpha[g];
            float4 a = make_float4(acc[g].x * al, acc[g].y * al, acc[g].z * al, acc[g].w * al);
            #pragma unroll
            for (uint32_t k = 0; k < 4; k++) {
                if (k < cnt) {
                    const float pv = sh_p[k][g];
                    a.x = fmaf(pv, vd_t[k].x, a.x);
                    a.y = fmaf(pv, vd_t[k].y, a.y);
                    a.z = fmaf(pv, vd_t[k].z, a.z);
                    a.w = fmaf(pv, vd_t[k].w, a.w);
                }
            }
            acc[g] = a;
        }
    }

    // Store partial accumulators (float4) and log2-space max/sum for gqa8_reduce!
    #pragma unroll
    for (uint32_t g = 0; g < 8; g++) {
        const uint32_t idx = (t * n_heads + kh * 8u + g) * kGqaSplits + sp;
        *reinterpret_cast<float4*>(part_acc + size_t(idx) * D + d4) = acc[g];
    }
    if (tid < 8u) {
        const uint32_t idx = (t * n_heads + kh * 8u + tid) * kGqaSplits + sp;
        part_m[idx] = sh_m[tid];
        part_l[idx] = sh_l[tid];
    }
}

// 64-Thread float4 Split-K Reduce (1 warp computes all 24 exp2f weights once per head!)
__global__ void k_qsa_attn_q8_gqa8_reduce(
    const float* __restrict__ part_acc, const float* __restrict__ part_m,
    const float* __restrict__ part_l, const float* __restrict__ gate,
    float* __restrict__ att, uint32_t n_heads, uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;  // 0..63
    const uint32_t d4 = tid * 4u;
    const uint32_t base = (t * n_heads + h) * kGqaSplits;
    __shared__ float sh_w[kGqaSplits];
    __shared__ float sh_inv_l;

    if (tid < 32u) {
        const float lp = (tid < kGqaSplits) ? part_l[base + tid] : 0.0f;
        const float mp = (lp > 0.0f) ? part_m[base + tid] : -1e30f;
        float m_all = mp;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            m_all = fmaxf(m_all, __shfl_xor_sync(0xFFFFFFFFu, m_all, off));
        const float w = (lp > 0.0f) ? exp2f(mp - m_all) : 0.0f;
        if (tid < kGqaSplits) sh_w[tid] = w;
        float l_all = lp * w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            l_all += __shfl_xor_sync(0xFFFFFFFFu, l_all, off);
        if (tid == 0u) sh_inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    }
    __syncthreads();

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (uint32_t sp = 0; sp < kGqaSplits; sp++) {
        const float w = sh_w[sp];
        if (w > 0.0f) {
            const float4 p = *reinterpret_cast<const float4*>(
                part_acc + size_t(base + sp) * head_dim + d4);
            acc.x = fmaf(p.x, w, acc.x);
            acc.y = fmaf(p.y, w, acc.y);
            acc.z = fmaf(p.z, w, acc.z);
            acc.w = fmaf(p.w, w, acc.w);
        }
    }
    const size_t off = (size_t(t) * n_heads + h) * head_dim + d4;
    const float4 gv = *reinterpret_cast<const float4*>(gate + off);
    const float inv_l = sh_inv_l;
    *reinterpret_cast<float4*>(att + off) = make_float4(
        (acc.x * inv_l) * d_sigmoid(gv.x),
        (acc.y * inv_l) * d_sigmoid(gv.y),
        (acc.z * inv_l) * d_sigmoid(gv.z),
        (acc.w * inv_l) * d_sigmoid(gv.w));
}

// Generic fallback Split-K Flash-Decoding for non-8x GQA ratios
static constexpr uint32_t kIdxAttnSplits = 4;

__global__ void k_qsa_attn_q8_indexed_splitk(
    const float* __restrict__ q,
    const DBlockQ8_0* __restrict__ k_union,
    const DBlockQ8_0* __restrict__ v_union,
    const uint32_t* __restrict__ tok_kv_map, uint32_t map_stride,
    const uint32_t* __restrict__ tok_n_sel,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    const uint32_t d = threadIdx.x;
    const uint32_t n_sel = tok_n_sel[t];
    const uint32_t gqa = n_heads / n_kv_heads;
    const uint32_t kh = h / gqa;
    const uint32_t blk_per_head = head_dim >> 5;
    const uint32_t kv_blks_per_tok = n_kv_heads * blk_per_head;
    const uint32_t db = d >> 5;
    const uint32_t dj = d & 31;

    const uint32_t chunk = (n_sel + kIdxAttnSplits - 1) / kIdxAttnSplits;
    const uint32_t j0 = sp * chunk;
    const uint32_t j1 = min(j0 + chunk, n_sel);
    const uint32_t* map_t = tok_kv_map + size_t(t) * map_stride;

    const float qd = q[(size_t(t) * n_heads + h) * head_dim + d] * rsqrtf(float(head_dim));
    __shared__ float smem[32];
    __shared__ float s_score;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (uint32_t j = j0; j < j1; j++) {
        const uint32_t u = map_t[j];
        const DBlockQ8_0* kb = k_union + size_t(u) * kv_blks_per_tok + kh * blk_per_head;
        const float kd = d_half_to_float(kb[db].d) * float(kb[db].qs[dj]);
        float sc = block_sum(qd * kd, smem);
        if (d == 0) s_score = sc;
        __syncthreads();
        sc = s_score;

        float m_new = fmaxf(m_max, sc);
        float alpha = __expf(m_max - m_new);
        float p = __expf(sc - m_new);
        const DBlockQ8_0* vb = v_union + size_t(u) * kv_blks_per_tok + kh * blk_per_head;
        const float vd = d_half_to_float(vb[db].d) * float(vb[db].qs[dj]);
        acc = acc * alpha + p * vd;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }

    const uint32_t idx = (t * n_heads + h) * kIdxAttnSplits + sp;
    part_acc[size_t(idx) * head_dim + d] = acc;
    if (d == 0) {
        part_m[idx] = m_max;
        part_l[idx] = l_sum;
    }
}

__global__ void k_qsa_attn_q8_indexed_reduce(
    const float* __restrict__ part_acc, const float* __restrict__ part_m,
    const float* __restrict__ part_l, const float* __restrict__ gate,
    float* __restrict__ att, uint32_t n_heads, uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    const uint32_t base = (t * n_heads + h) * kIdxAttnSplits;
    float m_all = -1e30f;
    #pragma unroll
    for (uint32_t sp = 0; sp < kIdxAttnSplits; sp++) {
        if (part_l[base + sp] > 0.0f) m_all = fmaxf(m_all, part_m[base + sp]);
    }
    float l_all = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t sp = 0; sp < kIdxAttnSplits; sp++) {
        const float lp = part_l[base + sp];
        if (lp > 0.0f) {
            const float w = __expf(part_m[base + sp] - m_all);
            l_all += lp * w;
            acc += part_acc[size_t(base + sp) * head_dim + d] * w;
        }
    }
    const size_t off = (size_t(t) * n_heads + h) * head_dim + d;
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    att[off] = (acc * inv_l) * d_sigmoid(gate[off]);
}

__global__ void k_qsa_attn_q4_indexed_splitk(
    const float* __restrict__ q,
    const DBlockQ4_0* __restrict__ k_union,
    const DBlockQ4_0* __restrict__ v_union,
    const uint32_t* __restrict__ tok_kv_map, uint32_t map_stride,
    const uint32_t* __restrict__ tok_n_sel,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    const uint32_t d = threadIdx.x;
    const uint32_t n_sel = tok_n_sel[t];
    const uint32_t gqa = n_heads / n_kv_heads;
    const uint32_t kh = h / gqa;
    const uint32_t blk_per_head = head_dim >> 5;
    const uint32_t kv_blks_per_tok = n_kv_heads * blk_per_head;
    const uint32_t db = d >> 5;
    const uint32_t dj = d & 31u;

    const uint32_t chunk = (n_sel + kIdxAttnSplits - 1) / kIdxAttnSplits;
    const uint32_t j0 = sp * chunk;
    const uint32_t j1 = min(j0 + chunk, n_sel);
    const uint32_t* map_t = tok_kv_map + size_t(t) * map_stride;

    const float qd = q[(size_t(t) * n_heads + h) * head_dim + d] * rsqrtf(float(head_dim));
    __shared__ float smem[32];
    __shared__ float s_score;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (uint32_t j = j0; j < j1; j++) {
        const uint32_t u = map_t[j];
        const DBlockQ4_0* kb = k_union + size_t(u) * kv_blks_per_tok + kh * blk_per_head;
        const float kd = d_q4_0_val(kb[db], dj);
        float sc = block_sum(qd * kd, smem);
        if (d == 0) s_score = sc;
        __syncthreads();
        sc = s_score;

        const float m_new = fmaxf(m_max, sc);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(sc - m_new);
        const DBlockQ4_0* vb = v_union + size_t(u) * kv_blks_per_tok + kh * blk_per_head;
        const float vd = d_q4_0_val(vb[db], dj);
        acc = acc * alpha + p * vd;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }

    const uint32_t idx = (t * n_heads + h) * kIdxAttnSplits + sp;
    part_acc[size_t(idx) * head_dim + d] = acc;
    if (d == 0) {
        part_m[idx] = m_max;
        part_l[idx] = l_sum;
    }
}

void launch_qsa_attn_q8_indexed(const float* d_q, const float* d_gate,
                                const void* d_k_union_q8, const void* d_v_union_q8,
                                const uint32_t* d_tok_kv_map, uint32_t map_stride,
                                const uint32_t* d_tok_n_sel,
                                float* d_att, uint32_t B,
                                uint32_t n_heads, uint32_t n_kv_heads,
                                uint32_t head_dim, cudaStream_t stream) {
    ensure_internal_scratch();
    if (head_dim == 256 && n_heads == n_kv_heads * 8u) {
        dim3 g1(n_kv_heads, B, kGqaSplits);
        k_qsa_attn_q8_gqa8_splitk<true, false><<<g1, 64, 0, stream>>>(
            d_q, d_k_union_q8, d_v_union_q8,
            d_tok_kv_map, map_stride, d_tok_n_sel, nullptr, 0u,
            g_attn_pacc, g_attn_pm, g_attn_pl, n_heads, n_kv_heads);
        dim3 g2(n_heads, B);
        k_qsa_attn_q8_gqa8_reduce<<<g2, 64, 0, stream>>>(
            g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, n_heads, 256);
        return;
    }
    dim3 g1(n_heads, B, kIdxAttnSplits);
    k_qsa_attn_q8_indexed_splitk<<<g1, head_dim, 0, stream>>>(
        d_q, static_cast<const DBlockQ8_0*>(d_k_union_q8),
        static_cast<const DBlockQ8_0*>(d_v_union_q8),
        d_tok_kv_map, map_stride, d_tok_n_sel,
        g_attn_pacc, g_attn_pm, g_attn_pl, n_heads, n_kv_heads, head_dim);
    dim3 g2(n_heads, B);
    k_qsa_attn_q8_indexed_reduce<<<g2, head_dim, 0, stream>>>(
        g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, n_heads, head_dim);
}

void launch_qsa_attn_q4_indexed(const float* d_q, const float* d_gate,
                                const void* d_k_union_q4, const void* d_v_union_q4,
                                const uint32_t* d_tok_kv_map, uint32_t map_stride,
                                const uint32_t* d_tok_n_sel,
                                float* d_att, uint32_t B,
                                uint32_t n_heads, uint32_t n_kv_heads,
                                uint32_t head_dim, cudaStream_t stream) {
    ensure_internal_scratch();
    if (head_dim == 256 && n_heads == n_kv_heads * 8u) {
        dim3 g1(n_kv_heads, B, kGqaSplits);
        k_qsa_attn_q8_gqa8_splitk<true, true><<<g1, 64, 0, stream>>>(
            d_q, d_k_union_q4, d_v_union_q4,
            d_tok_kv_map, map_stride, d_tok_n_sel, nullptr, 0u,
            g_attn_pacc, g_attn_pm, g_attn_pl, n_heads, n_kv_heads);
        dim3 g2(n_heads, B);
        k_qsa_attn_q8_gqa8_reduce<<<g2, 64, 0, stream>>>(
            g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, n_heads, 256);
        return;
    }
    dim3 g1(n_heads, B, kIdxAttnSplits);
    k_qsa_attn_q4_indexed_splitk<<<g1, head_dim, 0, stream>>>(
        d_q, static_cast<const DBlockQ4_0*>(d_k_union_q4),
        static_cast<const DBlockQ4_0*>(d_v_union_q4),
        d_tok_kv_map, map_stride, d_tok_n_sel,
        g_attn_pacc, g_attn_pm, g_attn_pl, n_heads, n_kv_heads, head_dim);
    dim3 g2(n_heads, B);
    k_qsa_attn_q8_indexed_reduce<<<g2, head_dim, 0, stream>>>(
        g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, n_heads, head_dim);
}

__global__ void k_qsa_iq_norm_rope(float* __restrict__ iq,
                                   const float* __restrict__ q_norm,
                                   uint32_t idx_dim, uint32_t rotary_dim,
                                   double theta, int32_t pos, float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t d = threadIdx.x;  // 0..127
    __shared__ float smem[32];
    __shared__ float buf[128];
    __shared__ float s_inv;
    float* qh = iq + size_t(h) * idx_dim;
    float v = qh[d];
    float sq = block_sum(v * v, smem);
    if (d == 0) s_inv = rsqrtf(sq / float(idx_dim) + eps);
    __syncthreads();
    buf[d] = v * s_inv * q_norm[d];
    __syncthreads();
    const uint32_t half = rotary_dim >> 1;
    if (d < half) {
        float cs, sn;
        d_rope_sincos(pos, d, rotary_dim, theta, cs, sn);
        float x0 = buf[d], x1 = buf[d + half];
        qh[d] = x0 * cs - x1 * sn;
        qh[d + half] = x0 * sn + x1 * cs;
    } else if (d >= rotary_dim) {
        qh[d] = buf[d];
    }
}

// 4 warps per block = 4 pooled keys scored per block across up to 65,536 pools!
__global__ void k_qsa_indexer_score(const float* __restrict__ iq,
                                    const uint16_t* __restrict__ pooled_fp16,
                                    float* __restrict__ scores,
                                    uint32_t n_pools, uint32_t idx_heads,
                                    uint32_t idx_dim) {
    const uint32_t p = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (p >= n_pools) return;
    const uint32_t lane = threadIdx.x & 31;
    const uint16_t* kp = pooled_fp16 + size_t(p) * idx_dim;

    // Load 4 fp16 values of kp per lane (32 * 4 = 128 = idx_dim)
    uint2 raw = *reinterpret_cast<const uint2*>(kp + lane * 4);
    float k0 = d_half_to_float(raw.x & 0xFFFFu);
    float k1 = d_half_to_float(raw.x >> 16);
    float k2 = d_half_to_float(raw.y & 0xFFFFu);
    float k3 = d_half_to_float(raw.y >> 16);

    float total = 0.0f;
    for (uint32_t h = 0; h < idx_heads; h++) {
        float4 qv = *reinterpret_cast<const float4*>(iq + h * idx_dim + lane * 4);
        float d = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
        d = warp_sum(d);
        if (lane == 0 && d > 0.0f) total += d;
    }
    if (lane == 0) scores[p] = total * rsqrtf(float(idx_dim));
}

void launch_qsa_indexer_score(float* d_iq, const float* d_q_norm,
                              const uint16_t* d_pooled_fp16, float* d_scores,
                              uint32_t n_pools, uint32_t idx_heads, uint32_t idx_dim,
                              uint32_t rotary_dim, double theta, int32_t pos,
                              float eps, cudaStream_t stream) {
    k_qsa_iq_norm_rope<<<idx_heads, idx_dim, 0, stream>>>(
        d_iq, d_q_norm, idx_dim, rotary_dim, theta, pos, eps);
    if (n_pools > 0) {
        k_qsa_indexer_score<<<(n_pools + kWarpsPerBlock - 1) / kWarpsPerBlock,
                              kWarpsPerBlock * 32, 0, stream>>>(
            d_iq, d_pooled_fp16, d_scores, n_pools, idx_heads, idx_dim);
    }
}

// Exact 2048-bin GPU histogram Top-K filter for 256K QSA scores (>= 0).
// IEEE-754 non-negative float bits are monotonically ordered! Top 11 bits
// (bits 30..20, i.e., __float_as_uint(s) >> 20) map [0, +inf) to 2048 bins.
static constexpr uint32_t kTopkBins = 2048;

__global__ void k_qsa_topk_hist(const float* __restrict__ scores, uint32_t n,
                                uint32_t* __restrict__ hist) {
    __shared__ uint32_t sh[kTopkBins];
    for (uint32_t i = threadIdx.x; i < kTopkBins; i += blockDim.x) sh[i] = 0;
    __syncthreads();

    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float s = fmaxf(scores[i], 0.0f);
        uint32_t bin = (__float_as_uint(s) >> 20) & (kTopkBins - 1);
        atomicAdd(&sh[bin], 1u);
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < kTopkBins; i += blockDim.x) {
        uint32_t c = sh[i];
        if (c) atomicAdd(&hist[i], c);
    }
}

// 256-thread parallel reverse-prefix histogram threshold finder (replaces serial 1024/2048-bin scans!)
template <uint32_t N_BINS>
__device__ __forceinline__ uint32_t d_hist_find_thresh_256(
    const uint32_t* __restrict__ hist, uint32_t k, uint32_t tid,
    uint32_t* sh_warp_tot, uint32_t* sh_tb) {
    constexpr uint32_t E = N_BINS / 256u;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t b_hi = N_BINS - 1u - tid * E;

    uint32_t c[E];
    uint32_t my_sum = 0;
    #pragma unroll
    for (uint32_t e = 0; e < E; e++) {
        c[e] = hist[b_hi - e];
        my_sum += c[e];
    }

    uint32_t w_inc = my_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t v = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
        if (lane >= uint32_t(off)) w_inc += v;
    }
    if (lane == 31u) sh_warp_tot[wid] = w_inc;
    if (tid == 0u) *sh_tb = (k == 0u) ? (N_BINS - 1u) : 0u;
    __syncthreads();

    if (tid < 8u) {
        uint32_t wt = sh_warp_tot[tid];
        uint32_t w_pre = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t v = __shfl_up_sync(0xFFu, w_pre, off);
            if (tid >= uint32_t(off)) w_pre += v;
        }
        sh_warp_tot[tid] = w_pre - wt;
    }
    __syncthreads();

    const uint32_t prefix_after = sh_warp_tot[wid] + w_inc;
    const uint32_t prefix_before = prefix_after - my_sum;
    if (k > 0u && prefix_before < k && prefix_after >= k) {
        uint32_t acc = prefix_before;
        uint32_t tb = b_hi - (E - 1u);
        #pragma unroll
        for (uint32_t e = 0; e < E; e++) {
            if (acc + c[e] >= k) {
                tb = b_hi - e;
                break;
            }
            acc += c[e];
        }
        *sh_tb = tb;
    }
    __syncthreads();
    return *sh_tb;
}

__global__ void k_qsa_topk_find_thresh(const uint32_t* __restrict__ hist, uint32_t k,
                                       uint32_t* __restrict__ thresh_bin_out,
                                       uint32_t* __restrict__ counts) {
    __shared__ uint32_t sh_wt[8];
    __shared__ uint32_t sh_tb;
    const uint32_t tb = d_hist_find_thresh_256<kTopkBins>(hist, k, threadIdx.x, sh_wt, &sh_tb);
    if (threadIdx.x == 0u) {
        *thresh_bin_out = tb;
        counts[0] = 0;
        counts[1] = 0;
    }
}

__global__ void k_qsa_topk_collect(const float* __restrict__ scores, uint32_t n, uint32_t k,
                                   const uint32_t* __restrict__ thresh_bin_ptr,
                                   uint32_t* __restrict__ counts,
                                   uint32_t* __restrict__ gt_idx,
                                   uint32_t* __restrict__ tie_idx,
                                   float* __restrict__ tie_val,
                                   uint32_t max_ties) {
    const uint32_t tb = *thresh_bin_ptr;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float s = fmaxf(scores[i], 0.0f);
        uint32_t bin = (__float_as_uint(s) >> 20) & (kTopkBins - 1);
        if (bin > tb) {
            uint32_t pos = atomicAdd(&counts[0], 1u);
            if (pos < k) gt_idx[pos] = i;
        } else if (bin == tb) {
            uint32_t pos = atomicAdd(&counts[1], 1u);
            if (pos < max_ties) {
                tie_idx[pos] = i;
                tie_val[pos] = s;
            }
        }
    }
}

void launch_qsa_topk_filter(const float* d_scores, uint32_t n_pools, uint32_t k,
                            uint32_t* d_counts, uint32_t* d_gt_idx,
                            uint32_t* d_tie_idx, float* d_tie_val,
                            uint32_t max_ties, cudaStream_t stream) {
    ensure_internal_scratch();
    cudaMemsetAsync(g_topk_hist, 0, kTopkBins * sizeof(uint32_t), stream);
    const uint32_t blocks = 48;
    k_qsa_topk_hist<<<blocks, 256, 0, stream>>>(d_scores, n_pools, g_topk_hist);
    k_qsa_topk_find_thresh<<<1, 256, 0, stream>>>(g_topk_hist, k, g_topk_tb, d_counts);
    k_qsa_topk_collect<<<blocks, 256, 0, stream>>>(
        d_scores, n_pools, k, g_topk_tb, d_counts, d_gt_idx, d_tie_idx, d_tie_val, max_ties);
}

// Flash-style online softmax GQA directly over gathered Q8_0 KV slots!
// 1 block per query head (16 blocks), 256 threads (= head_dim) per block!
__global__ void k_qsa_attn_q8(const float* __restrict__ q,
                              const float* __restrict__ gate,
                              const DBlockQ8_0* __restrict__ k_sel,
                              const DBlockQ8_0* __restrict__ v_sel,
                              float* __restrict__ att,
                              uint32_t n_sel, uint32_t n_heads,
                              uint32_t n_kv_heads, uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t d = threadIdx.x;  // 0..255
    const uint32_t gqa = n_heads / n_kv_heads;
    const uint32_t kh = h / gqa;
    const uint32_t blk_per_head = head_dim >> 5;  // 8
    const uint32_t kv_blks_per_tok = n_kv_heads * blk_per_head;  // 16
    const uint32_t db = d >> 5;
    const uint32_t dj = d & 31;

    const float qd = q[size_t(h) * head_dim + d] * rsqrtf(float(head_dim));
    __shared__ float smem[32];
    __shared__ float s_score;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (uint32_t j = 0; j < n_sel; j++) {
        const DBlockQ8_0* kb = k_sel + size_t(j) * kv_blks_per_tok + kh * blk_per_head;
        const float kd = d_half_to_float(kb[db].d) * float(kb[db].qs[dj]);
        float sc = block_sum(qd * kd, smem);
        if (d == 0) s_score = sc;
        __syncthreads();
        sc = s_score;

        float m_new = fmaxf(m_max, sc);
        float alpha = __expf(m_max - m_new);
        float p = __expf(sc - m_new);
        const DBlockQ8_0* vb = v_sel + size_t(j) * kv_blks_per_tok + kh * blk_per_head;
        const float vd = d_half_to_float(vb[db].d) * float(vb[db].qs[dj]);
        acc = acc * alpha + p * vd;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }

    float g_val = gate[size_t(h) * head_dim + d];
    att[size_t(h) * head_dim + d] = (acc / l_sum) * d_sigmoid(g_val);
}

// Split-K Flash-Decoding for large n_sel (256..2056): 4 splits x 16 heads = 64 blocks!
static constexpr uint32_t kAttnSplits = 4;

__global__ void k_qsa_attn_q8_splitk(const float* __restrict__ q,
                                     const DBlockQ8_0* __restrict__ k_sel,
                                     const DBlockQ8_0* __restrict__ v_sel,
                                     float* __restrict__ part_acc,
                                     float* __restrict__ part_m,
                                     float* __restrict__ part_l,
                                     uint32_t n_sel, uint32_t n_heads,
                                     uint32_t n_kv_heads, uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t d = threadIdx.x;
    const uint32_t gqa = n_heads / n_kv_heads;
    const uint32_t kh = h / gqa;
    const uint32_t blk_per_head = head_dim >> 5;
    const uint32_t kv_blks_per_tok = n_kv_heads * blk_per_head;
    const uint32_t db = d >> 5;
    const uint32_t dj = d & 31;

    const uint32_t chunk = (n_sel + kAttnSplits - 1) / kAttnSplits;
    const uint32_t j0 = sp * chunk;
    const uint32_t j1 = min(j0 + chunk, n_sel);

    const float qd = q[size_t(h) * head_dim + d] * rsqrtf(float(head_dim));
    __shared__ float smem[32];
    __shared__ float s_score;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (uint32_t j = j0; j < j1; j++) {
        const DBlockQ8_0* kb = k_sel + size_t(j) * kv_blks_per_tok + kh * blk_per_head;
        const float kd = d_half_to_float(kb[db].d) * float(kb[db].qs[dj]);
        float sc = block_sum(qd * kd, smem);
        if (d == 0) s_score = sc;
        __syncthreads();
        sc = s_score;

        float m_new = fmaxf(m_max, sc);
        float alpha = __expf(m_max - m_new);
        float p = __expf(sc - m_new);
        const DBlockQ8_0* vb = v_sel + size_t(j) * kv_blks_per_tok + kh * blk_per_head;
        const float vd = d_half_to_float(vb[db].d) * float(vb[db].qs[dj]);
        acc = acc * alpha + p * vd;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }

    const uint32_t idx = h * kAttnSplits + sp;
    part_acc[size_t(idx) * head_dim + d] = acc;
    if (d == 0) {
        part_m[idx] = m_max;
        part_l[idx] = l_sum;
    }
}

__global__ void k_qsa_attn_q8_reduce(const float* __restrict__ part_acc,
                                     const float* __restrict__ part_m,
                                     const float* __restrict__ part_l,
                                     const float* __restrict__ gate,
                                     float* __restrict__ att,
                                     uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t d = threadIdx.x;
    float m_all = -1e30f;
    #pragma unroll
    for (uint32_t sp = 0; sp < kAttnSplits; sp++) {
        if (part_l[h * kAttnSplits + sp] > 0.0f) m_all = fmaxf(m_all, part_m[h * kAttnSplits + sp]);
    }
    float l_all = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t sp = 0; sp < kAttnSplits; sp++) {
        const uint32_t idx = h * kAttnSplits + sp;
        const float lp = part_l[idx];
        if (lp > 0.0f) {
            const float w = __expf(part_m[idx] - m_all);
            l_all += lp * w;
            acc += part_acc[size_t(idx) * head_dim + d] * w;
        }
    }
    float g_val = gate[size_t(h) * head_dim + d];
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    att[size_t(h) * head_dim + d] = (acc * inv_l) * d_sigmoid(g_val);
}

void launch_qsa_attn_q8(const float* d_q, const float* d_gate,
                        const void* d_k_sel_q8, const void* d_v_sel_q8,
                        float* d_att, uint32_t n_sel,
                        uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                        cudaStream_t stream) {
    if (n_sel >= 128 && head_dim == 256 && n_heads == n_kv_heads * 8u) {
        ensure_internal_scratch();
        dim3 g1(n_kv_heads, 1, kGqaSplits);
        k_qsa_attn_q8_gqa8_splitk<false, false><<<g1, 64, 0, stream>>>(
            d_q, static_cast<const DBlockQ8_0*>(d_k_sel_q8),
            static_cast<const DBlockQ8_0*>(d_v_sel_q8),
            nullptr, 0u, nullptr, nullptr, n_sel,
            g_attn_pacc, g_attn_pm, g_attn_pl, n_heads, n_kv_heads);
        dim3 g2(n_heads, 1);
        k_qsa_attn_q8_gqa8_reduce<<<g2, 64, 0, stream>>>(
            g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, n_heads, 256);
    } else if (n_sel >= 256) {
        ensure_internal_scratch();
        dim3 grid(n_heads, kAttnSplits);
        k_qsa_attn_q8_splitk<<<grid, head_dim, 0, stream>>>(
            d_q, static_cast<const DBlockQ8_0*>(d_k_sel_q8),
            static_cast<const DBlockQ8_0*>(d_v_sel_q8),
            g_attn_pacc, g_attn_pm, g_attn_pl, n_sel, n_heads, n_kv_heads, head_dim);
        k_qsa_attn_q8_reduce<<<n_heads, head_dim, 0, stream>>>(
            g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, head_dim);
    } else {
        k_qsa_attn_q8<<<n_heads, head_dim, 0, stream>>>(
            d_q, d_gate, static_cast<const DBlockQ8_0*>(d_k_sel_q8),
            static_cast<const DBlockQ8_0*>(d_v_sel_q8), d_att,
            n_sel, n_heads, n_kv_heads, head_dim);
    }
}

void launch_qsa_attn_q8_dp(const float* d_q, const float* d_gate,
                           const void* d_k_sel_q8, const void* d_v_sel_q8,
                           float* d_att, const uint32_t* d_n_sel_ptr,
                           uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                           cudaStream_t stream) {
    ensure_internal_scratch();
    dim3 g1(n_kv_heads, 1, kGqaSplits);
    k_qsa_attn_q8_gqa8_splitk<false, false><<<g1, 64, 0, stream>>>(
        d_q, d_k_sel_q8, d_v_sel_q8,
        nullptr, 0u, d_n_sel_ptr, nullptr, 0u,
        g_attn_pacc, g_attn_pm, g_attn_pl, n_heads, n_kv_heads);
    dim3 g2(n_heads, 1);
    k_qsa_attn_q8_gqa8_reduce<<<g2, 64, 0, stream>>>(
        g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, n_heads, head_dim);
}

__global__ void k_qsa_attn_q4(const float* __restrict__ q,
                              const float* __restrict__ gate,
                              const DBlockQ4_0* __restrict__ k_sel,
                              const DBlockQ4_0* __restrict__ v_sel,
                              float* __restrict__ att,
                              uint32_t n_sel, uint32_t n_heads,
                              uint32_t n_kv_heads, uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t d = threadIdx.x;
    const uint32_t gqa = n_heads / n_kv_heads;
    const uint32_t kh = h / gqa;
    const uint32_t blk_per_head = head_dim >> 5;
    const uint32_t kv_blks_per_tok = n_kv_heads * blk_per_head;
    const uint32_t db = d >> 5;
    const uint32_t dj = d & 31u;

    const float qd = q[size_t(h) * head_dim + d] * rsqrtf(float(head_dim));
    __shared__ float smem[32];
    __shared__ float s_score;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (uint32_t j = 0; j < n_sel; j++) {
        const DBlockQ4_0* kb = k_sel + size_t(j) * kv_blks_per_tok + kh * blk_per_head;
        const float kd = d_q4_0_val(kb[db], dj);
        float sc = block_sum(qd * kd, smem);
        if (d == 0) s_score = sc;
        __syncthreads();
        sc = s_score;

        const float m_new = fmaxf(m_max, sc);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(sc - m_new);
        const DBlockQ4_0* vb = v_sel + size_t(j) * kv_blks_per_tok + kh * blk_per_head;
        const float vd = d_q4_0_val(vb[db], dj);
        acc = acc * alpha + p * vd;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }
    const float g_val = gate[size_t(h) * head_dim + d];
    att[size_t(h) * head_dim + d] = (acc / l_sum) * d_sigmoid(g_val);
}

__global__ void k_qsa_attn_q4_splitk(const float* __restrict__ q,
                                     const DBlockQ4_0* __restrict__ k_sel,
                                     const DBlockQ4_0* __restrict__ v_sel,
                                     float* __restrict__ part_acc,
                                     float* __restrict__ part_m,
                                     float* __restrict__ part_l,
                                     uint32_t n_sel, uint32_t n_heads,
                                     uint32_t n_kv_heads, uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t d = threadIdx.x;
    const uint32_t gqa = n_heads / n_kv_heads;
    const uint32_t kh = h / gqa;
    const uint32_t blk_per_head = head_dim >> 5;
    const uint32_t kv_blks_per_tok = n_kv_heads * blk_per_head;
    const uint32_t db = d >> 5;
    const uint32_t dj = d & 31u;

    const uint32_t chunk = (n_sel + kAttnSplits - 1) / kAttnSplits;
    const uint32_t j0 = sp * chunk;
    const uint32_t j1 = min(j0 + chunk, n_sel);

    const float qd = q[size_t(h) * head_dim + d] * rsqrtf(float(head_dim));
    __shared__ float smem[32];
    __shared__ float s_score;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (uint32_t j = j0; j < j1; j++) {
        const DBlockQ4_0* kb = k_sel + size_t(j) * kv_blks_per_tok + kh * blk_per_head;
        const float kd = d_q4_0_val(kb[db], dj);
        float sc = block_sum(qd * kd, smem);
        if (d == 0) s_score = sc;
        __syncthreads();
        sc = s_score;

        const float m_new = fmaxf(m_max, sc);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(sc - m_new);
        const DBlockQ4_0* vb = v_sel + size_t(j) * kv_blks_per_tok + kh * blk_per_head;
        const float vd = d_q4_0_val(vb[db], dj);
        acc = acc * alpha + p * vd;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }

    const uint32_t idx = h * kAttnSplits + sp;
    part_acc[size_t(idx) * head_dim + d] = acc;
    if (d == 0) {
        part_m[idx] = m_max;
        part_l[idx] = l_sum;
    }
}

void launch_qsa_attn_q4(const float* d_q, const float* d_gate,
                        const void* d_k_sel_q4, const void* d_v_sel_q4,
                        float* d_att, uint32_t n_sel,
                        uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                        cudaStream_t stream) {
    if (n_sel >= 128 && head_dim == 256 && n_heads == n_kv_heads * 8u) {
        ensure_internal_scratch();
        dim3 g1(n_kv_heads, 1, kGqaSplits);
        k_qsa_attn_q8_gqa8_splitk<false, true><<<g1, 64, 0, stream>>>(
            d_q, d_k_sel_q4, d_v_sel_q4,
            nullptr, 0u, nullptr, nullptr, n_sel,
            g_attn_pacc, g_attn_pm, g_attn_pl, n_heads, n_kv_heads);
        dim3 g2(n_heads, 1);
        k_qsa_attn_q8_gqa8_reduce<<<g2, 64, 0, stream>>>(
            g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, n_heads, 256);
    } else if (n_sel >= 256) {
        ensure_internal_scratch();
        dim3 grid(n_heads, kAttnSplits);
        k_qsa_attn_q4_splitk<<<grid, head_dim, 0, stream>>>(
            d_q, static_cast<const DBlockQ4_0*>(d_k_sel_q4),
            static_cast<const DBlockQ4_0*>(d_v_sel_q4),
            g_attn_pacc, g_attn_pm, g_attn_pl, n_sel, n_heads, n_kv_heads, head_dim);
        k_qsa_attn_q8_reduce<<<n_heads, head_dim, 0, stream>>>(
            g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, head_dim);
    } else {
        k_qsa_attn_q4<<<n_heads, head_dim, 0, stream>>>(
            d_q, d_gate, static_cast<const DBlockQ4_0*>(d_k_sel_q4),
            static_cast<const DBlockQ4_0*>(d_v_sel_q4), d_att,
            n_sel, n_heads, n_kv_heads, head_dim);
    }
}

void launch_qsa_attn_q4_dp(const float* d_q, const float* d_gate,
                           const void* d_k_sel_q4, const void* d_v_sel_q4,
                           float* d_att, const uint32_t* d_n_sel_ptr,
                           uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                           cudaStream_t stream) {
    ensure_internal_scratch();
    dim3 g1(n_kv_heads, 1, kGqaSplits);
    k_qsa_attn_q8_gqa8_splitk<false, true><<<g1, 64, 0, stream>>>(
        d_q, d_k_sel_q4, d_v_sel_q4,
        nullptr, 0u, d_n_sel_ptr, nullptr, 0u,
        g_attn_pacc, g_attn_pm, g_attn_pl, n_heads, n_kv_heads);
    dim3 g2(n_heads, 1);
    k_qsa_attn_q8_gqa8_reduce<<<g2, 64, 0, stream>>>(
        g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, n_heads, head_dim);
}


// ---- 100% GPU-Autonomous Exact Top-K + Union Dedup + Zero-Copy PCIe Gather --

__global__ void k_qsa_topk_hist_batch(const float* __restrict__ scores, uint32_t scores_stride,
                                      uint32_t start_pos_val, uint32_t pool_sz,
                                      uint32_t* __restrict__ hist_all,
                                      const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t start_pos = d_pos_ptr ? *d_pos_ptr : start_pos_val;
    const uint32_t t = blockIdx.y;
    const uint32_t n = (start_pos + t + 1) / pool_sz;
    const float* sc = scores + size_t(t) * scores_stride;
    uint32_t* hist = hist_all + size_t(t) * kTopkBins;
    __shared__ uint32_t sh[kTopkBins];
    for (uint32_t i = threadIdx.x; i < kTopkBins; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float s = fmaxf(sc[i], 0.0f);
        uint32_t bin = (__float_as_uint(s) >> 20) & (kTopkBins - 1);
        atomicAdd(&sh[bin], 1u);
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < kTopkBins; i += blockDim.x) {
        uint32_t c = sh[i];
        if (c) atomicAdd(&hist[i], c);
    }
}

__global__ void k_qsa_topk_find_thresh_batch(const uint32_t* __restrict__ hist_all, uint32_t k,
                                             uint32_t* __restrict__ tb_all,
                                             uint32_t* __restrict__ counts_all) {
    const uint32_t t = blockIdx.x;
    const uint32_t* hist = hist_all + size_t(t) * kTopkBins;
    __shared__ uint32_t sh_wt[8];
    __shared__ uint32_t sh_tb;
    const uint32_t tb = d_hist_find_thresh_256<kTopkBins>(hist, k, threadIdx.x, sh_wt, &sh_tb);
    if (threadIdx.x == 0u) {
        tb_all[t] = tb;
        counts_all[t * 2 + 0] = 0;
        counts_all[t * 2 + 1] = 0;
    }
}

__global__ void k_qsa_topk_collect_batch(const float* __restrict__ scores, uint32_t scores_stride,
                                         uint32_t start_pos_val, uint32_t pool_sz, uint32_t k,
                                         uint32_t max_kp_stride, uint32_t max_ties,
                                         const uint32_t* __restrict__ tb_all,
                                         uint32_t* __restrict__ counts_all,
                                         uint32_t* __restrict__ gt_all,
                                         uint32_t* __restrict__ tie_idx_all,
                                         float* __restrict__ tie_val_all,
                                         const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t start_pos = d_pos_ptr ? *d_pos_ptr : start_pos_val;
    const uint32_t t = blockIdx.y;
    const uint32_t n = (start_pos + t + 1) / pool_sz;
    const uint32_t tb = tb_all[t];
    const float* sc = scores + size_t(t) * scores_stride;
    uint32_t* counts = counts_all + size_t(t) * 2;
    uint32_t* gt_idx = gt_all + size_t(t) * max_kp_stride;
    uint32_t* tie_idx = tie_idx_all + size_t(t) * max_ties;
    float* tie_val = tie_val_all + size_t(t) * max_ties;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float s = fmaxf(sc[i], 0.0f);
        uint32_t bin = (__float_as_uint(s) >> 20) & (kTopkBins - 1);
        if (bin > tb) {
            uint32_t pos = atomicAdd(&counts[0], 1u);
            if (pos < k) gt_idx[pos] = i;
        } else if (bin == tb) {
            uint32_t pos = atomicAdd(&counts[1], 1u);
            if (pos < max_ties) {
                tie_idx[pos] = i;
                tie_val[pos] = s;
            }
        }
    }
}

__global__ void k_qsa_topk_tiebreak_and_union(
    uint32_t start_pos_val, uint32_t pool_sz, uint32_t B,
    uint32_t max_k_pools, uint32_t max_kp_stride, uint32_t max_ties, uint32_t map_stride,
    const uint32_t* __restrict__ counts_all,
    uint32_t* __restrict__ gt_all,
    const uint32_t* __restrict__ tie_idx_all,
    const float* __restrict__ tie_val_all,
    int32_t* __restrict__ pool_to_u,
    uint32_t* __restrict__ union_pools,
    uint32_t* __restrict__ tok_kv_map,
    uint32_t* __restrict__ tok_n_sel,
    uint32_t* __restrict__ u_info,
    const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t start_pos = d_pos_ptr ? *d_pos_ptr : start_pos_val;
    const uint32_t tid = threadIdx.x;  // 0..255
    // 32 KB shared memory: 4096-slot open-addressing hash table (ht_key[0..1023] aliased as sub_hist!)
    // Eliminates ALL global pool_to_u traffic + stale-state bugs + single-threaded dedup bottleneck!
    __shared__ uint32_t ht_key[4096];
    __shared__ uint32_t ht_uid[4096];
    __shared__ uint32_t sh_pick_cnt;
    __shared__ uint32_t sh_wt[8];
    __shared__ uint32_t sh_sub_tb;
    __shared__ uint32_t sh_nkp[8];
    __shared__ uint32_t sh_u_pools;
    uint32_t* sub_hist = ht_key;

    // Exact 32-bit IEEE-754 2-pass sub-bin tie-breaker for each token t in 0..B-1
    for (uint32_t t = 0; t < B; t++) {
        const uint32_t n_gt = min(counts_all[t * 2 + 0], max_k_pools);
        const uint32_t n_tie = min(counts_all[t * 2 + 1], max_ties);
        const uint32_t need = max_k_pools - n_gt;
        uint32_t* gt_t = gt_all + size_t(t) * max_kp_stride;
        const uint32_t* tidx_t = tie_idx_all + size_t(t) * max_ties;
        const float* tval_t = tie_val_all + size_t(t) * max_ties;

        if (need > 0 && n_tie > 0) {
            if (n_tie <= need) {
                for (uint32_t i = tid; i < n_tie; i += blockDim.x) gt_t[n_gt + i] = tidx_t[i];
                __syncthreads();
            } else {
                // Pass 1: bits 19..10 (1024 sub-bins)
                for (uint32_t b = tid; b < 1024u; b += blockDim.x) sub_hist[b] = 0;
                if (tid == 0u) sh_pick_cnt = n_gt;
                __syncthreads();
                for (uint32_t i = tid; i < n_tie; i += blockDim.x) {
                    uint32_t b1 = (__float_as_uint(tval_t[i]) >> 10) & 1023u;
                    atomicAdd(&sub_hist[b1], 1u);
                }
                __syncthreads();
                const uint32_t sb1 = d_hist_find_thresh_256<1024u>(
                    sub_hist, need, tid, sh_wt, &sh_sub_tb);
                for (uint32_t i = tid; i < n_tie; i += blockDim.x) {
                    uint32_t b1 = (__float_as_uint(tval_t[i]) >> 10) & 1023u;
                    if (b1 > sb1) {
                        uint32_t p = atomicAdd(&sh_pick_cnt, 1u);
                        if (p < max_k_pools) gt_t[p] = tidx_t[i];
                    }
                }
                __syncthreads();

                // Pass 2: bits 9..0 (1024 sub-bins) ONLY over elements in sb1
                const uint32_t rem = (sh_pick_cnt < max_k_pools) ? (max_k_pools - sh_pick_cnt) : 0u;
                if (rem > 0) {
                    for (uint32_t b = tid; b < 1024u; b += blockDim.x) sub_hist[b] = 0;
                    __syncthreads();
                    for (uint32_t i = tid; i < n_tie; i += blockDim.x) {
                        uint32_t bits = __float_as_uint(tval_t[i]);
                        if (((bits >> 10) & 1023u) == sb1) atomicAdd(&sub_hist[bits & 1023u], 1u);
                    }
                    __syncthreads();
                    const uint32_t sb2 = d_hist_find_thresh_256<1024u>(
                        sub_hist, rem, tid, sh_wt, &sh_sub_tb);
                    for (uint32_t i = tid; i < n_tie; i += blockDim.x) {
                        uint32_t bits = __float_as_uint(tval_t[i]);
                        if (((bits >> 10) & 1023u) == sb1 && (bits & 1023u) > sb2) {
                            uint32_t p = atomicAdd(&sh_pick_cnt, 1u);
                            if (p < max_k_pools) gt_t[p] = tidx_t[i];
                        }
                    }
                    __syncthreads();
                    for (uint32_t i = tid; i < n_tie; i += blockDim.x) {
                        uint32_t bits = __float_as_uint(tval_t[i]);
                        if (((bits >> 10) & 1023u) == sb1 && (bits & 1023u) == sb2) {
                            uint32_t p = atomicAdd(&sh_pick_cnt, 1u);
                            if (p < max_k_pools) gt_t[p] = tidx_t[i];
                        }
                    }
                    __syncthreads();
                }
            }
        }
        if (tid == 0) sh_nkp[t] = min(max_k_pools, n_gt + n_tie);
        __syncthreads();
    }

    // 256-thread parallel Union Deduplication + Coalesced uint4 KV Map in shared memory (~15 us!)
    (void)pool_to_u;
    for (uint32_t i = tid; i < 4096u; i += blockDim.x) {
        ht_key[i] = 0xFFFFFFFFu;
        ht_uid[i] = 0u;
    }
    if (tid == 0) sh_u_pools = 0;
    __syncthreads();

    for (uint32_t t = 0; t < B; t++) {
        const uint32_t* gt_t = gt_all + size_t(t) * max_kp_stride;
        uint32_t* map_t = tok_kv_map + size_t(t) * map_stride;
        const uint32_t nkp = sh_nkp[t];

        // Phase A: parallel lock-free insert into 4096-slot shared-memory hash table
        for (uint32_t i = tid; i < nkp; i += blockDim.x) {
            const uint32_t p = gt_t[i];
            uint32_t slot = (p * 2654435761u) & 4095u;
            uint32_t probes = 0u;
            while (probes < 4096u) {
                uint32_t cur = ht_key[slot];
                if (cur == p) break;
                if (cur == 0xFFFFFFFFu) {
                    uint32_t prev = atomicCAS(&ht_key[slot], 0xFFFFFFFFu, p);
                    if (prev == 0xFFFFFFFFu) {
                        uint32_t uid = atomicAdd(&sh_u_pools, 1u);
                        if (uid < 4096u) {
                            ht_uid[slot] = uid;
                            union_pools[uid] = p;
                        } else {
                            ht_uid[slot] = 0u;
                        }
                        break;
                    }
                    if (prev == p) break;
                }
                slot = (slot + 1u) & 4095u;
                probes++;
            }
        }
        __syncthreads();

        // Phase B: parallel lookup + coalesced uint4 store to tok_kv_map
        for (uint32_t i = tid; i < nkp; i += blockDim.x) {
            const uint32_t p = gt_t[i];
            uint32_t slot = (p * 2654435761u) & 4095u;
            uint32_t probes = 0u;
            while (ht_key[slot] != p && probes < 4096u) {
                slot = (slot + 1u) & 4095u;
                probes++;
            }
            const uint32_t uid = (probes < 4096u && ht_uid[slot] < 4096u) ? ht_uid[slot] : 0u;
            const uint32_t base_u = uid * pool_sz;
            if (pool_sz == 4u && (map_stride & 3u) == 0u) {
                reinterpret_cast<uint4*>(map_t)[i] =
                    make_uint4(base_u, base_u + 1u, base_u + 2u, base_u + 3u);
            } else {
                for (uint32_t c = 0; c < pool_sz; c++) map_t[i * pool_sz + c] = base_u + c;
            }
        }
        __syncthreads();
    }

    // Write u_info + tiny causal tail (<= 10 tokens per token t)
    if (tid == 0) {
        const uint32_t u_pools = min(sh_u_pools, 4096u);
        const uint32_t tail_base = u_pools * pool_sz;
        const uint32_t tail_lo = ((start_pos + 1) / pool_sz) * pool_sz;
        const uint32_t n_tail = (start_pos + B) - tail_lo;
        for (uint32_t t = 0; t < B; t++) {
            const uint32_t cp = start_pos + t;
            const uint32_t np_t = (cp + 1) / pool_sz;
            uint32_t* map_t = tok_kv_map + size_t(t) * map_stride;
            uint32_t m_idx = sh_nkp[t] * pool_sz;
            for (uint32_t tk = np_t * pool_sz; tk <= cp; tk++) {
                map_t[m_idx++] = tail_base + (tk - tail_lo);
            }
            tok_n_sel[t] = m_idx;
        }
        u_info[0] = u_pools;
        u_info[1] = tail_base;
        u_info[2] = tail_lo;
        u_info[3] = n_tail;
    }
}

void launch_qsa_topk_union_gpu(const float* d_scores, uint32_t scores_stride,
                               uint32_t start_pos, uint32_t pool_sz, uint32_t B,
                               uint32_t max_k_pools, uint32_t max_kp_stride,
                               uint32_t max_ties, uint32_t map_stride,
                               uint32_t* d_counts, uint32_t* d_gt_idx,
                               uint32_t* d_tie_idx, float* d_tie_val,
                               int32_t* d_pool_to_u, uint32_t* d_union_pools,
                               uint32_t* d_tok_kv_map, uint32_t* d_tok_n_sel,
                               uint32_t* d_u_info, cudaStream_t stream,
                               const uint32_t* d_pos_ptr) {
    ensure_internal_scratch();
    cudaMemsetAsync(g_topk_hist, 0, size_t(B) * kTopkBins * sizeof(uint32_t), stream);
    dim3 g_hist(48, B);
    k_qsa_topk_hist_batch<<<g_hist, 256, 0, stream>>>(
        d_scores, scores_stride, start_pos, pool_sz, g_topk_hist, d_pos_ptr);
    k_qsa_topk_find_thresh_batch<<<B, 256, 0, stream>>>(
        g_topk_hist, max_k_pools, g_topk_tb, d_counts);
    k_qsa_topk_collect_batch<<<g_hist, 256, 0, stream>>>(
        d_scores, scores_stride, start_pos, pool_sz, max_k_pools,
        max_kp_stride, max_ties, g_topk_tb, d_counts, d_gt_idx, d_tie_idx, d_tie_val, d_pos_ptr);
    k_qsa_topk_tiebreak_and_union<<<1, 256, 0, stream>>>(
        start_pos, pool_sz, B, max_k_pools, max_kp_stride, max_ties, map_stride,
        d_counts, d_gt_idx, d_tie_idx, d_tie_val,
        d_pool_to_u, d_union_pools, d_tok_kv_map, d_tok_n_sel, d_u_info, d_pos_ptr);
}

void launch_qsa_indexer_score_and_topk_union_gpu(
    float* d_iq, const float* d_q_norm,
    const void* d_pooled_q8, float* d_scores,
    uint32_t scores_stride,
    uint32_t max_n_pools, uint32_t start_pos,
    uint32_t pool_sz, uint32_t B,
    uint32_t idx_heads, uint32_t idx_dim,
    uint32_t rotary_dim, double theta, float eps,
    uint32_t max_k_pools, uint32_t max_kp_stride,
    uint32_t max_ties, uint32_t map_stride,
    uint32_t* d_counts, uint32_t* d_gt_idx,
    uint32_t* d_tie_idx, float* d_tie_val,
    int32_t* d_pool_to_u, uint32_t* d_union_pools,
    uint32_t* d_tok_kv_map, uint32_t* d_tok_n_sel,
    uint32_t* d_u_info, cudaStream_t stream,
    const uint32_t* d_pos_ptr) {
    // For B in 1..4, fuse 2048-bin histogram into scorer (~34 KB static SMEM).
    // For B in 5..8, score with k_qsa_indexer_score_dp4a_4t<TB> (4.5 KB SMEM, 1 pass over pooled_q8)
    // followed by shared-memory k_qsa_topk_hist_batch so static SMEM stays <= 48 KB on all GPUs.
    const bool fast_dp4a = (idx_heads == 4u && idx_dim == 128u && B >= 1u && B <= 4u);
    if (!fast_dp4a) {
        launch_qsa_indexer_score_q8_batch(
            d_iq, d_q_norm, d_pooled_q8, d_scores, scores_stride,
            max_n_pools, start_pos, pool_sz, B, idx_heads, idx_dim,
            rotary_dim, theta, eps, stream, d_pos_ptr);
        launch_qsa_topk_union_gpu(
            d_scores, scores_stride, start_pos, pool_sz, B,
            max_k_pools, max_kp_stride, max_ties, map_stride,
            d_counts, d_gt_idx, d_tie_idx, d_tie_val,
            d_pool_to_u, d_union_pools, d_tok_kv_map, d_tok_n_sel,
            d_u_info, stream, d_pos_ptr);
        return;
    }
    ensure_internal_scratch();
    cudaMemsetAsync(g_topk_hist, 0, size_t(B) * kTopkBins * sizeof(uint32_t), stream);
    dim3 qgrid(idx_heads, B);
    k_qsa_iq_norm_rope_batch<<<qgrid, idx_dim, 0, stream>>>(
        d_iq, d_q_norm, g_iq_i8, g_iq_sc,
        idx_heads, idx_dim, rotary_dim, theta, int32_t(start_pos), eps, d_pos_ptr);
    if (max_n_pools > 0u || d_pos_ptr != nullptr) {
        const uint32_t max_blks = (B == 4u) ? 48u : ((B == 3u) ? 72u : 96u);
        const uint32_t gx = d_pos_ptr ? max_blks : min(max_blks, (max_n_pools + 63u) >> 6);
        if (B == 1u) {
            k_qsa_indexer_score_dp4a_4t_hist<1><<<gx, 256, 0, stream>>>(
                g_iq_i8, g_iq_sc, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                scores_stride, max_n_pools, start_pos, pool_sz, g_topk_hist, d_pos_ptr);
        } else if (B == 2u) {
            k_qsa_indexer_score_dp4a_4t_hist<2><<<gx, 256, 0, stream>>>(
                g_iq_i8, g_iq_sc, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                scores_stride, max_n_pools, start_pos, pool_sz, g_topk_hist, d_pos_ptr);
        } else if (B == 3u) {
            k_qsa_indexer_score_dp4a_4t_hist<3><<<gx, 256, 0, stream>>>(
                g_iq_i8, g_iq_sc, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                scores_stride, max_n_pools, start_pos, pool_sz, g_topk_hist, d_pos_ptr);
        } else {
            k_qsa_indexer_score_dp4a_4t_hist<4><<<gx, 256, 0, stream>>>(
                g_iq_i8, g_iq_sc, static_cast<const DBlockQ8_0*>(d_pooled_q8), d_scores,
                scores_stride, max_n_pools, start_pos, pool_sz, g_topk_hist, d_pos_ptr);
        }
    }
    dim3 g_hist(48, B);
    k_qsa_topk_find_thresh_batch<<<B, 256, 0, stream>>>(
        g_topk_hist, max_k_pools, g_topk_tb, d_counts);
    k_qsa_topk_collect_batch<<<g_hist, 256, 0, stream>>>(
        d_scores, scores_stride, start_pos, pool_sz, max_k_pools,
        max_kp_stride, max_ties, g_topk_tb, d_counts, d_gt_idx, d_tie_idx, d_tie_val, d_pos_ptr);
    k_qsa_topk_tiebreak_and_union<<<1, 256, 0, stream>>>(
        start_pos, pool_sz, B, max_k_pools, max_kp_stride, max_ties, map_stride,
        d_counts, d_gt_idx, d_tie_idx, d_tie_val,
        d_pool_to_u, d_union_pools, d_tok_kv_map, d_tok_n_sel, d_u_info, d_pos_ptr);
}

__global__ void k_qsa_gather_mapped(uint8_t* const* __restrict__ k_pages,
                                    uint8_t* const* __restrict__ v_pages,
                                    const uint32_t* __restrict__ union_pools,
                                    const uint32_t* __restrict__ u_info,
                                    uint8_t* __restrict__ k_sel_q8,
                                    uint8_t* __restrict__ v_sel_q8,
                                    uint32_t pool_sz, uint32_t kv_row_bytes) {
    const uint32_t u_pools = u_info[0];
    const uint32_t bx = blockIdx.x;
    if (bx > u_pools) return;
    const bool is_v = (blockIdx.y != 0);
    uint8_t* const* pages = is_v ? v_pages : k_pages;
    uint8_t* dst_base = is_v ? v_sel_q8 : k_sel_q8;

    if (bx < u_pools) {
        const uint32_t p = union_pools[bx];
        const uint32_t tok0 = p * pool_sz;
        const uint32_t pg = tok0 >> 12;
        const uint32_t off = (tok0 & 4095u) * kv_row_bytes;
        const uint32_t pool_bytes = pool_sz * kv_row_bytes;
        const uint8_t* src_b = pages[pg] + off;
        uint8_t* dst_b = dst_base + size_t(bx) * pool_bytes;
        if ((pool_bytes & 15u) == 0) {
            const uint32_t n4 = pool_bytes >> 4;
            const uint4* s4 = reinterpret_cast<const uint4*>(src_b);
            uint4* d4 = reinterpret_cast<uint4*>(dst_b);
            for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
        } else {
            for (uint32_t i = threadIdx.x; i < pool_bytes; i += blockDim.x) dst_b[i] = src_b[i];
        }
    } else {
        // bx == u_pools: gather n_tail (<= 7) causal tail rows right after tail_base!
        const uint32_t tail_base = u_info[1];
        const uint32_t tail_lo = u_info[2];
        const uint32_t n_tail = u_info[3];
        for (uint32_t ti = 0; ti < n_tail; ti++) {
            const uint32_t tk = tail_lo + ti;
            const uint32_t pg = tk >> 12;
            const uint32_t off = (tk & 4095u) * kv_row_bytes;
            const uint8_t* src_b = pages[pg] + off;
            uint8_t* dst_b = dst_base + size_t(tail_base + ti) * kv_row_bytes;
            if ((kv_row_bytes & 15u) == 0) {
                const uint32_t n4 = kv_row_bytes >> 4;
                const uint4* s4 = reinterpret_cast<const uint4*>(src_b);
                uint4* d4 = reinterpret_cast<uint4*>(dst_b);
                for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
            } else {
                for (uint32_t i = threadIdx.x; i < kv_row_bytes; i += blockDim.x) dst_b[i] = src_b[i];
            }
        }
    }
}

void launch_qsa_gather_mapped(uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
                              const uint32_t* d_union_pools, const uint32_t* d_u_info,
                              uint8_t* d_k_sel_q8, uint8_t* d_v_sel_q8,
                              uint32_t max_u_pools, uint32_t pool_sz, uint32_t kv_row_bytes,
                              cudaStream_t stream) {
    dim3 grid(max_u_pools + 1, 2);
    k_qsa_gather_mapped<<<grid, 128, 0, stream>>>(
        d_k_pages, d_v_pages, d_union_pools, d_u_info,
        d_k_sel_q8, d_v_sel_q8, pool_sz, kv_row_bytes);
}

// Persistent 16-block grid-stride zero-copy PCIe gather (uses only ~8/24 SMs so attn_q/k/v
// runs concurrently on the other 16 SMs at full 230 GB/s VRAM bandwidth without SM starvation!).
__global__ void k_qsa_gather_mapped_hist(uint8_t* const* __restrict__ k_pages,
                                         uint8_t* const* __restrict__ v_pages,
                                         const uint32_t* __restrict__ union_pools,
                                         const uint32_t* __restrict__ u_info,
                                         uint8_t* __restrict__ k_sel_q8,
                                         uint8_t* __restrict__ v_sel_q8,
                                         uint32_t hist_pool_lim_val,
                                         uint32_t pool_sz, uint32_t kv_row_bytes,
                                         const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t hist_pool_lim = d_pos_ptr ? (*d_pos_ptr / pool_sz) : hist_pool_lim_val;
    const uint32_t u_pools = u_info[0];
    const bool is_v = (blockIdx.y != 0);
    uint8_t* const* pages = is_v ? v_pages : k_pages;
    uint8_t* dst_base = is_v ? v_sel_q8 : k_sel_q8;
    const uint32_t pool_bytes = pool_sz * kv_row_bytes;
    const bool aligned16 = ((pool_bytes & 15u) == 0);
    const uint32_t n4 = pool_bytes >> 4;

    for (uint32_t bx = blockIdx.x; bx < u_pools; bx += gridDim.x) {
        const uint32_t p = union_pools[bx];
        if (p >= hist_pool_lim) continue;
        const uint32_t tok0 = p * pool_sz;
        const uint32_t pg = tok0 >> 12;
        const uint32_t off = (tok0 & 4095u) * kv_row_bytes;
        const uint8_t* src_b = pages[pg] + off;
        uint8_t* dst_b = dst_base + size_t(bx) * pool_bytes;
        if (aligned16) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src_b);
            uint4* d4 = reinterpret_cast<uint4*>(dst_b);
            for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
        } else {
            for (uint32_t i = threadIdx.x; i < pool_bytes; i += blockDim.x) dst_b[i] = src_b[i];
        }
    }
}

__global__ void k_qsa_gather_mapped_tail(uint8_t* const* __restrict__ k_pages,
                                         uint8_t* const* __restrict__ v_pages,
                                         const uint32_t* __restrict__ union_pools,
                                         const uint32_t* __restrict__ u_info,
                                         uint8_t* __restrict__ k_sel_q8,
                                         uint8_t* __restrict__ v_sel_q8,
                                         uint32_t hist_pool_lim_val,
                                         uint32_t pool_sz, uint32_t kv_row_bytes,
                                         const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t hist_pool_lim = d_pos_ptr ? (*d_pos_ptr / pool_sz) : hist_pool_lim_val;
    const bool is_v = (blockIdx.y != 0);
    uint8_t* const* pages = is_v ? v_pages : k_pages;
    uint8_t* dst_base = is_v ? v_sel_q8 : k_sel_q8;

    if (blockIdx.x == 0) {
        __shared__ uint32_t sh_nf;
        __shared__ uint32_t sh_bx[8];
        if (threadIdx.x == 0) sh_nf = 0;
        __syncthreads();
        const uint32_t u_pools = u_info[0];
        for (uint32_t u = threadIdx.x; u < u_pools; u += blockDim.x) {
            if (union_pools[u] >= hist_pool_lim) {
                uint32_t idx = atomicAdd(&sh_nf, 1u);
                if (idx < 8u) sh_bx[idx] = u;
            }
        }
        __syncthreads();
        const uint32_t nf = min(sh_nf, 8u);
        const uint32_t pool_bytes = pool_sz * kv_row_bytes;
        for (uint32_t fi = 0; fi < nf; fi++) {
            const uint32_t bx = sh_bx[fi];
            const uint32_t p = union_pools[bx];
            const uint32_t tok0 = p * pool_sz;
            const uint32_t pg = tok0 >> 12;
            const uint32_t off = (tok0 & 4095u) * kv_row_bytes;
            const uint8_t* src_b = pages[pg] + off;
            uint8_t* dst_b = dst_base + size_t(bx) * pool_bytes;
            if ((pool_bytes & 15u) == 0) {
                const uint32_t n4 = pool_bytes >> 4;
                const uint4* s4 = reinterpret_cast<const uint4*>(src_b);
                uint4* d4 = reinterpret_cast<uint4*>(dst_b);
                for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
            } else {
                for (uint32_t i = threadIdx.x; i < pool_bytes; i += blockDim.x) dst_b[i] = src_b[i];
            }
        }
    } else {
        const uint32_t tail_base = u_info[1];
        const uint32_t tail_lo = u_info[2];
        const uint32_t n_tail = u_info[3];
        for (uint32_t ti = 0; ti < n_tail; ti++) {
            const uint32_t tk = tail_lo + ti;
            const uint32_t pg = tk >> 12;
            const uint32_t off = (tk & 4095u) * kv_row_bytes;
            const uint8_t* src_b = pages[pg] + off;
            uint8_t* dst_b = dst_base + size_t(tail_base + ti) * kv_row_bytes;
            if ((kv_row_bytes & 15u) == 0) {
                const uint32_t n4 = kv_row_bytes >> 4;
                const uint4* s4 = reinterpret_cast<const uint4*>(src_b);
                uint4* d4 = reinterpret_cast<uint4*>(dst_b);
                for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
            } else {
                for (uint32_t i = threadIdx.x; i < kv_row_bytes; i += blockDim.x) dst_b[i] = src_b[i];
            }
        }
    }
}

void launch_qsa_gather_mapped_hist(uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
                                   const uint32_t* d_union_pools, const uint32_t* d_u_info,
                                   uint8_t* d_k_sel_q8, uint8_t* d_v_sel_q8,
                                   uint32_t max_u_pools, uint32_t hist_pool_lim,
                                   uint32_t pool_sz, uint32_t kv_row_bytes,
                                   cudaStream_t stream,
                                   const uint32_t* d_pos_ptr) {
    if (max_u_pools == 0 && !d_pos_ptr) return;
    const uint32_t gx = d_pos_ptr ? 8u : min(max_u_pools, 8u);
    dim3 grid(gx, 2);  // <= 16 persistent blocks -> saturates 13 GB/s PCIe using only ~8/24 SMs!
    k_qsa_gather_mapped_hist<<<grid, 128, 0, stream>>>(
        d_k_pages, d_v_pages, d_union_pools, d_u_info,
        d_k_sel_q8, d_v_sel_q8, hist_pool_lim, pool_sz, kv_row_bytes, d_pos_ptr);
}

// 2-kernel race-free per-layer GPU-autonomous VRAM KV-pool cache planner + gather.
__global__ void k_qsa_cache_plan(const uint32_t* __restrict__ union_pools,
                                 const uint32_t* __restrict__ u_info,
                                 uint32_t* __restrict__ cache_tags,
                                 uint8_t* __restrict__ u_action,
                                 uint32_t cache_n_pools,
                                 uint32_t hist_pool_lim_val,
                                 uint32_t pool_sz,
                                 const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t hist_pool_lim = d_pos_ptr ? (*d_pos_ptr / pool_sz) : hist_pool_lim_val;
    const uint32_t n_plan = min(u_info[0], kMaxUAction);
    const uint32_t mask = cache_n_pools - 1u;
    const uint32_t tid = threadIdx.x;

    __shared__ uint32_t sh_hit_slot[2048];
    __shared__ uint32_t sh_claimed[2048];

    for (uint32_t s = tid; s < cache_n_pools; s += blockDim.x) {
        sh_hit_slot[s] = 0u;
        sh_claimed[s] = 0u;
    }
    __syncthreads();

    // Pass 1: mark all HIT slots so Pass 2 can never evict a slot read in this step.
    for (uint32_t bx = tid; bx < n_plan; bx += blockDim.x) {
        const uint32_t p = union_pools[bx];
        uint8_t act = 0u;
        if (p < hist_pool_lim) {
            const uint32_t slot = p & mask;
            if (cache_tags[slot] == p) {
                sh_hit_slot[slot] = 1u;
                act = 1u;  // HIT
            }
        } else {
            act = 4u;  // fresh/tail pool -> handled by gather_tail
        }
        u_action[bx] = act;
    }
    __syncthreads();

    // Pass 2: at most one MISS claims any unhit slot; remaining misses bypass cache.
    for (uint32_t bx = tid; bx < n_plan; bx += blockDim.x) {
        if (u_action[bx] == 0u) {
            const uint32_t p = union_pools[bx];
            const uint32_t slot = p & mask;
            if (sh_hit_slot[slot] == 0u && atomicCAS(&sh_claimed[slot], 0u, 1u) == 0u) {
                u_action[bx] = 2u;  // MISS_AND_FILL
                cache_tags[slot] = p;
            } else {
                u_action[bx] = 3u;  // MISS_BYPASS
            }
        }
    }
}

__global__ void k_qsa_gather_cached_hist(uint8_t* const* __restrict__ k_pages,
                                         uint8_t* const* __restrict__ v_pages,
                                         const uint32_t* __restrict__ union_pools,
                                         const uint32_t* __restrict__ u_info,
                                         uint8_t* __restrict__ k_sel_q8,
                                         uint8_t* __restrict__ v_sel_q8,
                                         uint8_t* __restrict__ k_cache,
                                         uint8_t* __restrict__ v_cache,
                                         const uint8_t* __restrict__ u_action,
                                         uint32_t cache_n_pools,
                                         uint32_t hist_pool_lim_val,
                                         uint32_t pool_sz, uint32_t kv_row_bytes,
                                         const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t hist_pool_lim = d_pos_ptr ? (*d_pos_ptr / pool_sz) : hist_pool_lim_val;
    const uint32_t u_pools = u_info[0];
    const bool is_v = (blockIdx.y != 0);
    uint8_t* const* pages = is_v ? v_pages : k_pages;
    uint8_t* dst_base = is_v ? v_sel_q8 : k_sel_q8;
    uint8_t* cache_base = is_v ? v_cache : k_cache;
    const uint32_t pool_bytes = pool_sz * kv_row_bytes;
    const bool aligned16 = ((pool_bytes & 15u) == 0u);
    const uint32_t n4 = pool_bytes >> 4;
    const uint32_t mask = cache_n_pools - 1u;

    for (uint32_t bx = blockIdx.x; bx < u_pools; bx += gridDim.x) {
        const uint32_t p = union_pools[bx];
        uint8_t act;
        if (bx < kMaxUAction) {
            act = u_action[bx];
            if (act == 4u) continue;
        } else {
            if (p >= hist_pool_lim) continue;
            act = 3u;
        }
        uint8_t* dst_b = dst_base + size_t(bx) * pool_bytes;
        const uint32_t slot = p & mask;
        if (act == 1u) {
            const uint8_t* src_c = cache_base + size_t(slot) * pool_bytes;
            if (aligned16) {
                const uint4* s4 = reinterpret_cast<const uint4*>(src_c);
                uint4* d4 = reinterpret_cast<uint4*>(dst_b);
                for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
            } else {
                for (uint32_t i = threadIdx.x; i < pool_bytes; i += blockDim.x) dst_b[i] = src_c[i];
            }
        } else {
            const uint32_t tok0 = p * pool_sz;
            const uint32_t pg = tok0 >> 12;
            const uint32_t off = (tok0 & 4095u) * kv_row_bytes;
            const uint8_t* src_b = pages[pg] + off;
            if (act == 2u) {
                uint8_t* dst_c = cache_base + size_t(slot) * pool_bytes;
                if (aligned16) {
                    const uint4* s4 = reinterpret_cast<const uint4*>(src_b);
                    uint4* d4 = reinterpret_cast<uint4*>(dst_b);
                    uint4* c4 = reinterpret_cast<uint4*>(dst_c);
                    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
                        const uint4 v = s4[i];
                        d4[i] = v;
                        c4[i] = v;
                    }
                } else {
                    for (uint32_t i = threadIdx.x; i < pool_bytes; i += blockDim.x) {
                        const uint8_t v = src_b[i];
                        dst_b[i] = v;
                        dst_c[i] = v;
                    }
                }
            } else {
                if (aligned16) {
                    const uint4* s4 = reinterpret_cast<const uint4*>(src_b);
                    uint4* d4 = reinterpret_cast<uint4*>(dst_b);
                    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
                } else {
                    for (uint32_t i = threadIdx.x; i < pool_bytes; i += blockDim.x) dst_b[i] = src_b[i];
                }
            }
        }
    }
}

void launch_qsa_cache_plan_and_gather_hist(
    uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
    const uint32_t* d_union_pools, const uint32_t* d_u_info,
    uint8_t* d_k_sel_q8, uint8_t* d_v_sel_q8,
    uint8_t* d_k_cache, uint8_t* d_v_cache,
    uint32_t* d_cache_tags, uint32_t cache_n_pools,
    uint32_t max_u_pools, uint32_t hist_pool_lim,
    uint32_t pool_sz, uint32_t kv_row_bytes,
    cudaStream_t stream,
    const uint32_t* d_pos_ptr) {
    if (max_u_pools == 0u && !d_pos_ptr) return;
    const bool valid_cache = d_k_cache && d_v_cache && d_cache_tags &&
                             cache_n_pools > 0u && cache_n_pools <= 2048u &&
                             (cache_n_pools & (cache_n_pools - 1u)) == 0u;
    if (!valid_cache) {
        launch_qsa_gather_mapped_hist(d_k_pages, d_v_pages, d_union_pools, d_u_info,
                                      d_k_sel_q8, d_v_sel_q8, max_u_pools, hist_pool_lim,
                                      pool_sz, kv_row_bytes, stream, d_pos_ptr);
        return;
    }
    ensure_internal_scratch();
    k_qsa_cache_plan<<<1, 256, 0, stream>>>(
        d_union_pools, d_u_info, d_cache_tags, g_u_action,
        cache_n_pools, hist_pool_lim, pool_sz, d_pos_ptr);
    const uint32_t gx = d_pos_ptr ? 8u : min(max_u_pools, 8u);
    dim3 grid(gx, 2);
    k_qsa_gather_cached_hist<<<grid, 128, 0, stream>>>(
        d_k_pages, d_v_pages, d_union_pools, d_u_info,
        d_k_sel_q8, d_v_sel_q8, d_k_cache, d_v_cache, g_u_action,
        cache_n_pools, hist_pool_lim, pool_sz, kv_row_bytes, d_pos_ptr);
}

void launch_qsa_gather_mapped_tail(uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
                                   const uint32_t* d_union_pools, const uint32_t* d_u_info,
                                   uint8_t* d_k_sel_q8, uint8_t* d_v_sel_q8,
                                   uint32_t hist_pool_lim, uint32_t pool_sz,
                                   uint32_t kv_row_bytes, cudaStream_t stream,
                                   const uint32_t* d_pos_ptr) {
    dim3 grid(2, 2);
    k_qsa_gather_mapped_tail<<<grid, 128, 0, stream>>>(
        d_k_pages, d_v_pages, d_union_pools, d_u_info,
        d_k_sel_q8, d_v_sel_q8, hist_pool_lim, pool_sz, kv_row_bytes, d_pos_ptr);
}


__global__ void k_qsa_qk_norm_rope_batch(const float* __restrict__ q_gate,
                                         float* __restrict__ k,
                                         const float* __restrict__ q_norm,
                                         const float* __restrict__ k_norm,
                                         float* __restrict__ q,
                                         float* __restrict__ gate,
                                         uint32_t n_heads, uint32_t n_kv_heads,
                                         uint32_t head_dim, uint32_t rotary_dim,
                                         double theta, int32_t start_pos_val, float eps,
                                         const uint32_t* __restrict__ d_pos_ptr) {
    const int32_t start_pos = d_pos_ptr ? int32_t(*d_pos_ptr) : start_pos_val;
    const uint32_t b = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const int32_t pos = start_pos + int32_t(t);
    const uint32_t d = threadIdx.x;
    __shared__ float smem[32];
    __shared__ float buf[256];
    __shared__ float s_inv;

    if (b < n_heads) {
        const float* src = q_gate + (size_t(t) * n_heads + b) * 2 * head_dim;
        float* qdst = q + (size_t(t) * n_heads + b) * head_dim;
        float* gdst = gate + (size_t(t) * n_heads + b) * head_dim;
        float qv = src[d];
        gdst[d] = src[head_dim + d];
        float sq = block_sum(qv * qv, smem);
        if (d == 0) s_inv = rsqrtf(sq / float(head_dim) + eps);
        __syncthreads();
        buf[d] = qv * s_inv * q_norm[d];
        __syncthreads();
        const uint32_t half = rotary_dim >> 1;
        if (d < half) {
            float cs, sn;
            d_rope_sincos(pos, d, rotary_dim, theta, cs, sn);
            float x0 = buf[d], x1 = buf[d + half];
            qdst[d] = x0 * cs - x1 * sn;
            qdst[d + half] = x0 * sn + x1 * cs;
        } else if (d >= rotary_dim) {
            qdst[d] = buf[d];
        }
    } else {
        const uint32_t kh = b - n_heads;
        if (kh >= n_kv_heads) return;
        float* kr = k + (size_t(t) * n_kv_heads + kh) * head_dim;
        float kv = kr[d];
        float sq = block_sum(kv * kv, smem);
        if (d == 0) s_inv = rsqrtf(sq / float(head_dim) + eps);
        __syncthreads();
        buf[d] = kv * s_inv * k_norm[d];
        __syncthreads();
        const uint32_t half = rotary_dim >> 1;
        if (d < half) {
            float cs, sn;
            d_rope_sincos(pos, d, rotary_dim, theta, cs, sn);
            float x0 = buf[d], x1 = buf[d + half];
            kr[d] = x0 * cs - x1 * sn;
            kr[d + half] = x0 * sn + x1 * cs;
        } else if (d >= rotary_dim) {
            kr[d] = buf[d];
        }
    }
}

void launch_qsa_qk_norm_rope_batch(const float* d_q_gate, float* d_k,
                                   const float* d_q_norm, const float* d_k_norm,
                                   float* d_q, float* d_gate,
                                   uint32_t n_heads, uint32_t n_kv_heads,
                                   uint32_t head_dim, uint32_t rotary_dim,
                                   double theta, int32_t start_pos, uint32_t B,
                                   float eps, cudaStream_t stream,
                                   const uint32_t* d_pos_ptr) {
    dim3 grid(n_heads + n_kv_heads, B);
    k_qsa_qk_norm_rope_batch<<<grid, head_dim, 0, stream>>>(
        d_q_gate, d_k, d_q_norm, d_k_norm, d_q, d_gate,
        n_heads, n_kv_heads, head_dim, rotary_dim, theta, start_pos, eps, d_pos_ptr);
}

__global__ void k_qsa_attn_q8_causal_batch(const float* __restrict__ q,
                                           const float* __restrict__ gate,
                                           const DBlockQ8_0* __restrict__ k_q8,
                                           const DBlockQ8_0* __restrict__ v_q8,
                                           float* __restrict__ att,
                                           uint32_t start_pos_val, uint32_t n_heads,
                                           uint32_t n_kv_heads, uint32_t head_dim,
                                           const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t start_pos = d_pos_ptr ? *d_pos_ptr : start_pos_val;
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    const uint32_t n_sel = start_pos + t + 1;
    const uint32_t gqa = n_heads / n_kv_heads;
    const uint32_t kh = h / gqa;
    const uint32_t blk_per_head = head_dim >> 5;
    const uint32_t kv_blks_per_tok = n_kv_heads * blk_per_head;
    const uint32_t db = d >> 5;
    const uint32_t dj = d & 31;

    const size_t q_off = (size_t(t) * n_heads + h) * head_dim + d;
    const float qd = q[q_off] * rsqrtf(float(head_dim));
    __shared__ float smem[32];
    __shared__ float s_score;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (uint32_t j = 0; j < n_sel; j++) {
        const DBlockQ8_0* kb = k_q8 + size_t(j) * kv_blks_per_tok + kh * blk_per_head;
        const float kd = d_half_to_float(kb[db].d) * float(kb[db].qs[dj]);
        float sc = block_sum(qd * kd, smem);
        if (d == 0) s_score = sc;
        __syncthreads();
        sc = s_score;
        float m_new = fmaxf(m_max, sc);
        float alpha = __expf(m_max - m_new);
        float p = __expf(sc - m_new);
        const DBlockQ8_0* vb = v_q8 + size_t(j) * kv_blks_per_tok + kh * blk_per_head;
        const float vd = d_half_to_float(vb[db].d) * float(vb[db].qs[dj]);
        acc = acc * alpha + p * vd;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }
    att[q_off] = (acc / l_sum) * d_sigmoid(gate[q_off]);
}

// 64-Thread (2-Warp, 4 elems/thread, float4 + uint16_t) Tile-4 GQA-8 Causal Batch Attention!
// Used for large-batch prefill (B > 4, pos <= 2048): reads K/V ONCE per 8 query heads (8x less KV BW!).
__global__ void k_qsa_attn_q8_gqa8_causal_batch(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const DBlockQ8_0* __restrict__ k_q8,
    const DBlockQ8_0* __restrict__ v_q8,
    float* __restrict__ att,
    uint32_t start_pos_val, uint32_t n_heads, uint32_t n_kv_heads,
    const uint32_t* __restrict__ d_pos_ptr) {
    constexpr uint32_t D = 256;
    constexpr float kLog2E = 1.4426950408889634f;
    const uint32_t start_pos = d_pos_ptr ? *d_pos_ptr : start_pos_val;
    const uint32_t kh = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;       // 0..63
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t db = tid >> 3;           // 0..7
    const uint32_t doff = (tid & 7u) * 4u;  // 0, 4, ..., 28
    const uint32_t d4 = tid * 4u;
    const uint32_t n_sel = start_pos + t + 1u;
    const uint32_t kv_blks_per_tok = n_kv_heads * 8u;

    const float inv_s = rsqrtf(float(D)) * kLog2E;
    float4 qr[8], acc[8];
    const size_t q_base = (size_t(t) * n_heads + kh * 8u) * D + d4;
    #pragma unroll
    for (uint32_t g = 0; g < 8; g++) {
        float4 qv = *reinterpret_cast<const float4*>(q + q_base + size_t(g) * D);
        qr[g] = make_float4(qv.x * inv_s, qv.y * inv_s, qv.z * inv_s, qv.w * inv_s);
        acc[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __shared__ float sh_warp[4][8][2];
    __shared__ float sh_alpha[8], sh_p[4][8], sh_m[8], sh_l[8];
    if (tid < 8u) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; }
    __syncthreads();

    for (uint32_t jb = 0; jb < n_sel; jb += 4u) {
        const uint32_t cnt = min(4u, n_sel - jb);
        #pragma unroll
        for (uint32_t k = 0; k < 4; k++) {
            if (k < cnt) {
                const uint32_t u = jb + k;
                const DBlockQ8_0* kb = k_q8 + size_t(u) * kv_blks_per_tok + kh * 8u;
                const float kd_sc = d_half_to_float(kb[db].d);
                const uint16_t* kp = reinterpret_cast<const uint16_t*>(kb[db].qs + doff);
                const uint16_t p0 = kp[0], p1 = kp[1];
                const float k0 = kd_sc * float(int8_t(p0 & 0xFF));
                const float k1 = kd_sc * float(int8_t(p0 >> 8));
                const float k2 = kd_sc * float(int8_t(p1 & 0xFF));
                const float k3 = kd_sc * float(int8_t(p1 >> 8));
                #pragma unroll
                for (uint32_t g = 0; g < 8; g++) {
                    float dot = fmaf(qr[g].x, k0, fmaf(qr[g].y, k1, fmaf(qr[g].z, k2, qr[g].w * k3)));
                    dot = warp_sum(dot);
                    if (lane == 0u) sh_warp[k][g][wid] = dot;
                }
            }
        }
        __syncthreads();

        if (tid < 8u) {
            float sc[4];
            float m_tile = sh_m[tid];
            #pragma unroll
            for (uint32_t k = 0; k < 4; k++) {
                if (k < cnt) {
                    float s = sh_warp[k][tid][0] + sh_warp[k][tid][1];
                    sc[k] = s;
                    m_tile = fmaxf(m_tile, s);
                }
            }
            const float alpha = exp2f(sh_m[tid] - m_tile);
            sh_alpha[tid] = alpha;
            float l_new = sh_l[tid] * alpha;
            #pragma unroll
            for (uint32_t k = 0; k < 4; k++) {
                if (k < cnt) {
                    float pv = exp2f(sc[k] - m_tile);
                    sh_p[k][tid] = pv;
                    l_new += pv;
                }
            }
            sh_m[tid] = m_tile;
            sh_l[tid] = l_new;
        }
        float4 vd_t[4];
        #pragma unroll
        for (uint32_t k = 0; k < 4; k++) {
            if (k < cnt) {
                const DBlockQ8_0* vb = v_q8 + size_t(jb + k) * kv_blks_per_tok + kh * 8u;
                const float vs = d_half_to_float(vb[db].d);
                const uint16_t* vp = reinterpret_cast<const uint16_t*>(vb[db].qs + doff);
                const uint16_t p0 = vp[0], p1 = vp[1];
                vd_t[k] = make_float4(vs * float(int8_t(p0 & 0xFF)), vs * float(int8_t(p0 >> 8)),
                                      vs * float(int8_t(p1 & 0xFF)), vs * float(int8_t(p1 >> 8)));
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t g = 0; g < 8; g++) {
            const float al = sh_alpha[g];
            float4 a = make_float4(acc[g].x * al, acc[g].y * al, acc[g].z * al, acc[g].w * al);
            #pragma unroll
            for (uint32_t k = 0; k < 4; k++) {
                if (k < cnt) {
                    const float pv = sh_p[k][g];
                    a.x = fmaf(pv, vd_t[k].x, a.x);
                    a.y = fmaf(pv, vd_t[k].y, a.y);
                    a.z = fmaf(pv, vd_t[k].z, a.z);
                    a.w = fmaf(pv, vd_t[k].w, a.w);
                }
            }
            acc[g] = a;
        }
    }

    #pragma unroll
    for (uint32_t g = 0; g < 8; g++) {
        const size_t off = q_base + size_t(g) * D;
        const float inv_l = 1.0f / sh_l[g];
        const float4 gv = *reinterpret_cast<const float4*>(gate + off);
        *reinterpret_cast<float4*>(att + off) = make_float4(
            (acc[g].x * inv_l) * d_sigmoid(gv.x),
            (acc[g].y * inv_l) * d_sigmoid(gv.y),
            (acc[g].z * inv_l) * d_sigmoid(gv.z),
            (acc[g].w * inv_l) * d_sigmoid(gv.w));
    }
}

void launch_qsa_attn_q8_causal_batch(const float* d_q, const float* d_gate,
                                     const void* d_k_q8, const void* d_v_q8,
                                     float* d_att, uint32_t start_pos, uint32_t B,
                                     uint32_t n_heads, uint32_t n_kv_heads,
                                     uint32_t head_dim, cudaStream_t stream,
                                     const uint32_t* d_pos_ptr) {
    if (d_pos_ptr && B <= 8u && head_dim == 256u && n_heads == n_kv_heads * 8u) {
        ensure_internal_scratch();
        dim3 g1(n_kv_heads, B, kGqaSplits);
        k_qsa_attn_q8_gqa8_splitk<false, false><<<g1, 64, 0, stream>>>(
            d_q, d_k_q8, d_v_q8,
            nullptr, 0u, nullptr, d_pos_ptr, 0u,
            g_attn_pacc, g_attn_pm, g_attn_pl, n_heads, n_kv_heads);
        dim3 g2(n_heads, B);
        k_qsa_attn_q8_gqa8_reduce<<<g2, 64, 0, stream>>>(
            g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, n_heads, 256);
        return;
    }
    if (head_dim == 256u && n_heads == n_kv_heads * 8u) {
        dim3 grid(n_kv_heads, B);
        k_qsa_attn_q8_gqa8_causal_batch<<<grid, 64, 0, stream>>>(
            d_q, d_gate, static_cast<const DBlockQ8_0*>(d_k_q8),
            static_cast<const DBlockQ8_0*>(d_v_q8), d_att,
            start_pos, n_heads, n_kv_heads, d_pos_ptr);
        return;
    }
    dim3 grid(n_heads, B);
    k_qsa_attn_q8_causal_batch<<<grid, head_dim, 0, stream>>>(
        d_q, d_gate, static_cast<const DBlockQ8_0*>(d_k_q8),
        static_cast<const DBlockQ8_0*>(d_v_q8), d_att,
        start_pos, n_heads, n_kv_heads, head_dim, d_pos_ptr);
}

__global__ void k_qsa_attn_q4_causal_batch(const float* __restrict__ q,
                                           const float* __restrict__ gate,
                                           const DBlockQ4_0* __restrict__ k_q4,
                                           const DBlockQ4_0* __restrict__ v_q4,
                                           float* __restrict__ att,
                                           uint32_t start_pos_val, uint32_t n_heads,
                                           uint32_t n_kv_heads, uint32_t head_dim,
                                           const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t start_pos = d_pos_ptr ? *d_pos_ptr : start_pos_val;
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    const uint32_t n_sel = start_pos + t + 1u;
    const uint32_t gqa = n_heads / n_kv_heads;
    const uint32_t kh = h / gqa;
    const uint32_t blk_per_head = head_dim >> 5;
    const uint32_t kv_blks_per_tok = n_kv_heads * blk_per_head;
    const uint32_t db = d >> 5;
    const uint32_t dj = d & 31u;

    const size_t q_off = (size_t(t) * n_heads + h) * head_dim + d;
    const float qd = q[q_off] * rsqrtf(float(head_dim));
    __shared__ float smem[32];
    __shared__ float s_score;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (uint32_t j = 0; j < n_sel; j++) {
        const DBlockQ4_0* kb = k_q4 + size_t(j) * kv_blks_per_tok + kh * blk_per_head;
        const float kd = d_q4_0_val(kb[db], dj);
        float sc = block_sum(qd * kd, smem);
        if (d == 0) s_score = sc;
        __syncthreads();
        sc = s_score;
        const float m_new = fmaxf(m_max, sc);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(sc - m_new);
        const DBlockQ4_0* vb = v_q4 + size_t(j) * kv_blks_per_tok + kh * blk_per_head;
        const float vd = d_q4_0_val(vb[db], dj);
        acc = acc * alpha + p * vd;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }
    att[q_off] = (acc / l_sum) * d_sigmoid(gate[q_off]);
}

__global__ void k_qsa_attn_q4_gqa8_causal_batch(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const DBlockQ4_0* __restrict__ k_q4,
    const DBlockQ4_0* __restrict__ v_q4,
    float* __restrict__ att,
    uint32_t start_pos_val, uint32_t n_heads, uint32_t n_kv_heads,
    const uint32_t* __restrict__ d_pos_ptr) {
    constexpr uint32_t D = 256u;
    constexpr float kLog2E = 1.4426950408889634f;
    const uint32_t start_pos = d_pos_ptr ? *d_pos_ptr : start_pos_val;
    const uint32_t kh = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t db = tid >> 3;
    const uint32_t sub = tid & 7u;
    const uint32_t d4 = tid * 4u;
    const uint32_t n_sel = start_pos + t + 1u;
    const uint32_t kv_blks_per_tok = n_kv_heads * 8u;

    const float inv_s = rsqrtf(float(D)) * kLog2E;
    float4 qr[8], acc[8];
    const size_t q_base = (size_t(t) * n_heads + kh * 8u) * D + d4;
    #pragma unroll
    for (uint32_t g = 0; g < 8; g++) {
        const float4 qv = *reinterpret_cast<const float4*>(q + q_base + size_t(g) * D);
        qr[g] = make_float4(qv.x * inv_s, qv.y * inv_s, qv.z * inv_s, qv.w * inv_s);
        acc[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __shared__ float sh_warp[4][8][2];
    __shared__ float sh_alpha[8], sh_p[4][8], sh_m[8], sh_l[8];
    if (tid < 8u) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; }
    __syncthreads();

    for (uint32_t jb = 0; jb < n_sel; jb += 4u) {
        const uint32_t cnt = min(4u, n_sel - jb);
        #pragma unroll
        for (uint32_t k = 0; k < 4; k++) {
            if (k < cnt) {
                const DBlockQ4_0* kb = k_q4 + size_t(jb + k) * kv_blks_per_tok + kh * 8u;
                const float kd_sc = d_half_to_float(kb[db].d);
                const uint32_t kw = uint32_t(d_q4_0_unpack4(kb[db].qs, sub));
                const float k0 = kd_sc * float(int8_t(kw & 0xFFu));
                const float k1 = kd_sc * float(int8_t((kw >> 8) & 0xFFu));
                const float k2 = kd_sc * float(int8_t((kw >> 16) & 0xFFu));
                const float k3 = kd_sc * float(int8_t((kw >> 24) & 0xFFu));
                #pragma unroll
                for (uint32_t g = 0; g < 8; g++) {
                    float dot = fmaf(qr[g].x, k0, fmaf(qr[g].y, k1, fmaf(qr[g].z, k2, qr[g].w * k3)));
                    dot = warp_sum(dot);
                    if (lane == 0u) sh_warp[k][g][wid] = dot;
                }
            }
        }
        __syncthreads();

        if (tid < 8u) {
            float sc[4];
            float m_tile = sh_m[tid];
            #pragma unroll
            for (uint32_t k = 0; k < 4; k++) {
                if (k < cnt) {
                    const float s = sh_warp[k][tid][0] + sh_warp[k][tid][1];
                    sc[k] = s;
                    m_tile = fmaxf(m_tile, s);
                }
            }
            const float alpha = exp2f(sh_m[tid] - m_tile);
            sh_alpha[tid] = alpha;
            float l_new = sh_l[tid] * alpha;
            #pragma unroll
            for (uint32_t k = 0; k < 4; k++) {
                if (k < cnt) {
                    const float pv = exp2f(sc[k] - m_tile);
                    sh_p[k][tid] = pv;
                    l_new += pv;
                }
            }
            sh_m[tid] = m_tile;
            sh_l[tid] = l_new;
        }
        float4 vd_t[4];
        #pragma unroll
        for (uint32_t k = 0; k < 4; k++) {
            if (k < cnt) {
                const DBlockQ4_0* vb = v_q4 + size_t(jb + k) * kv_blks_per_tok + kh * 8u;
                const float vs = d_half_to_float(vb[db].d);
                const uint32_t vw = uint32_t(d_q4_0_unpack4(vb[db].qs, sub));
                vd_t[k] = make_float4(vs * float(int8_t(vw & 0xFFu)),
                                      vs * float(int8_t((vw >> 8) & 0xFFu)),
                                      vs * float(int8_t((vw >> 16) & 0xFFu)),
                                      vs * float(int8_t((vw >> 24) & 0xFFu)));
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t g = 0; g < 8; g++) {
            const float al = sh_alpha[g];
            float4 a = make_float4(acc[g].x * al, acc[g].y * al, acc[g].z * al, acc[g].w * al);
            #pragma unroll
            for (uint32_t k = 0; k < 4; k++) {
                if (k < cnt) {
                    const float pv = sh_p[k][g];
                    a.x = fmaf(pv, vd_t[k].x, a.x);
                    a.y = fmaf(pv, vd_t[k].y, a.y);
                    a.z = fmaf(pv, vd_t[k].z, a.z);
                    a.w = fmaf(pv, vd_t[k].w, a.w);
                }
            }
            acc[g] = a;
        }
    }

    #pragma unroll
    for (uint32_t g = 0; g < 8; g++) {
        const size_t off = q_base + size_t(g) * D;
        const float inv_l = 1.0f / sh_l[g];
        const float4 gv = *reinterpret_cast<const float4*>(gate + off);
        *reinterpret_cast<float4*>(att + off) = make_float4(
            (acc[g].x * inv_l) * d_sigmoid(gv.x),
            (acc[g].y * inv_l) * d_sigmoid(gv.y),
            (acc[g].z * inv_l) * d_sigmoid(gv.z),
            (acc[g].w * inv_l) * d_sigmoid(gv.w));
    }
}

void launch_qsa_attn_q4_causal_batch(const float* d_q, const float* d_gate,
                                     const void* d_k_q4, const void* d_v_q4,
                                     float* d_att, uint32_t start_pos, uint32_t B,
                                     uint32_t n_heads, uint32_t n_kv_heads,
                                     uint32_t head_dim, cudaStream_t stream,
                                     const uint32_t* d_pos_ptr) {
    if (d_pos_ptr && B <= 8u && head_dim == 256u && n_heads == n_kv_heads * 8u) {
        ensure_internal_scratch();
        dim3 g1(n_kv_heads, B, kGqaSplits);
        k_qsa_attn_q8_gqa8_splitk<false, true><<<g1, 64, 0, stream>>>(
            d_q, d_k_q4, d_v_q4,
            nullptr, 0u, nullptr, d_pos_ptr, 0u,
            g_attn_pacc, g_attn_pm, g_attn_pl, n_heads, n_kv_heads);
        dim3 g2(n_heads, B);
        k_qsa_attn_q8_gqa8_reduce<<<g2, 64, 0, stream>>>(
            g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, n_heads, 256);
        return;
    }
    if (head_dim == 256u && n_heads == n_kv_heads * 8u) {
        dim3 grid(n_kv_heads, B);
        k_qsa_attn_q4_gqa8_causal_batch<<<grid, 64, 0, stream>>>(
            d_q, d_gate, static_cast<const DBlockQ4_0*>(d_k_q4),
            static_cast<const DBlockQ4_0*>(d_v_q4), d_att,
            start_pos, n_heads, n_kv_heads, d_pos_ptr);
        return;
    }
    dim3 grid(n_heads, B);
    k_qsa_attn_q4_causal_batch<<<grid, head_dim, 0, stream>>>(
        d_q, d_gate, static_cast<const DBlockQ4_0*>(d_k_q4),
        static_cast<const DBlockQ4_0*>(d_v_q4), d_att,
        start_pos, n_heads, n_kv_heads, head_dim, d_pos_ptr);
}


// ---- QSA Direct-Paged Zero-Gather Prefill Kernels + Lazy Scratch ------------

static constexpr uint32_t kQsaPfChunkB  = 32u;
static constexpr uint32_t kQsaPfMaxTies = 4096u;
static constexpr uint32_t kQsaPfSplits  = 2u;
static int32_t*  g_pf_iq_i8          = nullptr;
static float*    g_pf_iq_sc          = nullptr;
static uint32_t* g_pf_hist           = nullptr;
static uint32_t* g_pf_tb             = nullptr;
static uint32_t* g_pf_counts         = nullptr;
static uint32_t* g_pf_tie_idx        = nullptr;
static float*    g_pf_tie_val        = nullptr;
static uint32_t* g_pf_tok_npools     = nullptr;
static uint32_t* g_pf_gt_idx         = nullptr;
static uint32_t  g_pf_max_kp_stride  = 0u;
static float*    g_pf_scores         = nullptr;
static uint32_t  g_pf_scores_stride  = 0u;
static float*    g_pf_pacc           = nullptr;
static float*    g_pf_pm             = nullptr;
static float*    g_pf_pl             = nullptr;
static uint32_t  g_pf_pacc_heads     = 0u;

static bool g_pf_fixed_ready = false;

static void ensure_qsa_pf_scratch(uint32_t max_k_pools, uint32_t max_n_pools_needed,
                                  uint32_t n_heads) {
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    if (!g_pf_fixed_ready) {
        try {
            cu_malloc_checked(&g_pf_iq_i8,      size_t(kQsaPfChunkB) * 4u * 4u * 8u * sizeof(int32_t), "g_pf_iq_i8");
            cu_malloc_checked(&g_pf_iq_sc,      size_t(kQsaPfChunkB) * 4u * 4u * sizeof(float),        "g_pf_iq_sc");
            cu_malloc_checked(&g_pf_hist,       size_t(kQsaPfChunkB) * kTopkBinsConst * sizeof(uint32_t), "g_pf_hist");
            cu_malloc_checked(&g_pf_tb,         size_t(kQsaPfChunkB) * sizeof(uint32_t),               "g_pf_tb");
            cu_malloc_checked(&g_pf_counts,     size_t(kQsaPfChunkB) * 2u * sizeof(uint32_t),          "g_pf_counts");
            cu_malloc_checked(&g_pf_tie_idx,    size_t(kQsaPfChunkB) * kQsaPfMaxTies * sizeof(uint32_t), "g_pf_tie_idx");
            cu_malloc_checked(&g_pf_tie_val,    size_t(kQsaPfChunkB) * kQsaPfMaxTies * sizeof(float),  "g_pf_tie_val");
            cu_malloc_checked(&g_pf_tok_npools, size_t(kQsaPfChunkB) * sizeof(uint32_t),               "g_pf_tok_npools");
            g_pf_fixed_ready = true;
        } catch (...) {
            cf(g_pf_iq_i8); cf(g_pf_iq_sc); cf(g_pf_hist); cf(g_pf_tb);
            cf(g_pf_counts); cf(g_pf_tie_idx); cf(g_pf_tie_val); cf(g_pf_tok_npools);
            throw;
        }
    }
    if (max_k_pools > g_pf_max_kp_stride) {
        cf(g_pf_gt_idx);
        g_pf_max_kp_stride = 0u;
        uint32_t next_stride = ((max_k_pools + 511u) / 512u) * 512u;
        if (next_stride == 0u) next_stride = 512u;
        cu_malloc_checked(&g_pf_gt_idx, size_t(kQsaPfChunkB) * next_stride * sizeof(uint32_t), "g_pf_gt_idx");
        g_pf_max_kp_stride = next_stride;
    }
    if (max_n_pools_needed > g_pf_scores_stride) {
        cf(g_pf_scores);
        g_pf_scores_stride = 0u;
        uint32_t next_stride = ((max_n_pools_needed + 4095u) / 4096u) * 4096u;
        if (next_stride == 0u) next_stride = 4096u;
        cu_malloc_checked(&g_pf_scores, size_t(kQsaPfChunkB) * next_stride * sizeof(float), "g_pf_scores");
        g_pf_scores_stride = next_stride;
    }
    if (n_heads > g_pf_pacc_heads) {
        cf(g_pf_pacc); cf(g_pf_pm); cf(g_pf_pl);
        g_pf_pacc_heads = 0u;
        const size_t n_slots = size_t(kQsaPfChunkB) * n_heads * kQsaPfSplits;
        try {
            cu_malloc_checked(&g_pf_pacc, n_slots * 256u * sizeof(float), "g_pf_pacc");
            cu_malloc_checked(&g_pf_pm,   n_slots * sizeof(float),        "g_pf_pm");
            cu_malloc_checked(&g_pf_pl,   n_slots * sizeof(float),        "g_pf_pl");
            g_pf_pacc_heads = n_heads;
        } catch (...) {
            cf(g_pf_pacc); cf(g_pf_pm); cf(g_pf_pl);
            throw;
        }
    }
}

// Multi-token DP4A Q8_0 indexer score writer (sub_b <= 16, 8 warps = 8 pools/CTA).
// Histogram runs separately in shared memory (k_qsa_topk_hist_batch) to avoid global atomic contention.
__global__ void k_qsa_indexer_score_dp4a_pf(
    const int32_t* __restrict__ iq_i8,
    const float* __restrict__ iq_sc,
    const DBlockQ8_0* __restrict__ pooled_q8,
    float* __restrict__ scores, uint32_t scores_stride,
    uint32_t max_np, uint32_t s_pos, uint32_t pool_sz,
    uint32_t sub_t0, uint32_t sub_b) {
    __shared__ int32_t s_iq_i8[16][4][4][8];
    __shared__ float   s_iq_sc[16][4][4];
    const uint32_t tid = threadIdx.x;   // 0..255
    const uint32_t wid = tid >> 5;      // 0..7 (1 warp per pool)
    const uint32_t lane = tid & 31u;
    const uint32_t b = lane >> 3;       // 0..3 (Q8_0 block inside 128-dim pool key)
    const uint32_t j = lane & 7u;       // 0..7 (int32 word inside 32-elem Q8_0 block)

    const uint32_t n_i8 = sub_b * 128u;
    const uint32_t n_sc = sub_b * 16u;
    const int32_t* src_i8 = iq_i8 + size_t(sub_t0) * 128u;
    const float*   src_sc = iq_sc + size_t(sub_t0) * 16u;
    for (uint32_t i = tid; i < n_i8; i += blockDim.x) {
        reinterpret_cast<int32_t*>(s_iq_i8)[i] = src_i8[i];
    }
    for (uint32_t i = tid; i < n_sc; i += blockDim.x) {
        reinterpret_cast<float*>(s_iq_sc)[i] = src_sc[i];
    }
    __syncthreads();

    const uint32_t p0 = blockIdx.x * 8u + wid;
    const uint32_t stride_p = gridDim.x * 8u;
    const float inv_s = rsqrtf(128.0f);

    for (uint32_t p = p0; p < max_np; p += stride_p) {
        const DBlockQ8_0* kb = pooled_q8 + size_t(p) * 4u + b;
        const float kd = d_half_to_float(kb->d) * inv_s;
        const uint16_t* k16 = reinterpret_cast<const uint16_t*>(kb->qs) + j * 2u;
        const int32_t kw = int32_t(uint32_t(k16[0]) | (uint32_t(k16[1]) << 16));

        for (uint32_t t = 0u; t < sub_b; t++) {
            const uint32_t t_abs = sub_t0 + t;
            const uint32_t np_t = (s_pos + t_abs + 1u) / pool_sz;
            if (p >= np_t) continue;

            float total = 0.0f;
            #pragma unroll
            for (uint32_t h = 0u; h < 4u; h++) {
                int32_t acc = __dp4a(kw, s_iq_i8[t][h][b][j], 0);
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
                float v = float(acc) * (kd * s_iq_sc[t][h][b]);
                v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
                v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
                if (lane == 0u && v > 0.0f) total += v;
            }
            if (lane == 0u) {
                scores[size_t(t_abs) * scores_stride + p] = total;
            }
        }
    }
}

// Parallel per-token exact 2-pass 1024-sub-bin IEEE-754 tie-breaker (1 CTA per token).
__global__ void k_qsa_topk_tiebreak_per_tok(
    uint32_t max_k_pools, uint32_t max_kp_stride, uint32_t max_ties,
    const uint32_t* __restrict__ counts_all,
    uint32_t* __restrict__ gt_all,
    const uint32_t* __restrict__ tie_idx_all,
    const float* __restrict__ tie_val_all,
    uint32_t* __restrict__ tok_npools) {
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;  // 0..255
    __shared__ uint32_t sub_hist[1024];
    __shared__ uint32_t sh_pick_cnt;
    __shared__ uint32_t sh_wt[8];
    __shared__ uint32_t sh_sub_tb;

    const uint32_t n_gt = min(counts_all[t * 2u + 0u], max_k_pools);
    const uint32_t n_tie = min(counts_all[t * 2u + 1u], max_ties);
    const uint32_t need = max_k_pools - n_gt;
    uint32_t* gt_t = gt_all + size_t(t) * max_kp_stride;
    const uint32_t* tidx_t = tie_idx_all + size_t(t) * max_ties;
    const float* tval_t = tie_val_all + size_t(t) * max_ties;

    if (need > 0u && n_tie > 0u) {
        if (n_tie <= need) {
            for (uint32_t i = tid; i < n_tie; i += blockDim.x) gt_t[n_gt + i] = tidx_t[i];
            __syncthreads();
        } else {
            // Pass 1: bits 19..10 (1024 sub-bins)
            for (uint32_t b = tid; b < 1024u; b += blockDim.x) sub_hist[b] = 0u;
            if (tid == 0u) sh_pick_cnt = n_gt;
            __syncthreads();
            for (uint32_t i = tid; i < n_tie; i += blockDim.x) {
                const uint32_t b1 = (__float_as_uint(tval_t[i]) >> 10) & 1023u;
                atomicAdd(&sub_hist[b1], 1u);
            }
            __syncthreads();
            const uint32_t sb1 = d_hist_find_thresh_256<1024u>(
                sub_hist, need, tid, sh_wt, &sh_sub_tb);
            for (uint32_t i = tid; i < n_tie; i += blockDim.x) {
                const uint32_t b1 = (__float_as_uint(tval_t[i]) >> 10) & 1023u;
                if (b1 > sb1) {
                    const uint32_t p = atomicAdd(&sh_pick_cnt, 1u);
                    if (p < max_k_pools) gt_t[p] = tidx_t[i];
                }
            }
            __syncthreads();

            // Pass 2: bits 9..0 (1024 sub-bins) over elements in sb1
            const uint32_t rem = (sh_pick_cnt < max_k_pools) ? (max_k_pools - sh_pick_cnt) : 0u;
            if (rem > 0u) {
                for (uint32_t b = tid; b < 1024u; b += blockDim.x) sub_hist[b] = 0u;
                __syncthreads();
                for (uint32_t i = tid; i < n_tie; i += blockDim.x) {
                    const uint32_t bits = __float_as_uint(tval_t[i]);
                    if (((bits >> 10) & 1023u) == sb1) atomicAdd(&sub_hist[bits & 1023u], 1u);
                }
                __syncthreads();
                const uint32_t sb2 = d_hist_find_thresh_256<1024u>(
                    sub_hist, rem, tid, sh_wt, &sh_sub_tb);
                for (uint32_t i = tid; i < n_tie; i += blockDim.x) {
                    const uint32_t bits = __float_as_uint(tval_t[i]);
                    if (((bits >> 10) & 1023u) == sb1 && (bits & 1023u) > sb2) {
                        const uint32_t p = atomicAdd(&sh_pick_cnt, 1u);
                        if (p < max_k_pools) gt_t[p] = tidx_t[i];
                    }
                }
                __syncthreads();
                for (uint32_t i = tid; i < n_tie; i += blockDim.x) {
                    const uint32_t bits = __float_as_uint(tval_t[i]);
                    if (((bits >> 10) & 1023u) == sb1 && (bits & 1023u) == sb2) {
                        const uint32_t p = atomicAdd(&sh_pick_cnt, 1u);
                        if (p < max_k_pools) gt_t[p] = tidx_t[i];
                    }
                }
                __syncthreads();
            }
        }
    }
    if (tid == 0u) tok_npools[t] = min(max_k_pools, n_gt + n_tie);
}

// WMMA FP16 Tensor Core direct-from-paged GQA-8 Flash-Decoding (128 threads, 4 warps, ~22.2 KB SMEM).
// Supports both Q8_0 (IsQ4Kv=false) and Q4_0 (IsQ4Kv=true) KV caches.
template <bool IsQ4Kv>
__global__ void k_qsa_attn_q8_gqa8_paged_direct(
    const float* __restrict__ q,
    uint8_t* const* __restrict__ k_pages,
    uint8_t* const* __restrict__ v_pages,
    const uint32_t* __restrict__ gt_all, uint32_t max_kp_stride,
    const uint32_t* __restrict__ tok_npools,
    uint32_t s_pos, uint32_t pool_sz, uint32_t kv_row_bytes,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    uint32_t n_heads) {
    using namespace nvcuda::wmma;
    constexpr uint32_t D = 256u;
    constexpr float kLog2E = 1.4426950408889634f;
    const uint32_t kh = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    const uint32_t tid = threadIdx.x;   // 0..127
    const uint32_t wid = tid >> 5;      // 0..3 (each warp owns 64 D-dims)
    const uint32_t lane = tid & 31u;
    const uint32_t ti = tid >> 3;       // 0..15 (KV row in tile)
    const uint32_t blk_i = tid & 7u;    // 0..7  (Q8_0 block inside 256-dim row)

    const uint32_t cp = s_pos + t;
    const uint32_t nkp = tok_npools[t];
    const uint32_t n_pool_toks = nkp * pool_sz;
    const uint32_t tail_start = ((cp + 1u) / pool_sz) * pool_sz;
    const uint32_t n_tail = (cp + 1u) - tail_start;
    const uint32_t n_sel = n_pool_toks + n_tail;
    const uint32_t* tok_pools = gt_all + size_t(t) * max_kp_stride;

    const uint32_t chunk = (n_sel + kQsaPfSplits - 1u) / kQsaPfSplits;
    const uint32_t j0 = sp * chunk;
    const uint32_t j1 = min(j0 + chunk, n_sel);

    if (j0 >= j1) {
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t i = tid; i < 8u * 64u; i += 128u) {
            const uint32_t g = i >> 6;
            const uint32_t d4 = (i & 63u) * 4u;
            const uint32_t idx = (t * n_heads + kh * 8u + g) * kQsaPfSplits + sp;
            *reinterpret_cast<float4*>(part_acc + size_t(idx) * D + d4) = z4;
        }
        if (tid < 8u) {
            const uint32_t idx = (t * n_heads + kh * 8u + tid) * kQsaPfSplits + sp;
            part_m[idx] = -1e30f;
            part_l[idx] = 0.0f;
        }
        return;
    }

    alignas(16) __shared__ __half sQ[16][264];    // 8,448 B
    alignas(16) __shared__ __half sKV[16][264];   // 8,448 B (reused for K then V)
    alignas(16) __shared__ float  sS[4][16][20];  // 5,120 B (ldm=20 eliminates bank conflicts)
    alignas(16) __shared__ __half sP[16][16];     //   512 B
    __shared__ float    s_m[8];                   //    32 B
    __shared__ float    s_l[8];                   //    32 B
    __shared__ float    s_alpha[8];               //    32 B
    __shared__ uint32_t s_pg[16];                 //    64 B
    __shared__ uint32_t s_off[16];                //    64 B (total 22,752 B -> 4 CTAs/SM on sm_89)

    const float q_scale = rsqrtf(float(D));
    const size_t q_base = (size_t(t) * n_heads + kh * 8u) * D;
    for (uint32_t i = tid; i < 8u * 64u; i += 128u) {
        const uint32_t g = i >> 6;
        const uint32_t d4 = (i & 63u) * 4u;
        const float4 qv = *reinterpret_cast<const float4*>(q + q_base + size_t(g) * D + d4);
        __half2* dst2 = reinterpret_cast<__half2*>(&sQ[g][d4]);
        dst2[0] = __floats2half2_rn(qv.x * q_scale, qv.y * q_scale);
        dst2[1] = __floats2half2_rn(qv.z * q_scale, qv.w * q_scale);
    }
    for (uint32_t i = tid; i < 256u; i += 128u) {
        *reinterpret_cast<uint4*>(&sQ[8u + (i >> 5)][(i & 31u) * 8u]) =
            make_uint4(0u, 0u, 0u, 0u);
    }
    sP[8u + (tid >> 4)][tid & 15u] = __float2half_rn(0.0f);
    if (tid < 8u) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }

    const uint32_t g_base = (lane >> 4) * 4u;  // 0 for lanes 0..15, 4 for lanes 16..31
    const uint32_t lc = lane & 15u;
    float o_acc[4][4];
    #pragma unroll
    for (uint32_t c = 0u; c < 4u; c++) {
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; r++) o_acc[c][r] = 0.0f;
    }
    __syncthreads();

    for (uint32_t jb = j0; jb < j1; jb += 16u) {
        const uint32_t cnt = min(16u, j1 - jb);

        // Step A: Load & dequant K[16, 256] directly from paged KV (1 thread per Q8_0 block).
        if (ti < cnt) {
            const uint32_t j = jb + ti;
            uint32_t abs_tok;
            if (pool_sz == 4u) {
                abs_tok = (j < n_pool_toks)
                    ? (tok_pools[j >> 2] * 4u + (j & 3u))
                    : (tail_start + (j - n_pool_toks));
            } else {
                abs_tok = (j < n_pool_toks)
                    ? (tok_pools[j / pool_sz] * pool_sz + (j % pool_sz))
                    : (tail_start + (j - n_pool_toks));
            }
            const uint32_t pg = abs_tok >> 12;
            const uint32_t off = abs_tok & 4095u;
            if (blk_i == 0u) {
                s_pg[ti] = pg;
                s_off[ti] = off;
            }
            if constexpr (IsQ4Kv) {
                const DBlockQ4_0* kb = reinterpret_cast<const DBlockQ4_0*>(
                    k_pages[pg] + size_t(off) * kv_row_bytes) + kh * 8u + blk_i;
                const float kd = d_half_to_float(kb->d);
                const uint16_t* kp = reinterpret_cast<const uint16_t*>(kb->qs);
                __half2* dst2 = reinterpret_cast<__half2*>(&sKV[ti][blk_i * 32u]);
                #pragma unroll
                for (int e = 0; e < 8; e++) {
                    const uint16_t p = kp[e];
                    const uint32_t b0 = p & 0xFFu;
                    const uint32_t b1 = p >> 8;
                    dst2[e] = __floats2half2_rn(kd * float(int(b0 & 0xFu) - 8),
                                                kd * float(int(b1 & 0xFu) - 8));
                    dst2[8 + e] = __floats2half2_rn(kd * float(int(b0 >> 4) - 8),
                                                    kd * float(int(b1 >> 4) - 8));
                }
            } else {
                const DBlockQ8_0* kb = reinterpret_cast<const DBlockQ8_0*>(
                    k_pages[pg] + size_t(off) * kv_row_bytes) + kh * 8u + blk_i;
                const float kd = d_half_to_float(kb->d);
                const uint16_t* kp = reinterpret_cast<const uint16_t*>(kb->qs);
                __half2* dst2 = reinterpret_cast<__half2*>(&sKV[ti][blk_i * 32u]);
                #pragma unroll
                for (int e = 0; e < 16; e++) {
                    const uint16_t p = kp[e];
                    dst2[e] = __floats2half2_rn(kd * float(int8_t(p & 0xFFu)),
                                                kd * float(int8_t(p >> 8)));
                }
            }
        } else {
            uint4* dst4 = reinterpret_cast<uint4*>(&sKV[ti][blk_i * 32u]);
            #pragma unroll
            for (int e = 0; e < 4; e++) dst4[e] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // Step B: WMMA S = Q @ K^T (4 warps split D=256 into 4 x 64-dim slices).
        fragment<accumulator, 16, 16, 16, float> sf;
        fill_fragment(sf, 0.0f);
        fragment<matrix_a, 16, 16, 16, __half, row_major> q_frag;
        fragment<matrix_b, 16, 16, 16, __half, col_major> k_frag;
        #pragma unroll
        for (uint32_t ko = 0u; ko < 64u; ko += 16u) {
            const uint32_t ks = wid * 64u + ko;
            load_matrix_sync(q_frag, &sQ[0][ks], 264);
            load_matrix_sync(k_frag, &sKV[0][ks], 264);
            mma_sync(sf, q_frag, k_frag, sf);
        }
        store_matrix_sync(&sS[wid][0][0], sf, 20, mem_row_major);
        __syncthreads();

        // Step C: Online softmax (threads 0..7) overlapped with V load & dequant into sKV.
        if (tid < 8u) {
            const uint32_t g = tid;
            float sc[16];
            float m_tile = s_m[g];
            #pragma unroll
            for (uint32_t k = 0u; k < 16u; k++) {
                if (k < cnt) {
                    const float sv = (sS[0][g][k] + sS[1][g][k] +
                                      sS[2][g][k] + sS[3][g][k]) * kLog2E;
                    sc[k] = sv;
                    m_tile = fmaxf(m_tile, sv);
                }
            }
            const float alpha = exp2f(s_m[g] - m_tile);
            s_alpha[g] = alpha;
            float l_new = s_l[g] * alpha;
            #pragma unroll
            for (uint32_t k = 0u; k < 16u; k++) {
                if (k < cnt) {
                    const float pv = exp2f(sc[k] - m_tile);
                    sP[g][k] = __float2half_rn(pv);
                    l_new += pv;
                } else {
                    sP[g][k] = __float2half_rn(0.0f);
                }
            }
            s_m[g] = m_tile;
            s_l[g] = l_new;
        }
        if (ti < cnt) {
            if constexpr (IsQ4Kv) {
                const DBlockQ4_0* vb = reinterpret_cast<const DBlockQ4_0*>(
                    v_pages[s_pg[ti]] + size_t(s_off[ti]) * kv_row_bytes) + kh * 8u + blk_i;
                const float vd = d_half_to_float(vb->d);
                const uint16_t* vp = reinterpret_cast<const uint16_t*>(vb->qs);
                __half2* dst2 = reinterpret_cast<__half2*>(&sKV[ti][blk_i * 32u]);
                #pragma unroll
                for (int e = 0; e < 8; e++) {
                    const uint16_t p = vp[e];
                    const uint32_t b0 = p & 0xFFu;
                    const uint32_t b1 = p >> 8;
                    dst2[e] = __floats2half2_rn(vd * float(int(b0 & 0xFu) - 8),
                                                vd * float(int(b1 & 0xFu) - 8));
                    dst2[8 + e] = __floats2half2_rn(vd * float(int(b0 >> 4) - 8),
                                                    vd * float(int(b1 >> 4) - 8));
                }
            } else {
                const DBlockQ8_0* vb = reinterpret_cast<const DBlockQ8_0*>(
                    v_pages[s_pg[ti]] + size_t(s_off[ti]) * kv_row_bytes) + kh * 8u + blk_i;
                const float vd = d_half_to_float(vb->d);
                const uint16_t* vp = reinterpret_cast<const uint16_t*>(vb->qs);
                __half2* dst2 = reinterpret_cast<__half2*>(&sKV[ti][blk_i * 32u]);
                #pragma unroll
                for (int e = 0; e < 16; e++) {
                    const uint16_t p = vp[e];
                    dst2[e] = __floats2half2_rn(vd * float(int8_t(p & 0xFFu)),
                                                vd * float(int8_t(p >> 8)));
                }
            }
        }
        __syncthreads();

        // Step D: Rescale o_acc ONCE per tile, then accumulate WMMA PV = P @ V across 4 x 16 cols.
        const float al0 = s_alpha[g_base + 0u];
        const float al1 = s_alpha[g_base + 1u];
        const float al2 = s_alpha[g_base + 2u];
        const float al3 = s_alpha[g_base + 3u];
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; c++) {
            o_acc[c][0] *= al0;
            o_acc[c][1] *= al1;
            o_acc[c][2] *= al2;
            o_acc[c][3] *= al3;
        }
        fragment<matrix_a, 16, 16, 16, __half, row_major> p_frag;
        load_matrix_sync(p_frag, &sP[0][0], 16);
        fragment<matrix_b, 16, 16, 16, __half, row_major> v_frag;
        fragment<accumulator, 16, 16, 16, float> pv_frag;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; c++) {
            fill_fragment(pv_frag, 0.0f);
            load_matrix_sync(v_frag, &sKV[0][wid * 64u + c * 16u], 264);
            mma_sync(pv_frag, p_frag, v_frag, pv_frag);
            store_matrix_sync(&sS[wid][0][0], pv_frag, 20, mem_row_major);
            __syncwarp();
            o_acc[c][0] += sS[wid][g_base + 0u][lc];
            o_acc[c][1] += sS[wid][g_base + 1u][lc];
            o_acc[c][2] += sS[wid][g_base + 2u][lc];
            o_acc[c][3] += sS[wid][g_base + 3u][lc];
            __syncwarp();
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t c = 0u; c < 4u; c++) {
        const uint32_t col = wid * 64u + c * 16u + lc;
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; r++) {
            const uint32_t g = g_base + r;
            const uint32_t idx = (t * n_heads + kh * 8u + g) * kQsaPfSplits + sp;
            part_acc[size_t(idx) * D + col] = o_acc[c][r];
        }
    }
    if (tid < 8u) {
        const uint32_t idx = (t * n_heads + kh * 8u + tid) * kQsaPfSplits + sp;
        part_m[idx] = s_m[tid];
        part_l[idx] = s_l[tid];
    }
}

// 64-thread float4 Split-K Reduce specialized for kQsaPfSplits (handles empty splits and n_sel=0).
__global__ void k_qsa_attn_q8_gqa8_reduce_pf(
    const float* __restrict__ part_acc, const float* __restrict__ part_m,
    const float* __restrict__ part_l, const float* __restrict__ gate,
    float* __restrict__ att, uint32_t n_heads, uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;  // 0..63
    const uint32_t d4 = tid * 4u;
    const uint32_t base = (t * n_heads + h) * kQsaPfSplits;
    __shared__ float sh_w[kQsaPfSplits];
    __shared__ float sh_inv_l;

    if (tid == 0u) {
        float m_all = -1e30f;
        #pragma unroll
        for (uint32_t sp = 0u; sp < kQsaPfSplits; sp++) {
            const float lp = part_l[base + sp];
            if (lp > 0.0f) m_all = fmaxf(m_all, part_m[base + sp]);
        }
        float l_all = 0.0f;
        #pragma unroll
        for (uint32_t sp = 0u; sp < kQsaPfSplits; sp++) {
            const float lp = part_l[base + sp];
            const float w = (lp > 0.0f) ? exp2f(part_m[base + sp] - m_all) : 0.0f;
            sh_w[sp] = w;
            l_all += lp * w;
        }
        sh_inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    }
    __syncthreads();

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (uint32_t sp = 0u; sp < kQsaPfSplits; sp++) {
        const float w = sh_w[sp];
        if (w > 0.0f) {
            const float4 p = *reinterpret_cast<const float4*>(
                part_acc + size_t(base + sp) * head_dim + d4);
            acc.x = fmaf(p.x, w, acc.x);
            acc.y = fmaf(p.y, w, acc.y);
            acc.z = fmaf(p.z, w, acc.z);
            acc.w = fmaf(p.w, w, acc.w);
        }
    }
    const size_t off = (size_t(t) * n_heads + h) * head_dim + d4;
    const float4 gv = *reinterpret_cast<const float4*>(gate + off);
    const float inv_l = sh_inv_l;
    *reinterpret_cast<float4*>(att + off) = make_float4(
        (acc.x * inv_l) * d_sigmoid(gv.x),
        (acc.y * inv_l) * d_sigmoid(gv.y),
        (acc.z * inv_l) * d_sigmoid(gv.z),
        (acc.w * inv_l) * d_sigmoid(gv.w));
}

void launch_qsa_prefill_paged_direct(
    float* d_idx_q, const float* d_idx_q_norm,
    const void* d_pooled_q8,
    const float* d_sp_q, const float* d_sp_gate,
    uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
    float* d_sp_att,
    uint32_t start_pos, uint32_t B,
    uint32_t pool_sz, uint32_t max_k_pools,
    uint32_t idx_heads, uint32_t idx_dim,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t kv_row_bytes,
    uint32_t rotary_dim, double theta, float eps,
    cudaStream_t stream, bool is_q4_kv) {
    if (B == 0u) return;
    F8_CHECK(head_dim == 256u && n_heads == n_kv_heads * 8u &&
             idx_heads == 4u && idx_dim == 128u && pool_sz > 0u,
             "launch_qsa_prefill_paged_direct: requires head_dim=256, gqa=8, idx_heads=4, idx_dim=128");
    const uint32_t max_n_pools_needed = (start_pos + B) / pool_sz;
    ensure_qsa_pf_scratch(max_k_pools, max_n_pools_needed, n_heads);

    for (uint32_t t0 = 0u; t0 < B; t0 += kQsaPfChunkB) {
        const uint32_t cb = std::min<uint32_t>(kQsaPfChunkB, B - t0);
        const uint32_t s_pos = start_pos + t0;
        const uint32_t max_np = (s_pos + cb) / pool_sz;

        float* iq_chunk   = d_idx_q   + size_t(t0) * idx_heads * idx_dim;
        const float* q_ch = d_sp_q    + size_t(t0) * n_heads * head_dim;
        const float* g_ch = d_sp_gate + size_t(t0) * n_heads * head_dim;
        float* att_ch     = d_sp_att  + size_t(t0) * n_heads * head_dim;

        // Step 1: RoPE + Q8_1-style packing of indexer queries.
        dim3 qgrid(idx_heads, cb);
        k_qsa_iq_norm_rope_batch<<<qgrid, idx_dim, 0, stream>>>(
            iq_chunk, d_idx_q_norm, g_pf_iq_i8, g_pf_iq_sc,
            idx_heads, idx_dim, rotary_dim, theta, int32_t(s_pos), eps, nullptr);

        if (max_np > 0u && max_k_pools > 0u) {
            cudaMemsetAsync(g_pf_hist, 0, size_t(cb) * kTopkBinsConst * sizeof(uint32_t), stream);

            // Step 2: Multi-token DP4A indexer scoring (sub-chunks <= 16 tokens), then shared-mem histogram.
            const uint32_t gx = std::max<uint32_t>(1u, std::min<uint32_t>(232u, (max_np + 7u) >> 3));
            for (uint32_t sub_t0 = 0u; sub_t0 < cb; sub_t0 += 16u) {
                const uint32_t sub_b = std::min<uint32_t>(16u, cb - sub_t0);
                k_qsa_indexer_score_dp4a_pf<<<gx, 256, 0, stream>>>(
                    g_pf_iq_i8, g_pf_iq_sc,
                    static_cast<const DBlockQ8_0*>(d_pooled_q8),
                    g_pf_scores, g_pf_scores_stride,
                    max_np, s_pos, pool_sz, sub_t0, sub_b);
            }
            const uint32_t h_gx = std::max<uint32_t>(1u, std::min<uint32_t>(8u, (max_np + 255u) >> 8));
            k_qsa_topk_hist_batch<<<dim3(h_gx, cb), 256, 0, stream>>>(
                g_pf_scores, g_pf_scores_stride, s_pos, pool_sz, g_pf_hist, nullptr);

            // Step 3: Exact parallel per-token Top-K selection.
            k_qsa_topk_find_thresh_batch<<<cb, 256, 0, stream>>>(
                g_pf_hist, max_k_pools, g_pf_tb, g_pf_counts);
            const uint32_t c_gx = std::max<uint32_t>(1u, std::min<uint32_t>(16u, (max_np + 255u) >> 8));
            k_qsa_topk_collect_batch<<<dim3(c_gx, cb), 256, 0, stream>>>(
                g_pf_scores, g_pf_scores_stride, s_pos, pool_sz, max_k_pools,
                g_pf_max_kp_stride, kQsaPfMaxTies,
                g_pf_tb, g_pf_counts, g_pf_gt_idx, g_pf_tie_idx, g_pf_tie_val, nullptr);
            k_qsa_topk_tiebreak_per_tok<<<cb, 256, 0, stream>>>(
                max_k_pools, g_pf_max_kp_stride, kQsaPfMaxTies,
                g_pf_counts, g_pf_gt_idx, g_pf_tie_idx, g_pf_tie_val, g_pf_tok_npools);
        } else {
            cudaMemsetAsync(g_pf_tok_npools, 0, size_t(cb) * sizeof(uint32_t), stream);
        }

        // Step 4: Zero-gather WMMA FP16 direct-from-paged GQA-8 Split-K attention + reduce.
        dim3 agrid(n_kv_heads, cb, kQsaPfSplits);
        if (is_q4_kv) {
            k_qsa_attn_q8_gqa8_paged_direct<true><<<agrid, 128, 0, stream>>>(
                q_ch, d_k_pages, d_v_pages,
                g_pf_gt_idx, g_pf_max_kp_stride, g_pf_tok_npools,
                s_pos, pool_sz, kv_row_bytes,
                g_pf_pacc, g_pf_pm, g_pf_pl, n_heads);
        } else {
            k_qsa_attn_q8_gqa8_paged_direct<false><<<agrid, 128, 0, stream>>>(
                q_ch, d_k_pages, d_v_pages,
                g_pf_gt_idx, g_pf_max_kp_stride, g_pf_tok_npools,
                s_pos, pool_sz, kv_row_bytes,
                g_pf_pacc, g_pf_pm, g_pf_pl, n_heads);
        }
        dim3 rgrid(n_heads, cb);
        k_qsa_attn_q8_gqa8_reduce_pf<<<rgrid, 64, 0, stream>>>(
            g_pf_pacc, g_pf_pm, g_pf_pl, g_ch, att_ch, n_heads, 256u);
    }
}


}  // namespace f8::cu
