#include "ops/cuda/cuda_common.cuh"

namespace f8::cu {

// Shared internal scratch buffers allocated lazily once across all CUDA units.
DBlockQ8_1*         g_x_q8_1           = nullptr;
DBlockQ8_1*         g_act_q8_1         = nullptr;
uint8_t*            g_u_action         = nullptr;
float*              g_argmax_val2      = nullptr;
GpuGroupedHitBatch* g_grouped_batch_dp = nullptr;
float*              g_attn_pacc        = nullptr;
float*              g_attn_pm          = nullptr;
float*              g_attn_pl          = nullptr;
uint32_t*           g_topk_hist        = nullptr;
uint32_t*           g_topk_tb          = nullptr;
float*              g_ple_gated        = nullptr;
float*              g_ple_normed       = nullptr;
float*              g_argmax_val       = nullptr;
int32_t*            g_argmax_idx       = nullptr;
float*              g_topk64_val       = nullptr;
int32_t*            g_topk64_idx       = nullptr;
int32_t*            g_iq_i8            = nullptr;
float*              g_iq_sc            = nullptr;

void ensure_internal_scratch() {
    if (!g_attn_pacc) {
        cudaMalloc(&g_attn_pacc,        size_t(kMaxBatchScratch) * 32 * kGqaSplits * 256 * sizeof(float));
        cudaMalloc(&g_attn_pm,          size_t(kMaxBatchScratch) * 32 * kGqaSplits * sizeof(float));
        cudaMalloc(&g_attn_pl,          size_t(kMaxBatchScratch) * 32 * kGqaSplits * sizeof(float));
        cudaMalloc(&g_topk_hist,        size_t(8) * kTopkBinsConst * sizeof(uint32_t));
        cudaMalloc(&g_topk_tb,          size_t(8) * sizeof(uint32_t));
        cudaMalloc(&g_ple_gated,        size_t(8192) * sizeof(float));
        cudaMalloc(&g_ple_normed,       size_t(8192) * sizeof(float));
        cudaMalloc(&g_argmax_val,       size_t(kMaxBatchScratch) * kArgmaxBlks * sizeof(float));
        cudaMalloc(&g_argmax_val2,      size_t(kMaxBatchScratch) * kArgmaxBlks * sizeof(float));
        cudaMalloc(&g_argmax_idx,       size_t(kMaxBatchScratch) * kArgmaxBlks * sizeof(int32_t));
        cudaMalloc(&g_topk64_val,       size_t(kMaxBatchScratch) * kTopk64Blks * 64u * sizeof(float));
        cudaMalloc(&g_topk64_idx,       size_t(kMaxBatchScratch) * kTopk64Blks * 64u * sizeof(int32_t));
        cudaMalloc(&g_iq_i8,            size_t(8) * 4 * 4 * 8 * sizeof(int32_t));
        cudaMalloc(&g_iq_sc,            size_t(8) * 4 * 4 * sizeof(float));
        cudaMalloc(&g_x_q8_1,           size_t(kX_Q8_1MaxBlks) * sizeof(DBlockQ8_1));
        cudaMalloc(&g_act_q8_1,         size_t(kActQ8_1MaxBlks) * sizeof(DBlockQ8_1));
        cudaMalloc(&g_u_action,         size_t(kMaxUAction) * sizeof(uint8_t));
        cudaMalloc(&g_grouped_batch_dp, sizeof(GpuGroupedHitBatch));
        configure_hist_smem();
    }
}

__global__ void k_quantize_q8_1(const float* __restrict__ src,
                                DBlockQ8_1* __restrict__ dst,
                                uint32_t total_nb) {
    const uint32_t bi = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (bi >= total_nb) return;
    const uint32_t lane = threadIdx.x & 31u;
    const float v = src[size_t(bi) * 32u + lane];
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
        dst[bi].qs[lane >> 2] = int32_t(qb | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (lane == 0u) {
        dst[bi].d = d;
        dst[bi].s = d * float(qsum);
    }
}

void launch_quantize_q8_1(const float* d_X, void* d_X_q8_1, uint32_t in_cols,
                          uint32_t B, cudaStream_t stream) {
    if (B == 0u || in_cols == 0u) return;
    F8_CHECK((in_cols & 31u) == 0u, "launch_quantize_q8_1: in_cols must be multiple of 32");
    const uint32_t total_nb = B * (in_cols >> 5);
    k_quantize_q8_1<<<(total_nb + kWarpsPerBlock - 1u) / kWarpsPerBlock,
                      kWarpsPerBlock * 32, 0, stream>>>(
        d_X, static_cast<DBlockQ8_1*>(d_X_q8_1), total_nb);
}

__global__ void k_convert_f32_to_f16_v4(const float4* __restrict__ src,
                                        uint2* __restrict__ dst, uint32_t n4) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = src[i];
    __half2 h0 = __floats2half2_rn(v.x, v.y);
    __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 out;
    memcpy(&out.x, &h0, 4);
    memcpy(&out.y, &h1, 4);
    dst[i] = out;
}

__global__ void k_convert_f32_to_f16_scalar(const float* __restrict__ src,
                                            uint16_t* __restrict__ dst, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = d_float_to_half(src[i]);
}

void launch_convert_f32_to_f16(const float* d_src, uint16_t* d_dst,
                               uint32_t n, cudaStream_t stream) {
    if (n == 0u) return;
    const bool aligned = ((n & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_src) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_dst) & 7u) == 0u);
    if (aligned) {
        const uint32_t n4 = n >> 2;
        k_convert_f32_to_f16_v4<<<(n4 + 255u) / 256u, 256, 0, stream>>>(
            reinterpret_cast<const float4*>(d_src),
            reinterpret_cast<uint2*>(d_dst), n4);
    } else {
        k_convert_f32_to_f16_scalar<<<(n + 255u) / 256u, 256, 0, stream>>>(d_src, d_dst, n);
    }
}

__global__ void k_repack_q8_0_soa(const DBlockQ8_0* __restrict__ src,
                                  int8_t* __restrict__ qs_dst,
                                  uint16_t* __restrict__ scales_dst,
                                  size_t total_blks) {
    const size_t idx = size_t(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
    if (idx >= total_blks) return;
    const uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) scales_dst[idx] = src[idx].d;
    qs_dst[idx * 32u + lane] = src[idx].qs[lane];
}

void launch_repack_q8_0_soa(const void* d_q8_0_src, int8_t* d_qs_dst,
                            uint16_t* d_scales_dst, uint32_t out_rows,
                            uint32_t in_cols, cudaStream_t stream) {
    if (out_rows == 0u || in_cols == 0u) return;
    F8_CHECK((in_cols & 31u) == 0u, "launch_repack_q8_0_soa: in_cols must be multiple of 32");
    const size_t total_blks = size_t(out_rows) * (in_cols >> 5);
    const uint32_t grid = uint32_t((total_blks + kWarpsPerBlock - 1u) / kWarpsPerBlock);
    k_repack_q8_0_soa<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        static_cast<const DBlockQ8_0*>(d_q8_0_src), d_qs_dst, d_scales_dst, total_blks);
}

// SoA Planar Q8_0 __dp4a GEMV/GEMM: 4 warps/block = 4 rows/block, 16B int4 loads!
template <uint32_t TB, bool Exact = false>
__global__ void k_gemm_q8_0_soa_dp4a(const int8_t* __restrict__ d_qs,
                                     const uint16_t* __restrict__ d_scales,
                                     const DBlockQ8_1* __restrict__ x_q8_1,
                                     float* __restrict__ Y,
                                     uint32_t out_rows, uint32_t in_cols,
                                     uint32_t B, bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t t0 = blockIdx.y * TB;
    const uint32_t cur_b = Exact ? TB : min(TB, B - t0);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = in_cols >> 5;
    const uint32_t blk_off = lane >> 1;   // 0..15 (2 lanes share 1 Q8_0 block)
    const uint32_t half_blk = lane & 1u;  // 0: qs[0..3], 1: qs[4..7]
    const int4* wq4 = reinterpret_cast<const int4*>(d_qs + size_t(row) * in_cols);
    const uint16_t* ws = d_scales + size_t(row) * nb;

    float acc[TB];
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) acc[t] = 0.0f;

    for (uint32_t b0 = 0; b0 < nb; b0 += 16u) {
        const uint32_t b = b0 + blk_off;
        if (b < nb) {
            const int4 wv = wq4[size_t(b) * 2u + half_blk];
            const float wd = d_half_to_float(ws[b]);
            #pragma unroll
            for (uint32_t t = 0; t < TB; t++) {
                if (Exact || t < cur_b) {
                    const DBlockQ8_1* xb = x_q8_1 + size_t(t0 + t) * nb + b;
                    const int2 x01 = *reinterpret_cast<const int2*>(xb->qs + half_blk * 4u);
                    const int2 x23 = *reinterpret_cast<const int2*>(xb->qs + half_blk * 4u + 2u);
                    int32_t idot = __dp4a(wv.x, x01.x, 0);
                    idot = __dp4a(wv.y, x01.y, idot);
                    idot = __dp4a(wv.z, x23.x, idot);
                    idot = __dp4a(wv.w, x23.y, idot);
                    acc[t] = fmaf(wd * xb->d, float(idot), acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) {
        if (Exact || t < cur_b) {
            const float s = warp_sum(acc[t]);
            if (lane == 0u) {
                float& yref = Y[size_t(t0 + t) * out_rows + row];
                yref = add_to_y ? (yref + scale * s) : (scale * s);
            }
        }
    }
}

template <uint32_t TB, bool Exact = false>
__global__ void k_gemm_q8_0_soa_fp32(const int8_t* __restrict__ d_qs,
                                     const uint16_t* __restrict__ d_scales,
                                     const float* __restrict__ X,
                                     float* __restrict__ Y,
                                     uint32_t out_rows, uint32_t in_cols,
                                     uint32_t B, bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t t0 = blockIdx.y * TB;
    const uint32_t cur_b = Exact ? TB : min(TB, B - t0);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = in_cols >> 5;
    const uint32_t sub_blk = lane >> 3;
    const uint32_t sub_off = (lane & 7u) * 4u;
    const int8_t* wr = d_qs + size_t(row) * in_cols;
    const uint16_t* ws = d_scales + size_t(row) * nb;

    float acc[TB];
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) acc[t] = 0.0f;

    for (uint32_t b = sub_blk; b < nb; b += 4u) {
        const float d = d_half_to_float(ws[b]);
        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(wr + size_t(b) * 32u + sub_off);
        const float w0 = d * float(int8_t(q4 & 0xFFu));
        const float w1 = d * float(int8_t((q4 >> 8) & 0xFFu));
        const float w2 = d * float(int8_t((q4 >> 16) & 0xFFu));
        const float w3 = d * float(int8_t((q4 >> 24) & 0xFFu));
        const uint32_t xoff = b * 32u + sub_off;
        #pragma unroll
        for (uint32_t t = 0; t < TB; t++) {
            if (Exact || t < cur_b) {
                const float4 xv = *reinterpret_cast<const float4*>(X + size_t(t0 + t) * in_cols + xoff);
                acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) {
        if (Exact || t < cur_b) {
            const float s = warp_sum(acc[t]);
            if (lane == 0u) {
                float& yref = Y[size_t(t0 + t) * out_rows + row];
                yref = add_to_y ? (yref + scale * s) : (scale * s);
            }
        }
    }
}


__device__ __forceinline__ void d_gemm_wmma_q8_0_soa_impl(
    const int8_t* __restrict__ d_qs,
    const uint16_t* __restrict__ d_scales,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t out_rows, uint32_t in_cols,
    uint32_t B, bool add_to_y, float scale) {
    using namespace nvcuda::wmma;
    const uint32_t r0 = blockIdx.x * 64u;
    const uint32_t t0 = blockIdx.y * 64u;
    const uint32_t tid = threadIdx.x;   // 0..127
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wy = wid >> 1;
    const uint32_t wx = wid & 1u;

    alignas(16) __shared__ __half sX[64][40];
    alignas(16) __shared__ __half sW[64][40];
    __shared__ float sOut[4][16][16];

    fragment<accumulator, 16, 16, 16, float> c_frag[2][2];
    #pragma unroll
    for (int m = 0; m < 2; m++)
        #pragma unroll
        for (int n = 0; n < 2; n++)
            fill_fragment(c_frag[m][n], 0.0f);

    const uint32_t tx = tid >> 1;
    const uint32_t xk = (tid & 1u) * 16u;
    const uint32_t rx = tx;
    const uint32_t wk = xk;
    const uint32_t t_abs = t0 + tx;
    const uint32_t r_abs = r0 + rx;
    const uint32_t nb = in_cols >> 5;

    for (uint32_t k0 = 0; k0 < in_cols; k0 += 32u) {
        if (t_abs < B) {
            const float4* xp4 = reinterpret_cast<const float4*>(
                X + size_t(t_abs) * in_cols + k0 + xk);
            __half2* dst2 = reinterpret_cast<__half2*>(&sX[tx][xk]);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const float4 v = xp4[j];
                dst2[j * 2 + 0] = __floats2half2_rn(v.x, v.y);
                dst2[j * 2 + 1] = __floats2half2_rn(v.z, v.w);
            }
        } else {
            uint4* dst4 = reinterpret_cast<uint4*>(&sX[tx][xk]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
        }

        if (r_abs < out_rows) {
            const int4 wraw = *reinterpret_cast<const int4*>(
                d_qs + size_t(r_abs) * in_cols + k0 + wk);
            const float d = d_half_to_float(d_scales[size_t(r_abs) * nb + (k0 >> 5)]);
            const uint32_t wu[4] = {uint32_t(wraw.x), uint32_t(wraw.y),
                                    uint32_t(wraw.z), uint32_t(wraw.w)};
            __half2* dw2 = reinterpret_cast<__half2*>(&sW[rx][wk]);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint32_t u = wu[j];
                dw2[j * 2 + 0] = __floats2half2_rn(
                    d * float(int8_t(u & 0xFFu)),
                    d * float(int8_t((u >> 8) & 0xFFu)));
                dw2[j * 2 + 1] = __floats2half2_rn(
                    d * float(int8_t((u >> 16) & 0xFFu)),
                    d * float(int8_t((u >> 24) & 0xFFu)));
            }
        } else {
            uint4* dst4 = reinterpret_cast<uint4*>(&sW[rx][wk]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        fragment<matrix_a, 16, 16, 16, __half, row_major> a0, a1;
        fragment<matrix_b, 16, 16, 16, __half, col_major> b0, b1;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            load_matrix_sync(a0, &sX[wy * 32u +  0u][ks], 40);
            load_matrix_sync(a1, &sX[wy * 32u + 16u][ks], 40);
            load_matrix_sync(b0, &sW[wx * 32u +  0u][ks], 40);
            load_matrix_sync(b1, &sW[wx * 32u + 16u][ks], 40);
            mma_sync(c_frag[0][0], a0, b0, c_frag[0][0]);
            mma_sync(c_frag[0][1], a0, b1, c_frag[0][1]);
            mma_sync(c_frag[1][0], a1, b0, c_frag[1][0]);
            mma_sync(c_frag[1][1], a1, b1, c_frag[1][1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < 2; m++) {
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            store_matrix_sync(&sOut[wid][0][0], c_frag[m][n], 16, mem_row_major);
            __syncwarp();
            const uint32_t tm_base = t0 + wy * 32u + uint32_t(m) * 16u;
            const uint32_t rn_base = r0 + wx * 32u + uint32_t(n) * 16u;
            #pragma unroll
            for (uint32_t idx = lane; idx < 256u; idx += 32u) {
                const uint32_t lm = idx >> 4;
                const uint32_t ln = idx & 15u;
                const uint32_t t = tm_base + lm;
                const uint32_t r = rn_base + ln;
                if (t < B && r < out_rows) {
                    const float v = scale * sOut[wid][lm][ln];
                    float& yref = Y[size_t(t) * out_rows + r];
                    yref = add_to_y ? (yref + v) : v;
                }
            }
            __syncwarp();
        }
    }
}

__global__ void k_gemm_wmma_q8_0_soa(const int8_t* __restrict__ d_qs,
                                     const uint16_t* __restrict__ d_scales,
                                     const float* __restrict__ X,
                                     float* __restrict__ Y,
                                     uint32_t out_rows, uint32_t in_cols,
                                     uint32_t B, bool add_to_y, float scale) {
    d_gemm_wmma_q8_0_soa_impl(d_qs, d_scales, X, Y, out_rows, in_cols, B, add_to_y, scale);
}

// Ada/Ampere sm_80+ INT8 Tensor Core GEMM for dense Q8_0 SoA (64x64x32 tile, 4.5 KB SMEM).
// Zero weight dequantization; falls back to FP16 WMMA on __CUDA_ARCH__ < 800.
__global__ void k_gemm_int8_tc_q8_0_soa(const int8_t* __restrict__ d_qs,
                                        const uint16_t* __restrict__ d_scales,
                                        const float* __restrict__ X,
                                        float* __restrict__ Y,
                                        uint32_t out_rows, uint32_t in_cols,
                                        uint32_t B, bool add_to_y, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t r0 = blockIdx.x * 64u;
    const uint32_t t0 = blockIdx.y * 64u;
    const uint32_t tid = threadIdx.x;   // 0..127
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wy = wid >> 1;       // 0..1
    const uint32_t wx = wid & 1u;       // 0..1
    const uint32_t g = lane >> 2;       // 0..7
    const uint32_t t = lane & 3u;       // 0..3

    alignas(16) __shared__ int8_t sX[64][32];  // 2,048 B
    __shared__ float sX_sc[64];                //   256 B
    alignas(16) __shared__ int8_t sW[64][32];  // 2,048 B
    __shared__ float sW_sc[64];                //   256 B (total 4,608 B)

    float c[2][4][4];
    #pragma unroll
    for (int m = 0; m < 2; m++)
        #pragma unroll
        for (int n = 0; n < 4; n++)
            #pragma unroll
            for (int e = 0; e < 4; e++) c[m][n][e] = 0.0f;

    const uint32_t xm = tid >> 1;          // 0..63 (2 threads per row)
    const uint32_t xh = (tid & 1u) * 16u;  // 0 or 16
    const uint32_t t_abs = t0 + xm;
    const uint32_t r_abs = r0 + xm;
    const uint32_t nb = in_cols >> 5;

    for (uint32_t k0 = 0u; k0 < in_cols; k0 += 32u) {
        // Inline Q8 quantization of X[64, 32] (all lanes execute __shfl_xor_sync uniformly).
        float4 v4[4];
        float amax = 0.0f;
        if (t_abs < B) {
            const float4* xp4 = reinterpret_cast<const float4*>(
                X + size_t(t_abs) * in_cols + k0 + xh);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                v4[j] = xp4[j];
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4[j].x), fabsf(v4[j].y)),
                                         fmaxf(fabsf(v4[j].z), fabsf(v4[j].w))));
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        uint32_t* xdst = reinterpret_cast<uint32_t*>(&sX[xm][xh]);
        if (t_abs < B) {
            const float sc = amax * (1.0f / 127.0f);
            const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int q0 = max(-127, min(127, __float2int_rn(v4[j].x * inv_sc)));
                const int q1 = max(-127, min(127, __float2int_rn(v4[j].y * inv_sc)));
                const int q2 = max(-127, min(127, __float2int_rn(v4[j].z * inv_sc)));
                const int q3 = max(-127, min(127, __float2int_rn(v4[j].w * inv_sc)));
                xdst[j] = (uint32_t(q0) & 0xFFu) | ((uint32_t(q1) & 0xFFu) << 8) |
                          ((uint32_t(q2) & 0xFFu) << 16) | ((uint32_t(q3) & 0xFFu) << 24);
            }
            if (xh == 0u) sX_sc[xm] = sc;
        } else {
            *reinterpret_cast<int4*>(xdst) = make_int4(0, 0, 0, 0);
            if (xh == 0u) sX_sc[xm] = 0.0f;
        }

        // Zero-dequant direct copy of packed int8 weights from d_qs.
        if (r_abs < out_rows) {
            *reinterpret_cast<int4*>(&sW[xm][xh]) = *reinterpret_cast<const int4*>(
                d_qs + size_t(r_abs) * in_cols + k0 + xh);
            if (xh == 0u) sW_sc[xm] = d_half_to_float(d_scales[size_t(r_abs) * nb + (k0 >> 5)]);
        } else {
            *reinterpret_cast<int4*>(&sW[xm][xh]) = make_int4(0, 0, 0, 0);
            if (xh == 0u) sW_sc[xm] = 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int m = 0; m < 2; m++) {
            const uint32_t m_row = wy * 32u + uint32_t(m) * 16u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[m_row + g][t * 4u]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX[m_row + g + 8u][t * 4u]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[m_row + g][16u + t * 4u]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX[m_row + g + 8u][16u + t * 4u]);
            const float xs0 = sX_sc[m_row + g];
            const float xs1 = sX_sc[m_row + g + 8u];
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                const uint32_t n_row = wx * 32u + uint32_t(n) * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW[n_row + g][t * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW[n_row + g][16u + t * 4u]);
                int32_t d0, d1, d2, d3;
                d_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                const float ws0 = sW_sc[n_row + t * 2u + 0u];
                const float ws1 = sW_sc[n_row + t * 2u + 1u];
                c[m][n][0] = fmaf(float(d0), xs0 * ws0, c[m][n][0]);
                c[m][n][1] = fmaf(float(d1), xs0 * ws1, c[m][n][1]);
                c[m][n][2] = fmaf(float(d2), xs1 * ws0, c[m][n][2]);
                c[m][n][3] = fmaf(float(d3), xs1 * ws1, c[m][n][3]);
            }
        }
        __syncthreads();
    }

    // Zero-SMEM direct epilogue.
    #pragma unroll
    for (int m = 0; m < 2; m++) {
        const uint32_t tm0 = t0 + wy * 32u + uint32_t(m) * 16u + g;
        const uint32_t tm1 = tm0 + 8u;
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            const uint32_t rn0 = r0 + wx * 32u + uint32_t(n) * 8u + t * 2u;
            const uint32_t rn1 = rn0 + 1u;
            if (tm0 < B) {
                const size_t ybase = size_t(tm0) * out_rows;
                if (rn0 < out_rows) {
                    const float v = scale * c[m][n][0];
                    Y[ybase + rn0] = add_to_y ? (Y[ybase + rn0] + v) : v;
                }
                if (rn1 < out_rows) {
                    const float v = scale * c[m][n][1];
                    Y[ybase + rn1] = add_to_y ? (Y[ybase + rn1] + v) : v;
                }
            }
            if (tm1 < B) {
                const size_t ybase = size_t(tm1) * out_rows;
                if (rn0 < out_rows) {
                    const float v = scale * c[m][n][2];
                    Y[ybase + rn0] = add_to_y ? (Y[ybase + rn0] + v) : v;
                }
                if (rn1 < out_rows) {
                    const float v = scale * c[m][n][3];
                    Y[ybase + rn1] = add_to_y ? (Y[ybase + rn1] + v) : v;
                }
            }
        }
    }
#else
    d_gemm_wmma_q8_0_soa_impl(d_qs, d_scales, X, Y, out_rows, in_cols, B, add_to_y, scale);
#endif
}

void launch_gemm_q8_0_soa_preq(const int8_t* d_qs, const uint16_t* d_scales,
                               const void* d_X_q8_1, float* d_Y,
                               uint32_t out_rows, uint32_t in_cols, uint32_t B,
                               cudaStream_t stream, bool add_to_y, float scale) {
    if (B == 0u || out_rows == 0u || in_cols == 0u) return;
    F8_CHECK((in_cols & 31u) == 0u, "launch_gemm_q8_0_soa_preq: in_cols must be multiple of 32");
    const uint32_t gx = (out_rows + kWarpsPerBlock - 1u) / kWarpsPerBlock;
    const uint32_t tpb = kWarpsPerBlock * 32;
    const auto* xq = static_cast<const DBlockQ8_1*>(d_X_q8_1);
    if (B == 1u) {
        k_gemm_q8_0_soa_dp4a<1, true><<<dim3(gx, 1), tpb, 0, stream>>>(
            d_qs, d_scales, xq, d_Y, out_rows, in_cols, 1, add_to_y, scale);
    } else if (B == 2u) {
        k_gemm_q8_0_soa_dp4a<2, true><<<dim3(gx, 1), tpb, 0, stream>>>(
            d_qs, d_scales, xq, d_Y, out_rows, in_cols, 2, add_to_y, scale);
    } else if (B == 3u) {
        k_gemm_q8_0_soa_dp4a<3, true><<<dim3(gx, 1), tpb, 0, stream>>>(
            d_qs, d_scales, xq, d_Y, out_rows, in_cols, 3, add_to_y, scale);
    } else if (B == 4u) {
        k_gemm_q8_0_soa_dp4a<4, true><<<dim3(gx, 1), tpb, 0, stream>>>(
            d_qs, d_scales, xq, d_Y, out_rows, in_cols, 4, add_to_y, scale);
    } else if (B == 8u) {
        k_gemm_q8_0_soa_dp4a<8, true><<<dim3(gx, 1), tpb, 0, stream>>>(
            d_qs, d_scales, xq, d_Y, out_rows, in_cols, 8, add_to_y, scale);
    } else if (B < 8u) {
        k_gemm_q8_0_soa_dp4a<8, false><<<dim3(gx, 1), tpb, 0, stream>>>(
            d_qs, d_scales, xq, d_Y, out_rows, in_cols, B, add_to_y, scale);
    } else {
        k_gemm_q8_0_soa_dp4a<4, false><<<dim3(gx, (B + 3u) / 4u), tpb, 0, stream>>>(
            d_qs, d_scales, xq, d_Y, out_rows, in_cols, B, add_to_y, scale);
    }
}

void launch_gemm_q8_0_soa(const int8_t* d_qs, const uint16_t* d_scales,
                          const float* d_X, float* d_Y,
                          uint32_t out_rows, uint32_t in_cols, uint32_t B,
                          cudaStream_t stream, bool add_to_y, float scale) {
    if (B == 0u || out_rows == 0u || in_cols == 0u) return;
    F8_CHECK((in_cols & 31u) == 0u, "launch_gemm_q8_0_soa: in_cols must be multiple of 32");
    if (B >= 16u) {
        dim3 wgrid((out_rows + 63u) / 64u, (B + 63u) / 64u);
        k_gemm_int8_tc_q8_0_soa<<<wgrid, 128, 0, stream>>>(
            d_qs, d_scales, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
        return;
    }
    if (in_cols <= 8192u) {
        ensure_internal_scratch();
        if (B <= 8u) {
            launch_quantize_q8_1(d_X, g_x_q8_1, in_cols, B, stream);
            launch_gemm_q8_0_soa_preq(d_qs, d_scales, g_x_q8_1, d_Y,
                                      out_rows, in_cols, B, stream, add_to_y, scale);
        } else {
            for (uint32_t t0 = 0; t0 < B; t0 += 8u) {
                const uint32_t chunk = (B - t0 < 8u) ? (B - t0) : 8u;
                launch_quantize_q8_1(d_X + size_t(t0) * in_cols, g_x_q8_1, in_cols, chunk, stream);
                launch_gemm_q8_0_soa_preq(d_qs, d_scales, g_x_q8_1, d_Y + size_t(t0) * out_rows,
                                          out_rows, in_cols, chunk, stream, add_to_y, scale);
            }
        }
        return;
    }
    const uint32_t gx = (out_rows + kWarpsPerBlock - 1u) / kWarpsPerBlock;
    const uint32_t tpb = kWarpsPerBlock * 32;
    k_gemm_q8_0_soa_fp32<4, false><<<dim3(gx, (B + 3u) / 4u), tpb, 0, stream>>>(
        d_qs, d_scales, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
}

// Fast Q8_1 + __dp4a Q4_K GEMV/GEMM (B in 1..4, in_cols % 256 == 0)
template <uint32_t TB, bool Exact = false>
__global__ void k_gemm_q4_k_dp4a(const DBlockQ4_K* __restrict__ W,
                                 const DBlockQ8_1* __restrict__ x_q8_1,
                                 float* __restrict__ Y,
                                 uint32_t out_rows, uint32_t in_cols,
                                 uint32_t B, bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t t0 = blockIdx.y * TB;
    const uint32_t cur_b = Exact ? TB : min(TB, B - t0);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = in_cols >> 8;
    const uint32_t x_nb = in_cols >> 5;
    const DBlockQ4_K* wr = W + size_t(row) * nb;
    const uint32_t g = lane >> 3;   // 0..3 (4 groups of 64 elems in parallel!)
    const uint32_t j = lane & 7u;   // 0..7 (4 bytes = 4 nibbles low + 4 nibbles high)

    float acc[TB];
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) acc[t] = 0.0f;

    for (uint32_t b = 0; b < nb; b++) {
        uint32_t hx = 0u, hy = 0u, hz = 0u, hw = 0u;
        if (lane == 0u) {
            const uint4 hdr = *reinterpret_cast<const uint4*>(&wr[b]);
            hx = hdr.x; hy = hdr.y; hz = hdr.z; hw = hdr.w;
        }
        hx = __shfl_sync(0xFFFFFFFFu, hx, 0);
        hy = __shfl_sync(0xFFFFFFFFu, hy, 0);
        hz = __shfl_sync(0xFFFFFFFFu, hz, 0);
        hw = __shfl_sync(0xFFFFFFFFu, hw, 0);
        const float d = d_half_to_float(uint16_t(hx & 0xFFFFu));
        const float mn = d_half_to_float(uint16_t(hx >> 16));
        uint32_t s1, m1, s2, m2;
        if (g < 2u) {
            const uint32_t sh1 = (g * 2u) * 8u;
            const uint32_t sh2 = sh1 + 8u;
            s1 = (hy >> sh1) & 63u; m1 = (hz >> sh1) & 63u;
            s2 = (hy >> sh2) & 63u; m2 = (hz >> sh2) & 63u;
        } else {
            const uint32_t sh1 = (g * 2u - 4u) * 8u;
            const uint32_t sh2 = sh1 + 8u;
            const uint32_t a1 = (hw >> sh1) & 0xFFu, b1 = (hy >> sh1) & 0xFFu, c1 = (hz >> sh1) & 0xFFu;
            const uint32_t a2 = (hw >> sh2) & 0xFFu, b2 = (hy >> sh2) & 0xFFu, c2 = (hz >> sh2) & 0xFFu;
            s1 = (a1 & 0xFu) | ((b1 >> 6) << 4); m1 = (a1 >> 4) | ((c1 >> 6) << 4);
            s2 = (a2 & 0xFu) | ((b2 >> 6) << 4); m2 = (a2 >> 4) | ((c2 >> 6) << 4);
        }
        const float ds1 = d * float(s1);
        const float dm1 = mn * float(m1);
        const float ds2 = d * float(s2);
        const float dm2 = mn * float(m2);
        // DBlockQ4_K is 144 bytes (16B aligned), qs is at offset 16 -> uint32_t load is 4B aligned!
        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(wr[b].qs + g * 32u + j * 4u);
        const int32_t wl = int32_t(q4 & 0x0F0F0F0Fu);
        const int32_t wh = int32_t((q4 >> 4) & 0x0F0F0F0Fu);
        const uint32_t x_blk = b * 8u + g * 2u;
        #pragma unroll
        for (uint32_t t = 0; t < TB; t++) {
            if (Exact || t < cur_b) {
                const DBlockQ8_1* x_lo = x_q8_1 + size_t(t0 + t) * x_nb + x_blk;
                const DBlockQ8_1* x_hi = x_lo + 1;
                const int32_t il = __dp4a(wl, x_lo->qs[j], 0);
                const int32_t ih = __dp4a(wh, x_hi->qs[j], 0);
                acc[t] = fmaf(ds1 * x_lo->d, float(il),
                         fmaf(ds2 * x_hi->d, float(ih), acc[t]));
                if (j == 0u) {
                    acc[t] = fmaf(-dm1, x_lo->s, fmaf(-dm2, x_hi->s, acc[t]));
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) {
        if (Exact || t < cur_b) {
            const float s = warp_sum(acc[t]);
            if (lane == 0u) {
                float& yref = Y[size_t(t0 + t) * out_rows + row];
                yref = add_to_y ? (yref + scale * s) : (scale * s);
            }
        }
    }
}

// Fast Q8_1 + __dp4a Q5_K GEMV/GEMM (B in 1..4, in_cols % 256 == 0)
template <uint32_t TB, bool Exact = false>
__global__ void k_gemm_q5_k_dp4a(const DBlockQ5_K* __restrict__ W,
                                 const DBlockQ8_1* __restrict__ x_q8_1,
                                 float* __restrict__ Y,
                                 uint32_t out_rows, uint32_t in_cols,
                                 uint32_t B, bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t t0 = blockIdx.y * TB;
    const uint32_t cur_b = Exact ? TB : min(TB, B - t0);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = in_cols >> 8;
    const uint32_t x_nb = in_cols >> 5;
    const DBlockQ5_K* wr = W + size_t(row) * nb;
    const uint32_t g = lane >> 3;   // 0..3 (4 groups of 64 elems in parallel)
    const uint32_t j = lane & 7u;   // 0..7 (4 bytes = 4 low nibbles + 4 high nibbles)
    const uint32_t ib1 = g * 2u;
    const uint32_t ib2 = ib1 + 1u;

    float acc[TB];
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) acc[t] = 0.0f;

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
        // DBlockQ5_K is 176 bytes (16B aligned): qh@16 and qs@48 are 16B aligned -> 4B uint32_t loads.
        const uint32_t qh4 = *reinterpret_cast<const uint32_t*>(wr[b].qh + j * 4u);
        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(wr[b].qs + g * 32u + j * 4u);
        const uint32_t hl = ((qh4 >> ib1) & 0x01010101u) << 4;
        const uint32_t hh = ((qh4 >> ib2) & 0x01010101u) << 4;
        const int32_t wl = int32_t((q4 & 0x0F0F0F0Fu) | hl);
        const int32_t wh = int32_t(((q4 >> 4) & 0x0F0F0F0Fu) | hh);
        const uint32_t x_blk = b * 8u + ib1;
        #pragma unroll
        for (uint32_t t = 0; t < TB; t++) {
            if (Exact || t < cur_b) {
                const DBlockQ8_1* x_lo = x_q8_1 + size_t(t0 + t) * x_nb + x_blk;
                const DBlockQ8_1* x_hi = x_lo + 1;
                const int32_t il = __dp4a(wl, x_lo->qs[j], 0);
                const int32_t ih = __dp4a(wh, x_hi->qs[j], 0);
                acc[t] = fmaf(ds1 * x_lo->d, float(il),
                         fmaf(ds2 * x_hi->d, float(ih), acc[t]));
                if (j == 0u) {
                    acc[t] = fmaf(-dm1, x_lo->s, fmaf(-dm2, x_hi->s, acc[t]));
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) {
        if (Exact || t < cur_b) {
            const float s = warp_sum(acc[t]);
            if (lane == 0u) {
                float& yref = Y[size_t(t0 + t) * out_rows + row];
                yref = add_to_y ? (yref + scale * s) : (scale * s);
            }
        }
    }
}

// Fast Q8_1 + __dp4a Q6_K GEMM (B in 2..4, in_cols % 256 == 0)
template <uint32_t TB, bool Exact = false>
__global__ void k_gemm_q6_k_dp4a(const DBlockQ6_K* __restrict__ W,
                                 const DBlockQ8_1* __restrict__ x_q8_1,
                                 float* __restrict__ Y,
                                 uint32_t out_rows, uint32_t in_cols,
                                 uint32_t B, bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t t0 = blockIdx.y * TB;
    const uint32_t cur_b = Exact ? TB : min(TB, B - t0);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = in_cols >> 8;
    const uint32_t x_nb = in_cols >> 5;
    const DBlockQ6_K* wr = W + size_t(row) * nb;
    const uint32_t blk_in_half = lane >> 3;  // 0..3 -> +0, +32, +64, +96
    const uint32_t sub = lane & 7u;          // 0..7 -> 4 consecutive elems
    const uint32_t l0 = sub * 4u;
    const uint32_t ql_off = ((blk_in_half & 1u) << 5) + l0;
    const bool hi_nib = (blk_in_half >= 2u);
    const uint32_t qh_sh = blk_in_half * 2u;
    const uint32_t sc_idx = blk_in_half * 2u + (sub >> 2);

    float acc[TB];
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) acc[t] = 0.0f;

    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            const uint8_t* ql = wr[b].ql + n * 64 + ql_off;
            const uint8_t* qh = wr[b].qh + n * 32 + l0;
            const float dsc = d * float(wr[b].scales[n * 8 + sc_idx]);
            uint32_t wpack = 0u;
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                const uint8_t qlv = ql[e];
                const uint8_t qhv = qh[e];
                const int qv = int((hi_nib ? (qlv >> 4) : (qlv & 0xFu)) |
                                   (((qhv >> qh_sh) & 3u) << 4)) - 32;
                wpack |= (uint32_t(int8_t(qv)) & 0xFFu) << (e * 8);
            }
            const int32_t wi = int32_t(wpack);
            const uint32_t x_blk = b * 8u + uint32_t(n) * 4u + blk_in_half;
            #pragma unroll
            for (uint32_t t = 0; t < TB; t++) {
                if (Exact || t < cur_b) {
                    const DBlockQ8_1* xb = x_q8_1 + size_t(t0 + t) * x_nb + x_blk;
                    const int32_t idot = __dp4a(wi, xb->qs[sub], 0);
                    acc[t] = fmaf(dsc * xb->d, float(idot), acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) {
        if (Exact || t < cur_b) {
            const float s = warp_sum(acc[t]);
            if (lane == 0u) {
                float& yref = Y[size_t(t0 + t) * out_rows + row];
                yref = add_to_y ? (yref + scale * s) : (scale * s);
            }
        }
    }
}

// ---- Planar 16B-Aligned SoA Q6_K Repack & Shared-Mem Q8_1 __dp4a GEMV/GEMM --

__global__ void k_repack_q6_k_soa_chunk(const DBlockQ6_K* __restrict__ src_all,
                                        uint8_t* __restrict__ ql_dst,
                                        uint8_t* __restrict__ qh_dst,
                                        int8_t* __restrict__ sc_dst,
                                        uint16_t* __restrict__ d_dst,
                                        uint32_t row_offset, uint32_t nb,
                                        size_t total_blks) {
    const size_t idx = size_t(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
    if (idx >= total_blks) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r_local = uint32_t(idx / nb);
    const uint32_t b = uint32_t(idx % nb);
    const size_t dst_blk = size_t(row_offset + r_local) * nb + b;
    const DBlockQ6_K* src = src_all + idx;

    uint8_t* ql_out = ql_dst + dst_blk * 128u;
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; e++) {
        ql_out[lane + e * 32u] = src->ql[lane + e * 32u];
    }
    uint8_t* qh_out = qh_dst + dst_blk * 64u;
    qh_out[lane] = src->qh[lane];
    qh_out[lane + 32u] = src->qh[lane + 32u];
    if (lane < 16u) sc_dst[dst_blk * 16u + lane] = src->scales[lane];
    if (lane == 0u) d_dst[dst_blk] = src->d;
}

void launch_repack_q6_k_soa_chunk(const void* d_q6_k_src,
                                  uint8_t* d_ql_dst, uint8_t* d_qh_dst,
                                  int8_t* d_sc_dst, uint16_t* d_d_dst,
                                  uint32_t row_offset, uint32_t chunk_rows,
                                  uint32_t in_cols, cudaStream_t stream) {
    if (chunk_rows == 0u || in_cols == 0u) return;
    F8_CHECK((in_cols & 255u) == 0u, "launch_repack_q6_k_soa_chunk: in_cols must be multiple of 256");
    const uint32_t nb = in_cols >> 8;
    const size_t total_blks = size_t(chunk_rows) * nb;
    const uint32_t grid = uint32_t((total_blks + kWarpsPerBlock - 1u) / kWarpsPerBlock);
    k_repack_q6_k_soa_chunk<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        static_cast<const DBlockQ6_K*>(d_q6_k_src),
        d_ql_dst, d_qh_dst, d_sc_dst, d_d_dst,
        row_offset, nb, total_blks);
}

// 8 warps/block (256 threads = 8 rows/CTA) halves sh_x L2 reload traffic on 248320-row lm_head.
static constexpr uint32_t kQ6SoaWarps = 8u;

template <uint32_t TB, bool UseSmem, bool Exact = true>
__global__ void k_gemm_q6_k_soa_dp4a(const uint8_t* __restrict__ d_ql,
                                     const uint8_t* __restrict__ d_qh,
                                     const int8_t* __restrict__ d_sc,
                                     const uint16_t* __restrict__ d_d,
                                     const DBlockQ8_1* __restrict__ x_q8_1,
                                     float* __restrict__ Y,
                                     uint32_t out_rows, uint32_t in_cols,
                                     uint32_t B, bool add_to_y, float scale) {
    static constexpr uint32_t kMaxSmemBlks = (TB <= 4u) ? 256u : 512u;
    __shared__ int32_t sh_xqs[UseSmem ? (kMaxSmemBlks * 8u) : 1u];
    __shared__ float   sh_xd[UseSmem ? kMaxSmemBlks : 1u];

    const uint32_t tid = threadIdx.x;
    const uint32_t x_nb = in_cols >> 5;
    const uint32_t cur_b = Exact ? TB : B;
    if constexpr (UseSmem) {
        const uint32_t total_words = cur_b * x_nb * 8u;
        for (uint32_t i = tid; i < total_words; i += blockDim.x) {
            const uint32_t bi = i >> 3;
            const uint32_t wi = i & 7u;
            sh_xqs[i] = x_q8_1[bi].qs[wi];
            if (wi == 0u) sh_xd[bi] = x_q8_1[bi].d;
        }
        __syncthreads();
    }

    const uint32_t row = blockIdx.x * kQ6SoaWarps + (tid >> 5);
    if (row >= out_rows) return;
    const uint32_t lane = tid & 31u;
    const uint32_t nb = in_cols >> 8;
    const uint32_t blk_in_half = lane >> 3;   // 0..3 -> +0, +32, +64, +96
    const uint32_t sub = lane & 7u;           // 0..7 -> 4 contiguous elems
    const uint32_t l0 = sub * 4u;
    const uint32_t ql_sub_off = ((blk_in_half & 1u) << 5) + l0;
    const bool hi_nib = (blk_in_half >= 2u);
    const uint32_t qh_sh = blk_in_half * 2u;
    const uint32_t sc_idx = blk_in_half * 2u + (sub >> 2);

    const uint8_t* ql_row = d_ql + size_t(row) * (nb * 128u);
    const uint8_t* qh_row = d_qh + size_t(row) * (nb * 64u);
    const int8_t*  sc_row = d_sc + size_t(row) * (nb * 16u);
    const uint16_t* d_row = d_d  + size_t(row) * nb;

    float acc[TB];
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) acc[t] = 0.0f;

    for (uint32_t b = 0u; b < nb; b++) {
        const float d = d_half_to_float(__ldg(&d_row[b]));
        const uint8_t* ql_b = ql_row + b * 128u + ql_sub_off;
        const uint8_t* qh_b = qh_row + b * 64u + l0;
        const int8_t*  sc_b = sc_row + b * 16u + sc_idx;
        #pragma unroll
        for (uint32_t n = 0u; n < 2u; n++) {
            const uint32_t ql4 = __ldg(reinterpret_cast<const uint32_t*>(ql_b + n * 64u));
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(qh_b + n * 32u));
            const float dsc = d * float(__ldg(&sc_b[n * 8u]));
            // Branch-free, borrow-free SWAR unpack of 4 signed 6-bit weights in [-32..31]
            const uint32_t lo4 = (hi_nib ? (ql4 >> 4) : ql4) & 0x0F0F0F0Fu;
            const uint32_t hi4 = ((qh4 >> qh_sh) & 0x03030303u) << 4;
            const uint32_t v4  = lo4 | hi4;
            const uint32_t neg = (~v4) & 0x20202020u;
            const uint32_t sgn = (neg << 2) | (neg << 1) | neg;
            const int32_t  wi  = int32_t((v4 & 0x1F1F1F1Fu) | sgn);

            const uint32_t x_blk = b * 8u + n * 4u + blk_in_half;
            const uint32_t x_lane_base = (b * 8u + n * 4u) * 8u + lane;
            #pragma unroll
            for (uint32_t t = 0u; t < TB; t++) {
                if (Exact || t < cur_b) {
                    int32_t xq;
                    float xd;
                    if constexpr (UseSmem) {
                        xq = sh_xqs[t * x_nb * 8u + x_lane_base];
                        xd = sh_xd[t * x_nb + x_blk];
                    } else {
                        const DBlockQ8_1* xb = x_q8_1 + size_t(t) * x_nb + x_blk;
                        xq = xb->qs[sub];
                        xd = xb->d;
                    }
                    const int32_t idot = __dp4a(wi, xq, 0);
                    acc[t] = fmaf(dsc * xd, float(idot), acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < TB; t++) {
        if (Exact || t < cur_b) {
            const float s = warp_sum(acc[t]);
            if (lane == 0u) {
                float& yref = Y[size_t(t) * out_rows + row];
                yref = add_to_y ? (yref + scale * s) : (scale * s);
            }
        }
    }
}

template <uint32_t TB, bool Exact = false>
__global__ void k_gemm_q6_k_soa_fp32(const uint8_t* __restrict__ d_ql,
                                     const uint8_t* __restrict__ d_qh,
                                     const int8_t* __restrict__ d_sc,
                                     const uint16_t* __restrict__ d_d,
                                     const float* __restrict__ X,
                                     float* __restrict__ Y,
                                     uint32_t out_rows, uint32_t in_cols,
                                     uint32_t B, bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t t0 = blockIdx.y * TB;
    const uint32_t cur_b = Exact ? TB : min(TB, B - t0);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = in_cols >> 8;
    const int is = int(lane >> 4);
    const uint8_t* ql_row = d_ql + size_t(row) * (nb * 128u);
    const uint8_t* qh_row = d_qh + size_t(row) * (nb * 64u);
    const int8_t*  sc_row = d_sc + size_t(row) * (nb * 16u);
    const uint16_t* d_row = d_d  + size_t(row) * nb;

    float acc[TB];
    #pragma unroll
    for (uint32_t t = 0u; t < TB; t++) acc[t] = 0.0f;

    for (uint32_t b = 0u; b < nb; b++) {
        const float d = d_half_to_float(d_row[b]);
        float bsum[TB];
        #pragma unroll
        for (uint32_t t = 0u; t < TB; t++) bsum[t] = 0.0f;
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            const uint8_t* ql = ql_row + b * 128u + n * 64u;
            const uint8_t* qh = qh_row + b * 64u + n * 32u;
            const int8_t*  sc = sc_row + b * 16u + n * 8u;
            const uint8_t h = qh[lane];
            const uint8_t l0 = ql[lane];
            const uint8_t l1 = ql[lane + 32u];
            const float w1 = float(sc[is + 0] * (int((l0 & 0xFu) | (((h >> 0) & 3u) << 4)) - 32));
            const float w2 = float(sc[is + 2] * (int((l1 & 0xFu) | (((h >> 2) & 3u) << 4)) - 32));
            const float w3 = float(sc[is + 4] * (int((l0 >> 4)   | (((h >> 4) & 3u) << 4)) - 32));
            const float w4 = float(sc[is + 6] * (int((l1 >> 4)   | (((h >> 6) & 3u) << 4)) - 32));
            const uint32_t base = b * 256u + uint32_t(n) * 128u + lane;
            #pragma unroll
            for (uint32_t t = 0u; t < TB; t++) {
                if (Exact || t < cur_b) {
                    const float* xt = X + size_t(t0 + t) * in_cols + base;
                    bsum[t] = fmaf(w1, xt[0], fmaf(w2, xt[32], fmaf(w3, xt[64], fmaf(w4, xt[96], bsum[t]))));
                }
            }
        }
        #pragma unroll
        for (uint32_t t = 0u; t < TB; t++) {
            if (Exact || t < cur_b) acc[t] = fmaf(d, bsum[t], acc[t]);
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < TB; t++) {
        if (Exact || t < cur_b) {
            const float s = warp_sum(acc[t]);
            if (lane == 0u) {
                float& yref = Y[size_t(t0 + t) * out_rows + row];
                yref = add_to_y ? (yref + scale * s) : (scale * s);
            }
        }
    }
}

void launch_gemm_q6_k_soa(const uint8_t* d_ql, const uint8_t* d_qh,
                          const int8_t* d_sc, const uint16_t* d_d,
                          const float* d_X, float* d_Y,
                          uint32_t out_rows, uint32_t in_cols, uint32_t B,
                          cudaStream_t stream, bool add_to_y, float scale) {
    if (B == 0u || out_rows == 0u || in_cols == 0u) return;
    F8_CHECK((in_cols & 255u) == 0u, "launch_gemm_q6_k_soa: in_cols must be multiple of 256");
    if (in_cols <= 8192u) {
        ensure_internal_scratch();
        const uint32_t x_nb = in_cols >> 5;
        const uint32_t grid = (out_rows + kQ6SoaWarps - 1u) / kQ6SoaWarps;
        const uint32_t tpb = kQ6SoaWarps * 32u;
        for (uint32_t t0 = 0u; t0 < B; t0 += 8u) {
            const uint32_t chunk = (B - t0 < 8u) ? (B - t0) : 8u;
            launch_quantize_q8_1(d_X + size_t(t0) * in_cols, g_x_q8_1, in_cols, chunk, stream);
            float* Y_dst = d_Y + size_t(t0) * out_rows;
            const bool use_smem4 = (chunk * x_nb <= 256u);
            const bool use_smem8 = (chunk * x_nb <= 512u);
            if (chunk == 1u) {
                if (use_smem4)
                    k_gemm_q6_k_soa_dp4a<1, true, true><<<grid, tpb, 0, stream>>>(d_ql, d_qh, d_sc, d_d, g_x_q8_1, Y_dst, out_rows, in_cols, 1u, add_to_y, scale);
                else
                    k_gemm_q6_k_soa_dp4a<1, false, true><<<grid, tpb, 0, stream>>>(d_ql, d_qh, d_sc, d_d, g_x_q8_1, Y_dst, out_rows, in_cols, 1u, add_to_y, scale);
            } else if (chunk == 2u) {
                if (use_smem4)
                    k_gemm_q6_k_soa_dp4a<2, true, true><<<grid, tpb, 0, stream>>>(d_ql, d_qh, d_sc, d_d, g_x_q8_1, Y_dst, out_rows, in_cols, 2u, add_to_y, scale);
                else
                    k_gemm_q6_k_soa_dp4a<2, false, true><<<grid, tpb, 0, stream>>>(d_ql, d_qh, d_sc, d_d, g_x_q8_1, Y_dst, out_rows, in_cols, 2u, add_to_y, scale);
            } else if (chunk == 3u) {
                if (use_smem4)
                    k_gemm_q6_k_soa_dp4a<3, true, true><<<grid, tpb, 0, stream>>>(d_ql, d_qh, d_sc, d_d, g_x_q8_1, Y_dst, out_rows, in_cols, 3u, add_to_y, scale);
                else
                    k_gemm_q6_k_soa_dp4a<3, false, true><<<grid, tpb, 0, stream>>>(d_ql, d_qh, d_sc, d_d, g_x_q8_1, Y_dst, out_rows, in_cols, 3u, add_to_y, scale);
            } else if (chunk == 4u) {
                if (use_smem4)
                    k_gemm_q6_k_soa_dp4a<4, true, true><<<grid, tpb, 0, stream>>>(d_ql, d_qh, d_sc, d_d, g_x_q8_1, Y_dst, out_rows, in_cols, 4u, add_to_y, scale);
                else
                    k_gemm_q6_k_soa_dp4a<4, false, true><<<grid, tpb, 0, stream>>>(d_ql, d_qh, d_sc, d_d, g_x_q8_1, Y_dst, out_rows, in_cols, 4u, add_to_y, scale);
            } else if (chunk == 8u) {
                if (use_smem8)
                    k_gemm_q6_k_soa_dp4a<8, true, true><<<grid, tpb, 0, stream>>>(d_ql, d_qh, d_sc, d_d, g_x_q8_1, Y_dst, out_rows, in_cols, 8u, add_to_y, scale);
                else
                    k_gemm_q6_k_soa_dp4a<8, false, true><<<grid, tpb, 0, stream>>>(d_ql, d_qh, d_sc, d_d, g_x_q8_1, Y_dst, out_rows, in_cols, 8u, add_to_y, scale);
            } else {
                if (use_smem8)
                    k_gemm_q6_k_soa_dp4a<8, true, false><<<grid, tpb, 0, stream>>>(d_ql, d_qh, d_sc, d_d, g_x_q8_1, Y_dst, out_rows, in_cols, chunk, add_to_y, scale);
                else
                    k_gemm_q6_k_soa_dp4a<8, false, false><<<grid, tpb, 0, stream>>>(d_ql, d_qh, d_sc, d_d, g_x_q8_1, Y_dst, out_rows, in_cols, chunk, add_to_y, scale);
            }
        }
        return;
    }
    const uint32_t gx = (out_rows + kWarpsPerBlock - 1u) / kWarpsPerBlock;
    k_gemm_q6_k_soa_fp32<4, false><<<dim3(gx, (B + 3u) / 4u), kWarpsPerBlock * 32u, 0, stream>>>(
        d_ql, d_qh, d_sc, d_d, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
}

// FR-Spec draft LM head (B=1): contiguous prefix [0..n_prefix) + dynamic extra tail rows.
// Static grid = ceil((n_prefix + max_extra) / 8) ensures 100% CUDA-Graph capture safety.
template <uint32_t MaxXNb>
__global__ void k_gemm_q6_k_soa_shortlist_dp4a(
    const uint8_t* __restrict__ d_ql,
    const uint8_t* __restrict__ d_qh,
    const int8_t* __restrict__ d_sc,
    const uint16_t* __restrict__ d_d,
    const DBlockQ8_1* __restrict__ x_q8_1,
    float* __restrict__ Y,
    uint32_t n_prefix,
    const uint32_t* __restrict__ d_extra_ids,
    const uint32_t* __restrict__ d_n_extra,
    uint32_t max_extra,
    uint32_t in_cols) {
    __shared__ int32_t sh_xqs[(MaxXNb > 0u) ? (MaxXNb * 8u) : 1u];
    __shared__ float   sh_xd[(MaxXNb > 0u) ? MaxXNb : 1u];

    const uint32_t tid = threadIdx.x;
    const uint32_t x_nb = in_cols >> 5;
    if constexpr (MaxXNb > 0u) {
        const uint32_t total_words = x_nb * 8u;
        for (uint32_t i = tid; i < total_words; i += blockDim.x) {
            const uint32_t bi = i >> 3;
            const uint32_t wi = i & 7u;
            sh_xqs[i] = x_q8_1[bi].qs[wi];
            if (wi == 0u) sh_xd[bi] = x_q8_1[bi].d;
        }
        __syncthreads();
    }

    const uint32_t n_extra = (d_n_extra && d_extra_ids) ? min(*d_n_extra, max_extra) : 0u;
    const uint32_t total_rows = n_prefix + n_extra;
    const uint32_t slot = blockIdx.x * kQ6SoaWarps + (tid >> 5);
    if (slot >= total_rows) return;
    const uint32_t row = (slot < n_prefix) ? slot : __ldg(&d_extra_ids[slot - n_prefix]);

    const uint32_t lane = tid & 31u;
    const uint32_t nb = in_cols >> 8;
    const uint32_t blk_in_half = lane >> 3;
    const uint32_t sub = lane & 7u;
    const uint32_t l0 = sub * 4u;
    const uint32_t ql_sub_off = ((blk_in_half & 1u) << 5) + l0;
    const bool hi_nib = (blk_in_half >= 2u);
    const uint32_t qh_sh = blk_in_half * 2u;
    const uint32_t sc_idx = blk_in_half * 2u + (sub >> 2);

    const uint8_t* ql_row = d_ql + size_t(row) * (nb * 128u);
    const uint8_t* qh_row = d_qh + size_t(row) * (nb * 64u);
    const int8_t*  sc_row = d_sc + size_t(row) * (nb * 16u);
    const uint16_t* d_row = d_d  + size_t(row) * nb;

    float acc = 0.0f;
    for (uint32_t b = 0u; b < nb; b++) {
        const float d = d_half_to_float(__ldg(&d_row[b]));
        const uint8_t* ql_b = ql_row + b * 128u + ql_sub_off;
        const uint8_t* qh_b = qh_row + b * 64u + l0;
        const int8_t*  sc_b = sc_row + b * 16u + sc_idx;
        #pragma unroll
        for (uint32_t n = 0u; n < 2u; n++) {
            const uint32_t ql4 = __ldg(reinterpret_cast<const uint32_t*>(ql_b + n * 64u));
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(qh_b + n * 32u));
            const float dsc = d * float(__ldg(&sc_b[n * 8u]));
            const uint32_t lo4 = (hi_nib ? (ql4 >> 4) : ql4) & 0x0F0F0F0Fu;
            const uint32_t hi4 = ((qh4 >> qh_sh) & 0x03030303u) << 4;
            const uint32_t v4  = lo4 | hi4;
            const uint32_t neg = (~v4) & 0x20202020u;
            const uint32_t sgn = (neg << 2) | (neg << 1) | neg;
            const int32_t  wi  = int32_t((v4 & 0x1F1F1F1Fu) | sgn);

            const uint32_t x_blk = b * 8u + n * 4u + blk_in_half;
            const uint32_t x_lane_base = (b * 8u + n * 4u) * 8u + lane;
            int32_t xq;
            float xd;
            if constexpr (MaxXNb > 0u) {
                xq = sh_xqs[x_lane_base];
                xd = sh_xd[x_blk];
            } else {
                const DBlockQ8_1* xb = x_q8_1 + x_blk;
                xq = xb->qs[sub];
                xd = xb->d;
            }
            const int32_t idot = __dp4a(wi, xq, 0);
            acc = fmaf(dsc * xd, float(idot), acc);
        }
    }
    const float s = warp_sum(acc);
    if (lane == 0u) Y[slot] = s;
}

__global__ void k_gemm_q6_k_soa_shortlist_fp32(
    const uint8_t* __restrict__ d_ql,
    const uint8_t* __restrict__ d_qh,
    const int8_t* __restrict__ d_sc,
    const uint16_t* __restrict__ d_d,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_prefix,
    const uint32_t* __restrict__ d_extra_ids,
    const uint32_t* __restrict__ d_n_extra,
    uint32_t max_extra,
    uint32_t in_cols) {
    const uint32_t n_extra = (d_n_extra && d_extra_ids) ? min(*d_n_extra, max_extra) : 0u;
    const uint32_t total_rows = n_prefix + n_extra;
    const uint32_t slot = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (slot >= total_rows) return;
    const uint32_t row = (slot < n_prefix) ? slot : __ldg(&d_extra_ids[slot - n_prefix]);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = in_cols >> 8;
    const int is = int(lane >> 4);
    const uint8_t* ql_row = d_ql + size_t(row) * (nb * 128u);
    const uint8_t* qh_row = d_qh + size_t(row) * (nb * 64u);
    const int8_t*  sc_row = d_sc + size_t(row) * (nb * 16u);
    const uint16_t* d_row = d_d  + size_t(row) * nb;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < nb; b++) {
        const float d = d_half_to_float(d_row[b]);
        float bsum = 0.0f;
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            const uint8_t* ql = ql_row + b * 128u + n * 64u;
            const uint8_t* qh = qh_row + b * 64u + n * 32u;
            const int8_t*  sc = sc_row + b * 16u + n * 8u;
            const uint8_t h = qh[lane];
            const uint8_t l0 = ql[lane];
            const uint8_t l1 = ql[lane + 32u];
            const float w1 = float(sc[is + 0] * (int((l0 & 0xFu) | (((h >> 0) & 3u) << 4)) - 32));
            const float w2 = float(sc[is + 2] * (int((l1 & 0xFu) | (((h >> 2) & 3u) << 4)) - 32));
            const float w3 = float(sc[is + 4] * (int((l0 >> 4)   | (((h >> 4) & 3u) << 4)) - 32));
            const float w4 = float(sc[is + 6] * (int((l1 >> 4)   | (((h >> 6) & 3u) << 4)) - 32));
            const float* xt = X + b * 256u + uint32_t(n) * 128u + lane;
            bsum = fmaf(w1, xt[0], fmaf(w2, xt[32], fmaf(w3, xt[64], fmaf(w4, xt[96], bsum))));
        }
        acc = fmaf(d, bsum, acc);
    }
    const float s = warp_sum(acc);
    if (lane == 0u) Y[slot] = s;
}

void launch_gemm_q6_k_soa_shortlist(
    const uint8_t* d_ql, const uint8_t* d_qh,
    const int8_t* d_sc, const uint16_t* d_d,
    const float* d_X, float* d_Y,
    uint32_t n_prefix,
    const uint32_t* d_extra_ids, const uint32_t* d_n_extra, uint32_t max_extra,
    uint32_t in_cols, cudaStream_t stream) {
    if (in_cols == 0u || (n_prefix == 0u && max_extra == 0u)) return;
    F8_CHECK((in_cols & 255u) == 0u, "launch_gemm_q6_k_soa_shortlist: in_cols must be multiple of 256");
    const uint32_t max_rows = n_prefix + max_extra;
    if (in_cols <= 8192u) {
        ensure_internal_scratch();
        launch_quantize_q8_1(d_X, g_x_q8_1, in_cols, 1u, stream);
        const uint32_t grid = (max_rows + kQ6SoaWarps - 1u) / kQ6SoaWarps;
        const uint32_t tpb = kQ6SoaWarps * 32u;
        if (in_cols <= 2048u) {
            k_gemm_q6_k_soa_shortlist_dp4a<64u><<<grid, tpb, 0, stream>>>(
                d_ql, d_qh, d_sc, d_d, g_x_q8_1, d_Y, n_prefix, d_extra_ids, d_n_extra, max_extra, in_cols);
        } else {
            k_gemm_q6_k_soa_shortlist_dp4a<256u><<<grid, tpb, 0, stream>>>(
                d_ql, d_qh, d_sc, d_d, g_x_q8_1, d_Y, n_prefix, d_extra_ids, d_n_extra, max_extra, in_cols);
        }
        return;
    }
    const uint32_t grid = (max_rows + kWarpsPerBlock - 1u) / kWarpsPerBlock;
    k_gemm_q6_k_soa_shortlist_fp32<<<grid, kWarpsPerBlock * 32u, 0, stream>>>(
        d_ql, d_qh, d_sc, d_d, d_X, d_Y, n_prefix, d_extra_ids, d_n_extra, max_extra, in_cols);
}

// ---- High-bandwidth Warp-per-Row GEMV kernels (4 warps = 4 rows per block) --

__global__ void k_gemv_f32(const float* __restrict__ W, const float* __restrict__ x,
                           float* __restrict__ y, uint32_t out_rows, uint32_t in_cols,
                           bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t lane = threadIdx.x & 31;
    const float* wr = W + size_t(row) * in_cols;
    float acc = 0.0f;
    for (uint32_t i = lane * 4; i + 3 < in_cols; i += 128) {
        float4 wv = *reinterpret_cast<const float4*>(wr + i);
        float4 xv = *reinterpret_cast<const float4*>(x + i);
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = add_to_y ? (y[row] + scale * acc) : (scale * acc);
}

__global__ void k_gemv_bf16(const uint16_t* __restrict__ W, const float* __restrict__ x,
                            float* __restrict__ y, uint32_t out_rows, uint32_t in_cols,
                            bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t lane = threadIdx.x & 31;
    const uint16_t* wr = W + size_t(row) * in_cols;
    float acc = 0.0f;
    for (uint32_t i = lane * 4; i + 3 < in_cols; i += 128) {
        uint2 raw = *reinterpret_cast<const uint2*>(wr + i);
        float4 xv = *reinterpret_cast<const float4*>(x + i);
        acc = fmaf(d_bf16_to_float(raw.x & 0xFFFFu), xv.x, acc);
        acc = fmaf(d_bf16_to_float(raw.x >> 16), xv.y, acc);
        acc = fmaf(d_bf16_to_float(raw.y & 0xFFFFu), xv.z, acc);
        acc = fmaf(d_bf16_to_float(raw.y >> 16), xv.w, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = add_to_y ? (y[row] + scale * acc) : (scale * acc);
}

__global__ void k_gemv_f16(const uint16_t* __restrict__ W, const float* __restrict__ x,
                           float* __restrict__ y, uint32_t out_rows, uint32_t in_cols,
                           bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint16_t* wr = W + size_t(row) * in_cols;
    float acc = 0.0f;
    if ((in_cols & 3u) == 0u) {
        for (uint32_t i = lane * 4u; i < in_cols; i += 128u) {
            const uint2 raw = *reinterpret_cast<const uint2*>(wr + i);
            const float4 xv = *reinterpret_cast<const float4*>(x + i);
            __half2 h0, h1;
            memcpy(&h0, &raw.x, 4);
            memcpy(&h1, &raw.y, 4);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            acc = fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, fmaf(f1.y, xv.w, acc))));
        }
    } else {
        for (uint32_t i = lane; i < in_cols; i += 32u) {
            acc = fmaf(d_half_to_float(wr[i]), x[i], acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0u) y[row] = add_to_y ? (y[row] + scale * acc) : (scale * acc);
}

__global__ void k_gemv_q8_0(const DBlockQ8_0* __restrict__ W, const float* __restrict__ x,
                            float* __restrict__ y, uint32_t out_rows, uint32_t in_cols,
                            bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t nb = in_cols >> 5;
    const DBlockQ8_0* wr = W + size_t(row) * nb;
    const uint32_t sub_blk = lane >> 3;  // 0..3
    const uint32_t sub_off = (lane & 7) * 4;  // 0,4,8..28
    float acc = 0.0f;
    for (uint32_t b = sub_blk; b < nb; b += 4) {
        const float d = d_half_to_float(wr[b].d);
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(wr[b].qs + sub_off);
        const uint16_t p0 = qp[0], p1 = qp[1];
        const float4 xv = *reinterpret_cast<const float4*>(x + b * 32 + sub_off);
        float p = fmaf(float(int8_t(p0 & 0xFF)), xv.x,
                  fmaf(float(int8_t(p0 >> 8)),   xv.y,
                  fmaf(float(int8_t(p1 & 0xFF)), xv.z, float(int8_t(p1 >> 8)) * xv.w)));
        acc = fmaf(d, p, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = add_to_y ? (y[row] + scale * acc) : (scale * acc);
}

__global__ void k_gemv_q4_k(const DBlockQ4_K* __restrict__ W, const float* __restrict__ x,
                            float* __restrict__ y, uint32_t out_rows, uint32_t in_cols,
                            bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t nb = in_cols >> 8;
    const DBlockQ4_K* wr = W + size_t(row) * nb;
    // Each superblock has 256 elements = 4 chunks of 64 (32 low + 32 high nibbles).
    // Each of the 32 lanes handles index `lane` in both low and high halves -> 8 elems/sb!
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
    acc = warp_sum(acc);
    if (lane == 0) y[row] = add_to_y ? (y[row] + scale * acc) : (scale * acc);
}

__global__ void k_gemv_q5_k(const DBlockQ5_K* __restrict__ W, const float* __restrict__ x,
                            float* __restrict__ y, uint32_t out_rows, uint32_t in_cols,
                            bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = in_cols >> 8;
    const DBlockQ5_K* wr = W + size_t(row) * nb;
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
    acc = warp_sum(acc);
    if (lane == 0u) y[row] = add_to_y ? (y[row] + scale * acc) : (scale * acc);
}

__global__ void k_gemv_q6_k(const DBlockQ6_K* __restrict__ W, const float* __restrict__ x,
                            float* __restrict__ y, uint32_t out_rows, uint32_t in_cols,
                            bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t nb = in_cols >> 8;
    const DBlockQ6_K* wr = W + size_t(row) * nb;
    const int is = lane >> 4;  // 0 or 1
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        const float* xb = x + size_t(b) * 256;
        float bsum = 0.0f;
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            const uint8_t* ql = wr[b].ql + n * 64;
            const uint8_t* qh = wr[b].qh + n * 32;
            const int8_t* sc = wr[b].scales + n * 8;
            const uint8_t h = qh[lane];
            const uint8_t l0 = ql[lane];
            const uint8_t l1 = ql[lane + 32];
            const int q1 = int((l0 & 0xF) | (((h >> 0) & 3) << 4)) - 32;
            const int q2 = int((l1 & 0xF) | (((h >> 2) & 3) << 4)) - 32;
            const int q3 = int((l0 >> 4)  | (((h >> 4) & 3) << 4)) - 32;
            const int q4 = int((l1 >> 4)  | (((h >> 6) & 3) << 4)) - 32;
            const float* xn = xb + n * 128;
            bsum = fmaf(float(sc[is + 0] * q1), xn[lane + 0], bsum);
            bsum = fmaf(float(sc[is + 2] * q2), xn[lane + 32], bsum);
            bsum = fmaf(float(sc[is + 4] * q3), xn[lane + 64], bsum);
            bsum = fmaf(float(sc[is + 6] * q4), xn[lane + 96], bsum);
        }
        acc = fmaf(d, bsum, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = add_to_y ? (y[row] + scale * acc) : (scale * acc);
}

__global__ void k_gemv_iq4_nl(const DBlockIq4Nl* __restrict__ W, const float* __restrict__ x,
                              float* __restrict__ y, uint32_t out_rows, uint32_t in_cols,
                              bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t nb = in_cols >> 5;
    const DBlockIq4Nl* wr = W + size_t(row) * nb;
    const uint32_t sub_blk = lane >> 4;  // 0 or 1
    const uint32_t j = lane & 15;
    float acc = 0.0f;
    for (uint32_t b = sub_blk; b < nb; b += 2) {
        const float d = d_half_to_float(wr[b].d);
        const uint8_t q = wr[b].qs[j];
        const float p = float(c_iq4nl[q & 0xF]) * x[b * 32 + j] +
                        float(c_iq4nl[q >> 4])  * x[b * 32 + 16 + j];
        acc = fmaf(d, p, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = add_to_y ? (y[row] + scale * acc) : (scale * acc);
}

__global__ void k_gemv_iq4_xs(const DBlockIq4Xs* __restrict__ W, const float* __restrict__ x,
                              float* __restrict__ y, uint32_t out_rows, uint32_t in_cols,
                              bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t nb = in_cols >> 8;
    const DBlockIq4Xs* wr = W + size_t(row) * nb;
    // 16 lanes per subblock of 32 -> 2 subblocks simultaneously per step!
    const int sub = lane >> 4;  // 0 or 1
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
    acc = warp_sum(acc);
    if (lane == 0) y[row] = add_to_y ? (y[row] + scale * acc) : (scale * acc);
}

__global__ void k_gemv_iq3_s(const DBlockIq3S* __restrict__ W, const float* __restrict__ x,
                             float* __restrict__ y, uint32_t out_rows, uint32_t in_cols,
                             bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t nb = in_cols >> 8;
    const DBlockIq3S* wr = W + size_t(row) * nb;
    // 32 lanes map 1-to-1 to the 32 8-element groups in a 256-element superblock!
    const int ib32 = lane >> 2;  // 0..7
    const int l = lane & 3;      // 0..3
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
    acc = warp_sum(acc);
    if (lane == 0) y[row] = add_to_y ? (y[row] + scale * acc) : (scale * acc);
}

void launch_gemv_q(uint32_t ggml_type, const void* d_W, const float* d_x,
                   float* d_y, uint32_t out_rows, uint32_t in_cols,
                   cudaStream_t stream, bool add_to_y, float scale) {
    const dim3 grid((out_rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
    const dim3 block(kWarpsPerBlock * 32);
    switch (ggml_type) {
        case GGML_F32:
            k_gemv_f32<<<grid, block, 0, stream>>>(static_cast<const float*>(d_W), d_x, d_y, out_rows, in_cols, add_to_y, scale);
            return;
        case GGML_BF16:
            k_gemv_bf16<<<grid, block, 0, stream>>>(static_cast<const uint16_t*>(d_W), d_x, d_y, out_rows, in_cols, add_to_y, scale);
            return;
        case GGML_F16:
            k_gemv_f16<<<grid, block, 0, stream>>>(static_cast<const uint16_t*>(d_W), d_x, d_y, out_rows, in_cols, add_to_y, scale);
            return;
        case GGML_Q8_0:
            k_gemv_q8_0<<<grid, block, 0, stream>>>(static_cast<const DBlockQ8_0*>(d_W), d_x, d_y, out_rows, in_cols, add_to_y, scale);
            return;
        case GGML_Q4_K:
            if (in_cols <= kX_Q8_1MaxCols && (in_cols & 255u) == 0u) {
                ensure_internal_scratch();
                launch_quantize_q8_1(d_x, g_x_q8_1, in_cols, 1u, stream);
                k_gemm_q4_k_dp4a<1, true><<<grid, block, 0, stream>>>(
                    static_cast<const DBlockQ4_K*>(d_W), g_x_q8_1, d_y, out_rows, in_cols, 1u, add_to_y, scale);
                return;
            }
            k_gemv_q4_k<<<grid, block, 0, stream>>>(static_cast<const DBlockQ4_K*>(d_W), d_x, d_y, out_rows, in_cols, add_to_y, scale);
            return;
        case GGML_Q5_K:
            if (in_cols <= kX_Q8_1MaxCols && (in_cols & 255u) == 0u) {
                ensure_internal_scratch();
                launch_quantize_q8_1(d_x, g_x_q8_1, in_cols, 1u, stream);
                k_gemm_q5_k_dp4a<1, true><<<grid, block, 0, stream>>>(
                    static_cast<const DBlockQ5_K*>(d_W), g_x_q8_1, d_y, out_rows, in_cols, 1u, add_to_y, scale);
                return;
            }
            k_gemv_q5_k<<<grid, block, 0, stream>>>(static_cast<const DBlockQ5_K*>(d_W), d_x, d_y, out_rows, in_cols, add_to_y, scale);
            return;
        case GGML_Q6_K:
            k_gemv_q6_k<<<grid, block, 0, stream>>>(static_cast<const DBlockQ6_K*>(d_W), d_x, d_y, out_rows, in_cols, add_to_y, scale);
            return;
        case GGML_IQ4_NL:
            k_gemv_iq4_nl<<<grid, block, 0, stream>>>(static_cast<const DBlockIq4Nl*>(d_W), d_x, d_y, out_rows, in_cols, add_to_y, scale);
            return;
        case GGML_IQ4_XS:
            k_gemv_iq4_xs<<<grid, block, 0, stream>>>(static_cast<const DBlockIq4Xs*>(d_W), d_x, d_y, out_rows, in_cols, add_to_y, scale);
            return;
        case GGML_IQ3_S:
            k_gemv_iq3_s<<<grid, block, 0, stream>>>(static_cast<const DBlockIq3S*>(d_W), d_x, d_y, out_rows, in_cols, add_to_y, scale);
            return;
        default:
            F8_CHECK(false, "launch_gemv_q: unsupported ggml_type");
    }
}

__global__ void k_dequant_iq4_nl_row(const DBlockIq4Nl* __restrict__ src, float* __restrict__ dst, uint32_t k) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t nb = k >> 5;
    uint32_t b = idx >> 4;
    uint32_t j = idx & 15;
    if (b >= nb) return;
    float d = d_half_to_float(src[b].d);
    uint8_t q = src[b].qs[j];
    dst[b * 32 + j] = d * float(c_iq4nl[q & 0xF]);
    dst[b * 32 + 16 + j] = d * float(c_iq4nl[q >> 4]);
}

__global__ void k_dequant_q8_0_row(const DBlockQ8_0* __restrict__ src, float* __restrict__ dst, uint32_t k) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k) return;
    uint32_t b = idx >> 5;
    uint32_t j = idx & 31;
    dst[idx] = d_half_to_float(src[b].d) * float(src[b].qs[j]);
}

void launch_dequant_row(uint32_t ggml_type, const void* d_row, float* d_out,
                        uint32_t k, cudaStream_t stream) {
    if (ggml_type == GGML_IQ4_NL) {
        uint32_t half = k >> 1;
        k_dequant_iq4_nl_row<<<(half + 255) / 256, 256, 0, stream>>>(
            static_cast<const DBlockIq4Nl*>(d_row), d_out, k);
    } else if (ggml_type == GGML_Q8_0) {
        k_dequant_q8_0_row<<<(k + 255) / 256, 256, 0, stream>>>(
            static_cast<const DBlockQ8_0*>(d_row), d_out, k);
    } else if (ggml_type == GGML_F32) {
        cudaMemcpyAsync(d_out, d_row, size_t(k) * 4, cudaMemcpyDeviceToDevice, stream);
    } else {
        F8_CHECK(false, "launch_dequant_row: unsupported type");
    }
}


// ============================================================================
// Batched CUDA Kernels (B tokens, row-major [B, dim]) for Prefill & MTP Verify
// ============================================================================

void prealloc_cuda_scratch() {
    ensure_internal_scratch();
}

template <uint32_t TB, bool Exact = false>
__global__ void k_gemm_q8_0(const DBlockQ8_0* __restrict__ W, const float* __restrict__ X,
                            float* __restrict__ Y, uint32_t out_rows, uint32_t in_cols,
                            uint32_t B, bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t t0 = blockIdx.y * TB;
    const uint32_t cur_b = Exact ? TB : min(TB, B - t0);
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t nb = in_cols >> 5;
    const DBlockQ8_0* wr = W + size_t(row) * nb;
    const uint32_t sub_blk = lane >> 3;
    const uint32_t sub_off = (lane & 7) * 4;

    float acc[TB];
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) acc[t] = 0.0f;

    for (uint32_t b = sub_blk; b < nb; b += 4) {
        const float d = d_half_to_float(wr[b].d);
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(wr[b].qs + sub_off);
        const uint16_t p0 = qp[0], p1 = qp[1];
        const float w0 = d * float(int8_t(p0 & 0xFF));
        const float w1 = d * float(int8_t(p0 >> 8));
        const float w2 = d * float(int8_t(p1 & 0xFF));
        const float w3 = d * float(int8_t(p1 >> 8));
        const uint32_t xoff = b * 32 + sub_off;
        #pragma unroll
        for (uint32_t t = 0; t < TB; t++) {
            if (Exact || t < cur_b) {
                const float4 xv = *reinterpret_cast<const float4*>(X + size_t(t0 + t) * in_cols + xoff);
                acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) {
        if (Exact || t < cur_b) {
            float s = warp_sum(acc[t]);
            if (lane == 0) {
                float& yref = Y[size_t(t0 + t) * out_rows + row];
                yref = add_to_y ? (yref + scale * s) : (scale * s);
            }
        }
    }
}

template <uint32_t TB, bool Exact = false>
__global__ void k_gemm_bf16(const uint16_t* __restrict__ W, const float* __restrict__ X,
                            float* __restrict__ Y, uint32_t out_rows, uint32_t in_cols,
                            uint32_t B, bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t t0 = blockIdx.y * TB;
    const uint32_t cur_b = Exact ? TB : min(TB, B - t0);
    const uint32_t lane = threadIdx.x & 31;
    const uint16_t* wr = W + size_t(row) * in_cols;

    float acc[TB];
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) acc[t] = 0.0f;

    for (uint32_t i = lane * 4; i + 3 < in_cols; i += 128) {
        uint2 raw = *reinterpret_cast<const uint2*>(wr + i);
        const float w0 = d_bf16_to_float(raw.x & 0xFFFFu);
        const float w1 = d_bf16_to_float(raw.x >> 16);
        const float w2 = d_bf16_to_float(raw.y & 0xFFFFu);
        const float w3 = d_bf16_to_float(raw.y >> 16);
        #pragma unroll
        for (uint32_t t = 0; t < TB; t++) {
            if (Exact || t < cur_b) {
                const float4 xv = *reinterpret_cast<const float4*>(X + size_t(t0 + t) * in_cols + i);
                acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) {
        if (Exact || t < cur_b) {
            float s = warp_sum(acc[t]);
            if (lane == 0) {
                float& yref = Y[size_t(t0 + t) * out_rows + row];
                yref = add_to_y ? (yref + scale * s) : (scale * s);
            }
        }
    }
}

template <uint32_t TB, bool Exact = false>
__global__ void k_gemm_f16(const uint16_t* __restrict__ W, const float* __restrict__ X,
                           float* __restrict__ Y, uint32_t out_rows, uint32_t in_cols,
                           uint32_t B, bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t t0 = blockIdx.y * TB;
    const uint32_t cur_b = Exact ? TB : min(TB, B - t0);
    const uint32_t lane = threadIdx.x & 31u;
    const uint16_t* wr = W + size_t(row) * in_cols;

    float acc[TB];
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) acc[t] = 0.0f;

    if ((in_cols & 3u) == 0u) {
        for (uint32_t i = lane * 4u; i < in_cols; i += 128u) {
            const uint2 raw = *reinterpret_cast<const uint2*>(wr + i);
            __half2 h0, h1;
            memcpy(&h0, &raw.x, 4);
            memcpy(&h1, &raw.y, 4);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            #pragma unroll
            for (uint32_t t = 0; t < TB; t++) {
                if (Exact || t < cur_b) {
                    const float4 xv = *reinterpret_cast<const float4*>(X + size_t(t0 + t) * in_cols + i);
                    acc[t] = fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, fmaf(f1.y, xv.w, acc[t]))));
                }
            }
        }
    } else {
        for (uint32_t i = lane; i < in_cols; i += 32u) {
            const float wv = d_half_to_float(wr[i]);
            #pragma unroll
            for (uint32_t t = 0; t < TB; t++) {
                if (Exact || t < cur_b) acc[t] = fmaf(wv, X[size_t(t0 + t) * in_cols + i], acc[t]);
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) {
        if (Exact || t < cur_b) {
            const float s = warp_sum(acc[t]);
            if (lane == 0u) {
                float& yref = Y[size_t(t0 + t) * out_rows + row];
                yref = add_to_y ? (yref + scale * s) : (scale * s);
            }
        }
    }
}

template <uint32_t TB, bool Exact = false>
__global__ void k_gemm_f32(const float* __restrict__ W, const float* __restrict__ X,
                           float* __restrict__ Y, uint32_t out_rows, uint32_t in_cols,
                           uint32_t B, bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t t0 = blockIdx.y * TB;
    const uint32_t cur_b = Exact ? TB : min(TB, B - t0);
    const uint32_t lane = threadIdx.x & 31;
    const float* wr = W + size_t(row) * in_cols;

    float acc[TB];
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) acc[t] = 0.0f;

    for (uint32_t i = lane * 4; i + 3 < in_cols; i += 128) {
        float4 wv = *reinterpret_cast<const float4*>(wr + i);
        #pragma unroll
        for (uint32_t t = 0; t < TB; t++) {
            if (Exact || t < cur_b) {
                float4 xv = *reinterpret_cast<const float4*>(X + size_t(t0 + t) * in_cols + i);
                acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) {
        if (Exact || t < cur_b) {
            float s = warp_sum(acc[t]);
            if (lane == 0) {
                float& yref = Y[size_t(t0 + t) * out_rows + row];
                yref = add_to_y ? (yref + scale * s) : (scale * s);
            }
        }
    }
}

template <uint32_t TB, bool Exact = false>
__global__ void k_gemm_q4_k(const DBlockQ4_K* __restrict__ W, const float* __restrict__ X,
                            float* __restrict__ Y, uint32_t out_rows, uint32_t in_cols,
                            uint32_t B, bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t t0 = blockIdx.y * TB;
    const uint32_t cur_b = Exact ? TB : min(TB, B - t0);
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t nb = in_cols >> 8;
    const DBlockQ4_K* wr = W + size_t(row) * nb;

    float acc[TB];
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) acc[t] = 0.0f;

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
            for (uint32_t t = 0; t < TB; t++) {
                if (Exact || t < cur_b) {
                    const float* xt = X + size_t(t0 + t) * in_cols;
                    acc[t] = fmaf(v1, xt[o1], fmaf(v2, xt[o2], acc[t]));
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) {
        if (Exact || t < cur_b) {
            float s = warp_sum(acc[t]);
            if (lane == 0) {
                float& yref = Y[size_t(t0 + t) * out_rows + row];
                yref = add_to_y ? (yref + scale * s) : (scale * s);
            }
        }
    }
}

template <uint32_t TB, bool Exact = false>
__global__ void k_gemm_q5_k(const DBlockQ5_K* __restrict__ W, const float* __restrict__ X,
                            float* __restrict__ Y, uint32_t out_rows, uint32_t in_cols,
                            uint32_t B, bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t t0 = blockIdx.y * TB;
    const uint32_t cur_b = Exact ? TB : min(TB, B - t0);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = in_cols >> 8;
    const DBlockQ5_K* wr = W + size_t(row) * nb;

    float acc[TB];
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) acc[t] = 0.0f;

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
            for (uint32_t t = 0; t < TB; t++) {
                if (Exact || t < cur_b) {
                    const float* xt = X + size_t(t0 + t) * in_cols;
                    acc[t] = fmaf(v1, xt[o1], fmaf(v2, xt[o2], acc[t]));
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) {
        if (Exact || t < cur_b) {
            const float s = warp_sum(acc[t]);
            if (lane == 0u) {
                float& yref = Y[size_t(t0 + t) * out_rows + row];
                yref = add_to_y ? (yref + scale * s) : (scale * s);
            }
        }
    }
}

template <uint32_t TB, bool Exact = false>
__global__ void k_gemm_q6_k(const DBlockQ6_K* __restrict__ W, const float* __restrict__ X,
                            float* __restrict__ Y, uint32_t out_rows, uint32_t in_cols,
                            uint32_t B, bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t t0 = blockIdx.y * TB;
    const uint32_t cur_b = Exact ? TB : min(TB, B - t0);
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t nb = in_cols >> 8;
    const DBlockQ6_K* wr = W + size_t(row) * nb;
    const int is = lane >> 4;

    float acc[TB];
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) acc[t] = 0.0f;

    for (uint32_t b = 0; b < nb; b++) {
        const float d = d_half_to_float(wr[b].d);
        float bsum[TB];
        #pragma unroll
        for (uint32_t t = 0; t < TB; t++) bsum[t] = 0.0f;
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            const uint8_t* ql = wr[b].ql + n * 64;
            const uint8_t* qh = wr[b].qh + n * 32;
            const int8_t* sc = wr[b].scales + n * 8;
            const uint8_t h = qh[lane];
            const uint8_t l0 = ql[lane];
            const uint8_t l1 = ql[lane + 32];
            const float w1 = float(sc[is + 0] * (int((l0 & 0xF) | (((h >> 0) & 3) << 4)) - 32));
            const float w2 = float(sc[is + 2] * (int((l1 & 0xF) | (((h >> 2) & 3) << 4)) - 32));
            const float w3 = float(sc[is + 4] * (int((l0 >> 4)  | (((h >> 4) & 3) << 4)) - 32));
            const float w4 = float(sc[is + 6] * (int((l1 >> 4)  | (((h >> 6) & 3) << 4)) - 32));
            const uint32_t base = b * 256 + n * 128 + lane;
            #pragma unroll
            for (uint32_t t = 0; t < TB; t++) {
                if (Exact || t < cur_b) {
                    const float* xt = X + size_t(t0 + t) * in_cols + base;
                    bsum[t] = fmaf(w1, xt[0], fmaf(w2, xt[32], fmaf(w3, xt[64], fmaf(w4, xt[96], bsum[t]))));
                }
            }
        }
        #pragma unroll
        for (uint32_t t = 0; t < TB; t++) {
            if (Exact || t < cur_b) acc[t] = fmaf(d, bsum[t], acc[t]);
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) {
        if (Exact || t < cur_b) {
            float s = warp_sum(acc[t]);
            if (lane == 0) {
                float& yref = Y[size_t(t0 + t) * out_rows + row];
                yref = add_to_y ? (yref + scale * s) : (scale * s);
            }
        }
    }
}

// ---- Tensor Core WMMA Tiled GEMM (64x64x32, FP16 -> FP32) for Prefill (B >= 16) ----
// Reads each trunk weight matrix only ceil(B/64) times (8x fewer VRAM reads at B=512!)
// and executes on Ada sm_89 Tensor Cores (up to 120 TFLOPS vs 15 TFLOPS scalar FP32).
template <uint32_t QType>
__global__ void k_gemm_wmma_q(const void* __restrict__ W, const float* __restrict__ X,
                              float* __restrict__ Y, uint32_t out_rows, uint32_t in_cols,
                              uint32_t B, bool add_to_y, float scale) {
    using namespace nvcuda::wmma;
    const uint32_t r0 = blockIdx.x * 64u;
    const uint32_t t0 = blockIdx.y * 64u;
    const uint32_t tid = threadIdx.x;   // 0..127 (4 warps in 2x2 layout)
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wy = wid >> 1;       // 0..1 (token half: 0..31 or 32..63)
    const uint32_t wx = wid & 1u;       // 0..1 (out_row half: 0..31 or 32..63)

    __shared__ __half sX[64][40];
    __shared__ __half sW[64][40];
    __shared__ float sOut[4][16][16];

    fragment<accumulator, 16, 16, 16, float> c_frag[2][2];
    #pragma unroll
    for (int m = 0; m < 2; m++)
        #pragma unroll
        for (int n = 0; n < 2; n++)
            fill_fragment(c_frag[m][n], 0.0f);

    const uint32_t tx = tid >> 1;       // 0..63
    const uint32_t xk = (tid & 1u) * 16u;
    const uint32_t rx = tx;
    const uint32_t wk = xk;
    const uint32_t t_abs = t0 + tx;
    const uint32_t r_abs = r0 + rx;

    for (uint32_t k0 = 0; k0 < in_cols; k0 += 32u) {
        // 1. Load 64x32 tile of X into sX as FP16 (4 x float4 per thread)
        if (t_abs < B) {
            const float4* xp4 = reinterpret_cast<const float4*>(
                X + size_t(t_abs) * in_cols + k0 + xk);
            __half2* dst2 = reinterpret_cast<__half2*>(&sX[tx][xk]);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float4 v = xp4[j];
                dst2[j * 2 + 0] = __floats2half2_rn(v.x, v.y);
                dst2[j * 2 + 1] = __floats2half2_rn(v.z, v.w);
            }
        } else {
            uint4* dst4 = reinterpret_cast<uint4*>(&sX[tx][xk]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
        }

        // 2. Dequantize 64x32 tile of W into sW as FP16 (16 elements per thread)
        if (r_abs < out_rows) {
            __half* dw = &sW[rx][wk];
            if constexpr (QType == GGML_Q8_0) {
                const DBlockQ8_0* blk = static_cast<const DBlockQ8_0*>(W) +
                                        size_t(r_abs) * (in_cols >> 5) + (k0 >> 5);
                const float d = d_half_to_float(blk->d);
                const uint16_t* qp = reinterpret_cast<const uint16_t*>(blk->qs + wk);
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    uint16_t p = qp[j];
                    dw2[j] = __floats2half2_rn(d * float(int8_t(p & 0xFF)),
                                               d * float(int8_t(p >> 8)));
                }
            } else if constexpr (QType == GGML_F16) {
                const uint4* wp4 = reinterpret_cast<const uint4*>(
                    static_cast<const uint16_t*>(W) + size_t(r_abs) * in_cols + k0 + wk);
                uint4* dw4 = reinterpret_cast<uint4*>(dw);
                dw4[0] = wp4[0];
                dw4[1] = wp4[1];
            } else if constexpr (QType == GGML_BF16) {
                const uint2* wp = reinterpret_cast<const uint2*>(
                    static_cast<const uint16_t*>(W) + size_t(r_abs) * in_cols + k0 + wk);
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    uint2 raw = wp[j];
                    dw2[j * 2 + 0] = __floats2half2_rn(d_bf16_to_float(raw.x & 0xFFFFu),
                                                       d_bf16_to_float(raw.x >> 16));
                    dw2[j * 2 + 1] = __floats2half2_rn(d_bf16_to_float(raw.y & 0xFFFFu),
                                                       d_bf16_to_float(raw.y >> 16));
                }
            } else if constexpr (QType == GGML_F32) {
                const float4* wp4 = reinterpret_cast<const float4*>(
                    static_cast<const float*>(W) + size_t(r_abs) * in_cols + k0 + wk);
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    float4 v = wp4[j];
                    dw2[j * 2 + 0] = __floats2half2_rn(v.x, v.y);
                    dw2[j * 2 + 1] = __floats2half2_rn(v.z, v.w);
                }
            } else if constexpr (QType == GGML_Q4_K) {
                const DBlockQ4_K* blk = static_cast<const DBlockQ4_K*>(W) +
                                       size_t(r_abs) * (in_cols >> 8) + (k0 >> 8);
                const uint32_t ib = (k0 >> 5) & 7u;
                const uint32_t g = ib >> 1;
                const bool is_hi = (ib & 1u) != 0u;
                uint8_t sc, mv;
                d_get_scale_min_k4(int(ib), blk->scales, sc, mv);
                const float ds = d_half_to_float(blk->d) * float(sc);
                const float dm = d_half_to_float(blk->dmin) * float(mv);
                const uint8_t* qp = blk->qs + g * 32u + wk;
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    uint8_t b0 = qp[j * 2 + 0], b1 = qp[j * 2 + 1];
                    float q0 = float(is_hi ? (b0 >> 4) : (b0 & 0xFu));
                    float q1 = float(is_hi ? (b1 >> 4) : (b1 & 0xFu));
                    dw2[j] = __floats2half2_rn(fmaf(ds, q0, -dm), fmaf(ds, q1, -dm));
                }
            } else if constexpr (QType == GGML_Q5_K) {
                const DBlockQ5_K* blk = static_cast<const DBlockQ5_K*>(W) +
                                       size_t(r_abs) * (in_cols >> 8) + (k0 >> 8);
                const uint32_t ib = (k0 >> 5) & 7u;
                const uint32_t g = ib >> 1;
                const bool is_hi = (ib & 1u) != 0u;
                uint8_t sc, mv;
                d_get_scale_min_k4(int(ib), blk->scales, sc, mv);
                const float ds = d_half_to_float(blk->d) * float(sc);
                const float dm = d_half_to_float(blk->dmin) * float(mv);
                const uint8_t* qp = blk->qs + g * 32u + wk;
                const uint8_t* hp = blk->qh + wk;
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const uint8_t b0 = qp[j * 2 + 0], b1 = qp[j * 2 + 1];
                    const uint8_t h0 = hp[j * 2 + 0], h1 = hp[j * 2 + 1];
                    const int q0 = int(is_hi ? (b0 >> 4) : (b0 & 0xFu)) | (((int(h0) >> ib) & 1) << 4);
                    const int q1 = int(is_hi ? (b1 >> 4) : (b1 & 0xFu)) | (((int(h1) >> ib) & 1) << 4);
                    dw2[j] = __floats2half2_rn(fmaf(ds, float(q0), -dm), fmaf(ds, float(q1), -dm));
                }
            } else if constexpr (QType == GGML_Q6_K) {
                const DBlockQ6_K* blk = static_cast<const DBlockQ6_K*>(W) +
                                       size_t(r_abs) * (in_cols >> 8) + (k0 >> 8);
                const float d = d_half_to_float(blk->d);
                const uint32_t n = (k0 >> 7) & 1u;
                const uint32_t q_idx = (k0 >> 5) & 3u;
                const uint8_t* ql = blk->ql + n * 64u + ((q_idx & 1u) ? 32u : 0u) + wk;
                const uint8_t* qh = blk->qh + n * 32u + wk;
                const float dsc = d * float(blk->scales[n * 8u + q_idx * 2u + (wk >> 4)]);
                const uint32_t qh_sh = q_idx * 2u;
                const bool hi_nib = (q_idx >= 2u);
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    uint8_t l0 = ql[j * 2 + 0], l1 = ql[j * 2 + 1];
                    uint8_t h0 = qh[j * 2 + 0], h1 = qh[j * 2 + 1];
                    int v0 = (int(hi_nib ? (l0 >> 4) : (l0 & 0xFu)) | (((h0 >> qh_sh) & 3) << 4)) - 32;
                    int v1 = (int(hi_nib ? (l1 >> 4) : (l1 & 0xFu)) | (((h1 >> qh_sh) & 3) << 4)) - 32;
                    dw2[j] = __floats2half2_rn(dsc * float(v0), dsc * float(v1));
                }
            } else if constexpr (QType == GGML_IQ4_XS) {
                const DBlockIq4Xs* blk = static_cast<const DBlockIq4Xs*>(W) +
                                         size_t(r_abs) * (in_cols >> 8) + (k0 >> 8);
                const uint32_t ib = (k0 >> 5) & 7u;
                const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1u))) & 0xF) |
                               (((blk->scales_h >> (2 * ib)) & 3) << 4);
                const float dl = d_half_to_float(blk->d) * float(ls - 32);
                const uint8_t* qp = blk->qs + ib * 16u;
                const bool hi_half = (wk != 0u);
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const uint8_t q0 = qp[j * 2 + 0];
                    const uint8_t q1 = qp[j * 2 + 1];
                    const int8_t v0 = __ldg(&c_iq4nl[hi_half ? (q0 >> 4) : (q0 & 0xFu)]);
                    const int8_t v1 = __ldg(&c_iq4nl[hi_half ? (q1 >> 4) : (q1 & 0xFu)]);
                    dw2[j] = __floats2half2_rn(dl * float(v0), dl * float(v1));
                }
            } else if constexpr (QType == GGML_IQ3_S) {
                const DBlockIq3S* blk = static_cast<const DBlockIq3S*>(W) +
                                        size_t(r_abs) * (in_cols >> 8) + (k0 >> 8);
                const uint32_t ib32 = (k0 >> 5) & 7u;
                const uint8_t sc_byte = blk->scales[ib32 >> 1];
                const float db = d_half_to_float(blk->d) *
                                 float(1 + 2 * ((ib32 & 1u) ? (sc_byte >> 4) : (sc_byte & 0xFu)));
                const uint8_t qh = blk->qh[ib32];
                const uint8_t* qs = blk->qs + ib32 * 8u;
                const uint32_t l_off = (wk != 0u) ? 2u : 0u;
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (uint32_t ll = 0; ll < 2u; ll++) {
                    const uint32_t l = l_off + ll;
                    const uint8_t sg = blk->signs[ib32 * 4u + l];
                    const uint32_t g1 = __ldg(&c_iq3s_grid[qs[2u * l + 0u] | ((uint32_t(qh) << (8u - 2u * l)) & 256u)]);
                    const uint32_t g2 = __ldg(&c_iq3s_grid[qs[2u * l + 1u] | ((uint32_t(qh) << (7u - 2u * l)) & 256u)]);
                    const float f0 = ((sg & 0x01u) ? -db : db) * float((g1 >>  0) & 0xFFu);
                    const float f1 = ((sg & 0x02u) ? -db : db) * float((g1 >>  8) & 0xFFu);
                    const float f2 = ((sg & 0x04u) ? -db : db) * float((g1 >> 16) & 0xFFu);
                    const float f3 = ((sg & 0x08u) ? -db : db) * float((g1 >> 24) & 0xFFu);
                    const float f4 = ((sg & 0x10u) ? -db : db) * float((g2 >>  0) & 0xFFu);
                    const float f5 = ((sg & 0x20u) ? -db : db) * float((g2 >>  8) & 0xFFu);
                    const float f6 = ((sg & 0x40u) ? -db : db) * float((g2 >> 16) & 0xFFu);
                    const float f7 = ((sg & 0x80u) ? -db : db) * float((g2 >> 24) & 0xFFu);
                    dw2[ll * 4u + 0u] = __floats2half2_rn(f0, f1);
                    dw2[ll * 4u + 1u] = __floats2half2_rn(f2, f3);
                    dw2[ll * 4u + 2u] = __floats2half2_rn(f4, f5);
                    dw2[ll * 4u + 3u] = __floats2half2_rn(f6, f7);
                }
            }
        } else {
            uint4* dst4 = reinterpret_cast<uint4*>(&sW[rx][wk]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // 3. Tensor Core 16x16x16 WMMA across K=0..31 (2 steps of 16)
        fragment<matrix_a, 16, 16, 16, __half, row_major> a0, a1;
        fragment<matrix_b, 16, 16, 16, __half, col_major> b0, b1;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            load_matrix_sync(a0, &sX[wy * 32u +  0u][ks], 40);
            load_matrix_sync(a1, &sX[wy * 32u + 16u][ks], 40);
            load_matrix_sync(b0, &sW[wx * 32u +  0u][ks], 40);
            load_matrix_sync(b1, &sW[wx * 32u + 16u][ks], 40);
            mma_sync(c_frag[0][0], a0, b0, c_frag[0][0]);
            mma_sync(c_frag[0][1], a0, b1, c_frag[0][1]);
            mma_sync(c_frag[1][0], a1, b0, c_frag[1][0]);
            mma_sync(c_frag[1][1], a1, b1, c_frag[1][1]);
        }
        __syncthreads();
    }

    // 4. Epilogue: write 32x32 warp output tile to Y[B, out_rows]
    #pragma unroll
    for (int m = 0; m < 2; m++) {
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            store_matrix_sync(&sOut[wid][0][0], c_frag[m][n], 16, mem_row_major);
            __syncwarp();
            const uint32_t tm_base = t0 + wy * 32u + uint32_t(m) * 16u;
            const uint32_t rn_base = r0 + wx * 32u + uint32_t(n) * 16u;
            #pragma unroll
            for (uint32_t idx = lane; idx < 256u; idx += 32u) {
                const uint32_t lm = idx >> 4;
                const uint32_t ln = idx & 15u;
                const uint32_t t = tm_base + lm;
                const uint32_t r = rn_base + ln;
                if (t < B && r < out_rows) {
                    const float v = scale * sOut[wid][lm][ln];
                    float& yref = Y[size_t(t) * out_rows + r];
                    yref = add_to_y ? (yref + v) : v;
                }
            }
            __syncwarp();
        }
    }
}

// ---- Tensor Core WMMA Tiled GEMM (16x64x32, FP16 -> FP32) for B = 5..16 (DFlash-2 Verify & Draft) ----
// 4 warps arranged as 1x4 (each warp computes a 16x16 output tile with zero wasted M rows at B=16!).
template <uint32_t QType>
__global__ void k_gemm_wmma_q_m16(const void* __restrict__ W, const float* __restrict__ X,
                                  float* __restrict__ Y, uint32_t out_rows, uint32_t in_cols,
                                  uint32_t B, bool add_to_y, float scale) {
    using namespace nvcuda::wmma;
    const uint32_t r0 = blockIdx.x * 64u;
    const uint32_t t0 = blockIdx.y * 16u;
    const uint32_t tid = threadIdx.x;   // 0..127 (4 warps in 1x4 layout)
    const uint32_t wid = tid >> 5;      // 0..3 -> handles output rows [wid*16 .. wid*16+15]
    const uint32_t lane = tid & 31u;

    __shared__ __half sX[16][40];
    __shared__ __half sW[64][40];
    __shared__ float sOut[4][16][16];

    fragment<accumulator, 16, 16, 16, float> c_frag;
    fill_fragment(c_frag, 0.0f);

    const uint32_t rx = tid >> 1;          // 0..63
    const uint32_t wk = (tid & 1u) * 16u;  // 0 or 16
    const uint32_t r_abs = r0 + rx;

    const uint32_t tx = tid >> 3;          // 0..15 (8 threads per X row, 4 elems each)
    const uint32_t xk = (tid & 7u) * 4u;   // 0, 4, ..., 28
    const uint32_t t_abs = t0 + tx;

    for (uint32_t k0 = 0u; k0 < in_cols; k0 += 32u) {
        // 1. Load 16x32 tile of X into sX as FP16
        if (t_abs < B) {
            const float4 v = *reinterpret_cast<const float4*>(
                X + size_t(t_abs) * in_cols + k0 + xk);
            __half2* dst2 = reinterpret_cast<__half2*>(&sX[tx][xk]);
            dst2[0] = __floats2half2_rn(v.x, v.y);
            dst2[1] = __floats2half2_rn(v.z, v.w);
        } else {
            *reinterpret_cast<uint2*>(&sX[tx][xk]) = make_uint2(0u, 0u);
        }

        // 2. Dequantize 64x32 tile of W into sW as FP16 (16 elements per thread)
        if (r_abs < out_rows) {
            __half* dw = &sW[rx][wk];
            if constexpr (QType == GGML_Q8_0) {
                const DBlockQ8_0* blk = static_cast<const DBlockQ8_0*>(W) +
                                        size_t(r_abs) * (in_cols >> 5) + (k0 >> 5);
                const float d = d_half_to_float(blk->d);
                const uint16_t* qp = reinterpret_cast<const uint16_t*>(blk->qs + wk);
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const uint16_t p = qp[j];
                    dw2[j] = __floats2half2_rn(d * float(int8_t(p & 0xFF)),
                                               d * float(int8_t(p >> 8)));
                }
            } else if constexpr (QType == GGML_F16) {
                const uint4* wp4 = reinterpret_cast<const uint4*>(
                    static_cast<const uint16_t*>(W) + size_t(r_abs) * in_cols + k0 + wk);
                uint4* dw4 = reinterpret_cast<uint4*>(dw);
                dw4[0] = wp4[0];
                dw4[1] = wp4[1];
            } else if constexpr (QType == GGML_BF16) {
                const uint2* wp = reinterpret_cast<const uint2*>(
                    static_cast<const uint16_t*>(W) + size_t(r_abs) * in_cols + k0 + wk);
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint2 raw = wp[j];
                    dw2[j * 2 + 0] = __floats2half2_rn(d_bf16_to_float(raw.x & 0xFFFFu),
                                                       d_bf16_to_float(raw.x >> 16));
                    dw2[j * 2 + 1] = __floats2half2_rn(d_bf16_to_float(raw.y & 0xFFFFu),
                                                       d_bf16_to_float(raw.y >> 16));
                }
            } else if constexpr (QType == GGML_F32) {
                const float4* wp4 = reinterpret_cast<const float4*>(
                    static_cast<const float*>(W) + size_t(r_abs) * in_cols + k0 + wk);
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float4 v = wp4[j];
                    dw2[j * 2 + 0] = __floats2half2_rn(v.x, v.y);
                    dw2[j * 2 + 1] = __floats2half2_rn(v.z, v.w);
                }
            } else if constexpr (QType == GGML_Q4_K) {
                const DBlockQ4_K* blk = static_cast<const DBlockQ4_K*>(W) +
                                       size_t(r_abs) * (in_cols >> 8) + (k0 >> 8);
                const uint32_t ib = (k0 >> 5) & 7u;
                const uint32_t g = ib >> 1;
                const bool is_hi = (ib & 1u) != 0u;
                uint8_t sc, mv;
                d_get_scale_min_k4(int(ib), blk->scales, sc, mv);
                const float ds = d_half_to_float(blk->d) * float(sc);
                const float dm = d_half_to_float(blk->dmin) * float(mv);
                const uint8_t* qp = blk->qs + g * 32u + wk;
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const uint8_t b0 = qp[j * 2 + 0], b1 = qp[j * 2 + 1];
                    const float q0 = float(is_hi ? (b0 >> 4) : (b0 & 0xFu));
                    const float q1 = float(is_hi ? (b1 >> 4) : (b1 & 0xFu));
                    dw2[j] = __floats2half2_rn(fmaf(ds, q0, -dm), fmaf(ds, q1, -dm));
                }
            } else if constexpr (QType == GGML_Q5_K) {
                const DBlockQ5_K* blk = static_cast<const DBlockQ5_K*>(W) +
                                       size_t(r_abs) * (in_cols >> 8) + (k0 >> 8);
                const uint32_t ib = (k0 >> 5) & 7u;
                const uint32_t g = ib >> 1;
                const bool is_hi = (ib & 1u) != 0u;
                uint8_t sc, mv;
                d_get_scale_min_k4(int(ib), blk->scales, sc, mv);
                const float ds = d_half_to_float(blk->d) * float(sc);
                const float dm = d_half_to_float(blk->dmin) * float(mv);
                const uint8_t* qp = blk->qs + g * 32u + wk;
                const uint8_t* hp = blk->qh + wk;
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const uint8_t b0 = qp[j * 2 + 0], b1 = qp[j * 2 + 1];
                    const uint8_t h0 = hp[j * 2 + 0], h1 = hp[j * 2 + 1];
                    const int q0 = int(is_hi ? (b0 >> 4) : (b0 & 0xFu)) | (((int(h0) >> ib) & 1) << 4);
                    const int q1 = int(is_hi ? (b1 >> 4) : (b1 & 0xFu)) | (((int(h1) >> ib) & 1) << 4);
                    dw2[j] = __floats2half2_rn(fmaf(ds, float(q0), -dm), fmaf(ds, float(q1), -dm));
                }
            } else if constexpr (QType == GGML_Q6_K) {
                const DBlockQ6_K* blk = static_cast<const DBlockQ6_K*>(W) +
                                       size_t(r_abs) * (in_cols >> 8) + (k0 >> 8);
                const float d = d_half_to_float(blk->d);
                const uint32_t n = (k0 >> 7) & 1u;
                const uint32_t q_idx = (k0 >> 5) & 3u;
                const uint8_t* ql = blk->ql + n * 64u + ((q_idx & 1u) ? 32u : 0u) + wk;
                const uint8_t* qh = blk->qh + n * 32u + wk;
                const float dsc = d * float(blk->scales[n * 8u + q_idx * 2u + (wk >> 4)]);
                const uint32_t qh_sh = q_idx * 2u;
                const bool hi_nib = (q_idx >= 2u);
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const uint8_t l0 = ql[j * 2 + 0], l1 = ql[j * 2 + 1];
                    const uint8_t h0 = qh[j * 2 + 0], h1 = qh[j * 2 + 1];
                    const int v0 = (int(hi_nib ? (l0 >> 4) : (l0 & 0xFu)) | (((h0 >> qh_sh) & 3) << 4)) - 32;
                    const int v1 = (int(hi_nib ? (l1 >> 4) : (l1 & 0xFu)) | (((h1 >> qh_sh) & 3) << 4)) - 32;
                    dw2[j] = __floats2half2_rn(dsc * float(v0), dsc * float(v1));
                }
            } else if constexpr (QType == GGML_IQ4_XS) {
                const DBlockIq4Xs* blk = static_cast<const DBlockIq4Xs*>(W) +
                                         size_t(r_abs) * (in_cols >> 8) + (k0 >> 8);
                const uint32_t ib = (k0 >> 5) & 7u;
                const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1u))) & 0xF) |
                               (((blk->scales_h >> (2 * ib)) & 3) << 4);
                const float dl = d_half_to_float(blk->d) * float(ls - 32);
                const uint8_t* qp = blk->qs + ib * 16u;
                const bool hi_half = (wk != 0u);
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const uint8_t q0 = qp[j * 2 + 0];
                    const uint8_t q1 = qp[j * 2 + 1];
                    const int8_t v0 = __ldg(&c_iq4nl[hi_half ? (q0 >> 4) : (q0 & 0xFu)]);
                    const int8_t v1 = __ldg(&c_iq4nl[hi_half ? (q1 >> 4) : (q1 & 0xFu)]);
                    dw2[j] = __floats2half2_rn(dl * float(v0), dl * float(v1));
                }
            } else if constexpr (QType == GGML_IQ3_S) {
                const DBlockIq3S* blk = static_cast<const DBlockIq3S*>(W) +
                                        size_t(r_abs) * (in_cols >> 8) + (k0 >> 8);
                const uint32_t ib32 = (k0 >> 5) & 7u;
                const uint8_t sc_byte = blk->scales[ib32 >> 1];
                const float db = d_half_to_float(blk->d) *
                                 float(1 + 2 * ((ib32 & 1u) ? (sc_byte >> 4) : (sc_byte & 0xFu)));
                const uint8_t qh = blk->qh[ib32];
                const uint8_t* qs = blk->qs + ib32 * 8u;
                const uint32_t l_off = (wk != 0u) ? 2u : 0u;
                __half2* dw2 = reinterpret_cast<__half2*>(dw);
                #pragma unroll
                for (uint32_t ll = 0; ll < 2u; ll++) {
                    const uint32_t l = l_off + ll;
                    const uint8_t sg = blk->signs[ib32 * 4u + l];
                    const uint32_t g1 = __ldg(&c_iq3s_grid[qs[2u * l + 0u] | ((uint32_t(qh) << (8u - 2u * l)) & 256u)]);
                    const uint32_t g2 = __ldg(&c_iq3s_grid[qs[2u * l + 1u] | ((uint32_t(qh) << (7u - 2u * l)) & 256u)]);
                    const float f0 = ((sg & 0x01u) ? -db : db) * float((g1 >>  0) & 0xFFu);
                    const float f1 = ((sg & 0x02u) ? -db : db) * float((g1 >>  8) & 0xFFu);
                    const float f2 = ((sg & 0x04u) ? -db : db) * float((g1 >> 16) & 0xFFu);
                    const float f3 = ((sg & 0x08u) ? -db : db) * float((g1 >> 24) & 0xFFu);
                    const float f4 = ((sg & 0x10u) ? -db : db) * float((g2 >>  0) & 0xFFu);
                    const float f5 = ((sg & 0x20u) ? -db : db) * float((g2 >>  8) & 0xFFu);
                    const float f6 = ((sg & 0x40u) ? -db : db) * float((g2 >> 16) & 0xFFu);
                    const float f7 = ((sg & 0x80u) ? -db : db) * float((g2 >> 24) & 0xFFu);
                    dw2[ll * 4u + 0u] = __floats2half2_rn(f0, f1);
                    dw2[ll * 4u + 1u] = __floats2half2_rn(f2, f3);
                    dw2[ll * 4u + 2u] = __floats2half2_rn(f4, f5);
                    dw2[ll * 4u + 3u] = __floats2half2_rn(f6, f7);
                }
            }
        } else {
            uint4* dst4 = reinterpret_cast<uint4*>(&sW[rx][wk]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // 3. Tensor Core 16x16x16 WMMA across K=0..31 (2 steps of 16)
        fragment<matrix_a, 16, 16, 16, __half, row_major> a;
        fragment<matrix_b, 16, 16, 16, __half, col_major> b;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            load_matrix_sync(a, &sX[0][ks], 40);
            load_matrix_sync(b, &sW[wid * 16u][ks], 40);
            mma_sync(c_frag, a, b, c_frag);
        }
        __syncthreads();
    }

    // 4. Epilogue: write 16x16 warp output tile to Y[B, out_rows]
    store_matrix_sync(&sOut[wid][0][0], c_frag, 16, mem_row_major);
    __syncwarp();
    const uint32_t rn_base = r0 + wid * 16u;
    #pragma unroll
    for (uint32_t idx = lane; idx < 256u; idx += 32u) {
        const uint32_t lm = idx >> 4;
        const uint32_t ln = idx & 15u;
        const uint32_t t = t0 + lm;
        const uint32_t r = rn_base + ln;
        if (t < B && r < out_rows) {
            const float v = scale * sOut[wid][lm][ln];
            float& yref = Y[size_t(t) * out_rows + r];
            yref = add_to_y ? (yref + v) : v;
        }
    }
}

template <uint32_t TB, bool Exact = false>
__global__ void k_gemm_q8_0_dp4a(const DBlockQ8_0* __restrict__ W,
                                 const DBlockQ8_1* __restrict__ x_q8_1,
                                 float* __restrict__ Y,
                                 uint32_t out_rows, uint32_t in_cols,
                                 uint32_t B, bool add_to_y, float scale) {
    const uint32_t row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= out_rows) return;
    const uint32_t t0 = blockIdx.y * TB;
    const uint32_t cur_b = Exact ? TB : min(TB, B - t0);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = in_cols >> 5;
    const uint32_t blk_off = lane >> 3;  // 0..3 (8 lanes per 32-elem Q8_0 block)
    const uint32_t sub = lane & 7u;      // 0..7 (4 int8s per lane)
    const DBlockQ8_0* wr = W + size_t(row) * nb;

    float acc[TB];
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) acc[t] = 0.0f;

    for (uint32_t b = blk_off; b < nb; b += 4u) {
        const float wd = d_half_to_float(wr[b].d);
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(wr[b].qs + sub * 4u);
        const int32_t wv = int32_t(uint32_t(qp[0]) | (uint32_t(qp[1]) << 16));
        #pragma unroll
        for (uint32_t t = 0; t < TB; t++) {
            if (Exact || t < cur_b) {
                const DBlockQ8_1* xb = x_q8_1 + size_t(t0 + t) * nb + b;
                const int32_t idot = __dp4a(wv, xb->qs[sub], 0);
                acc[t] = fmaf(wd * xb->d, float(idot), acc[t]);
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < TB; t++) {
        if (Exact || t < cur_b) {
            const float s = warp_sum(acc[t]);
            if (lane == 0u) {
                float& yref = Y[size_t(t0 + t) * out_rows + row];
                yref = add_to_y ? (yref + scale * s) : (scale * s);
            }
        }
    }
}

// ---- Coalesced INT8 Tensor Core Q4_K MMQ (sm_80+, mma.m16n8k32.s8) ----------
// Eliminates per-weight FP32/FP16 dequantization and 16-row uncoalesced byte
// loads: reads 16B Q4_K headers once per 256-elem superblock and 32B sectors
// (8 lanes x uint32_t) per group, running 2x-faster INT8 Tensor Cores.

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void d_load_q4k_headers_64(
    const DBlockQ4_K* __restrict__ W, uint32_t r0, uint32_t out_rows,
    uint32_t nb, uint32_t b, uint32_t tid,
    float sW_ds[8][64], float sW_dm[8][64]) {
    if (tid < 64u) {
        const uint32_t r_abs = r0 + tid;
        if (r_abs < out_rows) {
            const uint4 hdr = *reinterpret_cast<const uint4*>(W + size_t(r_abs) * nb + b);
            const float d = d_half_to_float(uint16_t(hdr.x & 0xFFFFu));
            const float mn = d_half_to_float(uint16_t(hdr.x >> 16));
            const uint32_t u1 = hdr.y;
            const uint32_t u2 = hdr.z;
            const uint32_t u3 = hdr.w;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; j++) {
                sW_ds[j][tid] = d * float((u1 >> (j * 8u)) & 63u);
                sW_dm[j][tid] = mn * float((u2 >> (j * 8u)) & 63u);
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; k++) {
                const uint32_t a = (u3 >> (k * 8u)) & 0xFFu;
                const uint32_t b1 = (u1 >> (k * 8u)) & 0xFFu;
                const uint32_t c1 = (u2 >> (k * 8u)) & 0xFFu;
                sW_ds[4u + k][tid] = d * float((a & 0xFu) | ((b1 >> 6) << 4));
                sW_dm[4u + k][tid] = mn * float((a >> 4) | ((c1 >> 6) << 4));
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; j++) {
                sW_ds[j][tid] = 0.0f;
                sW_dm[j][tid] = 0.0f;
            }
        }
    }
}

__device__ __forceinline__ void d_load_q4k_qs_group_64(
    const DBlockQ4_K* __restrict__ W, uint32_t r0, uint32_t out_rows,
    uint32_t nb, uint32_t b, uint32_t g, uint32_t tid,
    int8_t sW_lo[64][36], int8_t sW_hi[64][36]) {
    const uint32_t r_sub = tid >> 3;   // 0..15 (16 rows per pass, 8 lanes/row = 32B sector)
    const uint32_t j_sub = tid & 7u;   // 0..7
    const uint32_t off_qs = g * 32u + j_sub * 4u;
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; p++) {
        const uint32_t r_loc = p * 16u + r_sub;
        const uint32_t r_abs = r0 + r_loc;
        uint32_t q4 = 0u;
        if (r_abs < out_rows) {
            q4 = *reinterpret_cast<const uint32_t*>(W[size_t(r_abs) * nb + b].qs + off_qs);
        }
        *reinterpret_cast<uint32_t*>(&sW_lo[r_loc][j_sub * 4u]) = q4 & 0x0F0F0F0Fu;
        *reinterpret_cast<uint32_t*>(&sW_hi[r_loc][j_sub * 4u]) = (q4 >> 4) & 0x0F0F0F0Fu;
    }
}

__device__ __forceinline__ void d_quant_x_tile64_k32(
    const float* __restrict__ X, uint32_t t0, uint32_t B,
    uint32_t in_cols, uint32_t k_sub, uint32_t xm, uint32_t xh,
    int8_t sX[64][36], float* sX_d, float* sX_s) {
    const uint32_t t_abs = t0 + xm;
    float4 v4[4];
    float amax = 0.0f;
    if (t_abs < B) {
        const float4* xp4 = reinterpret_cast<const float4*>(
            X + size_t(t_abs) * in_cols + k_sub + xh);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            v4[j] = xp4[j];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4[j].x), fabsf(v4[j].y)),
                                     fmaxf(fabsf(v4[j].z), fabsf(v4[j].w))));
        }
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    uint32_t* xdst = reinterpret_cast<uint32_t*>(&sX[xm][xh]);
    int qsum = 0;
    float sc = 0.0f;
    if (t_abs < B) {
        sc = amax * (1.0f / 127.0f);
        const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int q0 = max(-127, min(127, __float2int_rn(v4[j].x * inv_sc)));
            const int q1 = max(-127, min(127, __float2int_rn(v4[j].y * inv_sc)));
            const int q2 = max(-127, min(127, __float2int_rn(v4[j].z * inv_sc)));
            const int q3 = max(-127, min(127, __float2int_rn(v4[j].w * inv_sc)));
            qsum += q0 + q1 + q2 + q3;
            xdst[j] = (uint32_t(q0) & 0xFFu) | ((uint32_t(q1) & 0xFFu) << 8) |
                      ((uint32_t(q2) & 0xFFu) << 16) | ((uint32_t(q3) & 0xFFu) << 24);
        }
    } else {
        xdst[0] = 0u; xdst[1] = 0u; xdst[2] = 0u; xdst[3] = 0u;
    }
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
    if (xh == 0u) {
        sX_d[xm] = sc;
        sX_s[xm] = sc * float(qsum);
    }
}
#endif

// 64x64 INT8 Tensor Core Q4_K GEMM for Prefill (B > 16, in_cols % 256 == 0).
__global__ void k_gemm_int8_tc_q4_k(const DBlockQ4_K* __restrict__ W,
                                    const float* __restrict__ X,
                                    float* __restrict__ Y,
                                    uint32_t out_rows, uint32_t in_cols,
                                    uint32_t B, bool add_to_y, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t r0 = blockIdx.x * 64u;
    const uint32_t t0 = blockIdx.y * 64u;
    const uint32_t tid = threadIdx.x;   // 0..127 (4 warps in 2x2 layout)
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wy = wid >> 1;       // 0..1
    const uint32_t wx = wid & 1u;       // 0..1
    const uint32_t gm = lane >> 2;      // 0..7
    const uint32_t tm = lane & 3u;      // 0..3

    __shared__ float sW_ds[8][64];
    __shared__ float sW_dm[8][64];
    alignas(4) __shared__ int8_t sW_lo[64][36];
    alignas(4) __shared__ int8_t sW_hi[64][36];
    alignas(4) __shared__ int8_t sX_lo[64][36];
    alignas(4) __shared__ int8_t sX_hi[64][36];
    __shared__ float sX_d[2][64];
    __shared__ float sX_s[2][64];

    float c[2][4][4];
    #pragma unroll
    for (int m = 0; m < 2; m++)
        #pragma unroll
        for (int n = 0; n < 4; n++)
            #pragma unroll
            for (int e = 0; e < 4; e++) c[m][n][e] = 0.0f;

    const uint32_t nb = in_cols >> 8;
    const uint32_t xm = tid >> 1;          // 0..63
    const uint32_t xh = (tid & 1u) * 16u;  // 0 or 16

    for (uint32_t b = 0u; b < nb; b++) {
        d_load_q4k_headers_64(W, r0, out_rows, nb, b, tid, sW_ds, sW_dm);
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; g++) {
            d_load_q4k_qs_group_64(W, r0, out_rows, nb, b, g, tid, sW_lo, sW_hi);
            const uint32_t k_lo = b * 256u + g * 64u;
            d_quant_x_tile64_k32(X, t0, B, in_cols, k_lo,       xm, xh, sX_lo, sX_d[0], sX_s[0]);
            d_quant_x_tile64_k32(X, t0, B, in_cols, k_lo + 32u, xm, xh, sX_hi, sX_d[1], sX_s[1]);
            __syncthreads();

            const uint32_t ib_lo = g * 2u;
            const uint32_t ib_hi = ib_lo + 1u;

            // Sub-block 0 (low nibbles)
            #pragma unroll
            for (int m = 0; m < 2; m++) {
                const uint32_t m_row = wy * 32u + uint32_t(m) * 16u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX_lo[m_row + gm][tm * 4u]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX_lo[m_row + gm + 8u][tm * 4u]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX_lo[m_row + gm][16u + tm * 4u]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX_lo[m_row + gm + 8u][16u + tm * 4u]);
                const float xd0 = sX_d[0][m_row + gm];
                const float xs0 = sX_s[0][m_row + gm];
                const float xd1 = sX_d[0][m_row + gm + 8u];
                const float xs1 = sX_s[0][m_row + gm + 8u];
                #pragma unroll
                for (int n = 0; n < 4; n++) {
                    const uint32_t n_row = wx * 32u + uint32_t(n) * 8u;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW_lo[n_row + gm][tm * 4u]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW_lo[n_row + gm][16u + tm * 4u]);
                    int32_t d0, d1, d2, d3;
                    d_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    const uint32_t nr0 = n_row + tm * 2u;
                    const float wds0 = sW_ds[ib_lo][nr0],      wdm0 = sW_dm[ib_lo][nr0];
                    const float wds1 = sW_ds[ib_lo][nr0 + 1u], wdm1 = sW_dm[ib_lo][nr0 + 1u];
                    c[m][n][0] = fmaf(float(d0), xd0 * wds0, fmaf(-wdm0, xs0, c[m][n][0]));
                    c[m][n][1] = fmaf(float(d1), xd0 * wds1, fmaf(-wdm1, xs0, c[m][n][1]));
                    c[m][n][2] = fmaf(float(d2), xd1 * wds0, fmaf(-wdm0, xs1, c[m][n][2]));
                    c[m][n][3] = fmaf(float(d3), xd1 * wds1, fmaf(-wdm1, xs1, c[m][n][3]));
                }
            }
            // Sub-block 1 (high nibbles)
            #pragma unroll
            for (int m = 0; m < 2; m++) {
                const uint32_t m_row = wy * 32u + uint32_t(m) * 16u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX_hi[m_row + gm][tm * 4u]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX_hi[m_row + gm + 8u][tm * 4u]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX_hi[m_row + gm][16u + tm * 4u]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX_hi[m_row + gm + 8u][16u + tm * 4u]);
                const float xd0 = sX_d[1][m_row + gm];
                const float xs0 = sX_s[1][m_row + gm];
                const float xd1 = sX_d[1][m_row + gm + 8u];
                const float xs1 = sX_s[1][m_row + gm + 8u];
                #pragma unroll
                for (int n = 0; n < 4; n++) {
                    const uint32_t n_row = wx * 32u + uint32_t(n) * 8u;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW_hi[n_row + gm][tm * 4u]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW_hi[n_row + gm][16u + tm * 4u]);
                    int32_t d0, d1, d2, d3;
                    d_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    const uint32_t nr0 = n_row + tm * 2u;
                    const float wds0 = sW_ds[ib_hi][nr0],      wdm0 = sW_dm[ib_hi][nr0];
                    const float wds1 = sW_ds[ib_hi][nr0 + 1u], wdm1 = sW_dm[ib_hi][nr0 + 1u];
                    c[m][n][0] = fmaf(float(d0), xd0 * wds0, fmaf(-wdm0, xs0, c[m][n][0]));
                    c[m][n][1] = fmaf(float(d1), xd0 * wds1, fmaf(-wdm1, xs0, c[m][n][1]));
                    c[m][n][2] = fmaf(float(d2), xd1 * wds0, fmaf(-wdm0, xs1, c[m][n][2]));
                    c[m][n][3] = fmaf(float(d3), xd1 * wds1, fmaf(-wdm1, xs1, c[m][n][3]));
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < 2; m++) {
        const uint32_t tm0 = t0 + wy * 32u + uint32_t(m) * 16u + gm;
        const uint32_t tm1 = tm0 + 8u;
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            const uint32_t rn0 = r0 + wx * 32u + uint32_t(n) * 8u + tm * 2u;
            const uint32_t rn1 = rn0 + 1u;
            if (tm0 < B) {
                const size_t ybase = size_t(tm0) * out_rows;
                if (rn0 < out_rows) {
                    const float v = scale * c[m][n][0];
                    Y[ybase + rn0] = add_to_y ? (Y[ybase + rn0] + v) : v;
                }
                if (rn1 < out_rows) {
                    const float v = scale * c[m][n][1];
                    Y[ybase + rn1] = add_to_y ? (Y[ybase + rn1] + v) : v;
                }
            }
            if (tm1 < B) {
                const size_t ybase = size_t(tm1) * out_rows;
                if (rn0 < out_rows) {
                    const float v = scale * c[m][n][2];
                    Y[ybase + rn0] = add_to_y ? (Y[ybase + rn0] + v) : v;
                }
                if (rn1 < out_rows) {
                    const float v = scale * c[m][n][3];
                    Y[ybase + rn1] = add_to_y ? (Y[ybase + rn1] + v) : v;
                }
            }
        }
    }
#else
    (void)W; (void)X; (void)Y; (void)out_rows; (void)in_cols; (void)B; (void)add_to_y; (void)scale;
#endif
}

// 16x64 INT8 Tensor Core Q4_K GEMM with pre-quantized Q8_1 X for B = 5..16 (DFlash-2 Verify & Draft).
__global__ void k_gemm_int8_tc_q4_k_m16(const DBlockQ4_K* __restrict__ W,
                                        const DBlockQ8_1* __restrict__ x_q8_1,
                                        float* __restrict__ Y,
                                        uint32_t out_rows, uint32_t in_cols,
                                        uint32_t B, bool add_to_y, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t r0 = blockIdx.x * 64u;
    const uint32_t tid = threadIdx.x;   // 0..127 (4 warps in 1x4 layout)
    const uint32_t wid = tid >> 5;      // 0..3 -> 16 output rows each
    const uint32_t lane = tid & 31u;
    const uint32_t gm = lane >> 2;      // 0..7
    const uint32_t tm = lane & 3u;      // 0..3

    __shared__ float sW_ds[8][64];
    __shared__ float sW_dm[8][64];
    alignas(4) __shared__ int8_t sW_lo[64][36];
    alignas(4) __shared__ int8_t sW_hi[64][36];
    alignas(4) __shared__ int8_t sX_lo[16][36];
    alignas(4) __shared__ int8_t sX_hi[16][36];
    __shared__ float sX_d[2][16];
    __shared__ float sX_s[2][16];

    float c[2][4];
    #pragma unroll
    for (int n = 0; n < 2; n++)
        #pragma unroll
        for (int e = 0; e < 4; e++) c[n][e] = 0.0f;

    const uint32_t nb = in_cols >> 8;
    const uint32_t x_nb = in_cols >> 5;
    const uint32_t x_tok = tid >> 3;   // 0..15
    const uint32_t x_sub = tid & 7u;   // 0..7

    for (uint32_t b = 0u; b < nb; b++) {
        d_load_q4k_headers_64(W, r0, out_rows, nb, b, tid, sW_ds, sW_dm);
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; g++) {
            d_load_q4k_qs_group_64(W, r0, out_rows, nb, b, g, tid, sW_lo, sW_hi);
            const uint32_t ib_lo = g * 2u;
            const uint32_t ib_hi = ib_lo + 1u;

            if (x_tok < B) {
                const DBlockQ8_1* x_lo = x_q8_1 + size_t(x_tok) * x_nb + b * 8u + ib_lo;
                const DBlockQ8_1* x_hi = x_lo + 1;
                *reinterpret_cast<int32_t*>(&sX_lo[x_tok][x_sub * 4u]) = x_lo->qs[x_sub];
                *reinterpret_cast<int32_t*>(&sX_hi[x_tok][x_sub * 4u]) = x_hi->qs[x_sub];
                if (x_sub == 0u) {
                    sX_d[0][x_tok] = x_lo->d;
                    sX_s[0][x_tok] = x_lo->s;
                    sX_d[1][x_tok] = x_hi->d;
                    sX_s[1][x_tok] = x_hi->s;
                }
            } else {
                *reinterpret_cast<int32_t*>(&sX_lo[x_tok][x_sub * 4u]) = 0;
                *reinterpret_cast<int32_t*>(&sX_hi[x_tok][x_sub * 4u]) = 0;
                if (x_sub == 0u) {
                    sX_d[0][x_tok] = 0.0f; sX_s[0][x_tok] = 0.0f;
                    sX_d[1][x_tok] = 0.0f; sX_s[1][x_tok] = 0.0f;
                }
            }
            __syncthreads();

            // Sub-block 0 (low nibbles)
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX_lo[gm][tm * 4u]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX_lo[gm + 8u][tm * 4u]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX_lo[gm][16u + tm * 4u]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX_lo[gm + 8u][16u + tm * 4u]);
                const float xd0 = sX_d[0][gm];
                const float xs0 = sX_s[0][gm];
                const float xd1 = sX_d[0][gm + 8u];
                const float xs1 = sX_s[0][gm + 8u];
                #pragma unroll
                for (int n = 0; n < 2; n++) {
                    const uint32_t n_row = wid * 16u + uint32_t(n) * 8u;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW_lo[n_row + gm][tm * 4u]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW_lo[n_row + gm][16u + tm * 4u]);
                    int32_t d0, d1, d2, d3;
                    d_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    const uint32_t nr0 = n_row + tm * 2u;
                    const float wds0 = sW_ds[ib_lo][nr0],      wdm0 = sW_dm[ib_lo][nr0];
                    const float wds1 = sW_ds[ib_lo][nr0 + 1u], wdm1 = sW_dm[ib_lo][nr0 + 1u];
                    c[n][0] = fmaf(float(d0), xd0 * wds0, fmaf(-wdm0, xs0, c[n][0]));
                    c[n][1] = fmaf(float(d1), xd0 * wds1, fmaf(-wdm1, xs0, c[n][1]));
                    c[n][2] = fmaf(float(d2), xd1 * wds0, fmaf(-wdm0, xs1, c[n][2]));
                    c[n][3] = fmaf(float(d3), xd1 * wds1, fmaf(-wdm1, xs1, c[n][3]));
                }
            }
            // Sub-block 1 (high nibbles)
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX_hi[gm][tm * 4u]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX_hi[gm + 8u][tm * 4u]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX_hi[gm][16u + tm * 4u]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX_hi[gm + 8u][16u + tm * 4u]);
                const float xd0 = sX_d[1][gm];
                const float xs0 = sX_s[1][gm];
                const float xd1 = sX_d[1][gm + 8u];
                const float xs1 = sX_s[1][gm + 8u];
                #pragma unroll
                for (int n = 0; n < 2; n++) {
                    const uint32_t n_row = wid * 16u + uint32_t(n) * 8u;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW_hi[n_row + gm][tm * 4u]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW_hi[n_row + gm][16u + tm * 4u]);
                    int32_t d0, d1, d2, d3;
                    d_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    const uint32_t nr0 = n_row + tm * 2u;
                    const float wds0 = sW_ds[ib_hi][nr0],      wdm0 = sW_dm[ib_hi][nr0];
                    const float wds1 = sW_ds[ib_hi][nr0 + 1u], wdm1 = sW_dm[ib_hi][nr0 + 1u];
                    c[n][0] = fmaf(float(d0), xd0 * wds0, fmaf(-wdm0, xs0, c[n][0]));
                    c[n][1] = fmaf(float(d1), xd0 * wds1, fmaf(-wdm1, xs0, c[n][1]));
                    c[n][2] = fmaf(float(d2), xd1 * wds0, fmaf(-wdm0, xs1, c[n][2]));
                    c[n][3] = fmaf(float(d3), xd1 * wds1, fmaf(-wdm1, xs1, c[n][3]));
                }
            }
            __syncthreads();
        }
    }

    const uint32_t tm0 = gm;
    const uint32_t tm1 = gm + 8u;
    #pragma unroll
    for (int n = 0; n < 2; n++) {
        const uint32_t rn0 = r0 + wid * 16u + uint32_t(n) * 8u + tm * 2u;
        const uint32_t rn1 = rn0 + 1u;
        if (tm0 < B) {
            const size_t ybase = size_t(tm0) * out_rows;
            if (rn0 < out_rows) {
                const float v = scale * c[n][0];
                Y[ybase + rn0] = add_to_y ? (Y[ybase + rn0] + v) : v;
            }
            if (rn1 < out_rows) {
                const float v = scale * c[n][1];
                Y[ybase + rn1] = add_to_y ? (Y[ybase + rn1] + v) : v;
            }
        }
        if (tm1 < B) {
            const size_t ybase = size_t(tm1) * out_rows;
            if (rn0 < out_rows) {
                const float v = scale * c[n][2];
                Y[ybase + rn0] = add_to_y ? (Y[ybase + rn0] + v) : v;
            }
            if (rn1 < out_rows) {
                const float v = scale * c[n][3];
                Y[ybase + rn1] = add_to_y ? (Y[ybase + rn1] + v) : v;
            }
        }
    }
#else
    (void)W; (void)x_q8_1; (void)Y; (void)out_rows; (void)in_cols; (void)B; (void)add_to_y; (void)scale;
#endif
}

void launch_gemm_q(uint32_t ggml_type, const void* d_W, const float* d_X,
                   float* d_Y, uint32_t out_rows, uint32_t in_cols, uint32_t B,
                   cudaStream_t stream, bool add_to_y, float scale) {
    if (B == 0) return;
    if (B == 1) {
        launch_gemv_q(ggml_type, d_W, d_X, d_Y, out_rows, in_cols, stream, add_to_y, scale);
        return;
    }
    if (B > 16u) {
        dim3 wgrid((out_rows + 63u) / 64u, (B + 63u) / 64u);
        if (ggml_type == GGML_Q4_K && (in_cols & 255u) == 0u) {
            k_gemm_int8_tc_q4_k<<<wgrid, 128, 0, stream>>>(
                static_cast<const DBlockQ4_K*>(d_W), d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_Q8_0 && (in_cols & 31u) == 0u) {
            k_gemm_wmma_q<GGML_Q8_0><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_F16 && (in_cols & 31u) == 0u) {
            k_gemm_wmma_q<GGML_F16><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_BF16 && (in_cols & 31u) == 0u) {
            k_gemm_wmma_q<GGML_BF16><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_F32 && (in_cols & 31u) == 0u) {
            k_gemm_wmma_q<GGML_F32><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_Q5_K && (in_cols & 255u) == 0u) {
            k_gemm_wmma_q<GGML_Q5_K><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_Q6_K && (in_cols & 255u) == 0u) {
            k_gemm_wmma_q<GGML_Q6_K><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_IQ4_XS && (in_cols & 255u) == 0u) {
            k_gemm_wmma_q<GGML_IQ4_XS><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_IQ3_S && (in_cols & 255u) == 0u) {
            k_gemm_wmma_q<GGML_IQ3_S><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
    } else if (B >= 5u && B <= 16u && ggml_type == GGML_Q4_K &&
               in_cols <= kX_Q8_1MaxCols && (in_cols & 255u) == 0u) {
        ensure_internal_scratch();
        launch_quantize_q8_1(d_X, g_x_q8_1, in_cols, B, stream);
        dim3 wgrid((out_rows + 63u) / 64u, 1u);
        k_gemm_int8_tc_q4_k_m16<<<wgrid, 128, 0, stream>>>(
            static_cast<const DBlockQ4_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, B, add_to_y, scale);
        return;
    } else if (B >= 9u && B <= 16u) {
        dim3 wgrid((out_rows + 63u) / 64u, 1u);
        if (ggml_type == GGML_Q8_0 && (in_cols & 31u) == 0u) {
            k_gemm_wmma_q_m16<GGML_Q8_0><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_F16 && (in_cols & 31u) == 0u) {
            k_gemm_wmma_q_m16<GGML_F16><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_BF16 && (in_cols & 31u) == 0u) {
            k_gemm_wmma_q_m16<GGML_BF16><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_F32 && (in_cols & 31u) == 0u) {
            k_gemm_wmma_q_m16<GGML_F32><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_Q4_K && (in_cols & 255u) == 0u) {
            k_gemm_wmma_q_m16<GGML_Q4_K><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_Q5_K && (in_cols & 255u) == 0u) {
            k_gemm_wmma_q_m16<GGML_Q5_K><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_Q6_K && (in_cols & 255u) == 0u) {
            k_gemm_wmma_q_m16<GGML_Q6_K><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_IQ4_XS && (in_cols & 255u) == 0u) {
            k_gemm_wmma_q_m16<GGML_IQ4_XS><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        if (ggml_type == GGML_IQ3_S && (in_cols & 255u) == 0u) {
            k_gemm_wmma_q_m16<GGML_IQ3_S><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
    } else if (B >= 5u && B <= 8u && (ggml_type == GGML_IQ4_XS || ggml_type == GGML_IQ3_S) && (in_cols & 255u) == 0u) {
        dim3 wgrid((out_rows + 63u) / 64u, 1u);
        if (ggml_type == GGML_IQ4_XS) {
            k_gemm_wmma_q_m16<GGML_IQ4_XS><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            return;
        }
        k_gemm_wmma_q_m16<GGML_IQ3_S><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
        return;
    }
    const uint32_t gx = (out_rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const uint32_t tpb = kWarpsPerBlock * 32;
    switch (ggml_type) {
        case GGML_Q8_0: {
            if (B >= 2u && B <= 8u && in_cols <= kX_Q8_1MaxCols && (in_cols & 31u) == 0u) {
                ensure_internal_scratch();
                launch_quantize_q8_1(d_X, g_x_q8_1, in_cols, B, stream);
                if (B == 2u) {
                    k_gemm_q8_0_dp4a<2, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ8_0*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 2u, add_to_y, scale);
                } else if (B == 3u) {
                    k_gemm_q8_0_dp4a<3, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ8_0*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 3u, add_to_y, scale);
                } else if (B == 4u) {
                    k_gemm_q8_0_dp4a<4, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ8_0*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 4u, add_to_y, scale);
                } else if (B == 8u) {
                    k_gemm_q8_0_dp4a<8, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ8_0*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 8u, add_to_y, scale);
                } else {
                    k_gemm_q8_0_dp4a<8, false><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ8_0*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, B, add_to_y, scale);
                }
            } else if (B == 2) {
                k_gemm_q8_0<2, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const DBlockQ8_0*>(d_W), d_X, d_Y, out_rows, in_cols, 2, add_to_y, scale);
            } else if (B == 3) {
                k_gemm_q8_0<3, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const DBlockQ8_0*>(d_W), d_X, d_Y, out_rows, in_cols, 3, add_to_y, scale);
            } else if (B == 4) {
                k_gemm_q8_0<4, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const DBlockQ8_0*>(d_W), d_X, d_Y, out_rows, in_cols, 4, add_to_y, scale);
            } else {
                k_gemm_q8_0<16, false><<<dim3(gx, (B + 15) / 16), tpb, 0, stream>>>(
                    static_cast<const DBlockQ8_0*>(d_W), d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            }
            break;
        }
        case GGML_F16: {
            if (B == 2) {
                k_gemm_f16<2, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const uint16_t*>(d_W), d_X, d_Y, out_rows, in_cols, 2, add_to_y, scale);
            } else if (B == 3) {
                k_gemm_f16<3, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const uint16_t*>(d_W), d_X, d_Y, out_rows, in_cols, 3, add_to_y, scale);
            } else if (B == 4) {
                k_gemm_f16<4, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const uint16_t*>(d_W), d_X, d_Y, out_rows, in_cols, 4, add_to_y, scale);
            } else {
                k_gemm_f16<8, false><<<dim3(gx, (B + 7) / 8), tpb, 0, stream>>>(
                    static_cast<const uint16_t*>(d_W), d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            }
            break;
        }
        case GGML_BF16: {
            if (B == 2) {
                k_gemm_bf16<2, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const uint16_t*>(d_W), d_X, d_Y, out_rows, in_cols, 2, add_to_y, scale);
            } else if (B == 3) {
                k_gemm_bf16<3, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const uint16_t*>(d_W), d_X, d_Y, out_rows, in_cols, 3, add_to_y, scale);
            } else if (B == 4) {
                k_gemm_bf16<4, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const uint16_t*>(d_W), d_X, d_Y, out_rows, in_cols, 4, add_to_y, scale);
            } else {
                k_gemm_bf16<16, false><<<dim3(gx, (B + 15) / 16), tpb, 0, stream>>>(
                    static_cast<const uint16_t*>(d_W), d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            }
            break;
        }
        case GGML_F32: {
            if (B == 2) {
                k_gemm_f32<2, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const float*>(d_W), d_X, d_Y, out_rows, in_cols, 2, add_to_y, scale);
            } else if (B == 3) {
                k_gemm_f32<3, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const float*>(d_W), d_X, d_Y, out_rows, in_cols, 3, add_to_y, scale);
            } else if (B == 4) {
                k_gemm_f32<4, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const float*>(d_W), d_X, d_Y, out_rows, in_cols, 4, add_to_y, scale);
            } else {
                k_gemm_f32<8, false><<<dim3(gx, (B + 7) / 8), tpb, 0, stream>>>(
                    static_cast<const float*>(d_W), d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            }
            break;
        }
        case GGML_Q4_K: {
            if (B >= 2u && B <= 8u && in_cols <= kX_Q8_1MaxCols && (in_cols & 255u) == 0u) {
                ensure_internal_scratch();
                launch_quantize_q8_1(d_X, g_x_q8_1, in_cols, B, stream);
                if (B == 2u) {
                    k_gemm_q4_k_dp4a<2, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ4_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 2u, add_to_y, scale);
                } else if (B == 3u) {
                    k_gemm_q4_k_dp4a<3, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ4_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 3u, add_to_y, scale);
                } else if (B == 4u) {
                    k_gemm_q4_k_dp4a<4, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ4_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 4u, add_to_y, scale);
                } else if (B == 8u) {
                    k_gemm_q4_k_dp4a<8, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ4_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 8u, add_to_y, scale);
                } else {
                    k_gemm_q4_k_dp4a<8, false><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ4_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, B, add_to_y, scale);
                }
            } else if (B == 2) {
                k_gemm_q4_k<2, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const DBlockQ4_K*>(d_W), d_X, d_Y, out_rows, in_cols, 2, add_to_y, scale);
            } else if (B == 3) {
                k_gemm_q4_k<3, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const DBlockQ4_K*>(d_W), d_X, d_Y, out_rows, in_cols, 3, add_to_y, scale);
            } else if (B == 4) {
                k_gemm_q4_k<4, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const DBlockQ4_K*>(d_W), d_X, d_Y, out_rows, in_cols, 4, add_to_y, scale);
            } else {
                k_gemm_q4_k<8, false><<<dim3(gx, (B + 7) / 8), tpb, 0, stream>>>(
                    static_cast<const DBlockQ4_K*>(d_W), d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            }
            break;
        }
        case GGML_Q5_K: {
            if (B >= 2u && B <= 8u && in_cols <= kX_Q8_1MaxCols && (in_cols & 255u) == 0u) {
                ensure_internal_scratch();
                launch_quantize_q8_1(d_X, g_x_q8_1, in_cols, B, stream);
                if (B == 2u) {
                    k_gemm_q5_k_dp4a<2, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ5_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 2u, add_to_y, scale);
                } else if (B == 3u) {
                    k_gemm_q5_k_dp4a<3, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ5_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 3u, add_to_y, scale);
                } else if (B == 4u) {
                    k_gemm_q5_k_dp4a<4, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ5_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 4u, add_to_y, scale);
                } else if (B == 8u) {
                    k_gemm_q5_k_dp4a<8, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ5_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 8u, add_to_y, scale);
                } else {
                    k_gemm_q5_k_dp4a<8, false><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ5_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, B, add_to_y, scale);
                }
            } else if (B == 2) {
                k_gemm_q5_k<2, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const DBlockQ5_K*>(d_W), d_X, d_Y, out_rows, in_cols, 2, add_to_y, scale);
            } else if (B == 3) {
                k_gemm_q5_k<3, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const DBlockQ5_K*>(d_W), d_X, d_Y, out_rows, in_cols, 3, add_to_y, scale);
            } else if (B == 4) {
                k_gemm_q5_k<4, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const DBlockQ5_K*>(d_W), d_X, d_Y, out_rows, in_cols, 4, add_to_y, scale);
            } else {
                k_gemm_q5_k<8, false><<<dim3(gx, (B + 7) / 8), tpb, 0, stream>>>(
                    static_cast<const DBlockQ5_K*>(d_W), d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            }
            break;
        }
        case GGML_Q6_K: {
            if (B >= 2u && B <= 8u && in_cols <= kX_Q8_1MaxCols && (in_cols & 255u) == 0u) {
                ensure_internal_scratch();
                launch_quantize_q8_1(d_X, g_x_q8_1, in_cols, B, stream);
                if (B == 2u) {
                    k_gemm_q6_k_dp4a<2, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ6_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 2u, add_to_y, scale);
                } else if (B == 3u) {
                    k_gemm_q6_k_dp4a<3, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ6_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 3u, add_to_y, scale);
                } else if (B == 4u) {
                    k_gemm_q6_k_dp4a<4, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ6_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 4u, add_to_y, scale);
                } else if (B == 8u) {
                    k_gemm_q6_k_dp4a<8, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ6_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, 8u, add_to_y, scale);
                } else {
                    k_gemm_q6_k_dp4a<8, false><<<dim3(gx, 1), tpb, 0, stream>>>(
                        static_cast<const DBlockQ6_K*>(d_W), g_x_q8_1, d_Y, out_rows, in_cols, B, add_to_y, scale);
                }
            } else if (B == 2) {
                k_gemm_q6_k<2, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const DBlockQ6_K*>(d_W), d_X, d_Y, out_rows, in_cols, 2, add_to_y, scale);
            } else if (B == 3) {
                k_gemm_q6_k<3, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const DBlockQ6_K*>(d_W), d_X, d_Y, out_rows, in_cols, 3, add_to_y, scale);
            } else if (B == 4) {
                k_gemm_q6_k<4, true><<<dim3(gx, 1), tpb, 0, stream>>>(
                    static_cast<const DBlockQ6_K*>(d_W), d_X, d_Y, out_rows, in_cols, 4, add_to_y, scale);
            } else {
                k_gemm_q6_k<8, false><<<dim3(gx, (B + 7) / 8), tpb, 0, stream>>>(
                    static_cast<const DBlockQ6_K*>(d_W), d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
            }
            break;
        }
        default: {
            for (uint32_t t = 0; t < B; t++) {
                launch_gemv_q(ggml_type, d_W, d_X + size_t(t) * in_cols,
                              d_Y + size_t(t) * out_rows, out_rows, in_cols, stream, add_to_y, scale);
            }
            break;
        }
    }
}

__global__ void k_dequant_rows_iq4_nl(const uint8_t* __restrict__ table, size_t row_b,
                                      const int32_t* __restrict__ tok_ids,
                                      float* __restrict__ out, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const auto* src = reinterpret_cast<const DBlockIq4Nl*>(table + size_t(tok_ids[t]) * row_b);
    const uint32_t b = i >> 5;
    const uint32_t r = i & 31;
    const float d = d_half_to_float(src[b].d);
    const uint8_t q = src[b].qs[r & 15];
    const int8_t v = c_iq4nl[r < 16 ? (q & 0xF) : (q >> 4)];
    out[size_t(t) * hidden + i] = d * float(v);
}

__global__ void k_dequant_rows_q4_k(const uint8_t* __restrict__ table, size_t row_b,
                                    const int32_t* __restrict__ tok_ids,
                                    float* __restrict__ out, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const auto* src = reinterpret_cast<const DBlockQ4_K*>(table + size_t(tok_ids[t]) * row_b);
    const uint32_t b = i >> 8;
    const uint32_t r = i & 255u;
    const uint32_t g = r >> 6;
    const uint32_t in_g = r & 63u;
    const bool is_hi = (in_g >= 32u);
    const uint32_t ib = g * 2u + (is_hi ? 1u : 0u);
    uint8_t sc, mv;
    d_get_scale_min_k4(int(ib), src[b].scales, sc, mv);
    const float ds = d_half_to_float(src[b].d) * float(sc);
    const float dm = d_half_to_float(src[b].dmin) * float(mv);
    const uint8_t q = src[b].qs[g * 32u + (in_g & 31u)];
    const float v = float(is_hi ? (q >> 4) : (q & 0xFu));
    out[size_t(t) * hidden + i] = fmaf(ds, v, -dm);
}

__global__ void k_dequant_rows_q5_k(const uint8_t* __restrict__ table, size_t row_b,
                                    const int32_t* __restrict__ tok_ids,
                                    float* __restrict__ out, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const auto* src = reinterpret_cast<const DBlockQ5_K*>(table + size_t(tok_ids[t]) * row_b);
    const uint32_t b = i >> 8;
    const uint32_t r = i & 255u;
    const uint32_t g = r >> 6;
    const uint32_t in_g = r & 63u;
    const bool is_hi = (in_g >= 32u);
    const uint32_t lane = in_g & 31u;
    const uint32_t ib = g * 2u + (is_hi ? 1u : 0u);
    uint8_t sc, mv;
    d_get_scale_min_k4(int(ib), src[b].scales, sc, mv);
    const float ds = d_half_to_float(src[b].d) * float(sc);
    const float dm = d_half_to_float(src[b].dmin) * float(mv);
    const uint8_t q = src[b].qs[g * 32u + lane];
    const uint8_t h = src[b].qh[lane];
    const int qv = int(is_hi ? (q >> 4) : (q & 0xFu)) | (((int(h) >> ib) & 1) << 4);
    out[size_t(t) * hidden + i] = fmaf(ds, float(qv), -dm);
}

__global__ void k_dequant_rows_q6_k(const uint8_t* __restrict__ table, size_t row_b,
                                    const int32_t* __restrict__ tok_ids,
                                    float* __restrict__ out, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const auto* src = reinterpret_cast<const DBlockQ6_K*>(table + size_t(tok_ids[t]) * row_b);
    const uint32_t b = i >> 8;
    const uint32_t r = i & 255u;
    const uint32_t n = r >> 7;
    const uint32_t in_n = r & 127u;
    const uint32_t q_idx = in_n >> 5;
    const uint32_t lane = in_n & 31u;
    const uint8_t l = src[b].ql[n * 64u + ((q_idx & 1u) ? 32u : 0u) + lane];
    const uint8_t h = src[b].qh[n * 32u + lane];
    const int v = (int((q_idx >= 2u) ? (l >> 4) : (l & 0xFu)) | (((h >> (q_idx * 2u)) & 3) << 4)) - 32;
    const float dsc = d_half_to_float(src[b].d) * float(src[b].scales[n * 8u + q_idx * 2u + (lane >> 4)]);
    out[size_t(t) * hidden + i] = dsc * float(v);
}

__global__ void k_dequant_rows_iq4_xs(const uint8_t* __restrict__ table, size_t row_b,
                                      const int32_t* __restrict__ tok_ids,
                                      float* __restrict__ out, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const auto* src = reinterpret_cast<const DBlockIq4Xs*>(table + size_t(tok_ids[t]) * row_b);
    const uint32_t b = i >> 8;
    const uint32_t r = i & 255u;
    const uint32_t ib = r >> 5;
    const uint32_t in_ib = r & 31u;
    const int ls = ((src[b].scales_l[ib >> 1] >> (4 * (ib & 1u))) & 0xF) |
                   (((src[b].scales_h >> (2 * ib)) & 3) << 4);
    const float dl = d_half_to_float(src[b].d) * float(ls - 32);
    const uint8_t q = src[b].qs[ib * 16u + (in_ib & 15u)];
    const int8_t v = __ldg(&c_iq4nl[in_ib < 16u ? (q & 0xFu) : (q >> 4)]);
    out[size_t(t) * hidden + i] = dl * float(v);
}

__global__ void k_dequant_rows_q8_0(const uint8_t* __restrict__ table, size_t row_b,
                                    const int32_t* __restrict__ tok_ids,
                                    float* __restrict__ out, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const auto* src = reinterpret_cast<const DBlockQ8_0*>(table + size_t(tok_ids[t]) * row_b);
    out[size_t(t) * hidden + i] = d_half_to_float(src[i >> 5].d) * float(src[i >> 5].qs[i & 31u]);
}

__global__ void k_dequant_rows_bf16(const uint8_t* __restrict__ table, size_t row_b,
                                    const int32_t* __restrict__ tok_ids,
                                    float* __restrict__ out, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const auto* src = reinterpret_cast<const uint16_t*>(table + size_t(tok_ids[t]) * row_b);
    out[size_t(t) * hidden + i] = d_bf16_to_float(src[i]);
}

__global__ void k_dequant_rows_f16(const uint8_t* __restrict__ table, size_t row_b,
                                   const int32_t* __restrict__ tok_ids,
                                   float* __restrict__ out, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const auto* src = reinterpret_cast<const uint16_t*>(table + size_t(tok_ids[t]) * row_b);
    out[size_t(t) * hidden + i] = d_half_to_float(src[i]);
}

__global__ void k_dequant_rows_f32(const uint8_t* __restrict__ table, size_t row_b,
                                   const int32_t* __restrict__ tok_ids,
                                   float* __restrict__ out, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const auto* src = reinterpret_cast<const float*>(table + size_t(tok_ids[t]) * row_b);
    out[size_t(t) * hidden + i] = src[i];
}

void launch_dequant_rows_batch(uint32_t ggml_type, const void* d_table,
                               const int32_t* d_tok_ids, float* d_out,
                               uint32_t hidden, uint32_t B, cudaStream_t stream) {
    if (B == 0u || hidden == 0u) return;
    const size_t rb = row_nbytes(ggml_type, hidden);
    dim3 grid((hidden + 255u) / 256u, B);
    switch (ggml_type) {
        case GGML_IQ4_NL:
            k_dequant_rows_iq4_nl<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(d_table), rb, d_tok_ids, d_out, hidden);
            break;
        case GGML_Q4_K:
            k_dequant_rows_q4_k<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(d_table), rb, d_tok_ids, d_out, hidden);
            break;
        case GGML_Q5_K:
            k_dequant_rows_q5_k<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(d_table), rb, d_tok_ids, d_out, hidden);
            break;
        case GGML_Q6_K:
            k_dequant_rows_q6_k<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(d_table), rb, d_tok_ids, d_out, hidden);
            break;
        case GGML_IQ4_XS:
            k_dequant_rows_iq4_xs<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(d_table), rb, d_tok_ids, d_out, hidden);
            break;
        case GGML_Q8_0:
            k_dequant_rows_q8_0<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(d_table), rb, d_tok_ids, d_out, hidden);
            break;
        case GGML_BF16:
            k_dequant_rows_bf16<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(d_table), rb, d_tok_ids, d_out, hidden);
            break;
        case GGML_F16:
            k_dequant_rows_f16<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(d_table), rb, d_tok_ids, d_out, hidden);
            break;
        case GGML_F32:
            k_dequant_rows_f32<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(d_table), rb, d_tok_ids, d_out, hidden);
            break;
        default:
            F8_CHECK(false, "launch_dequant_rows_batch: unsupported ggml_type");
    }
}


}  // namespace f8::cu
