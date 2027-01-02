#include "ops/cuda/cuda_common.cuh"

namespace f8::cu {
namespace {

constexpr float kDenseLog2E = 1.4426950408889634f;
constexpr uint32_t kDenseTileK = 16u;
constexpr uint32_t kDenseHeadDim = 128u;
constexpr uint32_t kDenseBlksPerHead = kDenseHeadDim >> 5;  // 4 blocks of 32

__device__ __forceinline__ int32_t d_dense_q4_0_unpack4(const uint8_t* qs, uint32_t sub) {
    const uint32_t j0 = (sub & 3u) * 4u;
    const uint32_t sh = (sub >= 4u) ? 4u : 0u;
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(qs + j0);
    const uint32_t raw = uint32_t(p16[0]) | (uint32_t(p16[1]) << 16);
    const uint32_t v = (raw >> sh) & 0x0F0F0F0Fu;
    // Branch-free signed int8 subtract-8 mapping nibbles [0..15] to [-8..7].
    return int32_t((v & 0x07070707u) | (((~v) & 0x08080808u) * 0x1Fu));
}

__device__ __forceinline__ int32_t d_dense_q8_0_unpack4(const int8_t* qs, uint32_t sub) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(qs + sub * 4u);
    return int32_t(uint32_t(p16[0]) | (uint32_t(p16[1]) << 16));
}

__device__ __forceinline__ float d_dense_q4_0_val(const DBlockQ4_0& blk, uint32_t dj) {
    const uint8_t b = blk.qs[dj & 15u];
    const int q = int((dj < 16u) ? (b & 0xFu) : (b >> 4)) - 8;
    return d_half_to_float(blk.d) * float(q);
}

__device__ __forceinline__ float d_dense_q8_0_val(const DBlockQ8_0& blk, uint32_t dj) {
    return d_half_to_float(blk.d) * float(blk.qs[dj]);
}

template <bool IsQ4Kv>
__device__ __forceinline__ void d_load_kv_chunk(
    const void* __restrict__ cache,
    uint32_t slot, uint32_t kh, uint32_t n_kv_heads,
    uint32_t db, uint32_t sub,
    int32_t& out_w, float& out_d) {
    const size_t blk_off = (size_t(slot) * n_kv_heads + kh) * kDenseBlksPerHead + db;
    if constexpr (IsQ4Kv) {
        const DBlockQ4_0* blk = static_cast<const DBlockQ4_0*>(cache) + blk_off;
        out_w = d_dense_q4_0_unpack4(blk->qs, sub);
        out_d = d_half_to_float(blk->d);
    } else {
        const DBlockQ8_0* blk = static_cast<const DBlockQ8_0*>(cache) + blk_off;
        out_w = d_dense_q8_0_unpack4(blk->qs, sub);
        out_d = d_half_to_float(blk->d);
    }
}

__device__ __forceinline__ uint32_t d_ring_slot(uint32_t base_slot, uint32_t off,
                                                uint32_t ring_cap) {
    const uint32_t s = base_slot + off;
    if (ring_cap >= kDenseTileK) {
        return (s < ring_cap) ? s : (s - ring_cap);
    }
    return s % ring_cap;
}

template <bool IsQ4Kv>
__device__ __forceinline__ void d_store_kv_warp(float v, uint32_t lane,
                                                uint8_t* dst_row, uint32_t blk_idx) {
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    if constexpr (IsQ4Kv) {
        // Matches k_quantize_q4_0 in cuda_gdn_hc.cu and quantize_row_q4_0_cpu bit-for-bit.
        const float d = amax / 7.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const uint32_t q = uint32_t(max(0, min(15, __float2int_rn(v * id) + 8)));
        const uint32_t q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);
        DBlockQ4_0* dst = reinterpret_cast<DBlockQ4_0*>(dst_row) + blk_idx;
        if (lane == 0u) {
            dst->d = d_float_to_half(d);
        }
        if (lane < 16u) {
            dst->qs[lane] = uint8_t((q & 0xFu) | ((q_hi & 0xFu) << 4));
        }
    } else {
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        DBlockQ8_0* dst = reinterpret_cast<DBlockQ8_0*>(dst_row) + blk_idx;
        if (lane == 0u) {
            dst->d = d_float_to_half(d);
        }
        const int q = max(-127, min(127, __float2int_rn(v * id)));
        dst->qs[lane] = int8_t(q);
    }
}

__device__ __forceinline__ float d_block_sum_safe(float v, float* smem) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t nwarps = (blockDim.x + 31u) >> 5;
    v = warp_sum(v);
    if (lane == 0u) smem[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0u) {
        out = (lane < nwarps) ? smem[lane] : 0.0f;
        out = warp_sum(out);
    }
    return out;
}

__device__ __forceinline__ float4 d_unpack_i8x4(uint32_t w) {
    return make_float4(float(int8_t(w & 0xFFu)),
                       float(int8_t((w >> 8) & 0xFFu)),
                       float(int8_t((w >> 16) & 0xFFu)),
                       float(int8_t((w >> 24) & 0xFFu)));
}

__device__ __forceinline__ float d_dot_d128_fp32(const float4 q, const float4 k, float kd) {
    float s = fmaf(q.x, k.x, fmaf(q.y, k.y, fmaf(q.z, k.z, q.w * k.w)));
    // Reduce within each 8-lane (32-element) quantization block before applying kd.
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
    s *= kd;
    // Reduce across the 4 quantization blocks spanning head_dim = 128.
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
    return s;
}

// ---- 1. RMSNorm (supports optional weight and in-place d_out == d_in) ------

__global__ void k_rmsnorm_v4(const float* in, const float* __restrict__ weight,
                             float* out, uint32_t hidden, float eps) {
    const uint32_t row = blockIdx.x;
    const uint32_t n4 = hidden >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(in + size_t(row) * hidden);
    const float4* w4 = weight ? reinterpret_cast<const float4*>(weight) : nullptr;
    float4* y4 = reinterpret_cast<float4*>(out + size_t(row) * hidden);

    __shared__ float smem[32];
    __shared__ float s_inv;

    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = x4[i];
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
    }
    const float tot = block_sum(sq, smem);
    if (threadIdx.x == 0u) s_inv = rsqrtf(tot / float(hidden) + eps);
    __syncthreads();

    const float inv = s_inv;
    if (w4) {
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            const float4 nw = w4[i];
            y4[i] = make_float4(v.x * inv * nw.x, v.y * inv * nw.y,
                                v.z * inv * nw.z, v.w * inv * nw.w);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            y4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
    }
}

__global__ void k_rmsnorm_scalar(const float* in, const float* __restrict__ weight,
                                 float* out, uint32_t hidden, float eps) {
    const uint32_t row = blockIdx.x;
    const float* x = in + size_t(row) * hidden;
    float* y = out + size_t(row) * hidden;

    __shared__ float smem[32];
    __shared__ float s_inv;

    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = x[i];
        sq = fmaf(v, v, sq);
    }
    const float tot = block_sum(sq, smem);
    if (threadIdx.x == 0u) s_inv = rsqrtf(tot / float(hidden) + eps);
    __syncthreads();

    const float inv = s_inv;
    if (weight) {
        for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
            y[i] = x[i] * inv * weight[i];
        }
    } else {
        for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
            y[i] = x[i] * inv;
        }
    }
}

// ---- 2. Fused Muse-Glimmer Q/K RMSNorm + NORM RoPE + KV Quantize & Store ----

template <bool IsSwa, bool IsQ4Kv>
__global__ void k_muse_qk_norm_rope_kv_store_d128(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    uint32_t start_pos_val,
    const uint32_t* __restrict__ d_pos_ptr,
    uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t ring_cap, double rope_theta, float rms_eps) {
    const uint32_t b = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;   // 0..127 (4 warps = 4 KV quant blocks)
    const uint32_t blk = d >> 5;      // 0..3
    const uint32_t lane = d & 31u;    // 0..31

    const uint32_t pos = (d_pos_ptr ? *d_pos_ptr : start_pos_val) + t;
    const uint32_t slot = IsSwa ? (pos % ring_cap) : pos;
    constexpr size_t kBlkBytes = IsQ4Kv ? sizeof(DBlockQ4_0) : sizeof(DBlockQ8_0);
    const size_t kv_row_bytes = size_t(n_kv_heads) * kDenseBlksPerHead * kBlkBytes;

    __shared__ float smem[32];
    __shared__ float s_inv;

    if (b < n_heads) {
        float* q_row = q + (size_t(t) * n_heads + b) * kDenseHeadDim;
        float val = q_row[d];
        const float sq = block_sum(val * val, smem);
        if (d == 0u) s_inv = rsqrtf(sq * (1.0f / float(kDenseHeadDim)) + rms_eps);
        __syncthreads();
        val *= s_inv;
        if (q_norm) val *= q_norm[d];
        if constexpr (IsSwa) {
            const float partner = __shfl_xor_sync(0xFFFFFFFFu, val, 1);
            float cs, sn;
            d_rope_sincos(int32_t(pos), d >> 1, kDenseHeadDim, rope_theta, cs, sn);
            val = ((d & 1u) == 0u) ? (val * cs - partner * sn) : (partner * sn + val * cs);
        }
        q_row[d] = val;
    } else if (b < n_heads + n_kv_heads) {
        const uint32_t kh = b - n_heads;
        float* k_row = k + (size_t(t) * n_kv_heads + kh) * kDenseHeadDim;
        float val = k_row[d];
        const float sq = block_sum(val * val, smem);
        if (d == 0u) s_inv = rsqrtf(sq * (1.0f / float(kDenseHeadDim)) + rms_eps);
        __syncthreads();
        val *= s_inv;
        if (k_norm) val *= k_norm[d];
        if constexpr (IsSwa) {
            const float partner = __shfl_xor_sync(0xFFFFFFFFu, val, 1);
            float cs, sn;
            d_rope_sincos(int32_t(pos), d >> 1, kDenseHeadDim, rope_theta, cs, sn);
            val = ((d & 1u) == 0u) ? (val * cs - partner * sn) : (partner * sn + val * cs);
        }
        k_row[d] = val;
        if (k_cache) {
            d_store_kv_warp<IsQ4Kv>(
                val, lane, k_cache + size_t(slot) * kv_row_bytes, kh * kDenseBlksPerHead + blk);
        }
    } else {
        const uint32_t vh = b - (n_heads + n_kv_heads);
        if (vh >= n_kv_heads || !v_cache) return;
        const float val = v_in[(size_t(t) * n_kv_heads + vh) * kDenseHeadDim + d];
        d_store_kv_warp<IsQ4Kv>(
            val, lane, v_cache + size_t(slot) * kv_row_bytes, vh * kDenseBlksPerHead + blk);
    }
}

__global__ void k_muse_qk_norm_rope_generic(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    uint32_t start_pos_val,
    const uint32_t* __restrict__ d_pos_ptr,
    uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t head_dim, bool is_swa, double rope_theta, float rms_eps) {
    const uint32_t b = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t pos = (d_pos_ptr ? *d_pos_ptr : start_pos_val) + t;

    float* row = nullptr;
    const float* nw = nullptr;
    if (b < n_heads) {
        row = q + (size_t(t) * n_heads + b) * head_dim;
        nw = q_norm;
    } else {
        const uint32_t kh = b - n_heads;
        if (kh >= n_kv_heads) return;
        row = k + (size_t(t) * n_kv_heads + kh) * head_dim;
        nw = k_norm;
    }

    __shared__ float smem[32];
    __shared__ float s_inv;

    float sq = 0.0f;
    for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
        const float val = row[i];
        sq = fmaf(val, val, sq);
    }
    const float tot = d_block_sum_safe(sq, smem);
    if (tid == 0u) s_inv = rsqrtf(tot / float(head_dim) + rms_eps);
    __syncthreads();

    const float inv = s_inv;
    for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
        float val = row[i] * inv;
        if (nw) val *= nw[i];
        row[i] = val;
    }
    if (is_swa) {
        __syncthreads();
        const uint32_t half = head_dim >> 1;
        for (uint32_t p = tid; p < half; p += blockDim.x) {
            float cs, sn;
            d_rope_sincos(int32_t(pos), p, head_dim, rope_theta, cs, sn);
            const float x0 = row[2u * p];
            const float x1 = row[2u * p + 1u];
            row[2u * p] = x0 * cs - x1 * sn;
            row[2u * p + 1u] = x0 * sn + x1 * cs;
        }
    }
}

template <bool IsSwa, bool IsQ4Kv>
__global__ void k_muse_kv_store_generic(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    uint32_t start_pos_val,
    const uint32_t* __restrict__ d_pos_ptr,
    uint32_t kv_dim, uint32_t ring_cap) {
    const uint32_t blk = blockIdx.x;
    const uint32_t y = blockIdx.y;
    const uint32_t n_blks = kv_dim >> 5;
    const uint32_t B_twice = gridDim.y;
    const uint32_t B_half = B_twice >> 1;
    const bool is_v = (y >= B_half);
    const uint32_t t = is_v ? (y - B_half) : y;
    const uint32_t lane = threadIdx.x;  // 0..31

    uint8_t* cache = is_v ? v_cache : k_cache;
    if (!cache) return;
    const uint32_t pos = (d_pos_ptr ? *d_pos_ptr : start_pos_val) + t;
    const uint32_t slot = IsSwa ? (pos % ring_cap) : pos;
    constexpr size_t kBlkBytes = IsQ4Kv ? sizeof(DBlockQ4_0) : sizeof(DBlockQ8_0);
    const size_t kv_row_bytes = size_t(n_blks) * kBlkBytes;
    const float* src = (is_v ? v_in : k_in) + size_t(t) * kv_dim + size_t(blk) * 32u;
    d_store_kv_warp<IsQ4Kv>(src[lane], lane, cache + size_t(slot) * kv_row_bytes, blk);
}

// ---- 3. GQA-Grouped Split-K Flash-Decoding (head_dim == 128) ----------------

template <bool IsSwa, bool IsQ4Kv, uint32_t Gqa, uint32_t NWarps>
__global__ void k_muse_attn_decode_d128_gqa(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ part_acc,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    uint32_t start_pos_val,
    const uint32_t* __restrict__ d_pos_ptr,
    uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t sliding_window, uint32_t ring_cap) {
    static_assert(Gqa % NWarps == 0u, "Gqa must be divisible by NWarps");
    constexpr uint32_t QPerWarp = Gqa / NWarps;
    constexpr uint32_t SubTile = 8u;

    const uint32_t kh = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t db = lane >> 3;      // 0..3
    const uint32_t sub = lane & 7u;     // 0..7
    const uint32_t d4 = lane * 4u;      // 0..124

    const uint32_t q_pos = (d_pos_ptr ? *d_pos_ptr : start_pos_val) + t;
    const uint32_t k_end = q_pos + 1u;
    const uint32_t k_start = (IsSwa && (k_end > sliding_window)) ? (k_end - sliding_window) : 0u;
    const uint32_t n_keys = (k_end > k_start) ? (k_end - k_start) : 0u;
    const uint32_t chunk = (n_keys + kGqaSplits - 1u) / kGqaSplits;
    const uint32_t j0 = k_start + sp * chunk;
    const uint32_t j1 = (j0 < k_end) ? min(j0 + chunk, k_end) : k_end;

    const uint32_t h_base = kh * Gqa + wid * QPerWarp;
    if (j0 >= j1) {
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t qi = 0u; qi < QPerWarp; qi++) {
                const uint32_t idx = (t * n_heads + h_base + qi) * kGqaSplits + sp;
                part_m[idx] = -1e30f;
                part_l[idx] = 0.0f;
            }
        }
        return;
    }

    const float inv_s = rsqrtf(float(kDenseHeadDim)) * kDenseLog2E;
    float4 qv[QPerWarp];
    float4 acc[QPerWarp];
    float m_run[QPerWarp];
    float l_run[QPerWarp];
    #pragma unroll
    for (uint32_t qi = 0u; qi < QPerWarp; qi++) {
        const size_t q_off = (size_t(t) * n_heads + h_base + qi) * kDenseHeadDim + d4;
        const float4 raw_q = *reinterpret_cast<const float4*>(q + q_off);
        qv[qi] = make_float4(raw_q.x * inv_s, raw_q.y * inv_s, raw_q.z * inv_s, raw_q.w * inv_s);
        acc[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_run[qi] = -1e30f;
        l_run[qi] = 0.0f;
    }

    __shared__ int32_t sh_k[kDenseTileK][32];
    __shared__ float sh_kd[kDenseTileK][4];
    __shared__ int32_t sh_v[kDenseTileK][32];
    __shared__ float sh_vd[kDenseTileK][4];

    for (uint32_t jb = j0; jb < j1; jb += kDenseTileK) {
        const uint32_t cnt = min(kDenseTileK, j1 - jb);
        const uint32_t slot_base = IsSwa ? (jb % ring_cap) : jb;

        if constexpr (NWarps == 8u) {
            if (cnt == kDenseTileK) {
                const uint32_t s0 = IsSwa ? d_ring_slot(slot_base, wid, ring_cap) : (jb + wid);
                const uint32_t s1 = IsSwa ? d_ring_slot(slot_base, wid + 8u, ring_cap) : (jb + wid + 8u);
                int32_t kw0, kw1, vw0, vw1;
                float kd0, kd1, vd0, vd1;
                d_load_kv_chunk<IsQ4Kv>(k_cache, s0, kh, n_kv_heads, db, sub, kw0, kd0);
                d_load_kv_chunk<IsQ4Kv>(v_cache, s0, kh, n_kv_heads, db, sub, vw0, vd0);
                d_load_kv_chunk<IsQ4Kv>(k_cache, s1, kh, n_kv_heads, db, sub, kw1, kd1);
                d_load_kv_chunk<IsQ4Kv>(v_cache, s1, kh, n_kv_heads, db, sub, vw1, vd1);
                sh_k[wid][lane] = kw0;
                sh_v[wid][lane] = vw0;
                sh_k[wid + 8u][lane] = kw1;
                sh_v[wid + 8u][lane] = vw1;
                if (sub == 0u) {
                    sh_kd[wid][db] = kd0;
                    sh_vd[wid][db] = vd0;
                    sh_kd[wid + 8u][db] = kd1;
                    sh_vd[wid + 8u][db] = vd1;
                }
            } else {
                if (wid < cnt) {
                    const uint32_t s0 = IsSwa ? d_ring_slot(slot_base, wid, ring_cap) : (jb + wid);
                    int32_t kw0, vw0;
                    float kd0, vd0;
                    d_load_kv_chunk<IsQ4Kv>(k_cache, s0, kh, n_kv_heads, db, sub, kw0, kd0);
                    d_load_kv_chunk<IsQ4Kv>(v_cache, s0, kh, n_kv_heads, db, sub, vw0, vd0);
                    sh_k[wid][lane] = kw0;
                    sh_v[wid][lane] = vw0;
                    if (sub == 0u) {
                        sh_kd[wid][db] = kd0;
                        sh_vd[wid][db] = vd0;
                    }
                }
                if (wid + 8u < cnt) {
                    const uint32_t s1 = IsSwa ? d_ring_slot(slot_base, wid + 8u, ring_cap) : (jb + wid + 8u);
                    int32_t kw1, vw1;
                    float kd1, vd1;
                    d_load_kv_chunk<IsQ4Kv>(k_cache, s1, kh, n_kv_heads, db, sub, kw1, kd1);
                    d_load_kv_chunk<IsQ4Kv>(v_cache, s1, kh, n_kv_heads, db, sub, vw1, vd1);
                    sh_k[wid + 8u][lane] = kw1;
                    sh_v[wid + 8u][lane] = vw1;
                    if (sub == 0u) {
                        sh_kd[wid + 8u][db] = kd1;
                        sh_vd[wid + 8u][db] = vd1;
                    }
                }
            }
        } else {
            for (uint32_t tk = wid; tk < cnt; tk += NWarps) {
                const uint32_t s = IsSwa ? d_ring_slot(slot_base, tk, ring_cap) : (jb + tk);
                int32_t kw, vw;
                float kd, vd;
                d_load_kv_chunk<IsQ4Kv>(k_cache, s, kh, n_kv_heads, db, sub, kw, kd);
                d_load_kv_chunk<IsQ4Kv>(v_cache, s, kh, n_kv_heads, db, sub, vw, vd);
                sh_k[tk][lane] = kw;
                sh_v[tk][lane] = vw;
                if (sub == 0u) {
                    sh_kd[tk][db] = kd;
                    sh_vd[tk][db] = vd;
                }
            }
        }
        __syncthreads();

        for (uint32_t tk0 = 0u; tk0 < cnt; tk0 += SubTile) {
            const uint32_t sub_cnt = min(SubTile, cnt - tk0);
            float sc[QPerWarp][SubTile];
            float m_tile[QPerWarp];
            #pragma unroll
            for (uint32_t qi = 0u; qi < QPerWarp; qi++) m_tile[qi] = m_run[qi];

            for (uint32_t k = 0u; k < sub_cnt; k++) {
                const float4 kf = d_unpack_i8x4(uint32_t(sh_k[tk0 + k][lane]));
                const float kd = sh_kd[tk0 + k][db];
                #pragma unroll
                for (uint32_t qi = 0u; qi < QPerWarp; qi++) {
                    const float dot = d_dot_d128_fp32(qv[qi], kf, kd);
                    sc[qi][k] = dot;
                    m_tile[qi] = fmaxf(m_tile[qi], dot);
                }
            }

            #pragma unroll
            for (uint32_t qi = 0u; qi < QPerWarp; qi++) {
                const float alpha = (l_run[qi] > 0.0f) ? exp2f(m_run[qi] - m_tile[qi]) : 0.0f;
                acc[qi].x *= alpha;
                acc[qi].y *= alpha;
                acc[qi].z *= alpha;
                acc[qi].w *= alpha;
                l_run[qi] *= alpha;
                m_run[qi] = m_tile[qi];
                for (uint32_t k = 0u; k < sub_cnt; k++) {
                    const float p = exp2f(sc[qi][k] - m_tile[qi]);
                    sc[qi][k] = p;
                    l_run[qi] += p;
                }
            }

            for (uint32_t k = 0u; k < sub_cnt; k++) {
                const float4 vf = d_unpack_i8x4(uint32_t(sh_v[tk0 + k][lane]));
                const float vd = sh_vd[tk0 + k][db];
                #pragma unroll
                for (uint32_t qi = 0u; qi < QPerWarp; qi++) {
                    const float pv = sc[qi][k] * vd;
                    acc[qi].x = fmaf(pv, vf.x, acc[qi].x);
                    acc[qi].y = fmaf(pv, vf.y, acc[qi].y);
                    acc[qi].z = fmaf(pv, vf.z, acc[qi].z);
                    acc[qi].w = fmaf(pv, vf.w, acc[qi].w);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t qi = 0u; qi < QPerWarp; qi++) {
        const uint32_t idx = (t * n_heads + h_base + qi) * kGqaSplits + sp;
        *reinterpret_cast<float4*>(part_acc + size_t(idx) * kDenseHeadDim + d4) = acc[qi];
        if (lane == 0u) {
            part_m[idx] = m_run[qi];
            part_l[idx] = l_run[qi];
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t d_f2_to_h2_clamped(float a, float b) {
    const float ca = fminf(fmaxf(a, -65504.0f), 65504.0f);
    const float cb = fminf(fmaxf(b, -65504.0f), 65504.0f);
    const __half2 h = __floats2half2_rn(ca, cb);
    uint32_t u = 0u;
    memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ uint32_t d_f2_to_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    uint32_t u = 0u;
    memcpy(&u, &h, 4);
    return u;
}
#endif

// Tensor Core (mma.m16n8k16.f32.f16) Batch-Shared Split-K Flash-Decoding for GQA=16, head_dim=128.
// Each warp owns 1 token's 16 GQA heads (exact M=16 MMA tile!); all NWarps share ONE SMEM K/V tile,
// cutting long-context (32K-256K) HBM KV cache reads by 8x for DFlash-2 B=16 verification!
template <bool IsSwa, bool IsQ4Kv, uint32_t NWarps>
__global__ void k_muse_attn_decode_d128_gqa16_tc(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ part_acc,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    uint32_t B,
    uint32_t start_pos_val,
    const uint32_t* __restrict__ d_pos_ptr,
    uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t sliding_window, uint32_t ring_cap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NWarps == 4u || NWarps == 8u, "NWarps must be 4 or 8");
    const uint32_t kh = blockIdx.x;
    const uint32_t t0 = blockIdx.y * NWarps;
    const uint32_t sp = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gm = lane >> 2;      // 0..7
    const uint32_t tm = lane & 3u;      // 0..3
    const uint32_t db = lane >> 3;      // 0..3
    const uint32_t sub = lane & 7u;     // 0..7
    const uint32_t d4 = lane * 4u;      // 0..124

    const uint32_t cnt_t = min(NWarps, B - t0);
    const uint32_t t_tok = t0 + wid;
    const bool valid_t = (t_tok < B);

    const uint32_t start_pos = d_pos_ptr ? *d_pos_ptr : start_pos_val;
    const uint32_t q_pos_min = start_pos + t0;
    const uint32_t q_pos_max = start_pos + t0 + cnt_t - 1u;
    const uint32_t k_min_all = (IsSwa && (q_pos_min + 1u > sliding_window))
        ? (q_pos_min + 1u - sliding_window) : 0u;
    const uint32_t k_max_all = q_pos_max + 1u;
    const uint32_t n_keys = (k_max_all > k_min_all) ? (k_max_all - k_min_all) : 0u;
    const uint32_t chunk = (n_keys + kGqaSplits - 1u) / kGqaSplits;
    const uint32_t j0 = k_min_all + sp * chunk;
    const uint32_t j1 = (j0 < k_max_all) ? min(j0 + chunk, k_max_all) : k_max_all;

    if (j0 >= j1) {
        if (valid_t && lane < 16u) {
            const uint32_t idx = (t_tok * n_heads + kh * 16u + lane) * kGqaSplits + sp;
            part_m[idx] = -1e30f;
            part_l[idx] = 0.0f;
        }
        return;
    }

    alignas(16) __shared__ uint16_t sQ[NWarps][16][136];
    alignas(16) __shared__ uint16_t sK[16][136];
    alignas(16) __shared__ uint16_t sV_T[128][24];

    if (valid_t) {
        #pragma unroll
        for (uint32_t h = 0u; h < 16u; h++) {
            const size_t q_off = (size_t(t_tok) * n_heads + kh * 16u + h) * kDenseHeadDim + d4;
            const float4 raw_q = *reinterpret_cast<const float4*>(q + q_off);
            uint2 qh;
            qh.x = d_f2_to_h2_clamped(raw_q.x, raw_q.y);
            qh.y = d_f2_to_h2_clamped(raw_q.z, raw_q.w);
            *reinterpret_cast<uint2*>(&sQ[wid][h][d4]) = qh;
        }
    }

    const uint32_t q_pos_t = start_pos + t_tok;
    const uint32_t k_start_t = (IsSwa && (q_pos_t + 1u > sliding_window))
        ? (q_pos_t + 1u - sliding_window) : 0u;
    const float inv_s = rsqrtf(float(kDenseHeadDim)) * kDenseLog2E;

    float o[16][4];
    #pragma unroll
    for (int n = 0; n < 16; n++) {
        o[n][0] = 0.0f; o[n][1] = 0.0f; o[n][2] = 0.0f; o[n][3] = 0.0f;
    }
    float m_run0 = -1e30f, m_run1 = -1e30f;
    float l_run0 = 0.0f, l_run1 = 0.0f;

    for (uint32_t jb = j0; jb < j1; jb += 16u) {
        const uint32_t cnt = min(16u, j1 - jb);
        const uint32_t slot_base = IsSwa ? (jb % ring_cap) : jb;

        #pragma unroll
        for (uint32_t tk = wid; tk < 16u; tk += NWarps) {
            if (tk < cnt) {
                const uint32_t s = IsSwa ? d_ring_slot(slot_base, tk, ring_cap) : (jb + tk);
                int32_t kw, vw;
                float kd, vd;
                d_load_kv_chunk<IsQ4Kv>(k_cache, s, kh, n_kv_heads, db, sub, kw, kd);
                d_load_kv_chunk<IsQ4Kv>(v_cache, s, kh, n_kv_heads, db, sub, vw, vd);
                const float4 kf = d_unpack_i8x4(uint32_t(kw));
                uint2 kh2;
                kh2.x = d_f2_to_h2(kf.x * kd, kf.y * kd);
                kh2.y = d_f2_to_h2(kf.z * kd, kf.w * kd);
                *reinterpret_cast<uint2*>(&sK[tk][d4]) = kh2;

                const float4 vf = d_unpack_i8x4(uint32_t(vw));
                sV_T[d4 + 0u][tk] = d_float_to_half(vf.x * vd);
                sV_T[d4 + 1u][tk] = d_float_to_half(vf.y * vd);
                sV_T[d4 + 2u][tk] = d_float_to_half(vf.z * vd);
                sV_T[d4 + 3u][tk] = d_float_to_half(vf.w * vd);
            } else {
                *reinterpret_cast<uint2*>(&sK[tk][d4]) = make_uint2(0u, 0u);
                sV_T[d4 + 0u][tk] = 0u;
                sV_T[d4 + 1u][tk] = 0u;
                sV_T[d4 + 2u][tk] = 0u;
                sV_T[d4 + 3u][tk] = 0u;
            }
        }
        __syncthreads();

        if (valid_t && jb <= q_pos_t && (jb + cnt) > k_start_t) {
            float sc00 = 0.0f, sc01 = 0.0f, sc02 = 0.0f, sc03 = 0.0f;
            float sc10 = 0.0f, sc11 = 0.0f, sc12 = 0.0f, sc13 = 0.0f;
            #pragma unroll
            for (uint32_t k16 = 0u; k16 < 128u; k16 += 16u) {
                const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&sQ[wid][gm][k16 + tm * 2u]);
                const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&sQ[wid][gm + 8u][k16 + tm * 2u]);
                const uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&sQ[wid][gm][k16 + 8u + tm * 2u]);
                const uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&sQ[wid][gm + 8u][k16 + 8u + tm * 2u]);
                const uint32_t kb0_0 = *reinterpret_cast<const uint32_t*>(&sK[gm][k16 + tm * 2u]);
                const uint32_t kb1_0 = *reinterpret_cast<const uint32_t*>(&sK[gm][k16 + 8u + tm * 2u]);
                const uint32_t kb0_1 = *reinterpret_cast<const uint32_t*>(&sK[gm + 8u][k16 + tm * 2u]);
                const uint32_t kb1_1 = *reinterpret_cast<const uint32_t*>(&sK[gm + 8u][k16 + 8u + tm * 2u]);
                d_mma_m16n8k16_f16_acc(sc00, sc01, sc02, sc03, qa0, qa1, qa2, qa3, kb0_0, kb1_0);
                d_mma_m16n8k16_f16_acc(sc10, sc11, sc12, sc13, qa0, qa1, qa2, qa3, kb0_1, kb1_1);
            }

            const uint32_t k0 = tm * 2u;
            const uint32_t k1 = k0 + 1u;
            const uint32_t k2 = 8u + k0;
            const uint32_t k3 = 8u + k1;
            const uint32_t kp0 = jb + k0;
            const uint32_t kp1 = jb + k1;
            const uint32_t kp2 = jb + k2;
            const uint32_t kp3 = jb + k3;
            const bool v0 = (k0 < cnt) && (kp0 >= k_start_t) && (kp0 <= q_pos_t);
            const bool v1 = (k1 < cnt) && (kp1 >= k_start_t) && (kp1 <= q_pos_t);
            const bool v2 = (k2 < cnt) && (kp2 >= k_start_t) && (kp2 <= q_pos_t);
            const bool v3 = (k3 < cnt) && (kp3 >= k_start_t) && (kp3 <= q_pos_t);

            sc00 = v0 ? (sc00 * inv_s) : -1e30f;
            sc01 = v1 ? (sc01 * inv_s) : -1e30f;
            sc02 = v0 ? (sc02 * inv_s) : -1e30f;
            sc03 = v1 ? (sc03 * inv_s) : -1e30f;
            sc10 = v2 ? (sc10 * inv_s) : -1e30f;
            sc11 = v3 ? (sc11 * inv_s) : -1e30f;
            sc12 = v2 ? (sc12 * inv_s) : -1e30f;
            sc13 = v3 ? (sc13 * inv_s) : -1e30f;

            float m0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc10, sc11));
            m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 1));
            m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 2));

            float m1 = fmaxf(fmaxf(sc02, sc03), fmaxf(sc12, sc13));
            m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 2));

            float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
            const float m_new0 = fmaxf(m_run0, m0);
            if (m_new0 > -1e29f) {
                const float alpha0 = (l_run0 > 0.0f) ? exp2f(m_run0 - m_new0) : 0.0f;
                p00 = v0 ? exp2f(sc00 - m_new0) : 0.0f;
                p01 = v1 ? exp2f(sc01 - m_new0) : 0.0f;
                p10 = v2 ? exp2f(sc10 - m_new0) : 0.0f;
                p11 = v3 ? exp2f(sc11 - m_new0) : 0.0f;
                float lt0 = (p00 + p01) + (p10 + p11);
                lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
                lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
                l_run0 = fmaf(l_run0, alpha0, lt0);
                m_run0 = m_new0;
                #pragma unroll
                for (int n = 0; n < 16; n++) {
                    o[n][0] *= alpha0;
                    o[n][1] *= alpha0;
                }
            }

            float p02 = 0.0f, p03 = 0.0f, p12 = 0.0f, p13 = 0.0f;
            const float m_new1 = fmaxf(m_run1, m1);
            if (m_new1 > -1e29f) {
                const float alpha1 = (l_run1 > 0.0f) ? exp2f(m_run1 - m_new1) : 0.0f;
                p02 = v0 ? exp2f(sc02 - m_new1) : 0.0f;
                p03 = v1 ? exp2f(sc03 - m_new1) : 0.0f;
                p12 = v2 ? exp2f(sc12 - m_new1) : 0.0f;
                p13 = v3 ? exp2f(sc13 - m_new1) : 0.0f;
                float lt1 = (p02 + p03) + (p12 + p13);
                lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
                lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
                l_run1 = fmaf(l_run1, alpha1, lt1);
                m_run1 = m_new1;
                #pragma unroll
                for (int n = 0; n < 16; n++) {
                    o[n][2] *= alpha1;
                    o[n][3] *= alpha1;
                }
            }

            const uint32_t pa0 = d_f2_to_h2(p00, p01);
            const uint32_t pa1 = d_f2_to_h2(p02, p03);
            const uint32_t pa2 = d_f2_to_h2(p10, p11);
            const uint32_t pa3 = d_f2_to_h2(p12, p13);
            #pragma unroll
            for (int n = 0; n < 16; n++) {
                const uint32_t dr = uint32_t(n) * 8u + gm;
                const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sV_T[dr][tm * 2u]);
                const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sV_T[dr][8u + tm * 2u]);
                d_mma_m16n8k16_f16_acc(o[n][0], o[n][1], o[n][2], o[n][3],
                                       pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
        __syncthreads();
    }

    if (valid_t) {
        const uint32_t idx0 = (t_tok * n_heads + kh * 16u + gm) * kGqaSplits + sp;
        const uint32_t idx1 = (t_tok * n_heads + kh * 16u + gm + 8u) * kGqaSplits + sp;
        #pragma unroll
        for (int n = 0; n < 16; n++) {
            const uint32_t dc = uint32_t(n) * 8u + tm * 2u;
            *reinterpret_cast<float2*>(part_acc + size_t(idx0) * kDenseHeadDim + dc) = make_float2(o[n][0], o[n][1]);
            *reinterpret_cast<float2*>(part_acc + size_t(idx1) * kDenseHeadDim + dc) = make_float2(o[n][2], o[n][3]);
        }
        if (tm == 0u) {
            part_m[idx0] = m_run0;
            part_l[idx0] = l_run0;
            part_m[idx1] = m_run1;
            part_l[idx1] = l_run1;
        }
    }
#else
    (void)q; (void)k_cache; (void)v_cache; (void)part_acc; (void)part_m; (void)part_l;
    (void)B; (void)start_pos_val; (void)d_pos_ptr; (void)n_heads; (void)n_kv_heads;
    (void)sliding_window; (void)ring_cap;
#endif
}

// B=1 Tensor Core Split-K Flash-Decoding (GQA=16, head_dim=128): 4 warps split K independently
// with ZERO __syncthreads() in the K-loop, then merge in SMEM into part_acc/part_m/part_l!
template <bool IsSwa, bool IsQ4Kv>
__global__ void k_muse_attn_decode_d128_gqa16_tc_b1(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ part_acc,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    uint32_t start_pos_val,
    const uint32_t* __restrict__ d_pos_ptr,
    uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t sliding_window, uint32_t ring_cap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t kh = blockIdx.x;
    const uint32_t sp = blockIdx.z;
    const uint32_t tid = threadIdx.x;   // 0..127 (4 warps)
    const uint32_t wid = tid >> 5;      // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t gm = lane >> 2;
    const uint32_t tm = lane & 3u;
    const uint32_t db = lane >> 3;
    const uint32_t sub = lane & 7u;
    const uint32_t d4 = lane * 4u;

    const uint32_t q_pos = (d_pos_ptr ? *d_pos_ptr : start_pos_val);
    const uint32_t k_end = q_pos + 1u;
    const uint32_t k_start = (IsSwa && (k_end > sliding_window)) ? (k_end - sliding_window) : 0u;
    const uint32_t n_keys = (k_end > k_start) ? (k_end - k_start) : 0u;
    const uint32_t chunk = (n_keys + kGqaSplits - 1u) / kGqaSplits;
    const uint32_t j0 = k_start + sp * chunk;
    const uint32_t j1 = (j0 < k_end) ? min(j0 + chunk, k_end) : k_end;

    if (j0 >= j1) {
        if (wid == 0u && lane < 16u) {
            const uint32_t idx = (kh * 16u + lane) * kGqaSplits + sp;
            part_m[idx] = -1e30f;
            part_l[idx] = 0.0f;
        }
        return;
    }

    alignas(16) __shared__ uint16_t sQ[16][136];
    union SharedScratch {
        struct {
            alignas(16) uint16_t sK[4][16][136];
            alignas(16) uint16_t sV_T[4][128][24];
        } kv;
        struct {
            alignas(16) float o[4][16][128];
            float m[4][16];
            float l[4][16];
        } red;
    };
    __shared__ SharedScratch sh;

    // 4 warps cooperatively load all 16 Q heads into sQ
    #pragma unroll
    for (uint32_t h = wid; h < 16u; h += 4u) {
        const size_t q_off = size_t(kh * 16u + h) * kDenseHeadDim + d4;
        const float4 raw_q = *reinterpret_cast<const float4*>(q + q_off);
        uint2 qh;
        qh.x = d_f2_to_h2_clamped(raw_q.x, raw_q.y);
        qh.y = d_f2_to_h2_clamped(raw_q.z, raw_q.w);
        *reinterpret_cast<uint2*>(&sQ[h][d4]) = qh;
    }
    __syncthreads();

    const uint32_t sub_n = j1 - j0;
    const uint32_t sub_chunk = (sub_n + 3u) >> 2;
    const uint32_t wj0 = j0 + wid * sub_chunk;
    const uint32_t wj1 = (wj0 < j1) ? min(wj0 + sub_chunk, j1) : j1;
    const float inv_s = rsqrtf(float(kDenseHeadDim)) * kDenseLog2E;

    float o[16][4];
    #pragma unroll
    for (int n = 0; n < 16; n++) {
        o[n][0] = 0.0f; o[n][1] = 0.0f; o[n][2] = 0.0f; o[n][3] = 0.0f;
    }
    float m_run0 = -1e30f, m_run1 = -1e30f;
    float l_run0 = 0.0f, l_run1 = 0.0f;

    for (uint32_t jb = wj0; jb < wj1; jb += 16u) {
        const uint32_t cnt = min(16u, wj1 - jb);
        const uint32_t slot_base = IsSwa ? (jb % ring_cap) : jb;
        for (uint32_t tk = 0u; tk < 16u; tk++) {
            if (tk < cnt) {
                const uint32_t s = IsSwa ? d_ring_slot(slot_base, tk, ring_cap) : (jb + tk);
                int32_t kw, vw;
                float kd, vd;
                d_load_kv_chunk<IsQ4Kv>(k_cache, s, kh, n_kv_heads, db, sub, kw, kd);
                d_load_kv_chunk<IsQ4Kv>(v_cache, s, kh, n_kv_heads, db, sub, vw, vd);
                const float4 kf = d_unpack_i8x4(uint32_t(kw));
                uint2 kh2;
                kh2.x = d_f2_to_h2(kf.x * kd, kf.y * kd);
                kh2.y = d_f2_to_h2(kf.z * kd, kf.w * kd);
                *reinterpret_cast<uint2*>(&sh.kv.sK[wid][tk][d4]) = kh2;

                const float4 vf = d_unpack_i8x4(uint32_t(vw));
                sh.kv.sV_T[wid][d4 + 0u][tk] = d_float_to_half(vf.x * vd);
                sh.kv.sV_T[wid][d4 + 1u][tk] = d_float_to_half(vf.y * vd);
                sh.kv.sV_T[wid][d4 + 2u][tk] = d_float_to_half(vf.z * vd);
                sh.kv.sV_T[wid][d4 + 3u][tk] = d_float_to_half(vf.w * vd);
            } else {
                *reinterpret_cast<uint2*>(&sh.kv.sK[wid][tk][d4]) = make_uint2(0u, 0u);
                sh.kv.sV_T[wid][d4 + 0u][tk] = 0u;
                sh.kv.sV_T[wid][d4 + 1u][tk] = 0u;
                sh.kv.sV_T[wid][d4 + 2u][tk] = 0u;
                sh.kv.sV_T[wid][d4 + 3u][tk] = 0u;
            }
        }
        __syncwarp();

        float sc00 = 0.0f, sc01 = 0.0f, sc02 = 0.0f, sc03 = 0.0f;
        float sc10 = 0.0f, sc11 = 0.0f, sc12 = 0.0f, sc13 = 0.0f;
        #pragma unroll
        for (uint32_t k16 = 0u; k16 < 128u; k16 += 16u) {
            const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&sQ[gm][k16 + tm * 2u]);
            const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&sQ[gm + 8u][k16 + tm * 2u]);
            const uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&sQ[gm][k16 + 8u + tm * 2u]);
            const uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&sQ[gm + 8u][k16 + 8u + tm * 2u]);
            const uint32_t kb0_0 = *reinterpret_cast<const uint32_t*>(&sh.kv.sK[wid][gm][k16 + tm * 2u]);
            const uint32_t kb1_0 = *reinterpret_cast<const uint32_t*>(&sh.kv.sK[wid][gm][k16 + 8u + tm * 2u]);
            const uint32_t kb0_1 = *reinterpret_cast<const uint32_t*>(&sh.kv.sK[wid][gm + 8u][k16 + tm * 2u]);
            const uint32_t kb1_1 = *reinterpret_cast<const uint32_t*>(&sh.kv.sK[wid][gm + 8u][k16 + 8u + tm * 2u]);
            d_mma_m16n8k16_f16_acc(sc00, sc01, sc02, sc03, qa0, qa1, qa2, qa3, kb0_0, kb1_0);
            d_mma_m16n8k16_f16_acc(sc10, sc11, sc12, sc13, qa0, qa1, qa2, qa3, kb0_1, kb1_1);
        }

        const bool v0 = (tm * 2u) < cnt;
        const bool v1 = (tm * 2u + 1u) < cnt;
        const bool v2 = (8u + tm * 2u) < cnt;
        const bool v3 = (8u + tm * 2u + 1u) < cnt;
        sc00 = v0 ? (sc00 * inv_s) : -1e30f;
        sc01 = v1 ? (sc01 * inv_s) : -1e30f;
        sc02 = v0 ? (sc02 * inv_s) : -1e30f;
        sc03 = v1 ? (sc03 * inv_s) : -1e30f;
        sc10 = v2 ? (sc10 * inv_s) : -1e30f;
        sc11 = v3 ? (sc11 * inv_s) : -1e30f;
        sc12 = v2 ? (sc12 * inv_s) : -1e30f;
        sc13 = v3 ? (sc13 * inv_s) : -1e30f;

        float m0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc10, sc11));
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 2));
        float m1 = fmaxf(fmaxf(sc02, sc03), fmaxf(sc12, sc13));
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 2));

        const float m_new0 = fmaxf(m_run0, m0);
        const float alpha0 = (l_run0 > 0.0f) ? exp2f(m_run0 - m_new0) : 0.0f;
        const float p00 = v0 ? exp2f(sc00 - m_new0) : 0.0f;
        const float p01 = v1 ? exp2f(sc01 - m_new0) : 0.0f;
        const float p10 = v2 ? exp2f(sc10 - m_new0) : 0.0f;
        const float p11 = v3 ? exp2f(sc11 - m_new0) : 0.0f;
        float lt0 = (p00 + p01) + (p10 + p11);
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
        l_run0 = fmaf(l_run0, alpha0, lt0);
        m_run0 = m_new0;

        const float m_new1 = fmaxf(m_run1, m1);
        const float alpha1 = (l_run1 > 0.0f) ? exp2f(m_run1 - m_new1) : 0.0f;
        const float p02 = v0 ? exp2f(sc02 - m_new1) : 0.0f;
        const float p03 = v1 ? exp2f(sc03 - m_new1) : 0.0f;
        const float p12 = v2 ? exp2f(sc12 - m_new1) : 0.0f;
        const float p13 = v3 ? exp2f(sc13 - m_new1) : 0.0f;
        float lt1 = (p02 + p03) + (p12 + p13);
        lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
        lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
        l_run1 = fmaf(l_run1, alpha1, lt1);
        m_run1 = m_new1;

        const uint32_t pa0 = d_f2_to_h2(p00, p01);
        const uint32_t pa1 = d_f2_to_h2(p02, p03);
        const uint32_t pa2 = d_f2_to_h2(p10, p11);
        const uint32_t pa3 = d_f2_to_h2(p12, p13);
        #pragma unroll
        for (int n = 0; n < 16; n++) {
            o[n][0] *= alpha0; o[n][1] *= alpha0;
            o[n][2] *= alpha1; o[n][3] *= alpha1;
            const uint32_t dr = uint32_t(n) * 8u + gm;
            const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sh.kv.sV_T[wid][dr][tm * 2u]);
            const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sh.kv.sV_T[wid][dr][8u + tm * 2u]);
            d_mma_m16n8k16_f16_acc(o[n][0], o[n][1], o[n][2], o[n][3],
                                   pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncwarp();
    }

    // Merge the 4 warp partial results in shared memory union
    __syncthreads();
    #pragma unroll
    for (int n = 0; n < 16; n++) {
        const uint32_t dc = uint32_t(n) * 8u + tm * 2u;
        *reinterpret_cast<float2*>(&sh.red.o[wid][gm][dc]) = make_float2(o[n][0], o[n][1]);
        *reinterpret_cast<float2*>(&sh.red.o[wid][gm + 8u][dc]) = make_float2(o[n][2], o[n][3]);
    }
    if (tm == 0u) {
        sh.red.m[wid][gm] = m_run0;
        sh.red.l[wid][gm] = l_run0;
        sh.red.m[wid][gm + 8u] = m_run1;
        sh.red.l[wid][gm + 8u] = l_run1;
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t h = wid; h < 16u; h += 4u) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            if (sh.red.l[w][h] > 0.0f) m_all = fmaxf(m_all, sh.red.m[w][h]);
        }
        float l_all = 0.0f;
        float4 acc4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            const float lw = sh.red.l[w][h];
            if (lw > 0.0f) {
                const float sc = exp2f(sh.red.m[w][h] - m_all);
                l_all = fmaf(lw, sc, l_all);
                const float4 ow = *reinterpret_cast<const float4*>(&sh.red.o[w][h][d4]);
                acc4.x = fmaf(ow.x, sc, acc4.x);
                acc4.y = fmaf(ow.y, sc, acc4.y);
                acc4.z = fmaf(ow.z, sc, acc4.z);
                acc4.w = fmaf(ow.w, sc, acc4.w);
            }
        }
        const uint32_t idx = (kh * 16u + h) * kGqaSplits + sp;
        *reinterpret_cast<float4*>(part_acc + size_t(idx) * kDenseHeadDim + d4) = acc4;
        if (lane == 0u) {
            part_m[idx] = m_all;
            part_l[idx] = l_all;
        }
    }
#else
    (void)q; (void)k_cache; (void)v_cache; (void)part_acc; (void)part_m; (void)part_l;
    (void)start_pos_val; (void)d_pos_ptr; (void)n_heads; (void)n_kv_heads;
    (void)sliding_window; (void)ring_cap;
#endif
}

__global__ void k_muse_attn_decode_d128_reduce(
    const float* __restrict__ part_acc,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ gate,
    float* __restrict__ att,
    uint32_t n_heads) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x;  // 0..31 (4 elems/lane = 128)
    const uint32_t d4 = lane * 4u;
    const uint32_t base = (t * n_heads + h) * kGqaSplits;
    __shared__ float sh_w[kGqaSplits];

    const float lp = (lane < kGqaSplits) ? part_l[base + lane] : 0.0f;
    const float mp = (lp > 0.0f) ? part_m[base + lane] : -1e30f;
    float m_all = mp;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m_all = fmaxf(m_all, __shfl_xor_sync(0xFFFFFFFFu, m_all, off));
    }
    const float w = (lp > 0.0f) ? exp2f(mp - m_all) : 0.0f;
    if (lane < kGqaSplits) sh_w[lane] = w;
    float l_all = lp * w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        l_all += __shfl_xor_sync(0xFFFFFFFFu, l_all, off);
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    __syncwarp();

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (uint32_t sp = 0u; sp < kGqaSplits; sp++) {
        const float sw = sh_w[sp];
        if (sw > 0.0f) {
            const float4 p = *reinterpret_cast<const float4*>(
                part_acc + size_t(base + sp) * kDenseHeadDim + d4);
            acc.x = fmaf(p.x, sw, acc.x);
            acc.y = fmaf(p.y, sw, acc.y);
            acc.z = fmaf(p.z, sw, acc.z);
            acc.w = fmaf(p.w, sw, acc.w);
        }
    }

    float4 out = make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);
    const size_t off = (size_t(t) * n_heads + h) * kDenseHeadDim + d4;
    if (gate) {
        const float4 gv = *reinterpret_cast<const float4*>(gate + off);
        out.x *= d_sigmoid(gv.x);
        out.y *= d_sigmoid(gv.y);
        out.z *= d_sigmoid(gv.z);
        out.w *= d_sigmoid(gv.w);
    }
    *reinterpret_cast<float4*>(att + off) = out;
}

// Generic Split-K fallback for non-128 head_dim or non-power-of-2 GQA ratios.
template <bool IsSwa, bool IsQ4Kv>
__global__ void k_muse_attn_decode_generic_splitk(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ part_acc,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    uint32_t start_pos_val,
    const uint32_t* __restrict__ d_pos_ptr,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t sliding_window, uint32_t ring_cap) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    const uint32_t d = threadIdx.x;
    const bool valid_d = (d < head_dim);

    const uint32_t q_pos = (d_pos_ptr ? *d_pos_ptr : start_pos_val) + t;
    const uint32_t k_end = q_pos + 1u;
    const uint32_t k_start = (IsSwa && (k_end > sliding_window)) ? (k_end - sliding_window) : 0u;
    const uint32_t n_keys = (k_end > k_start) ? (k_end - k_start) : 0u;
    const uint32_t chunk = (n_keys + kGqaSplits - 1u) / kGqaSplits;
    const uint32_t j0 = k_start + sp * chunk;
    const uint32_t j1 = (j0 < k_end) ? min(j0 + chunk, k_end) : k_end;

    const uint32_t idx = (t * n_heads + h) * kGqaSplits + sp;
    if (j0 >= j1) {
        if (d == 0u) {
            part_m[idx] = -1e30f;
            part_l[idx] = 0.0f;
        }
        return;
    }

    const uint32_t gqa = n_heads / n_kv_heads;
    const uint32_t kh = h / gqa;
    const uint32_t blk_per_head = head_dim >> 5;
    const uint32_t kv_blks_per_tok = n_kv_heads * blk_per_head;
    const uint32_t db = d >> 5;
    const uint32_t dj = d & 31u;
    const float inv_s = rsqrtf(float(head_dim)) * kDenseLog2E;
    const float qd = valid_d ? (q[(size_t(t) * n_heads + h) * head_dim + d] * inv_s) : 0.0f;

    __shared__ float smem[32];
    __shared__ float s_score;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    uint32_t slot = IsSwa ? (j0 % ring_cap) : j0;

    for (uint32_t kp = j0; kp < j1; kp++) {
        float prod = 0.0f;
        if (valid_d) {
            const size_t blk_off = size_t(slot) * kv_blks_per_tok + kh * blk_per_head + db;
            const float kd = IsQ4Kv
                ? d_dense_q4_0_val(static_cast<const DBlockQ4_0*>(k_cache)[blk_off], dj)
                : d_dense_q8_0_val(static_cast<const DBlockQ8_0*>(k_cache)[blk_off], dj);
            prod = qd * kd;
        }
        const float sc = d_block_sum_safe(prod, smem);
        if (d == 0u) s_score = sc;
        __syncthreads();
        const float s = s_score;

        const float m_new = fmaxf(m_max, s);
        const float alpha = (l_sum > 0.0f) ? exp2f(m_max - m_new) : 0.0f;
        const float p = exp2f(s - m_new);
        if (valid_d) {
            const size_t blk_off = size_t(slot) * kv_blks_per_tok + kh * blk_per_head + db;
            const float vd = IsQ4Kv
                ? d_dense_q4_0_val(static_cast<const DBlockQ4_0*>(v_cache)[blk_off], dj)
                : d_dense_q8_0_val(static_cast<const DBlockQ8_0*>(v_cache)[blk_off], dj);
            acc = fmaf(p, vd, acc * alpha);
        }
        l_sum = fmaf(l_sum, alpha, p);
        m_max = m_new;
        if constexpr (IsSwa) {
            slot++;
            if (slot == ring_cap) slot = 0u;
        } else {
            slot++;
        }
    }

    if (valid_d) part_acc[size_t(idx) * head_dim + d] = acc;
    if (d == 0u) {
        part_m[idx] = m_max;
        part_l[idx] = l_sum;
    }
}

__global__ void k_muse_attn_decode_generic_reduce(
    const float* __restrict__ part_acc,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ gate,
    float* __restrict__ att,
    uint32_t n_heads, uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (d >= head_dim) return;
    const uint32_t base = (t * n_heads + h) * kGqaSplits;
    float m_all = -1e30f;
    #pragma unroll
    for (uint32_t sp = 0u; sp < kGqaSplits; sp++) {
        if (part_l[base + sp] > 0.0f) m_all = fmaxf(m_all, part_m[base + sp]);
    }
    float l_all = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t sp = 0u; sp < kGqaSplits; sp++) {
        const float lp = part_l[base + sp];
        if (lp > 0.0f) {
            const float w = exp2f(part_m[base + sp] - m_all);
            l_all += lp * w;
            acc = fmaf(part_acc[size_t(base + sp) * head_dim + d], w, acc);
        }
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    const size_t off = (size_t(t) * n_heads + h) * head_dim + d;
    float out = acc * inv_l;
    if (gate) out *= d_sigmoid(gate[off]);
    att[off] = out;
}

// ---- 4. Tiled FlashAttention Prefill (head_dim == 128 + generic fallback) ---

template <bool IsSwa, bool IsQ4Kv, uint32_t TileQ, uint32_t Gqa, uint32_t NWarps>
__global__ void k_muse_attn_prefill_d128(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ att,
    uint32_t B, uint32_t start_pos,
    uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t sliding_window, uint32_t ring_cap) {
    static_assert((TileQ * Gqa) % NWarps == 0u, "TileQ * Gqa must be divisible by NWarps");
    static_assert(NWarps == 8u, "k_muse_attn_prefill_d128 expects 8 warps");
    constexpr uint32_t QPerWarp = (TileQ * Gqa) / NWarps;
    static_assert(QPerWarp <= 4u, "QPerWarp kept <= 4 to avoid register spills");
    constexpr uint32_t SubTile = 4u;

    const uint32_t kh = blockIdx.x;
    const uint32_t t0 = blockIdx.y * TileQ;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t db = lane >> 3;      // 0..3
    const uint32_t sub = lane & 7u;     // 0..7
    const uint32_t d4 = lane * 4u;      // 0..124

    const uint32_t cnt_q = min(TileQ, B - t0);
    const uint32_t q_pos_min = start_pos + t0;
    const uint32_t q_pos_max = start_pos + t0 + cnt_q - 1u;
    const uint32_t k_end = q_pos_max + 1u;
    const uint32_t k_start = (IsSwa && (q_pos_min + 1u > sliding_window))
        ? (q_pos_min + 1u - sliding_window)
        : 0u;

    const float inv_s = rsqrtf(float(kDenseHeadDim)) * kDenseLog2E;
    float4 qv[QPerWarp];
    float4 acc[QPerWarp];
    float m_run[QPerWarp];
    float l_run[QPerWarp];
    uint32_t t_idx[QPerWarp];
    uint32_t h_idx[QPerWarp];
    uint32_t q_pos_arr[QPerWarp];
    bool active[QPerWarp];

    #pragma unroll
    for (uint32_t qi = 0u; qi < QPerWarp; qi++) {
        const uint32_t q_flat = wid * QPerWarp + qi;
        const uint32_t tq = q_flat / Gqa;
        const uint32_t gh = q_flat % Gqa;
        const uint32_t t = t0 + tq;
        const uint32_t h = kh * Gqa + gh;
        t_idx[qi] = t;
        h_idx[qi] = h;
        q_pos_arr[qi] = start_pos + t;
        active[qi] = (t < B);
        if (active[qi]) {
            const size_t q_off = (size_t(t) * n_heads + h) * kDenseHeadDim + d4;
            const float4 raw_q = *reinterpret_cast<const float4*>(q + q_off);
            qv[qi] = make_float4(raw_q.x * inv_s, raw_q.y * inv_s, raw_q.z * inv_s, raw_q.w * inv_s);
        } else {
            qv[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        acc[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_run[qi] = -1e30f;
        l_run[qi] = 0.0f;
    }

    __shared__ int32_t sh_k[kDenseTileK][32];
    __shared__ float sh_kd[kDenseTileK][4];
    __shared__ int32_t sh_v[kDenseTileK][32];
    __shared__ float sh_vd[kDenseTileK][4];

    for (uint32_t jb = k_start; jb < k_end; jb += kDenseTileK) {
        const uint32_t cnt = min(kDenseTileK, k_end - jb);
        const uint32_t slot_base = IsSwa ? (jb % ring_cap) : jb;

        if (cnt == kDenseTileK) {
            const uint32_t s0 = IsSwa ? d_ring_slot(slot_base, wid, ring_cap) : (jb + wid);
            const uint32_t s1 = IsSwa ? d_ring_slot(slot_base, wid + 8u, ring_cap) : (jb + wid + 8u);
            int32_t kw0, kw1, vw0, vw1;
            float kd0, kd1, vd0, vd1;
            d_load_kv_chunk<IsQ4Kv>(k_cache, s0, kh, n_kv_heads, db, sub, kw0, kd0);
            d_load_kv_chunk<IsQ4Kv>(v_cache, s0, kh, n_kv_heads, db, sub, vw0, vd0);
            d_load_kv_chunk<IsQ4Kv>(k_cache, s1, kh, n_kv_heads, db, sub, kw1, kd1);
            d_load_kv_chunk<IsQ4Kv>(v_cache, s1, kh, n_kv_heads, db, sub, vw1, vd1);
            sh_k[wid][lane] = kw0;
            sh_v[wid][lane] = vw0;
            sh_k[wid + 8u][lane] = kw1;
            sh_v[wid + 8u][lane] = vw1;
            if (sub == 0u) {
                sh_kd[wid][db] = kd0;
                sh_vd[wid][db] = vd0;
                sh_kd[wid + 8u][db] = kd1;
                sh_vd[wid + 8u][db] = vd1;
            }
        } else {
            if (wid < cnt) {
                const uint32_t s0 = IsSwa ? d_ring_slot(slot_base, wid, ring_cap) : (jb + wid);
                int32_t kw0, vw0;
                float kd0, vd0;
                d_load_kv_chunk<IsQ4Kv>(k_cache, s0, kh, n_kv_heads, db, sub, kw0, kd0);
                d_load_kv_chunk<IsQ4Kv>(v_cache, s0, kh, n_kv_heads, db, sub, vw0, vd0);
                sh_k[wid][lane] = kw0;
                sh_v[wid][lane] = vw0;
                if (sub == 0u) {
                    sh_kd[wid][db] = kd0;
                    sh_vd[wid][db] = vd0;
                }
            }
            if (wid + 8u < cnt) {
                const uint32_t s1 = IsSwa ? d_ring_slot(slot_base, wid + 8u, ring_cap) : (jb + wid + 8u);
                int32_t kw1, vw1;
                float kd1, vd1;
                d_load_kv_chunk<IsQ4Kv>(k_cache, s1, kh, n_kv_heads, db, sub, kw1, kd1);
                d_load_kv_chunk<IsQ4Kv>(v_cache, s1, kh, n_kv_heads, db, sub, vw1, vd1);
                sh_k[wid + 8u][lane] = kw1;
                sh_v[wid + 8u][lane] = vw1;
                if (sub == 0u) {
                    sh_kd[wid + 8u][db] = kd1;
                    sh_vd[wid + 8u][db] = vd1;
                }
            }
        }
        __syncthreads();

        const bool all_valid =
            (jb + cnt <= q_pos_min + 1u) &&
            (!IsSwa || ((q_pos_max - jb) < sliding_window));

        for (uint32_t tk0 = 0u; tk0 < cnt; tk0 += SubTile) {
            const uint32_t sub_cnt = min(SubTile, cnt - tk0);
            float sc[QPerWarp][SubTile];
            float m_tile[QPerWarp];
            uint32_t vmask[QPerWarp];
            #pragma unroll
            for (uint32_t qi = 0u; qi < QPerWarp; qi++) {
                m_tile[qi] = m_run[qi];
                vmask[qi] = 0u;
            }

            for (uint32_t k = 0u; k < sub_cnt; k++) {
                const uint32_t kp = jb + tk0 + k;
                const float4 kf = d_unpack_i8x4(uint32_t(sh_k[tk0 + k][lane]));
                const float kd = sh_kd[tk0 + k][db];
                #pragma unroll
                for (uint32_t qi = 0u; qi < QPerWarp; qi++) {
                    const float dot = d_dot_d128_fp32(qv[qi], kf, kd);
                    const bool valid = active[qi] &&
                        (all_valid || ((kp <= q_pos_arr[qi]) &&
                                       (!IsSwa || ((q_pos_arr[qi] - kp) < sliding_window))));
                    if (valid) {
                        sc[qi][k] = dot;
                        m_tile[qi] = fmaxf(m_tile[qi], dot);
                        vmask[qi] |= (1u << k);
                    }
                }
            }

            #pragma unroll
            for (uint32_t qi = 0u; qi < QPerWarp; qi++) {
                if (vmask[qi] != 0u) {
                    const float alpha = (l_run[qi] > 0.0f) ? exp2f(m_run[qi] - m_tile[qi]) : 0.0f;
                    acc[qi].x *= alpha;
                    acc[qi].y *= alpha;
                    acc[qi].z *= alpha;
                    acc[qi].w *= alpha;
                    l_run[qi] *= alpha;
                    m_run[qi] = m_tile[qi];
                    for (uint32_t k = 0u; k < sub_cnt; k++) {
                        if ((vmask[qi] >> k) & 1u) {
                            const float p = exp2f(sc[qi][k] - m_tile[qi]);
                            sc[qi][k] = p;
                            l_run[qi] += p;
                        }
                    }
                }
            }

            for (uint32_t k = 0u; k < sub_cnt; k++) {
                const float4 vf = d_unpack_i8x4(uint32_t(sh_v[tk0 + k][lane]));
                const float vd = sh_vd[tk0 + k][db];
                #pragma unroll
                for (uint32_t qi = 0u; qi < QPerWarp; qi++) {
                    if ((vmask[qi] >> k) & 1u) {
                        const float pv = sc[qi][k] * vd;
                        acc[qi].x = fmaf(pv, vf.x, acc[qi].x);
                        acc[qi].y = fmaf(pv, vf.y, acc[qi].y);
                        acc[qi].z = fmaf(pv, vf.z, acc[qi].z);
                        acc[qi].w = fmaf(pv, vf.w, acc[qi].w);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t qi = 0u; qi < QPerWarp; qi++) {
        if (active[qi]) {
            const float inv_l = (l_run[qi] > 0.0f) ? (1.0f / l_run[qi]) : 0.0f;
            float4 out = make_float4(acc[qi].x * inv_l, acc[qi].y * inv_l,
                                     acc[qi].z * inv_l, acc[qi].w * inv_l);
            const size_t off = (size_t(t_idx[qi]) * n_heads + h_idx[qi]) * kDenseHeadDim + d4;
            if (gate) {
                const float4 gv = *reinterpret_cast<const float4*>(gate + off);
                out.x *= d_sigmoid(gv.x);
                out.y *= d_sigmoid(gv.y);
                out.z *= d_sigmoid(gv.z);
                out.w *= d_sigmoid(gv.w);
            }
            *reinterpret_cast<float4*>(att + off) = out;
        }
    }
}

template <bool IsSwa, bool IsQ4Kv>
__global__ void k_muse_attn_prefill_generic(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ att,
    uint32_t start_pos,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t sliding_window, uint32_t ring_cap) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    const bool valid_d = (d < head_dim);

    const uint32_t q_pos = start_pos + t;
    const uint32_t k_end = q_pos + 1u;
    const uint32_t k_start = (IsSwa && (k_end > sliding_window)) ? (k_end - sliding_window) : 0u;

    const uint32_t gqa = n_heads / n_kv_heads;
    const uint32_t kh = h / gqa;
    const uint32_t blk_per_head = head_dim >> 5;
    const uint32_t kv_blks_per_tok = n_kv_heads * blk_per_head;
    const uint32_t db = d >> 5;
    const uint32_t dj = d & 31u;
    const float inv_s = rsqrtf(float(head_dim)) * kDenseLog2E;
    const float qd = valid_d ? (q[(size_t(t) * n_heads + h) * head_dim + d] * inv_s) : 0.0f;

    __shared__ float smem[32];
    __shared__ float s_score;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    uint32_t slot = IsSwa ? (k_start % ring_cap) : k_start;

    for (uint32_t kp = k_start; kp < k_end; kp++) {
        float prod = 0.0f;
        if (valid_d) {
            const size_t blk_off = size_t(slot) * kv_blks_per_tok + kh * blk_per_head + db;
            const float kd = IsQ4Kv
                ? d_dense_q4_0_val(static_cast<const DBlockQ4_0*>(k_cache)[blk_off], dj)
                : d_dense_q8_0_val(static_cast<const DBlockQ8_0*>(k_cache)[blk_off], dj);
            prod = qd * kd;
        }
        const float sc = d_block_sum_safe(prod, smem);
        if (d == 0u) s_score = sc;
        __syncthreads();
        const float s = s_score;

        const float m_new = fmaxf(m_max, s);
        const float alpha = (l_sum > 0.0f) ? exp2f(m_max - m_new) : 0.0f;
        const float p = exp2f(s - m_new);
        if (valid_d) {
            const size_t blk_off = size_t(slot) * kv_blks_per_tok + kh * blk_per_head + db;
            const float vd = IsQ4Kv
                ? d_dense_q4_0_val(static_cast<const DBlockQ4_0*>(v_cache)[blk_off], dj)
                : d_dense_q8_0_val(static_cast<const DBlockQ8_0*>(v_cache)[blk_off], dj);
            acc = fmaf(p, vd, acc * alpha);
        }
        l_sum = fmaf(l_sum, alpha, p);
        m_max = m_new;
        if constexpr (IsSwa) {
            slot++;
            if (slot == ring_cap) slot = 0u;
        } else {
            slot++;
        }
    }

    if (valid_d) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const size_t off = (size_t(t) * n_heads + h) * head_dim + d;
        float out = acc * inv_l;
        if (gate) out *= d_sigmoid(gate[off]);
        att[off] = out;
    }
}

// ---- 5. Logit scale + tanh softcap ------------------------------------------

template <bool DoScale, bool DoCap>
__global__ void k_logit_scale_softcap_v4(float4* __restrict__ logits,
                                         size_t n4, float scale,
                                         float softcap, float inv_cap) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = logits[i];
    if constexpr (DoScale) {
        v.x *= scale;
        v.y *= scale;
        v.z *= scale;
        v.w *= scale;
    }
    if constexpr (DoCap) {
        v.x = softcap * tanhf(v.x * inv_cap);
        v.y = softcap * tanhf(v.y * inv_cap);
        v.z = softcap * tanhf(v.z * inv_cap);
        v.w = softcap * tanhf(v.w * inv_cap);
    }
    logits[i] = v;
}

template <bool DoScale, bool DoCap>
__global__ void k_logit_scale_softcap_scalar(float* __restrict__ logits,
                                             size_t total, float scale,
                                             float softcap, float inv_cap) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = logits[i];
    if constexpr (DoScale) v *= scale;
    if constexpr (DoCap) v = softcap * tanhf(v * inv_cap);
    logits[i] = v;
}

// ---- 6. Extract target layer hidden states for DFlash-2 ---------------------

__global__ void k_extract_target_layer_v4(const float4* __restrict__ src,
                                          float4* __restrict__ dst,
                                          uint32_t n4, uint32_t tap_idx,
                                          uint32_t n_taps) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint32_t t = blockIdx.y;
    const size_t src_off = size_t(t) * n4 + i;
    const size_t dst_off = (size_t(t) * n_taps + tap_idx) * n4 + i;
    dst[dst_off] = src[src_off];
}

__global__ void k_extract_target_layer_scalar(const float* __restrict__ src,
                                              float* __restrict__ dst,
                                              uint32_t hidden, uint32_t tap_idx,
                                              uint32_t n_taps) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const uint32_t t = blockIdx.y;
    const size_t src_off = size_t(t) * hidden + i;
    const size_t dst_off = (size_t(t) * n_taps + tap_idx) * hidden + i;
    dst[dst_off] = src[src_off];
}

template <bool IsSwa, bool IsQ4Kv>
void dispatch_muse_attn_decode_d128(
    const float* d_q, const float* d_gate,
    const void* d_k_cache, const void* d_v_cache,
    float* d_att, uint32_t B, uint32_t start_pos, const uint32_t* d_pos_ptr,
    uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t sliding_window, uint32_t ring_cap, cudaStream_t stream) {
    const uint32_t gqa = n_heads / n_kv_heads;
    if (gqa == 16u) {
        if (B == 1u) {
            dim3 g1(n_kv_heads, 1u, kGqaSplits);
            k_muse_attn_decode_d128_gqa16_tc_b1<IsSwa, IsQ4Kv><<<g1, 128, 0, stream>>>(
                d_q, d_k_cache, d_v_cache, g_attn_pacc, g_attn_pm, g_attn_pl,
                start_pos, d_pos_ptr, n_heads, n_kv_heads, sliding_window, ring_cap);
        } else if (B <= 4u) {
            dim3 g1(n_kv_heads, 1u, kGqaSplits);
            k_muse_attn_decode_d128_gqa16_tc<IsSwa, IsQ4Kv, 4u><<<g1, 128, 0, stream>>>(
                d_q, d_k_cache, d_v_cache, g_attn_pacc, g_attn_pm, g_attn_pl,
                B, start_pos, d_pos_ptr, n_heads, n_kv_heads, sliding_window, ring_cap);
        } else {
            dim3 g1(n_kv_heads, (B + 7u) / 8u, kGqaSplits);
            k_muse_attn_decode_d128_gqa16_tc<IsSwa, IsQ4Kv, 8u><<<g1, 256, 0, stream>>>(
                d_q, d_k_cache, d_v_cache, g_attn_pacc, g_attn_pm, g_attn_pl,
                B, start_pos, d_pos_ptr, n_heads, n_kv_heads, sliding_window, ring_cap);
        }
        dim3 g2(n_heads, B);
        k_muse_attn_decode_d128_reduce<<<g2, 32, 0, stream>>>(
            g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, n_heads);
        return;
    }
    dim3 g1(n_kv_heads, B, kGqaSplits);
    if (gqa == 8u) {
        k_muse_attn_decode_d128_gqa<IsSwa, IsQ4Kv, 8u, 8u><<<g1, 256, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, g_attn_pacc, g_attn_pm, g_attn_pl,
            start_pos, d_pos_ptr, n_heads, n_kv_heads, sliding_window, ring_cap);
    } else if (gqa == 4u) {
        k_muse_attn_decode_d128_gqa<IsSwa, IsQ4Kv, 4u, 4u><<<g1, 128, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, g_attn_pacc, g_attn_pm, g_attn_pl,
            start_pos, d_pos_ptr, n_heads, n_kv_heads, sliding_window, ring_cap);
    } else if (gqa == 2u) {
        k_muse_attn_decode_d128_gqa<IsSwa, IsQ4Kv, 2u, 2u><<<g1, 64, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, g_attn_pacc, g_attn_pm, g_attn_pl,
            start_pos, d_pos_ptr, n_heads, n_kv_heads, sliding_window, ring_cap);
    } else if (gqa == 1u) {
        k_muse_attn_decode_d128_gqa<IsSwa, IsQ4Kv, 1u, 1u><<<g1, 32, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, g_attn_pacc, g_attn_pm, g_attn_pl,
            start_pos, d_pos_ptr, n_heads, n_kv_heads, sliding_window, ring_cap);
    } else {
        dim3 gg1(n_heads, B, kGqaSplits);
        k_muse_attn_decode_generic_splitk<IsSwa, IsQ4Kv><<<gg1, kDenseHeadDim, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, g_attn_pacc, g_attn_pm, g_attn_pl,
            start_pos, d_pos_ptr, n_heads, n_kv_heads, kDenseHeadDim, sliding_window, ring_cap);
        dim3 gg2(n_heads, B);
        k_muse_attn_decode_generic_reduce<<<gg2, kDenseHeadDim, 0, stream>>>(
            g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, n_heads, kDenseHeadDim);
        return;
    }
    dim3 g2(n_heads, B);
    k_muse_attn_decode_d128_reduce<<<g2, 32, 0, stream>>>(
        g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, n_heads);
}

template <bool IsSwa, bool IsQ4Kv>
void dispatch_muse_attn_prefill_d128(
    const float* d_q, const float* d_gate,
    const void* d_k_cache, const void* d_v_cache,
    float* d_att, uint32_t B, uint32_t start_pos,
    uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t sliding_window, uint32_t ring_cap, cudaStream_t stream) {
    const uint32_t gqa = n_heads / n_kv_heads;
    if (gqa == 16u) {
        dim3 g(n_kv_heads, (B + 1u) / 2u);
        k_muse_attn_prefill_d128<IsSwa, IsQ4Kv, 2u, 16u, 8u><<<g, 256, 0, stream>>>(
            d_q, d_gate, d_k_cache, d_v_cache, d_att, B, start_pos,
            n_heads, n_kv_heads, sliding_window, ring_cap);
    } else if (gqa == 8u) {
        dim3 g(n_kv_heads, (B + 1u) / 2u);
        k_muse_attn_prefill_d128<IsSwa, IsQ4Kv, 2u, 8u, 8u><<<g, 256, 0, stream>>>(
            d_q, d_gate, d_k_cache, d_v_cache, d_att, B, start_pos,
            n_heads, n_kv_heads, sliding_window, ring_cap);
    } else if (gqa == 4u) {
        dim3 g(n_kv_heads, (B + 3u) / 4u);
        k_muse_attn_prefill_d128<IsSwa, IsQ4Kv, 4u, 4u, 8u><<<g, 256, 0, stream>>>(
            d_q, d_gate, d_k_cache, d_v_cache, d_att, B, start_pos,
            n_heads, n_kv_heads, sliding_window, ring_cap);
    } else if (gqa == 2u) {
        dim3 g(n_kv_heads, (B + 3u) / 4u);
        k_muse_attn_prefill_d128<IsSwa, IsQ4Kv, 4u, 2u, 8u><<<g, 256, 0, stream>>>(
            d_q, d_gate, d_k_cache, d_v_cache, d_att, B, start_pos,
            n_heads, n_kv_heads, sliding_window, ring_cap);
    } else if (gqa == 1u) {
        dim3 g(n_kv_heads, (B + 7u) / 8u);
        k_muse_attn_prefill_d128<IsSwa, IsQ4Kv, 8u, 1u, 8u><<<g, 256, 0, stream>>>(
            d_q, d_gate, d_k_cache, d_v_cache, d_att, B, start_pos,
            n_heads, n_kv_heads, sliding_window, ring_cap);
    } else {
        dim3 g(n_heads, B);
        k_muse_attn_prefill_generic<IsSwa, IsQ4Kv><<<g, kDenseHeadDim, 0, stream>>>(
            d_q, d_gate, d_k_cache, d_v_cache, d_att, start_pos,
            n_heads, n_kv_heads, kDenseHeadDim, sliding_window, ring_cap);
    }
}

}  // namespace

// ---- Public Launchers -------------------------------------------------------

void launch_rmsnorm(const float* d_in, const float* d_weight, float* d_out,
                    uint32_t hidden, uint32_t B, float eps, cudaStream_t stream) {
    if (B == 0u || hidden == 0u) return;
    const bool aligned = ((hidden & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_in) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_out) & 15u) == 0u) &&
                         (d_weight == nullptr || (reinterpret_cast<uintptr_t>(d_weight) & 15u) == 0u);
    if (aligned) {
        k_rmsnorm_v4<<<B, 256, 0, stream>>>(d_in, d_weight, d_out, hidden, eps);
    } else {
        k_rmsnorm_scalar<<<B, 256, 0, stream>>>(d_in, d_weight, d_out, hidden, eps);
    }
}

void launch_muse_qk_norm_rope_kv_store(
    float* d_q, float* d_k, const float* d_v,
    const float* d_q_norm, const float* d_k_norm,
    void* d_k_cache, void* d_v_cache,
    uint32_t B, uint32_t start_pos, const uint32_t* d_pos_ptr,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    bool is_swa, uint32_t ring_cap, double rope_theta, float rms_eps,
    bool is_q4_kv, cudaStream_t stream) {
    if (B == 0u || head_dim == 0u || (n_heads == 0u && n_kv_heads == 0u)) return;
    F8_CHECK(!is_swa || ring_cap > 0u, "launch_muse_qk_norm_rope_kv_store: ring_cap must be > 0 for SWA");
    const uint32_t kv_dim = n_kv_heads * head_dim;
    F8_CHECK((kv_dim & 31u) == 0u, "launch_muse_qk_norm_rope_kv_store: kv_dim must be a multiple of 32");

    uint8_t* k_cache_u8 = static_cast<uint8_t*>(d_k_cache);
    uint8_t* v_cache_u8 = static_cast<uint8_t*>(d_v_cache);

    if (head_dim == kDenseHeadDim) {
        dim3 grid(n_heads + 2u * n_kv_heads, B);
        if (is_swa && is_q4_kv) {
            k_muse_qk_norm_rope_kv_store_d128<true, true><<<grid, kDenseHeadDim, 0, stream>>>(
                d_q, d_k, d_v, d_q_norm, d_k_norm, k_cache_u8, v_cache_u8,
                start_pos, d_pos_ptr, n_heads, n_kv_heads, ring_cap, rope_theta, rms_eps);
        } else if (is_swa && !is_q4_kv) {
            k_muse_qk_norm_rope_kv_store_d128<true, false><<<grid, kDenseHeadDim, 0, stream>>>(
                d_q, d_k, d_v, d_q_norm, d_k_norm, k_cache_u8, v_cache_u8,
                start_pos, d_pos_ptr, n_heads, n_kv_heads, ring_cap, rope_theta, rms_eps);
        } else if (!is_swa && is_q4_kv) {
            k_muse_qk_norm_rope_kv_store_d128<false, true><<<grid, kDenseHeadDim, 0, stream>>>(
                d_q, d_k, d_v, d_q_norm, d_k_norm, k_cache_u8, v_cache_u8,
                start_pos, d_pos_ptr, n_heads, n_kv_heads, ring_cap, rope_theta, rms_eps);
        } else {
            k_muse_qk_norm_rope_kv_store_d128<false, false><<<grid, kDenseHeadDim, 0, stream>>>(
                d_q, d_k, d_v, d_q_norm, d_k_norm, k_cache_u8, v_cache_u8,
                start_pos, d_pos_ptr, n_heads, n_kv_heads, ring_cap, rope_theta, rms_eps);
        }
        return;
    }

    F8_CHECK(!is_swa || (head_dim & 1u) == 0u,
             "launch_muse_qk_norm_rope_kv_store: head_dim must be even for RoPE");
    dim3 qk_grid(n_heads + n_kv_heads, B);
    const uint32_t qk_threads = min(256u, (head_dim + 31u) & ~31u);
    k_muse_qk_norm_rope_generic<<<qk_grid, qk_threads, 0, stream>>>(
        d_q, d_k, d_q_norm, d_k_norm, start_pos, d_pos_ptr,
        n_heads, n_kv_heads, head_dim, is_swa, rope_theta, rms_eps);

    if (kv_dim > 0u && (k_cache_u8 || v_cache_u8)) {
        dim3 kv_grid(kv_dim >> 5, B * 2u);
        if (is_swa && is_q4_kv) {
            k_muse_kv_store_generic<true, true><<<kv_grid, 32, 0, stream>>>(
                d_k, d_v, k_cache_u8, v_cache_u8, start_pos, d_pos_ptr, kv_dim, ring_cap);
        } else if (is_swa && !is_q4_kv) {
            k_muse_kv_store_generic<true, false><<<kv_grid, 32, 0, stream>>>(
                d_k, d_v, k_cache_u8, v_cache_u8, start_pos, d_pos_ptr, kv_dim, ring_cap);
        } else if (!is_swa && is_q4_kv) {
            k_muse_kv_store_generic<false, true><<<kv_grid, 32, 0, stream>>>(
                d_k, d_v, k_cache_u8, v_cache_u8, start_pos, d_pos_ptr, kv_dim, ring_cap);
        } else {
            k_muse_kv_store_generic<false, false><<<kv_grid, 32, 0, stream>>>(
                d_k, d_v, k_cache_u8, v_cache_u8, start_pos, d_pos_ptr, kv_dim, ring_cap);
        }
    }
}

void launch_muse_attn_decode(
    const float* d_q, const float* d_gate,
    const void* d_k_cache, const void* d_v_cache,
    float* d_att, uint32_t B, uint32_t start_pos, const uint32_t* d_pos_ptr,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    bool is_swa, uint32_t sliding_window, uint32_t ring_cap,
    bool is_q4_kv, cudaStream_t stream) {
    if (B == 0u || n_heads == 0u || n_kv_heads == 0u || head_dim == 0u) return;
    F8_CHECK((n_heads % n_kv_heads) == 0u, "launch_muse_attn_decode: n_heads must be divisible by n_kv_heads");
    F8_CHECK((head_dim & 31u) == 0u, "launch_muse_attn_decode: head_dim must be a multiple of 32");
    F8_CHECK(!is_swa || ring_cap > 0u, "launch_muse_attn_decode: ring_cap must be > 0 for SWA");

    if ((B > kMaxBatchScratch || n_heads > 32u || head_dim > 256u) && d_pos_ptr == nullptr) {
        launch_muse_attn_prefill(
            d_q, d_gate, d_k_cache, d_v_cache, d_att, B, start_pos,
            n_heads, n_kv_heads, head_dim, is_swa, sliding_window, ring_cap, is_q4_kv, stream);
        return;
    }
    F8_CHECK(B <= kMaxBatchScratch && n_heads <= 32u && head_dim <= 256u,
             "launch_muse_attn_decode: exceeds internal scratch bounds (B<=16, n_heads<=32, head_dim<=256)");

    ensure_internal_scratch();

    if (head_dim == kDenseHeadDim) {
        if (is_swa && is_q4_kv) {
            dispatch_muse_attn_decode_d128<true, true>(
                d_q, d_gate, d_k_cache, d_v_cache, d_att, B, start_pos, d_pos_ptr,
                n_heads, n_kv_heads, sliding_window, ring_cap, stream);
        } else if (is_swa && !is_q4_kv) {
            dispatch_muse_attn_decode_d128<true, false>(
                d_q, d_gate, d_k_cache, d_v_cache, d_att, B, start_pos, d_pos_ptr,
                n_heads, n_kv_heads, sliding_window, ring_cap, stream);
        } else if (!is_swa && is_q4_kv) {
            dispatch_muse_attn_decode_d128<false, true>(
                d_q, d_gate, d_k_cache, d_v_cache, d_att, B, start_pos, d_pos_ptr,
                n_heads, n_kv_heads, sliding_window, ring_cap, stream);
        } else {
            dispatch_muse_attn_decode_d128<false, false>(
                d_q, d_gate, d_k_cache, d_v_cache, d_att, B, start_pos, d_pos_ptr,
                n_heads, n_kv_heads, sliding_window, ring_cap, stream);
        }
        return;
    }

    dim3 g1(n_heads, B, kGqaSplits);
    dim3 g2(n_heads, B);
    if (is_swa && is_q4_kv) {
        k_muse_attn_decode_generic_splitk<true, true><<<g1, head_dim, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, g_attn_pacc, g_attn_pm, g_attn_pl,
            start_pos, d_pos_ptr, n_heads, n_kv_heads, head_dim, sliding_window, ring_cap);
    } else if (is_swa && !is_q4_kv) {
        k_muse_attn_decode_generic_splitk<true, false><<<g1, head_dim, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, g_attn_pacc, g_attn_pm, g_attn_pl,
            start_pos, d_pos_ptr, n_heads, n_kv_heads, head_dim, sliding_window, ring_cap);
    } else if (!is_swa && is_q4_kv) {
        k_muse_attn_decode_generic_splitk<false, true><<<g1, head_dim, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, g_attn_pacc, g_attn_pm, g_attn_pl,
            start_pos, d_pos_ptr, n_heads, n_kv_heads, head_dim, sliding_window, ring_cap);
    } else {
        k_muse_attn_decode_generic_splitk<false, false><<<g1, head_dim, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, g_attn_pacc, g_attn_pm, g_attn_pl,
            start_pos, d_pos_ptr, n_heads, n_kv_heads, head_dim, sliding_window, ring_cap);
    }
    k_muse_attn_decode_generic_reduce<<<g2, head_dim, 0, stream>>>(
        g_attn_pacc, g_attn_pm, g_attn_pl, d_gate, d_att, n_heads, head_dim);
}

void launch_muse_attn_prefill(
    const float* d_q, const float* d_gate,
    const void* d_k_cache, const void* d_v_cache,
    float* d_att, uint32_t B, uint32_t start_pos,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    bool is_swa, uint32_t sliding_window, uint32_t ring_cap,
    bool is_q4_kv, cudaStream_t stream) {
    if (B == 0u || n_heads == 0u || n_kv_heads == 0u || head_dim == 0u) return;
    F8_CHECK((n_heads % n_kv_heads) == 0u, "launch_muse_attn_prefill: n_heads must be divisible by n_kv_heads");
    F8_CHECK((head_dim & 31u) == 0u, "launch_muse_attn_prefill: head_dim must be a multiple of 32");
    F8_CHECK(!is_swa || ring_cap > 0u, "launch_muse_attn_prefill: ring_cap must be > 0 for SWA");

    if (B <= kMaxBatchScratch && n_heads <= 32u && head_dim <= 256u) {
        launch_muse_attn_decode(
            d_q, d_gate, d_k_cache, d_v_cache, d_att, B, start_pos, nullptr,
            n_heads, n_kv_heads, head_dim, is_swa, sliding_window, ring_cap, is_q4_kv, stream);
        return;
    }

    if (head_dim == kDenseHeadDim) {
        if (is_swa && is_q4_kv) {
            dispatch_muse_attn_prefill_d128<true, true>(
                d_q, d_gate, d_k_cache, d_v_cache, d_att, B, start_pos,
                n_heads, n_kv_heads, sliding_window, ring_cap, stream);
        } else if (is_swa && !is_q4_kv) {
            dispatch_muse_attn_prefill_d128<true, false>(
                d_q, d_gate, d_k_cache, d_v_cache, d_att, B, start_pos,
                n_heads, n_kv_heads, sliding_window, ring_cap, stream);
        } else if (!is_swa && is_q4_kv) {
            dispatch_muse_attn_prefill_d128<false, true>(
                d_q, d_gate, d_k_cache, d_v_cache, d_att, B, start_pos,
                n_heads, n_kv_heads, sliding_window, ring_cap, stream);
        } else {
            dispatch_muse_attn_prefill_d128<false, false>(
                d_q, d_gate, d_k_cache, d_v_cache, d_att, B, start_pos,
                n_heads, n_kv_heads, sliding_window, ring_cap, stream);
        }
        return;
    }

    F8_CHECK(head_dim <= 1024u, "launch_muse_attn_prefill: head_dim exceeds 1024");
    dim3 g(n_heads, B);
    if (is_swa && is_q4_kv) {
        k_muse_attn_prefill_generic<true, true><<<g, head_dim, 0, stream>>>(
            d_q, d_gate, d_k_cache, d_v_cache, d_att, start_pos,
            n_heads, n_kv_heads, head_dim, sliding_window, ring_cap);
    } else if (is_swa && !is_q4_kv) {
        k_muse_attn_prefill_generic<true, false><<<g, head_dim, 0, stream>>>(
            d_q, d_gate, d_k_cache, d_v_cache, d_att, start_pos,
            n_heads, n_kv_heads, head_dim, sliding_window, ring_cap);
    } else if (!is_swa && is_q4_kv) {
        k_muse_attn_prefill_generic<false, true><<<g, head_dim, 0, stream>>>(
            d_q, d_gate, d_k_cache, d_v_cache, d_att, start_pos,
            n_heads, n_kv_heads, head_dim, sliding_window, ring_cap);
    } else {
        k_muse_attn_prefill_generic<false, false><<<g, head_dim, 0, stream>>>(
            d_q, d_gate, d_k_cache, d_v_cache, d_att, start_pos,
            n_heads, n_kv_heads, head_dim, sliding_window, ring_cap);
    }
}

void launch_logit_scale_softcap(float* d_logits, uint32_t vocab, uint32_t B,
                                float logit_scale, float softcap, cudaStream_t stream) {
    const size_t total = size_t(B) * vocab;
    if (total == 0u) return;
    const bool do_scale = (logit_scale != 0.0f && logit_scale != 1.0f);
    const bool do_cap = (softcap > 0.0f);
    if (!do_scale && !do_cap) return;
    const float inv_cap = do_cap ? (1.0f / softcap) : 0.0f;

    const bool aligned = ((total & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_logits) & 15u) == 0u);
    if (aligned) {
        const size_t n4 = total >> 2;
        const uint32_t grid = uint32_t((n4 + 255u) / 256u);
        float4* l4 = reinterpret_cast<float4*>(d_logits);
        if (do_scale && do_cap) {
            k_logit_scale_softcap_v4<true, true><<<grid, 256, 0, stream>>>(
                l4, n4, logit_scale, softcap, inv_cap);
        } else if (do_scale) {
            k_logit_scale_softcap_v4<true, false><<<grid, 256, 0, stream>>>(
                l4, n4, logit_scale, softcap, inv_cap);
        } else {
            k_logit_scale_softcap_v4<false, true><<<grid, 256, 0, stream>>>(
                l4, n4, logit_scale, softcap, inv_cap);
        }
    } else {
        const uint32_t grid = uint32_t((total + 255u) / 256u);
        if (do_scale && do_cap) {
            k_logit_scale_softcap_scalar<true, true><<<grid, 256, 0, stream>>>(
                d_logits, total, logit_scale, softcap, inv_cap);
        } else if (do_scale) {
            k_logit_scale_softcap_scalar<true, false><<<grid, 256, 0, stream>>>(
                d_logits, total, logit_scale, softcap, inv_cap);
        } else {
            k_logit_scale_softcap_scalar<false, true><<<grid, 256, 0, stream>>>(
                d_logits, total, logit_scale, softcap, inv_cap);
        }
    }
}

void launch_extract_target_layer(const float* d_inpL, float* d_feats_dst,
                                 uint32_t hidden, uint32_t B,
                                 uint32_t tap_idx, uint32_t n_taps,
                                 cudaStream_t stream) {
    if (B == 0u || hidden == 0u || n_taps == 0u) return;
    F8_CHECK(tap_idx < n_taps, "launch_extract_target_layer: tap_idx out of range");
    const bool aligned = ((hidden & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_inpL) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_feats_dst) & 15u) == 0u);
    if (aligned) {
        const uint32_t n4 = hidden >> 2;
        dim3 grid((n4 + 255u) / 256u, B);
        k_extract_target_layer_v4<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float4*>(d_inpL),
            reinterpret_cast<float4*>(d_feats_dst),
            n4, tap_idx, n_taps);
    } else {
        dim3 grid((hidden + 255u) / 256u, B);
        k_extract_target_layer_scalar<<<grid, 256, 0, stream>>>(
            d_inpL, d_feats_dst, hidden, tap_idx, n_taps);
    }
}

}  // namespace f8::cu
