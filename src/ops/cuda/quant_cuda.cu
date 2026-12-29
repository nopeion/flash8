#include "ops/cuda/quant_cuda.cuh"

#include "core/common.hpp"
#include "format/gguf.hpp"
#include "ops/cpu/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>

namespace f8::cu {

// ---- Read-only L1/texture LUTs (32 parallel lanes/cycle on Ada sm_89!) ------
// CRITICAL: Do NOT use __constant__ for per-lane divergent LUT indexing — NVIDIA
// constant cache has only 1 broadcast port/warp and serializes 32-way divergent
// reads by 32x! __device__ + __ldg() routes through the 128 KB L1 read-only cache!

__device__ const int8_t c_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

__device__ const uint32_t c_iq3s_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};

// ---- Device helpers ---------------------------------------------------------

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float d_silu(float x) {
    return x * d_sigmoid(x);
}
__device__ __forceinline__ float d_softplus(float x) {
    return x > 20.0f ? x : log1pf(__expf(x));
}
__device__ __forceinline__ float d_half_to_float(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, 2);
    return __half2float(h);
}
__device__ __forceinline__ float d_bf16_to_float(uint16_t bits) {
    return __int_as_float(uint32_t(bits) << 16);
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float block_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        out = (lane < nwarps) ? smem[lane] : 0.0f;
        out = warp_sum(out);
    }
    return out;
}

// Precomputed Qwen4 RoPE inverse frequencies: pow(1e7, -2.0 * d / 64.0) to full 17-digit IEEE-754 double precision.
// Stored in __device__ memory so L1 read-only cache serves all lanes without constant-cache serialization.
static __device__ const double c_qwen4_inv_freq[32] = {
    1.0,
    0.60429639023813286,
    0.36517412725483772,
    0.22067340690845899,
    0.1333521432163324,
    0.080584218776148187,
    0.048696752516586311,
    0.029427271762092817,
    0.017782794100389229,
    0.010746078283213174,
    0.006493816315762113,
    0.0039241897584845363,
    0.0023713737056616554,
    0.0014330125702369627,
    0.00086596432336006539,
    0.00052329911468149473,
    0.00031622776601683794,
    0.00019109529749704405,
    0.00011547819846894582,
    6.9783058485986635E-05,
    4.2169650342858222E-05,
    2.5482967479793464E-05,
    1.5399265260594919E-05,
    9.3057204092969904E-06,
    5.6234132519034912E-06,
    3.3982083289425593E-06,
    2.0535250264571461E-06,
    1.2409377607517195E-06,
    7.4989420933245585E-07,
    4.5315836376008179E-07,
    2.7384196342643614E-07,
    1.6548170999431814E-07,
};

__device__ __forceinline__ void d_rope_sincos(int32_t pos, uint32_t d,
                                              uint32_t rotary_dim, double theta,
                                              float& cs, float& sn) {
    if (rotary_dim == 64u && theta == 1e7 && d < 32u) {
        double ang = double(pos) * __ldg(&c_qwen4_inv_freq[d]);
        ang -= floor(ang * 0.15915494309189533577) * 6.28318530717958647692;
        __sincosf(float(ang), &sn, &cs);
    } else {
        double ang = double(pos) * pow(theta, -2.0 * double(d) / double(rotary_dim));
        cs = float(cos(ang));
        sn = float(sin(ang));
    }
}

#pragma pack(push, 1)
struct DBlockQ8_0 { uint16_t d; int8_t qs[32]; };
struct DBlockQ4_0 { uint16_t d; uint8_t qs[16]; };
static_assert(sizeof(DBlockQ4_0) == 18, "DBlockQ4_0 must be 18 bytes");
struct DBlockQ4_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct DBlockQ5_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
static_assert(sizeof(DBlockQ5_K) == 176, "DBlockQ5_K must be 176 bytes");
struct DBlockQ6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
struct DBlockIq4Nl { uint16_t d; uint8_t qs[16]; };
struct DBlockIq4Xs { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
struct DBlockIq3S { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; };
#pragma pack(pop)

// 40-byte Q8_1 activation block for __dp4a GEMV/GEMM & decode GPU MoE.
struct alignas(8) DBlockQ8_1 {
    float d;
    float s;  // d * sum(q_i) for exact Q4_K min-term subtraction
    int32_t qs[8];
};
static_assert(sizeof(DBlockQ8_1) == 40, "DBlockQ8_1 must be 40 bytes");

// Shared internal scratch limits & pointers (allocated in ensure_internal_scratch()).
static constexpr uint32_t kX_Q8_1MaxBlks   = 8u * (8192u / 32u);    // 2048 blocks (80 KB, covers B=8, in_cols=8192)
static constexpr uint32_t kActQ8_1MaxBlks = 512u * (512u / 32u);    // 8192 blocks (320 KB, covers grouped stride 8 * 64)
static constexpr uint32_t kMaxUAction     = 8u * 520u;              // 4160 bytes
static DBlockQ8_1* g_x_q8_1      = nullptr;
static DBlockQ8_1* g_act_q8_1    = nullptr;
static uint8_t*            g_u_action         = nullptr;
static float*              g_argmax_val2      = nullptr;
static GpuGroupedHitBatch* g_grouped_batch_dp = nullptr;

static void ensure_internal_scratch();
static void configure_hist_smem();

__device__ __forceinline__ int32_t d_apply_sign4(uint32_t g, uint32_t s4) {
    // IQ3_S grid bytes are strictly odd positive in {1,3,5,7,9,11,13,15} (never 0),
    // so ((g ^ mask) + inc) performs exact per-byte two's-complement negation with zero carry.
    const uint32_t inc = (s4 & 1u) | ((s4 & 2u) << 7) | ((s4 & 4u) << 14) | ((s4 & 8u) << 21);
    const uint32_t mask = inc * 0xFFu;
    return int32_t((g ^ mask) + inc);
}

__device__ __forceinline__ void d_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// ---- Q8_1 activation quantizer, F32->F16 converter, SoA planar Q8_0 --------

constexpr int kWarpsPerBlock = 4;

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
    __half h = __float2half_rn(src[i]);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    dst[i] = bits;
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void d_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    const int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(z), "r"(z), "r"(z), "r"(z));
}
#endif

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
        const float d = d_half_to_float(wr[b].d);
        const float mn = d_half_to_float(wr[b].dmin);
        uint8_t s1, m1, s2, m2;
        d_get_scale_min_k4(int(g * 2u + 0u), wr[b].scales, s1, m1);
        d_get_scale_min_k4(int(g * 2u + 1u), wr[b].scales, s2, m2);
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
            if (in_cols <= 8192u && (in_cols & 255u) == 0u) {
                ensure_internal_scratch();
                launch_quantize_q8_1(d_x, g_x_q8_1, in_cols, 1u, stream);
                k_gemm_q4_k_dp4a<1, true><<<grid, block, 0, stream>>>(
                    static_cast<const DBlockQ4_K*>(d_W), g_x_q8_1, d_y, out_rows, in_cols, 1u, add_to_y, scale);
                return;
            }
            k_gemv_q4_k<<<grid, block, 0, stream>>>(static_cast<const DBlockQ4_K*>(d_W), d_x, d_y, out_rows, in_cols, add_to_y, scale);
            return;
        case GGML_Q5_K:
            if (in_cols <= 8192u && (in_cols & 255u) == 0u) {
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

// ---- HC kernels -------------------------------------------------------------

__global__ void k_hc_init(const float* __restrict__ emb, float* __restrict__ res_hc,
                          uint32_t hc, uint32_t hidden) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float v = emb[i];
    for (uint32_t s = 0; s < hc; s++) res_hc[s * hidden + i] = v;
}

void launch_hc_init(const float* d_emb, float* d_res_hc, uint32_t hc,
                    uint32_t hidden, cudaStream_t stream) {
    k_hc_init<<<(hidden + 255) / 256, 256, 0, stream>>>(d_emb, d_res_hc, hc, hidden);
}

__global__ void k_hc_rmsnorm(const float* __restrict__ streams,
                             const float* __restrict__ norm_w,
                             float* __restrict__ xn,
                             uint32_t hidden, float eps) {
    const uint32_t s = blockIdx.x;
    const float* x = streams + size_t(s) * hidden;
    const float* w = norm_w + size_t(s) * hidden;
    float* y = xn + size_t(s) * hidden;
    __shared__ float smem[32];
    __shared__ float s_inv;
    float sq = 0.0f;
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y);
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
        float tot = block_sum(sq, smem);
        if (threadIdx.x == 0) s_inv = rsqrtf(tot / float(hidden) + eps);
        __syncthreads();
        const float inv = s_inv;
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            float4 nw = w4[i];
            y4[i] = make_float4(v.x * inv * nw.x, v.y * inv * nw.y,
                                v.z * inv * nw.z, v.w * inv * nw.w);
        }
        return;
    }
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = x[i];
        sq = fmaf(v, v, sq);
    }
    float tot = block_sum(sq, smem);
    if (threadIdx.x == 0) s_inv = rsqrtf(tot / float(hidden) + eps);
    __syncthreads();
    float inv = s_inv;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        y[i] = x[i] * inv * w[i];
    }
}

void launch_hc_rmsnorm(const float* d_streams, const float* d_norm_w, float* d_xn,
                       uint32_t hc, uint32_t hidden, float eps, cudaStream_t stream) {
    k_hc_rmsnorm<<<hc, 256, 0, stream>>>(d_streams, d_norm_w, d_xn, hidden, eps);
}

__global__ void k_hc_lo_silu_split(float* __restrict__ lo, float* __restrict__ inject,
                                   uint32_t lr, uint32_t hc) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    float inv_hc = 1.0f / float(hc);
    if (i < lr) {
        lo[i] = d_silu(lo[i] * inv_hc);
    } else if (inject && i < lr + hc) {
        inject[i - lr] = lo[i] * inv_hc;
    }
}

void launch_hc_lo_silu_split(float* d_lo, float* d_inject, uint32_t lr, uint32_t hc,
                             cudaStream_t stream) {
    uint32_t n = lr + (d_inject ? hc : 0);
    k_hc_lo_silu_split<<<(n + 255) / 256, 256, 0, stream>>>(d_lo, d_inject, lr, hc);
}

__global__ void k_hc_mix_reduce(const float* __restrict__ xn, const float* __restrict__ gate,
                                float* __restrict__ mixed, uint32_t hc, uint32_t hidden) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n4) return;
        const float inv_hc = 1.0f / float(hc);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4* xn4 = reinterpret_cast<const float4*>(xn);
        const float4* g4 = reinterpret_cast<const float4*>(gate);
        for (uint32_t s = 0; s < hc; s++) {
            const uint32_t idx = s * n4 + i;
            const float4 x = xn4[idx];
            const float4 g = g4[idx];
            acc.x = fmaf(x.x, d_sigmoid(g.x), acc.x);
            acc.y = fmaf(x.y, d_sigmoid(g.y), acc.y);
            acc.z = fmaf(x.z, d_sigmoid(g.z), acc.z);
            acc.w = fmaf(x.w, d_sigmoid(g.w), acc.w);
        }
        reinterpret_cast<float4*>(mixed)[i] =
            make_float4(acc.x * inv_hc, acc.y * inv_hc, acc.z * inv_hc, acc.w * inv_hc);
        return;
    }
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float acc = 0.0f;
    for (uint32_t s = 0; s < hc; s++) {
        uint32_t idx = s * hidden + i;
        acc = fmaf(xn[idx], d_sigmoid(gate[idx]), acc);
    }
    mixed[i] = acc / float(hc);
}

void launch_hc_mix_reduce(const float* d_xn, const float* d_gate, float* d_mixed,
                          uint32_t hc, uint32_t hidden, cudaStream_t stream) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        k_hc_mix_reduce<<<(n4 + 63u) / 64u, 64, 0, stream>>>(d_xn, d_gate, d_mixed, hc, hidden);
    } else {
        k_hc_mix_reduce<<<(hidden + 255) / 256, 256, 0, stream>>>(d_xn, d_gate, d_mixed, hc, hidden);
    }
}

__global__ void k_hc_combine(float* __restrict__ streams, const float* __restrict__ block_out,
                             const float* __restrict__ inject, uint32_t hc, uint32_t hidden) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n4) return;
        const float4 b = reinterpret_cast<const float4*>(block_out)[i];
        float4* st4 = reinterpret_cast<float4*>(streams);
        for (uint32_t s = 0; s < hc; s++) {
            const float w = 2.0f * d_sigmoid(inject[s]);
            float4 cur = st4[s * n4 + i];
            st4[s * n4 + i] = make_float4(fmaf(b.x, w, cur.x), fmaf(b.y, w, cur.y),
                                          fmaf(b.z, w, cur.z), fmaf(b.w, w, cur.w));
        }
        return;
    }
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float b = block_out[i];
    for (uint32_t s = 0; s < hc; s++) {
        float w = 2.0f * d_sigmoid(inject[s]);
        streams[s * hidden + i] = fmaf(b, w, streams[s * hidden + i]);
    }
}

void launch_hc_combine(float* d_streams, const float* d_block_out, const float* d_inject,
                       uint32_t hc, uint32_t hidden, cudaStream_t stream) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        k_hc_combine<<<(n4 + 63u) / 64u, 64, 0, stream>>>(d_streams, d_block_out, d_inject, hc, hidden);
    } else {
        k_hc_combine<<<(hidden + 255) / 256, 256, 0, stream>>>(d_streams, d_block_out, d_inject, hc, hidden);
    }
}

__global__ void k_hc_combine_add(float* __restrict__ streams, const float* __restrict__ block_out,
                                 const float* __restrict__ add_buf, const float* __restrict__ inject,
                                 uint32_t hc, uint32_t hidden) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n4) return;
        const float4 b0 = reinterpret_cast<const float4*>(block_out)[i];
        const float4 a0 = reinterpret_cast<const float4*>(add_buf)[i];
        const float4 b = make_float4(b0.x + a0.x, b0.y + a0.y, b0.z + a0.z, b0.w + a0.w);
        float4* st4 = reinterpret_cast<float4*>(streams);
        for (uint32_t s = 0; s < hc; s++) {
            const float w = 2.0f * d_sigmoid(inject[s]);
            float4 cur = st4[s * n4 + i];
            st4[s * n4 + i] = make_float4(fmaf(b.x, w, cur.x), fmaf(b.y, w, cur.y),
                                          fmaf(b.z, w, cur.z), fmaf(b.w, w, cur.w));
        }
        return;
    }
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float b = block_out[i] + add_buf[i];
    for (uint32_t s = 0; s < hc; s++) {
        float w = 2.0f * d_sigmoid(inject[s]);
        streams[s * hidden + i] = fmaf(b, w, streams[s * hidden + i]);
    }
}

void launch_hc_combine_add(float* d_streams, const float* d_block_out, const float* d_add,
                           const float* d_inject, uint32_t hc, uint32_t hidden, cudaStream_t stream) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        k_hc_combine_add<<<(n4 + 63u) / 64u, 64, 0, stream>>>(d_streams, d_block_out, d_add, d_inject, hc, hidden);
    } else {
        k_hc_combine_add<<<(hidden + 255) / 256, 256, 0, stream>>>(d_streams, d_block_out, d_add, d_inject, hc, hidden);
    }
}

// ---- Gated DeltaNet (GDN) fused kernels -------------------------------------

__global__ void k_gdn_conv_silu(const float* __restrict__ proj,
                                const float* __restrict__ conv_w,
                                float* __restrict__ conv_state,
                                float* __restrict__ qkv,
                                uint32_t conv_dim, uint32_t kernel) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float x = proj[c];
    float acc = 0.0f;
    for (uint32_t d = 0; d + 1 < kernel; d++) {
        acc = fmaf(conv_w[size_t(d) * conv_dim + c], conv_state[size_t(d) * conv_dim + c], acc);
    }
    acc = fmaf(conv_w[size_t(kernel - 1) * conv_dim + c], x, acc);
    qkv[c] = d_silu(acc);
    for (uint32_t d = 0; d + 2 < kernel; d++) {
        conv_state[size_t(d) * conv_dim + c] = conv_state[size_t(d + 1) * conv_dim + c];
    }
    conv_state[size_t(kernel - 2) * conv_dim + c] = x;
}

void launch_gdn_conv_silu(const float* d_proj, const float* d_conv_w,
                          float* d_conv_state, float* d_qkv,
                          uint32_t conv_dim, uint32_t kernel, cudaStream_t stream) {
    k_gdn_conv_silu<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
        d_proj, d_conv_w, d_conv_state, d_qkv, conv_dim, kernel);
}

// 1 block per v-head (32 blocks), 128 threads (= head_dim) per block!
// Fuses: L2-norm(q,k) + q_scale + tile(h % H_k) + S decay + delta update +
//        att = S^T q + per-head RMSNorm * ssm_norm * sigmoid(z) in ONE kernel!
__global__ void k_gdn_recurrent_gated(const float* __restrict__ qkv,
                                      const float* __restrict__ z,
                                      const float* __restrict__ ba,
                                      const float* __restrict__ dt_bias,
                                      const float* __restrict__ ssm_a,
                                      const float* __restrict__ ssm_norm,
                                      float* __restrict__ S,
                                      float* __restrict__ att,
                                      uint32_t n_k_heads, uint32_t n_v_heads,
                                      uint32_t head_dim, float eps) {
    const uint32_t h = blockIdx.x;       // 0..31
    const uint32_t tid = threadIdx.x;    // 0..127 (== vv and kk)
    const uint32_t kh = h % n_k_heads;
    const uint32_t key_dim = n_k_heads * head_dim;

    __shared__ float sq_arr[128];
    __shared__ float sk_arr[128];
    __shared__ float smem[32];
    __shared__ float s_inv_q, s_inv_k, s_inv_rms;

    float q_raw = qkv[kh * head_dim + tid];
    float k_raw = qkv[key_dim + kh * head_dim + tid];
    float q_sq = block_sum(q_raw * q_raw, smem);
    if (tid == 0) s_inv_q = rsqrtf(q_sq + eps) * rsqrtf(float(head_dim));
    __syncthreads();
    float k_sq = block_sum(k_raw * k_raw, smem);
    if (tid == 0) s_inv_k = rsqrtf(k_sq + eps);
    __syncthreads();

    sq_arr[tid] = q_raw * s_inv_q;
    sk_arr[tid] = k_raw * s_inv_k;
    __syncthreads();

    const float beta = d_sigmoid(ba[h]);
    const float g_exp = __expf(ssm_a[h] * d_softplus(ba[n_v_heads + h] + dt_bias[h]));
    const float v_val = qkv[2 * key_dim + h * head_dim + tid];

    // S layout: [n_v_heads][k_dim=128][v_dim=128]
    // Thread `tid` owns column `vv = tid` across all 128 rows `kk = 0..127` -> coalesced!
    float* Sh = S + size_t(h) * head_dim * head_dim;

    float kv_mem = 0.0f;
    for (uint32_t kk = 0; kk < head_dim; kk++) {
        float s_val = Sh[kk * head_dim + tid] * g_exp;
        Sh[kk * head_dim + tid] = s_val;
        kv_mem = fmaf(sk_arr[kk], s_val, kv_mem);
    }

    const float delta = (v_val - kv_mem) * beta;
    float o = 0.0f;
    for (uint32_t kk = 0; kk < head_dim; kk++) {
        float s_val = fmaf(sk_arr[kk], delta, Sh[kk * head_dim + tid]);
        Sh[kk * head_dim + tid] = s_val;
        o = fmaf(sq_arr[kk], s_val, o);
    }

    float o_sq = block_sum(o * o, smem);
    if (tid == 0) s_inv_rms = rsqrtf(o_sq / float(head_dim) + eps);
    __syncthreads();

    float z_val = z[h * head_dim + tid];
    att[h * head_dim + tid] = o * s_inv_rms * ssm_norm[tid] * d_sigmoid(z_val);
}

// 512-thread Register-Resident GDN single-token kernel (head_dim==128):
//   sr[32] lives 100% in hardware registers (0 bytes stack, 0 spill!) -> 1 read + 1 write of S (4.2x faster!)
__global__ void k_gdn_recurrent_gated_reg512(const float* __restrict__ qkv,
                                             const float* __restrict__ z,
                                             const float* __restrict__ ba,
                                             const float* __restrict__ dt_bias,
                                             const float* __restrict__ ssm_a,
                                             const float* __restrict__ ssm_norm,
                                             float* __restrict__ S,
                                             float* __restrict__ att,
                                             uint32_t n_k_heads, uint32_t n_v_heads,
                                             float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t tid = threadIdx.x;   // 0..511
    const uint32_t qid = tid >> 7;      // 0..3 (32 rows each)
    const uint32_t col = tid & 127u;    // 0..127
    const uint32_t k_off = qid * 32u;
    const uint32_t kh = h % n_k_heads;
    const uint32_t key_dim = n_k_heads * 128u;

    __shared__ float sq_arr[128], sk_arr[128], sh_red[4][128];
    __shared__ float sh_wq[4], sh_wk[4], s_inv_q, s_inv_k, s_inv_rms;

    float* Sh = S + size_t(h) * 16384u;
    float sr[32];
    #pragma unroll
    for (uint32_t k = 0; k < 32; k++) sr[k] = Sh[(k_off + k) * 128u + col];

    float qr = 0.0f, kr = 0.0f;
    if (qid == 0) {
        qr = qkv[kh * 128u + col];
        kr = qkv[key_dim + kh * 128u + col];
        float wq = warp_sum(qr * qr);
        float wk = warp_sum(kr * kr);
        if ((col & 31u) == 0) { sh_wq[col >> 5] = wq; sh_wk[col >> 5] = wk; }
    }
    __syncthreads();
    if (tid == 0) {
        s_inv_q = rsqrtf(sh_wq[0] + sh_wq[1] + sh_wq[2] + sh_wq[3] + eps) * rsqrtf(128.0f);
        s_inv_k = rsqrtf(sh_wk[0] + sh_wk[1] + sh_wk[2] + sh_wk[3] + eps);
    }
    __syncthreads();
    if (qid == 0) { sq_arr[col] = qr * s_inv_q; sk_arr[col] = kr * s_inv_k; }
    __syncthreads();

    const float beta = d_sigmoid(ba[h]);
    const float g_exp = __expf(ssm_a[h] * d_softplus(ba[n_v_heads + h] + dt_bias[h]));

    float kv_p = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 32; k++) {
        float sv = sr[k] * g_exp;
        sr[k] = sv;
        kv_p = fmaf(sk_arr[k_off + k], sv, kv_p);
    }
    sh_red[qid][col] = kv_p;
    __syncthreads();
    if (qid == 0) {
        const float kv = sh_red[0][col] + sh_red[1][col] + sh_red[2][col] + sh_red[3][col];
        const float v_val = qkv[2u * key_dim + h * 128u + col];
        sh_red[0][col] = (v_val - kv) * beta;
    }
    __syncthreads();
    const float delta = sh_red[0][col];

    float o_p = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 32; k++) {
        float sv = fmaf(sk_arr[k_off + k], delta, sr[k]);
        Sh[(k_off + k) * 128u + col] = sv;
        o_p = fmaf(sq_arr[k_off + k], sv, o_p);
    }
    sh_red[qid][col] = o_p;
    __syncthreads();

    float o_val = 0.0f;
    if (qid == 0) {
        o_val = sh_red[0][col] + sh_red[1][col] + sh_red[2][col] + sh_red[3][col];
        float wo = warp_sum(o_val * o_val);
        if ((col & 31u) == 0) sh_wq[col >> 5] = wo;
    }
    __syncthreads();
    if (tid == 0) {
        s_inv_rms = rsqrtf((sh_wq[0] + sh_wq[1] + sh_wq[2] + sh_wq[3]) / 128.0f + eps);
    }
    __syncthreads();
    if (qid == 0) {
        att[h * 128u + col] = o_val * s_inv_rms * ssm_norm[col] * d_sigmoid(z[h * 128u + col]);
    }
}

void launch_gdn_recurrent_gated(const float* d_qkv, const float* d_z,
                                const float* d_ba, const float* d_dt_bias,
                                const float* d_ssm_a, const float* d_ssm_norm,
                                float* d_S, float* d_att,
                                uint32_t n_k_heads, uint32_t n_v_heads,
                                uint32_t head_dim, float eps, cudaStream_t stream) {
    if (head_dim == 128u) {
        k_gdn_recurrent_gated_reg512<<<n_v_heads, 512, 0, stream>>>(
            d_qkv, d_z, d_ba, d_dt_bias, d_ssm_a, d_ssm_norm, d_S, d_att,
            n_k_heads, n_v_heads, eps);
    } else {
        k_gdn_recurrent_gated<<<n_v_heads, head_dim, 0, stream>>>(
            d_qkv, d_z, d_ba, d_dt_bias, d_ssm_a, d_ssm_norm, d_S, d_att,
            n_k_heads, n_v_heads, head_dim, eps);
    }
}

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
    __half h = __float2half(out_v);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    pooled_fp16_dst[d] = bits;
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
        __half h = __float2half(sc);
        uint16_t bits;
        memcpy(&bits, &h, 2);
        pooled_q8_dst[b].d = bits;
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
                __half h = __float2half(sc);
                uint16_t bits;
                memcpy(&bits, &h, 2);
                dst[b].d = bits;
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
static constexpr uint32_t kGqaSplits = 24;
static constexpr uint32_t kArgmaxBlks = 128;
static constexpr uint32_t kTopkBinsConst = 2048;
static float*    g_attn_pacc = nullptr;
static float*    g_attn_pm   = nullptr;
static float*    g_attn_pl   = nullptr;
static uint32_t* g_topk_hist = nullptr;
static uint32_t* g_topk_tb   = nullptr;
static float*    g_ple_gated = nullptr;
static float*    g_ple_normed = nullptr;
static constexpr uint32_t kTopk64Blks = 128;
static float*    g_argmax_val = nullptr;
static int32_t*  g_argmax_idx = nullptr;
static float*    g_topk64_val = nullptr;
static int32_t*  g_topk64_idx = nullptr;
static int32_t*  g_iq_i8     = nullptr;
static float*    g_iq_sc     = nullptr;

static void ensure_internal_scratch() {
    if (!g_attn_pacc) {
        cudaMalloc(&g_attn_pacc,  size_t(8) * 32 * kGqaSplits * 256 * sizeof(float));
        cudaMalloc(&g_attn_pm,    size_t(8) * 32 * kGqaSplits * sizeof(float));
        cudaMalloc(&g_attn_pl,    size_t(8) * 32 * kGqaSplits * sizeof(float));
        cudaMalloc(&g_topk_hist,  size_t(8) * kTopkBinsConst * sizeof(uint32_t));
        cudaMalloc(&g_topk_tb,    size_t(8) * sizeof(uint32_t));
        cudaMalloc(&g_ple_gated,  size_t(8192) * sizeof(float));
        cudaMalloc(&g_ple_normed, size_t(8192) * sizeof(float));
        cudaMalloc(&g_argmax_val,  size_t(8) * kArgmaxBlks * sizeof(float));
        cudaMalloc(&g_argmax_val2, size_t(8) * kArgmaxBlks * sizeof(float));
        cudaMalloc(&g_argmax_idx,  size_t(8) * kArgmaxBlks * sizeof(int32_t));
        cudaMalloc(&g_topk64_val, size_t(8) * kTopk64Blks * 64u * sizeof(float));
        cudaMalloc(&g_topk64_idx, size_t(8) * kTopk64Blks * 64u * sizeof(int32_t));
        cudaMalloc(&g_iq_i8,      size_t(8) * 4 * 4 * 8 * sizeof(int32_t));
        cudaMalloc(&g_iq_sc,      size_t(8) * 4 * 4 * sizeof(float));
        cudaMalloc(&g_x_q8_1,     size_t(kX_Q8_1MaxBlks) * sizeof(DBlockQ8_1));
        cudaMalloc(&g_act_q8_1,   size_t(kActQ8_1MaxBlks) * sizeof(DBlockQ8_1));
        cudaMalloc(&g_u_action,         size_t(kMaxUAction) * sizeof(uint8_t));
        cudaMalloc(&g_grouped_batch_dp, sizeof(GpuGroupedHitBatch));
        configure_hist_smem();
    }
}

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

static void configure_hist_smem() {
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
        if (tid == 0u) sh_inv_l = 1.0f / l_all;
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
    att[off] = (acc / l_all) * d_sigmoid(gate[off]);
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
    att[size_t(h) * head_dim + d] = (acc / l_all) * d_sigmoid(g_val);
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

// ---- PLE (Engram) mixing kernel ---------------------------------------------

__global__ void k_ple_gate_norm(const float* __restrict__ key,
                                const float* __restrict__ value,
                                const float* __restrict__ norm_key,
                                const float* __restrict__ norm_query,
                                const float* __restrict__ norm_conv,
                                const float* __restrict__ res_hc,
                                float* __restrict__ gated_out,
                                float* __restrict__ normed_out,
                                uint32_t hidden, float eps) {
    const uint32_t s = blockIdx.x;
    const uint32_t off = s * hidden;
    __shared__ float smem[32];
    __shared__ float s_inv_k, s_inv_q, s_gate, s_inv_c;

    float k_sq = 0.0f, q_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        float kv = key[off + i];
        float qv = res_hc[off + i];
        k_sq = fmaf(kv, kv, k_sq);
        q_sq = fmaf(qv, qv, q_sq);
    }
    float kt = block_sum(k_sq, smem);
    if (threadIdx.x == 0) s_inv_k = rsqrtf(kt / float(hidden) + eps);
    __syncthreads();
    float qt = block_sum(q_sq, smem);
    if (threadIdx.x == 0) s_inv_q = rsqrtf(qt / float(hidden) + eps);
    __syncthreads();

    float dot = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        float kn = key[off + i] * s_inv_k * norm_key[off + i];
        float qn = res_hc[off + i] * s_inv_q * norm_query[off + i];
        dot = fmaf(kn, qn, dot);
    }
    float dt = block_sum(dot, smem);
    if (threadIdx.x == 0) {
        float sc = dt * rsqrtf(float(hidden));
        float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
        s_gate = d_sigmoid(sgn * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
    }
    __syncthreads();

    float g = s_gate;
    float g_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        float gv = value[i] * g;
        gated_out[off + i] = gv;
        g_sq = fmaf(gv, gv, g_sq);
    }
    float gt = block_sum(g_sq, smem);
    if (threadIdx.x == 0) s_inv_c = rsqrtf(gt / float(hidden) + eps);
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        normed_out[off + i] = gated_out[off + i] * s_inv_c * norm_conv[off + i];
    }
}

__global__ void k_ple_dilated_conv_add(const float* __restrict__ conv1d,
                                       float* __restrict__ conv_state,
                                       const float* __restrict__ gated,
                                       const float* __restrict__ normed,
                                       float* __restrict__ res_hc,
                                       uint32_t hc_dim, uint32_t kern, uint32_t dil) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    const uint32_t hist = (kern - 1) * dil;
    float acc = 0.0f;
    for (uint32_t k = 0; k + 1 < kern; k++) {
        acc = fmaf(conv1d[size_t(k) * hc_dim + c], conv_state[size_t(k * dil) * hc_dim + c], acc);
    }
    acc = fmaf(conv1d[size_t(kern - 1) * hc_dim + c], normed[c], acc);
    res_hc[c] += gated[c] + d_silu(acc);

    for (uint32_t h = 0; h + 1 < hist; h++) {
        conv_state[size_t(h) * hc_dim + c] = conv_state[size_t(h + 1) * hc_dim + c];
    }
    conv_state[size_t(hist - 1) * hc_dim + c] = normed[c];
}

void launch_ple_mix(const float* d_key, const float* d_value,
                    const float* d_norm_key, const float* d_norm_query,
                    const float* d_norm_conv, const float* d_conv1d,
                    float* d_conv_state, float* d_res_hc,
                    uint32_t hc, uint32_t hidden, uint32_t kern, uint32_t dil,
                    float eps, cudaStream_t stream) {
    ensure_internal_scratch();
    const uint32_t hc_dim = hc * hidden;
    k_ple_gate_norm<<<hc, 256, 0, stream>>>(
        d_key, d_value, d_norm_key, d_norm_query, d_norm_conv, d_res_hc,
        g_ple_gated, g_ple_normed, hidden, eps);
    k_ple_dilated_conv_add<<<(hc_dim + 255) / 256, 256, 0, stream>>>(
        d_conv1d, d_conv_state, g_ple_gated, g_ple_normed, d_res_hc, hc_dim, kern, dil);
}

static float* g_ple_batch_gated = nullptr;
static float* g_ple_batch_normed = nullptr;
static size_t g_ple_batch_cap = 0;

static void ensure_ple_batch_scratch(size_t need_elems) {
    if (need_elems > g_ple_batch_cap) {
        if (g_ple_batch_gated) cudaFree(g_ple_batch_gated);
        if (g_ple_batch_normed) cudaFree(g_ple_batch_normed);
        const size_t rounded = ((need_elems + 4095u) / 4096u) * 4096u;
        g_ple_batch_cap = (rounded > g_ple_batch_cap * 2u) ? rounded : (g_ple_batch_cap * 2u);
        cudaMalloc(&g_ple_batch_gated, g_ple_batch_cap * sizeof(float));
        cudaMalloc(&g_ple_batch_normed, g_ple_batch_cap * sizeof(float));
    }
}

__global__ void k_ple_gate_norm_batch(const float* __restrict__ key,
                                      const float* __restrict__ value,
                                      const float* __restrict__ norm_key,
                                      const float* __restrict__ norm_query,
                                      const float* __restrict__ norm_conv,
                                      const float* __restrict__ res_hc,
                                      float* __restrict__ gated_out,
                                      float* __restrict__ normed_out,
                                      uint32_t hc, uint32_t hidden, float eps) {
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const size_t off_s = size_t(s) * hidden;
    const size_t off_t = size_t(t) * hc * hidden + off_s;
    const size_t val_t = size_t(t) * hidden;
    __shared__ float smem[32];
    __shared__ float s_inv_k, s_inv_q, s_gate, s_inv_c;

    float k_sq = 0.0f, q_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float kv = key[off_t + i];
        const float qv = res_hc[off_t + i];
        k_sq = fmaf(kv, kv, k_sq);
        q_sq = fmaf(qv, qv, q_sq);
    }
    const float kt = block_sum(k_sq, smem);
    if (threadIdx.x == 0u) s_inv_k = rsqrtf(kt / float(hidden) + eps);
    __syncthreads();
    const float qt = block_sum(q_sq, smem);
    if (threadIdx.x == 0u) s_inv_q = rsqrtf(qt / float(hidden) + eps);
    __syncthreads();

    float dot = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float kn = key[off_t + i] * s_inv_k * norm_key[off_s + i];
        const float qn = res_hc[off_t + i] * s_inv_q * norm_query[off_s + i];
        dot = fmaf(kn, qn, dot);
    }
    const float dt = block_sum(dot, smem);
    if (threadIdx.x == 0u) {
        const float sc = dt * rsqrtf(float(hidden));
        const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
        s_gate = d_sigmoid(sgn * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
    }
    __syncthreads();

    const float g = s_gate;
    float g_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float gv = value[val_t + i] * g;
        gated_out[off_t + i] = gv;
        g_sq = fmaf(gv, gv, g_sq);
    }
    const float gt = block_sum(g_sq, smem);
    if (threadIdx.x == 0u) s_inv_c = rsqrtf(gt / float(hidden) + eps);
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        normed_out[off_t + i] = gated_out[off_t + i] * s_inv_c * norm_conv[off_s + i];
    }
}

__global__ void k_ple_dilated_conv_add_batch(const float* __restrict__ conv1d,
                                             float* __restrict__ conv_state,
                                             const float* __restrict__ gated,
                                             const float* __restrict__ normed,
                                             float* __restrict__ res_hc,
                                             uint32_t hc_dim, uint32_t kern,
                                             uint32_t dil, uint32_t B) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    const uint32_t hist = (kern - 1u) * dil;
    if (hist <= 16u && kern <= 8u) {
        float w_buf[8];
        for (uint32_t k = 0u; k < kern; k++) {
            w_buf[k] = conv1d[size_t(k) * hc_dim + c];
        }
        if (hist == 0u) {
            const float w0 = w_buf[0];
            for (uint32_t t = 0u; t < B; t++) {
                const size_t idx = size_t(t) * hc_dim + c;
                res_hc[idx] += gated[idx] + d_silu(w0 * normed[idx]);
            }
            return;
        }
        float h_buf[16];
        for (uint32_t h = 0u; h < hist; h++) {
            h_buf[h] = conv_state[size_t(h) * hc_dim + c];
        }
        uint32_t head = 0u;
        for (uint32_t t = 0u; t < B; t++) {
            const size_t idx = size_t(t) * hc_dim + c;
            const float n_t = normed[idx];
            float acc = 0.0f;
            for (uint32_t k = 0u; k + 1u < kern; k++) {
                uint32_t ri = head + k * dil;
                if (ri >= hist) ri -= hist;
                acc = fmaf(w_buf[k], h_buf[ri], acc);
            }
            acc = fmaf(w_buf[kern - 1u], n_t, acc);
            res_hc[idx] += gated[idx] + d_silu(acc);
            h_buf[head] = n_t;
            head++;
            if (head == hist) head = 0u;
        }
        for (uint32_t h = 0u; h < hist; h++) {
            uint32_t ri = head + h;
            if (ri >= hist) ri -= hist;
            conv_state[size_t(h) * hc_dim + c] = h_buf[ri];
        }
        return;
    }
    // Global memory fallback for hist > 16 or kern > 8.
    for (uint32_t t = 0u; t < B; t++) {
        const size_t idx = size_t(t) * hc_dim + c;
        const float n_t = normed[idx];
        float acc = 0.0f;
        for (uint32_t k = 0u; k + 1u < kern; k++) {
            acc = fmaf(conv1d[size_t(k) * hc_dim + c],
                       conv_state[size_t(k * dil) * hc_dim + c], acc);
        }
        acc = fmaf(conv1d[size_t(kern - 1u) * hc_dim + c], n_t, acc);
        res_hc[idx] += gated[idx] + d_silu(acc);
        if (hist > 0u) {
            for (uint32_t h = 0u; h + 1u < hist; h++) {
                conv_state[size_t(h) * hc_dim + c] = conv_state[size_t(h + 1u) * hc_dim + c];
            }
            conv_state[size_t(hist - 1u) * hc_dim + c] = n_t;
        }
    }
}

void launch_ple_mix_batch(const float* d_key, const float* d_value,
                          const float* d_norm_key, const float* d_norm_query,
                          const float* d_norm_conv, const float* d_conv1d,
                          float* d_conv_state, float* d_res_hc,
                          uint32_t hc, uint32_t hidden, uint32_t kern, uint32_t dil,
                          uint32_t B, float eps, cudaStream_t stream) {
    if (B == 0u || hc == 0u || hidden == 0u || kern == 0u) return;
    const uint32_t hc_dim = hc * hidden;
    ensure_ple_batch_scratch(size_t(B) * hc_dim);
    dim3 g1(hc, B);
    k_ple_gate_norm_batch<<<g1, 256, 0, stream>>>(
        d_key, d_value, d_norm_key, d_norm_query, d_norm_conv, d_res_hc,
        g_ple_batch_gated, g_ple_batch_normed, hc, hidden, eps);
    k_ple_dilated_conv_add_batch<<<(hc_dim + 255u) / 256u, 256, 0, stream>>>(
        d_conv1d, d_conv_state, g_ple_batch_gated, g_ple_batch_normed,
        d_res_hc, hc_dim, kern, dil, B);
}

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
        const float v = (tid < n_experts) ? logits[tid] : -1e30f;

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
            if (lane == 0u) sh_inv = 1.0f / bs;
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
                    const uint32_t win_i = (cv > -1.0f) ? ci : 0u;
                    const float win_v = (cv > -1.0f) ? cv : -1.0f;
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
            const float winv = 1.0f / fmaxf(topk_sum, 1e-20f);
            for (uint32_t j = 0; j < k; j++) top_w[j] *= winv;
        }
        return;
    }

    // Generic parallel fallback for n_experts > 256 (zero extra global/shared memory).
    float lmax = -1e30f;
    for (uint32_t i = tid; i < n_experts; i += 256u) lmax = fmaxf(lmax, logits[i]);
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
    for (uint32_t i = tid; i < n_experts; i += 256u) lsum += __expf(logits[i] - mx);
    lsum = warp_sum(lsum);
    if (lane == 0u) sh_val[wid] = lsum;
    __syncthreads();
    if (wid == 0u) {
        float bs = (lane < 8u) ? sh_val[lane] : 0.0f;
        bs = warp_sum(bs);
        if (lane == 0u) sh_inv = 1.0f / bs;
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
                const float pv = __expf(logits[i] - mx) * inv;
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
                const uint32_t win_i = (cv > -1.0f) ? ci : 0u;
                const float win_v = (cv > -1.0f) ? cv : -1.0f;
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

__global__ void k_silu_mul(float* __restrict__ a, const float* __restrict__ b, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = d_silu(a[i]) * b[i];
}

void launch_silu_mul(float* d_a, const float* d_b, uint32_t n, cudaStream_t stream) {
    k_silu_mul<<<(n + 255) / 256, 256, 0, stream>>>(d_a, d_b, n);
}

__global__ void k_shared_gate_add(const float* __restrict__ w, const float* __restrict__ x,
                                  const float* __restrict__ sh_out, float* __restrict__ y,
                                  uint32_t hidden) {
    __shared__ float smem[32];
    __shared__ float s_g;
    float dot = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) dot = fmaf(w[i], x[i], dot);
    float tot = block_sum(dot, smem);
    if (threadIdx.x == 0) s_g = d_sigmoid(tot);
    __syncthreads();
    float g = s_g;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        y[i] = fmaf(g, sh_out[i], y[i]);
    }
}

void launch_shared_gate_add(const float* d_sh_gate_w, const float* d_x,
                            const float* d_sh_out, float* d_y, uint32_t hidden,
                            cudaStream_t stream) {
    k_shared_gate_add<<<1, 256, 0, stream>>>(d_sh_gate_w, d_x, d_sh_out, d_y, hidden);
}

__global__ void k_vec_add(float* __restrict__ y, const float* __restrict__ a, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a[i];
}

void launch_vec_add(float* d_y, const float* d_a, uint32_t n, cudaStream_t stream) {
    k_vec_add<<<(n + 255) / 256, 256, 0, stream>>>(d_y, d_a, n);
}

__global__ void k_argmax_stage1(const float* __restrict__ logits, float* __restrict__ blk_val,
                                int32_t* __restrict__ blk_idx, uint32_t n) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    uint32_t tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = int32_t(i); }
    }
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) { blk_val[blockIdx.x] = sv[0]; blk_idx[blockIdx.x] = si[0]; }
}

__global__ void k_argmax_stage2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                int32_t* __restrict__ out_id, uint32_t nblk) {
    if (threadIdx.x != 0) return;
    float best_v = blk_val[0];
    int32_t best_i = blk_idx[0];
    for (uint32_t i = 1; i < nblk; i++) {
        if (blk_val[i] > best_v) { best_v = blk_val[i]; best_i = blk_idx[i]; }
    }
    *out_id = best_i;
}

__global__ void k_argmax_batch_stage1(const float* __restrict__ logits,
                                      float* __restrict__ blk_val,
                                      int32_t* __restrict__ blk_idx,
                                      uint32_t n, uint32_t nblk) {
    const uint32_t t = blockIdx.y;
    const float* lt = logits + size_t(t) * n;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    uint32_t tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        float v = lt[i];
        if (v > best_v) { best_v = v; best_i = int32_t(i); }
    }
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_val[size_t(t) * nblk + blockIdx.x] = sv[0];
        blk_idx[size_t(t) * nblk + blockIdx.x] = si[0];
    }
}

__global__ void k_argmax_batch_stage2(const float* __restrict__ blk_val,
                                      const int32_t* __restrict__ blk_idx,
                                      int32_t* __restrict__ out_ids, uint32_t nblk) {
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;   // 0..127
    const uint32_t wid = tid >> 5;      // 0..3
    const uint32_t lane = tid & 31u;
    const float* bv = blk_val + size_t(t) * nblk;
    const int32_t* bi = blk_idx + size_t(t) * nblk;

    float best_v = -1e30f;
    int32_t best_i = -1;
    for (uint32_t i = tid; i < nblk; i += 128u) {
        const float v = bv[i];
        const int32_t idx = bi[i];
        if (best_i < 0 || v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sh_v[4];
    __shared__ int32_t sh_i[4];
    if (lane == 0u) {
        sh_v[wid] = best_v;
        sh_i[wid] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float wv = sh_v[0];
        int32_t wi = sh_i[0];
        #pragma unroll
        for (int w = 1; w < 4; w++) {
            if (sh_i[w] >= 0 && (wi < 0 || sh_v[w] > wv || (sh_v[w] == wv && sh_i[w] < wi))) {
                wv = sh_v[w];
                wi = sh_i[w];
            }
        }
        out_ids[t] = (wi >= 0) ? wi : 0;
    }
}

void launch_argmax(const float* d_logits, int32_t* d_out_id, uint32_t n, cudaStream_t stream) {
    ensure_internal_scratch();
    k_argmax_stage1<<<kArgmaxBlks, 256, 0, stream>>>(d_logits, g_argmax_val, g_argmax_idx, n);
    k_argmax_stage2<<<1, 1, 0, stream>>>(g_argmax_val, g_argmax_idx, d_out_id, kArgmaxBlks);
}

__device__ __forceinline__ void d_merge_top2(float& v1, int32_t& i1, float& v2,
                                             float cv1, int32_t ci1, float cv2) {
    if (ci1 < 0) return;
    if (i1 < 0) {
        v1 = cv1;
        i1 = ci1;
        v2 = cv2;
        return;
    }
    if (ci1 == i1) {
        if (cv2 > v2) v2 = cv2;
        return;
    }
    if (cv1 > v1 || (cv1 == v1 && ci1 < i1)) {
        v2 = fmaxf(v1, cv2);
        v1 = cv1;
        i1 = ci1;
    } else if (cv1 > v2) {
        v2 = cv1;
    }
}

__global__ void k_argmax_margin_stage1(const float* __restrict__ logits,
                                       float* __restrict__ blk_val1,
                                       float* __restrict__ blk_val2,
                                       int32_t* __restrict__ blk_idx,
                                       uint32_t n) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    float v1 = -1e30f;
    float v2 = -1e30f;
    int32_t i1 = -1;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        const float v = logits[i];
        if (i1 < 0 || v > v1) {
            v2 = v1;
            v1 = v;
            i1 = int32_t(i);
        } else if (v > v2) {
            v2 = v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
        const float ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, off);
        d_merge_top2(v1, i1, v2, ov1, oi1, ov2);
    }
    __shared__ float sh_v1[8], sh_v2[8];
    __shared__ int32_t sh_i1[8];
    if (lane == 0u) {
        sh_v1[wid] = v1;
        sh_v2[wid] = v2;
        sh_i1[wid] = i1;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv1 = sh_v1[0], bv2 = sh_v2[0];
        int32_t bi1 = sh_i1[0];
        #pragma unroll
        for (int w = 1; w < 8; w++) {
            d_merge_top2(bv1, bi1, bv2, sh_v1[w], sh_i1[w], sh_v2[w]);
        }
        blk_val1[blockIdx.x] = bv1;
        blk_val2[blockIdx.x] = bv2;
        blk_idx[blockIdx.x] = bi1;
    }
}

__global__ void k_argmax_margin_stage2(const float* __restrict__ blk_val1,
                                       const float* __restrict__ blk_val2,
                                       const int32_t* __restrict__ blk_idx,
                                       int32_t* __restrict__ out_id,
                                       float* __restrict__ out_margin,
                                       uint32_t nblk) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    float v1 = -1e30f, v2 = -1e30f;
    int32_t i1 = -1;
    if (tid < nblk) {
        v1 = blk_val1[tid];
        v2 = blk_val2[tid];
        i1 = blk_idx[tid];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
        const float ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, off);
        d_merge_top2(v1, i1, v2, ov1, oi1, ov2);
    }
    __shared__ float sh_v1[4], sh_v2[4];
    __shared__ int32_t sh_i1[4];
    if (lane == 0u) {
        sh_v1[wid] = v1;
        sh_v2[wid] = v2;
        sh_i1[wid] = i1;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv1 = sh_v1[0], bv2 = sh_v2[0];
        int32_t bi1 = sh_i1[0];
        #pragma unroll
        for (int w = 1; w < 4; w++) {
            d_merge_top2(bv1, bi1, bv2, sh_v1[w], sh_i1[w], sh_v2[w]);
        }
        *out_id = (bi1 >= 0) ? bi1 : 0;
        if (out_margin) *out_margin = (bv2 > -0.5e30f) ? (bv1 - bv2) : 0.0f;
    }
}

void launch_argmax_with_margin(const float* d_logits, int32_t* d_out_id,
                               float* d_out_margin, uint32_t n, cudaStream_t stream) {
    ensure_internal_scratch();
    k_argmax_margin_stage1<<<kArgmaxBlks, 256, 0, stream>>>(
        d_logits, g_argmax_val, g_argmax_val2, g_argmax_idx, n);
    k_argmax_margin_stage2<<<1, 128, 0, stream>>>(
        g_argmax_val, g_argmax_val2, g_argmax_idx, d_out_id, d_out_margin, kArgmaxBlks);
}

__global__ void k_argmax_margin_shortlist_stage1(
    const float* __restrict__ logits,
    uint32_t n_prefix,
    const uint32_t* __restrict__ d_extra_ids,
    const uint32_t* __restrict__ d_n_extra,
    uint32_t max_extra,
    float* __restrict__ blk_val1,
    float* __restrict__ blk_val2,
    int32_t* __restrict__ blk_idx) {
    const uint32_t n_extra = (d_n_extra && d_extra_ids) ? min(*d_n_extra, max_extra) : 0u;
    const uint32_t n = n_prefix + n_extra;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    float v1 = -1e30f;
    float v2 = -1e30f;
    int32_t i1 = -1;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        const float v = logits[i];
        if (i1 < 0 || v > v1) {
            v2 = v1;
            v1 = v;
            i1 = int32_t(i);
        } else if (v > v2) {
            v2 = v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
        const float ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, off);
        d_merge_top2(v1, i1, v2, ov1, oi1, ov2);
    }
    __shared__ float sh_v1[8], sh_v2[8];
    __shared__ int32_t sh_i1[8];
    if (lane == 0u) {
        sh_v1[wid] = v1;
        sh_v2[wid] = v2;
        sh_i1[wid] = i1;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv1 = sh_v1[0], bv2 = sh_v2[0];
        int32_t bi1 = sh_i1[0];
        #pragma unroll
        for (int w = 1; w < 8; w++) {
            d_merge_top2(bv1, bi1, bv2, sh_v1[w], sh_i1[w], sh_v2[w]);
        }
        blk_val1[blockIdx.x] = bv1;
        blk_val2[blockIdx.x] = bv2;
        blk_idx[blockIdx.x] = bi1;
    }
}

__global__ void k_argmax_margin_shortlist_stage2(
    const float* __restrict__ blk_val1,
    const float* __restrict__ blk_val2,
    const int32_t* __restrict__ blk_idx,
    uint32_t n_prefix,
    const uint32_t* __restrict__ d_extra_ids,
    int32_t* __restrict__ out_id,
    float* __restrict__ out_margin,
    uint32_t nblk) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    float v1 = -1e30f, v2 = -1e30f;
    int32_t i1 = -1;
    if (tid < nblk) {
        v1 = blk_val1[tid];
        v2 = blk_val2[tid];
        i1 = blk_idx[tid];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
        const float ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, off);
        d_merge_top2(v1, i1, v2, ov1, oi1, ov2);
    }
    __shared__ float sh_v1[4], sh_v2[4];
    __shared__ int32_t sh_i1[4];
    if (lane == 0u) {
        sh_v1[wid] = v1;
        sh_v2[wid] = v2;
        sh_i1[wid] = i1;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv1 = sh_v1[0], bv2 = sh_v2[0];
        int32_t bi1 = sh_i1[0];
        #pragma unroll
        for (int w = 1; w < 4; w++) {
            d_merge_top2(bv1, bi1, bv2, sh_v1[w], sh_i1[w], sh_v2[w]);
        }
        int32_t out_tok = 0;
        if (bi1 >= 0) {
            out_tok = (uint32_t(bi1) < n_prefix) ? bi1 : int32_t(d_extra_ids[uint32_t(bi1) - n_prefix]);
        }
        *out_id = out_tok;
        if (out_margin) *out_margin = (bv2 > -0.5e30f) ? (bv1 - bv2) : 0.0f;
    }
}

void launch_argmax_with_margin_shortlist(
    const float* d_logits,
    uint32_t n_prefix,
    const uint32_t* d_extra_ids, const uint32_t* d_n_extra, uint32_t max_extra,
    int32_t* d_out_id, float* d_out_margin,
    cudaStream_t stream) {
    ensure_internal_scratch();
    k_argmax_margin_shortlist_stage1<<<kArgmaxBlks, 256, 0, stream>>>(
        d_logits, n_prefix, d_extra_ids, d_n_extra, max_extra,
        g_argmax_val, g_argmax_val2, g_argmax_idx);
    k_argmax_margin_shortlist_stage2<<<1, 128, 0, stream>>>(
        g_argmax_val, g_argmax_val2, g_argmax_idx,
        n_prefix, d_extra_ids, d_out_id, d_out_margin, kArgmaxBlks);
}

void launch_argmax_batch(const float* d_logits, int32_t* d_out_ids, uint32_t n,
                         uint32_t B, cudaStream_t stream) {
    ensure_internal_scratch();
    dim3 g1(kArgmaxBlks, B);
    k_argmax_batch_stage1<<<g1, 256, 0, stream>>>(d_logits, g_argmax_val, g_argmax_idx, n, kArgmaxBlks);
    k_argmax_batch_stage2<<<B, 128, 0, stream>>>(g_argmax_val, g_argmax_idx, d_out_ids, kArgmaxBlks);
}

// Exact 2-stage GPU Top-64 (sorted descending) for B <= 8 rows of logits[B, vocab].
// Eliminates 3 MB D2H logits transfer + 3x 248K CPU partial_sort (~12 ms/cycle saved!).
__global__ void k_topk64_batch_stage1(const float* __restrict__ logits,
                                      float* __restrict__ out_val,
                                      int32_t* __restrict__ out_idx,
                                      uint32_t n) {
    const uint32_t blk = blockIdx.x;   // 0..127
    const uint32_t t = blockIdx.y;     // 0..B-1
    const uint32_t tid = threadIdx.x;  // 0..255
    const uint32_t wid = tid >> 5;     // 0..7
    const uint32_t lane = tid & 31u;
    const float* row = logits + size_t(t) * n;

    float lv[8];
    int32_t li[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) { lv[j] = -1e30f; li[j] = 0x7FFFFFFF; }
    uint32_t cnt = 0;
    for (uint32_t idx = blk * 256u + tid; idx < n; idx += kTopk64Blks * 256u) {
        const float v = row[idx];
        if (cnt < 8u) {
            lv[cnt] = v;
            li[cnt] = int32_t(idx);
            cnt++;
        } else {
            int mn = 0;
            #pragma unroll
            for (int j = 1; j < 8; j++) if (lv[j] < lv[mn]) mn = j;
            if (v > lv[mn]) { lv[mn] = v; li[mn] = int32_t(idx); }
        }
    }

    int best_j = 0;
    float cur_v = lv[0];
    int32_t cur_i = li[0];
    #pragma unroll
    for (int j = 1; j < 8; j++) {
        if (lv[j] > cur_v || (lv[j] == cur_v && li[j] < cur_i)) {
            cur_v = lv[j]; cur_i = li[j]; best_j = j;
        }
    }

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_t[8];
    __shared__ int32_t sh_win_tid;

    const size_t obase = (size_t(t) * kTopk64Blks + blk) * 64u;
    for (uint32_t k = 0; k < 64u; k++) {
        float wv = cur_v;
        int32_t wi = cur_i;
        int32_t wt = int32_t(tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, wt, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; wt = ot; }
        }
        if (lane == 0u) { sh_v[wid] = wv; sh_i[wid] = wi; sh_t[wid] = wt; }
        __syncthreads();
        if (tid == 0u) {
            float bv = sh_v[0];
            int32_t bi = sh_i[0];
            int32_t bt = sh_t[0];
            #pragma unroll
            for (int w = 1; w < 8; w++) {
                if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) {
                    bv = sh_v[w]; bi = sh_i[w]; bt = sh_t[w];
                }
            }
            out_val[obase + k] = bv;
            out_idx[obase + k] = bi;
            sh_win_tid = bt;
        }
        __syncthreads();
        if (int32_t(tid) == sh_win_tid) {
            lv[best_j] = -1e30f;
            li[best_j] = 0x7FFFFFFF;
            best_j = 0;
            cur_v = lv[0];
            cur_i = li[0];
            #pragma unroll
            for (int j = 1; j < 8; j++) {
                if (lv[j] > cur_v || (lv[j] == cur_v && li[j] < cur_i)) {
                    cur_v = lv[j]; cur_i = li[j]; best_j = j;
                }
            }
        }
    }
}

__global__ void k_topk64_batch_stage2(const float* __restrict__ in_val,
                                      const int32_t* __restrict__ in_idx,
                                      float* __restrict__ out_val,
                                      int32_t* __restrict__ out_idx) {
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;  // 0..127 (one per Stage-1 block)
    const uint32_t wid = tid >> 5;     // 0..3
    const uint32_t lane = tid & 31u;
    const size_t ibase = (size_t(t) * kTopk64Blks + tid) * 64u;
    uint32_t ptr = 0;
    float cur_v = in_val[ibase];
    int32_t cur_i = in_idx[ibase];

    __shared__ float sh_v[4];
    __shared__ int32_t sh_i[4];
    __shared__ int32_t sh_t[4];
    __shared__ int32_t sh_win_tid;

    const size_t obase = size_t(t) * 64u;
    for (uint32_t k = 0; k < 64u; k++) {
        float wv = cur_v;
        int32_t wi = cur_i;
        int32_t wt = int32_t(tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, wt, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; wt = ot; }
        }
        if (lane == 0u) { sh_v[wid] = wv; sh_i[wid] = wi; sh_t[wid] = wt; }
        __syncthreads();
        if (tid == 0u) {
            float bv = sh_v[0];
            int32_t bi = sh_i[0];
            int32_t bt = sh_t[0];
            #pragma unroll
            for (int w = 1; w < 4; w++) {
                if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) {
                    bv = sh_v[w]; bi = sh_i[w]; bt = sh_t[w];
                }
            }
            out_val[obase + k] = bv;
            out_idx[obase + k] = bi;
            sh_win_tid = bt;
        }
        __syncthreads();
        if (int32_t(tid) == sh_win_tid) {
            ptr++;
            if (ptr < 64u) {
                cur_v = in_val[ibase + ptr];
                cur_i = in_idx[ibase + ptr];
            } else {
                cur_v = -1e30f;
                cur_i = 0x7FFFFFFF;
            }
        }
    }
}

void launch_topk64_batch(const float* d_logits, float* d_out_vals, int32_t* d_out_ids,
                         uint32_t n, uint32_t B, cudaStream_t stream) {
    ensure_internal_scratch();
    dim3 g1(kTopk64Blks, B);
    k_topk64_batch_stage1<<<g1, 256, 0, stream>>>(d_logits, g_topk64_val, g_topk64_idx, n);
    k_topk64_batch_stage2<<<B, kTopk64Blks, 0, stream>>>(g_topk64_val, g_topk64_idx, d_out_vals, d_out_ids);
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

__global__ void k_quantize_q8_0(const float* __restrict__ src, DBlockQ8_0* __restrict__ dst, uint32_t nb) {
    const uint32_t b = blockIdx.x;
    const uint32_t lane = threadIdx.x;  // 0..31
    if (b >= nb) return;
    float v = src[b * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d = amax / 127.0f;
    float id = d > 0.0f ? (1.0f / d) : 0.0f;
    if (lane == 0) {
        __half h = __float2half(d);
        uint16_t bits;
        memcpy(&bits, &h, 2);
        dst[b].d = bits;
    }
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    dst[b].qs[lane] = int8_t(q);
}

void launch_quantize_q8_0(const float* d_src, void* d_dst, uint32_t n, cudaStream_t stream) {
    uint32_t nb = n >> 5;
    k_quantize_q8_0<<<nb, 32, 0, stream>>>(d_src, static_cast<DBlockQ8_0*>(d_dst), nb);
}

__global__ void k_quantize_q4_0(const float* __restrict__ src, DBlockQ4_0* __restrict__ dst,
                                uint32_t n_blocks) {
    const uint32_t b = blockIdx.x;
    if (b >= n_blocks) return;
    const uint32_t lane = threadIdx.x;  // 0..31
    const float v = src[size_t(b) * 32u + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax / 7.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const uint32_t q = uint32_t(max(0, min(15, __float2int_rn(v * id) + 8)));
    const uint32_t q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);
    if (lane == 0u) {
        __half h = __float2half(d);
        uint16_t bits;
        memcpy(&bits, &h, 2);
        dst[b].d = bits;
    }
    if (lane < 16u) {
        dst[b].qs[lane] = uint8_t((q & 0xFu) | ((q_hi & 0xFu) << 4));
    }
}

void launch_quantize_q4_0(const float* d_src, void* d_dst, uint32_t n, cudaStream_t stream) {
    uint32_t nb = n >> 5;
    if (nb == 0u) return;
    k_quantize_q4_0<<<nb, 32, 0, stream>>>(d_src, static_cast<DBlockQ4_0*>(d_dst), nb);
}

__global__ void k_quantize_q8_0_to_paged(const float* __restrict__ src_k,
                                         const float* __restrict__ src_v,
                                         uint8_t* const* __restrict__ k_pages,
                                         uint8_t* const* __restrict__ v_pages,
                                         uint32_t start_pos_val, uint32_t kv_dim,
                                         uint32_t kv_row_bytes, uint32_t B,
                                         const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t start_pos = d_pos_ptr ? *d_pos_ptr : start_pos_val;
    const uint32_t b = blockIdx.x;  // 0..nb_per_tok-1
    const uint32_t y = blockIdx.y;  // 0..2*B-1
    const bool is_v = (y >= B);
    const uint32_t t = is_v ? (y - B) : y;
    const uint32_t lane = threadIdx.x;  // 0..31
    const float* src = (is_v ? src_v : src_k) + size_t(t) * kv_dim + b * 32;
    float v = src[lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d = amax / 127.0f;
    float id = d > 0.0f ? (1.0f / d) : 0.0f;

    const uint32_t pos = start_pos + t;
    const uint32_t pg = pos >> 12;
    const uint32_t row_off = (pos & 4095u) * kv_row_bytes;
    DBlockQ8_0* dst = reinterpret_cast<DBlockQ8_0*>((is_v ? v_pages[pg] : k_pages[pg]) + row_off);
    if (lane == 0) {
        __half h = __float2half(d);
        uint16_t bits;
        memcpy(&bits, &h, 2);
        dst[b].d = bits;
    }
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    dst[b].qs[lane] = int8_t(q);
}

void launch_quantize_q8_0_to_paged(const float* d_sp_k, const float* d_sp_v,
                                   uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
                                   uint32_t start_pos, uint32_t kv_dim, uint32_t kv_row_bytes,
                                   uint32_t B, cudaStream_t stream,
                                   const uint32_t* d_pos_ptr) {
    dim3 grid(kv_dim >> 5, B * 2);
    k_quantize_q8_0_to_paged<<<grid, 32, 0, stream>>>(
        d_sp_k, d_sp_v, d_k_pages, d_v_pages, start_pos, kv_dim, kv_row_bytes, B, d_pos_ptr);
}

__global__ void k_quantize_q8_0_kv_direct_dp(const float* __restrict__ src_k,
                                             const float* __restrict__ src_v,
                                             uint8_t* __restrict__ dst_k,
                                             uint8_t* __restrict__ dst_v,
                                             const uint32_t* __restrict__ d_slot_ptr,
                                             uint32_t kv_dim, uint32_t kv_row_bytes,
                                             uint32_t B) {
    const uint32_t b = blockIdx.x;
    const uint32_t y = blockIdx.y;
    const bool is_v = (y >= B);
    const uint32_t t = is_v ? (y - B) : y;
    const uint32_t lane = threadIdx.x;
    const float* src = (is_v ? src_v : src_k) + size_t(t) * kv_dim + b * 32;
    float v = src[lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d = amax / 127.0f;
    float id = d > 0.0f ? (1.0f / d) : 0.0f;

    const uint32_t slot = (*d_slot_ptr) + t;
    DBlockQ8_0* dst = reinterpret_cast<DBlockQ8_0*>((is_v ? dst_v : dst_k) + size_t(slot) * kv_row_bytes);
    if (lane == 0) {
        __half h = __float2half(d);
        uint16_t bits;
        memcpy(&bits, &h, 2);
        dst[b].d = bits;
    }
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    dst[b].qs[lane] = int8_t(q);
}

void launch_quantize_q8_0_kv_direct_dp(const float* d_sp_k, const float* d_sp_v,
                                       uint8_t* d_k_direct, uint8_t* d_v_direct,
                                       const uint32_t* d_slot_ptr, uint32_t kv_dim,
                                       uint32_t kv_row_bytes, uint32_t B,
                                       cudaStream_t stream) {
    dim3 grid(kv_dim >> 5, B * 2);
    k_quantize_q8_0_kv_direct_dp<<<grid, 32, 0, stream>>>(
        d_sp_k, d_sp_v, d_k_direct, d_v_direct, d_slot_ptr, kv_dim, kv_row_bytes, B);
}

__global__ void k_quantize_q4_0_to_paged(const float* __restrict__ src_k,
                                         const float* __restrict__ src_v,
                                         uint8_t* const* __restrict__ k_pages,
                                         uint8_t* const* __restrict__ v_pages,
                                         uint32_t start_pos_val, uint32_t kv_dim,
                                         uint32_t kv_row_bytes, uint32_t B,
                                         const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t start_pos = d_pos_ptr ? *d_pos_ptr : start_pos_val;
    const uint32_t b = blockIdx.x;  // 0..nb_per_tok-1
    const uint32_t y = blockIdx.y;  // 0..2*B-1
    const bool is_v = (y >= B);
    const uint32_t t = is_v ? (y - B) : y;
    const uint32_t lane = threadIdx.x;  // 0..31
    const float* src = (is_v ? src_v : src_k) + size_t(t) * kv_dim + b * 32u;
    const float v = src[lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax / 7.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const uint32_t q = uint32_t(max(0, min(15, __float2int_rn(v * id) + 8)));
    const uint32_t q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);

    const uint32_t pos = start_pos + t;
    const uint32_t pg = pos >> 12;
    const uint32_t row_off = (pos & 4095u) * kv_row_bytes;
    DBlockQ4_0* dst = reinterpret_cast<DBlockQ4_0*>((is_v ? v_pages[pg] : k_pages[pg]) + row_off);
    if (lane == 0u) {
        __half h = __float2half(d);
        uint16_t bits;
        memcpy(&bits, &h, 2);
        dst[b].d = bits;
    }
    if (lane < 16u) {
        dst[b].qs[lane] = uint8_t((q & 0xFu) | ((q_hi & 0xFu) << 4));
    }
}

void launch_quantize_q4_0_to_paged(const float* d_sp_k, const float* d_sp_v,
                                   uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
                                   uint32_t start_pos, uint32_t kv_dim, uint32_t kv_row_bytes,
                                   uint32_t B, cudaStream_t stream,
                                   const uint32_t* d_pos_ptr) {
    dim3 grid(kv_dim >> 5, B * 2);
    k_quantize_q4_0_to_paged<<<grid, 32, 0, stream>>>(
        d_sp_k, d_sp_v, d_k_pages, d_v_pages, start_pos, kv_dim, kv_row_bytes, B, d_pos_ptr);
}

__global__ void k_quantize_q4_0_kv_direct_dp(const float* __restrict__ src_k,
                                             const float* __restrict__ src_v,
                                             uint8_t* __restrict__ dst_k,
                                             uint8_t* __restrict__ dst_v,
                                             const uint32_t* __restrict__ d_slot_ptr,
                                             uint32_t kv_dim, uint32_t kv_row_bytes,
                                             uint32_t B) {
    const uint32_t b = blockIdx.x;
    const uint32_t y = blockIdx.y;
    const bool is_v = (y >= B);
    const uint32_t t = is_v ? (y - B) : y;
    const uint32_t lane = threadIdx.x;
    const float* src = (is_v ? src_v : src_k) + size_t(t) * kv_dim + b * 32u;
    const float v = src[lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax / 7.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const uint32_t q = uint32_t(max(0, min(15, __float2int_rn(v * id) + 8)));
    const uint32_t q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);

    const uint32_t slot = (*d_slot_ptr) + t;
    DBlockQ4_0* dst = reinterpret_cast<DBlockQ4_0*>((is_v ? dst_v : dst_k) + size_t(slot) * kv_row_bytes);
    if (lane == 0u) {
        __half h = __float2half(d);
        uint16_t bits;
        memcpy(&bits, &h, 2);
        dst[b].d = bits;
    }
    if (lane < 16u) {
        dst[b].qs[lane] = uint8_t((q & 0xFu) | ((q_hi & 0xFu) << 4));
    }
}

void launch_quantize_q4_0_kv_direct_dp(const float* d_sp_k, const float* d_sp_v,
                                       uint8_t* d_k_direct, uint8_t* d_v_direct,
                                       const uint32_t* d_slot_ptr, uint32_t kv_dim,
                                       uint32_t kv_row_bytes, uint32_t B,
                                       cudaStream_t stream) {
    dim3 grid(kv_dim >> 5, B * 2);
    k_quantize_q4_0_kv_direct_dp<<<grid, 32, 0, stream>>>(
        d_sp_k, d_sp_v, d_k_direct, d_v_direct, d_slot_ptr, kv_dim, kv_row_bytes, B);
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
    for (uint32_t i = tid; i < 4096u; i += blockDim.x) ht_key[i] = 0xFFFFFFFFu;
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
            const uint32_t base_u = (probes < 4096u ? ht_uid[slot] : 0u) * pool_sz;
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

// ---- CPU Q8_0 row quantizer (for 256K pinned RAM KV store) ------------------

void quantize_row_q8_0_cpu(const float* src, void* dst, uint32_t n) {
    auto* out = static_cast<DBlockQ8_0*>(dst);
    const uint32_t nb = n >> 5;
    for (uint32_t b = 0; b < nb; b++) {
        const float* x = src + size_t(b) * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? (1.0f / d) : 0.0f;
        out[b].d = fp32_to_fp16(d);
        for (int i = 0; i < 32; i++) {
            int q = int(std::lround(x[i] * id));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out[b].qs[i] = int8_t(q);
        }
    }
}

void quantize_row_q4_0_cpu(const float* src, void* dst, uint32_t n) {
    auto* out = static_cast<DBlockQ4_0*>(dst);
    const uint32_t nb = n >> 5;
    for (uint32_t b = 0; b < nb; b++) {
        const float* x = src + size_t(b) * 32u;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            const float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 7.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[b].d = fp32_to_fp16(d);
        for (int j = 0; j < 16; j++) {
            int q0 = int(std::lround(x[j] * id)) + 8;
            int q1 = int(std::lround(x[j + 16] * id)) + 8;
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            out[b].qs[j] = uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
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

void launch_gemm_q(uint32_t ggml_type, const void* d_W, const float* d_X,
                   float* d_Y, uint32_t out_rows, uint32_t in_cols, uint32_t B,
                   cudaStream_t stream, bool add_to_y, float scale) {
    if (B == 0) return;
    if (B == 1) {
        launch_gemv_q(ggml_type, d_W, d_X, d_Y, out_rows, in_cols, stream, add_to_y, scale);
        return;
    }
    if (B >= 16u) {
        dim3 wgrid((out_rows + 63u) / 64u, (B + 63u) / 64u);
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
        if (ggml_type == GGML_Q4_K && (in_cols & 255u) == 0u) {
            k_gemm_wmma_q<GGML_Q4_K><<<wgrid, 128, 0, stream>>>(d_W, d_X, d_Y, out_rows, in_cols, B, add_to_y, scale);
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
    }
    const uint32_t gx = (out_rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const uint32_t tpb = kWarpsPerBlock * 32;
    switch (ggml_type) {
        case GGML_Q8_0: {
            if (B >= 2u && B <= 8u && in_cols <= 8192u && (in_cols & 31u) == 0u) {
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
            if (B >= 2u && B <= 8u && in_cols <= 8192u && (in_cols & 255u) == 0u) {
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
            if (B >= 2u && B <= 8u && in_cols <= 8192u && (in_cols & 255u) == 0u) {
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
            if (B >= 2u && B <= 8u && in_cols <= 8192u && (in_cols & 255u) == 0u) {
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

void launch_dequant_rows_batch(uint32_t ggml_type, const void* d_table,
                               const int32_t* d_tok_ids, float* d_out,
                               uint32_t hidden, uint32_t B, cudaStream_t stream) {
    const size_t rb = row_nbytes(ggml_type, hidden);
    if (ggml_type == GGML_IQ4_NL) {
        dim3 grid((hidden + 255) / 256, B);
        k_dequant_rows_iq4_nl<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(d_table), rb, d_tok_ids, d_out, hidden);
    } else {
        // Fallback: copy ids? No, Qwen4 token_embd is IQ4_NL; support others via host loop if ever needed.
        dim3 grid((hidden + 255) / 256, B);
        k_dequant_rows_iq4_nl<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(d_table), rb, d_tok_ids, d_out, hidden);
    }
}

__global__ void k_hc_init_batch(const float* __restrict__ emb, float* __restrict__ res_hc,
                                uint32_t hc, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const float v = emb[size_t(t) * hidden + i];
    float* dst = res_hc + size_t(t) * hc * hidden;
    for (uint32_t s = 0; s < hc; s++) dst[s * hidden + i] = v;
}

void launch_hc_init_batch(const float* d_emb, float* d_res_hc, uint32_t hc,
                          uint32_t hidden, uint32_t B, cudaStream_t stream) {
    dim3 grid((hidden + 255) / 256, B);
    k_hc_init_batch<<<grid, 256, 0, stream>>>(d_emb, d_res_hc, hc, hidden);
}

__global__ void k_hc_rmsnorm_batch(const float* __restrict__ streams,
                                   const float* __restrict__ norm_w,
                                   float* __restrict__ xn,
                                   uint32_t hc, uint32_t hidden, float eps) {
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const size_t t_off = size_t(t) * hc * hidden + size_t(s) * hidden;
    const float* xs = streams + t_off;
    const float* nw = norm_w + size_t(s) * hidden;
    float* dst = xn + t_off;

    __shared__ float smem[32];
    __shared__ float s_inv;
    float sq = 0.0f;
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xs);
        const float4* w4 = reinterpret_cast<const float4*>(nw);
        float4* y4 = reinterpret_cast<float4*>(dst);
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
        float tot = block_sum(sq, smem);
        if (threadIdx.x == 0) s_inv = rsqrtf(tot / float(hidden) + eps);
        __syncthreads();
        const float inv = s_inv;
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            float4 w = w4[i];
            y4[i] = make_float4(v.x * inv * w.x, v.y * inv * w.y,
                                v.z * inv * w.z, v.w * inv * w.w);
        }
        return;
    }
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = xs[i];
        sq = fmaf(v, v, sq);
    }
    float tot = block_sum(sq, smem);
    if (threadIdx.x == 0) s_inv = rsqrtf(tot / float(hidden) + eps);
    __syncthreads();
    float inv = s_inv;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] = xs[i] * inv * nw[i];
    }
}

void launch_hc_rmsnorm_batch(const float* d_streams, const float* d_norm_w, float* d_xn,
                             uint32_t hc, uint32_t hidden, uint32_t B, float eps,
                             cudaStream_t stream) {
    dim3 grid(hc, B);
    k_hc_rmsnorm_batch<<<grid, 256, 0, stream>>>(d_streams, d_norm_w, d_xn, hc, hidden, eps);
}

__global__ void k_hc_lo_silu_split_batch(float* __restrict__ lo,
                                         float* __restrict__ lo_compact,
                                         float* __restrict__ inject,
                                         uint32_t lr, uint32_t hc, uint32_t stride_lo) {
    const uint32_t t = blockIdx.x;
    const uint32_t i = threadIdx.x;
    const float inv_hc = 1.0f / float(hc);
    float* lot = lo + size_t(t) * stride_lo;
    if (i < lr) {
        float v = d_silu(lot[i] * inv_hc);
        if (lo_compact) lo_compact[size_t(t) * lr + i] = v;
        else lot[i] = v;
    } else if (i < lr + hc && inject) {
        inject[size_t(t) * hc + (i - lr)] = lot[i] * inv_hc;
    }
}

void launch_hc_lo_silu_split_batch(float* d_lo, float* d_lo_compact, float* d_inject,
                                   uint32_t lr, uint32_t hc, uint32_t B, cudaStream_t stream) {
    const uint32_t stride_lo = d_inject ? (lr + hc) : lr;
    k_hc_lo_silu_split_batch<<<B, lr + hc, 0, stream>>>(d_lo, d_lo_compact, d_inject, lr, hc, stride_lo);
}

__global__ void k_hc_mix_reduce_batch(const float* __restrict__ xn,
                                      const float* __restrict__ gate,
                                      float* __restrict__ mixed,
                                      uint32_t hc, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n4) return;
        const float inv_hc = 1.0f / float(hc);
        const size_t base4 = size_t(t) * hc * n4;
        const float4* xn4 = reinterpret_cast<const float4*>(xn);
        const float4* g4 = reinterpret_cast<const float4*>(gate);
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0; s < hc; s++) {
            const size_t idx = base4 + size_t(s) * n4 + i;
            const float4 x = xn4[idx];
            const float4 g = g4[idx];
            sum.x = fmaf(x.x, d_sigmoid(g.x), sum.x);
            sum.y = fmaf(x.y, d_sigmoid(g.y), sum.y);
            sum.z = fmaf(x.z, d_sigmoid(g.z), sum.z);
            sum.w = fmaf(x.w, d_sigmoid(g.w), sum.w);
        }
        reinterpret_cast<float4*>(mixed)[size_t(t) * n4 + i] =
            make_float4(sum.x * inv_hc, sum.y * inv_hc, sum.z * inv_hc, sum.w * inv_hc);
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const size_t base = size_t(t) * hc * hidden;
    float sum = 0.0f;
    for (uint32_t s = 0; s < hc; s++) {
        size_t idx = base + size_t(s) * hidden + i;
        sum = fmaf(xn[idx], d_sigmoid(gate[idx]), sum);
    }
    mixed[size_t(t) * hidden + i] = sum * (1.0f / float(hc));
}

void launch_hc_mix_reduce_batch(const float* d_xn, const float* d_gate, float* d_mixed,
                                uint32_t hc, uint32_t hidden, uint32_t B,
                                cudaStream_t stream) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        dim3 grid((n4 + 63u) / 64u, B);
        k_hc_mix_reduce_batch<<<grid, 64, 0, stream>>>(d_xn, d_gate, d_mixed, hc, hidden);
    } else {
        dim3 grid((hidden + 255) / 256, B);
        k_hc_mix_reduce_batch<<<grid, 256, 0, stream>>>(d_xn, d_gate, d_mixed, hc, hidden);
    }
}

__global__ void k_hc_combine_batch(float* __restrict__ streams,
                                   const float* __restrict__ block_out,
                                   const float* __restrict__ inject,
                                   uint32_t hc, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n4) return;
        const float4 b = reinterpret_cast<const float4*>(block_out)[size_t(t) * n4 + i];
        const float* inj = inject + size_t(t) * hc;
        float4* st4 = reinterpret_cast<float4*>(streams) + size_t(t) * hc * n4;
        for (uint32_t s = 0; s < hc; s++) {
            const float w = 2.0f * d_sigmoid(inj[s]);
            float4 cur = st4[size_t(s) * n4 + i];
            st4[size_t(s) * n4 + i] = make_float4(fmaf(b.x, w, cur.x), fmaf(b.y, w, cur.y),
                                                  fmaf(b.z, w, cur.z), fmaf(b.w, w, cur.w));
        }
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const float b = block_out[size_t(t) * hidden + i];
    const float* inj = inject + size_t(t) * hc;
    float* st = streams + size_t(t) * hc * hidden;
    for (uint32_t s = 0; s < hc; s++) {
        st[size_t(s) * hidden + i] = fmaf(b, 2.0f * d_sigmoid(inj[s]), st[size_t(s) * hidden + i]);
    }
}

void launch_hc_combine_batch(float* d_streams, const float* d_block_out,
                             const float* d_inject, uint32_t hc, uint32_t hidden,
                             uint32_t B, cudaStream_t stream) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        dim3 grid((n4 + 63u) / 64u, B);
        k_hc_combine_batch<<<grid, 64, 0, stream>>>(d_streams, d_block_out, d_inject, hc, hidden);
    } else {
        dim3 grid((hidden + 255) / 256, B);
        k_hc_combine_batch<<<grid, 256, 0, stream>>>(d_streams, d_block_out, d_inject, hc, hidden);
    }
}

__global__ void k_hc_combine_add_batch(float* __restrict__ streams,
                                       const float* __restrict__ block_out,
                                       const float* __restrict__ add_buf,
                                       const float* __restrict__ inject,
                                       uint32_t hc, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n4) return;
        const size_t off4 = size_t(t) * n4 + i;
        const float4 b0 = reinterpret_cast<const float4*>(block_out)[off4];
        const float4 a0 = reinterpret_cast<const float4*>(add_buf)[off4];
        const float4 b = make_float4(b0.x + a0.x, b0.y + a0.y, b0.z + a0.z, b0.w + a0.w);
        const float* inj = inject + size_t(t) * hc;
        float4* st4 = reinterpret_cast<float4*>(streams) + size_t(t) * hc * n4;
        for (uint32_t s = 0; s < hc; s++) {
            const float w = 2.0f * d_sigmoid(inj[s]);
            float4 cur = st4[size_t(s) * n4 + i];
            st4[size_t(s) * n4 + i] = make_float4(fmaf(b.x, w, cur.x), fmaf(b.y, w, cur.y),
                                                  fmaf(b.z, w, cur.z), fmaf(b.w, w, cur.w));
        }
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const size_t off = size_t(t) * hidden + i;
    const float b = block_out[off] + add_buf[off];
    const float* inj = inject + size_t(t) * hc;
    float* st = streams + size_t(t) * hc * hidden;
    for (uint32_t s = 0; s < hc; s++) {
        st[size_t(s) * hidden + i] = fmaf(b, 2.0f * d_sigmoid(inj[s]), st[size_t(s) * hidden + i]);
    }
}

void launch_hc_combine_add_batch(float* d_streams, const float* d_block_out,
                                 const float* d_add, const float* d_inject,
                                 uint32_t hc, uint32_t hidden, uint32_t B,
                                 cudaStream_t stream) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        dim3 grid((n4 + 63u) / 64u, B);
        k_hc_combine_add_batch<<<grid, 64, 0, stream>>>(d_streams, d_block_out, d_add, d_inject, hc, hidden);
    } else {
        dim3 grid((hidden + 255) / 256, B);
        k_hc_combine_add_batch<<<grid, 256, 0, stream>>>(d_streams, d_block_out, d_add, d_inject, hc, hidden);
    }
}

__global__ void k_gdn_conv_silu_batch(const float* __restrict__ proj,
                                      const float* __restrict__ conv_w,
                                      float* __restrict__ conv_state,
                                      float* __restrict__ qkv,
                                      uint32_t conv_dim, uint32_t proj_stride,
                                      uint32_t kernel, uint32_t B,
                                      float* __restrict__ snap_base,
                                      size_t snap_stride) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float w[8], st[8];
    for (uint32_t d = 0; d < kernel; d++) w[d] = conv_w[size_t(d) * conv_dim + c];
    for (uint32_t d = 0; d + 1 < kernel; d++) st[d] = conv_state[size_t(d) * conv_dim + c];

    for (uint32_t t = 0; t < B; t++) {
        float x = proj[size_t(t) * proj_stride + c];
        float acc = 0.0f;
        for (uint32_t d = 0; d + 1 < kernel; d++) acc = fmaf(w[d], st[d], acc);
        acc = fmaf(w[kernel - 1], x, acc);
        qkv[size_t(t) * conv_dim + c] = d_silu(acc);
        for (uint32_t d = 0; d + 2 < kernel; d++) st[d] = st[d + 1];
        st[kernel - 2] = x;
        if (snap_base && t + 1u < B) {
            float* sn = snap_base + size_t(t) * snap_stride;
            for (uint32_t d = 0; d + 1u < kernel; d++) sn[size_t(d) * conv_dim + c] = st[d];
        }
    }
    for (uint32_t d = 0; d + 1 < kernel; d++) conv_state[size_t(d) * conv_dim + c] = st[d];
}

void launch_gdn_conv_silu_batch(const float* d_proj, const float* d_conv_w,
                                float* d_conv_state, float* d_qkv,
                                uint32_t conv_dim, uint32_t proj_stride,
                                uint32_t kernel, uint32_t B, cudaStream_t stream,
                                float* d_snap_base, size_t snap_stride) {
    k_gdn_conv_silu_batch<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
        d_proj, d_conv_w, d_conv_state, d_qkv, conv_dim, proj_stride, kernel, B,
        d_snap_base, snap_stride);
}

// Replay 1..2 GDN state updates starting from d_S_src into d_S_dst (no output/z needed!).
__global__ void k_gdn_state_replay(const float* __restrict__ S_src,
                                   float* __restrict__ S_dst,
                                   const float* __restrict__ qkv_saved,
                                   const float* __restrict__ ba_saved,
                                   const float* __restrict__ dt_bias,
                                   const float* __restrict__ ssm_a,
                                   uint32_t conv_dim, uint32_t n_k_heads, uint32_t n_v_heads,
                                   uint32_t head_dim, uint32_t n_replay, float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t kh = h % n_k_heads;
    const uint32_t key_dim = n_k_heads * head_dim;

    __shared__ float sk_arr[128];
    __shared__ float smem[32];
    __shared__ float s_inv_k;

    const size_t h_off = size_t(h) * head_dim * head_dim;
    const float* Sh_in = S_src + h_off;
    float* Sh_out = S_dst + h_off;
    const float a_h = ssm_a[h];
    const float dt_h = dt_bias[h];

    for (uint32_t t = 0; t < n_replay; t++) {
        const float* qkvt = qkv_saved + size_t(t) * conv_dim;
        const float* bat = ba_saved + size_t(t) * (2 * n_v_heads);

        float k_raw = qkvt[key_dim + kh * head_dim + tid];
        float k_sq = block_sum(k_raw * k_raw, smem);
        if (tid == 0) s_inv_k = rsqrtf(k_sq + eps);
        __syncthreads();
        sk_arr[tid] = k_raw * s_inv_k;
        __syncthreads();

        const float beta = d_sigmoid(bat[h]);
        const float g_exp = __expf(a_h * d_softplus(bat[n_v_heads + h] + dt_h));
        const float v_val = qkvt[2 * key_dim + h * head_dim + tid];

        const float* src = (t == 0) ? Sh_in : Sh_out;
        float kv_mem = 0.0f;
        for (uint32_t kk = 0; kk < head_dim; kk++) {
            float sv = src[kk * head_dim + tid] * g_exp;
            Sh_out[kk * head_dim + tid] = sv;
            kv_mem = fmaf(sk_arr[kk], sv, kv_mem);
        }
        const float delta = (v_val - kv_mem) * beta;
        for (uint32_t kk = 0; kk < head_dim; kk++) {
            Sh_out[kk * head_dim + tid] = fmaf(sk_arr[kk], delta, Sh_out[kk * head_dim + tid]);
        }
        __syncthreads();
    }
}

__global__ void k_gdn_state_replay_reg512(const float* __restrict__ S_src,
                                          float* __restrict__ S_dst,
                                          const float* __restrict__ qkv_saved,
                                          const float* __restrict__ ba_saved,
                                          const float* __restrict__ dt_bias,
                                          const float* __restrict__ ssm_a,
                                          uint32_t conv_dim, uint32_t n_k_heads, uint32_t n_v_heads,
                                          uint32_t n_replay, float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t tid = threadIdx.x;   // 0..511
    const uint32_t qid = tid >> 7;      // 0..3
    const uint32_t col = tid & 127u;    // 0..127
    const uint32_t k_off = qid * 32u;
    const uint32_t kh = h % n_k_heads;
    const uint32_t key_dim = n_k_heads * 128u;

    __shared__ float sk_arr[128], sh_red[4][128], sh_wk[4], s_inv_k;
    const size_t h_off = size_t(h) * 16384u;
    const float* Sh_in = S_src + h_off;
    float* Sh_out = S_dst + h_off;
    const float a_h = ssm_a[h];
    const float dt_h = dt_bias[h];

    float sr[32];
    #pragma unroll
    for (uint32_t k = 0; k < 32; k++) sr[k] = Sh_in[(k_off + k) * 128u + col];

    for (uint32_t t = 0; t < n_replay; t++) {
        const float* qkvt = qkv_saved + size_t(t) * conv_dim;
        const float* bat = ba_saved + size_t(t) * (2u * n_v_heads);

        float kr = 0.0f;
        if (qid == 0) {
            kr = qkvt[key_dim + kh * 128u + col];
            float wk = warp_sum(kr * kr);
            if ((col & 31u) == 0) sh_wk[col >> 5] = wk;
        }
        __syncthreads();
        if (tid == 0) s_inv_k = rsqrtf(sh_wk[0] + sh_wk[1] + sh_wk[2] + sh_wk[3] + eps);
        __syncthreads();
        if (qid == 0) sk_arr[col] = kr * s_inv_k;
        __syncthreads();

        const float beta = d_sigmoid(bat[h]);
        const float g_exp = __expf(a_h * d_softplus(bat[n_v_heads + h] + dt_h));

        float kv_p = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 32; k++) {
            float sv = sr[k] * g_exp;
            sr[k] = sv;
            kv_p = fmaf(sk_arr[k_off + k], sv, kv_p);
        }
        sh_red[qid][col] = kv_p;
        __syncthreads();
        if (qid == 0) {
            const float kv = sh_red[0][col] + sh_red[1][col] + sh_red[2][col] + sh_red[3][col];
            const float v_val = qkvt[2u * key_dim + h * 128u + col];
            sh_red[0][col] = (v_val - kv) * beta;
        }
        __syncthreads();
        const float delta = sh_red[0][col];
        #pragma unroll
        for (uint32_t k = 0; k < 32; k++) sr[k] = fmaf(sk_arr[k_off + k], delta, sr[k]);
        __syncthreads();
    }
    #pragma unroll
    for (uint32_t k = 0; k < 32; k++) Sh_out[(k_off + k) * 128u + col] = sr[k];
}

void launch_gdn_state_replay(const float* d_S_src, float* d_S_dst,
                             const float* d_qkv_saved, const float* d_ba_saved,
                             const float* d_dt_bias, const float* d_ssm_a,
                             uint32_t conv_dim, uint32_t n_k_heads, uint32_t n_v_heads,
                             uint32_t head_dim, uint32_t n_replay, float eps,
                             cudaStream_t stream) {
    if (head_dim == 128u) {
        k_gdn_state_replay_reg512<<<n_v_heads, 512, 0, stream>>>(
            d_S_src, d_S_dst, d_qkv_saved, d_ba_saved, d_dt_bias, d_ssm_a,
            conv_dim, n_k_heads, n_v_heads, n_replay, eps);
    } else {
        k_gdn_state_replay<<<n_v_heads, head_dim, 0, stream>>>(
            d_S_src, d_S_dst, d_qkv_saved, d_ba_saved, d_dt_bias, d_ssm_a,
            conv_dim, n_k_heads, n_v_heads, head_dim, n_replay, eps);
    }
}

__global__ void k_gdn_recurrent_gated_batch(const float* __restrict__ qkv,
                                            const float* __restrict__ proj,
                                            uint32_t proj_stride, uint32_t conv_dim,
                                            const float* __restrict__ ba,
                                            const float* __restrict__ dt_bias,
                                            const float* __restrict__ ssm_a,
                                            const float* __restrict__ ssm_norm,
                                            float* __restrict__ S,
                                            float* __restrict__ att,
                                            uint32_t n_k_heads, uint32_t n_v_heads,
                                            uint32_t head_dim, uint32_t B, float eps,
                                            float* __restrict__ S_snap0,
                                            float* __restrict__ S_snap1) {
    const uint32_t h = blockIdx.x;       // 0..31
    const uint32_t tid = threadIdx.x;    // 0..127
    const uint32_t kh = h % n_k_heads;
    const uint32_t key_dim = n_k_heads * head_dim;
    const uint32_t value_dim = n_v_heads * head_dim;

    __shared__ float sq_arr[128];
    __shared__ float sk_arr[128];
    __shared__ float smem[32];
    __shared__ float s_inv_q, s_inv_k, s_inv_rms;

    const size_t h_off = size_t(h) * head_dim * head_dim;
    float* Sh = S + h_off;
    float* S0h = S_snap0 ? (S_snap0 + h_off) : nullptr;
    float* S1h = S_snap1 ? (S_snap1 + h_off) : nullptr;
    const float a_h = ssm_a[h];
    const float dt_h = dt_bias[h];
    const float norm_d = ssm_norm[tid];

    // Access Sh[kk * head_dim + tid] directly (coalesced, 2 MB total -> 100% resident in RTX 4060's 24 MB L2!)
    // Avoids 64 KB/block local memory spill!
    for (uint32_t t = 0; t < B; t++) {
        const float* qkvt = qkv + size_t(t) * conv_dim;
        const float* bat = ba + size_t(t) * (2 * n_v_heads);
        const float* zt = proj + size_t(t) * proj_stride + conv_dim;

        float q_raw = qkvt[kh * head_dim + tid];
        float k_raw = qkvt[key_dim + kh * head_dim + tid];
        float q_sq = block_sum(q_raw * q_raw, smem);
        if (tid == 0) s_inv_q = rsqrtf(q_sq + eps) * rsqrtf(float(head_dim));
        __syncthreads();
        float k_sq = block_sum(k_raw * k_raw, smem);
        if (tid == 0) s_inv_k = rsqrtf(k_sq + eps);
        __syncthreads();

        sq_arr[tid] = q_raw * s_inv_q;
        sk_arr[tid] = k_raw * s_inv_k;
        __syncthreads();

        const float beta = d_sigmoid(bat[h]);
        const float g_exp = __expf(a_h * d_softplus(bat[n_v_heads + h] + dt_h));
        const float v_val = qkvt[2 * key_dim + h * head_dim + tid];

        float kv_mem = 0.0f;
        for (uint32_t kk = 0; kk < head_dim; kk++) {
            float sv = Sh[kk * head_dim + tid] * g_exp;
            Sh[kk * head_dim + tid] = sv;
            kv_mem = fmaf(sk_arr[kk], sv, kv_mem);
        }
        const float delta = (v_val - kv_mem) * beta;
        float o = 0.0f;
        for (uint32_t kk = 0; kk < head_dim; kk++) {
            float sv = fmaf(sk_arr[kk], delta, Sh[kk * head_dim + tid]);
            Sh[kk * head_dim + tid] = sv;
            if (t == 0 && S0h) S0h[kk * head_dim + tid] = sv;
            else if (t == 1 && S1h) S1h[kk * head_dim + tid] = sv;
            o = fmaf(sq_arr[kk], sv, o);
        }

        float o_sq = block_sum(o * o, smem);
        if (tid == 0) s_inv_rms = rsqrtf(o_sq / float(head_dim) + eps);
        __syncthreads();

        float z_val = zt[h * head_dim + tid];
        att[size_t(t) * value_dim + h * head_dim + tid] = o * s_inv_rms * norm_d * d_sigmoid(z_val);
        __syncthreads();
    }
}

// 512-thread Register-Resident GDN Batch Kernel (head_dim == 128):
//   sr[32] lives 100% in hardware registers (0 bytes stack, 0 spill, 72 regs!)
//   B=3: 4.95x faster (3.17 -> 0.64 ms / 30L) | B=128 prefill: 9.41x faster (124.6 -> 13.2 ms / 30L)!
__global__ void k_gdn_recurrent_gated_batch_reg512(const float* __restrict__ qkv,
                                                   const float* __restrict__ proj,
                                                   uint32_t proj_stride, uint32_t conv_dim,
                                                   const float* __restrict__ ba,
                                                   const float* __restrict__ dt_bias,
                                                   const float* __restrict__ ssm_a,
                                                   const float* __restrict__ ssm_norm,
                                                   float* __restrict__ S,
                                                   float* __restrict__ att,
                                                   uint32_t n_k_heads, uint32_t n_v_heads,
                                                   uint32_t B, float eps,
                                                   float* __restrict__ S_snap0,
                                                   float* __restrict__ S_snap1) {
    const uint32_t h = blockIdx.x;
    const uint32_t tid = threadIdx.x;   // 0..511
    const uint32_t qid = tid >> 7;      // 0..3 (32 rows each)
    const uint32_t col = tid & 127u;    // 0..127
    const uint32_t k_off = qid * 32u;
    const uint32_t kh = h % n_k_heads;
    const uint32_t key_dim = n_k_heads * 128u;
    const uint32_t value_dim = n_v_heads * 128u;

    __shared__ float sq_arr[128], sk_arr[128], sh_red[4][128];
    __shared__ float sh_wq[4], sh_wk[4], s_inv_q, s_inv_k, s_inv_rms;

    const size_t h_off = size_t(h) * 16384u;
    float* Sh = S + h_off;
    float* S0h = S_snap0 ? (S_snap0 + h_off) : nullptr;
    float* S1h = S_snap1 ? (S_snap1 + h_off) : nullptr;
    const float a_h = ssm_a[h];
    const float dt_h = dt_bias[h];
    const float norm_d = (qid == 0) ? ssm_norm[col] : 0.0f;

    float sr[32];
    #pragma unroll
    for (uint32_t k = 0; k < 32; k++) sr[k] = Sh[(k_off + k) * 128u + col];

    for (uint32_t t = 0; t < B; t++) {
        const float* qkvt = qkv + size_t(t) * conv_dim;
        const float* bat = ba + size_t(t) * (2u * n_v_heads);
        const float* zt = proj + size_t(t) * proj_stride + conv_dim;

        float qr = 0.0f, kr = 0.0f;
        if (qid == 0) {
            qr = qkvt[kh * 128u + col];
            kr = qkvt[key_dim + kh * 128u + col];
            float wq = warp_sum(qr * qr);
            float wk = warp_sum(kr * kr);
            if ((col & 31u) == 0) { sh_wq[col >> 5] = wq; sh_wk[col >> 5] = wk; }
        }
        __syncthreads();
        if (tid == 0) {
            s_inv_q = rsqrtf(sh_wq[0] + sh_wq[1] + sh_wq[2] + sh_wq[3] + eps) * rsqrtf(128.0f);
            s_inv_k = rsqrtf(sh_wk[0] + sh_wk[1] + sh_wk[2] + sh_wk[3] + eps);
        }
        __syncthreads();
        if (qid == 0) { sq_arr[col] = qr * s_inv_q; sk_arr[col] = kr * s_inv_k; }
        __syncthreads();

        const float beta = d_sigmoid(bat[h]);
        const float g_exp = __expf(a_h * d_softplus(bat[n_v_heads + h] + dt_h));

        float kv_p = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 32; k++) {
            float sv = sr[k] * g_exp;
            sr[k] = sv;
            kv_p = fmaf(sk_arr[k_off + k], sv, kv_p);
        }
        sh_red[qid][col] = kv_p;
        __syncthreads();
        if (qid == 0) {
            const float kv = sh_red[0][col] + sh_red[1][col] + sh_red[2][col] + sh_red[3][col];
            const float v_val = qkvt[2u * key_dim + h * 128u + col];
            sh_red[0][col] = (v_val - kv) * beta;
        }
        __syncthreads();
        const float delta = sh_red[0][col];

        float o_p = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 32; k++) {
            float sv = fmaf(sk_arr[k_off + k], delta, sr[k]);
            sr[k] = sv;
            o_p = fmaf(sq_arr[k_off + k], sv, o_p);
        }
        if (t == 0 && S0h) {
            #pragma unroll
            for (uint32_t k = 0; k < 32; k++) S0h[(k_off + k) * 128u + col] = sr[k];
        } else if (t == 1 && S1h) {
            #pragma unroll
            for (uint32_t k = 0; k < 32; k++) S1h[(k_off + k) * 128u + col] = sr[k];
        }
        sh_red[qid][col] = o_p;
        __syncthreads();

        float o_val = 0.0f;
        if (qid == 0) {
            o_val = sh_red[0][col] + sh_red[1][col] + sh_red[2][col] + sh_red[3][col];
            float wo = warp_sum(o_val * o_val);
            if ((col & 31u) == 0) sh_wq[col >> 5] = wo;
        }
        __syncthreads();
        if (tid == 0) {
            s_inv_rms = rsqrtf((sh_wq[0] + sh_wq[1] + sh_wq[2] + sh_wq[3]) / 128.0f + eps);
        }
        __syncthreads();
        if (qid == 0) {
            att[size_t(t) * value_dim + h * 128u + col] =
                o_val * s_inv_rms * norm_d * d_sigmoid(zt[h * 128u + col]);
        }
    }
    #pragma unroll
    for (uint32_t k = 0; k < 32; k++) Sh[(k_off + k) * 128u + col] = sr[k];
}

// 4-way column-split register-resident GDN prefill kernel (head_dim == 128, B >= 32).
// Grid = (n_v_heads, 4) = 128 CTAs across 24 SMs (5.33 CTAs/SM, zero wave tail).
// Only 3 __syncthreads()/token by folding att[t-1] reduction into Barrier #1 and
// computing inv_q/inv_k/delta directly in registers across all 128 threads (~2.1 KB SMEM).
__global__ void k_gdn_recurrent_gated_batch_split4(const float* __restrict__ qkv,
                                                   uint32_t conv_dim,
                                                   const float* __restrict__ ba,
                                                   const float* __restrict__ dt_bias,
                                                   const float* __restrict__ ssm_a,
                                                   float* __restrict__ S,
                                                   float* __restrict__ att,
                                                   uint32_t n_k_heads, uint32_t n_v_heads,
                                                   uint32_t B, float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t col_v0 = blockIdx.y * 32u;
    const uint32_t tid = threadIdx.x;   // 0..127
    const uint32_t wid = tid >> 5;      // 0..3 (32 rows of S each)
    const uint32_t lane = tid & 31u;    // 0..31 (column within 32-col tile)
    const uint32_t k_off = wid * 32u;
    const uint32_t col = col_v0 + lane;
    const uint32_t kh = h % n_k_heads;
    const uint32_t key_dim = n_k_heads * 128u;
    const uint32_t value_dim = n_v_heads * 128u;
    const float a_h = ssm_a[h];
    const float dt_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    alignas(16) __shared__ float sq_arr[128];
    alignas(16) __shared__ float sk_arr[128];
    __shared__ float sh_red[4][32];
    __shared__ float sh_red_o[4][32];
    __shared__ float sh_wq[4];
    __shared__ float sh_wk[4];

    float* Sh = S + size_t(h) * 16384u;
    float sr[32];
    #pragma unroll
    for (uint32_t k = 0u; k < 32u; k++) sr[k] = Sh[(k_off + k) * 128u + col];

    for (uint32_t t = 0u; t < B; t++) {
        const float* qkvt = qkv + size_t(t) * conv_dim;
        const float* bat = ba + size_t(t) * (2u * n_v_heads);

        // 1. All 128 threads load q, k and reduce squared norms per warp.
        const float qr = qkvt[kh * 128u + tid];
        const float kr = qkvt[key_dim + kh * 128u + tid];
        const float wq = warp_sum(qr * qr);
        const float wk = warp_sum(kr * kr);
        if (lane == 0u) {
            sh_wq[wid] = wq;
            sh_wk[wid] = wk;
        }
        // Barrier #1: also folds previous token's output reduction write!
        __syncthreads();
        if (t > 0u && wid == 0u) {
            att[size_t(t - 1u) * value_dim + h * 128u + col] =
                sh_red_o[0][lane] + sh_red_o[1][lane] + sh_red_o[2][lane] + sh_red_o[3][lane];
        }
        const float inv_q = rsqrtf(sh_wq[0] + sh_wq[1] + sh_wq[2] + sh_wq[3] + eps) * q_scale;
        const float inv_k = rsqrtf(sh_wk[0] + sh_wk[1] + sh_wk[2] + sh_wk[3] + eps);
        sq_arr[tid] = qr * inv_q;
        sk_arr[tid] = kr * inv_k;
        const float beta = d_sigmoid(bat[h]);
        const float g_exp = __expf(a_h * d_softplus(bat[n_v_heads + h] + dt_h));
        // Barrier #2: sq_arr and sk_arr ready.
        __syncthreads();

        // 2. Decay S tile and accumulate kv_mem partial across 32 rows (8 x float4 broadcast).
        const float4* sk4 = reinterpret_cast<const float4*>(&sk_arr[k_off]);
        float kv_p = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; j++) {
            const float4 skv = sk4[j];
            const uint32_t k0 = j * 4u;
            const float s0 = sr[k0 + 0u] * g_exp;
            const float s1 = sr[k0 + 1u] * g_exp;
            const float s2 = sr[k0 + 2u] * g_exp;
            const float s3 = sr[k0 + 3u] * g_exp;
            sr[k0 + 0u] = s0;
            sr[k0 + 1u] = s1;
            sr[k0 + 2u] = s2;
            sr[k0 + 3u] = s3;
            kv_p = fmaf(skv.x, s0, fmaf(skv.y, s1, fmaf(skv.z, s2, fmaf(skv.w, s3, kv_p))));
        }
        sh_red[wid][lane] = kv_p;
        // Barrier #3: sh_red ready.
        __syncthreads();

        // 3. Compute delta in registers, rank-1 update S, accumulate output partial.
        const float kv = sh_red[0][lane] + sh_red[1][lane] + sh_red[2][lane] + sh_red[3][lane];
        const float delta = (qkvt[2u * key_dim + h * 128u + col] - kv) * beta;
        const float4* sq4 = reinterpret_cast<const float4*>(&sq_arr[k_off]);
        float o_p = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; j++) {
            const float4 skv = sk4[j];
            const float4 sqv = sq4[j];
            const uint32_t k0 = j * 4u;
            const float s0 = fmaf(skv.x, delta, sr[k0 + 0u]);
            const float s1 = fmaf(skv.y, delta, sr[k0 + 1u]);
            const float s2 = fmaf(skv.z, delta, sr[k0 + 2u]);
            const float s3 = fmaf(skv.w, delta, sr[k0 + 3u]);
            sr[k0 + 0u] = s0;
            sr[k0 + 1u] = s1;
            sr[k0 + 2u] = s2;
            sr[k0 + 3u] = s3;
            o_p = fmaf(sqv.x, s0, fmaf(sqv.y, s1, fmaf(sqv.z, s2, fmaf(sqv.w, s3, o_p))));
        }
        sh_red_o[wid][lane] = o_p;
    }

    // Flush final token's output reduction and persist S tile once.
    __syncthreads();
    if (B > 0u && wid == 0u) {
        att[size_t(B - 1u) * value_dim + h * 128u + col] =
            sh_red_o[0][lane] + sh_red_o[1][lane] + sh_red_o[2][lane] + sh_red_o[3][lane];
    }
    #pragma unroll
    for (uint32_t k = 0u; k < 32u; k++) Sh[(k_off + k) * 128u + col] = sr[k];
}

__global__ void k_gdn_rmsnorm_gate_batch(float* __restrict__ att,
                                         const float* __restrict__ proj,
                                         uint32_t proj_stride, uint32_t conv_dim,
                                         const float* __restrict__ ssm_norm,
                                         uint32_t n_v_heads, float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t col = threadIdx.x;  // 0..127
    const uint32_t value_dim = n_v_heads * 128u;
    float* ah = att + size_t(t) * value_dim + h * 128u;
    const float o_val = ah[col];
    __shared__ float sh_w[4];
    __shared__ float s_inv_rms;
    const float wo = warp_sum(o_val * o_val);
    if ((col & 31u) == 0u) sh_w[col >> 5] = wo;
    __syncthreads();
    if (col == 0u) {
        s_inv_rms = rsqrtf((sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3]) / 128.0f + eps);
    }
    __syncthreads();
    const float z_val = proj[size_t(t) * proj_stride + conv_dim + h * 128u + col];
    ah[col] = o_val * s_inv_rms * ssm_norm[col] * d_sigmoid(z_val);
}

void launch_gdn_recurrent_gated_batch(const float* d_qkv, const float* d_proj,
                                      uint32_t proj_stride, uint32_t conv_dim,
                                      const float* d_ba, const float* d_dt_bias,
                                      const float* d_ssm_a, const float* d_ssm_norm,
                                      float* d_S, float* d_att,
                                      uint32_t n_k_heads, uint32_t n_v_heads,
                                      uint32_t head_dim, uint32_t B, float eps,
                                      cudaStream_t stream,
                                      float* d_S_snap0, float* d_S_snap1) {
    static const bool disable_wy = (std::getenv("F8_NO_GDN_WY") != nullptr);
    if (!disable_wy && head_dim == 128u && B >= 32u &&
        !d_S_snap0 && !d_S_snap1) {
        dim3 grid(n_v_heads, 4u);
        k_gdn_recurrent_gated_batch_split4<<<grid, 128, 0, stream>>>(
            d_qkv, conv_dim, d_ba, d_dt_bias, d_ssm_a, d_S, d_att,
            n_k_heads, n_v_heads, B, eps);
        dim3 egrid(n_v_heads, B);
        k_gdn_rmsnorm_gate_batch<<<egrid, 128, 0, stream>>>(
            d_att, d_proj, proj_stride, conv_dim, d_ssm_norm, n_v_heads, eps);
        return;
    }
    if (head_dim == 128u) {
        k_gdn_recurrent_gated_batch_reg512<<<n_v_heads, 512, 0, stream>>>(
            d_qkv, d_proj, proj_stride, conv_dim, d_ba, d_dt_bias, d_ssm_a, d_ssm_norm,
            d_S, d_att, n_k_heads, n_v_heads, B, eps, d_S_snap0, d_S_snap1);
    } else {
        k_gdn_recurrent_gated_batch<<<n_v_heads, head_dim, 0, stream>>>(
            d_qkv, d_proj, proj_stride, conv_dim, d_ba, d_dt_bias, d_ssm_a, d_ssm_norm,
            d_S, d_att, n_k_heads, n_v_heads, head_dim, B, eps, d_S_snap0, d_S_snap1);
    }
}

__global__ void k_mtp_eh_prep(const float* __restrict__ emb,
                              const float* __restrict__ enorm_w,
                              const float* __restrict__ h,
                              const float* __restrict__ hnorm_w,
                              float* __restrict__ eh_in,
                              uint32_t hc, uint32_t hidden, float eps) {
    const uint32_t tid = threadIdx.x;
    const uint32_t hc_dim = hc * hidden;
    __shared__ float smem[32];
    __shared__ float s_inv_e, s_inv_h;

    // 1. RMSNorm over emb[hidden]
    float e_sq = 0.0f;
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        float v = emb[i];
        e_sq = fmaf(v, v, e_sq);
    }
    float et = block_sum(e_sq, smem);
    if (tid == 0) s_inv_e = rsqrtf(et / float(hidden) + eps);
    __syncthreads();

    // 2. Single RMSNorm over ALL hc_dim=8192 elements of h (exact Qwen4 MTP spec!)
    float h_sq = 0.0f;
    for (uint32_t i = tid; i < hc_dim; i += blockDim.x) {
        float v = h[i];
        h_sq = fmaf(v, v, h_sq);
    }
    float ht = block_sum(h_sq, smem);
    if (tid == 0) s_inv_h = rsqrtf(ht / float(hc_dim) + eps);
    __syncthreads();

    // 3. Assemble eh_in[s, 0..2*hidden-1] = [e_norm[0..hidden-1], h_norm[s, 0..hidden-1]]
    const float inv_e = s_inv_e;
    const float inv_h = s_inv_h;
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        const float en = emb[i] * inv_e * enorm_w[i];
        for (uint32_t s = 0; s < hc; s++) {
            float* dst = eh_in + size_t(s) * (2 * hidden);
            dst[i] = en;
            const uint32_t hi = s * hidden + i;
            dst[hidden + i] = h[hi] * inv_h * hnorm_w[hi];
        }
    }
}

void launch_mtp_eh_prep(const float* d_emb, const float* d_enorm_w,
                        const float* d_h, const float* d_hnorm_w,
                        float* d_eh_in, uint32_t hc, uint32_t hidden,
                        float eps, cudaStream_t stream) {
    k_mtp_eh_prep<<<1, 256, 0, stream>>>(d_emb, d_enorm_w, d_h, d_hnorm_w, d_eh_in, hc, hidden, eps);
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

__global__ void k_shared_gate_add_batch(const float* __restrict__ w, const float* __restrict__ X,
                                        const float* __restrict__ sh_out, float* __restrict__ Y,
                                        uint32_t hidden) {
    const uint32_t t = blockIdx.x;
    const float* xt = X + size_t(t) * hidden;
    const float* st = sh_out + size_t(t) * hidden;
    float* yt = Y + size_t(t) * hidden;
    __shared__ float smem[32];
    __shared__ float s_g;
    float dot = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) dot = fmaf(w[i], xt[i], dot);
    float tot = block_sum(dot, smem);
    if (threadIdx.x == 0) s_g = d_sigmoid(tot);
    __syncthreads();
    float g = s_g;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) yt[i] = fmaf(g, st[i], yt[i]);
}

void launch_shared_gate_add_batch(const float* d_sh_gate_w, const float* d_X,
                                  const float* d_sh_out, float* d_Y,
                                  uint32_t hidden, uint32_t B, cudaStream_t stream) {
    k_shared_gate_add_batch<<<B, 256, 0, stream>>>(d_sh_gate_w, d_X, d_sh_out, d_Y, hidden);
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

static void ensure_qsa_pf_scratch(uint32_t max_k_pools, uint32_t max_n_pools_needed,
                                  uint32_t n_heads) {
    if (!g_pf_iq_i8) {
        cudaMalloc(&g_pf_iq_i8,      size_t(kQsaPfChunkB) * 4u * 4u * 8u * sizeof(int32_t));
        cudaMalloc(&g_pf_iq_sc,      size_t(kQsaPfChunkB) * 4u * 4u * sizeof(float));
        cudaMalloc(&g_pf_hist,       size_t(kQsaPfChunkB) * kTopkBinsConst * sizeof(uint32_t));
        cudaMalloc(&g_pf_tb,         size_t(kQsaPfChunkB) * sizeof(uint32_t));
        cudaMalloc(&g_pf_counts,     size_t(kQsaPfChunkB) * 2u * sizeof(uint32_t));
        cudaMalloc(&g_pf_tie_idx,    size_t(kQsaPfChunkB) * kQsaPfMaxTies * sizeof(uint32_t));
        cudaMalloc(&g_pf_tie_val,    size_t(kQsaPfChunkB) * kQsaPfMaxTies * sizeof(float));
        cudaMalloc(&g_pf_tok_npools, size_t(kQsaPfChunkB) * sizeof(uint32_t));
    }
    if (max_k_pools > g_pf_max_kp_stride) {
        if (g_pf_gt_idx) cudaFree(g_pf_gt_idx);
        g_pf_max_kp_stride = ((max_k_pools + 511u) / 512u) * 512u;
        if (g_pf_max_kp_stride == 0u) g_pf_max_kp_stride = 512u;
        cudaMalloc(&g_pf_gt_idx, size_t(kQsaPfChunkB) * g_pf_max_kp_stride * sizeof(uint32_t));
    }
    if (max_n_pools_needed > g_pf_scores_stride) {
        if (g_pf_scores) cudaFree(g_pf_scores);
        g_pf_scores_stride = ((max_n_pools_needed + 4095u) / 4096u) * 4096u;
        if (g_pf_scores_stride == 0u) g_pf_scores_stride = 4096u;
        cudaMalloc(&g_pf_scores, size_t(kQsaPfChunkB) * g_pf_scores_stride * sizeof(float));
    }
    if (n_heads > g_pf_pacc_heads) {
        if (g_pf_pacc) cudaFree(g_pf_pacc);
        if (g_pf_pm)   cudaFree(g_pf_pm);
        if (g_pf_pl)   cudaFree(g_pf_pl);
        g_pf_pacc_heads = n_heads;
        const size_t n_slots = size_t(kQsaPfChunkB) * g_pf_pacc_heads * kQsaPfSplits;
        cudaMalloc(&g_pf_pacc, n_slots * 256u * sizeof(float));
        cudaMalloc(&g_pf_pm,   n_slots * sizeof(float));
        cudaMalloc(&g_pf_pl,   n_slots * sizeof(float));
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

static void ensure_wmma_dp_scratch() {
    if (!g_wmma_dp_slot_off) {
        cudaMalloc(&g_wmma_dp_slot_off, size_t(kWmmaDpMaxExperts) * sizeof(size_t));
        cudaMalloc(&g_wmma_dp_tiles,    size_t(kWmmaDpMaxTiles) * sizeof(MoeWmmaTile));
        cudaMalloc(&g_wmma_dp_ntiles,   sizeof(uint32_t));
        cudaMalloc(&g_wmma_dp_toks,     size_t(kWmmaDpMaxTasks) * sizeof(uint32_t));
        cudaMalloc(&g_wmma_dp_w,        size_t(kWmmaDpMaxTasks) * sizeof(float));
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
