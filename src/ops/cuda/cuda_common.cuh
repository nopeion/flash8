#pragma once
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
// CRITICAL: Do NOT use __constant__ for per-lane divergent LUT indexing - NVIDIA
// constant cache has only 1 broadcast port/warp and serializes 32-way divergent
// reads by 32x! __device__ + __ldg() routes through the 128 KB L1 read-only cache!

static __device__ const int8_t c_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

static __device__ const uint32_t c_iq3s_grid[512] = {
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
    return __half2float(__ushort_as_half(bits));
}
__device__ __forceinline__ uint16_t d_float_to_half(float x) {
    return __half_as_ushort(__float2half_rn(x));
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

// Precomputed Muse-Glimmer / DFlash-2 RoPE inverse frequencies: pow(500000.0, -2.0 * d / 128.0).
static __device__ const double c_muse_inv_freq[64] = {
    1.0,
    0.81462453533997149,
    0.66361313358344061,
    0.54059553924663618,
    0.44038239251201826,
    0.35874630387100516,
    0.29224354128265412,
    0.23806875700729004,
    0.19393665201053973,
    0.15798555517513328,
    0.12869891019023307,
    0.10484129047933349,
    0.085406288687061504,
    0.06957405936916969,
    0.056676735584979768,
    0.046170259528971514,
    0.037611426085383978,
    0.03063918999357231,
    0.024959436404248021,
    0.020332569087857816,
    0.016563409712611524,
    0.013492959855986011,
    0.010991696191053277,
    0.0089541054007290989,
    0.0072942339717056561,
    0.0059420620046282587,
    0.0048405495239895224,
    0.0039432304178117488,
    0.0032122522563848466,
    0.0026167794978855794,
    0.0021316927849055143,
    0.0017365292544437412,
    0.0014146193449567462,
    0.0011523836100180073,
    0.00093875996600605512,
    0.0007647369051735576,
    0.00062297344699848647,
    0.00050748945581439296,
    0.00041341335833628344,
    0.00033677667028191847,
    0.00027434653924669398,
    0.00022348942119242731,
    0.0001820599672521602,
    0.00014831051660103119,
    0.00012081738488894366,
    9.8420806034574636e-05,
    8.0176003923730018e-05,
    6.5313339979425725e-05,
    5.3205851162165353e-05,
    4.3342791292689056e-05,
    3.5308101016448802e-05,
    2.8762845096658642e-05,
    2.3430919339970811e-05,
    1.9087401820348642e-05,
    1.5549065789167007e-05,
    1.2666650427100557e-05,
    1.0318564143997223e-05,
    8.4057554851142031e-06,
    6.8475346360448645e-06,
    5.5781697648479523e-06,
    4.544113954341016e-06,
    3.701746716454487e-06,
    3.0155336966968278e-06,
    2.4565277220263979e-06,
};

__device__ __forceinline__ void d_rope_sincos(int32_t pos, uint32_t d,
                                              uint32_t rotary_dim, double theta,
                                              float& cs, float& sn) {
    if (rotary_dim == 64u && theta == 1e7 && d < 32u) {
        double ang = double(pos) * __ldg(&c_qwen4_inv_freq[d]);
        ang -= floor(ang * 0.15915494309189533577) * 6.28318530717958647692;
        __sincosf(float(ang), &sn, &cs);
    } else if (rotary_dim == 128u && theta == 500000.0 && d < 64u) {
        double ang = double(pos) * __ldg(&c_muse_inv_freq[d]);
        ang -= floor(ang * 0.15915494309189533577) * 6.28318530717958647692;
        __sincosf(float(ang), &sn, &cs);
    } else {
        double ang = double(pos) * pow(theta, -2.0 * double(d) / double(rotary_dim));
        cs = float(cos(ang));
        sn = float(sin(ang));
    }
}

// Naturally 2-byte aligned quant blocks (zero padding, even byte sizes).
// Avoid #pragma pack(1): NVCC 13.0 with GCC 13 miscompiles packed uint16_t
// stores on alignof==1 structs by dropping the low byte to 0x00.
struct DBlockQ8_0 { uint16_t d; int8_t qs[32]; };
struct DBlockQ4_0 { uint16_t d; uint8_t qs[16]; };
struct DBlockQ4_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct DBlockQ5_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct DBlockQ6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
struct DBlockIq4Nl { uint16_t d; uint8_t qs[16]; };
struct DBlockIq4Xs { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
struct DBlockIq3S { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; };
static_assert(sizeof(DBlockQ8_0)  == 34  && alignof(DBlockQ8_0)  == 2, "DBlockQ8_0 layout");
static_assert(sizeof(DBlockQ4_0)  == 18  && alignof(DBlockQ4_0)  == 2, "DBlockQ4_0 layout");
static_assert(sizeof(DBlockQ4_K)  == 144 && alignof(DBlockQ4_K)  == 2, "DBlockQ4_K layout");
static_assert(sizeof(DBlockQ5_K)  == 176 && alignof(DBlockQ5_K)  == 2, "DBlockQ5_K layout");
static_assert(sizeof(DBlockQ6_K)  == 210 && alignof(DBlockQ6_K)  == 2, "DBlockQ6_K layout");
static_assert(sizeof(DBlockIq4Nl) == 18  && alignof(DBlockIq4Nl) == 2, "DBlockIq4Nl layout");
static_assert(sizeof(DBlockIq4Xs) == 136 && alignof(DBlockIq4Xs) == 2, "DBlockIq4Xs layout");
static_assert(sizeof(DBlockIq3S)  == 110 && alignof(DBlockIq3S)  == 2, "DBlockIq3S layout");

// 40-byte Q8_1 activation block for __dp4a GEMV/GEMM & decode GPU MoE.
struct alignas(8) DBlockQ8_1 {
    float d;
    float s;  // d * sum(q_i) for exact Q4_K min-term subtraction
    int32_t qs[8];
};
static_assert(sizeof(DBlockQ8_1) == 40, "DBlockQ8_1 must be 40 bytes");
// Shared internal scratch limits & pointers (defined in cuda_gemm.cu).
static constexpr int      kWarpsPerBlock  = 4;
static constexpr uint32_t kX_Q8_1MaxCols  = 36864u;
static constexpr uint32_t kX_Q8_1MaxBlks  = 16u * (kX_Q8_1MaxCols / 32u);  // 18,432 blocks (720 KB, covers B<=16, in_cols<=36864)
static constexpr uint32_t kActQ8_1MaxBlks = 512u * (512u / 32u);           // 8192 blocks (320 KB, covers grouped stride 8 * 64)
static constexpr uint32_t kMaxUAction     = 8u * 520u;                     // 4160 bytes
static constexpr uint32_t kGqaSplits      = 24;
static constexpr uint32_t kArgmaxBlks     = 128;
static constexpr uint32_t kTopkBinsConst  = 2048;
static constexpr uint32_t kTopk64Blks     = 128;
static constexpr uint32_t kMaxBatchScratch = 16u;

extern DBlockQ8_1*         g_x_q8_1;
extern DBlockQ8_1*         g_act_q8_1;
extern uint8_t*            g_u_action;
extern float*              g_argmax_val2;
extern GpuGroupedHitBatch* g_grouped_batch_dp;
extern float*              g_attn_pacc;
extern float*              g_attn_pm;
extern float*              g_attn_pl;
extern uint32_t*           g_topk_hist;
extern uint32_t*           g_topk_tb;
extern float*              g_ple_gated;
extern float*              g_ple_normed;
extern float*              g_argmax_val;
extern int32_t*            g_argmax_idx;
extern float*              g_topk64_val;
extern int32_t*            g_topk64_idx;
extern int32_t*            g_iq_i8;
extern float*              g_iq_sc;

template <typename T>
inline void cu_malloc_checked(T** ptr, size_t bytes, const char* name) {
    *ptr = nullptr;
    const cudaError_t err = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
    if (err != cudaSuccess) {
        *ptr = nullptr;
        throw Error(std::string("cudaMalloc failed (") + name + ", " +
                    std::to_string(bytes) + " B): " + cudaGetErrorString(err));
    }
}

void ensure_internal_scratch();
void configure_hist_smem();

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

__device__ __forceinline__ void d_mma_m16n8k16_f16_acc(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
}
#endif


}  // namespace f8::cu
