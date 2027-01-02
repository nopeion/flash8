#pragma once
#include "ops/cpu/quant.hpp"

#include "core/common.hpp"
#include "format/gguf.hpp"
#include "ops/cpu/basic.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>

#if defined(__AVX2__) || defined(__AVX512F__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(_M_AMD64)))
#include <immintrin.h>
#endif

namespace f8 {

// Unsigned offset LUT (kIq4NlValues + 128) for 2x faster AVX-512 VNNI _mm512_dpbusd_epi32.
inline constexpr uint8_t kIq4NlUnsigned[16] = {
      1,  24,  45,  63,  79,  93, 106, 118,
    129, 141, 153, 166, 181, 197, 217, 241,
};

#if defined(__AVX512F__) && defined(__AVX512BW__)
// Exact AVX-512 VNNI dpbusd wrapper: uses _mm512_dpbusd_epi32 when VNNI is available
// (including MSVC /arch:AVX512), and an exact non-saturating AVX-512BW fallback otherwise
// (splits u8 a = (a & 0x7F) + 128*(a >> 7) so maddubs_epi16 never overflows int16).
static inline __m512i dpbusd_epi32_compat(__m512i acc, __m512i a, __m512i b) {
#if defined(__AVX512VNNI__) || defined(_MSC_VER)
    return _mm512_dpbusd_epi32(acc, a, b);
#else
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i a_lo = _mm512_and_si512(a, _mm512_set1_epi8(0x7F));
    const __m512i a_hi = _mm512_and_si512(_mm512_srli_epi16(a, 7), _mm512_set1_epi8(1));
    const __m512i p_lo = _mm512_madd_epi16(_mm512_maddubs_epi16(a_lo, b), ones16);
    const __m512i p_hi = _mm512_slli_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(a_hi, b), ones16), 7);
    return _mm512_add_epi32(acc, _mm512_add_epi32(p_lo, p_hi));
#endif
}
#endif

// ---- fp16 / bf16 helpers ----------------------------------------------------

static inline float fp16_to_fp32_inline(uint16_t h) {
#if defined(__F16C__) || defined(__AVX2__) || defined(__AVX512F__)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(h))));
#else
    uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}

static inline float bf16_to_fp32_inline(uint16_t b) {
    uint32_t bits = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// ---- Exact GGML block structs -----------------------------------------------

#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
struct BlockIq4Nl {
    uint16_t d;
    uint8_t qs[16];
};
struct BlockIq4Xs {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct BlockIq3S {
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
};
#pragma pack(pop)

static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 size");
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K size");
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K size");
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K size");
static_assert(sizeof(BlockIq4Nl) == 18, "BlockIq4Nl size");
static_assert(sizeof(BlockIq4Xs) == 136, "BlockIq4Xs size");
static_assert(sizeof(BlockIq3S) == 110, "BlockIq3S size");

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}


#if defined(__AVX512F__)
static inline float hsum_avx512(__m512 v) {
    return _mm512_reduce_add_ps(v);
}
#endif

#if defined(__AVX2__)
static inline float hsum_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
#endif


// ---- Fast Q8_K quantized-activation integer SIMD dot products (AVX-512) -----

struct BlockQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};

static inline void quantize_one_block_q8_k(const float* __restrict xi, BlockQ8K* __restrict out) {
    float amax = 0.0f;
#if defined(__AVX512F__)
    __m512 vmax = _mm512_setzero_ps();
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    for (int j = 0; j < 256; j += 16) {
        __m512 v = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(_mm512_loadu_ps(xi + j)), abs_mask));
        vmax = _mm512_max_ps(vmax, v);
    }
    amax = _mm512_reduce_max_ps(vmax);
#else
    for (int j = 0; j < 256; j++) {
        float a = std::fabs(xi[j]);
        if (a > amax) amax = a;
    }
#endif
    if (amax == 0.0f) {
        out->d = 0.0f;
        std::memset(out->qs, 0, 256);
        std::memset(out->bsums, 0, sizeof(out->bsums));
        return;
    }
    const float iscale = 127.0f / amax;
    out->d = amax / 127.0f;
#if defined(__AVX512F__)
    const __m512 vis = _mm512_set1_ps(iscale);
    const __m512i vmin = _mm512_set1_epi32(-127);
    const __m512i vmax_i = _mm512_set1_epi32(127);
    for (int g = 0; g < 16; g++) {
        __m512i q32 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xi + g * 16), vis));
        q32 = _mm512_min_epi32(_mm512_max_epi32(q32, vmin), vmax_i);
        out->bsums[g] = int16_t(_mm512_reduce_add_epi32(q32));
        __m128i q8 = _mm512_cvtsepi32_epi8(q32);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out->qs + g * 16), q8);
    }
#else
    for (int g = 0; g < 16; g++) {
        int s = 0;
        for (int j = 0; j < 16; j++) {
            int q = int(std::lround(xi[g * 16 + j] * iscale));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out->qs[g * 16 + j] = int8_t(q);
            s += q;
        }
        out->bsums[g] = int16_t(s);
    }
#endif
}

static void quantize_row_q8_k(const float* x, BlockQ8K* out, uint32_t k) {
    const uint32_t nb = k >> 8;
    for (uint32_t i = 0; i < nb; i++) {
        quantize_one_block_q8_k(x + size_t(i) * 256, out + i);
    }
}

#if defined(__AVX512F__) && defined(__AVX512BW__)

// Fast AVX-512 vectorized out[i] = silu(g[i]) * u[i] with range-reduced expf.
// Cody-Waite reduction + degree-7 Horner polynomial gives max rel err < 3e-7
// across the full finite domain, with exact clamping for |x| > 87 (no NaN/Inf).
// Note: `out` may alias `g` or `u` (e.g., in-place silu_mul on g4), so no __restrict.
static inline void silu_mul_avx512(const float* g, const float* u, float* out, uint32_t n) {
    const __m512 v_log2e  = _mm512_set1_ps(1.44269504088896341f);
    const __m512 v_ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 v_ln2_lo = _mm512_set1_ps(1.42860682030941723e-6f);
    const __m512 v_lo     = _mm512_set1_ps(-87.0f);
    const __m512 v_hi     = _mm512_set1_ps(87.0f);
    const __m512 v_one    = _mm512_set1_ps(1.0f);
    const __m512 v_c7     = _mm512_set1_ps(1.0f / 5040.0f);
    const __m512 v_c6     = _mm512_set1_ps(1.0f / 720.0f);
    const __m512 v_c5     = _mm512_set1_ps(1.0f / 120.0f);
    const __m512 v_c4     = _mm512_set1_ps(1.0f / 24.0f);
    const __m512 v_c3     = _mm512_set1_ps(1.0f / 6.0f);
    const __m512 v_c2     = _mm512_set1_ps(0.5f);
    const __m512i v_127   = _mm512_set1_epi32(127);

    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 x = _mm512_loadu_ps(g + i);
        const __m512 vu = _mm512_loadu_ps(u + i);
        // z = clamp(-x, -87, 87): exp(z) stays strictly finite and normal.
        __m512 z = _mm512_sub_ps(_mm512_setzero_ps(), x);
        z = _mm512_min_ps(_mm512_max_ps(z, v_lo), v_hi);
        const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(z, v_log2e),
                                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m512 r = _mm512_fnmadd_ps(kf, v_ln2_lo, _mm512_fnmadd_ps(kf, v_ln2_hi, z));
        __m512 p = _mm512_fmadd_ps(v_c7, r, v_c6);
        p = _mm512_fmadd_ps(p, r, v_c5);
        p = _mm512_fmadd_ps(p, r, v_c4);
        p = _mm512_fmadd_ps(p, r, v_c3);
        p = _mm512_fmadd_ps(p, r, v_c2);
        p = _mm512_fmadd_ps(p, r, v_one);
        p = _mm512_fmadd_ps(p, r, v_one);
        const __m512 pow2n = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(kf), v_127), 23));
        const __m512 e = _mm512_mul_ps(p, pow2n);
        const __mmask16 alive = _mm512_cmp_ps_mask(x, v_lo, _CMP_GE_OQ);
        const __m512 s = _mm512_maskz_div_ps(alive, x, _mm512_add_ps(v_one, e));
        _mm512_storeu_ps(out + i, _mm512_mul_ps(s, vu));
    }
    for (; i < n; i++) {
        out[i] = silu(g[i]) * u[i];
    }
}

static inline void q8k_block_to_u8(const int8_t* __restrict sq, uint8_t* __restrict du) {
    const __m512i c128 = _mm512_set1_epi8(-128);
    _mm512_storeu_si512(du +   0, _mm512_xor_si512(_mm512_loadu_si512(sq +   0), c128));
    _mm512_storeu_si512(du +  64, _mm512_xor_si512(_mm512_loadu_si512(sq +  64), c128));
    _mm512_storeu_si512(du + 128, _mm512_xor_si512(_mm512_loadu_si512(sq + 128), c128));
    _mm512_storeu_si512(du + 192, _mm512_xor_si512(_mm512_loadu_si512(sq + 192), c128));
}

static inline void prefetch_rows4(const uint8_t* base, size_t row_b) {
    for (int pr = 0; pr < 4; pr++) {
        const uint8_t* p = base + size_t(pr) * row_b;
        _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
        if (row_b > 192) _mm_prefetch(reinterpret_cast<const char*>(p + 192), _MM_HINT_T0);
        if (row_b > 448) _mm_prefetch(reinterpret_cast<const char*>(p + 448), _MM_HINT_T0);
        if (row_b > 704) _mm_prefetch(reinterpret_cast<const char*>(p + 704), _MM_HINT_T0);
        if (row_b > 960) _mm_prefetch(reinterpret_cast<const char*>(p + 960), _MM_HINT_T0);
    }
}

static inline __m512i iq3s_load_grid64(const uint8_t* qs, uint32_t qh0, uint32_t qh1) {
    const int64_t p0 = static_cast<int64_t>(uint64_t(kIq3sGrid[qs[0]  | ((qh0 << 8) & 256u)]) |
                                            (uint64_t(kIq3sGrid[qs[1]  | ((qh0 << 7) & 256u)]) << 32));
    const int64_t p1 = static_cast<int64_t>(uint64_t(kIq3sGrid[qs[2]  | ((qh0 << 6) & 256u)]) |
                                            (uint64_t(kIq3sGrid[qs[3]  | ((qh0 << 5) & 256u)]) << 32));
    const int64_t p2 = static_cast<int64_t>(uint64_t(kIq3sGrid[qs[4]  | ((qh0 << 4) & 256u)]) |
                                            (uint64_t(kIq3sGrid[qs[5]  | ((qh0 << 3) & 256u)]) << 32));
    const int64_t p3 = static_cast<int64_t>(uint64_t(kIq3sGrid[qs[6]  | ((qh0 << 2) & 256u)]) |
                                            (uint64_t(kIq3sGrid[qs[7]  | ((qh0 << 1) & 256u)]) << 32));
    const int64_t p4 = static_cast<int64_t>(uint64_t(kIq3sGrid[qs[8]  | ((qh1 << 8) & 256u)]) |
                                            (uint64_t(kIq3sGrid[qs[9]  | ((qh1 << 7) & 256u)]) << 32));
    const int64_t p5 = static_cast<int64_t>(uint64_t(kIq3sGrid[qs[10] | ((qh1 << 6) & 256u)]) |
                                            (uint64_t(kIq3sGrid[qs[11] | ((qh1 << 5) & 256u)]) << 32));
    const int64_t p6 = static_cast<int64_t>(uint64_t(kIq3sGrid[qs[12] | ((qh1 << 4) & 256u)]) |
                                            (uint64_t(kIq3sGrid[qs[13] | ((qh1 << 3) & 256u)]) << 32));
    const int64_t p7 = static_cast<int64_t>(uint64_t(kIq3sGrid[qs[14] | ((qh1 << 2) & 256u)]) |
                                            (uint64_t(kIq3sGrid[qs[15] | ((qh1 << 1) & 256u)]) << 32));
    return _mm512_set_epi64(p7, p6, p5, p4, p3, p2, p1, p0);
}

static inline void unpack_q4k_sm(const uint8_t* q, uint8_t sc[8], uint8_t mn[8]) {
    sc[0] = q[0] & 63; mn[0] = q[4] & 63;
    sc[1] = q[1] & 63; mn[1] = q[5] & 63;
    sc[2] = q[2] & 63; mn[2] = q[6] & 63;
    sc[3] = q[3] & 63; mn[3] = q[7] & 63;
    sc[4] = uint8_t((q[8]  & 0xF) | ((q[0] >> 6) << 4));
    mn[4] = uint8_t((q[8]  >> 4)  | ((q[4] >> 6) << 4));
    sc[5] = uint8_t((q[9]  & 0xF) | ((q[1] >> 6) << 4));
    mn[5] = uint8_t((q[9]  >> 4)  | ((q[5] >> 6) << 4));
    sc[6] = uint8_t((q[10] & 0xF) | ((q[2] >> 6) << 4));
    mn[6] = uint8_t((q[10] >> 4)  | ((q[6] >> 6) << 4));
    sc[7] = uint8_t((q[11] & 0xF) | ((q[3] >> 6) << 4));
    mn[7] = uint8_t((q[11] >> 4)  | ((q[7] >> 6) << 4));
}

static inline __m128i load_xbs8(const int16_t* bs16) {
    return _mm_hadd_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bs16)),
                          _mm_loadu_si128(reinterpret_cast<const __m128i*>(bs16 + 8)));
}

static inline __m128i hsum4_epi32(__m512i a, __m512i b, __m512i c, __m512i d) {
    __m256i a2 = _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
    __m256i b2 = _mm256_add_epi32(_mm512_castsi512_si256(b), _mm512_extracti64x4_epi64(b, 1));
    __m256i c2 = _mm256_add_epi32(_mm512_castsi512_si256(c), _mm512_extracti64x4_epi64(c, 1));
    __m256i d2 = _mm256_add_epi32(_mm512_castsi512_si256(d), _mm512_extracti64x4_epi64(d, 1));
    __m256i ab = _mm256_hadd_epi32(a2, b2);
    __m256i cd = _mm256_hadd_epi32(c2, d2);
    __m256i abcd = _mm256_hadd_epi32(ab, cd);
    return _mm_add_epi32(_mm256_castsi256_si128(abcd), _mm256_extracti128_si256(abcd, 1));
}

static inline __m128i hsum4_madd_epi16(__m128i v0, __m128i v1, __m128i v2, __m128i v3, __m128i b) {
    __m128i p0 = _mm_madd_epi16(v0, b);
    __m128i p1 = _mm_madd_epi16(v1, b);
    __m128i p2 = _mm_madd_epi16(v2, b);
    __m128i p3 = _mm_madd_epi16(v3, b);
    return _mm_hadd_epi32(_mm_hadd_epi32(p0, p1), _mm_hadd_epi32(p2, p3));
}

#endif

}  // namespace f8
