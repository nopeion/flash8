#pragma once
#include "ops/cpu/quant_common.hpp"

namespace f8 {

#if defined(__AVX512F__) && defined(__AVX512BW__)

static inline float dot_q4_k_q8_k(const BlockQ4_K* __restrict b, const BlockQ8K* __restrict q8, uint32_t k) {
    const uint32_t nb = k >> 8;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    float sumf = 0.0f;
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d) * q8[i].d;
        const float dmin = fp16_to_fp32_inline(b[i].dmin) * q8[i].d;
        const uint8_t* qs = b[i].qs;
        const int8_t* xq = q8[i].qs;
        const int16_t* bs = q8[i].bsums;
        uint8_t sc[8], mn[8];
        unpack_q4k_sm(b[i].scales, sc, mn);

        // w in [0..15], x in [-127..127] => maddubs_epi16 max 3810 << 32767 (exact, zero vpmulld!)
        __m512i sum_acc = _mm512_setzero_si512();
        for (int g = 0; g < 4; g++) {
            __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + g * 32));
            __m256i ql = _mm256_and_si256(qb, mask_lo);
            __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo);
            __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(ql), qh, 1);
            __m512i x01 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq + g * 64));
            __m512i scv = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi16(int16_t(sc[g * 2 + 0]))),
                _mm256_set1_epi16(int16_t(sc[g * 2 + 1])), 1);
            sum_acc = _mm512_add_epi32(sum_acc, _mm512_madd_epi16(_mm512_maddubs_epi16(w01, x01), scv));
        }
        const __m128i vmn = _mm_set_epi16(short(mn[7]), short(mn[6]), short(mn[5]), short(mn[4]),
                                          short(mn[3]), short(mn[2]), short(mn[1]), short(mn[0]));
        const __m128i xb = load_xbs8(bs);
        __m128i mp = _mm_madd_epi16(vmn, xb);
        mp = _mm_add_epi32(mp, _mm_shuffle_epi32(mp, _MM_SHUFFLE(1, 0, 3, 2)));
        mp = _mm_add_epi32(mp, _mm_shuffle_epi32(mp, _MM_SHUFFLE(2, 3, 0, 1)));
        const int32_t sum_min = _mm_cvtsi128_si32(mp);
        sumf += d * float(_mm512_reduce_add_epi32(sum_acc)) - dmin * float(sum_min);
    }
    return sumf;
}

static inline float dot_iq4_xs_q8_k(const BlockIq4Xs* __restrict b, const BlockQ8K* __restrict q8, uint32_t k) {
    const uint32_t nb = k >> 8;
    const __m256i lutU = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlUnsigned)));
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    float sumf = 0.0f;
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d) * q8[i].d;
        const uint8_t* qs = b[i].qs;
        const int8_t* xq = q8[i].qs;
        const int16_t* bs = q8[i].bsums;
        const uint16_t sh = b[i].scales_h;
        __m512i sum_acc = zero;
        int32_t sum_bias = 0;
        for (int ib = 0; ib < 8; ib += 2) {
            const uint8_t sl = b[i].scales_l[ib >> 1];
            const int32_t ls0 = int32_t((sl & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
            const int32_t ls1 = int32_t((sl >> 4)  | (((sh >> (2 * ib + 2)) & 3) << 4)) - 32;

            sum_bias += ls0 * (int32_t(bs[ib * 2 + 0]) + int32_t(bs[ib * 2 + 1])) +
                        ls1 * (int32_t(bs[ib * 2 + 2]) + int32_t(bs[ib * 2 + 3]));

            __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
            __m256i lo = _mm256_shuffle_epi8(lutU, _mm256_and_si256(qb, mask_lo));
            __m256i hi = _mm256_shuffle_epi8(lutU, _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo));
            __m256i w0 = _mm256_permute2x128_si256(lo, hi, 0x20);
            __m256i w1 = _mm256_permute2x128_si256(lo, hi, 0x31);
            __m512i w64 = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
            __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq));
            __m512i p32 = dpbusd_epi32_compat(zero, w64, x64);
            __m512i scv = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(ls0)),
                                             _mm256_set1_epi32(ls1), 1);
            sum_acc = _mm512_add_epi32(sum_acc, _mm512_mullo_epi32(p32, scv));
            qs += 32;
            xq += 64;
        }
        sumf += d * float(_mm512_reduce_add_epi32(sum_acc) - 128 * sum_bias);
    }
    return sumf;
}

// 512-bit AVX-512 IQ3_S decode (M=1): unsigned grid in [1..15] x sign-flipped x in [-127..127]
// => maddubs_epi16 max 3810 << 32767 (exact, zero vpmulld, zero wbias, zero xu8 conversion!).
static inline float dot_iq3_s_q8_k(const BlockIq3S* __restrict b, const BlockQ8K* __restrict q8, uint32_t k) {
    const uint32_t nb = k >> 8;
    const __m512i zero = _mm512_setzero_si512();
    float sumf = 0.0f;
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d) * q8[i].d;
        const uint8_t* qs = b[i].qs;
        const uint8_t* qh = b[i].qh;
        const uint8_t* signs = b[i].signs;
        const int8_t* xq = q8[i].qs;
        __m512i sum_acc = zero;
        for (int g = 0; g < 4; g++) {
            const uint8_t scb = b[i].scales[g];
            const int16_t s0 = int16_t(1 + 2 * (scb & 0xF));
            const int16_t s1 = int16_t(1 + 2 * (scb >> 4));
            const __m512i scv = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi16(s0)), _mm256_set1_epi16(s1), 1);
            const __m512i g64 = iq3s_load_grid64(qs, qh[0], qh[1]);
            uint64_t sm64;
            std::memcpy(&sm64, signs, 8);
            __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq));
            x64 = _mm512_mask_sub_epi8(x64, __mmask64(sm64), zero, x64);
            sum_acc = _mm512_add_epi32(sum_acc, _mm512_madd_epi16(_mm512_maddubs_epi16(g64, x64), scv));
            qs += 16;
            qh += 2;
            signs += 8;
            xq += 64;
        }
        sumf += d * float(_mm512_reduce_add_epi32(sum_acc));
    }
    return sumf;
}

// Unpack 64 5-bit Q5_K weights for chunk G in 0..3 (low 32 = sub-block 2*G, high 32 = 2*G+1).
// High bit (bit 2*G or 2*G+1 of qh[l]) is placed at bit 4 (0x10); word-shift bleed is masked away by bit16.
template <int G>
static inline __m512i unpack_q5k_w64(const uint8_t* qs32, __m256i qhb,
                                     __m256i mask_lo, __m256i bit16) {
    const __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs32));
    __m256i h0, h1;
    if constexpr (G == 0) {
        h0 = _mm256_and_si256(_mm256_slli_epi16(qhb, 4), bit16);
        h1 = _mm256_and_si256(_mm256_slli_epi16(qhb, 3), bit16);
    } else if constexpr (G == 1) {
        h0 = _mm256_and_si256(_mm256_slli_epi16(qhb, 2), bit16);
        h1 = _mm256_and_si256(_mm256_slli_epi16(qhb, 1), bit16);
    } else if constexpr (G == 2) {
        h0 = _mm256_and_si256(qhb, bit16);
        h1 = _mm256_and_si256(_mm256_srli_epi16(qhb, 1), bit16);
    } else {
        h0 = _mm256_and_si256(_mm256_srli_epi16(qhb, 2), bit16);
        h1 = _mm256_and_si256(_mm256_srli_epi16(qhb, 3), bit16);
    }
    const __m256i ql = _mm256_or_si256(_mm256_and_si256(qb, mask_lo), h0);
    const __m256i qh = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo), h1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(ql), qh, 1);
}

static inline float dot_q5_k_q8_k(const BlockQ5_K* __restrict b, const BlockQ8K* __restrict q8, uint32_t k) {
    const uint32_t nb = k >> 8;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i bit16 = _mm256_set1_epi8(0x10);
    float sumf = 0.0f;
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d) * q8[i].d;
        const float dmin = fp16_to_fp32_inline(b[i].dmin) * q8[i].d;
        const uint8_t* qs = b[i].qs;
        const __m256i qhb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[i].qh));
        const int8_t* xq = q8[i].qs;
        const int16_t* bs = q8[i].bsums;
        uint8_t sc[8], mn[8];
        unpack_q4k_sm(b[i].scales, sc, mn);

        // w in [0..31], x in [-127..127] => maddubs_epi16 max 7874 << 32767 (exact, zero vpmulld).
        auto step = [&](__m512i w01, int g) -> __m512i {
            const __m512i x01 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq + g * 64));
            const __m512i scv = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi16(int16_t(sc[g * 2 + 0]))),
                _mm256_set1_epi16(int16_t(sc[g * 2 + 1])), 1);
            return _mm512_madd_epi16(_mm512_maddubs_epi16(w01, x01), scv);
        };
        __m512i sum_acc = step(unpack_q5k_w64<0>(qs +  0, qhb, mask_lo, bit16), 0);
        sum_acc = _mm512_add_epi32(sum_acc, step(unpack_q5k_w64<1>(qs + 32, qhb, mask_lo, bit16), 1));
        sum_acc = _mm512_add_epi32(sum_acc, step(unpack_q5k_w64<2>(qs + 64, qhb, mask_lo, bit16), 2));
        sum_acc = _mm512_add_epi32(sum_acc, step(unpack_q5k_w64<3>(qs + 96, qhb, mask_lo, bit16), 3));

        const __m128i vmn = _mm_set_epi16(short(mn[7]), short(mn[6]), short(mn[5]), short(mn[4]),
                                          short(mn[3]), short(mn[2]), short(mn[1]), short(mn[0]));
        const __m128i xb = load_xbs8(bs);
        __m128i mp = _mm_madd_epi16(vmn, xb);
        mp = _mm_add_epi32(mp, _mm_shuffle_epi32(mp, _MM_SHUFFLE(1, 0, 3, 2)));
        mp = _mm_add_epi32(mp, _mm_shuffle_epi32(mp, _MM_SHUFFLE(2, 3, 0, 1)));
        const int32_t sum_min = _mm_cvtsi128_si32(mp);
        sumf += d * float(_mm512_reduce_add_epi32(sum_acc)) - dmin * float(sum_min);
    }
    return sumf;
}

static inline float vec_dot_q_q8k(uint32_t ggml_type, const void* w_row,
                                  const BlockQ8K* x_q8, const float* x_f32, uint32_t k) {
    switch (ggml_type) {
        case GGML_Q4_K:   return dot_q4_k_q8_k(static_cast<const BlockQ4_K*>(w_row), x_q8, k);
        case GGML_Q5_K:   return dot_q5_k_q8_k(static_cast<const BlockQ5_K*>(w_row), x_q8, k);
        case GGML_IQ4_XS: return dot_iq4_xs_q8_k(static_cast<const BlockIq4Xs*>(w_row), x_q8, k);
        case GGML_IQ3_S:  return dot_iq3_s_q8_k(static_cast<const BlockIq3S*>(w_row), x_q8, k);
        default:          return vec_dot_q(ggml_type, w_row, x_f32, k);
    }
}

// ---- 4-Row Simultaneous Decode Micro-Kernels (M = 1) ------------------------
// Load x_q8 ONCE per block across 4 consecutive weight rows and reduce via hsum4_epi32.

static inline void dot4_q4_k_q8_k(const uint8_t* __restrict base, size_t row_b,
                                  const BlockQ8K* __restrict q8, uint32_t k, float out[4]) {
    const uint32_t nb = k >> 8;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const auto* b0 = reinterpret_cast<const BlockQ4_K*>(base + 0 * row_b);
    const auto* b1 = reinterpret_cast<const BlockQ4_K*>(base + 1 * row_b);
    const auto* b2 = reinterpret_cast<const BlockQ4_K*>(base + 2 * row_b);
    const auto* b3 = reinterpret_cast<const BlockQ4_K*>(base + 3 * row_b);
    __m128 vacc = _mm_setzero_ps();
    for (uint32_t i = 0; i < nb; i++) {
        const __m512i x0 = _mm512_loadu_si512(q8[i].qs +   0);
        const __m512i x1 = _mm512_loadu_si512(q8[i].qs +  64);
        const __m512i x2 = _mm512_loadu_si512(q8[i].qs + 128);
        const __m512i x3 = _mm512_loadu_si512(q8[i].qs + 192);
        const __m128i xb = load_xbs8(q8[i].bsums);
        const __m128 vxd = _mm_set1_ps(q8[i].d);

        auto eval_blk = [&](const BlockQ4_K& blk, float& wd_o, float& wm_o, __m128i& vmn_o) -> __m512i {
            wd_o = fp16_to_fp32_inline(blk.d);
            wm_o = fp16_to_fp32_inline(blk.dmin);
            uint8_t sc[8], mn[8];
            unpack_q4k_sm(blk.scales, sc, mn);
            vmn_o = _mm_set_epi16(short(mn[7]), short(mn[6]), short(mn[5]), short(mn[4]),
                                  short(mn[3]), short(mn[2]), short(mn[1]), short(mn[0]));
            const uint8_t* qs = blk.qs;
            const __m512i xs[4] = {x0, x1, x2, x3};
            __m512i acc = _mm512_setzero_si512();
            for (int g = 0; g < 4; g++) {
                __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + g * 32));
                __m512i w01 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_and_si256(qb, mask_lo)),
                    _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo), 1);
                __m512i scv = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi16(int16_t(sc[g * 2 + 0]))),
                    _mm256_set1_epi16(int16_t(sc[g * 2 + 1])), 1);
                acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(w01, xs[g]), scv));
            }
            return acc;
        };

        float wd[4], wm[4];
        __m128i mn[4];
        __m512i a0 = eval_blk(b0[i], wd[0], wm[0], mn[0]);
        __m512i a1 = eval_blk(b1[i], wd[1], wm[1], mn[1]);
        __m512i a2 = eval_blk(b2[i], wd[2], wm[2], mn[2]);
        __m512i a3 = eval_blk(b3[i], wd[3], wm[3], mn[3]);
        vacc = _mm_fmadd_ps(_mm_mul_ps(_mm_loadu_ps(wd), vxd),
                            _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a3)), vacc);
        vacc = _mm_fnmadd_ps(_mm_mul_ps(_mm_loadu_ps(wm), vxd),
                             _mm_cvtepi32_ps(hsum4_madd_epi16(mn[0], mn[1], mn[2], mn[3], xb)), vacc);
    }
    _mm_storeu_ps(out, vacc);
}

// Specialized ff == 512 (nb == 2) Q4_K down_exps kernel for M = 1:
// Keeps all 512 int8 elements of act_q8 pinned in 8 ZMM registers across all rows [b, e)!
static inline void down_q4k_ff512_rows(const uint8_t* __restrict dp, size_t d_row,
                                       const BlockQ8K* __restrict aq, float w,
                                       float* __restrict y_out, uint32_t b, uint32_t e) {
    const __m512i x00 = _mm512_loadu_si512(aq[0].qs +   0);
    const __m512i x01 = _mm512_loadu_si512(aq[0].qs +  64);
    const __m512i x02 = _mm512_loadu_si512(aq[0].qs + 128);
    const __m512i x03 = _mm512_loadu_si512(aq[0].qs + 192);
    const __m512i x10 = _mm512_loadu_si512(aq[1].qs +   0);
    const __m512i x11 = _mm512_loadu_si512(aq[1].qs +  64);
    const __m512i x12 = _mm512_loadu_si512(aq[1].qs + 128);
    const __m512i x13 = _mm512_loadu_si512(aq[1].qs + 192);
    const __m128i xb0 = load_xbs8(aq[0].bsums);
    const __m128i xb1 = load_xbs8(aq[1].bsums);
    const __m128 vxd0 = _mm_set1_ps(aq[0].d);
    const __m128 vxd1 = _mm_set1_ps(aq[1].d);
    const __m128 vw_ei = _mm_set1_ps(w);
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);

    auto eval_blk = [&](const BlockQ4_K& blk, __m512i y0, __m512i y1, __m512i y2, __m512i y3,
                        float& wd_o, float& wm_o, __m128i& vmn_o) -> __m512i {
        wd_o = fp16_to_fp32_inline(blk.d);
        wm_o = fp16_to_fp32_inline(blk.dmin);
        uint8_t sc[8], mn[8];
        unpack_q4k_sm(blk.scales, sc, mn);
        vmn_o = _mm_set_epi16(short(mn[7]), short(mn[6]), short(mn[5]), short(mn[4]),
                              short(mn[3]), short(mn[2]), short(mn[1]), short(mn[0]));
        const uint8_t* qs = blk.qs;
        const __m512i ys[4] = {y0, y1, y2, y3};
        __m512i acc = _mm512_setzero_si512();
        for (int g = 0; g < 4; g++) {
            __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + g * 32));
            __m512i w01 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(qb, mask_lo)),
                _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo), 1);
            __m512i scv = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi16(int16_t(sc[g * 2 + 0]))),
                _mm256_set1_epi16(int16_t(sc[g * 2 + 1])), 1);
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(w01, ys[g]), scv));
        }
        return acc;
    };

    uint32_t r = b;
    for (; r + 4 <= e; r += 4) {
        if (r + 8 <= e) {
            const uint8_t* pf0 = dp + size_t(r + 4) * d_row;
            const uint8_t* pf1 = pf0 + d_row;
            const uint8_t* pf2 = pf1 + d_row;
            const uint8_t* pf3 = pf2 + d_row;
            _mm_prefetch(reinterpret_cast<const char*>(pf0),       _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf0 + 192), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf1),       _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf1 + 192), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf2),       _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf2 + 192), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf3),       _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf3 + 192), _MM_HINT_T0);
        }
        // Read each row's 288 bytes (2 contiguous BlockQ4_K) strictly sequentially!
        const auto* b0 = reinterpret_cast<const BlockQ4_K*>(dp + size_t(r + 0) * d_row);
        const auto* b1 = reinterpret_cast<const BlockQ4_K*>(dp + size_t(r + 1) * d_row);
        const auto* b2 = reinterpret_cast<const BlockQ4_K*>(dp + size_t(r + 2) * d_row);
        const auto* b3 = reinterpret_cast<const BlockQ4_K*>(dp + size_t(r + 3) * d_row);
        float wd0[4], wm0[4], wd1[4], wm1[4];
        __m128i mn0[4], mn1[4];
        __m512i a0 = eval_blk(b0[0], x00, x01, x02, x03, wd0[0], wm0[0], mn0[0]);
        __m512i c0 = eval_blk(b0[1], x10, x11, x12, x13, wd1[0], wm1[0], mn1[0]);
        __m512i a1 = eval_blk(b1[0], x00, x01, x02, x03, wd0[1], wm0[1], mn0[1]);
        __m512i c1 = eval_blk(b1[1], x10, x11, x12, x13, wd1[1], wm1[1], mn1[1]);
        __m512i a2 = eval_blk(b2[0], x00, x01, x02, x03, wd0[2], wm0[2], mn0[2]);
        __m512i c2 = eval_blk(b2[1], x10, x11, x12, x13, wd1[2], wm1[2], mn1[2]);
        __m512i a3 = eval_blk(b3[0], x00, x01, x02, x03, wd0[3], wm0[3], mn0[3]);
        __m512i c3 = eval_blk(b3[1], x10, x11, x12, x13, wd1[3], wm1[3], mn1[3]);

        __m128 vacc = _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(wd0), vxd0),
                                 _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a3)));
        vacc = _mm_fnmadd_ps(_mm_mul_ps(_mm_loadu_ps(wm0), vxd0),
                             _mm_cvtepi32_ps(hsum4_madd_epi16(mn0[0], mn0[1], mn0[2], mn0[3], xb0)), vacc);
        vacc = _mm_fmadd_ps(_mm_mul_ps(_mm_loadu_ps(wd1), vxd1),
                            _mm_cvtepi32_ps(hsum4_epi32(c0, c1, c2, c3)), vacc);
        vacc = _mm_fnmadd_ps(_mm_mul_ps(_mm_loadu_ps(wm1), vxd1),
                             _mm_cvtepi32_ps(hsum4_madd_epi16(mn1[0], mn1[1], mn1[2], mn1[3], xb1)), vacc);
        _mm_storeu_ps(y_out + r, _mm_fmadd_ps(vw_ei, vacc, _mm_loadu_ps(y_out + r)));
    }
    for (; r < e; r++) {
        y_out[r] += w * dot_q4_k_q8_k(reinterpret_cast<const BlockQ4_K*>(dp + size_t(r) * d_row), aq, 512);
    }
}


static inline void dot4_iq4_xs_q8_k(const uint8_t* __restrict base, size_t row_b,
                                    const BlockQ8K* __restrict q8, uint32_t k, float out[4]) {
    const uint32_t nb = k >> 8;
    const __m256i lutU = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlUnsigned)));
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    const auto* b0 = reinterpret_cast<const BlockIq4Xs*>(base + 0 * row_b);
    const auto* b1 = reinterpret_cast<const BlockIq4Xs*>(base + 1 * row_b);
    const auto* b2 = reinterpret_cast<const BlockIq4Xs*>(base + 2 * row_b);
    const auto* b3 = reinterpret_cast<const BlockIq4Xs*>(base + 3 * row_b);
    __m128 vacc = _mm_setzero_ps();
    for (uint32_t i = 0; i < nb; i++) {
        const __m512i x0 = _mm512_loadu_si512(q8[i].qs +   0);
        const __m512i x1 = _mm512_loadu_si512(q8[i].qs +  64);
        const __m512i x2 = _mm512_loadu_si512(q8[i].qs + 128);
        const __m512i x3 = _mm512_loadu_si512(q8[i].qs + 192);
        const __m128i xb = load_xbs8(q8[i].bsums);
        const __m128 vxd = _mm_set1_ps(q8[i].d);
        const __m512i xs[4] = {x0, x1, x2, x3};

        auto eval_blk = [&](const BlockIq4Xs& blk, float& wd_o, __m128i& vsc_o) -> __m512i {
            wd_o = fp16_to_fp32_inline(blk.d);
            const uint8_t* qs = blk.qs;
            const uint16_t sh = blk.scales_h;
            int16_t sc16[8];
            __m512i acc = zero;
            for (int g = 0; g < 4; g++) {
                const int ib = g * 2;
                const uint8_t sl = blk.scales_l[g];
                const int32_t ls0 = int32_t((sl & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
                const int32_t ls1 = int32_t((sl >> 4)  | (((sh >> (2 * ib + 2)) & 3) << 4)) - 32;
                sc16[ib + 0] = int16_t(ls0);
                sc16[ib + 1] = int16_t(ls1);
                __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + g * 32));
                __m256i lo = _mm256_shuffle_epi8(lutU, _mm256_and_si256(qb, mask_lo));
                __m256i hi = _mm256_shuffle_epi8(lutU, _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo));
                __m256i w0 = _mm256_permute2x128_si256(lo, hi, 0x20);
                __m256i w1 = _mm256_permute2x128_si256(lo, hi, 0x31);
                __m512i w64 = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
                __m512i scv = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi32(ls0)), _mm256_set1_epi32(ls1), 1);
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, w64, xs[g]), scv));
            }
            vsc_o = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sc16));
            return acc;
        };

        float wd[4];
        __m128i vsc[4];
        __m512i a0 = eval_blk(b0[i], wd[0], vsc[0]);
        __m512i a1 = eval_blk(b1[i], wd[1], vsc[1]);
        __m512i a2 = eval_blk(b2[i], wd[2], vsc[2]);
        __m512i a3 = eval_blk(b3[i], wd[3], vsc[3]);
        __m128i sums = hsum4_epi32(a0, a1, a2, a3);
        __m128i bias = _mm_slli_epi32(hsum4_madd_epi16(vsc[0], vsc[1], vsc[2], vsc[3], xb), 7);
        vacc = _mm_fmadd_ps(_mm_mul_ps(_mm_loadu_ps(wd), vxd),
                            _mm_cvtepi32_ps(_mm_sub_epi32(sums, bias)), vacc);
    }
    _mm_storeu_ps(out, vacc);
}

static inline void dot4_iq3_s_q8_k(const uint8_t* __restrict base, size_t row_b,
                                   const BlockQ8K* __restrict q8, uint32_t k, float out[4]) {
    const uint32_t nb = k >> 8;
    const __m512i zero = _mm512_setzero_si512();
    const auto* b0 = reinterpret_cast<const BlockIq3S*>(base + 0 * row_b);
    const auto* b1 = reinterpret_cast<const BlockIq3S*>(base + 1 * row_b);
    const auto* b2 = reinterpret_cast<const BlockIq3S*>(base + 2 * row_b);
    const auto* b3 = reinterpret_cast<const BlockIq3S*>(base + 3 * row_b);
    __m128 vacc = _mm_setzero_ps();
    for (uint32_t i = 0; i < nb; i++) {
        const __m512i xs[4] = {
            _mm512_loadu_si512(q8[i].qs +   0),
            _mm512_loadu_si512(q8[i].qs +  64),
            _mm512_loadu_si512(q8[i].qs + 128),
            _mm512_loadu_si512(q8[i].qs + 192),
        };
        const __m128 vxd = _mm_set1_ps(q8[i].d);

        auto eval_blk = [&](const BlockIq3S& blk, float& wd_o) -> __m512i {
            wd_o = fp16_to_fp32_inline(blk.d);
            const uint8_t* qs = blk.qs;
            const uint8_t* qh = blk.qh;
            const uint8_t* signs = blk.signs;
            __m512i acc = zero;
            for (int g = 0; g < 4; g++) {
                const uint8_t scb = blk.scales[g];
                const int16_t s0 = int16_t(1 + 2 * (scb & 0xF));
                const int16_t s1 = int16_t(1 + 2 * (scb >> 4));
                const __m512i scv = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi16(s0)), _mm256_set1_epi16(s1), 1);
                const __m512i g64 = iq3s_load_grid64(qs, qh[0], qh[1]);
                uint64_t sm64;
                std::memcpy(&sm64, signs, 8);
                const __m512i x64 = _mm512_mask_sub_epi8(xs[g], __mmask64(sm64), zero, xs[g]);
                acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(g64, x64), scv));
                qs += 16;
                qh += 2;
                signs += 8;
            }
            return acc;
        };

        float wd[4];
        __m512i a0 = eval_blk(b0[i], wd[0]);
        __m512i a1 = eval_blk(b1[i], wd[1]);
        __m512i a2 = eval_blk(b2[i], wd[2]);
        __m512i a3 = eval_blk(b3[i], wd[3]);
        vacc = _mm_fmadd_ps(_mm_mul_ps(_mm_loadu_ps(wd), vxd),
                            _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a3)), vacc);
    }
    _mm_storeu_ps(out, vacc);
}

static inline void dot4_q5_k_q8_k(const uint8_t* __restrict base, size_t row_b,
                                  const BlockQ8K* __restrict q8, uint32_t k, float out[4]) {
    const uint32_t nb = k >> 8;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i bit16 = _mm256_set1_epi8(0x10);
    const auto* b0 = reinterpret_cast<const BlockQ5_K*>(base + 0 * row_b);
    const auto* b1 = reinterpret_cast<const BlockQ5_K*>(base + 1 * row_b);
    const auto* b2 = reinterpret_cast<const BlockQ5_K*>(base + 2 * row_b);
    const auto* b3 = reinterpret_cast<const BlockQ5_K*>(base + 3 * row_b);
    __m128 vacc = _mm_setzero_ps();
    for (uint32_t i = 0; i < nb; i++) {
        const __m512i x0 = _mm512_loadu_si512(q8[i].qs +   0);
        const __m512i x1 = _mm512_loadu_si512(q8[i].qs +  64);
        const __m512i x2 = _mm512_loadu_si512(q8[i].qs + 128);
        const __m512i x3 = _mm512_loadu_si512(q8[i].qs + 192);
        const __m128i xb = load_xbs8(q8[i].bsums);
        const __m128 vxd = _mm_set1_ps(q8[i].d);

        auto eval_blk = [&](const BlockQ5_K& blk, float& wd_o, float& wm_o, __m128i& vmn_o) -> __m512i {
            wd_o = fp16_to_fp32_inline(blk.d);
            wm_o = fp16_to_fp32_inline(blk.dmin);
            uint8_t sc[8], mn[8];
            unpack_q4k_sm(blk.scales, sc, mn);
            vmn_o = _mm_set_epi16(short(mn[7]), short(mn[6]), short(mn[5]), short(mn[4]),
                                  short(mn[3]), short(mn[2]), short(mn[1]), short(mn[0]));
            const uint8_t* qs = blk.qs;
            const __m256i qhb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));
            auto step = [&](__m512i w01, __m512i xv, int g) -> __m512i {
                const __m512i scv = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi16(int16_t(sc[g * 2 + 0]))),
                    _mm256_set1_epi16(int16_t(sc[g * 2 + 1])), 1);
                return _mm512_madd_epi16(_mm512_maddubs_epi16(w01, xv), scv);
            };
            __m512i acc = step(unpack_q5k_w64<0>(qs +  0, qhb, mask_lo, bit16), x0, 0);
            acc = _mm512_add_epi32(acc, step(unpack_q5k_w64<1>(qs + 32, qhb, mask_lo, bit16), x1, 1));
            acc = _mm512_add_epi32(acc, step(unpack_q5k_w64<2>(qs + 64, qhb, mask_lo, bit16), x2, 2));
            acc = _mm512_add_epi32(acc, step(unpack_q5k_w64<3>(qs + 96, qhb, mask_lo, bit16), x3, 3));
            return acc;
        };

        float wd[4], wm[4];
        __m128i mn[4];
        __m512i a0 = eval_blk(b0[i], wd[0], wm[0], mn[0]);
        __m512i a1 = eval_blk(b1[i], wd[1], wm[1], mn[1]);
        __m512i a2 = eval_blk(b2[i], wd[2], wm[2], mn[2]);
        __m512i a3 = eval_blk(b3[i], wd[3], wm[3], mn[3]);
        vacc = _mm_fmadd_ps(_mm_mul_ps(_mm_loadu_ps(wd), vxd),
                            _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a3)), vacc);
        vacc = _mm_fnmadd_ps(_mm_mul_ps(_mm_loadu_ps(wm), vxd),
                             _mm_cvtepi32_ps(hsum4_madd_epi16(mn[0], mn[1], mn[2], mn[3], xb)), vacc);
    }
    _mm_storeu_ps(out, vacc);
}

static inline void dot4_q_q8k(uint32_t ggml_type, const uint8_t* base, size_t row_b,
                              const BlockQ8K* x_q8, const float* x_f32, uint32_t k, float out[4]) {
    switch (ggml_type) {
        case GGML_Q4_K:   dot4_q4_k_q8_k(base, row_b, x_q8, k, out); break;
        case GGML_Q5_K:   dot4_q5_k_q8_k(base, row_b, x_q8, k, out); break;
        case GGML_IQ4_XS: dot4_iq4_xs_q8_k(base, row_b, x_q8, k, out); break;
        case GGML_IQ3_S:  dot4_iq3_s_q8_k(base, row_b, x_q8, k, out); break;
        default:
            for (int r = 0; r < 4; r++) out[r] = vec_dot_q(ggml_type, base + size_t(r) * row_b, x_f32, k);
            break;
    }
}

#endif


}  // namespace f8
