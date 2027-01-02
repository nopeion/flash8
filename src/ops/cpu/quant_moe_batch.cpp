#include "ops/cpu/quant_moe_q8k.hpp"

namespace f8 {

// ---- Multi-token (templated M = 2, 3, 4) AVX-512BW Q8_K dot products --------
// Templating M ensures `sum_acc[M]` stays 100% in ZMM registers with zero stack spills!
#if defined(__AVX512F__) && defined(__AVX512BW__)

// Forward declaration for tail fallback inside down_q4k_ff512_rows_m2.
template <uint32_t M>
static inline void dot_q4_k_q8_k_t(const BlockQ4_K* __restrict b,
                                   const BlockQ8K* const* q8_ptrs,
                                   uint32_t k, float* out);

// Register-pinned ff == 512 (nb == 2) Q4_K down_exps kernel for M = 2:
// Pins all 2 x 8 = 16 ZMM vectors of aq0/aq1 across [b, e), decodes 2 rows strictly
// sequentially (288 B/row) once across both tokens (24/32 ZMMs live, zero spills!).
static inline void down_q4k_ff512_rows_m2(const uint8_t* __restrict dp, size_t d_row,
                                          const BlockQ8K* __restrict aq0,
                                          const BlockQ8K* __restrict aq1,
                                          float w0, float w1,
                                          float* __restrict y0, float* __restrict y1,
                                          uint32_t b, uint32_t e) {
    const __m512i x00 = _mm512_loadu_si512(aq0[0].qs +   0);
    const __m512i x01 = _mm512_loadu_si512(aq0[0].qs +  64);
    const __m512i x02 = _mm512_loadu_si512(aq0[0].qs + 128);
    const __m512i x03 = _mm512_loadu_si512(aq0[0].qs + 192);
    const __m512i x04 = _mm512_loadu_si512(aq0[1].qs +   0);
    const __m512i x05 = _mm512_loadu_si512(aq0[1].qs +  64);
    const __m512i x06 = _mm512_loadu_si512(aq0[1].qs + 128);
    const __m512i x07 = _mm512_loadu_si512(aq0[1].qs + 192);

    const __m512i x10 = _mm512_loadu_si512(aq1[0].qs +   0);
    const __m512i x11 = _mm512_loadu_si512(aq1[0].qs +  64);
    const __m512i x12 = _mm512_loadu_si512(aq1[0].qs + 128);
    const __m512i x13 = _mm512_loadu_si512(aq1[0].qs + 192);
    const __m512i x14 = _mm512_loadu_si512(aq1[1].qs +   0);
    const __m512i x15 = _mm512_loadu_si512(aq1[1].qs +  64);
    const __m512i x16 = _mm512_loadu_si512(aq1[1].qs + 128);
    const __m512i x17 = _mm512_loadu_si512(aq1[1].qs + 192);

    const __m128i xb00 = load_xbs8(aq0[0].bsums);
    const __m128i xb01 = load_xbs8(aq0[1].bsums);
    const __m128i xb10 = load_xbs8(aq1[0].bsums);
    const __m128i xb11 = load_xbs8(aq1[1].bsums);
    const __m128 vxd0 = _mm_set_ps(aq1[0].d, aq1[0].d, aq0[0].d, aq0[0].d);
    const __m128 vxd1 = _mm_set_ps(aq1[1].d, aq1[1].d, aq0[1].d, aq0[1].d);
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);

    auto eval_blk_m2 = [&](const BlockQ4_K& blk,
                           __m512i a0, __m512i a1, __m512i a2, __m512i a3,
                           __m512i b0, __m512i b1, __m512i b2, __m512i b3,
                           float& wd_o, float& wm_o, __m128i& vmn_o,
                           __m512i& acc0, __m512i& acc1) {
        wd_o = fp16_to_fp32_inline(blk.d);
        wm_o = fp16_to_fp32_inline(blk.dmin);
        uint8_t sc[8], mn[8];
        unpack_q4k_sm(blk.scales, sc, mn);
        vmn_o = _mm_set_epi16(short(mn[7]), short(mn[6]), short(mn[5]), short(mn[4]),
                              short(mn[3]), short(mn[2]), short(mn[1]), short(mn[0]));
        const uint8_t* qs = blk.qs;
        auto step = [&](int g, __m512i u, __m512i v, bool first) {
            __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + g * 32));
            __m512i w01 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(qb, mask_lo)),
                _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo), 1);
            __m512i scv = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi16(int16_t(sc[g * 2 + 0]))),
                _mm256_set1_epi16(int16_t(sc[g * 2 + 1])), 1);
            __m512i p0 = _mm512_madd_epi16(_mm512_maddubs_epi16(w01, u), scv);
            __m512i p1 = _mm512_madd_epi16(_mm512_maddubs_epi16(w01, v), scv);
            if (first) { acc0 = p0; acc1 = p1; }
            else { acc0 = _mm512_add_epi32(acc0, p0); acc1 = _mm512_add_epi32(acc1, p1); }
        };
        step(0, a0, b0, true);
        step(1, a1, b1, false);
        step(2, a2, b2, false);
        step(3, a3, b3, false);
    };

    uint32_t r = b;
    for (; r + 2 <= e; r += 2) {
        if (r + 6 <= e) {
            const uint8_t* pf0 = dp + size_t(r + 4) * d_row;
            const uint8_t* pf1 = pf0 + d_row;
            _mm_prefetch(reinterpret_cast<const char*>(pf0),       _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf0 + 192), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf1),       _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf1 + 192), _MM_HINT_T0);
        }
        const auto* rb0 = reinterpret_cast<const BlockQ4_K*>(dp + size_t(r + 0) * d_row);
        const auto* rb1 = reinterpret_cast<const BlockQ4_K*>(dp + size_t(r + 1) * d_row);
        float wd0[2], wm0[2], wd1[2], wm1[2];
        __m128i mn0[2], mn1[2];
        __m512i a00, a10, c00, c10, a01, a11, c01, c11;
        eval_blk_m2(rb0[0], x00, x01, x02, x03, x10, x11, x12, x13, wd0[0], wm0[0], mn0[0], a00, a10);
        eval_blk_m2(rb0[1], x04, x05, x06, x07, x14, x15, x16, x17, wd1[0], wm1[0], mn1[0], c00, c10);
        eval_blk_m2(rb1[0], x00, x01, x02, x03, x10, x11, x12, x13, wd0[1], wm0[1], mn0[1], a01, a11);
        eval_blk_m2(rb1[1], x04, x05, x06, x07, x14, x15, x16, x17, wd1[1], wm1[1], mn1[1], c01, c11);

        // Lane order: [t0_r0, t0_r1, t1_r0, t1_r1].
        const __m128 vwd0 = _mm_set_ps(wd0[1], wd0[0], wd0[1], wd0[0]);
        const __m128 vwm0 = _mm_set_ps(wm0[1], wm0[0], wm0[1], wm0[0]);
        const __m128i min0 = _mm_hadd_epi32(
            _mm_hadd_epi32(_mm_madd_epi16(mn0[0], xb00), _mm_madd_epi16(mn0[1], xb00)),
            _mm_hadd_epi32(_mm_madd_epi16(mn0[0], xb10), _mm_madd_epi16(mn0[1], xb10)));
        __m128 vacc = _mm_mul_ps(_mm_mul_ps(vwd0, vxd0),
                                 _mm_cvtepi32_ps(hsum4_epi32(a00, a01, a10, a11)));
        vacc = _mm_fnmadd_ps(_mm_mul_ps(vwm0, vxd0), _mm_cvtepi32_ps(min0), vacc);

        const __m128 vwd1 = _mm_set_ps(wd1[1], wd1[0], wd1[1], wd1[0]);
        const __m128 vwm1 = _mm_set_ps(wm1[1], wm1[0], wm1[1], wm1[0]);
        const __m128i min1 = _mm_hadd_epi32(
            _mm_hadd_epi32(_mm_madd_epi16(mn1[0], xb01), _mm_madd_epi16(mn1[1], xb01)),
            _mm_hadd_epi32(_mm_madd_epi16(mn1[0], xb11), _mm_madd_epi16(mn1[1], xb11)));
        vacc = _mm_fmadd_ps(_mm_mul_ps(vwd1, vxd1),
                            _mm_cvtepi32_ps(hsum4_epi32(c00, c01, c10, c11)), vacc);
        vacc = _mm_fnmadd_ps(_mm_mul_ps(vwm1, vxd1), _mm_cvtepi32_ps(min1), vacc);

        alignas(16) float rv[4];
        _mm_store_ps(rv, vacc);
        y0[r + 0] += w0 * rv[0];
        y0[r + 1] += w0 * rv[1];
        y1[r + 0] += w1 * rv[2];
        y1[r + 1] += w1 * rv[3];
    }
    for (; r < e; r++) {
        const BlockQ8K* ptrs[2] = {aq0, aq1};
        float out2[2];
        dot_q4_k_q8_k_t<2>(reinterpret_cast<const BlockQ4_K*>(dp + size_t(r) * d_row), ptrs, 512, out2);
        y0[r] += w0 * out2[0];
        y1[r] += w1 * out2[1];
    }
}

// Register-pinned ff == 512 (nb == 2) Q4_K down_exps kernel for M = 3:
// Pins all 3 x 8 = 24 ZMM vectors of aq0/aq1/aq2 across [b, e), evaluating 1 row
// (1 block at a time -> only 3 accumulators live -> 30/32 ZMMs, zero spills!).
static inline void down_q4k_ff512_rows_m3(const uint8_t* __restrict dp, size_t d_row,
                                          const BlockQ8K* __restrict aq0,
                                          const BlockQ8K* __restrict aq1,
                                          const BlockQ8K* __restrict aq2,
                                          float w0, float w1, float w2,
                                          float* __restrict y0, float* __restrict y1, float* __restrict y2,
                                          uint32_t b, uint32_t e) {
    const __m512i x00 = _mm512_loadu_si512(aq0[0].qs +   0);
    const __m512i x01 = _mm512_loadu_si512(aq0[0].qs +  64);
    const __m512i x02 = _mm512_loadu_si512(aq0[0].qs + 128);
    const __m512i x03 = _mm512_loadu_si512(aq0[0].qs + 192);
    const __m512i x04 = _mm512_loadu_si512(aq0[1].qs +   0);
    const __m512i x05 = _mm512_loadu_si512(aq0[1].qs +  64);
    const __m512i x06 = _mm512_loadu_si512(aq0[1].qs + 128);
    const __m512i x07 = _mm512_loadu_si512(aq0[1].qs + 192);

    const __m512i x10 = _mm512_loadu_si512(aq1[0].qs +   0);
    const __m512i x11 = _mm512_loadu_si512(aq1[0].qs +  64);
    const __m512i x12 = _mm512_loadu_si512(aq1[0].qs + 128);
    const __m512i x13 = _mm512_loadu_si512(aq1[0].qs + 192);
    const __m512i x14 = _mm512_loadu_si512(aq1[1].qs +   0);
    const __m512i x15 = _mm512_loadu_si512(aq1[1].qs +  64);
    const __m512i x16 = _mm512_loadu_si512(aq1[1].qs + 128);
    const __m512i x17 = _mm512_loadu_si512(aq1[1].qs + 192);

    const __m512i x20 = _mm512_loadu_si512(aq2[0].qs +   0);
    const __m512i x21 = _mm512_loadu_si512(aq2[0].qs +  64);
    const __m512i x22 = _mm512_loadu_si512(aq2[0].qs + 128);
    const __m512i x23 = _mm512_loadu_si512(aq2[0].qs + 192);
    const __m512i x24 = _mm512_loadu_si512(aq2[1].qs +   0);
    const __m512i x25 = _mm512_loadu_si512(aq2[1].qs +  64);
    const __m512i x26 = _mm512_loadu_si512(aq2[1].qs + 128);
    const __m512i x27 = _mm512_loadu_si512(aq2[1].qs + 192);

    const __m128i xb00 = load_xbs8(aq0[0].bsums);
    const __m128i xb01 = load_xbs8(aq0[1].bsums);
    const __m128i xb10 = load_xbs8(aq1[0].bsums);
    const __m128i xb11 = load_xbs8(aq1[1].bsums);
    const __m128i xb20 = load_xbs8(aq2[0].bsums);
    const __m128i xb21 = load_xbs8(aq2[1].bsums);
    const __m128 vxd0 = _mm_set_ps(0.0f, aq2[0].d, aq1[0].d, aq0[0].d);
    const __m128 vxd1 = _mm_set_ps(0.0f, aq2[1].d, aq1[1].d, aq0[1].d);
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);

    auto eval_blk_m3 = [&](const BlockQ4_K& blk,
                           __m512i u0, __m512i u1, __m512i u2, __m512i u3,
                           __m512i v0, __m512i v1, __m512i v2, __m512i v3,
                           __m512i z0, __m512i z1, __m512i z2, __m512i z3,
                           __m128i xb0, __m128i xb1, __m128i xb2, __m128 vxd) -> __m128 {
        const float wd = fp16_to_fp32_inline(blk.d);
        const float wm = fp16_to_fp32_inline(blk.dmin);
        uint8_t sc[8], mn[8];
        unpack_q4k_sm(blk.scales, sc, mn);
        const __m128i vmn = _mm_set_epi16(short(mn[7]), short(mn[6]), short(mn[5]), short(mn[4]),
                                          short(mn[3]), short(mn[2]), short(mn[1]), short(mn[0]));
        const uint8_t* qs = blk.qs;
        __m512i a0, a1, a2;
        auto step = [&](int g, __m512i u, __m512i v, __m512i z, bool first) {
            __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + g * 32));
            __m512i w01 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(qb, mask_lo)),
                _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo), 1);
            __m512i scv = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi16(int16_t(sc[g * 2 + 0]))),
                _mm256_set1_epi16(int16_t(sc[g * 2 + 1])), 1);
            __m512i p0 = _mm512_madd_epi16(_mm512_maddubs_epi16(w01, u), scv);
            __m512i p1 = _mm512_madd_epi16(_mm512_maddubs_epi16(w01, v), scv);
            __m512i p2 = _mm512_madd_epi16(_mm512_maddubs_epi16(w01, z), scv);
            if (first) { a0 = p0; a1 = p1; a2 = p2; }
            else {
                a0 = _mm512_add_epi32(a0, p0);
                a1 = _mm512_add_epi32(a1, p1);
                a2 = _mm512_add_epi32(a2, p2);
            }
        };
        step(0, u0, v0, z0, true);
        step(1, u1, v1, z1, false);
        step(2, u2, v2, z2, false);
        step(3, u3, v3, z3, false);

        const __m128i p0 = _mm_madd_epi16(vmn, xb0);
        const __m128i p1 = _mm_madd_epi16(vmn, xb1);
        const __m128i p2 = _mm_madd_epi16(vmn, xb2);
        const __m128i vmin = _mm_hadd_epi32(_mm_hadd_epi32(p0, p1), _mm_hadd_epi32(p2, p2));
        __m128 r0 = _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(wd), vxd),
                               _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a2)));
        return _mm_fnmadd_ps(_mm_mul_ps(_mm_set1_ps(wm), vxd), _mm_cvtepi32_ps(vmin), r0);
    };

    for (uint32_t r = b; r < e; r++) {
        if (r + 4 < e) {
            const uint8_t* pf = dp + size_t(r + 4) * d_row;
            _mm_prefetch(reinterpret_cast<const char*>(pf),       _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 192), _MM_HINT_T0);
        }
        const auto* rb = reinterpret_cast<const BlockQ4_K*>(dp + size_t(r) * d_row);
        __m128 vacc = eval_blk_m3(rb[0], x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23,
                                  xb00, xb10, xb20, vxd0);
        vacc = _mm_add_ps(vacc, eval_blk_m3(rb[1], x04, x05, x06, x07, x14, x15, x16, x17, x24, x25, x26, x27,
                                            xb01, xb11, xb21, vxd1));
        alignas(16) float rv[4];
        _mm_store_ps(rv, vacc);
        y0[r] += w0 * rv[0];
        y1[r] += w1 * rv[1];
        y2[r] += w2 * rv[2];
    }
}


template <uint32_t M>
static inline void dot_q4_k_q8_k_t(const BlockQ4_K* __restrict b,
                                   const BlockQ8K* const* q8_ptrs,
                                   uint32_t k, float* out) {
    const uint32_t nb = k >> 8;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    float accf[M] = {};
    for (uint32_t i = 0; i < nb; i++) {
        const float wd = fp16_to_fp32_inline(b[i].d);
        const float wdmin = fp16_to_fp32_inline(b[i].dmin);
        const uint8_t* qs = b[i].qs;
        uint8_t sc[8], mn[8];
        unpack_q4k_sm(b[i].scales, sc, mn);
        const __m128i vmn = _mm_set_epi16(short(mn[7]), short(mn[6]), short(mn[5]), short(mn[4]),
                                          short(mn[3]), short(mn[2]), short(mn[1]), short(mn[0]));
        __m512i sum_acc[M];
        for (uint32_t t = 0; t < M; t++) sum_acc[t] = _mm512_setzero_si512();
        for (int g = 0; g < 4; g++) {
            __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + g * 32));
            __m512i w01 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(qb, mask_lo)),
                _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo), 1);
            __m512i scv = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi16(int16_t(sc[g * 2 + 0]))),
                _mm256_set1_epi16(int16_t(sc[g * 2 + 1])), 1);
            for (uint32_t t = 0; t < M; t++) {
                __m512i x01 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q8_ptrs[t][i].qs + g * 64));
                sum_acc[t] = _mm512_add_epi32(sum_acc[t], _mm512_madd_epi16(_mm512_maddubs_epi16(w01, x01), scv));
            }
        }
        for (uint32_t t = 0; t < M; t++) {
            const float xd = q8_ptrs[t][i].d;
            __m128i mp = _mm_madd_epi16(vmn, load_xbs8(q8_ptrs[t][i].bsums));
            mp = _mm_add_epi32(mp, _mm_shuffle_epi32(mp, _MM_SHUFFLE(1, 0, 3, 2)));
            mp = _mm_add_epi32(mp, _mm_shuffle_epi32(mp, _MM_SHUFFLE(2, 3, 0, 1)));
            accf[t] += (wd * xd) * float(_mm512_reduce_add_epi32(sum_acc[t])) -
                       (wdmin * xd) * float(_mm_cvtsi128_si32(mp));
        }
    }
    for (uint32_t t = 0; t < M; t++) out[t] = accf[t];
}

template <uint32_t M>
static inline void dot_iq4_xs_q8_k_t(const BlockIq4Xs* __restrict b,
                                     const BlockQ8K* const* q8_ptrs,
                                     uint32_t k, float* out) {
    const uint32_t nb = k >> 8;
    const __m256i lutU = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlUnsigned)));
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    float accf[M] = {};
    for (uint32_t i = 0; i < nb; i++) {
        const float wd = fp16_to_fp32_inline(b[i].d);
        const uint8_t* qs = b[i].qs;
        const uint16_t sh = b[i].scales_h;
        __m512i sum_acc[M];
        int32_t sum_bias[M] = {};
        for (uint32_t t = 0; t < M; t++) sum_acc[t] = zero;
        for (int ib = 0; ib < 8; ib += 2) {
            const uint8_t sl = b[i].scales_l[ib >> 1];
            const int32_t ls0 = int32_t((sl & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
            const int32_t ls1 = int32_t((sl >> 4)  | (((sh >> (2 * ib + 2)) & 3) << 4)) - 32;

            __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
            __m256i lo = _mm256_shuffle_epi8(lutU, _mm256_and_si256(qb, mask_lo));
            __m256i hi = _mm256_shuffle_epi8(lutU, _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo));
            __m256i w0 = _mm256_permute2x128_si256(lo, hi, 0x20);
            __m256i w1 = _mm256_permute2x128_si256(lo, hi, 0x31);
            __m512i w64 = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
            __m512i scv = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(ls0)),
                                             _mm256_set1_epi32(ls1), 1);
            for (uint32_t t = 0; t < M; t++) {
                const int16_t* bs = q8_ptrs[t][i].bsums;
                sum_bias[t] += ls0 * (int32_t(bs[ib * 2 + 0]) + int32_t(bs[ib * 2 + 1])) +
                               ls1 * (int32_t(bs[ib * 2 + 2]) + int32_t(bs[ib * 2 + 3]));
                __m512i x64 = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(q8_ptrs[t][i].qs + ib * 32));
                __m512i p32 = dpbusd_epi32_compat(zero, w64, x64);
                sum_acc[t] = _mm512_add_epi32(sum_acc[t], _mm512_mullo_epi32(p32, scv));
            }
            qs += 32;
        }
        for (uint32_t t = 0; t < M; t++) {
            accf[t] += (wd * q8_ptrs[t][i].d) *
                       float(_mm512_reduce_add_epi32(sum_acc[t]) - 128 * sum_bias[t]);
        }
    }
    for (uint32_t t = 0; t < M; t++) out[t] = accf[t];
}

// 512-bit AVX-512 IQ3_S multi-token (M=2,3,4): zero-bias sign-mask path!
// Unsigned grid in [1..15] x sign-flipped x in [-127..127] => maddubs_epi16 max 3810 << 32767
// (zero vpmulld, zero wbias, zero xu8 conversion!).
template <uint32_t M>
static inline void dot_iq3_s_q8_k_t(const BlockIq3S* __restrict b,
                                    const BlockQ8K* const* q8_ptrs,
                                    uint32_t k, float* out) {
    const uint32_t nb = k >> 8;
    const __m512i zero = _mm512_setzero_si512();
    float accf[M] = {};
    for (uint32_t i = 0; i < nb; i++) {
        const float wd = fp16_to_fp32_inline(b[i].d);
        const uint8_t* qs = b[i].qs;
        const uint8_t* qh = b[i].qh;
        const uint8_t* signs = b[i].signs;
        __m512i sum_acc[M];
        for (uint32_t t = 0; t < M; t++) sum_acc[t] = zero;
        for (int g = 0; g < 4; g++) {
            const uint8_t scb = b[i].scales[g];
            const int16_t s0 = int16_t(1 + 2 * (scb & 0xF));
            const int16_t s1 = int16_t(1 + 2 * (scb >> 4));
            const __m512i scv = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi16(s0)), _mm256_set1_epi16(s1), 1);
            const __m512i g64 = iq3s_load_grid64(qs, qh[0], qh[1]);
            uint64_t sm64;
            std::memcpy(&sm64, signs, 8);
            const __mmask64 sm = __mmask64(sm64);
            for (uint32_t t = 0; t < M; t++) {
                const __m512i vx = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q8_ptrs[t][i].qs + g * 64));
                const __m512i x_neg = _mm512_mask_sub_epi8(vx, sm, zero, vx);
                sum_acc[t] = _mm512_add_epi32(sum_acc[t], _mm512_madd_epi16(_mm512_maddubs_epi16(g64, x_neg), scv));
            }
            qs += 16;
            qh += 2;
            signs += 8;
        }
        for (uint32_t t = 0; t < M; t++) {
            accf[t] += (wd * q8_ptrs[t][i].d) * float(_mm512_reduce_add_epi32(sum_acc[t]));
        }
    }
    for (uint32_t t = 0; t < M; t++) out[t] = accf[t];
}

// ---- 4-Row-by-M Simultaneous Decode Micro-Kernels (M = 2, 3, 4) -------------
// Unpacks each weight row ONCE across all M tokens AND reduces 4 rows via hsum4_epi32!
// Output layout: out[t][r] (token-major, 4 contiguous rows per token).

template <uint32_t M>
static inline void dot4_q4_k_q8_k_m(const uint8_t* __restrict base, size_t row_b,
                                    const BlockQ8K* const* q8_ptrs,
                                    uint32_t k, float out[4][4]) {
    const uint32_t nb = k >> 8;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const auto* bp0 = reinterpret_cast<const BlockQ4_K*>(base + 0 * row_b);
    const auto* bp1 = reinterpret_cast<const BlockQ4_K*>(base + 1 * row_b);
    const auto* bp2 = reinterpret_cast<const BlockQ4_K*>(base + 2 * row_b);
    const auto* bp3 = reinterpret_cast<const BlockQ4_K*>(base + 3 * row_b);
    const BlockQ4_K* const bp[4] = {bp0, bp1, bp2, bp3};
    __m128 vacc[M];
    for (uint32_t t = 0; t < M; t++) vacc[t] = _mm_setzero_ps();

    for (uint32_t i = 0; i < nb; i++) {
        float wd[4], wm[4];
        uint8_t sc[4][8];
        __m128i vmn[4];
        for (int r = 0; r < 4; r++) {
            const BlockQ4_K& blk = bp[r][i];
            wd[r] = fp16_to_fp32_inline(blk.d);
            wm[r] = fp16_to_fp32_inline(blk.dmin);
            uint8_t mn[8];
            unpack_q4k_sm(blk.scales, sc[r], mn);
            vmn[r] = _mm_set_epi16(short(mn[7]), short(mn[6]), short(mn[5]), short(mn[4]),
                                   short(mn[3]), short(mn[2]), short(mn[1]), short(mn[0]));
        }
        __m512i a[4][M];
        for (int r = 0; r < 4; r++)
            for (uint32_t t = 0; t < M; t++) a[r][t] = _mm512_setzero_si512();

        for (int g = 0; g < 4; g++) {
            __m512i vx[M];
            for (uint32_t t = 0; t < M; t++) {
                vx[t] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q8_ptrs[t][i].qs + g * 64));
            }
            for (int r = 0; r < 4; r++) {
                __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp[r][i].qs + g * 32));
                __m512i w01 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_and_si256(qb, mask_lo)),
                    _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo), 1);
                __m512i scv = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi16(int16_t(sc[r][g * 2 + 0]))),
                    _mm256_set1_epi16(int16_t(sc[r][g * 2 + 1])), 1);
                for (uint32_t t = 0; t < M; t++) {
                    a[r][t] = _mm512_add_epi32(a[r][t], _mm512_madd_epi16(_mm512_maddubs_epi16(w01, vx[t]), scv));
                }
            }
        }
        const __m128 vwd = _mm_loadu_ps(wd);
        const __m128 vwm = _mm_loadu_ps(wm);
        for (uint32_t t = 0; t < M; t++) {
            const __m128 vxd = _mm_set1_ps(q8_ptrs[t][i].d);
            const __m128i xb = load_xbs8(q8_ptrs[t][i].bsums);
            vacc[t] = _mm_fmadd_ps(_mm_mul_ps(vwd, vxd),
                                   _mm_cvtepi32_ps(hsum4_epi32(a[0][t], a[1][t], a[2][t], a[3][t])), vacc[t]);
            vacc[t] = _mm_fnmadd_ps(_mm_mul_ps(vwm, vxd),
                                    _mm_cvtepi32_ps(hsum4_madd_epi16(vmn[0], vmn[1], vmn[2], vmn[3], xb)), vacc[t]);
        }
    }
    for (uint32_t t = 0; t < M; t++) _mm_storeu_ps(out[t], vacc[t]);
}

template <uint32_t M>
static inline void dot4_iq4_xs_q8_k_m(const uint8_t* __restrict base, size_t row_b,
                                      const BlockQ8K* const* q8_ptrs,
                                      uint32_t k, float out[4][4]) {
    const uint32_t nb = k >> 8;
    const __m256i lutU = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlUnsigned)));
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    const BlockIq4Xs* const bp[4] = {
        reinterpret_cast<const BlockIq4Xs*>(base + 0 * row_b),
        reinterpret_cast<const BlockIq4Xs*>(base + 1 * row_b),
        reinterpret_cast<const BlockIq4Xs*>(base + 2 * row_b),
        reinterpret_cast<const BlockIq4Xs*>(base + 3 * row_b),
    };
    __m128 vacc[M];
    for (uint32_t t = 0; t < M; t++) vacc[t] = _mm_setzero_ps();

    for (uint32_t i = 0; i < nb; i++) {
        float wd[4];
        int16_t sc16[4][8];
        __m128i vsc[4];
        for (int r = 0; r < 4; r++) {
            const BlockIq4Xs& blk = bp[r][i];
            wd[r] = fp16_to_fp32_inline(blk.d);
            const uint16_t sh = blk.scales_h;
            for (int g = 0; g < 4; g++) {
                const int ib = g * 2;
                const uint8_t sl = blk.scales_l[g];
                sc16[r][ib + 0] = int16_t(int32_t((sl & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) - 32);
                sc16[r][ib + 1] = int16_t(int32_t((sl >> 4)  | (((sh >> (2 * ib + 2)) & 3) << 4)) - 32);
            }
            vsc[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sc16[r]));
        }
        __m512i a[4][M];
        for (int r = 0; r < 4; r++)
            for (uint32_t t = 0; t < M; t++) a[r][t] = zero;

        for (int g = 0; g < 4; g++) {
            __m512i vx[M];
            for (uint32_t t = 0; t < M; t++) {
                vx[t] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q8_ptrs[t][i].qs + g * 64));
            }
            for (int r = 0; r < 4; r++) {
                __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp[r][i].qs + g * 32));
                __m256i lo = _mm256_shuffle_epi8(lutU, _mm256_and_si256(qb, mask_lo));
                __m256i hi = _mm256_shuffle_epi8(lutU, _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo));
                __m256i w0 = _mm256_permute2x128_si256(lo, hi, 0x20);
                __m256i w1 = _mm256_permute2x128_si256(lo, hi, 0x31);
                __m512i w64 = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
                __m512i scv = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi32(sc16[r][g * 2 + 0])),
                    _mm256_set1_epi32(sc16[r][g * 2 + 1]), 1);
                for (uint32_t t = 0; t < M; t++) {
                    a[r][t] = _mm512_add_epi32(a[r][t], _mm512_mullo_epi32(dpbusd_epi32_compat(zero, w64, vx[t]), scv));
                }
            }
        }
        const __m128 vwd = _mm_loadu_ps(wd);
        for (uint32_t t = 0; t < M; t++) {
            const __m128 vxd = _mm_set1_ps(q8_ptrs[t][i].d);
            const __m128i xb = load_xbs8(q8_ptrs[t][i].bsums);
            const __m128i sums = hsum4_epi32(a[0][t], a[1][t], a[2][t], a[3][t]);
            const __m128i bias = _mm_slli_epi32(hsum4_madd_epi16(vsc[0], vsc[1], vsc[2], vsc[3], xb), 7);
            vacc[t] = _mm_fmadd_ps(_mm_mul_ps(vwd, vxd),
                                   _mm_cvtepi32_ps(_mm_sub_epi32(sums, bias)), vacc[t]);
        }
    }
    for (uint32_t t = 0; t < M; t++) _mm_storeu_ps(out[t], vacc[t]);
}

// Zero-bias sign-mask 4-row-by-M IQ3_S decode (M=2,3,4): unsigned grid [1..15] x sign-flipped
// signed x in [-127..127] => maddubs_epi16 max 3810 << 32767 (zero wbias, zero xu8, zero reduce_add!).
template <uint32_t M>
static inline void dot4_iq3_s_q8_k_m(const uint8_t* __restrict base, size_t row_b,
                                     const BlockQ8K* const* q8_ptrs,
                                     uint32_t k, float out[4][4]) {
    const uint32_t nb = k >> 8;
    const __m512i zero = _mm512_setzero_si512();
    const BlockIq3S* const bp[4] = {
        reinterpret_cast<const BlockIq3S*>(base + 0 * row_b),
        reinterpret_cast<const BlockIq3S*>(base + 1 * row_b),
        reinterpret_cast<const BlockIq3S*>(base + 2 * row_b),
        reinterpret_cast<const BlockIq3S*>(base + 3 * row_b),
    };
    __m128 vacc[M];
    for (uint32_t t = 0; t < M; t++) vacc[t] = _mm_setzero_ps();

    for (uint32_t i = 0; i < nb; i++) {
        float wd[4];
        for (int r = 0; r < 4; r++) wd[r] = fp16_to_fp32_inline(bp[r][i].d);
        __m512i a[4][M];
        for (int r = 0; r < 4; r++)
            for (uint32_t t = 0; t < M; t++) a[r][t] = zero;

        for (int g = 0; g < 4; g++) {
            __m512i vx[M];
            for (uint32_t t = 0; t < M; t++) {
                vx[t] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q8_ptrs[t][i].qs + g * 64));
            }
            for (int r = 0; r < 4; r++) {
                const BlockIq3S& blk = bp[r][i];
                const uint8_t scb = blk.scales[g];
                const int16_t s0 = int16_t(1 + 2 * (scb & 0xF));
                const int16_t s1 = int16_t(1 + 2 * (scb >> 4));
                const __m512i scv = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi16(s0)), _mm256_set1_epi16(s1), 1);
                const __m512i g64 = iq3s_load_grid64(blk.qs + g * 16, blk.qh[g * 2 + 0], blk.qh[g * 2 + 1]);
                uint64_t sm64;
                std::memcpy(&sm64, blk.signs + g * 8, 8);
                const __mmask64 sm = __mmask64(sm64);
                for (uint32_t t = 0; t < M; t++) {
                    const __m512i x_neg = _mm512_mask_sub_epi8(vx[t], sm, zero, vx[t]);
                    a[r][t] = _mm512_add_epi32(a[r][t], _mm512_madd_epi16(_mm512_maddubs_epi16(g64, x_neg), scv));
                }
            }
        }
        const __m128 vwd = _mm_loadu_ps(wd);
        for (uint32_t t = 0; t < M; t++) {
            const __m128 vxd = _mm_set1_ps(q8_ptrs[t][i].d);
            vacc[t] = _mm_fmadd_ps(_mm_mul_ps(vwd, vxd),
                                   _mm_cvtepi32_ps(hsum4_epi32(a[0][t], a[1][t], a[2][t], a[3][t])), vacc[t]);
        }
    }
    for (uint32_t t = 0; t < M; t++) _mm_storeu_ps(out[t], vacc[t]);
}

template <uint32_t M>
static inline void dot_q5_k_q8_k_t(const BlockQ5_K* __restrict b,
                                   const BlockQ8K* const* q8_ptrs,
                                   uint32_t k, float* out) {
    const uint32_t nb = k >> 8;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i bit16 = _mm256_set1_epi8(0x10);
    float accf[M] = {};
    for (uint32_t i = 0; i < nb; i++) {
        const float wd = fp16_to_fp32_inline(b[i].d);
        const float wdmin = fp16_to_fp32_inline(b[i].dmin);
        const uint8_t* qs = b[i].qs;
        const __m256i qhb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[i].qh));
        uint8_t sc[8], mn[8];
        unpack_q4k_sm(b[i].scales, sc, mn);
        const __m128i vmn = _mm_set_epi16(short(mn[7]), short(mn[6]), short(mn[5]), short(mn[4]),
                                          short(mn[3]), short(mn[2]), short(mn[1]), short(mn[0]));
        __m512i sum_acc[M];
        for (uint32_t t = 0; t < M; t++) sum_acc[t] = _mm512_setzero_si512();
        auto step = [&](__m512i w01, int g) {
            const __m512i scv = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi16(int16_t(sc[g * 2 + 0]))),
                _mm256_set1_epi16(int16_t(sc[g * 2 + 1])), 1);
            for (uint32_t t = 0; t < M; t++) {
                const __m512i x01 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q8_ptrs[t][i].qs + g * 64));
                sum_acc[t] = _mm512_add_epi32(sum_acc[t], _mm512_madd_epi16(_mm512_maddubs_epi16(w01, x01), scv));
            }
        };
        step(unpack_q5k_w64<0>(qs +  0, qhb, mask_lo, bit16), 0);
        step(unpack_q5k_w64<1>(qs + 32, qhb, mask_lo, bit16), 1);
        step(unpack_q5k_w64<2>(qs + 64, qhb, mask_lo, bit16), 2);
        step(unpack_q5k_w64<3>(qs + 96, qhb, mask_lo, bit16), 3);

        for (uint32_t t = 0; t < M; t++) {
            const float xd = q8_ptrs[t][i].d;
            __m128i mp = _mm_madd_epi16(vmn, load_xbs8(q8_ptrs[t][i].bsums));
            mp = _mm_add_epi32(mp, _mm_shuffle_epi32(mp, _MM_SHUFFLE(1, 0, 3, 2)));
            mp = _mm_add_epi32(mp, _mm_shuffle_epi32(mp, _MM_SHUFFLE(2, 3, 0, 1)));
            accf[t] += (wd * xd) * float(_mm512_reduce_add_epi32(sum_acc[t])) -
                       (wdmin * xd) * float(_mm_cvtsi128_si32(mp));
        }
    }
    for (uint32_t t = 0; t < M; t++) out[t] = accf[t];
}

template <uint32_t M>
static inline void dot4_q5_k_q8_k_m(const uint8_t* __restrict base, size_t row_b,
                                    const BlockQ8K* const* q8_ptrs,
                                    uint32_t k, float out[4][4]) {
    const uint32_t nb = k >> 8;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i bit16 = _mm256_set1_epi8(0x10);
    const BlockQ5_K* const bp[4] = {
        reinterpret_cast<const BlockQ5_K*>(base + 0 * row_b),
        reinterpret_cast<const BlockQ5_K*>(base + 1 * row_b),
        reinterpret_cast<const BlockQ5_K*>(base + 2 * row_b),
        reinterpret_cast<const BlockQ5_K*>(base + 3 * row_b),
    };
    __m128 vacc[M];
    for (uint32_t t = 0; t < M; t++) vacc[t] = _mm_setzero_ps();

    for (uint32_t i = 0; i < nb; i++) {
        float wd[4], wm[4];
        uint8_t sc[4][8];
        __m128i vmn[4];
        __m256i qhb[4];
        for (int r = 0; r < 4; r++) {
            const BlockQ5_K& blk = bp[r][i];
            wd[r] = fp16_to_fp32_inline(blk.d);
            wm[r] = fp16_to_fp32_inline(blk.dmin);
            qhb[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));
            uint8_t mn[8];
            unpack_q4k_sm(blk.scales, sc[r], mn);
            vmn[r] = _mm_set_epi16(short(mn[7]), short(mn[6]), short(mn[5]), short(mn[4]),
                                   short(mn[3]), short(mn[2]), short(mn[1]), short(mn[0]));
        }
        __m512i a[4][M];
        for (int r = 0; r < 4; r++)
            for (uint32_t t = 0; t < M; t++) a[r][t] = _mm512_setzero_si512();

        auto step_g = [&](auto g_tag) {
            constexpr int G = decltype(g_tag)::value;
            __m512i vx[M];
            for (uint32_t t = 0; t < M; t++) {
                vx[t] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q8_ptrs[t][i].qs + G * 64));
            }
            for (int r = 0; r < 4; r++) {
                const __m512i w01 = unpack_q5k_w64<G>(bp[r][i].qs + G * 32, qhb[r], mask_lo, bit16);
                const __m512i scv = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi16(int16_t(sc[r][G * 2 + 0]))),
                    _mm256_set1_epi16(int16_t(sc[r][G * 2 + 1])), 1);
                for (uint32_t t = 0; t < M; t++) {
                    a[r][t] = _mm512_add_epi32(a[r][t], _mm512_madd_epi16(_mm512_maddubs_epi16(w01, vx[t]), scv));
                }
            }
        };
        step_g(std::integral_constant<int, 0>{});
        step_g(std::integral_constant<int, 1>{});
        step_g(std::integral_constant<int, 2>{});
        step_g(std::integral_constant<int, 3>{});

        const __m128 vwd = _mm_loadu_ps(wd);
        const __m128 vwm = _mm_loadu_ps(wm);
        for (uint32_t t = 0; t < M; t++) {
            const __m128 vxd = _mm_set1_ps(q8_ptrs[t][i].d);
            const __m128i xb = load_xbs8(q8_ptrs[t][i].bsums);
            vacc[t] = _mm_fmadd_ps(_mm_mul_ps(vwd, vxd),
                                   _mm_cvtepi32_ps(hsum4_epi32(a[0][t], a[1][t], a[2][t], a[3][t])), vacc[t]);
            vacc[t] = _mm_fnmadd_ps(_mm_mul_ps(vwm, vxd),
                                    _mm_cvtepi32_ps(hsum4_madd_epi16(vmn[0], vmn[1], vmn[2], vmn[3], xb)), vacc[t]);
        }
    }
    for (uint32_t t = 0; t < M; t++) _mm_storeu_ps(out[t], vacc[t]);
}

static inline void vec_dot_q_q8k_m(uint32_t ggml_type, const void* w_row,
                                   const BlockQ8K* const* x_q8,
                                   const float* const* x_f32,
                                   uint32_t m, uint32_t k, float* out) {
    if (m == 1) {
        out[0] = vec_dot_q_q8k(ggml_type, w_row, x_q8[0], x_f32[0], k);
        return;
    }
    switch (ggml_type) {
        case GGML_Q4_K:
            if (m == 4) dot_q4_k_q8_k_t<4>(static_cast<const BlockQ4_K*>(w_row), x_q8, k, out);
            else if (m == 3) dot_q4_k_q8_k_t<3>(static_cast<const BlockQ4_K*>(w_row), x_q8, k, out);
            else dot_q4_k_q8_k_t<2>(static_cast<const BlockQ4_K*>(w_row), x_q8, k, out);
            break;
        case GGML_Q5_K:
            if (m == 4) dot_q5_k_q8_k_t<4>(static_cast<const BlockQ5_K*>(w_row), x_q8, k, out);
            else if (m == 3) dot_q5_k_q8_k_t<3>(static_cast<const BlockQ5_K*>(w_row), x_q8, k, out);
            else dot_q5_k_q8_k_t<2>(static_cast<const BlockQ5_K*>(w_row), x_q8, k, out);
            break;
        case GGML_IQ4_XS:
            if (m == 4) dot_iq4_xs_q8_k_t<4>(static_cast<const BlockIq4Xs*>(w_row), x_q8, k, out);
            else if (m == 3) dot_iq4_xs_q8_k_t<3>(static_cast<const BlockIq4Xs*>(w_row), x_q8, k, out);
            else dot_iq4_xs_q8_k_t<2>(static_cast<const BlockIq4Xs*>(w_row), x_q8, k, out);
            break;
        case GGML_IQ3_S:
            if (m == 4) dot_iq3_s_q8_k_t<4>(static_cast<const BlockIq3S*>(w_row), x_q8, k, out);
            else if (m == 3) dot_iq3_s_q8_k_t<3>(static_cast<const BlockIq3S*>(w_row), x_q8, k, out);
            else dot_iq3_s_q8_k_t<2>(static_cast<const BlockIq3S*>(w_row), x_q8, k, out);
            break;
        default:
            for (uint32_t t = 0; t < m; t++) out[t] = vec_dot_q(ggml_type, w_row, x_f32[t], k);
            break;
    }
}

static inline void dot4_q_q8k_m(uint32_t ggml_type, const uint8_t* base, size_t row_b,
                                const BlockQ8K* const* x_q8,
                                const float* const* x_f32,
                                uint32_t m, uint32_t k, float out[4][4]) {
    switch (ggml_type) {
        case GGML_Q4_K:
            if (m == 4) dot4_q4_k_q8_k_m<4>(base, row_b, x_q8, k, out);
            else if (m == 3) dot4_q4_k_q8_k_m<3>(base, row_b, x_q8, k, out);
            else dot4_q4_k_q8_k_m<2>(base, row_b, x_q8, k, out);
            break;
        case GGML_Q5_K:
            if (m == 4) dot4_q5_k_q8_k_m<4>(base, row_b, x_q8, k, out);
            else if (m == 3) dot4_q5_k_q8_k_m<3>(base, row_b, x_q8, k, out);
            else dot4_q5_k_q8_k_m<2>(base, row_b, x_q8, k, out);
            break;
        case GGML_IQ4_XS:
            if (m == 4) dot4_iq4_xs_q8_k_m<4>(base, row_b, x_q8, k, out);
            else if (m == 3) dot4_iq4_xs_q8_k_m<3>(base, row_b, x_q8, k, out);
            else dot4_iq4_xs_q8_k_m<2>(base, row_b, x_q8, k, out);
            break;
        case GGML_IQ3_S:
            if (m == 4) dot4_iq3_s_q8_k_m<4>(base, row_b, x_q8, k, out);
            else if (m == 3) dot4_iq3_s_q8_k_m<3>(base, row_b, x_q8, k, out);
            else dot4_iq3_s_q8_k_m<2>(base, row_b, x_q8, k, out);
            break;
        default:
            for (int r = 0; r < 4; r++) {
                for (uint32_t t = 0; t < m; t++) {
                    out[t][r] = vec_dot_q(ggml_type, base + size_t(r) * row_b, x_f32[t], k);
                }
            }
            break;
    }
}

// ---- Packed 4x4 AVX-512 VNNI Prefill Micro-Kernels (IQ3_S, IQ4_XS, Q4_K, Q5_K) ----
// Reads and dequantizes each expert weight row ONCE across ALL `cnt` tokens routed
// to that expert (eliminating redundant DRAM reads & LUT lookups during prefill!).

struct PackedQ8K {
    uint32_t cnt = 0, nb = 0;
    std::vector<uint8_t> xu8;   // [nb][cnt][256] = qs ^ 0x80 (for IQ3_S signed weights)
    std::vector<int8_t> xi8;    // [nb][cnt][256] = qs (for IQ4_XS, Q4_K, Q5_K unsigned weights)
    std::vector<float> xd;      // [nb][cnt]
    std::vector<int16_t> xbs8;  // [nb][cnt][8] = pairs of bsums per 32-elem sub-block

    void pack_u8(const BlockQ8K* x_all, const uint32_t* tok_ids, uint32_t n_cnt, uint32_t n_nb) {
        cnt = n_cnt; nb = n_nb;
        const size_t qsz = size_t(nb) * cnt * 256;
        if (xu8.size() < qsz) xu8.resize(qsz);
        if (xd.size() < size_t(nb) * cnt) xd.resize(size_t(nb) * cnt);
        for (uint32_t c = 0; c < cnt; c++) {
            const BlockQ8K* src = x_all + size_t(tok_ids ? tok_ids[c] : c) * nb;
            for (uint32_t i = 0; i < nb; i++) {
                xd[size_t(i) * cnt + c] = src[i].d;
                q8k_block_to_u8(src[i].qs, xu8.data() + (size_t(i) * cnt + c) * 256);
            }
        }
    }

    void pack_i8(const BlockQ8K* x_all, const uint32_t* tok_ids, uint32_t n_cnt, uint32_t n_nb) {
        cnt = n_cnt; nb = n_nb;
        const size_t qsz = size_t(nb) * cnt * 256;
        if (xi8.size() < qsz) xi8.resize(qsz);
        if (xd.size() < size_t(nb) * cnt) xd.resize(size_t(nb) * cnt);
        if (xbs8.size() < size_t(nb) * cnt * 8) xbs8.resize(size_t(nb) * cnt * 8);
        for (uint32_t c = 0; c < cnt; c++) {
            const BlockQ8K* src = x_all + size_t(tok_ids ? tok_ids[c] : c) * nb;
            for (uint32_t i = 0; i < nb; i++) {
                xd[size_t(i) * cnt + c] = src[i].d;
                std::memcpy(xi8.data() + (size_t(i) * cnt + c) * 256, src[i].qs, 256);
                int16_t* bs8 = xbs8.data() + (size_t(i) * cnt + c) * 8;
                const int16_t* b16 = src[i].bsums;
                for (int s = 0; s < 8; s++) bs8[s] = int16_t(b16[2 * s] + b16[2 * s + 1]);
            }
        }
    }
};

// 4-row x 4-token IQ3_S VNNI (|w| <= 15 => maddubs_epi16 exact, max 7650 << 32767, zero vpmulld!)
static inline void gemm_4x4_iq3s_vnni(const BlockIq3S* __restrict wp, size_t row_b,
                                      const PackedQ8K& px, float* __restrict out4,
                                      bool do_prefetch = false) {
    if (do_prefetch) prefetch_rows4(reinterpret_cast<const uint8_t*>(wp) + 4 * row_b, row_b);
    const uint32_t cnt = px.cnt, nb = px.nb;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones_u8 = _mm512_set1_epi8(1);
    std::memset(out4, 0, size_t(4) * cnt * sizeof(float));

    for (uint32_t i = 0; i < nb; i++) {
        alignas(64) int8_t wbuf[4][256];
        alignas(64) __m512i scv_buf[4][4];
        __m512i wb_vec[4];
        float wd[4];
        for (int r = 0; r < 4; r++) {
            const BlockIq3S& blk = *(reinterpret_cast<const BlockIq3S*>(
                reinterpret_cast<const uint8_t*>(wp) + size_t(r) * row_b) + i);
            wd[r] = fp16_to_fp32_inline(blk.d);
            const uint8_t* qs = blk.qs;
            const uint8_t* qh = blk.qh;
            const uint8_t* signs = blk.signs;
            __m512i wb_acc = zero;
            for (int ib = 0; ib < 4; ib++) {
                const uint8_t scb = blk.scales[ib];
                const int16_t s0 = int16_t(1 + 2 * (scb & 0xF));
                const int16_t s1 = int16_t(1 + 2 * (scb >> 4));
                __m512i scv = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi16(s0)), _mm256_set1_epi16(s1), 1);
                scv_buf[r][ib] = scv;
                const __m512i g64 = iq3s_load_grid64(qs, qh[0], qh[1]);
                uint64_t sm64;
                std::memcpy(&sm64, signs, 8);
                __m512i w64 = _mm512_mask_sub_epi8(g64, __mmask64(sm64), zero, g64);
                _mm512_store_si512(wbuf[r] + ib * 64, w64);
                wb_acc = _mm512_add_epi32(wb_acc, _mm512_madd_epi16(_mm512_maddubs_epi16(ones_u8, w64), scv));
                qs += 16; qh += 2; signs += 8;
            }
            wb_vec[r] = wb_acc;
        }
        alignas(16) int32_t wbias[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(wbias),
                        _mm_slli_epi32(hsum4_epi32(wb_vec[0], wb_vec[1], wb_vec[2], wb_vec[3]), 7));
        const uint8_t* x_blk = px.xu8.data() + size_t(i) * cnt * 256;
        const float* xd_blk = px.xd.data() + size_t(i) * cnt;
        const __m128i vb0 = _mm_set1_epi32(wbias[0]), vb1 = _mm_set1_epi32(wbias[1]);
        const __m128i vb2 = _mm_set1_epi32(wbias[2]), vb3 = _mm_set1_epi32(wbias[3]);
        const __m128 vw0 = _mm_set1_ps(wd[0]), vw1 = _mm_set1_ps(wd[1]);
        const __m128 vw2 = _mm_set1_ps(wd[2]), vw3 = _mm_set1_ps(wd[3]);

        uint32_t c = 0;
        for (; c + 4 <= cnt; c += 4) {
            const uint8_t* x0 = x_blk + size_t(c + 0) * 256;
            const uint8_t* x1 = x_blk + size_t(c + 1) * 256;
            const uint8_t* x2 = x_blk + size_t(c + 2) * 256;
            const uint8_t* x3 = x_blk + size_t(c + 3) * 256;
            __m512i a00 = zero, a01 = zero, a02 = zero, a03 = zero;
            __m512i a10 = zero, a11 = zero, a12 = zero, a13 = zero;
            __m512i a20 = zero, a21 = zero, a22 = zero, a23 = zero;
            __m512i a30 = zero, a31 = zero, a32 = zero, a33 = zero;
            for (int ib = 0; ib < 4; ib++) {
                __m512i vx0 = _mm512_loadu_si512(x0 + ib * 64);
                __m512i vx1 = _mm512_loadu_si512(x1 + ib * 64);
                __m512i vx2 = _mm512_loadu_si512(x2 + ib * 64);
                __m512i vx3 = _mm512_loadu_si512(x3 + ib * 64);

                __m512i vw = _mm512_load_si512(wbuf[0] + ib * 64); __m512i sc = scv_buf[0][ib];
                a00 = _mm512_add_epi32(a00, _mm512_madd_epi16(_mm512_maddubs_epi16(vx0, vw), sc));
                a01 = _mm512_add_epi32(a01, _mm512_madd_epi16(_mm512_maddubs_epi16(vx1, vw), sc));
                a02 = _mm512_add_epi32(a02, _mm512_madd_epi16(_mm512_maddubs_epi16(vx2, vw), sc));
                a03 = _mm512_add_epi32(a03, _mm512_madd_epi16(_mm512_maddubs_epi16(vx3, vw), sc));

                vw = _mm512_load_si512(wbuf[1] + ib * 64); sc = scv_buf[1][ib];
                a10 = _mm512_add_epi32(a10, _mm512_madd_epi16(_mm512_maddubs_epi16(vx0, vw), sc));
                a11 = _mm512_add_epi32(a11, _mm512_madd_epi16(_mm512_maddubs_epi16(vx1, vw), sc));
                a12 = _mm512_add_epi32(a12, _mm512_madd_epi16(_mm512_maddubs_epi16(vx2, vw), sc));
                a13 = _mm512_add_epi32(a13, _mm512_madd_epi16(_mm512_maddubs_epi16(vx3, vw), sc));

                vw = _mm512_load_si512(wbuf[2] + ib * 64); sc = scv_buf[2][ib];
                a20 = _mm512_add_epi32(a20, _mm512_madd_epi16(_mm512_maddubs_epi16(vx0, vw), sc));
                a21 = _mm512_add_epi32(a21, _mm512_madd_epi16(_mm512_maddubs_epi16(vx1, vw), sc));
                a22 = _mm512_add_epi32(a22, _mm512_madd_epi16(_mm512_maddubs_epi16(vx2, vw), sc));
                a23 = _mm512_add_epi32(a23, _mm512_madd_epi16(_mm512_maddubs_epi16(vx3, vw), sc));

                vw = _mm512_load_si512(wbuf[3] + ib * 64); sc = scv_buf[3][ib];
                a30 = _mm512_add_epi32(a30, _mm512_madd_epi16(_mm512_maddubs_epi16(vx0, vw), sc));
                a31 = _mm512_add_epi32(a31, _mm512_madd_epi16(_mm512_maddubs_epi16(vx1, vw), sc));
                a32 = _mm512_add_epi32(a32, _mm512_madd_epi16(_mm512_maddubs_epi16(vx2, vw), sc));
                a33 = _mm512_add_epi32(a33, _mm512_madd_epi16(_mm512_maddubs_epi16(vx3, vw), sc));
            }
            __m128 vd = _mm_loadu_ps(xd_blk + c);
            __m128 s0 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4_epi32(a00, a01, a02, a03), vb0));
            __m128 s1 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4_epi32(a10, a11, a12, a13), vb1));
            __m128 s2 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4_epi32(a20, a21, a22, a23), vb2));
            __m128 s3 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4_epi32(a30, a31, a32, a33), vb3));
            _mm_storeu_ps(out4 + 0 * cnt + c, _mm_fmadd_ps(_mm_mul_ps(vw0, vd), s0, _mm_loadu_ps(out4 + 0 * cnt + c)));
            _mm_storeu_ps(out4 + 1 * cnt + c, _mm_fmadd_ps(_mm_mul_ps(vw1, vd), s1, _mm_loadu_ps(out4 + 1 * cnt + c)));
            _mm_storeu_ps(out4 + 2 * cnt + c, _mm_fmadd_ps(_mm_mul_ps(vw2, vd), s2, _mm_loadu_ps(out4 + 2 * cnt + c)));
            _mm_storeu_ps(out4 + 3 * cnt + c, _mm_fmadd_ps(_mm_mul_ps(vw3, vd), s3, _mm_loadu_ps(out4 + 3 * cnt + c)));
        }
        for (; c < cnt; c++) {
            const uint8_t* x0 = x_blk + size_t(c) * 256;
            const float d0 = xd_blk[c];
            __m512i r0 = zero, r1 = zero, r2 = zero, r3 = zero;
            for (int ib = 0; ib < 4; ib++) {
                __m512i vx0 = _mm512_loadu_si512(x0 + ib * 64);
                r0 = _mm512_add_epi32(r0, _mm512_madd_epi16(_mm512_maddubs_epi16(vx0, _mm512_load_si512(wbuf[0] + ib * 64)), scv_buf[0][ib]));
                r1 = _mm512_add_epi32(r1, _mm512_madd_epi16(_mm512_maddubs_epi16(vx0, _mm512_load_si512(wbuf[1] + ib * 64)), scv_buf[1][ib]));
                r2 = _mm512_add_epi32(r2, _mm512_madd_epi16(_mm512_maddubs_epi16(vx0, _mm512_load_si512(wbuf[2] + ib * 64)), scv_buf[2][ib]));
                r3 = _mm512_add_epi32(r3, _mm512_madd_epi16(_mm512_maddubs_epi16(vx0, _mm512_load_si512(wbuf[3] + ib * 64)), scv_buf[3][ib]));
            }
            alignas(16) int32_t sums[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(sums), hsum4_epi32(r0, r1, r2, r3));
            for (int r = 0; r < 4; r++) out4[r * cnt + c] += wd[r] * d0 * float(sums[r] - wbias[r]);
        }
    }
}

// 4-row x 4-token IQ4_XS VNNI (unsigned weight x signed xi8 via vpdpbusd + mullo_epi32!)
static inline void gemm_4x4_iq4xs_vnni(const BlockIq4Xs* __restrict wp, size_t row_b,
                                       const PackedQ8K& px, float* __restrict out4,
                                       bool do_prefetch = false) {
    if (do_prefetch) prefetch_rows4(reinterpret_cast<const uint8_t*>(wp) + 4 * row_b, row_b);
    const uint32_t cnt = px.cnt, nb = px.nb;
    const __m256i lutU = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlUnsigned)));
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    std::memset(out4, 0, size_t(4) * cnt * sizeof(float));

    for (uint32_t i = 0; i < nb; i++) {
        alignas(64) uint8_t wbuf[4][256];
        alignas(64) __m512i scv_buf[4][4];
        alignas(16) int16_t sc16[4][8];
        float wd[4];
        for (int r = 0; r < 4; r++) {
            const BlockIq4Xs& blk = *(reinterpret_cast<const BlockIq4Xs*>(
                reinterpret_cast<const uint8_t*>(wp) + size_t(r) * row_b) + i);
            wd[r] = fp16_to_fp32_inline(blk.d);
            const uint8_t* qs = blk.qs;
            const uint16_t sh = blk.scales_h;
            for (int g = 0; g < 4; g++) {
                const int ib = g * 2;
                const uint8_t sl = blk.scales_l[g];
                const int32_t ls0 = int32_t((sl & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
                const int32_t ls1 = int32_t((sl >> 4)  | (((sh >> (2 * ib + 2)) & 3) << 4)) - 32;
                sc16[r][ib + 0] = int16_t(ls0);
                sc16[r][ib + 1] = int16_t(ls1);
                scv_buf[r][g] = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi32(ls0)), _mm256_set1_epi32(ls1), 1);
                __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + g * 32));
                __m256i lo = _mm256_shuffle_epi8(lutU, _mm256_and_si256(qb, mask_lo));
                __m256i hi = _mm256_shuffle_epi8(lutU, _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo));
                __m256i w0 = _mm256_permute2x128_si256(lo, hi, 0x20);
                __m256i w1 = _mm256_permute2x128_si256(lo, hi, 0x31);
                _mm512_store_si512(wbuf[r] + g * 64, _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1));
            }
        }
        const int8_t* x_blk = px.xi8.data() + size_t(i) * cnt * 256;
        const float* xd_blk = px.xd.data() + size_t(i) * cnt;
        const int16_t* xbs_blk = px.xbs8.data() + size_t(i) * cnt * 8;
        const __m128i vsc0 = _mm_load_si128(reinterpret_cast<const __m128i*>(sc16[0]));
        const __m128i vsc1 = _mm_load_si128(reinterpret_cast<const __m128i*>(sc16[1]));
        const __m128i vsc2 = _mm_load_si128(reinterpret_cast<const __m128i*>(sc16[2]));
        const __m128i vsc3 = _mm_load_si128(reinterpret_cast<const __m128i*>(sc16[3]));
        const __m128 vw0 = _mm_set1_ps(wd[0]), vw1 = _mm_set1_ps(wd[1]);
        const __m128 vw2 = _mm_set1_ps(wd[2]), vw3 = _mm_set1_ps(wd[3]);

        auto dot_bias4 = [](__m128i vsc, __m128i b0, __m128i b1, __m128i b2, __m128i b3) -> __m128i {
            __m128i p0 = _mm_madd_epi16(vsc, b0);
            __m128i p1 = _mm_madd_epi16(vsc, b1);
            __m128i p2 = _mm_madd_epi16(vsc, b2);
            __m128i p3 = _mm_madd_epi16(vsc, b3);
            __m128i s = _mm_hadd_epi32(_mm_hadd_epi32(p0, p1), _mm_hadd_epi32(p2, p3));
            return _mm_slli_epi32(s, 7);
        };

        uint32_t c = 0;
        for (; c + 4 <= cnt; c += 4) {
            const int8_t* x0 = x_blk + size_t(c + 0) * 256;
            const int8_t* x1 = x_blk + size_t(c + 1) * 256;
            const int8_t* x2 = x_blk + size_t(c + 2) * 256;
            const int8_t* x3 = x_blk + size_t(c + 3) * 256;
            __m512i a00 = zero, a01 = zero, a02 = zero, a03 = zero;
            __m512i a10 = zero, a11 = zero, a12 = zero, a13 = zero;
            __m512i a20 = zero, a21 = zero, a22 = zero, a23 = zero;
            __m512i a30 = zero, a31 = zero, a32 = zero, a33 = zero;
            for (int g = 0; g < 4; g++) {
                __m512i vx0 = _mm512_loadu_si512(x0 + g * 64);
                __m512i vx1 = _mm512_loadu_si512(x1 + g * 64);
                __m512i vx2 = _mm512_loadu_si512(x2 + g * 64);
                __m512i vx3 = _mm512_loadu_si512(x3 + g * 64);

                __m512i vw = _mm512_load_si512(wbuf[0] + g * 64); __m512i sc = scv_buf[0][g];
                a00 = _mm512_add_epi32(a00, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx0), sc));
                a01 = _mm512_add_epi32(a01, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx1), sc));
                a02 = _mm512_add_epi32(a02, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx2), sc));
                a03 = _mm512_add_epi32(a03, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx3), sc));

                vw = _mm512_load_si512(wbuf[1] + g * 64); sc = scv_buf[1][g];
                a10 = _mm512_add_epi32(a10, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx0), sc));
                a11 = _mm512_add_epi32(a11, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx1), sc));
                a12 = _mm512_add_epi32(a12, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx2), sc));
                a13 = _mm512_add_epi32(a13, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx3), sc));

                vw = _mm512_load_si512(wbuf[2] + g * 64); sc = scv_buf[2][g];
                a20 = _mm512_add_epi32(a20, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx0), sc));
                a21 = _mm512_add_epi32(a21, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx1), sc));
                a22 = _mm512_add_epi32(a22, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx2), sc));
                a23 = _mm512_add_epi32(a23, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx3), sc));

                vw = _mm512_load_si512(wbuf[3] + g * 64); sc = scv_buf[3][g];
                a30 = _mm512_add_epi32(a30, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx0), sc));
                a31 = _mm512_add_epi32(a31, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx1), sc));
                a32 = _mm512_add_epi32(a32, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx2), sc));
                a33 = _mm512_add_epi32(a33, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, vw, vx3), sc));
            }
            __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xbs_blk + (c + 0) * 8));
            __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xbs_blk + (c + 1) * 8));
            __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xbs_blk + (c + 2) * 8));
            __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xbs_blk + (c + 3) * 8));
            __m128 vd = _mm_loadu_ps(xd_blk + c);
            __m128 s0 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4_epi32(a00, a01, a02, a03), dot_bias4(vsc0, b0, b1, b2, b3)));
            __m128 s1 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4_epi32(a10, a11, a12, a13), dot_bias4(vsc1, b0, b1, b2, b3)));
            __m128 s2 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4_epi32(a20, a21, a22, a23), dot_bias4(vsc2, b0, b1, b2, b3)));
            __m128 s3 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4_epi32(a30, a31, a32, a33), dot_bias4(vsc3, b0, b1, b2, b3)));
            _mm_storeu_ps(out4 + 0 * cnt + c, _mm_fmadd_ps(_mm_mul_ps(vw0, vd), s0, _mm_loadu_ps(out4 + 0 * cnt + c)));
            _mm_storeu_ps(out4 + 1 * cnt + c, _mm_fmadd_ps(_mm_mul_ps(vw1, vd), s1, _mm_loadu_ps(out4 + 1 * cnt + c)));
            _mm_storeu_ps(out4 + 2 * cnt + c, _mm_fmadd_ps(_mm_mul_ps(vw2, vd), s2, _mm_loadu_ps(out4 + 2 * cnt + c)));
            _mm_storeu_ps(out4 + 3 * cnt + c, _mm_fmadd_ps(_mm_mul_ps(vw3, vd), s3, _mm_loadu_ps(out4 + 3 * cnt + c)));
        }
        for (; c < cnt; c++) {
            const int8_t* x0 = x_blk + size_t(c) * 256;
            const float d0 = xd_blk[c];
            __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xbs_blk + c * 8));
            __m512i r0 = zero, r1 = zero, r2 = zero, r3 = zero;
            for (int g = 0; g < 4; g++) {
                __m512i vx0 = _mm512_loadu_si512(x0 + g * 64);
                r0 = _mm512_add_epi32(r0, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, _mm512_load_si512(wbuf[0] + g * 64), vx0), scv_buf[0][g]));
                r1 = _mm512_add_epi32(r1, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, _mm512_load_si512(wbuf[1] + g * 64), vx0), scv_buf[1][g]));
                r2 = _mm512_add_epi32(r2, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, _mm512_load_si512(wbuf[2] + g * 64), vx0), scv_buf[2][g]));
                r3 = _mm512_add_epi32(r3, _mm512_mullo_epi32(dpbusd_epi32_compat(zero, _mm512_load_si512(wbuf[3] + g * 64), vx0), scv_buf[3][g]));
            }
            alignas(16) int32_t sums[4], bval[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(sums), hsum4_epi32(r0, r1, r2, r3));
            __m128i bs = _mm_slli_epi32(_mm_hadd_epi32(
                _mm_hadd_epi32(_mm_madd_epi16(vsc0, b0), _mm_madd_epi16(vsc1, b0)),
                _mm_hadd_epi32(_mm_madd_epi16(vsc2, b0), _mm_madd_epi16(vsc3, b0))), 7);
            _mm_store_si128(reinterpret_cast<__m128i*>(bval), bs);
            for (int r = 0; r < 4; r++) out4[r * cnt + c] += wd[r] * d0 * float(sums[r] - bval[r]);
        }
    }
}

// 4-row x 4-token Q4_K VNNI (w in [0..15] => maddubs_epi16 exact, max 3810 << 32767, zero vpmulld!)
static inline void gemm_4x4_q4k_vnni(const BlockQ4_K* __restrict wp, size_t row_b,
                                     const PackedQ8K& px, float* __restrict out4,
                                     bool do_prefetch = false) {
    if (do_prefetch) prefetch_rows4(reinterpret_cast<const uint8_t*>(wp) + 4 * row_b, row_b);
    const uint32_t cnt = px.cnt, nb = px.nb;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    std::memset(out4, 0, size_t(4) * cnt * sizeof(float));

    for (uint32_t i = 0; i < nb; i++) {
        alignas(64) uint8_t wbuf[4][256];
        alignas(64) __m512i scv_buf[4][4];
        alignas(16) int16_t mn16[4][8];
        float wd[4], wdmin[4];
        for (int r = 0; r < 4; r++) {
            const BlockQ4_K& blk = *(reinterpret_cast<const BlockQ4_K*>(
                reinterpret_cast<const uint8_t*>(wp) + size_t(r) * row_b) + i);
            wd[r] = fp16_to_fp32_inline(blk.d);
            wdmin[r] = fp16_to_fp32_inline(blk.dmin);
            const uint8_t* qs = blk.qs;
            uint8_t sc[8], mn[8];
            unpack_q4k_sm(blk.scales, sc, mn);
            for (int g = 0; g < 4; g++) {
                mn16[r][g * 2 + 0] = int16_t(mn[g * 2 + 0]);
                mn16[r][g * 2 + 1] = int16_t(mn[g * 2 + 1]);
                scv_buf[r][g] = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi16(int16_t(sc[g * 2 + 0]))),
                    _mm256_set1_epi16(int16_t(sc[g * 2 + 1])), 1);
                __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + g * 32));
                __m256i ql = _mm256_and_si256(qb, mask_lo);
                __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo);
                _mm512_store_si512(wbuf[r] + g * 64, _mm512_inserti64x4(_mm512_castsi256_si512(ql), qh, 1));
            }
        }
        const int8_t* x_blk = px.xi8.data() + size_t(i) * cnt * 256;
        const float* xd_blk = px.xd.data() + size_t(i) * cnt;
        const int16_t* xbs_blk = px.xbs8.data() + size_t(i) * cnt * 8;
        const __m128i vmn0 = _mm_load_si128(reinterpret_cast<const __m128i*>(mn16[0]));
        const __m128i vmn1 = _mm_load_si128(reinterpret_cast<const __m128i*>(mn16[1]));
        const __m128i vmn2 = _mm_load_si128(reinterpret_cast<const __m128i*>(mn16[2]));
        const __m128i vmn3 = _mm_load_si128(reinterpret_cast<const __m128i*>(mn16[3]));
        const __m128 vw0 = _mm_set1_ps(wd[0]), vw1 = _mm_set1_ps(wd[1]);
        const __m128 vw2 = _mm_set1_ps(wd[2]), vw3 = _mm_set1_ps(wd[3]);
        const __m128 vm0 = _mm_set1_ps(wdmin[0]), vm1 = _mm_set1_ps(wdmin[1]);
        const __m128 vm2 = _mm_set1_ps(wdmin[2]), vm3 = _mm_set1_ps(wdmin[3]);

        auto dot_min4 = [](__m128i vmn, __m128i b0, __m128i b1, __m128i b2, __m128i b3) -> __m128 {
            __m128i p0 = _mm_madd_epi16(vmn, b0);
            __m128i p1 = _mm_madd_epi16(vmn, b1);
            __m128i p2 = _mm_madd_epi16(vmn, b2);
            __m128i p3 = _mm_madd_epi16(vmn, b3);
            return _mm_cvtepi32_ps(_mm_hadd_epi32(_mm_hadd_epi32(p0, p1), _mm_hadd_epi32(p2, p3)));
        };

        uint32_t c = 0;
        for (; c + 4 <= cnt; c += 4) {
            const int8_t* x0 = x_blk + size_t(c + 0) * 256;
            const int8_t* x1 = x_blk + size_t(c + 1) * 256;
            const int8_t* x2 = x_blk + size_t(c + 2) * 256;
            const int8_t* x3 = x_blk + size_t(c + 3) * 256;
            __m512i a00 = zero, a01 = zero, a02 = zero, a03 = zero;
            __m512i a10 = zero, a11 = zero, a12 = zero, a13 = zero;
            __m512i a20 = zero, a21 = zero, a22 = zero, a23 = zero;
            __m512i a30 = zero, a31 = zero, a32 = zero, a33 = zero;
            for (int g = 0; g < 4; g++) {
                __m512i vx0 = _mm512_loadu_si512(x0 + g * 64);
                __m512i vx1 = _mm512_loadu_si512(x1 + g * 64);
                __m512i vx2 = _mm512_loadu_si512(x2 + g * 64);
                __m512i vx3 = _mm512_loadu_si512(x3 + g * 64);

                __m512i vw = _mm512_load_si512(wbuf[0] + g * 64); __m512i sc = scv_buf[0][g];
                a00 = _mm512_add_epi32(a00, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx0), sc));
                a01 = _mm512_add_epi32(a01, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx1), sc));
                a02 = _mm512_add_epi32(a02, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx2), sc));
                a03 = _mm512_add_epi32(a03, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx3), sc));

                vw = _mm512_load_si512(wbuf[1] + g * 64); sc = scv_buf[1][g];
                a10 = _mm512_add_epi32(a10, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx0), sc));
                a11 = _mm512_add_epi32(a11, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx1), sc));
                a12 = _mm512_add_epi32(a12, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx2), sc));
                a13 = _mm512_add_epi32(a13, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx3), sc));

                vw = _mm512_load_si512(wbuf[2] + g * 64); sc = scv_buf[2][g];
                a20 = _mm512_add_epi32(a20, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx0), sc));
                a21 = _mm512_add_epi32(a21, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx1), sc));
                a22 = _mm512_add_epi32(a22, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx2), sc));
                a23 = _mm512_add_epi32(a23, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx3), sc));

                vw = _mm512_load_si512(wbuf[3] + g * 64); sc = scv_buf[3][g];
                a30 = _mm512_add_epi32(a30, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx0), sc));
                a31 = _mm512_add_epi32(a31, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx1), sc));
                a32 = _mm512_add_epi32(a32, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx2), sc));
                a33 = _mm512_add_epi32(a33, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx3), sc));
            }
            __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xbs_blk + (c + 0) * 8));
            __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xbs_blk + (c + 1) * 8));
            __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xbs_blk + (c + 2) * 8));
            __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xbs_blk + (c + 3) * 8));
            __m128 vd = _mm_loadu_ps(xd_blk + c);
            __m128 o0 = _mm_fmadd_ps(_mm_mul_ps(vw0, vd), _mm_cvtepi32_ps(hsum4_epi32(a00, a01, a02, a03)), _mm_loadu_ps(out4 + 0 * cnt + c));
            __m128 o1 = _mm_fmadd_ps(_mm_mul_ps(vw1, vd), _mm_cvtepi32_ps(hsum4_epi32(a10, a11, a12, a13)), _mm_loadu_ps(out4 + 1 * cnt + c));
            __m128 o2 = _mm_fmadd_ps(_mm_mul_ps(vw2, vd), _mm_cvtepi32_ps(hsum4_epi32(a20, a21, a22, a23)), _mm_loadu_ps(out4 + 2 * cnt + c));
            __m128 o3 = _mm_fmadd_ps(_mm_mul_ps(vw3, vd), _mm_cvtepi32_ps(hsum4_epi32(a30, a31, a32, a33)), _mm_loadu_ps(out4 + 3 * cnt + c));
            _mm_storeu_ps(out4 + 0 * cnt + c, _mm_fnmadd_ps(_mm_mul_ps(vm0, vd), dot_min4(vmn0, b0, b1, b2, b3), o0));
            _mm_storeu_ps(out4 + 1 * cnt + c, _mm_fnmadd_ps(_mm_mul_ps(vm1, vd), dot_min4(vmn1, b0, b1, b2, b3), o1));
            _mm_storeu_ps(out4 + 2 * cnt + c, _mm_fnmadd_ps(_mm_mul_ps(vm2, vd), dot_min4(vmn2, b0, b1, b2, b3), o2));
            _mm_storeu_ps(out4 + 3 * cnt + c, _mm_fnmadd_ps(_mm_mul_ps(vm3, vd), dot_min4(vmn3, b0, b1, b2, b3), o3));
        }
        for (; c < cnt; c++) {
            const int8_t* x0 = x_blk + size_t(c) * 256;
            const float d0 = xd_blk[c];
            __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xbs_blk + c * 8));
            __m512i r0 = zero, r1 = zero, r2 = zero, r3 = zero;
            for (int g = 0; g < 4; g++) {
                __m512i vx0 = _mm512_loadu_si512(x0 + g * 64);
                r0 = _mm512_add_epi32(r0, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(wbuf[0] + g * 64), vx0), scv_buf[0][g]));
                r1 = _mm512_add_epi32(r1, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(wbuf[1] + g * 64), vx0), scv_buf[1][g]));
                r2 = _mm512_add_epi32(r2, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(wbuf[2] + g * 64), vx0), scv_buf[2][g]));
                r3 = _mm512_add_epi32(r3, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(wbuf[3] + g * 64), vx0), scv_buf[3][g]));
            }
            alignas(16) int32_t sums[4], mval[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(sums), hsum4_epi32(r0, r1, r2, r3));
            __m128i ms = _mm_hadd_epi32(
                _mm_hadd_epi32(_mm_madd_epi16(vmn0, b0), _mm_madd_epi16(vmn1, b0)),
                _mm_hadd_epi32(_mm_madd_epi16(vmn2, b0), _mm_madd_epi16(vmn3, b0)));
            _mm_store_si128(reinterpret_cast<__m128i*>(mval), ms);
            for (int r = 0; r < 4; r++) {
                out4[r * cnt + c] += wd[r] * d0 * float(sums[r]) - wdmin[r] * d0 * float(mval[r]);
            }
        }
    }
}

// 4-row x 4-token Q5_K VNNI (w in [0..31] => maddubs_epi16 exact, max 7874 << 32767, zero vpmulld!)
static inline void gemm_4x4_q5k_vnni(const BlockQ5_K* __restrict wp, size_t row_b,
                                     const PackedQ8K& px, float* __restrict out4,
                                     bool do_prefetch = false) {
    if (do_prefetch) prefetch_rows4(reinterpret_cast<const uint8_t*>(wp) + 4 * row_b, row_b);
    const uint32_t cnt = px.cnt, nb = px.nb;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i bit16 = _mm256_set1_epi8(0x10);
    const __m512i zero = _mm512_setzero_si512();
    std::memset(out4, 0, size_t(4) * cnt * sizeof(float));

    for (uint32_t i = 0; i < nb; i++) {
        alignas(64) uint8_t wbuf[4][256];
        alignas(64) __m512i scv_buf[4][4];
        alignas(16) int16_t mn16[4][8];
        float wd[4], wdmin[4];
        for (int r = 0; r < 4; r++) {
            const BlockQ5_K& blk = *(reinterpret_cast<const BlockQ5_K*>(
                reinterpret_cast<const uint8_t*>(wp) + size_t(r) * row_b) + i);
            wd[r] = fp16_to_fp32_inline(blk.d);
            wdmin[r] = fp16_to_fp32_inline(blk.dmin);
            const uint8_t* qs = blk.qs;
            const __m256i qhb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));
            uint8_t sc[8], mn[8];
            unpack_q4k_sm(blk.scales, sc, mn);
            for (int g = 0; g < 4; g++) {
                mn16[r][g * 2 + 0] = int16_t(mn[g * 2 + 0]);
                mn16[r][g * 2 + 1] = int16_t(mn[g * 2 + 1]);
                scv_buf[r][g] = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi16(int16_t(sc[g * 2 + 0]))),
                    _mm256_set1_epi16(int16_t(sc[g * 2 + 1])), 1);
            }
            _mm512_store_si512(wbuf[r] +   0, unpack_q5k_w64<0>(qs +  0, qhb, mask_lo, bit16));
            _mm512_store_si512(wbuf[r] +  64, unpack_q5k_w64<1>(qs + 32, qhb, mask_lo, bit16));
            _mm512_store_si512(wbuf[r] + 128, unpack_q5k_w64<2>(qs + 64, qhb, mask_lo, bit16));
            _mm512_store_si512(wbuf[r] + 192, unpack_q5k_w64<3>(qs + 96, qhb, mask_lo, bit16));
        }
        const int8_t* x_blk = px.xi8.data() + size_t(i) * cnt * 256;
        const float* xd_blk = px.xd.data() + size_t(i) * cnt;
        const int16_t* xbs_blk = px.xbs8.data() + size_t(i) * cnt * 8;
        const __m128i vmn0 = _mm_load_si128(reinterpret_cast<const __m128i*>(mn16[0]));
        const __m128i vmn1 = _mm_load_si128(reinterpret_cast<const __m128i*>(mn16[1]));
        const __m128i vmn2 = _mm_load_si128(reinterpret_cast<const __m128i*>(mn16[2]));
        const __m128i vmn3 = _mm_load_si128(reinterpret_cast<const __m128i*>(mn16[3]));
        const __m128 vw0 = _mm_set1_ps(wd[0]), vw1 = _mm_set1_ps(wd[1]);
        const __m128 vw2 = _mm_set1_ps(wd[2]), vw3 = _mm_set1_ps(wd[3]);
        const __m128 vm0 = _mm_set1_ps(wdmin[0]), vm1 = _mm_set1_ps(wdmin[1]);
        const __m128 vm2 = _mm_set1_ps(wdmin[2]), vm3 = _mm_set1_ps(wdmin[3]);

        auto dot_min4 = [](__m128i vmn, __m128i b0, __m128i b1, __m128i b2, __m128i b3) -> __m128 {
            __m128i p0 = _mm_madd_epi16(vmn, b0);
            __m128i p1 = _mm_madd_epi16(vmn, b1);
            __m128i p2 = _mm_madd_epi16(vmn, b2);
            __m128i p3 = _mm_madd_epi16(vmn, b3);
            return _mm_cvtepi32_ps(_mm_hadd_epi32(_mm_hadd_epi32(p0, p1), _mm_hadd_epi32(p2, p3)));
        };

        uint32_t c = 0;
        for (; c + 4 <= cnt; c += 4) {
            const int8_t* x0 = x_blk + size_t(c + 0) * 256;
            const int8_t* x1 = x_blk + size_t(c + 1) * 256;
            const int8_t* x2 = x_blk + size_t(c + 2) * 256;
            const int8_t* x3 = x_blk + size_t(c + 3) * 256;
            __m512i a00 = zero, a01 = zero, a02 = zero, a03 = zero;
            __m512i a10 = zero, a11 = zero, a12 = zero, a13 = zero;
            __m512i a20 = zero, a21 = zero, a22 = zero, a23 = zero;
            __m512i a30 = zero, a31 = zero, a32 = zero, a33 = zero;
            for (int g = 0; g < 4; g++) {
                __m512i vx0 = _mm512_loadu_si512(x0 + g * 64);
                __m512i vx1 = _mm512_loadu_si512(x1 + g * 64);
                __m512i vx2 = _mm512_loadu_si512(x2 + g * 64);
                __m512i vx3 = _mm512_loadu_si512(x3 + g * 64);

                __m512i vw = _mm512_load_si512(wbuf[0] + g * 64); __m512i sc = scv_buf[0][g];
                a00 = _mm512_add_epi32(a00, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx0), sc));
                a01 = _mm512_add_epi32(a01, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx1), sc));
                a02 = _mm512_add_epi32(a02, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx2), sc));
                a03 = _mm512_add_epi32(a03, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx3), sc));

                vw = _mm512_load_si512(wbuf[1] + g * 64); sc = scv_buf[1][g];
                a10 = _mm512_add_epi32(a10, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx0), sc));
                a11 = _mm512_add_epi32(a11, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx1), sc));
                a12 = _mm512_add_epi32(a12, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx2), sc));
                a13 = _mm512_add_epi32(a13, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx3), sc));

                vw = _mm512_load_si512(wbuf[2] + g * 64); sc = scv_buf[2][g];
                a20 = _mm512_add_epi32(a20, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx0), sc));
                a21 = _mm512_add_epi32(a21, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx1), sc));
                a22 = _mm512_add_epi32(a22, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx2), sc));
                a23 = _mm512_add_epi32(a23, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx3), sc));

                vw = _mm512_load_si512(wbuf[3] + g * 64); sc = scv_buf[3][g];
                a30 = _mm512_add_epi32(a30, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx0), sc));
                a31 = _mm512_add_epi32(a31, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx1), sc));
                a32 = _mm512_add_epi32(a32, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx2), sc));
                a33 = _mm512_add_epi32(a33, _mm512_madd_epi16(_mm512_maddubs_epi16(vw, vx3), sc));
            }
            __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xbs_blk + (c + 0) * 8));
            __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xbs_blk + (c + 1) * 8));
            __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xbs_blk + (c + 2) * 8));
            __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xbs_blk + (c + 3) * 8));
            __m128 vd = _mm_loadu_ps(xd_blk + c);
            __m128 o0 = _mm_fmadd_ps(_mm_mul_ps(vw0, vd), _mm_cvtepi32_ps(hsum4_epi32(a00, a01, a02, a03)), _mm_loadu_ps(out4 + 0 * cnt + c));
            __m128 o1 = _mm_fmadd_ps(_mm_mul_ps(vw1, vd), _mm_cvtepi32_ps(hsum4_epi32(a10, a11, a12, a13)), _mm_loadu_ps(out4 + 1 * cnt + c));
            __m128 o2 = _mm_fmadd_ps(_mm_mul_ps(vw2, vd), _mm_cvtepi32_ps(hsum4_epi32(a20, a21, a22, a23)), _mm_loadu_ps(out4 + 2 * cnt + c));
            __m128 o3 = _mm_fmadd_ps(_mm_mul_ps(vw3, vd), _mm_cvtepi32_ps(hsum4_epi32(a30, a31, a32, a33)), _mm_loadu_ps(out4 + 3 * cnt + c));
            _mm_storeu_ps(out4 + 0 * cnt + c, _mm_fnmadd_ps(_mm_mul_ps(vm0, vd), dot_min4(vmn0, b0, b1, b2, b3), o0));
            _mm_storeu_ps(out4 + 1 * cnt + c, _mm_fnmadd_ps(_mm_mul_ps(vm1, vd), dot_min4(vmn1, b0, b1, b2, b3), o1));
            _mm_storeu_ps(out4 + 2 * cnt + c, _mm_fnmadd_ps(_mm_mul_ps(vm2, vd), dot_min4(vmn2, b0, b1, b2, b3), o2));
            _mm_storeu_ps(out4 + 3 * cnt + c, _mm_fnmadd_ps(_mm_mul_ps(vm3, vd), dot_min4(vmn3, b0, b1, b2, b3), o3));
        }
        for (; c < cnt; c++) {
            const int8_t* x0 = x_blk + size_t(c) * 256;
            const float d0 = xd_blk[c];
            __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xbs_blk + c * 8));
            __m512i r0 = zero, r1 = zero, r2 = zero, r3 = zero;
            for (int g = 0; g < 4; g++) {
                __m512i vx0 = _mm512_loadu_si512(x0 + g * 64);
                r0 = _mm512_add_epi32(r0, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(wbuf[0] + g * 64), vx0), scv_buf[0][g]));
                r1 = _mm512_add_epi32(r1, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(wbuf[1] + g * 64), vx0), scv_buf[1][g]));
                r2 = _mm512_add_epi32(r2, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(wbuf[2] + g * 64), vx0), scv_buf[2][g]));
                r3 = _mm512_add_epi32(r3, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(wbuf[3] + g * 64), vx0), scv_buf[3][g]));
            }
            alignas(16) int32_t sums[4], mval[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(sums), hsum4_epi32(r0, r1, r2, r3));
            __m128i ms = _mm_hadd_epi32(
                _mm_hadd_epi32(_mm_madd_epi16(vmn0, b0), _mm_madd_epi16(vmn1, b0)),
                _mm_hadd_epi32(_mm_madd_epi16(vmn2, b0), _mm_madd_epi16(vmn3, b0)));
            _mm_store_si128(reinterpret_cast<__m128i*>(mval), ms);
            for (int r = 0; r < 4; r++) {
                out4[r * cnt + c] += wd[r] * d0 * float(sums[r]) - wdmin[r] * d0 * float(mval[r]);
            }
        }
    }
}

static inline bool supports_vnni_4x4(uint32_t t) {
    return t == GGML_IQ3_S || t == GGML_IQ4_XS || t == GGML_Q4_K || t == GGML_Q5_K;
}

#endif


void moe_cpu_experts_batch(
    const CpuMoeTask* tasks, uint32_t n_tasks, uint32_t B,
    const void* gate_exps, uint32_t gate_type,
    const void* up_exps, uint32_t up_type,
    const void* down_exps, uint32_t down_type,
    const float* X, float* Y_out, uint32_t hidden, uint32_t ff,
    ThreadPool* pool) {
    if (n_tasks == 0 || B == 0) {
        if (B > 0 && hidden > 0) std::memset(Y_out, 0, size_t(B) * hidden * sizeof(float));
        return;
    }

    const size_t g_row = row_nbytes(gate_type, hidden);
    const size_t u_row = row_nbytes(up_type, hidden);
    const size_t d_row = row_nbytes(down_type, ff);
    const size_t g_exp = g_row * ff;
    const size_t u_exp = u_row * ff;
    const size_t d_exp = d_row * hidden;
    const auto* g_base = static_cast<const uint8_t*>(gate_exps);
    const auto* u_base = static_cast<const uint8_t*>(up_exps);
    const auto* d_base = static_cast<const uint8_t*>(down_exps);

#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (((hidden & 255u) == 0) && ((ff & 255u) == 0) && hidden > 0 && ff > 0) {
        // 1. Bucket tasks by expert_id into CSR
        uint32_t counts[256] = {};
        for (uint32_t i = 0; i < n_tasks; i++) {
            F8_CHECK(tasks[i].expert_id < 256u, "moe_cpu_experts_batch: expert_id exceeds 256");
            counts[tasks[i].expert_id]++;
        }
        uint32_t offsets[257];
        offsets[0] = 0;
        uint32_t active_eids[256];
        uint32_t n_active_e = 0;
        for (uint32_t e = 0; e < 256; e++) {
            if (counts[e] > 0) active_eids[n_active_e++] = e;
            offsets[e + 1] = offsets[e] + counts[e];
        }
        uint32_t cur_off[256];
        std::memcpy(cur_off, offsets, 256 * sizeof(uint32_t));
        static std::vector<uint32_t> tok_list;
        static std::vector<float> w_list;
        if (tok_list.size() < n_tasks) { tok_list.resize(n_tasks); w_list.resize(n_tasks); }
        for (uint32_t i = 0; i < n_tasks; i++) {
            const uint32_t p = cur_off[tasks[i].expert_id]++;
            tok_list[p] = tasks[i].tok_idx;
            w_list[p] = tasks[i].weight;
        }

        const uint32_t h_nb = hidden >> 8;
        const uint32_t f_nb = ff >> 8;
        const bool need_x_u8 = (gate_type == GGML_IQ3_S || up_type == GGML_IQ3_S);
        const bool need_a_u8 = (down_type == GGML_IQ3_S);

        static std::vector<BlockQ8K> x_q8;
        if (x_q8.size() < size_t(B) * h_nb) x_q8.resize(size_t(B) * h_nb);

        const uint32_t nt = (pool && pool->size() > 1) ? pool->size() : 1;
        const bool large_batch = (n_active_e >= 2 * nt && nt > 1);
        const bool fast_gu = ((ff & 3u) == 0) && supports_vnni_4x4(gate_type) && supports_vnni_4x4(up_type);
        const bool fast_down = ((hidden & 3u) == 0) && supports_vnni_4x4(down_type);

        auto quant_x = [&](uint32_t b0, uint32_t b1) {
            for (uint32_t t = b0; t < b1; t++) {
                quantize_row_q8_k(X + size_t(t) * hidden, x_q8.data() + size_t(t) * h_nb, hidden);
            }
        };
        if (pool && pool->size() > 1 && B >= 4) pool->parallel_range(B, quant_x);
        else quant_x(0, B);

        if (large_batch) {
            // Sort active experts descending by task count (LPT scheduling) + dynamic work-stealing!
            std::sort(active_eids, active_eids + n_active_e, [&](uint32_t a, uint32_t b) {
                return counts[a] > counts[b];
            });

            // Reuse persistent TLS buffer with lazy per-token zeroing & touched bitmask
            // (eliminates 48+ MiB upfront memset and skips untouched thread rows in reduction!).
            static std::vector<float> y_tls;
            static std::vector<uint64_t> touched_all;
            const size_t per_t = size_t(B) * hidden;
            if (y_tls.size() < size_t(nt) * per_t) y_tls.resize(size_t(nt) * per_t);

            const uint32_t mask_words = (B + 63u) >> 6;
            const uint32_t mask_stride = (mask_words + 7u) & ~7u;  // 64B cache-line aligned per thread
            if (touched_all.size() < size_t(nt) * mask_stride) {
                touched_all.resize(size_t(nt) * mask_stride);
            }
            std::memset(touched_all.data(), 0, size_t(nt) * mask_stride * sizeof(uint64_t));

            struct alignas(64) AlignedCounter {
                std::atomic<uint32_t> val{0};
            };
            AlignedCounter next_ai;

            pool->parallel_for_threads([&](uint32_t tid, uint32_t /*n_threads*/) {
                float* yt = y_tls.data() + size_t(tid) * per_t;
                uint64_t tmask_stack[8] = {};
                const bool use_stack_mask = (mask_words <= 8);
                uint64_t* tmask = use_stack_mask ? tmask_stack
                                                 : (touched_all.data() + size_t(tid) * mask_stride);

                thread_local std::vector<float> act_f, g4, u4, d4;
                thread_local std::vector<BlockQ8K> act_q;
                thread_local PackedQ8K px_in3, px_in4, px_act3, px_act4;

                while (true) {
                    const uint32_t ai = next_ai.val.fetch_add(1, std::memory_order_relaxed);
                    if (ai >= n_active_e) break;
                    const uint32_t eid = active_eids[ai];
                    const uint32_t p0 = offsets[eid];
                    const uint32_t cnt = offsets[eid + 1] - p0;
                    if (act_f.size() < size_t(cnt) * ff) act_f.resize(size_t(cnt) * ff);
                    if (act_q.size() < size_t(cnt) * f_nb) act_q.resize(size_t(cnt) * f_nb);

                    const uint8_t* gp = g_base + size_t(eid) * g_exp;
                    const uint8_t* up = u_base + size_t(eid) * u_exp;
                    const uint8_t* dp = d_base + size_t(eid) * d_exp;

                    if (fast_gu && cnt >= 2) {
                        if (g4.size() < size_t(4) * cnt) { g4.resize(size_t(4) * cnt); u4.resize(size_t(4) * cnt); }
                        if (need_x_u8) px_in3.pack_u8(x_q8.data(), tok_list.data() + p0, cnt, h_nb);
                        if (gate_type != GGML_IQ3_S || up_type != GGML_IQ3_S) {
                            px_in4.pack_i8(x_q8.data(), tok_list.data() + p0, cnt, h_nb);
                        }
                        for (uint32_t r = 0; r < ff; r += 4) {
                            const bool pf = (r + 8 <= ff);
                            if (gate_type == GGML_IQ3_S)
                                gemm_4x4_iq3s_vnni(reinterpret_cast<const BlockIq3S*>(gp + size_t(r) * g_row), g_row, px_in3, g4.data(), pf);
                            else if (gate_type == GGML_IQ4_XS)
                                gemm_4x4_iq4xs_vnni(reinterpret_cast<const BlockIq4Xs*>(gp + size_t(r) * g_row), g_row, px_in4, g4.data(), pf);
                            else if (gate_type == GGML_Q5_K)
                                gemm_4x4_q5k_vnni(reinterpret_cast<const BlockQ5_K*>(gp + size_t(r) * g_row), g_row, px_in4, g4.data(), pf);
                            else
                                gemm_4x4_q4k_vnni(reinterpret_cast<const BlockQ4_K*>(gp + size_t(r) * g_row), g_row, px_in4, g4.data(), pf);

                            if (up_type == GGML_IQ3_S)
                                gemm_4x4_iq3s_vnni(reinterpret_cast<const BlockIq3S*>(up + size_t(r) * u_row), u_row, px_in3, u4.data(), pf);
                            else if (up_type == GGML_IQ4_XS)
                                gemm_4x4_iq4xs_vnni(reinterpret_cast<const BlockIq4Xs*>(up + size_t(r) * u_row), u_row, px_in4, u4.data(), pf);
                            else if (up_type == GGML_Q5_K)
                                gemm_4x4_q5k_vnni(reinterpret_cast<const BlockQ5_K*>(up + size_t(r) * u_row), u_row, px_in4, u4.data(), pf);
                            else
                                gemm_4x4_q4k_vnni(reinterpret_cast<const BlockQ4_K*>(up + size_t(r) * u_row), u_row, px_in4, u4.data(), pf);

                            silu_mul_avx512(g4.data(), u4.data(), g4.data(), 4 * cnt);
                            for (uint32_t rr = 0; rr < 4; rr++) {
                                const float* gr = g4.data() + size_t(rr) * cnt;
                                for (uint32_t c = 0; c < cnt; c++) {
                                    act_f[size_t(c) * ff + (r + rr)] = gr[c];
                                }
                            }
                        }
                    } else if (cnt == 1) {
                        const uint32_t tk = tok_list[p0];
                        const BlockQ8K* xp = x_q8.data() + size_t(tk) * h_nb;
                        const float* xf = X + size_t(tk) * hidden;
                        float g_buf[32], u_buf[32];
                        for (uint32_t rs = 0; rs < ff; rs += 32) {
                            const uint32_t re = std::min(ff, rs + 32);
                            const uint32_t sc = re - rs;
                            uint32_t s = 0;
                            for (; s + 4 <= sc; s += 4) {
                                if (rs + s + 8 <= ff) prefetch_rows4(gp + size_t(rs + s + 4) * g_row, g_row);
                                dot4_q_q8k(gate_type, gp + size_t(rs + s) * g_row, g_row, xp, xf, hidden, g_buf + s);
                            }
                            for (; s < sc; s++) {
                                g_buf[s] = vec_dot_q_q8k(gate_type, gp + size_t(rs + s) * g_row, xp, xf, hidden);
                            }
                            s = 0;
                            for (; s + 4 <= sc; s += 4) {
                                if (rs + s + 8 <= ff) prefetch_rows4(up + size_t(rs + s + 4) * u_row, u_row);
                                dot4_q_q8k(up_type, up + size_t(rs + s) * u_row, u_row, xp, xf, hidden, u_buf + s);
                            }
                            for (; s < sc; s++) {
                                u_buf[s] = vec_dot_q_q8k(up_type, up + size_t(rs + s) * u_row, xp, xf, hidden);
                            }
                            silu_mul_avx512(g_buf, u_buf, act_f.data() + rs, sc);
                        }
                    } else {
                        for (uint32_t c0 = 0; c0 < cnt; c0 += 4) {
                            const uint32_t cm = std::min<uint32_t>(4, cnt - c0);
                            const BlockQ8K* xp[4];
                            const float* xf[4];
                            for (uint32_t k = 0; k < cm; k++) {
                                const uint32_t tk = tok_list[p0 + c0 + k];
                                xp[k] = x_q8.data() + size_t(tk) * h_nb;
                                xf[k] = X + size_t(tk) * hidden;
                            }
                            float g_buf[4][32], u_buf[4][32], tmp4[4][4], tmp1[4];
                            for (uint32_t rs = 0; rs < ff; rs += 32) {
                                const uint32_t re = std::min(ff, rs + 32);
                                const uint32_t sc = re - rs;
                                uint32_t s = 0;
                                if (cm == 1) {
                                    for (; s + 4 <= sc; s += 4) {
                                        if (rs + s + 8 <= ff) prefetch_rows4(gp + size_t(rs + s + 4) * g_row, g_row);
                                        dot4_q_q8k(gate_type, gp + size_t(rs + s) * g_row, g_row, xp[0], xf[0], hidden, g_buf[0] + s);
                                    }
                                    for (; s < sc; s++) g_buf[0][s] = vec_dot_q_q8k(gate_type, gp + size_t(rs + s) * g_row, xp[0], xf[0], hidden);
                                    s = 0;
                                    for (; s + 4 <= sc; s += 4) {
                                        if (rs + s + 8 <= ff) prefetch_rows4(up + size_t(rs + s + 4) * u_row, u_row);
                                        dot4_q_q8k(up_type, up + size_t(rs + s) * u_row, u_row, xp[0], xf[0], hidden, u_buf[0] + s);
                                    }
                                    for (; s < sc; s++) u_buf[0][s] = vec_dot_q_q8k(up_type, up + size_t(rs + s) * u_row, xp[0], xf[0], hidden);
                                } else {
                                    for (; s + 4 <= sc; s += 4) {
                                        if (rs + s + 8 <= ff) prefetch_rows4(gp + size_t(rs + s + 4) * g_row, g_row);
                                        dot4_q_q8k_m(gate_type, gp + size_t(rs + s) * g_row, g_row, xp, xf, cm, hidden, tmp4);
                                        for (uint32_t k = 0; k < cm; k++) _mm_storeu_ps(g_buf[k] + s, _mm_loadu_ps(tmp4[k]));
                                    }
                                    for (; s < sc; s++) {
                                        vec_dot_q_q8k_m(gate_type, gp + size_t(rs + s) * g_row, xp, xf, cm, hidden, tmp1);
                                        for (uint32_t k = 0; k < cm; k++) g_buf[k][s] = tmp1[k];
                                    }
                                    s = 0;
                                    for (; s + 4 <= sc; s += 4) {
                                        if (rs + s + 8 <= ff) prefetch_rows4(up + size_t(rs + s + 4) * u_row, u_row);
                                        dot4_q_q8k_m(up_type, up + size_t(rs + s) * u_row, u_row, xp, xf, cm, hidden, tmp4);
                                        for (uint32_t k = 0; k < cm; k++) _mm_storeu_ps(u_buf[k] + s, _mm_loadu_ps(tmp4[k]));
                                    }
                                    for (; s < sc; s++) {
                                        vec_dot_q_q8k_m(up_type, up + size_t(rs + s) * u_row, xp, xf, cm, hidden, tmp1);
                                        for (uint32_t k = 0; k < cm; k++) u_buf[k][s] = tmp1[k];
                                    }
                                }
                                for (uint32_t k = 0; k < cm; k++) {
                                    silu_mul_avx512(g_buf[k], u_buf[k], act_f.data() + size_t(c0 + k) * ff + rs, sc);
                                }
                            }
                        }
                    }

                    for (uint32_t c = 0; c < cnt; c++) {
                        quantize_row_q8_k(act_f.data() + size_t(c) * ff, act_q.data() + size_t(c) * f_nb, ff);
                    }

                    // Lazy-zero only token rows touched by this thread on first touch.
                    for (uint32_t c = 0; c < cnt; c++) {
                        const uint32_t tk = tok_list[p0 + c];
                        const uint64_t bit = uint64_t(1) << (tk & 63u);
                        uint64_t& word = tmask[tk >> 6];
                        if ((word & bit) == 0) {
                            std::memset(yt + size_t(tk) * hidden, 0, size_t(hidden) * sizeof(float));
                            word |= bit;
                        }
                    }

                    if (fast_down && cnt >= 2) {
                        if (d4.size() < size_t(4) * cnt) d4.resize(size_t(4) * cnt);
                        if (need_a_u8) px_act3.pack_u8(act_q.data(), nullptr, cnt, f_nb);
                        else px_act4.pack_i8(act_q.data(), nullptr, cnt, f_nb);

                        for (uint32_t r = 0; r < hidden; r += 4) {
                            const bool pf = (r + 8 <= hidden);
                            if (down_type == GGML_IQ3_S)
                                gemm_4x4_iq3s_vnni(reinterpret_cast<const BlockIq3S*>(dp + size_t(r) * d_row), d_row, px_act3, d4.data(), pf);
                            else if (down_type == GGML_IQ4_XS)
                                gemm_4x4_iq4xs_vnni(reinterpret_cast<const BlockIq4Xs*>(dp + size_t(r) * d_row), d_row, px_act4, d4.data(), pf);
                            else if (down_type == GGML_Q5_K)
                                gemm_4x4_q5k_vnni(reinterpret_cast<const BlockQ5_K*>(dp + size_t(r) * d_row), d_row, px_act4, d4.data(), pf);
                            else
                                gemm_4x4_q4k_vnni(reinterpret_cast<const BlockQ4_K*>(dp + size_t(r) * d_row), d_row, px_act4, d4.data(), pf);

                            for (uint32_t c = 0; c < cnt; c++) {
                                float* dst = yt + size_t(tok_list[p0 + c]) * hidden + r;
                                const float w = w_list[p0 + c];
                                dst[0] += w * d4[0 * cnt + c];
                                dst[1] += w * d4[1 * cnt + c];
                                dst[2] += w * d4[2 * cnt + c];
                                dst[3] += w * d4[3 * cnt + c];
                            }
                        }
                    } else if (cnt == 1) {
                        float* dst = yt + size_t(tok_list[p0]) * hidden;
                        const float w = w_list[p0];
                        if (down_type == GGML_Q4_K && ff == 512) {
                            down_q4k_ff512_rows(dp, d_row, act_q.data(), w, dst, 0, hidden);
                        } else {
                            const __m128 vw = _mm_set1_ps(w);
                            uint32_t r = 0;
                            for (; r + 4 <= hidden; r += 4) {
                                if (r + 8 <= hidden) prefetch_rows4(dp + size_t(r + 4) * d_row, d_row);
                                float dv[4];
                                dot4_q_q8k(down_type, dp + size_t(r) * d_row, d_row, act_q.data(), act_f.data(), ff, dv);
                                _mm_storeu_ps(dst + r, _mm_fmadd_ps(vw, _mm_loadu_ps(dv), _mm_loadu_ps(dst + r)));
                            }
                            for (; r < hidden; r++) {
                                dst[r] += w * vec_dot_q_q8k(down_type, dp + size_t(r) * d_row, act_q.data(), act_f.data(), ff);
                            }
                        }
                    } else {
                        for (uint32_t c0 = 0; c0 < cnt; c0 += 4) {
                            const uint32_t cm = std::min<uint32_t>(4, cnt - c0);
                            const BlockQ8K* ap[4];
                            const float* af[4];
                            float* ydst[4];
                            float wv[4];
                            for (uint32_t k = 0; k < cm; k++) {
                                ap[k] = act_q.data() + size_t(c0 + k) * f_nb;
                                af[k] = act_f.data() + size_t(c0 + k) * ff;
                                ydst[k] = yt + size_t(tok_list[p0 + c0 + k]) * hidden;
                                wv[k] = w_list[p0 + c0 + k];
                            }
                            if (down_type == GGML_Q4_K && ff == 512) {
                                if (cm == 1) {
                                    down_q4k_ff512_rows(dp, d_row, ap[0], wv[0], ydst[0], 0, hidden);
                                } else if (cm == 2) {
                                    down_q4k_ff512_rows_m2(dp, d_row, ap[0], ap[1], wv[0], wv[1], ydst[0], ydst[1], 0, hidden);
                                } else if (cm == 3) {
                                    down_q4k_ff512_rows_m3(dp, d_row, ap[0], ap[1], ap[2], wv[0], wv[1], wv[2], ydst[0], ydst[1], ydst[2], 0, hidden);
                                } else {
                                    down_q4k_ff512_rows_m2(dp, d_row, ap[0], ap[1], wv[0], wv[1], ydst[0], ydst[1], 0, hidden);
                                    down_q4k_ff512_rows_m2(dp, d_row, ap[2], ap[3], wv[2], wv[3], ydst[2], ydst[3], 0, hidden);
                                }
                            } else {
                                float d4_buf[4][4], dv[4];
                                uint32_t r = 0;
                                if (cm == 1) {
                                    const __m128 vw = _mm_set1_ps(wv[0]);
                                    for (; r + 4 <= hidden; r += 4) {
                                        if (r + 8 <= hidden) prefetch_rows4(dp + size_t(r + 4) * d_row, d_row);
                                        dot4_q_q8k(down_type, dp + size_t(r) * d_row, d_row, ap[0], af[0], ff, dv);
                                        _mm_storeu_ps(ydst[0] + r, _mm_fmadd_ps(vw, _mm_loadu_ps(dv), _mm_loadu_ps(ydst[0] + r)));
                                    }
                                } else {
                                    for (; r + 4 <= hidden; r += 4) {
                                        if (r + 8 <= hidden) prefetch_rows4(dp + size_t(r + 4) * d_row, d_row);
                                        dot4_q_q8k_m(down_type, dp + size_t(r) * d_row, d_row, ap, af, cm, ff, d4_buf);
                                        for (uint32_t k = 0; k < cm; k++) {
                                            _mm_storeu_ps(ydst[k] + r,
                                                          _mm_fmadd_ps(_mm_set1_ps(wv[k]), _mm_loadu_ps(d4_buf[k]),
                                                                       _mm_loadu_ps(ydst[k] + r)));
                                        }
                                    }
                                }
                                for (; r < hidden; r++) {
                                    vec_dot_q_q8k_m(down_type, dp + size_t(r) * d_row, ap, af, cm, ff, dv);
                                    for (uint32_t k = 0; k < cm; k++) ydst[k][r] += wv[k] * dv[k];
                                }
                            }
                        }
                    }
                }
                if (use_stack_mask) {
                    std::memcpy(touched_all.data() + size_t(tid) * mask_stride,
                                tmask_stack, size_t(mask_words) * sizeof(uint64_t));
                }
            });

            // Parallel reduction over tokens: ONLY read thread slices whose touched bit is set!
            pool->parallel_for_dynamic(B, 16, [&](uint32_t t0, uint32_t t1) {
                for (uint32_t t = t0; t < t1; t++) {
                    float* dst = Y_out + size_t(t) * hidden;
                    const uint32_t widx = t >> 6;
                    const uint64_t bit = uint64_t(1) << (t & 63u);
                    bool found = false;
                    for (uint32_t tid = 0; tid < nt; tid++) {
                        if (touched_all[size_t(tid) * mask_stride + widx] & bit) {
                            const float* src = y_tls.data() + size_t(tid) * per_t + size_t(t) * hidden;
                            if (!found) {
                                std::memcpy(dst, src, size_t(hidden) * sizeof(float));
                                found = true;
                            } else {
                                uint32_t j = 0;
                                for (; j + 16 <= hidden; j += 16) {
                                    _mm512_storeu_ps(dst + j, _mm512_add_ps(_mm512_loadu_ps(dst + j),
                                                                             _mm512_loadu_ps(src + j)));
                                }
                                for (; j < hidden; j++) dst[j] += src[j];
                            }
                        }
                    }
                    if (!found) std::memset(dst, 0, size_t(hidden) * sizeof(float));
                }
            });
            return;
        }

        // Small-batch path (e.g., MTP verify B=2..4, ~6-15 unique miss experts):
        std::memset(Y_out, 0, size_t(B) * hidden * sizeof(float));
        static std::vector<float> act_all;
        static std::vector<BlockQ8K> act_q8;
        if (act_all.size() < size_t(n_tasks) * ff) act_all.resize(size_t(n_tasks) * ff);
        if (act_q8.size() < size_t(n_tasks) * f_nb) act_q8.resize(size_t(n_tasks) * f_nb);

        const bool mt = (pool && pool->size() > 1);
        const uint32_t total_f_blks = n_active_e * f_nb;
        const bool fuse_act_q = mt && (total_f_blks <= 256);
        std::atomic<uint32_t> blk_done[256];
        if (fuse_act_q) {
            for (uint32_t i = 0; i < total_f_blks; i++) blk_done[i].store(0, std::memory_order_relaxed);
        }

        const uint32_t total_ff = n_active_e * ff;
        const uint32_t gu_grain = (total_ff <= 1024u) ? 16u : 32u;
        const uint32_t chunks_per_256_m1 = (256u / gu_grain) - 1u;
        auto run_gu = [&](uint32_t b0, uint32_t b1) {
            float g_buf[4][32], u_buf[4][32], tmp4[4][4], tmp1[4];
            uint32_t idx = b0;
            while (idx < b1) {
                const uint32_t ai = idx / ff;
                const uint32_t r0 = idx % ff;
                const uint32_t r_end = std::min(ff, r0 + (b1 - idx));
                const uint32_t eid = active_eids[ai];
                const uint32_t p0 = offsets[eid];
                const uint32_t cnt = offsets[eid + 1] - p0;
                const uint8_t* gp = g_base + size_t(eid) * g_exp;
                const uint8_t* up = u_base + size_t(eid) * u_exp;
                for (uint32_t rs = r0; rs < r_end; rs += 32) {
                    const uint32_t re = std::min(r_end, rs + 32);
                    const uint32_t sc = re - rs;
                    for (uint32_t c0 = 0; c0 < cnt; c0 += 4) {
                        const uint32_t cm = std::min<uint32_t>(4, cnt - c0);
                        const BlockQ8K* xp[4];
                        const float* xf[4];
                        for (uint32_t k = 0; k < cm; k++) {
                            const uint32_t tk = tok_list[p0 + c0 + k];
                            xp[k] = x_q8.data() + size_t(tk) * h_nb;
                            xf[k] = X + size_t(tk) * hidden;
                        }
                        if (cm == 1) {
                            uint32_t s = 0;
                            for (; s + 4 <= sc; s += 4) {
                                if (rs + s + 8 <= ff) prefetch_rows4(gp + size_t(rs + s + 4) * g_row, g_row);
                                dot4_q_q8k(gate_type, gp + size_t(rs + s) * g_row, g_row, xp[0], xf[0], hidden, g_buf[0] + s);
                            }
                            for (; s < sc; s++) g_buf[0][s] = vec_dot_q_q8k(gate_type, gp + size_t(rs + s) * g_row, xp[0], xf[0], hidden);
                            s = 0;
                            for (; s + 4 <= sc; s += 4) {
                                if (rs + s + 8 <= ff) prefetch_rows4(up + size_t(rs + s + 4) * u_row, u_row);
                                dot4_q_q8k(up_type, up + size_t(rs + s) * u_row, u_row, xp[0], xf[0], hidden, u_buf[0] + s);
                            }
                            for (; s < sc; s++) u_buf[0][s] = vec_dot_q_q8k(up_type, up + size_t(rs + s) * u_row, xp[0], xf[0], hidden);
                        } else {
                            uint32_t s = 0;
                            for (; s + 4 <= sc; s += 4) {
                                if (rs + s + 8 <= ff) prefetch_rows4(gp + size_t(rs + s + 4) * g_row, g_row);
                                dot4_q_q8k_m(gate_type, gp + size_t(rs + s) * g_row, g_row, xp, xf, cm, hidden, tmp4);
                                for (uint32_t k = 0; k < cm; k++) _mm_storeu_ps(g_buf[k] + s, _mm_loadu_ps(tmp4[k]));
                            }
                            for (; s < sc; s++) {
                                vec_dot_q_q8k_m(gate_type, gp + size_t(rs + s) * g_row, xp, xf, cm, hidden, tmp1);
                                for (uint32_t k = 0; k < cm; k++) g_buf[k][s] = tmp1[k];
                            }
                            s = 0;
                            for (; s + 4 <= sc; s += 4) {
                                if (rs + s + 8 <= ff) prefetch_rows4(up + size_t(rs + s + 4) * u_row, u_row);
                                dot4_q_q8k_m(up_type, up + size_t(rs + s) * u_row, u_row, xp, xf, cm, hidden, tmp4);
                                for (uint32_t k = 0; k < cm; k++) _mm_storeu_ps(u_buf[k] + s, _mm_loadu_ps(tmp4[k]));
                            }
                            for (; s < sc; s++) {
                                vec_dot_q_q8k_m(up_type, up + size_t(rs + s) * u_row, xp, xf, cm, hidden, tmp1);
                                for (uint32_t k = 0; k < cm; k++) u_buf[k][s] = tmp1[k];
                            }
                        }
                        for (uint32_t k = 0; k < cm; k++) {
                            silu_mul_avx512(g_buf[k], u_buf[k], act_all.data() + size_t(p0 + c0 + k) * ff + rs, sc);
                        }
                    }
                    if (fuse_act_q && (rs & (gu_grain - 1u)) == 0 && sc == gu_grain) {
                        const uint32_t fbi = rs >> 8;
                        const uint32_t bi = ai * f_nb + fbi;
                        if (blk_done[bi].fetch_add(1, std::memory_order_acq_rel) == chunks_per_256_m1) {
                            const uint32_t base_r = rs & ~255u;
                            for (uint32_t c = 0; c < cnt; c++) {
                                const uint32_t p = p0 + c;
                                BlockQ8K* aq = act_q8.data() + size_t(p) * f_nb + fbi;
                                quantize_one_block_q8_k(act_all.data() + size_t(p) * ff + base_r, aq);
                            }
                        }
                    }
                }
                idx += (r_end - r0);
            }
        };
        if (mt) pool->parallel_for_dynamic(total_ff, gu_grain, run_gu);
        else run_gu(0, total_ff);

        if (!fuse_act_q) {
            auto quant_act = [&](uint32_t p_b, uint32_t p_e) {
                for (uint32_t p = p_b; p < p_e; p++) {
                    quantize_row_q8_k(act_all.data() + size_t(p) * ff, act_q8.data() + size_t(p) * f_nb, ff);
                }
            };
            if (mt && n_tasks >= 4) pool->parallel_range(n_tasks, quant_act);
            else quant_act(0, n_tasks);
        }

        // Grain=32 gives 64 chunks for hidden=2048 (tight tail balance on 8/12/16 threads).
        auto run_down = [&](uint32_t b0, uint32_t b1) {
            for (uint32_t ai = 0; ai < n_active_e; ai++) {
                const uint32_t eid = active_eids[ai];
                const uint32_t p0 = offsets[eid];
                const uint32_t cnt = offsets[eid + 1] - p0;
                const uint8_t* dp = d_base + size_t(eid) * d_exp;
                for (uint32_t c0 = 0; c0 < cnt; c0 += 4) {
                    const uint32_t cm = std::min<uint32_t>(4, cnt - c0);
                    const BlockQ8K* ap[4];
                    const float* af[4];
                    float* ydst[4];
                    float wv[4];
                    for (uint32_t k = 0; k < cm; k++) {
                        const uint32_t p = p0 + c0 + k;
                        ap[k] = act_q8.data() + size_t(p) * f_nb;
                        af[k] = act_all.data() + size_t(p) * ff;
                        ydst[k] = Y_out + size_t(tok_list[p]) * hidden;
                        wv[k] = w_list[p];
                    }
                    if (down_type == GGML_Q4_K && ff == 512) {
                        if (cm == 1) {
                            down_q4k_ff512_rows(dp, d_row, ap[0], wv[0], ydst[0], b0, b1);
                        } else if (cm == 2) {
                            down_q4k_ff512_rows_m2(dp, d_row, ap[0], ap[1], wv[0], wv[1], ydst[0], ydst[1], b0, b1);
                        } else if (cm == 3) {
                            down_q4k_ff512_rows_m3(dp, d_row, ap[0], ap[1], ap[2], wv[0], wv[1], wv[2], ydst[0], ydst[1], ydst[2], b0, b1);
                        } else {
                            down_q4k_ff512_rows_m2(dp, d_row, ap[0], ap[1], wv[0], wv[1], ydst[0], ydst[1], b0, b1);
                            down_q4k_ff512_rows_m2(dp, d_row, ap[2], ap[3], wv[2], wv[3], ydst[2], ydst[3], b0, b1);
                        }
                    } else {
                        float d4_buf[4][4], dv[4];
                        uint32_t r = b0;
                        if (cm == 1) {
                            const __m128 vw = _mm_set1_ps(wv[0]);
                            for (; r + 4 <= b1; r += 4) {
                                if (r + 8 <= b1) prefetch_rows4(dp + size_t(r + 4) * d_row, d_row);
                                dot4_q_q8k(down_type, dp + size_t(r) * d_row, d_row, ap[0], af[0], ff, dv);
                                _mm_storeu_ps(ydst[0] + r, _mm_fmadd_ps(vw, _mm_loadu_ps(dv), _mm_loadu_ps(ydst[0] + r)));
                            }
                        } else {
                            for (; r + 4 <= b1; r += 4) {
                                if (r + 8 <= b1) prefetch_rows4(dp + size_t(r + 4) * d_row, d_row);
                                dot4_q_q8k_m(down_type, dp + size_t(r) * d_row, d_row, ap, af, cm, ff, d4_buf);
                                for (uint32_t k = 0; k < cm; k++) {
                                    _mm_storeu_ps(ydst[k] + r,
                                                  _mm_fmadd_ps(_mm_set1_ps(wv[k]), _mm_loadu_ps(d4_buf[k]),
                                                               _mm_loadu_ps(ydst[k] + r)));
                                }
                            }
                        }
                        for (; r < b1; r++) {
                            vec_dot_q_q8k_m(down_type, dp + size_t(r) * d_row, ap, af, cm, ff, dv);
                            for (uint32_t k = 0; k < cm; k++) ydst[k][r] += wv[k] * dv[k];
                        }
                    }
                }
            }
        };
        if (mt) pool->parallel_for_dynamic(hidden, 32, run_down);
        else run_down(0, hidden);
        return;
    }
#endif
    std::memset(Y_out, 0, size_t(B) * hidden * sizeof(float));
    const bool mt_fb = (pool != nullptr && pool->size() > 1);
    std::vector<float> act_all(size_t(n_tasks) * ff);
    auto run_fb_gu = [&](uint32_t b0, uint32_t b1) {
        for (uint32_t idx = b0; idx < b1; idx++) {
            const uint32_t i = idx / ff;
            const uint32_t r = idx % ff;
            const uint32_t eid = tasks[i].expert_id;
            const float* xt = X + size_t(tasks[i].tok_idx) * hidden;
            const uint8_t* gp = g_base + size_t(eid) * g_exp;
            const uint8_t* up = u_base + size_t(eid) * u_exp;
            const float g = vec_dot_q(gate_type, gp + size_t(r) * g_row, xt, hidden);
            const float u = vec_dot_q(up_type, up + size_t(r) * u_row, xt, hidden);
            act_all[idx] = silu(g) * u;
        }
    };
    const uint64_t total_gu64 = uint64_t(n_tasks) * ff;
    if (mt_fb && total_gu64 <= uint64_t(std::numeric_limits<uint32_t>::max())) {
        pool->parallel_for_dynamic(uint32_t(total_gu64), 16, run_fb_gu);
    } else {
        for (uint32_t i = 0; i < n_tasks; i++) {
            const uint32_t eid = tasks[i].expert_id;
            const float* xt = X + size_t(tasks[i].tok_idx) * hidden;
            const uint8_t* gp = g_base + size_t(eid) * g_exp;
            const uint8_t* up = u_base + size_t(eid) * u_exp;
            float* af = act_all.data() + size_t(i) * ff;
            for (uint32_t r = 0; r < ff; r++) {
                const float g = vec_dot_q(gate_type, gp + size_t(r) * g_row, xt, hidden);
                const float u = vec_dot_q(up_type, up + size_t(r) * u_row, xt, hidden);
                af[r] = silu(g) * u;
            }
        }
    }
    auto run_fb_down = [&](uint32_t b0, uint32_t b1) {
        for (uint32_t i = 0; i < n_tasks; i++) {
            const uint32_t eid = tasks[i].expert_id;
            const float w = tasks[i].weight;
            const uint8_t* dp = d_base + size_t(eid) * d_exp;
            const float* af = act_all.data() + size_t(i) * ff;
            float* yt = Y_out + size_t(tasks[i].tok_idx) * hidden;
            for (uint32_t r = b0; r < b1; r++) {
                yt[r] += w * vec_dot_q(down_type, dp + size_t(r) * d_row, af, ff);
            }
        }
    };
    if (mt_fb) pool->parallel_for_dynamic(hidden, 32, run_fb_down);
    else run_fb_down(0, hidden);
}


}  // namespace f8
