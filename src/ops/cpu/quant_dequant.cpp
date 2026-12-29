#include "ops/cpu/quant_common.hpp"

namespace f8 {

// ---- Lookup tables (exact ggml-common.h bit-for-bit) ------------------------

const int8_t kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

const uint32_t kIq3sGrid[512] = {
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

float fp16_to_fp32(uint16_t h) { return fp16_to_fp32_inline(h); }

uint16_t fp32_to_fp16(float f) {
#if defined(__F16C__) || defined(__AVX2__) || defined(__AVX512F__)
    return uint16_t(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT)));
#else
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
#endif
}

float bf16_to_fp32(uint16_t b) { return bf16_to_fp32_inline(b); }

size_t row_nbytes(uint32_t ggml_type, uint32_t k) {
    const TypeLayout* lay = ggml_layout(ggml_type);
    F8_CHECK(lay != nullptr, "quant: unknown ggml_type");
    F8_CHECK((k % lay->block_size) == 0, "quant: k not a multiple of block_size");
    return (size_t(k) / lay->block_size) * lay->type_size;
}

// ---- Exact dequant_row ------------------------------------------------------

void dequant_row(uint32_t ggml_type, const void* src, float* dst, uint32_t k) {
    switch (ggml_type) {
        case GGML_F32:
            std::memcpy(dst, src, size_t(k) * 4);
            return;
        case GGML_F16: {
            const auto* s = static_cast<const uint16_t*>(src);
            for (uint32_t i = 0; i < k; i++) dst[i] = fp16_to_fp32_inline(s[i]);
            return;
        }
        case GGML_BF16: {
            const auto* s = static_cast<const uint16_t*>(src);
            for (uint32_t i = 0; i < k; i++) dst[i] = bf16_to_fp32_inline(s[i]);
            return;
        }
        case GGML_Q8_0: {
            const auto* b = static_cast<const BlockQ8_0*>(src);
            const uint32_t nb = k / 32;
            for (uint32_t i = 0; i < nb; i++) {
                const float d = fp16_to_fp32_inline(b[i].d);
                float* y = dst + size_t(i) * 32;
                for (int j = 0; j < 32; j++) y[j] = d * float(b[i].qs[j]);
            }
            return;
        }
        case GGML_Q4_K: {
            const auto* b = static_cast<const BlockQ4_K*>(src);
            const uint32_t nb = k / 256;
            float* y = dst;
            for (uint32_t i = 0; i < nb; i++) {
                const float d = fp16_to_fp32_inline(b[i].d);
                const float mn = fp16_to_fp32_inline(b[i].dmin);
                const uint8_t* q = b[i].qs;
                int is = 0;
                uint8_t sc, m;
                for (int j = 0; j < 256; j += 64) {
                    get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
                    const float d1 = d * sc, m1 = mn * m;
                    get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
                    const float d2 = d * sc, m2 = mn * m;
                    for (int l = 0; l < 32; l++) *y++ = d1 * float(q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; l++) *y++ = d2 * float(q[l] >> 4) - m2;
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case GGML_Q5_K: {
            const auto* b = static_cast<const BlockQ5_K*>(src);
            const uint32_t nb = k / 256;
            float* y = dst;
            for (uint32_t i = 0; i < nb; i++) {
                const float d = fp16_to_fp32_inline(b[i].d);
                const float mn = fp16_to_fp32_inline(b[i].dmin);
                const uint8_t* q = b[i].qs;
                const uint8_t* qh = b[i].qh;
                int is = 0;
                uint8_t sc, m;
                for (int j = 0; j < 256; j += 64) {
                    get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
                    const float d1 = d * sc, m1 = mn * m;
                    get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
                    const float d2 = d * sc, m2 = mn * m;
                    for (int l = 0; l < 32; l++) {
                        const uint32_t h1 = ((uint32_t(qh[l]) >> is) & 1u) << 4;
                        *y++ = d1 * float((q[l] & 0xFu) | h1) - m1;
                    }
                    for (int l = 0; l < 32; l++) {
                        const uint32_t h2 = ((uint32_t(qh[l]) >> (is + 1)) & 1u) << 4;
                        *y++ = d2 * float((q[l] >> 4) | h2) - m2;
                    }
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case GGML_Q6_K: {
            const auto* b = static_cast<const BlockQ6_K*>(src);
            const uint32_t nb = k / 256;
            float* y = dst;
            for (uint32_t i = 0; i < nb; i++) {
                const float d = fp16_to_fp32_inline(b[i].d);
                const uint8_t* ql = b[i].ql;
                const uint8_t* qh = b[i].qh;
                const int8_t* sc = b[i].scales;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        const int q1 = int((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = int((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l + 0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        case GGML_IQ4_NL: {
            const auto* b = static_cast<const BlockIq4Nl*>(src);
            const uint32_t nb = k / 32;
            float* y = dst;
            for (uint32_t i = 0; i < nb; i++) {
                const float d = fp16_to_fp32_inline(b[i].d);
                const uint8_t* qs = b[i].qs;
                for (int j = 0; j < 16; j++) {
                    y[j + 0] = d * float(kIq4NlValues[qs[j] & 0xF]);
                    y[j + 16] = d * float(kIq4NlValues[qs[j] >> 4]);
                }
                y += 32;
            }
            return;
        }
        case GGML_IQ4_XS: {
            const auto* b = static_cast<const BlockIq4Xs*>(src);
            const uint32_t nb = k / 256;
            float* y = dst;
            for (uint32_t i = 0; i < nb; i++) {
                const float d = fp16_to_fp32_inline(b[i].d);
                const uint8_t* qs = b[i].qs;
                for (int ib = 0; ib < 8; ib++) {
                    const int ls = ((b[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                                   (((b[i].scales_h >> (2 * ib)) & 3) << 4);
                    const float dl = d * float(ls - 32);
                    for (int j = 0; j < 16; j++) {
                        y[j + 0] = dl * float(kIq4NlValues[qs[j] & 0xF]);
                        y[j + 16] = dl * float(kIq4NlValues[qs[j] >> 4]);
                    }
                    y += 32;
                    qs += 16;
                }
            }
            return;
        }
        case GGML_IQ3_S: {
            const auto* b = static_cast<const BlockIq3S*>(src);
            const uint32_t nb = k / 256;
            float* y = dst;
            for (uint32_t i = 0; i < nb; i++) {
                const float d = fp16_to_fp32_inline(b[i].d);
                const uint8_t* qs = b[i].qs;
                const uint8_t* qh = b[i].qh;
                const uint8_t* signs = b[i].signs;
                for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                    const float db1 = d * float(1 + 2 * (b[i].scales[ib32 / 2] & 0xF));
                    const float db2 = d * float(1 + 2 * (b[i].scales[ib32 / 2] >> 4));
                    for (int l = 0; l < 4; l++) {
                        const uint32_t g1 = kIq3sGrid[qs[2 * l + 0] | ((uint32_t(qh[0]) << (8 - 2 * l)) & 256u)];
                        const uint32_t g2 = kIq3sGrid[qs[2 * l + 1] | ((uint32_t(qh[0]) << (7 - 2 * l)) & 256u)];
                        const uint8_t sg = signs[l];
                        for (int j = 0; j < 4; j++) {
                            const float v1 = float((g1 >> (8 * j)) & 0xFFu);
                            const float v2 = float((g2 >> (8 * j)) & 0xFFu);
                            y[j + 0] = (sg & (1u << j)) ? (-db1 * v1) : (db1 * v1);
                            y[j + 4] = (sg & (1u << (j + 4))) ? (-db1 * v2) : (db1 * v2);
                        }
                        y += 8;
                    }
                    qs += 8;
                    signs += 4;
                    for (int l = 0; l < 4; l++) {
                        const uint32_t g1 = kIq3sGrid[qs[2 * l + 0] | ((uint32_t(qh[1]) << (8 - 2 * l)) & 256u)];
                        const uint32_t g2 = kIq3sGrid[qs[2 * l + 1] | ((uint32_t(qh[1]) << (7 - 2 * l)) & 256u)];
                        const uint8_t sg = signs[l];
                        for (int j = 0; j < 4; j++) {
                            const float v1 = float((g1 >> (8 * j)) & 0xFFu);
                            const float v2 = float((g2 >> (8 * j)) & 0xFFu);
                            y[j + 0] = (sg & (1u << j)) ? (-db2 * v1) : (db2 * v1);
                            y[j + 4] = (sg & (1u << (j + 4))) ? (-db2 * v2) : (db2 * v2);
                        }
                        y += 8;
                    }
                    qh += 2;
                    qs += 8;
                    signs += 4;
                }
            }
            return;
        }
        default:
            F8_CHECK(false, "dequant_row: unsupported ggml_type");
    }
}

// ---- SIMD fused vec_dot_q ---------------------------------------------------

static float dot_f32_simd(const float* a, const float* b, uint32_t k) {
    uint32_t i = 0;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= k; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    }
    float sum = hsum_avx512(acc);
#elif defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= k; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float sum = hsum_avx2(acc);
#else
    float sum = 0.0f;
#endif
    for (; i < k; i++) sum += a[i] * b[i];
    return sum;
}

static float dot_q8_0(const BlockQ8_0* b, const float* x, uint32_t k) {
    const uint32_t nb = k / 32;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (uint32_t i = 0; i < nb; i++) {
        const __m512 d = _mm512_set1_ps(fp16_to_fp32_inline(b[i].d));
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[i].qs));
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[i].qs + 16));
        const __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0));
        const __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1));
        __m512 p = _mm512_mul_ps(f0, _mm512_loadu_ps(x + i * 32));
        p = _mm512_fmadd_ps(f1, _mm512_loadu_ps(x + i * 32 + 16), p);
        acc = _mm512_fmadd_ps(d, p, acc);
    }
    return hsum_avx512(acc);
#elif defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t i = 0; i < nb; i++) {
        const __m256 d = _mm256_set1_ps(fp16_to_fp32_inline(b[i].d));
        const float* xi = x + size_t(i) * 32;
        __m256 p = _mm256_setzero_ps();
        for (int g = 0; g < 4; g++) {
            __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b[i].qs + g * 8));
            __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            p = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xi + g * 8), p);
        }
        acc = _mm256_fmadd_ps(d, p, acc);
    }
    return hsum_avx2(acc);
#else
    float sum = 0.0f;
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d);
        float p = 0.0f;
        for (int j = 0; j < 32; j++) p += float(b[i].qs[j]) * x[i * 32 + j];
        sum += d * p;
    }
    return sum;
#endif
}

static float dot_q4_k(const BlockQ4_K* b, const float* x, uint32_t k) {
    const uint32_t nb = k / 256;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d);
        const float mn = fp16_to_fp32_inline(b[i].dmin);
        const uint8_t* q = b[i].qs;
        const float* xi = x + size_t(i) * 256;
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
            const __m512 d1 = _mm512_set1_ps(d * sc);
            const __m512 m1 = _mm512_set1_ps(mn * m);
            get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
            const __m512 d2 = _mm512_set1_ps(d * sc);
            const __m512 m2 = _mm512_set1_ps(mn * m);

            __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
            __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16));
            __m512 l0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q0, mask_lo)));
            __m512 l1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q1, mask_lo)));
            __m512 h0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q0, 4), mask_lo)));
            __m512 h1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q1, 4), mask_lo)));

            __m512 x0 = _mm512_loadu_ps(xi + j + 0);
            __m512 x1 = _mm512_loadu_ps(xi + j + 16);
            __m512 x2 = _mm512_loadu_ps(xi + j + 32);
            __m512 x3 = _mm512_loadu_ps(xi + j + 48);

            acc = _mm512_fmadd_ps(_mm512_fmsub_ps(d1, l0, m1), x0, acc);
            acc = _mm512_fmadd_ps(_mm512_fmsub_ps(d1, l1, m1), x1, acc);
            acc = _mm512_fmadd_ps(_mm512_fmsub_ps(d2, h0, m2), x2, acc);
            acc = _mm512_fmadd_ps(_mm512_fmsub_ps(d2, h1, m2), x3, acc);

            q += 32;
            is += 2;
        }
    }
    return hsum_avx512(acc);
#else
    float sum = 0.0f;
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d);
        const float mn = fp16_to_fp32_inline(b[i].dmin);
        const uint8_t* q = b[i].qs;
        const float* xi = x + size_t(i) * 256;
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = mn * m;
            get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = mn * m;
            float s1 = 0.0f, sx1 = 0.0f, s2 = 0.0f, sx2 = 0.0f;
            for (int l = 0; l < 32; l++) {
                float xl = xi[j + l], xh = xi[j + 32 + l];
                s1 += float(q[l] & 0xF) * xl;
                sx1 += xl;
                s2 += float(q[l] >> 4) * xh;
                sx2 += xh;
            }
            sum += d1 * s1 - m1 * sx1 + d2 * s2 - m2 * sx2;
            q += 32;
            is += 2;
        }
    }
    return sum;
#endif
}

static float dot_q5_k(const BlockQ5_K* b, const float* x, uint32_t k) {
    const uint32_t nb = k / 256;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bit16 = _mm_set1_epi8(0x10);
    const __m128i zero128 = _mm_setzero_si128();
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d);
        const float mn = fp16_to_fp32_inline(b[i].dmin);
        const uint8_t* q = b[i].qs;
        const __m128i qh_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[i].qh));
        const __m128i qh_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[i].qh + 16));
        const float* xi = x + size_t(i) * 256;
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
            const __m512 d1 = _mm512_set1_ps(d * sc);
            const __m512 m1 = _mm512_set1_ps(mn * m);
            get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
            const __m512 d2 = _mm512_set1_ps(d * sc);
            const __m512 m2 = _mm512_set1_ps(mn * m);

            const __m128i bm1 = _mm_set1_epi8(static_cast<int8_t>(uint8_t(1u << is)));
            const __m128i bm2 = _mm_set1_epi8(static_cast<int8_t>(uint8_t(1u << (is + 1))));
            const __m128i h1_0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh_lo, bm1), zero128), bit16);
            const __m128i h1_1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh_hi, bm1), zero128), bit16);
            const __m128i h2_0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh_lo, bm2), zero128), bit16);
            const __m128i h2_1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh_hi, bm2), zero128), bit16);

            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
            const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16));
            const __m512 l0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(q0, mask_lo), h1_0)));
            const __m512 l1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(q1, mask_lo), h1_1)));
            const __m512 h0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(q0, 4), mask_lo), h2_0)));
            const __m512 h1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(q1, 4), mask_lo), h2_1)));

            acc = _mm512_fmadd_ps(_mm512_fmsub_ps(d1, l0, m1), _mm512_loadu_ps(xi + j + 0), acc);
            acc = _mm512_fmadd_ps(_mm512_fmsub_ps(d1, l1, m1), _mm512_loadu_ps(xi + j + 16), acc);
            acc = _mm512_fmadd_ps(_mm512_fmsub_ps(d2, h0, m2), _mm512_loadu_ps(xi + j + 32), acc);
            acc = _mm512_fmadd_ps(_mm512_fmsub_ps(d2, h1, m2), _mm512_loadu_ps(xi + j + 48), acc);

            q += 32;
            is += 2;
        }
    }
    return hsum_avx512(acc);
#else
    float sum = 0.0f;
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d);
        const float mn = fp16_to_fp32_inline(b[i].dmin);
        const uint8_t* q = b[i].qs;
        const uint8_t* qh = b[i].qh;
        const float* xi = x + size_t(i) * 256;
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = mn * m;
            get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = mn * m;
            float s1 = 0.0f, sx1 = 0.0f, s2 = 0.0f, sx2 = 0.0f;
            for (int l = 0; l < 32; l++) {
                const float xl = xi[j + l], xh = xi[j + 32 + l];
                const uint32_t h1 = ((uint32_t(qh[l]) >> is) & 1u) << 4;
                const uint32_t h2 = ((uint32_t(qh[l]) >> (is + 1)) & 1u) << 4;
                s1 += float((q[l] & 0xFu) | h1) * xl;
                sx1 += xl;
                s2 += float((q[l] >> 4) | h2) * xh;
                sx2 += xh;
            }
            sum += d1 * s1 - m1 * sx1 + d2 * s2 - m2 * sx2;
            q += 32;
            is += 2;
        }
    }
    return sum;
#endif
}

static float dot_iq4_xs(const BlockIq4Xs* b, const float* x, uint32_t k) {
    const uint32_t nb = k / 256;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlValues));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d);
        const uint8_t* qs = b[i].qs;
        const float* xi = x + size_t(i) * 256;
        for (int ib = 0; ib < 8; ib++) {
            const int ls = ((b[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                           (((b[i].scales_h >> (2 * ib)) & 3) << 4);
            const __m512 dl = _mm512_set1_ps(d * float(ls - 32));
            __m128i qb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
            __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qb, mask_lo));
            __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qb, 4), mask_lo));
            __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo));
            __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi));
            __m512 p = _mm512_mul_ps(f0, _mm512_loadu_ps(xi + ib * 32));
            p = _mm512_fmadd_ps(f1, _mm512_loadu_ps(xi + ib * 32 + 16), p);
            acc = _mm512_fmadd_ps(dl, p, acc);
            qs += 16;
        }
    }
    return hsum_avx512(acc);
#else
    float sum = 0.0f;
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d);
        const uint8_t* qs = b[i].qs;
        const float* xi = x + size_t(i) * 256;
        for (int ib = 0; ib < 8; ib++) {
            const int ls = ((b[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                           (((b[i].scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * float(ls - 32);
            float p = 0.0f;
            for (int j = 0; j < 16; j++) {
                p += float(kIq4NlValues[qs[j] & 0xF]) * xi[ib * 32 + j];
                p += float(kIq4NlValues[qs[j] >> 4]) * xi[ib * 32 + 16 + j];
            }
            sum += dl * p;
            qs += 16;
        }
    }
    return sum;
#endif
}

static float dot_iq4_nl(const BlockIq4Nl* b, const float* x, uint32_t k) {
    const uint32_t nb = k / 32;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlValues));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    for (uint32_t i = 0; i < nb; i++) {
        const __m512 d = _mm512_set1_ps(fp16_to_fp32_inline(b[i].d));
        __m128i qb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[i].qs));
        __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qb, mask_lo));
        __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qb, 4), mask_lo));
        __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo));
        __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi));
        __m512 p = _mm512_mul_ps(f0, _mm512_loadu_ps(x + i * 32));
        p = _mm512_fmadd_ps(f1, _mm512_loadu_ps(x + i * 32 + 16), p);
        acc = _mm512_fmadd_ps(d, p, acc);
    }
    return hsum_avx512(acc);
#else
    float sum = 0.0f;
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d);
        const uint8_t* qs = b[i].qs;
        const float* xi = x + size_t(i) * 32;
        float p = 0.0f;
        for (int j = 0; j < 16; j++) {
            p += float(kIq4NlValues[qs[j] & 0xF]) * xi[j];
            p += float(kIq4NlValues[qs[j] >> 4]) * xi[j + 16];
        }
        sum += d * p;
    }
    return sum;
#endif
}

static float dot_iq3_s(const BlockIq3S* b, const float* x, uint32_t k) {
    const uint32_t nb = k / 256;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    const __m512i sign_bit = _mm512_set1_epi32(int(0x80000000u));
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d);
        const uint8_t* qs = b[i].qs;
        const uint8_t* qh = b[i].qh;
        const uint8_t* signs = b[i].signs;
        const float* xi = x + size_t(i) * 256;
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            const uint8_t scb = b[i].scales[ib32 >> 1];
            const __m512 db1 = _mm512_set1_ps(d * float(1 + 2 * (scb & 0xF)));
            const __m512 db2 = _mm512_set1_ps(d * float(1 + 2 * (scb >> 4)));

            auto eval32 = [&](uint8_t qhb, const uint8_t* qsp, const uint8_t* sgp, const float* xp) -> __m512 {
                // First 16 elements (l=0, 1)
                uint32_t g0 = kIq3sGrid[qsp[0] | ((uint32_t(qhb) << 8) & 256u)];
                uint32_t g1 = kIq3sGrid[qsp[1] | ((uint32_t(qhb) << 7) & 256u)];
                uint32_t g2 = kIq3sGrid[qsp[2] | ((uint32_t(qhb) << 6) & 256u)];
                uint32_t g3 = kIq3sGrid[qsp[3] | ((uint32_t(qhb) << 5) & 256u)];
                __m128i v0 = _mm_set_epi32(int(g3), int(g2), int(g1), int(g0));
                __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v0));
                __mmask16 m0 = __mmask16(uint16_t(sgp[0]) | (uint16_t(sgp[1]) << 8));
                __m512i x0i = _mm512_castps_si512(_mm512_loadu_ps(xp));
                __m512 x0s = _mm512_castsi512_ps(_mm512_mask_xor_epi32(x0i, m0, x0i, sign_bit));
                __m512 p = _mm512_mul_ps(f0, x0s);

                // Second 16 elements (l=2, 3)
                uint32_t g4 = kIq3sGrid[qsp[4] | ((uint32_t(qhb) << 4) & 256u)];
                uint32_t g5 = kIq3sGrid[qsp[5] | ((uint32_t(qhb) << 3) & 256u)];
                uint32_t g6 = kIq3sGrid[qsp[6] | ((uint32_t(qhb) << 2) & 256u)];
                uint32_t g7 = kIq3sGrid[qsp[7] | ((uint32_t(qhb) << 1) & 256u)];
                __m128i v1 = _mm_set_epi32(int(g7), int(g6), int(g5), int(g4));
                __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v1));
                __mmask16 m1 = __mmask16(uint16_t(sgp[2]) | (uint16_t(sgp[3]) << 8));
                __m512i x1i = _mm512_castps_si512(_mm512_loadu_ps(xp + 16));
                __m512 x1s = _mm512_castsi512_ps(_mm512_mask_xor_epi32(x1i, m1, x1i, sign_bit));
                return _mm512_fmadd_ps(f1, x1s, p);
            };

            acc = _mm512_fmadd_ps(db1, eval32(qh[0], qs, signs, xi), acc);
            acc = _mm512_fmadd_ps(db2, eval32(qh[1], qs + 8, signs + 4, xi + 32), acc);
            qh += 2;
            qs += 16;
            signs += 8;
            xi += 64;
        }
    }
    return hsum_avx512(acc);
#else
    float sum = 0.0f;
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d);
        const uint8_t* qs = b[i].qs;
        const uint8_t* qh = b[i].qh;
        const uint8_t* signs = b[i].signs;
        const float* xi = x + size_t(i) * 256;
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            const float db1 = d * float(1 + 2 * (b[i].scales[ib32 / 2] & 0xF));
            const float db2 = d * float(1 + 2 * (b[i].scales[ib32 / 2] >> 4));
            float p1 = 0.0f;
            for (int l = 0; l < 4; l++) {
                const uint32_t g1 = kIq3sGrid[qs[2 * l + 0] | ((uint32_t(qh[0]) << (8 - 2 * l)) & 256u)];
                const uint32_t g2 = kIq3sGrid[qs[2 * l + 1] | ((uint32_t(qh[0]) << (7 - 2 * l)) & 256u)];
                const uint8_t sg = signs[l];
                const float* xl = xi + l * 8;
                p1 += ((sg & 0x01u) ? -xl[0] : xl[0]) * float((g1 >> 0) & 0xFFu);
                p1 += ((sg & 0x02u) ? -xl[1] : xl[1]) * float((g1 >> 8) & 0xFFu);
                p1 += ((sg & 0x04u) ? -xl[2] : xl[2]) * float((g1 >> 16) & 0xFFu);
                p1 += ((sg & 0x08u) ? -xl[3] : xl[3]) * float((g1 >> 24) & 0xFFu);
                p1 += ((sg & 0x10u) ? -xl[4] : xl[4]) * float((g2 >> 0) & 0xFFu);
                p1 += ((sg & 0x20u) ? -xl[5] : xl[5]) * float((g2 >> 8) & 0xFFu);
                p1 += ((sg & 0x40u) ? -xl[6] : xl[6]) * float((g2 >> 16) & 0xFFu);
                p1 += ((sg & 0x80u) ? -xl[7] : xl[7]) * float((g2 >> 24) & 0xFFu);
            }
            sum += db1 * p1;
            qs += 8;
            signs += 4;
            xi += 32;
            float p2 = 0.0f;
            for (int l = 0; l < 4; l++) {
                const uint32_t g1 = kIq3sGrid[qs[2 * l + 0] | ((uint32_t(qh[1]) << (8 - 2 * l)) & 256u)];
                const uint32_t g2 = kIq3sGrid[qs[2 * l + 1] | ((uint32_t(qh[1]) << (7 - 2 * l)) & 256u)];
                const uint8_t sg = signs[l];
                const float* xl = xi + l * 8;
                p2 += ((sg & 0x01u) ? -xl[0] : xl[0]) * float((g1 >> 0) & 0xFFu);
                p2 += ((sg & 0x02u) ? -xl[1] : xl[1]) * float((g1 >> 8) & 0xFFu);
                p2 += ((sg & 0x04u) ? -xl[2] : xl[2]) * float((g1 >> 16) & 0xFFu);
                p2 += ((sg & 0x08u) ? -xl[3] : xl[3]) * float((g1 >> 24) & 0xFFu);
                p2 += ((sg & 0x10u) ? -xl[4] : xl[4]) * float((g2 >> 0) & 0xFFu);
                p2 += ((sg & 0x20u) ? -xl[5] : xl[5]) * float((g2 >> 8) & 0xFFu);
                p2 += ((sg & 0x40u) ? -xl[6] : xl[6]) * float((g2 >> 16) & 0xFFu);
                p2 += ((sg & 0x80u) ? -xl[7] : xl[7]) * float((g2 >> 24) & 0xFFu);
            }
            sum += db2 * p2;
            qh += 2;
            qs += 8;
            signs += 4;
            xi += 32;
        }
    }
    return sum;
#endif
}

static float dot_q6_k(const BlockQ6_K* b, const float* x, uint32_t k) {
    const uint32_t nb = k / 256;
    float sum = 0.0f;
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d);
        const uint8_t* ql = b[i].ql;
        const uint8_t* qh = b[i].qh;
        const int8_t* sc = b[i].scales;
        const float* xi = x + size_t(i) * 256;
        float bsum = 0.0f;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                const int q1 = int((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = int((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                bsum += sc[is + 0] * q1 * xi[n + l + 0];
                bsum += sc[is + 2] * q2 * xi[n + l + 32];
                bsum += sc[is + 4] * q3 * xi[n + l + 64];
                bsum += sc[is + 6] * q4 * xi[n + l + 96];
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        sum += d * bsum;
    }
    return sum;
}

float vec_dot_q(uint32_t ggml_type, const void* w_row, const float* x, uint32_t k) {
    switch (ggml_type) {
        case GGML_F32:
            return dot_f32_simd(static_cast<const float*>(w_row), x, k);
        case GGML_F16: {
            const auto* s = static_cast<const uint16_t*>(w_row);
            float sum = 0.0f;
            for (uint32_t i = 0; i < k; i++) sum += fp16_to_fp32_inline(s[i]) * x[i];
            return sum;
        }
        case GGML_BF16: {
            const auto* s = static_cast<const uint16_t*>(w_row);
            float sum = 0.0f;
            for (uint32_t i = 0; i < k; i++) sum += bf16_to_fp32_inline(s[i]) * x[i];
            return sum;
        }
        case GGML_Q8_0:
            return dot_q8_0(static_cast<const BlockQ8_0*>(w_row), x, k);
        case GGML_Q4_K:
            return dot_q4_k(static_cast<const BlockQ4_K*>(w_row), x, k);
        case GGML_Q5_K:
            return dot_q5_k(static_cast<const BlockQ5_K*>(w_row), x, k);
        case GGML_Q6_K:
            return dot_q6_k(static_cast<const BlockQ6_K*>(w_row), x, k);
        case GGML_IQ4_NL:
            return dot_iq4_nl(static_cast<const BlockIq4Nl*>(w_row), x, k);
        case GGML_IQ4_XS:
            return dot_iq4_xs(static_cast<const BlockIq4Xs*>(w_row), x, k);
        case GGML_IQ3_S:
            return dot_iq3_s(static_cast<const BlockIq3S*>(w_row), x, k);
        default:
            F8_CHECK(false, "vec_dot_q: unsupported ggml_type");
            return 0.0f;
    }
}

void gemv_q(uint32_t ggml_type, const void* W, const float* x, float* y,
            uint32_t out_rows, uint32_t in_cols, ThreadPool* pool) {
    const size_t stride = row_nbytes(ggml_type, in_cols);
    const auto* base = static_cast<const uint8_t*>(W);
    auto run = [&](uint32_t b, uint32_t e) {
        for (uint32_t r = b; r < e; r++) {
            y[r] = vec_dot_q(ggml_type, base + size_t(r) * stride, x, in_cols);
        }
    };
    if (pool && pool->size() > 1 && out_rows >= 32) {
        pool->parallel_range(out_rows, run);
    } else {
        run(0, out_rows);
    }
}


}  // namespace f8
