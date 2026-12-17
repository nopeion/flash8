#include "ops/cpu/quant.hpp"

#include "core/common.hpp"
#include "format/gguf.hpp"
#include "ops/cpu/basic.hpp"

#include <cmath>
#include <cstring>

#if defined(__AVX2__) || defined(__AVX512F__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(_M_AMD64)))
#include <immintrin.h>
#endif

namespace f8 {

// ---- Lookup tables (exact ggml-common.h bit-for-bit) ------------------------

const int8_t kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

// Unsigned offset LUT (kIq4NlValues + 128) for 2x faster AVX-512 VNNI _mm512_dpbusd_epi32!
static const uint8_t kIq4NlUnsigned[16] = {
      1,  24,  45,  63,  79,  93, 106, 118,
    129, 141, 153, 166, 181, 197, 217, 241,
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

static inline float bf16_to_fp32_inline(uint16_t b) {
    uint32_t bits = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

float bf16_to_fp32(uint16_t b) { return bf16_to_fp32_inline(b); }

size_t row_nbytes(uint32_t ggml_type, uint32_t k) {
    const TypeLayout* lay = ggml_layout(ggml_type);
    F8_CHECK(lay != nullptr, "quant: unknown ggml_type");
    F8_CHECK((k % lay->block_size) == 0, "quant: k not a multiple of block_size");
    return (size_t(k) / lay->block_size) * lay->type_size;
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

// ---- Fast Q8_K quantized-activation integer SIMD dot products (AVX-512) -----

struct BlockQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};

static void quantize_row_q8_k(const float* x, BlockQ8K* out, uint32_t k) {
    const uint32_t nb = k >> 8;
    for (uint32_t i = 0; i < nb; i++) {
        const float* xi = x + size_t(i) * 256;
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
            out[i].d = 0.0f;
            std::memset(out[i].qs, 0, 256);
            std::memset(out[i].bsums, 0, sizeof(out[i].bsums));
            continue;
        }
        const float iscale = 127.0f / amax;
        out[i].d = amax / 127.0f;
#if defined(__AVX512F__)
        const __m512 vis = _mm512_set1_ps(iscale);
        for (int g = 0; g < 16; g++) {
            __m512i q32 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xi + g * 16), vis));
            out[i].bsums[g] = int16_t(_mm512_reduce_add_epi32(q32));
            __m128i q8 = _mm512_cvtsepi32_epi8(q32);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out[i].qs + g * 16), q8);
        }
#else
        for (int g = 0; g < 16; g++) {
            int s = 0;
            for (int j = 0; j < 16; j++) {
                int q = int(std::lround(xi[g * 16 + j] * iscale));
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                out[i].qs[g * 16 + j] = int8_t(q);
                s += q;
            }
            out[i].bsums[g] = int16_t(s);
        }
#endif
    }
}

#if defined(__AVX512F__) && defined(__AVX512BW__)

static inline float dot_q4_k_q8_k(const BlockQ4_K* __restrict b, const BlockQ8K* __restrict q8, uint32_t k) {
    const uint32_t nb = k >> 8;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    float sumf = 0.0f;
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d) * q8[i].d;
        const float dmin = fp16_to_fp32_inline(b[i].dmin) * q8[i].d;
        const uint8_t* qs = b[i].qs;
        const int8_t* xq = q8[i].qs;
        const int16_t* bs = q8[i].bsums;

        int32_t sum_min = 0;
        __m512i sum_acc = _mm512_setzero_si512();
        int is = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t s1, m1, s2, m2;
            get_scale_min_k4(is + 0, b[i].scales, &s1, &m1);
            get_scale_min_k4(is + 1, b[i].scales, &s2, &m2);
            sum_min += int32_t(m1) * (int32_t(bs[is * 2 + 0]) + int32_t(bs[is * 2 + 1]));
            sum_min += int32_t(m2) * (int32_t(bs[is * 2 + 2]) + int32_t(bs[is * 2 + 3]));

            __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
            __m256i ql = _mm256_and_si256(qb, mask_lo);
            __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo);

            __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(ql), qh, 1);
            __m512i x01 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq));
            __m512i p32 = _mm512_dpbusd_epi32(zero, w01, x01);

            __m512i scv = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(s1)),
                                             _mm256_set1_epi32(s2), 1);
            sum_acc = _mm512_add_epi32(sum_acc, _mm512_mullo_epi32(p32, scv));

            qs += 32;
            xq += 64;
            is += 2;
        }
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
            __m512i p32 = _mm512_dpbusd_epi32(zero, w64, x64);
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

static inline float dot_iq3_s_q8_k(const BlockIq3S* __restrict b, const BlockQ8K* __restrict q8, uint32_t k) {
    const uint32_t nb = k >> 8;
    const __m256i zero256 = _mm256_setzero_si256();
    float sumf = 0.0f;
    for (uint32_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_inline(b[i].d) * q8[i].d;
        const uint8_t* qs = b[i].qs;
        const uint8_t* qh = b[i].qh;
        const uint8_t* signs = b[i].signs;
        const int8_t* xq = q8[i].qs;
        __m256i sum_acc = zero256;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            const uint8_t scb = b[i].scales[ib32 >> 1];
            const int32_t sc = 1 + 2 * ((ib32 & 1) ? (scb >> 4) : (scb & 0xF));
            const uint32_t qhb = qh[ib32];
            __m256i g = _mm256_set_epi32(
                int(kIq3sGrid[qs[7] | ((qhb << 1) & 256u)]),
                int(kIq3sGrid[qs[6] | ((qhb << 2) & 256u)]),
                int(kIq3sGrid[qs[5] | ((qhb << 3) & 256u)]),
                int(kIq3sGrid[qs[4] | ((qhb << 4) & 256u)]),
                int(kIq3sGrid[qs[3] | ((qhb << 5) & 256u)]),
                int(kIq3sGrid[qs[2] | ((qhb << 6) & 256u)]),
                int(kIq3sGrid[qs[1] | ((qhb << 7) & 256u)]),
                int(kIq3sGrid[qs[0] | ((qhb << 8) & 256u)]));
            uint32_t sm32;
            std::memcpy(&sm32, signs, 4);
            __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
            x = _mm256_mask_sub_epi8(x, __mmask32(sm32), zero256, x);
            __m256i p = _mm256_dpbusd_epi32(zero256, g, x);
            sum_acc = _mm256_add_epi32(sum_acc, _mm256_mullo_epi32(p, _mm256_set1_epi32(sc)));
            qs += 8;
            signs += 4;
            xq += 32;
        }
        __m128i lo = _mm256_castsi256_si128(sum_acc);
        __m128i hi = _mm256_extracti128_si256(sum_acc, 1);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        sumf += d * float(_mm_cvtsi128_si32(s));
    }
    return sumf;
}

static inline float vec_dot_q_q8k(uint32_t ggml_type, const void* w_row,
                                  const BlockQ8K* x_q8, const float* x_f32, uint32_t k) {
    switch (ggml_type) {
        case GGML_Q4_K:   return dot_q4_k_q8_k(static_cast<const BlockQ4_K*>(w_row), x_q8, k);
        case GGML_IQ4_XS: return dot_iq4_xs_q8_k(static_cast<const BlockIq4Xs*>(w_row), x_q8, k);
        case GGML_IQ3_S:  return dot_iq3_s_q8_k(static_cast<const BlockIq3S*>(w_row), x_q8, k);
        default:          return vec_dot_q(ggml_type, w_row, x_f32, k);
    }
}

#endif

void moe_cpu_experts_fused(
    const uint32_t* expert_ids, const float* weights, uint32_t n_exp,
    const void* gate_exps, uint32_t gate_type,
    const void* up_exps, uint32_t up_type,
    const void* down_exps, uint32_t down_type,
    const float* x, float* y_out, uint32_t hidden, uint32_t ff,
    float* act_buf, ThreadPool* pool, bool accumulate) {
    if (n_exp == 0) {
        if (!accumulate) std::memset(y_out, 0, size_t(hidden) * sizeof(float));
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
    // Quantize input x[hidden] once to Q8_K (~0.8 us) for 512-bit integer SIMD!
    BlockQ8K x_q8[16];  // up to hidden=4096
    quantize_row_q8_k(x, x_q8, hidden);

    // Phase 1: gate + up + silu*up in 32-row contiguous DRAM bursts (avoids 300 MB row ping-pong!).
    const uint32_t total_ff = n_exp * ff;
    auto run_gu = [&](uint32_t b, uint32_t e) {
        float g_buf[32];
        uint32_t idx = b;
        while (idx < e) {
            const uint32_t ei = idx / ff;
            const uint32_t r0 = idx % ff;
            const uint32_t r_end = std::min(ff, r0 + (e - idx));
            const size_t eid = expert_ids[ei];
            const uint8_t* gp = g_base + eid * g_exp;
            const uint8_t* up = u_base + eid * u_exp;
            float* dst = act_buf + size_t(ei) * ff;
            for (uint32_t rs = r0; rs < r_end; rs += 32) {
                const uint32_t re = std::min(r_end, rs + 32);
                const uint32_t cnt = re - rs;
                for (uint32_t k = 0; k < cnt; k++) {
                    g_buf[k] = vec_dot_q_q8k(gate_type, gp + size_t(rs + k) * g_row, x_q8, x, hidden);
                }
                for (uint32_t k = 0; k < cnt; k++) {
                    const float u = vec_dot_q_q8k(up_type, up + size_t(rs + k) * u_row, x_q8, x, hidden);
                    dst[rs + k] = silu(g_buf[k]) * u;
                }
            }
            idx += (r_end - r0);
        }
    };
    if (pool && pool->size() > 1) pool->parallel_range(total_ff, run_gu);
    else run_gu(0, total_ff);

    // Quantize each expert's hidden activation [ff=512] to Q8_K (2 blocks each!)
    BlockQ8K act_q8[8 * 4];  // up to 8 experts * ff=1024
    const uint32_t ff_nb = ff >> 8;
    for (uint32_t ei = 0; ei < n_exp; ei++) {
        quantize_row_q8_k(act_buf + size_t(ei) * ff, act_q8 + ei * ff_nb, ff);
    }

    // Phase 2: DRAM-sequential down projection tiled per expert (64 rows at a time)
    auto run_down = [&](uint32_t b, uint32_t e) {
        if (!accumulate) std::memset(y_out + b, 0, size_t(e - b) * sizeof(float));
        for (uint32_t ei = 0; ei < n_exp; ei++) {
            const size_t eid = expert_ids[ei];
            const float w = weights[ei];
            const uint8_t* dp = d_base + eid * d_exp;
            const BlockQ8K* aq = act_q8 + ei * ff_nb;
            const float* af = act_buf + size_t(ei) * ff;
            for (uint32_t r = b; r < e; r++) {
                y_out[r] += w * vec_dot_q_q8k(down_type, dp + size_t(r) * d_row, aq, af, ff);
            }
        }
    };
    if (pool && pool->size() > 1) pool->parallel_range(hidden, run_down);
    else run_down(0, hidden);
#else
    // Phase 1: gate + up + silu*up across all (expert, row) pairs in one dispatch.
    const uint32_t total_ff = n_exp * ff;
    auto run_gu = [&](uint32_t b, uint32_t e) {
        for (uint32_t idx = b; idx < e; idx++) {
            const uint32_t ei = idx / ff;
            const uint32_t r = idx % ff;
            const size_t eid = expert_ids[ei];
            const float g = vec_dot_q(gate_type, g_base + eid * g_exp + size_t(r) * g_row, x, hidden);
            const float u = vec_dot_q(up_type, u_base + eid * u_exp + size_t(r) * u_row, x, hidden);
            act_buf[idx] = silu(g) * u;
        }
    };
    if (pool && pool->size() > 1) pool->parallel_range(total_ff, run_gu);
    else run_gu(0, total_ff);

    // Phase 2: down projection summed across all n_exp experts per output row.
    auto run_down = [&](uint32_t b, uint32_t e) {
        for (uint32_t r = b; r < e; r++) {
            float acc = accumulate ? y_out[r] : 0.0f;
            for (uint32_t ei = 0; ei < n_exp; ei++) {
                const size_t eid = expert_ids[ei];
                const float v = vec_dot_q(down_type, d_base + eid * d_exp + size_t(r) * d_row,
                                          act_buf + size_t(ei) * ff, ff);
                acc += weights[ei] * v;
            }
            y_out[r] = acc;
        }
    };
    if (pool && pool->size() > 1) pool->parallel_range(hidden, run_down);
    else run_down(0, hidden);
#endif
}

// ---- Multi-token (templated M = 2, 3, 4) AVX-512BW Q8_K dot products --------
// Templating M ensures `sum_acc[M]` stays 100% in ZMM registers with zero stack spills!
#if defined(__AVX512F__) && defined(__AVX512BW__)

template <uint32_t M>
static inline void dot_q4_k_q8_k_t(const BlockQ4_K* __restrict b,
                                   const BlockQ8K* const* q8_ptrs,
                                   uint32_t k, float* out) {
    const uint32_t nb = k >> 8;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m512i ones16 = _mm512_set1_epi16(1);
    float accf[M] = {};
    for (uint32_t i = 0; i < nb; i++) {
        const float wd = fp16_to_fp32_inline(b[i].d);
        const float wdmin = fp16_to_fp32_inline(b[i].dmin);
        const uint8_t* qs = b[i].qs;
        int32_t sum_min[M] = {};
        __m512i sum_acc[M];
        for (uint32_t t = 0; t < M; t++) sum_acc[t] = _mm512_setzero_si512();
        int is = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t s1, m1, s2, m2;
            get_scale_min_k4(is + 0, b[i].scales, &s1, &m1);
            get_scale_min_k4(is + 1, b[i].scales, &s2, &m2);
            __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
            __m256i ql = _mm256_and_si256(qb, mask_lo);
            __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo);
            __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(ql), qh, 1);
            __m512i scv = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(s1)),
                                             _mm256_set1_epi32(s2), 1);
            for (uint32_t t = 0; t < M; t++) {
                const int16_t* bs = q8_ptrs[t][i].bsums;
                sum_min[t] += int32_t(m1) * (int32_t(bs[is * 2 + 0]) + int32_t(bs[is * 2 + 1])) +
                              int32_t(m2) * (int32_t(bs[is * 2 + 2]) + int32_t(bs[is * 2 + 3]));
                __m512i x01 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q8_ptrs[t][i].qs + j * 64));
                __m512i p32 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w01, x01);
                sum_acc[t] = _mm512_add_epi32(sum_acc[t], _mm512_mullo_epi32(p32, scv));
            }
            qs += 32;
            is += 2;
        }
        for (uint32_t t = 0; t < M; t++) {
            const float xd = q8_ptrs[t][i].d;
            accf[t] += (wd * xd) * float(_mm512_reduce_add_epi32(sum_acc[t])) -
                       (wdmin * xd) * float(sum_min[t]);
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
                __m512i p32 = _mm512_dpbusd_epi32(zero, w64, x64);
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

template <uint32_t M>
static inline void dot_iq3_s_q8_k_t(const BlockIq3S* __restrict b,
                                    const BlockQ8K* const* q8_ptrs,
                                    uint32_t k, float* out) {
    const uint32_t nb = k >> 8;
    const __m256i zero256 = _mm256_setzero_si256();
    float accf[M] = {};
    for (uint32_t i = 0; i < nb; i++) {
        const float wd = fp16_to_fp32_inline(b[i].d);
        const uint8_t* qs = b[i].qs;
        const uint8_t* qh = b[i].qh;
        const uint8_t* signs = b[i].signs;
        __m256i sum_acc[M];
        for (uint32_t t = 0; t < M; t++) sum_acc[t] = zero256;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            const uint8_t scb = b[i].scales[ib32 >> 1];
            const int32_t sc = 1 + 2 * ((ib32 & 1) ? (scb >> 4) : (scb & 0xF));
            const uint32_t qhb = qh[ib32];
            __m256i g = _mm256_set_epi32(
                int(kIq3sGrid[qs[7] | ((qhb << 1) & 256u)]),
                int(kIq3sGrid[qs[6] | ((qhb << 2) & 256u)]),
                int(kIq3sGrid[qs[5] | ((qhb << 3) & 256u)]),
                int(kIq3sGrid[qs[4] | ((qhb << 4) & 256u)]),
                int(kIq3sGrid[qs[3] | ((qhb << 5) & 256u)]),
                int(kIq3sGrid[qs[2] | ((qhb << 6) & 256u)]),
                int(kIq3sGrid[qs[1] | ((qhb << 7) & 256u)]),
                int(kIq3sGrid[qs[0] | ((qhb << 8) & 256u)]));
            uint32_t sm32;
            std::memcpy(&sm32, signs, 4);
            const __mmask32 smask = __mmask32(sm32);
            const __m256i scv = _mm256_set1_epi32(sc);
            for (uint32_t t = 0; t < M; t++) {
                __m256i x = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(q8_ptrs[t][i].qs + ib32 * 32));
                x = _mm256_mask_sub_epi8(x, smask, zero256, x);
                __m256i p = _mm256_dpbusd_epi32(zero256, g, x);
                sum_acc[t] = _mm256_add_epi32(sum_acc[t], _mm256_mullo_epi32(p, scv));
            }
            qs += 8;
            signs += 4;
        }
        for (uint32_t t = 0; t < M; t++) {
            __m128i lo = _mm256_castsi256_si128(sum_acc[t]);
            __m128i hi = _mm256_extracti128_si256(sum_acc[t], 1);
            __m128i s = _mm_add_epi32(lo, hi);
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            accf[t] += (wd * q8_ptrs[t][i].d) * float(_mm_cvtsi128_si32(s));
        }
    }
    for (uint32_t t = 0; t < M; t++) out[t] = accf[t];
}

static inline void vec_dot_q_q8k_m(uint32_t ggml_type, const void* w_row,
                                   const BlockQ8K* const* x_q8, const float* const* x_f32,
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

// ---- Packed 4x4 AVX-512 VNNI Prefill Micro-Kernels (IQ3_S, IQ4_XS, Q4_K) ----
// Reads and dequantizes each expert weight row ONCE across ALL `cnt` tokens routed
// to that expert (eliminating redundant DRAM reads & LUT lookups during prefill!).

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

struct PackedQ8K {
    uint32_t cnt = 0, nb = 0;
    std::vector<uint8_t> xu8;   // [nb][cnt][256] = qs ^ 0x80 (for IQ3_S signed weights)
    std::vector<int8_t> xi8;    // [nb][cnt][256] = qs (for IQ4_XS & Q4_K unsigned weights)
    std::vector<float> xd;      // [nb][cnt]
    std::vector<int16_t> xbs8;  // [nb][cnt][8] = pairs of bsums per 32-elem sub-block

    void pack_u8(const BlockQ8K* x_all, const uint32_t* tok_ids, uint32_t n_cnt, uint32_t n_nb) {
        cnt = n_cnt; nb = n_nb;
        const size_t qsz = size_t(nb) * cnt * 256;
        if (xu8.size() < qsz) xu8.resize(qsz);
        if (xd.size() < size_t(nb) * cnt) xd.resize(size_t(nb) * cnt);
        const __m512i c128 = _mm512_set1_epi8(char(0x80));
        for (uint32_t c = 0; c < cnt; c++) {
            const BlockQ8K* src = x_all + size_t(tok_ids ? tok_ids[c] : c) * nb;
            for (uint32_t i = 0; i < nb; i++) {
                xd[size_t(i) * cnt + c] = src[i].d;
                const int8_t* sq = src[i].qs;
                uint8_t* du = xu8.data() + (size_t(i) * cnt + c) * 256;
                for (int j = 0; j < 256; j += 64) {
                    __m512i v = _mm512_loadu_si512(sq + j);
                    _mm512_storeu_si512(du + j, _mm512_xor_si512(v, c128));
                }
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
                                      const PackedQ8K& px, float* __restrict out4) {
    const uint32_t cnt = px.cnt, nb = px.nb;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones_u8 = _mm512_set1_epi8(1);
    std::memset(out4, 0, size_t(4) * cnt * sizeof(float));

    for (uint32_t i = 0; i < nb; i++) {
        alignas(64) int8_t wbuf[4][256];
        alignas(64) __m512i scv_buf[4][4];
        float wd[4];
        int32_t wbias[4];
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
                const uint32_t qh0 = qh[0], qh1 = qh[1];
                uint64_t p0 = uint64_t(kIq3sGrid[qs[0]  | ((qh0 << 8) & 256u)]) | (uint64_t(kIq3sGrid[qs[1]  | ((qh0 << 7) & 256u)]) << 32);
                uint64_t p1 = uint64_t(kIq3sGrid[qs[2]  | ((qh0 << 6) & 256u)]) | (uint64_t(kIq3sGrid[qs[3]  | ((qh0 << 5) & 256u)]) << 32);
                uint64_t p2 = uint64_t(kIq3sGrid[qs[4]  | ((qh0 << 4) & 256u)]) | (uint64_t(kIq3sGrid[qs[5]  | ((qh0 << 3) & 256u)]) << 32);
                uint64_t p3 = uint64_t(kIq3sGrid[qs[6]  | ((qh0 << 2) & 256u)]) | (uint64_t(kIq3sGrid[qs[7]  | ((qh0 << 1) & 256u)]) << 32);
                uint64_t p4 = uint64_t(kIq3sGrid[qs[8]  | ((qh1 << 8) & 256u)]) | (uint64_t(kIq3sGrid[qs[9]  | ((qh1 << 7) & 256u)]) << 32);
                uint64_t p5 = uint64_t(kIq3sGrid[qs[10] | ((qh1 << 6) & 256u)]) | (uint64_t(kIq3sGrid[qs[11] | ((qh1 << 5) & 256u)]) << 32);
                uint64_t p6 = uint64_t(kIq3sGrid[qs[12] | ((qh1 << 4) & 256u)]) | (uint64_t(kIq3sGrid[qs[13] | ((qh1 << 3) & 256u)]) << 32);
                uint64_t p7 = uint64_t(kIq3sGrid[qs[14] | ((qh1 << 2) & 256u)]) | (uint64_t(kIq3sGrid[qs[15] | ((qh1 << 1) & 256u)]) << 32);
                __m512i g64 = _mm512_set_epi64(p7, p6, p5, p4, p3, p2, p1, p0);
                uint64_t sm64;
                std::memcpy(&sm64, signs, 8);
                __m512i w64 = _mm512_mask_sub_epi8(g64, __mmask64(sm64), zero, g64);
                _mm512_store_si512(wbuf[r] + ib * 64, w64);
                wb_acc = _mm512_add_epi32(wb_acc, _mm512_madd_epi16(_mm512_maddubs_epi16(ones_u8, w64), scv));
                qs += 16; qh += 2; signs += 8;
            }
            wbias[r] = 128 * _mm512_reduce_add_epi32(wb_acc);
        }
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
                                       const PackedQ8K& px, float* __restrict out4) {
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
                a00 = _mm512_add_epi32(a00, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx0), sc));
                a01 = _mm512_add_epi32(a01, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx1), sc));
                a02 = _mm512_add_epi32(a02, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx2), sc));
                a03 = _mm512_add_epi32(a03, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx3), sc));

                vw = _mm512_load_si512(wbuf[1] + g * 64); sc = scv_buf[1][g];
                a10 = _mm512_add_epi32(a10, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx0), sc));
                a11 = _mm512_add_epi32(a11, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx1), sc));
                a12 = _mm512_add_epi32(a12, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx2), sc));
                a13 = _mm512_add_epi32(a13, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx3), sc));

                vw = _mm512_load_si512(wbuf[2] + g * 64); sc = scv_buf[2][g];
                a20 = _mm512_add_epi32(a20, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx0), sc));
                a21 = _mm512_add_epi32(a21, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx1), sc));
                a22 = _mm512_add_epi32(a22, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx2), sc));
                a23 = _mm512_add_epi32(a23, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx3), sc));

                vw = _mm512_load_si512(wbuf[3] + g * 64); sc = scv_buf[3][g];
                a30 = _mm512_add_epi32(a30, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx0), sc));
                a31 = _mm512_add_epi32(a31, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx1), sc));
                a32 = _mm512_add_epi32(a32, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx2), sc));
                a33 = _mm512_add_epi32(a33, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, vw, vx3), sc));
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
                r0 = _mm512_add_epi32(r0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, _mm512_load_si512(wbuf[0] + g * 64), vx0), scv_buf[0][g]));
                r1 = _mm512_add_epi32(r1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, _mm512_load_si512(wbuf[1] + g * 64), vx0), scv_buf[1][g]));
                r2 = _mm512_add_epi32(r2, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, _mm512_load_si512(wbuf[2] + g * 64), vx0), scv_buf[2][g]));
                r3 = _mm512_add_epi32(r3, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, _mm512_load_si512(wbuf[3] + g * 64), vx0), scv_buf[3][g]));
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
                                     const PackedQ8K& px, float* __restrict out4) {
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
            for (int g = 0; g < 4; g++) {
                uint8_t s0, m0, s1, m1;
                get_scale_min_k4(g * 2 + 0, blk.scales, &s0, &m0);
                get_scale_min_k4(g * 2 + 1, blk.scales, &s1, &m1);
                mn16[r][g * 2 + 0] = int16_t(m0);
                mn16[r][g * 2 + 1] = int16_t(m1);
                scv_buf[r][g] = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi16(int16_t(s0))),
                    _mm256_set1_epi16(int16_t(s1)), 1);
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

static inline bool supports_vnni_4x4(uint32_t t) {
    return t == GGML_IQ3_S || t == GGML_IQ4_XS || t == GGML_Q4_K;
}

#endif

void moe_cpu_experts_batch(
    const CpuMoeTask* tasks, uint32_t n_tasks, uint32_t B,
    const void* gate_exps, uint32_t gate_type,
    const void* up_exps, uint32_t up_type,
    const void* down_exps, uint32_t down_type,
    const float* X, float* Y_out, uint32_t hidden, uint32_t ff,
    ThreadPool* pool) {
    std::memset(Y_out, 0, size_t(B) * hidden * sizeof(float));
    if (n_tasks == 0 || B == 0) return;

    const size_t g_row = row_nbytes(gate_type, hidden);
    const size_t u_row = row_nbytes(up_type, hidden);
    const size_t d_row = row_nbytes(down_type, ff);
    const size_t g_exp = g_row * ff;
    const size_t u_exp = u_row * ff;
    const size_t d_exp = d_row * hidden;
    const auto* g_base = static_cast<const uint8_t*>(gate_exps);
    const auto* u_base = static_cast<const uint8_t*>(up_exps);
    const auto* d_base = static_cast<const uint8_t*>(down_exps);

    // 1. Bucket tasks by expert_id into CSR
    uint32_t counts[256] = {};
    for (uint32_t i = 0; i < n_tasks; i++) counts[tasks[i].expert_id]++;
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

#if defined(__AVX512F__) && defined(__AVX512BW__)
    const uint32_t h_nb = hidden >> 8;
    const uint32_t f_nb = ff >> 8;
    static std::vector<BlockQ8K> x_q8;
    if (x_q8.size() < size_t(B) * h_nb) x_q8.resize(size_t(B) * h_nb);
    if (pool && pool->size() > 1 && B >= 8) {
        pool->parallel_range(B, [&](uint32_t b0, uint32_t b1) {
            for (uint32_t t = b0; t < b1; t++)
                quantize_row_q8_k(X + size_t(t) * hidden, x_q8.data() + size_t(t) * h_nb, hidden);
        });
    } else {
        for (uint32_t t = 0; t < B; t++)
            quantize_row_q8_k(X + size_t(t) * hidden, x_q8.data() + size_t(t) * h_nb, hidden);
    }

    const uint32_t nt = (pool && pool->size() > 1) ? pool->size() : 1;
    if (n_active_e >= 2 * nt && nt > 1) {
        // Large-batch prefill path: reuse persistent TLS buffer (zero VirtualAlloc per layer!)
        static std::vector<float> y_tls;
        const size_t per_t = size_t(B) * hidden;
        if (y_tls.size() < size_t(nt) * per_t) y_tls.resize(size_t(nt) * per_t);

        const bool fast_gu = ((ff & 3u) == 0) && ((hidden & 255u) == 0) &&
                             supports_vnni_4x4(gate_type) && supports_vnni_4x4(up_type);
        const bool fast_down = ((hidden & 3u) == 0) && ((ff & 255u) == 0) &&
                               supports_vnni_4x4(down_type);

        pool->parallel_for_threads([&](uint32_t tid, uint32_t n_threads) {
            float* yt = y_tls.data() + size_t(tid) * per_t;
            std::memset(yt, 0, per_t * sizeof(float));
            thread_local std::vector<float> act_f, g4, u4, d4;
            thread_local std::vector<BlockQ8K> act_q;
            thread_local PackedQ8K px_in3, px_in4, px_act3, px_act4;
            for (uint32_t ai = tid; ai < n_active_e; ai += n_threads) {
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
                    if (gate_type == GGML_IQ3_S || up_type == GGML_IQ3_S)
                        px_in3.pack_u8(x_q8.data(), tok_list.data() + p0, cnt, h_nb);
                    if (gate_type != GGML_IQ3_S || up_type != GGML_IQ3_S)
                        px_in4.pack_i8(x_q8.data(), tok_list.data() + p0, cnt, h_nb);

                    for (uint32_t r = 0; r < ff; r += 4) {
                        if (gate_type == GGML_IQ3_S)
                            gemm_4x4_iq3s_vnni(reinterpret_cast<const BlockIq3S*>(gp + size_t(r) * g_row), g_row, px_in3, g4.data());
                        else if (gate_type == GGML_IQ4_XS)
                            gemm_4x4_iq4xs_vnni(reinterpret_cast<const BlockIq4Xs*>(gp + size_t(r) * g_row), g_row, px_in4, g4.data());
                        else
                            gemm_4x4_q4k_vnni(reinterpret_cast<const BlockQ4_K*>(gp + size_t(r) * g_row), g_row, px_in4, g4.data());

                        if (up_type == GGML_IQ3_S)
                            gemm_4x4_iq3s_vnni(reinterpret_cast<const BlockIq3S*>(up + size_t(r) * u_row), u_row, px_in3, u4.data());
                        else if (up_type == GGML_IQ4_XS)
                            gemm_4x4_iq4xs_vnni(reinterpret_cast<const BlockIq4Xs*>(up + size_t(r) * u_row), u_row, px_in4, u4.data());
                        else
                            gemm_4x4_q4k_vnni(reinterpret_cast<const BlockQ4_K*>(up + size_t(r) * u_row), u_row, px_in4, u4.data());

                        for (uint32_t rr = 0; rr < 4; rr++) {
                            for (uint32_t c = 0; c < cnt; c++) {
                                act_f[size_t(c) * ff + (r + rr)] = silu(g4[size_t(rr) * cnt + c]) * u4[size_t(rr) * cnt + c];
                            }
                        }
                    }
                } else {
                    for (uint32_t c0 = 0; c0 < cnt; c0 += 4) {
                        const uint32_t cm = std::min<uint32_t>(4, cnt - c0);
                        const BlockQ8K* xp[4];
                        const float* xf[4];
                        for (uint32_t k = 0; k < cm; k++) {
                            uint32_t tk = tok_list[p0 + c0 + k];
                            xp[k] = x_q8.data() + size_t(tk) * h_nb;
                            xf[k] = X + size_t(tk) * hidden;
                        }
                        float g_buf[32][4], uv[4];
                        for (uint32_t rs = 0; rs < ff; rs += 32) {
                            const uint32_t re = std::min(ff, rs + 32);
                            const uint32_t sc = re - rs;
                            for (uint32_t s = 0; s < sc; s++) {
                                vec_dot_q_q8k_m(gate_type, gp + size_t(rs + s) * g_row, xp, xf, cm, hidden, g_buf[s]);
                            }
                            for (uint32_t s = 0; s < sc; s++) {
                                vec_dot_q_q8k_m(up_type, up + size_t(rs + s) * u_row, xp, xf, cm, hidden, uv);
                                for (uint32_t k = 0; k < cm; k++) {
                                    act_f[size_t(c0 + k) * ff + (rs + s)] = silu(g_buf[s][k]) * uv[k];
                                }
                            }
                        }
                    }
                }

                for (uint32_t c = 0; c < cnt; c++) {
                    quantize_row_q8_k(act_f.data() + size_t(c) * ff, act_q.data() + size_t(c) * f_nb, ff);
                }

                if (fast_down && cnt >= 2) {
                    if (d4.size() < size_t(4) * cnt) d4.resize(size_t(4) * cnt);
                    if (down_type == GGML_IQ3_S) px_act3.pack_u8(act_q.data(), nullptr, cnt, f_nb);
                    else px_act4.pack_i8(act_q.data(), nullptr, cnt, f_nb);

                    for (uint32_t r = 0; r < hidden; r += 4) {
                        if (down_type == GGML_IQ3_S)
                            gemm_4x4_iq3s_vnni(reinterpret_cast<const BlockIq3S*>(dp + size_t(r) * d_row), d_row, px_act3, d4.data());
                        else if (down_type == GGML_IQ4_XS)
                            gemm_4x4_iq4xs_vnni(reinterpret_cast<const BlockIq4Xs*>(dp + size_t(r) * d_row), d_row, px_act4, d4.data());
                        else
                            gemm_4x4_q4k_vnni(reinterpret_cast<const BlockQ4_K*>(dp + size_t(r) * d_row), d_row, px_act4, d4.data());

                        for (uint32_t c = 0; c < cnt; c++) {
                            float* dst = yt + size_t(tok_list[p0 + c]) * hidden + r;
                            const float w = w_list[p0 + c];
                            dst[0] += w * d4[0 * cnt + c];
                            dst[1] += w * d4[1 * cnt + c];
                            dst[2] += w * d4[2 * cnt + c];
                            dst[3] += w * d4[3 * cnt + c];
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
                        float dv[4];
                        for (uint32_t r = 0; r < hidden; r++) {
                            vec_dot_q_q8k_m(down_type, dp + size_t(r) * d_row, ap, af, cm, ff, dv);
                            for (uint32_t k = 0; k < cm; k++) ydst[k][r] += wv[k] * dv[k];
                        }
                    }
                }
            }
        });
        const uint32_t total_out = B * hidden;
        pool->parallel_range(total_out, [&](uint32_t b0, uint32_t b1) {
            for (uint32_t i = b0; i < b1; i++) {
                float s = 0.0f;
                for (uint32_t t = 0; t < nt; t++) s += y_tls[size_t(t) * per_t + i];
                Y_out[i] = s;
            }
        });
        return;
    }

    // Small-batch path (e.g., MTP verify B=3, ~6-15 unique miss experts):
    static std::vector<float> act_all;
    static std::vector<BlockQ8K> act_q8;
    if (act_all.size() < size_t(n_tasks) * ff) act_all.resize(size_t(n_tasks) * ff);
    if (act_q8.size() < size_t(n_tasks) * f_nb) act_q8.resize(size_t(n_tasks) * f_nb);

    const uint32_t total_ff = n_active_e * ff;
    auto run_gu = [&](uint32_t b0, uint32_t b1) {
        float g_buf[32][4], uv[4];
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
            for (uint32_t c0 = 0; c0 < cnt; c0 += 4) {
                const uint32_t cm = std::min<uint32_t>(4, cnt - c0);
                const BlockQ8K* xp[4];
                const float* xf[4];
                for (uint32_t k = 0; k < cm; k++) {
                    uint32_t tk = tok_list[p0 + c0 + k];
                    xp[k] = x_q8.data() + size_t(tk) * h_nb;
                    xf[k] = X + size_t(tk) * hidden;
                }
                for (uint32_t rs = r0; rs < r_end; rs += 32) {
                    const uint32_t re = std::min(r_end, rs + 32);
                    const uint32_t sc = re - rs;
                    for (uint32_t s = 0; s < sc; s++) {
                        vec_dot_q_q8k_m(gate_type, gp + size_t(rs + s) * g_row, xp, xf, cm, hidden, g_buf[s]);
                    }
                    for (uint32_t s = 0; s < sc; s++) {
                        vec_dot_q_q8k_m(up_type, up + size_t(rs + s) * u_row, xp, xf, cm, hidden, uv);
                        for (uint32_t k = 0; k < cm; k++) {
                            act_all[size_t(p0 + c0 + k) * ff + (rs + s)] = silu(g_buf[s][k]) * uv[k];
                        }
                    }
                }
            }
            idx += (r_end - r0);
        }
    };
    if (pool && pool->size() > 1) pool->parallel_range(total_ff, run_gu);
    else run_gu(0, total_ff);

    for (uint32_t p = 0; p < n_tasks; p++) {
        quantize_row_q8_k(act_all.data() + size_t(p) * ff, act_q8.data() + size_t(p) * f_nb, ff);
    }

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
                float dv[4];
                for (uint32_t r = b0; r < b1; r++) {
                    vec_dot_q_q8k_m(down_type, dp + size_t(r) * d_row, ap, af, cm, ff, dv);
                    for (uint32_t k = 0; k < cm; k++) ydst[k][r] += wv[k] * dv[k];
                }
            }
        }
    };
    if (pool && pool->size() > 1) pool->parallel_range(hidden, run_down);
    else run_down(0, hidden);
#else
    std::vector<float> act_f(ff);
    for (uint32_t i = 0; i < n_tasks; i++) {
        const uint32_t eid = tasks[i].expert_id;
        const float* xt = X + size_t(tasks[i].tok_idx) * hidden;
        float* yt = Y_out + size_t(tasks[i].tok_idx) * hidden;
        const float w = tasks[i].weight;
        const uint8_t* gp = g_base + size_t(eid) * g_exp;
        const uint8_t* up = u_base + size_t(eid) * u_exp;
        const uint8_t* dp = d_base + size_t(eid) * d_exp;
        for (uint32_t r = 0; r < ff; r++) {
            float g = vec_dot_q(gate_type, gp + size_t(r) * g_row, xt, hidden);
            float u = vec_dot_q(up_type, up + size_t(r) * u_row, xt, hidden);
            act_f[r] = silu(g) * u;
        }
        for (uint32_t r = 0; r < hidden; r++) {
            yt[r] += w * vec_dot_q(down_type, dp + size_t(r) * d_row, act_f.data(), ff);
        }
    }
#endif
}

}  // namespace f8
