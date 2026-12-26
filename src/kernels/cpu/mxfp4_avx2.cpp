// src/kernels/cpu/mxfp4_avx2.cpp - MXFP4 multi-token expert rows in AVX2 (mxfp4_avx2_rows.inc) + AVX-VNNI dispatch.
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/mxfp4_col.hpp"

#define BASALT_MXFP4_VNNI 0
#define BASALT_MXFP4_EXPORT(name) name##_base
#include "mxfp4_avx2_rows.inc"

namespace basalt::kernels::cpu {
namespace {

// mxfp4_512_down_cols (mxfp4_avx512.cpp) in 256-bit lanes, the same sums in the same order. One stripe of 128 rows:
// 16-bit register 4 * nibble + 2 * half + hi holds rows 64 * nibble + 32 * half + 8 * hi + {0..7, 16..23}.
template <int NT>
void down_stripe(const uint8_t* st, int cells, const block_q8_0* const* y, float* const* out) {
    constexpr int kAhead = 2;   // cells
    const __m256i val = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_mxfp4)), m4 = _mm256_set1_epi8(15);
    alignas(32) __m256 acc[NT][16];   // [token][rows 8 i ..]
    for (int t = 0; t < NT; ++t)
        for (int i = 0; i < 16; ++i) acc[t][i] = _mm256_setzero_ps();
    alignas(32) static thread_local uint32_t mask[kMaxN / 32];
    for (int g = 0; g < cells; ++g) {
        __m256i a = _mm256_loadu_si256((const __m256i*) y[0][g].qs);
        for (int t = 1; t < NT; ++t) a = _mm256_or_si256(a, _mm256_loadu_si256((const __m256i*) y[t][g].qs));
        mask[g] = ~(uint32_t) _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, _mm256_setzero_si256()));
    }
    for (int g = 0; g < cells; ++g) {
        if (g + kAhead < cells) {
            const char* n = (const char*) st + (size_t) (g + kAhead) * kColCell;
            uint32_t m = mask[g + kAhead];
            if (m) _mm_prefetch(n, _MM_HINT_T0), _mm_prefetch(n + 64, _MM_HINT_T0);
            for (; m; m &= m - 1) _mm_prefetch(n + 128 + 64 * (size_t) std::countr_zero(m), _MM_HINT_T0);
        }
        uint32_t m = mask[g];
        if (!m) continue;
        const uint8_t* q = st + (size_t) g * kColCell;
        alignas(32) __m256i s16[NT][8], s32[NT][16];
        bool wide = false;   // s32 in use
        for (int t = 0; t < NT; ++t)
            for (int i = 0; i < 8; ++i) s16[t][i] = _mm256_setzero_si256();
        const auto row8 = [](int i) { return 8 * (i >> 2) + 4 * (i >> 1 & 1) + (i & 1); };   // register i's first group of eight rows; the second is two on
        int pairs = 0;
        while (m) {
            if (pairs == 10) {   // a pair adds at most 2 x 127 x 12
                for (int t = 0; t < NT; ++t)
                    for (int i = 0; i < 8; ++i) {
                        const int r = row8(i);
                        const __m256i lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(s16[t][i])), hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(s16[t][i], 1));
                        s32[t][r] = wide ? _mm256_add_epi32(s32[t][r], lo) : lo;
                        s32[t][r + 2] = wide ? _mm256_add_epi32(s32[t][r + 2], hi) : hi;
                        s16[t][i] = _mm256_setzero_si256();
                    }
                wide = true, pairs = 0;
            }
            ++pairs;
            const int c0 = std::countr_zero(m);
            m &= m - 1;
            const bool two = m != 0;
            const int c1 = two ? std::countr_zero(m) : c0;
            if (two) m &= m - 1;
            __m256i x[NT];
            for (int t = 0; t < NT; ++t)
                x[t] = _mm256_set1_epi16((short) ((uint8_t) y[t][g].qs[c0] | (two ? (uint8_t) y[t][g].qs[c1] : 0) << 8));
            for (int h = 0; h < 2; ++h) {
                const __m256i a = _mm256_loadu_si256((const __m256i*) (q + 128 + (size_t) c0 * 64 + 32 * h));
                const __m256i b = _mm256_loadu_si256((const __m256i*) (q + 128 + (size_t) c1 * 64 + 32 * h));
                for (int hi = 0; hi < 2; ++hi) {
                    const __m256i ca = _mm256_and_si256(hi ? _mm256_srli_epi16(a, 4) : a, m4), cb = _mm256_and_si256(hi ? _mm256_srli_epi16(b, 4) : b, m4);
                    const __m256i va = _mm256_shuffle_epi8(val, ca), vb = _mm256_shuffle_epi8(val, cb);
                    const __m256i w0 = _mm256_unpacklo_epi8(va, vb), w1 = _mm256_unpackhi_epi8(va, vb);
                    const int i = 4 * hi + 2 * h;
                    for (int t = 0; t < NT; ++t) {
                        s16[t][i] = _mm256_add_epi16(s16[t][i], _mm256_maddubs_epi16(x[t], w0));
                        s16[t][i + 1] = _mm256_add_epi16(s16[t][i + 1], _mm256_maddubs_epi16(x[t], w1));
                    }
                }
            }
        }
        __m256 d[NT];
        for (int t = 0; t < NT; ++t) d[t] = _mm256_set1_ps(h2f(y[t][g].d));
        const __m256i one = _mm256_set1_epi32(1), two = _mm256_set1_epi32(2), small = _mm256_set1_epi32(0x00200000);
        const auto scale = [&](int r) {   // kE8m0Lut of rows 8 r ..
            const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (q + 8 * r)));
            const __m256i big = _mm256_slli_epi32(_mm256_sub_epi32(e, one), 23);
            const __m256i lt = _mm256_cmpgt_epi32(two, e);
            if (_mm256_testz_si256(lt, lt)) return _mm256_castsi256_ps(big);
            return _mm256_castsi256_ps(_mm256_blendv_epi8(big, _mm256_sllv_epi32(small, e), lt));
        };
        for (int i = 0; i < 8; ++i) {
            const int r = row8(i);
            const __m256 s0 = scale(r), s1 = scale(r + 2);
            for (int t = 0; t < NT; ++t) {
                __m256i lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(s16[t][i])), hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(s16[t][i], 1));
                if (wide) lo = _mm256_add_epi32(lo, s32[t][r]), hi = _mm256_add_epi32(hi, s32[t][r + 2]);
                acc[t][r] = _mm256_fmadd_ps(_mm256_mul_ps(s0, d[t]), _mm256_cvtepi32_ps(lo), acc[t][r]);
                acc[t][r + 2] = _mm256_fmadd_ps(_mm256_mul_ps(s1, d[t]), _mm256_cvtepi32_ps(hi), acc[t][r + 2]);
            }
        }
    }
    for (int t = 0; t < NT; ++t)
        for (int i = 0; i < 16; ++i) _mm256_storeu_ps(out[t] + 8 * i, acc[t][i]);
}

template <int NT>
void down_cols(const uint8_t* w, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    for (int r = r0; r < r1; r += kColStripe) {
        float* o[NT];
        for (int t = 0; t < NT; ++t) o[t] = out[t] + r;
        down_stripe<NT>(w + (size_t) (r / kColStripe) * (size_t) (n / 32) * kColCell, n / 32, y, o);
    }
}

}  // namespace

void mxfp4_256_down_cols(const uint8_t* w, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    for (int t = 0; t < nt; t += 4) {   // more tokens at once leave few common zeros
        switch (nt - t) {
            case 1: down_cols<1>(w, n, act + t, out + t, r0, r1); break;
            case 2: down_cols<2>(w, n, act + t, out + t, r0, r1); break;
            case 3: down_cols<3>(w, n, act + t, out + t, r0, r1); break;
            default: down_cols<4>(w, n, act + t, out + t, r0, r1); break;
        }
    }
}

bool mxfp4_256_fits(int n_embd, int n_ff) noexcept {
    return n_embd % (2 * QK_MXFP4) == 0 && n_ff % (2 * QK_MXFP4) == 0 && n_embd <= kMaxN && n_ff <= kMaxN;
}

void mxfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_gu_rows_vnni(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1);
    else mxfp4_256_gu_rows_base(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1);
}

void mxfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_down_rows_vnni(w, row_bytes, n, act, nt, out, r0, r1);
    else mxfp4_256_down_rows_base(w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu
