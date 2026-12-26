// src/models/mistral5/kernels/sdsa_attend_mx.cuh - Krater (gfx11): the sparse attention of sdsa_attend.cuh on the card's own
// matrix instruction, FP8 and BF16 rows. The tensor-core emulation spends ~750 cross-lane shuffles on 16 products; here every
// operand is loaded in the shape the instruction wants. Two waves a pair, each 128 of the 256 dimensions (a scale group), take
// 16 keys a step from the caches straight into registers; the pair adds its halves of the scores through shared memory, one
// barrier a step. An E4M3 code moved into an f16's exponent is the exact value times 2^-8 (subnormals too); queries and
// probabilities are f16 (11 bits, the emulation's bf16 has 8). BF16 rows (the drafter's cache) go in as they are, all operands bf16.
#pragma once

#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/gpu/hip_mma.cuh"
#include "sdsa_attend.cuh"

#include <cstdlib>
#include <type_traits>

namespace basalt::models::mistral5 {
namespace {

#if defined(BASALT_HIP_KR)
namespace mx11 {
using v16h = basalt::gpu::wmma_v16f16;
using v16b = basalt::gpu::wmma_v16bf16;
using v8f = basalt::gpu::wmma_v8f32;
using v4u = unsigned __attribute__((ext_vector_type(4), aligned(4)));
using v2u = unsigned __attribute__((ext_vector_type(2), aligned(4)));
using v4f = float __attribute__((ext_vector_type(4), aligned(4)));
using s2 = short __attribute__((ext_vector_type(2)));
template <class T>
__device__ __forceinline__ T gload(const void* p) {
    return *(const __attribute__((address_space(1))) T*) (uintptr_t) p;
}
// Codes in the high bytes of the two halves: sign, then the seven bits below the exponent's top bit.
__device__ __forceinline__ uint32_t codes_f16(uint32_t hi) {
    const s2 v = __builtin_bit_cast(s2, hi) >> (short) 1;
    return __builtin_bit_cast(uint32_t, v) & 0xBFFFBFFFu;
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
    using h2 = _Float16 __attribute__((ext_vector_type(2)));
    const h2 v = {(_Float16) lo, (_Float16) hi};
    return __builtin_bit_cast(uint32_t, v);
}
template <bool BF>
__device__ __forceinline__ uint32_t pairx2(float lo, float hi) {
    if constexpr (BF) return pack_bf16(lo, hi);
    else return f16x2(lo, hi);
}
template <bool BF, class V>
__device__ __forceinline__ v8f product(const V& a, const V& b, const v8f& c) {
    if constexpr (BF) return basalt::gpu::kr_wmma_bf16(a, b, c);
    else return basalt::gpu::kr_wmma_f16(a, b, c);
}
__device__ __forceinline__ uint32_t other_half(uint32_t v) {   // the lane 16 away
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}
__device__ __forceinline__ float other_half(float v) { return __uint_as_float(other_half(__float_as_uint(v))); }
__device__ __forceinline__ uint32_t lane_u32(uint32_t v, int l) { return (uint32_t) __builtin_amdgcn_readlane((int) v, l); }
}  // namespace mx11
#endif

constexpr int kMxKeys = 16;

// PAIRS * 64 threads. WHOLE: row r0 + blockIdx.x over all its keys, normalised into out; else chunk blockIdx.x of row
// r0 + blockIdx.y into parts / outs (attend_tiles_stage's layout). 16 heads.
template <KvFmt F, int PAIRS, bool WHOLE>
__global__ void __launch_bounds__(PAIRS * 64) attend_mx_kernel(const float* __restrict__ q, int64_t ld_q,
                                                             const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
                                                             int top_k, float scale, const uint8_t* __restrict__ cache0,
                                                             const uint8_t* const* __restrict__ row_cache, int64_t cs, int chunks,
                                                             Part* __restrict__ parts, float* __restrict__ outs,
                                                             float* __restrict__ out, int r0) {
#if defined(BASALT_HIP_KR)
    using namespace mx11;
    constexpr int D = kSdsaHeadDim, H = 16;
    constexpr bool BF = F == KvFmt::Bf16;
    constexpr bool kEarly = !BF;   // the values' loads beside the keys'
    constexpr int EL = BF ? 2 : 1, KL = 8 * EL;   // bytes an element, 16-byte loads of a key's 128 dimensions
    using Op = std::conditional_t<BF, v16b, v16h>;
    using Vals = std::conditional_t<BF, v4u, v2u>;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31, h = lane & 15, half = lane >> 4;
    const int g = wave & 1, pair = wave >> 1;
    const int rs = WHOLE ? (int) blockIdx.x : (int) blockIdx.y, r = r0 + rs, c = WHOLE ? 0 : (int) blockIdx.x;
    const int n = pos[r] + 1, nk = n > top_k ? top_k : n, k0 = WHOLE ? 0 : c * kAttnChunk;
    if (k0 >= nk) return;
    const int k1 = WHOLE ? nk : min(nk, k0 + kAttnChunk);
    const uint8_t* cache = row_cache ? row_cache[r] : cache0;
    const int32_t* sel_r = sel + (size_t) r * top_k;
    const bool use_sel = n > top_k;
    __shared__ union {
        float s[2][PAIRS * 2][32][8];
        float sum[2][H * 128];
    } sm;
    __shared__ Part part[PAIRS][H];
    __shared__ __align__(16) uint32_t held[BF ? 2 * H : 1][BF ? 64 : 1];   // BF16: the queries, for want of registers

    // the queries' rows, this wave's 128 dimensions: lane h (and h + 16) holds head h
    Op qb[BF ? 1 : 8];
    {
        const float* qr = q + (size_t) r * ld_q + h * D + g * 128;
        v4f f[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) f[i] = gload<v4f>(qr + 4 * i);
        asm volatile("" ::: "memory");
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t w[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) w[2 * i] = pairx2<BF>(f[4 * j + i][0], f[4 * j + i][1]), w[2 * i + 1] = pairx2<BF>(f[4 * j + i][2], f[4 * j + i][3]);
            if constexpr (BF) {
                if (half == 0)
#pragma unroll
                    for (int i = 0; i < 2; ++i) *reinterpret_cast<uint4*>(&held[wave * H + h][8 * j + 4 * i]) = make_uint4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
            } else __builtin_memcpy(&qb[j], w, 32);
        }
    }
    v8f o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = {0, 0, 0, 0, 0, 0, 0, 0};
    float mo = -INFINITY, l = 0.f;
    const int steps = (k1 - k0 + PAIRS * kMxKeys - 1) / (PAIRS * kMxKeys);
    const auto row_of = [&](int k) {   // key k of the row's list, inside the cache whatever the list holds
        const int kk = min(k, k1 - 1), listed = sel_r[kk], key = use_sel ? listed : kk;
        return (uint32_t) key < (uint32_t) n ? key : 0;
    };
#pragma unroll 1
    for (int st = 0; st < steps; ++st) {
        const int t0 = k0 + (st * PAIRS + pair) * kMxKeys;
        const v8f zero = {0, 0, 0, 0, 0, 0, 0, 0};
        // a step's loads go out before their first is used: this lane's key, and this lane's 8 values of all 16 (in a window's
        // small blocks after the scores' products: the registers would not hold both)
        v4u kc[KL], sc{};
        Vals vc[kMxKeys];
        int key[kMxKeys];
        const int at = (D + g * 128 + 8 * h) * EL;
        const auto load_values = [&] {
#pragma unroll
            for (int i = 0; i < kMxKeys; ++i) vc[i] = gload<Vals>(cache + (size_t) key[i] * cs + at);
        };
        {
#pragma unroll
            for (int i = 0; i < kMxKeys; ++i) key[i] = row_of(t0 + i);
            asm volatile("" ::: "memory");
            int mine = key[0];
#pragma unroll
            for (int i = 0; i < kMxKeys; ++i) {
                key[i] = __builtin_amdgcn_readfirstlane(key[i]);
                if (h == i) mine = key[i];
            }
            const uint8_t* kr = cache + (size_t) mine * cs;
#pragma unroll
            for (int j = 0; j < KL; ++j) kc[j] = gload<v4u>(kr + g * 128 * EL + 16 * j);
            if constexpr (!BF) sc = gload<v4u>(kr + 2 * D);
            if constexpr (kEarly) load_values();
            asm volatile("" ::: "memory");
        }
        // scores: rows keys, columns heads; a lane gets keys 2 m + half of its head
        v8f a = zero;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t w[8];
            if constexpr (BF) {
#pragma unroll
                for (int i = 0; i < 4; ++i) w[i] = kc[2 * j][i], w[4 + i] = kc[2 * j + 1][i];
            } else {
                asm volatile("" : "+v"(kc[j]), "+v"(a));   // converted after the product before it, not all eight at once
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w[2 * i] = codes_f16(__builtin_amdgcn_perm(0u, kc[j][i], 0x010C000Cu));
                    w[2 * i + 1] = codes_f16(__builtin_amdgcn_perm(0u, kc[j][i], 0x030C020Cu));
                }
            }
            Op ka;
            __builtin_memcpy(&ka, w, 32);
            if constexpr (BF) {
                Op qj;
                __builtin_memcpy(&qj, reinterpret_cast<const v4u*>(&held[wave * H + h][8 * j]), 32);
                a = product<BF>(ka, qj, a);
            } else a = product<BF>(ka, qb[j], a);
        }
        if constexpr (!kEarly) {
            asm volatile("" : "+v"(a)::"memory");
            load_values();
            asm volatile("" ::: "memory");
        }
        const uint32_t ksc = g ? sc[1] : sc[0], vsc = g ? sc[3] : sc[2];
        float vs[8];
        uint32_t vmax = 0x21800000u;   // 2^-60
        if constexpr (!BF)
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint32_t k_lo = lane_u32(ksc, 2 * m), k_hi = lane_u32(ksc, 2 * m + 1);
            const uint32_t v_lo = lane_u32(vsc, 2 * m), v_hi = lane_u32(vsc, 2 * m + 1);
            a[m] *= __uint_as_float(half ? k_hi : k_lo) * 256.0f;
            vs[m] = __uint_as_float(half ? v_hi : v_lo);
            vmax = max(vmax, max(v_lo, v_hi));   // scales are not negative: their bits order like the values
        }
        float* mine = sm.s[st & 1][wave][lane];
        const float* theirs = sm.s[st & 1][wave ^ 1][lane];
#pragma unroll
        for (int m = 0; m < 8; ++m) mine[m] = a[m];
        __syncthreads();
        float s[8], mx = -INFINITY;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float v = (a[m] + theirs[m]) * scale;
            s[m] = t0 + 2 * m + half < k1 ? v : -INFINITY;
            mx = fmaxf(mx, s[m]);
        }
        const float mn = fmaxf(mo, fmaxf(mx, other_half(mx)));
        vmax &= 0x7F800000u;   // the power of two at or below the largest scale: probabilities times scales stay below 2^15
        const float up = __uint_as_float(0x46800000u + 0x3F800000u - vmax), down = __uint_as_float(vmax) * (256.0f / 16384.0f);
        float ps = 0.f, pv[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float e = expf(s[m] - mn), p = t0 + 2 * m + half < k1 ? e : 0.f;
            ps += p;
            pv[m] = BF ? p : p * (vs[m] * up);
        }
        const float al = mo == -INFINITY ? 0.f : expf(mo - mn);
        l = l * al + (ps + other_half(ps));
        mo = mn;
        // the probabilities' columns: head h over the 16 keys, the other half's keys from its lane
        Op pb;
        {
            uint32_t w[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t own = pairx2<BF>(pv[2 * i], pv[2 * i + 1]), oth = other_half(own);
                const uint32_t even = half ? oth : own, odd = half ? own : oth;
                w[2 * i] = __builtin_amdgcn_perm(odd, even, 0x05040100u);
                w[2 * i + 1] = __builtin_amdgcn_perm(odd, even, 0x07060302u);
            }
            __builtin_memcpy(&pb, w, 32);
        }
        // values: product j has rows 8 lane + j of this wave's dimensions, columns heads
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t w[8];
            const uint32_t b = j & 3;
            uint32_t pick = BF ? (j & 1 ? 0x07060302u : 0x05040100u) : 0x000C000Cu | (4 + b) << 24 | b << 8;
            if (j) asm volatile("" : "+s"(pick), "+v"(o[j - 1]));   // one product's operands at a time here too
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = BF ? j >> 1 : j >> 2;
                w[i] = __builtin_amdgcn_perm(vc[2 * i + 1][e], vc[2 * i][e], pick);
                if constexpr (!BF) w[i] = codes_f16(w[i]);
            }
            Op va;
            __builtin_memcpy(&va, w, 32);
            const v8f y = product<BF>(va, pb, zero);
#pragma unroll
            for (int m = 0; m < 8; ++m) o[j][m] = fmaf(o[j][m], al, BF ? y[m] : y[m] * down);
        }
    }

    if constexpr (WHOLE) {
        if (g == 0 && half == 0) part[pair][h] = {mo, l};
        __syncthreads();   // also the last step's scores: read before `sum` takes their place
        float M = -INFINITY, L = 0.f, own = 0.f;
#pragma unroll
        for (int i = 0; i < PAIRS; ++i) M = fmaxf(M, part[i][h].m);
#pragma unroll
        for (int i = 0; i < PAIRS; ++i) {
            const float f = part[i][h].m == -INFINITY ? 0.f : expf(part[i][h].m - M);
            L += part[i][h].l * f;
            if (i == pair) own = f;
        }
        float* acc = sm.sum[g] + h * 128;
#pragma unroll 1
        for (int i = 0; i + 1 < PAIRS; ++i) {   // the pairs add in turn, so a row's bits are always the same
            if (pair == i)
#pragma unroll
                for (int m = 0; m < 8; ++m)
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float& at = acc[8 * (2 * m + half) + j];
                        at = o[j][m] * own + (i ? at : 0.f);
                    }
            __syncthreads();
        }
        if (pair == PAIRS - 1) {
            const float inv = 1.0f / L;
            float* y = out + ((size_t) r * H + h) * D + g * 128;
#pragma unroll
            for (int m = 0; m < 8; ++m)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = 8 * (2 * m + half) + j;
                    y[d] = (o[j][m] * own + (PAIRS > 1 ? acc[d] : 0.f)) * inv;
                }
        }
    } else {
        const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
        float* y = outs + pi * D + g * 128;
#pragma unroll
        for (int m = 0; m < 8; ++m)
#pragma unroll
            for (int j = 0; j < 8; ++j) y[8 * (2 * m + half) + j] = o[j][m];
        if (g == 0 && half == 0) parts[pi] = {mo, l};
    }
#endif
}

/// Whether the rows of `fmt` with `heads` take attend_mx_kernel (BASALT_KRATER_ATTN=0: the emulation, for measuring).
inline bool attend_mx(KvFmt fmt, int heads) {
#if defined(BASALT_BACKEND_HIP)
    static const bool on = [] {
        const char* e = std::getenv("BASALT_KRATER_ATTN");
        return !(e && *e == '0') && basalt::gpu::kr_card("sdsa");
    }();
    return on && fmt != KvFmt::Int8 && heads == 16;
#else
    (void) fmt, (void) heads;
    return false;
#endif
}

}  // namespace
}  // namespace basalt::models::mistral5
