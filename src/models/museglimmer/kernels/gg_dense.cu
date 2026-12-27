// src/models/museglimmer/kernels/gg_dense.cu - Krater: dense products with a GGUF's own blocks (Q4_K, Q5_K, IQ2_S, IQ3_XXS, IQ3_S)
// on the matrix units.  A decode window's (up to 16 columns a launch): the blocks are unpacked to FP16 in registers, no shared
// memory for the weights.  gfx12's 16 x 16 x 16 product takes eight of a row's sixteen values a lane, so the halves of a wave hold
// the halves of a 256-value block (values 8 s of half h at step s) and the activations are read in the same order.  A prompt
// chunk's: a strip of rows unpacked once (iq_dequant_f16), then plain FP16 products.  A column's result depends on no other.
#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/museglimmer/gg_dense.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {

#if defined(BASALT_BACKEND_HIP)
namespace {

constexpr int kThreads = 256;
constexpr float kUp = 64.0f;   // the unpacked weights' factor: their scales stay normal FP16

#include "gg_grids.inc"

using v8h = _Float16 __attribute__((ext_vector_type(8)));
using v2h = _Float16 __attribute__((ext_vector_type(2)));
using v4h = _Float16 __attribute__((ext_vector_type(4)));
using v8f = float __attribute__((ext_vector_type(8)));
using U4A = uint32_t __attribute__((ext_vector_type(4), aligned(2)));
using U1A = uint32_t __attribute__((aligned(2)));
using G4 = const __attribute__((address_space(1))) U4A;
using G1 = const __attribute__((address_space(1))) U1A;
using G16 = const __attribute__((address_space(1))) uint16_t;
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
struct V8 {
    u32x4 a, b;
};
struct V4 {
    uint32_t v[4];
};
__device__ __forceinline__ V4 ld16(const uint8_t* p) {
    const uint32_t __attribute__((ext_vector_type(4))) a = *(G4*) (uintptr_t) p;
    return {{a[0], a[1], a[2], a[3]}};
}
__device__ __forceinline__ uint32_t ld4(const uint8_t* p) { return *(G1*) (uintptr_t) p; }
__device__ __forceinline__ uint32_t ld2(const uint8_t* p) { return *(G16*) (uintptr_t) p; }
__device__ __forceinline__ v2h pair(uint32_t v) { return __builtin_bit_cast(v2h, v); }
__device__ __forceinline__ float half1(uint32_t v) { return (float) __builtin_bit_cast(_Float16, (uint16_t) v); }
__device__ __forceinline__ v2h both(float f) { const _Float16 h = (_Float16) f; return {h, h}; }
__device__ __forceinline__ uint32_t signs2(uint32_t bits) { return ((bits & 1u) << 15) | ((bits & 2u) << 30); }
__device__ __forceinline__ v8h four(const uint32_t* o) {
    v8h v;
    __builtin_memcpy(&v, o, 16);
    return v;
}
// eight grid values (two entries of four) with their signs, times f
__device__ __forceinline__ v8h signed8(uint64_t g0, uint64_t g1, uint32_t sg, float f) {
    const uint32_t w[4] = {(uint32_t) g0, (uint32_t) (g0 >> 32), (uint32_t) g1, (uint32_t) (g1 >> 32)};
    const v2h ff = both(f);
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = __builtin_bit_cast(uint32_t, pair(w[i] ^ signs2(sg >> (2 * i))) * ff);
    return four(o);
}

// Each format: kBytes a block, R what a lane keeps of its half h of a block, vals(s) the half's values 8 s .. 8 s + 7 times kUp.
struct Iq3s {
    static constexpr int kBytes = 110, kGrid = 512, kWide = 1;   // d 2 | qs 64 | qh 8 | signs 32 | scales 4
    static __device__ __forceinline__ uint32_t entry(int i, int) { return kIq3s[i]; }
    struct R {
        uint32_t qs[8], qh, sg[4], sc;
        float d;
    };
    static __device__ __forceinline__ void load(const uint8_t* p, int h, R& r) {
        const V4 a = ld16(p + 2 + 32 * h), b = ld16(p + 18 + 32 * h), s = ld16(p + 74 + 16 * h);
#pragma unroll
        for (int i = 0; i < 4; ++i) r.qs[i] = a.v[i], r.qs[4 + i] = b.v[i], r.sg[i] = s.v[i];
        r.qh = ld4(p + 66 + 4 * h), r.sc = ld2(p + 106 + 2 * h), r.d = half1(ld2(p)) * kUp;
    }
    static __device__ __forceinline__ v8h vals(const R& r, int s, const uint64_t* grid) {
        const uint32_t q = r.qs[s >> 1] >> ((s & 1) * 16), hi = r.qh >> (2 * s);
        return signed8(grid[(q & 255) | ((hi & 1) << 8)], grid[((q >> 8) & 255) | ((hi & 2) << 7)], r.sg[s >> 2] >> ((s & 3) * 8),
                       r.d * (float) (1 + 2 * ((r.sc >> ((s >> 2) * 4)) & 15)));
    }
};
struct Iq3xxs {
    static constexpr int kBytes = 98, kGrid = 256, kWide = 1;   // d 2 | qs 64 | 8 x (28 bits of signs, 4 of scale)
    static __device__ __forceinline__ uint32_t entry(int i, int) { return kIq3xxs[i]; }
    struct R {
        uint32_t qs[8], a[4];
        float d;
    };
    static __device__ __forceinline__ void load(const uint8_t* p, int h, R& r) {
        const V4 a = ld16(p + 2 + 32 * h), b = ld16(p + 18 + 32 * h), s = ld16(p + 66 + 16 * h);
#pragma unroll
        for (int i = 0; i < 4; ++i) r.qs[i] = a.v[i], r.qs[4 + i] = b.v[i], r.a[i] = s.v[i];
        r.d = half1(ld2(p)) * (kUp * 0.25f);
    }
    static __device__ __forceinline__ v8h vals(const R& r, int s, const uint64_t* grid) {
        const uint32_t q = r.qs[s >> 1] >> ((s & 1) * 16), a = r.a[s >> 2], t = (a >> (7 * (s & 3))) & 127;
        return signed8(grid[q & 255], grid[(q >> 8) & 255], t | ((uint32_t) (__builtin_popcount(t) & 1) << 7), r.d * (float) (1 + 2 * (a >> 28)));
    }
};
struct Iq2s {
    static constexpr int kBytes = 82, kGrid = 1024, kWide = 2;   // d 2 | qs 32 | signs 32 | qh 8 | scales 8
    static __device__ __forceinline__ uint32_t entry(int i, int k) { return (uint32_t) (kIq2s[i] >> (32 * k)); }
    struct R {
        uint32_t qs[4], sg[4], qh, sc;
        float d;
    };
    static __device__ __forceinline__ void load(const uint8_t* p, int h, R& r) {
        const V4 a = ld16(p + 2 + 16 * h), s = ld16(p + 34 + 16 * h);
#pragma unroll
        for (int i = 0; i < 4; ++i) r.qs[i] = a.v[i], r.sg[i] = s.v[i];
        r.qh = ld4(p + 66 + 4 * h), r.sc = ld4(p + 74 + 4 * h), r.d = half1(ld2(p)) * (kUp * 0.125f);
    }
    static __device__ __forceinline__ v8h vals(const R& r, int s, const uint64_t* grid) {
        const uint32_t i = ((r.qs[s >> 2] >> ((s & 3) * 8)) & 255) | (((r.qh >> (2 * s)) & 3) << 8);
        return signed8(grid[2 * i], grid[2 * i + 1], r.sg[s >> 2] >> ((s & 3) * 8), r.d * (float) (1 + 2 * ((r.sc >> ((s >> 1) * 4)) & 15)));
    }
};
// Q4_K, Q5_K: 32 values with a scale and a minimum of 6 bits each: 2^e + q written as FP16 bits, the 2^e taken back with the minimum
template <bool FIVE>
struct QxK {
    static constexpr int kBytes = FIVE ? 176 : 144, kGrid = 0, kWide = 1;   // d 2 | dmin 2 | scales 12 | (qh 32) | qs 128
    static __device__ __forceinline__ uint32_t entry(int, int) { return 0; }
    struct R {
        uint32_t qs[16], qh[FIVE ? 8 : 1], u[3];
        float d, m;
        int h;
    };
    static __device__ __forceinline__ void load(const uint8_t* p, int h, R& r) {
        constexpr int at = FIVE ? 48 : 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const V4 a = ld16(p + at + 64 * h + 16 * j);
#pragma unroll
            for (int i = 0; i < 4; ++i) r.qs[4 * j + i] = a.v[i];
        }
        if constexpr (FIVE) {
            const V4 a = ld16(p + 16), b = ld16(p + 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) r.qh[i] = a.v[i], r.qh[4 + i] = b.v[i];
        }
        const V4 a = ld16(p);
        r.u[0] = a.v[1], r.u[1] = a.v[2], r.u[2] = a.v[3], r.d = half1(a.v[0]) * kUp, r.m = half1(a.v[0] >> 16) * kUp, r.h = h;
    }
    static __device__ __forceinline__ v8h vals(const R& r, int s, const uint64_t*) {
        const int g = s >> 3, hi = (s >> 2) & 1, b = 2 * (s & 3), i = 4 * r.h + 2 * g + hi, sh = (i & 3) * 8;
        const uint32_t sa = (r.u[0] >> sh) & 255, sb = (r.u[1] >> sh) & 255, up = (r.u[2] >> sh) & 255;
        const uint32_t S = i < 4 ? (sa & 63) : ((up & 15) | ((sa >> 6) << 4)), M = i < 4 ? (sb & 63) : ((up >> 4) | ((sb >> 6) << 4));
        const float f = r.d * (float) S;
        const v2h F = both(f), Mh = both(-(r.m * (float) M + (FIVE ? 32.f : 16.f) * f));
        constexpr uint32_t one = FIVE ? 0x50005000u : 0x4c004c00u;
        constexpr int k = FIVE ? 5 : 6;
        uint32_t o[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t q = (r.qs[8 * g + b + j] >> (4 * hi)) & 0x0f0f0f0fu;
            if constexpr (FIVE) q |= ((r.qh[b + j] >> (i & 7)) & 0x01010101u) << 4;
            const uint32_t lo = ((q & 0xff) << k) | ((q & 0xff00) << (8 + k)) | one, hh = ((q & 0xff0000) >> (16 - k)) | ((q >> 24) << (16 + k)) | one;
            o[2 * j] = __builtin_bit_cast(uint32_t, pair(lo) * F + Mh);
            o[2 * j + 1] = __builtin_bit_cast(uint32_t, pair(hh) * F + Mh);
        }
        return four(o);
    }
};
using Q4k = QxK<false>;
using Q5k = QxK<true>;

struct Win {
    const uint8_t *w, *w2;   // the matrix; SwiGLU: the gate and the up matrix
    const uint16_t* x;       // FP16 columns [cols][K]
    float* y;                // [cols][ld]; SwiGLU: h
    uint16_t* h;             // FP16 of out_f silu(gate x) (up x) [cols][n_out]
    int64_t ld;
    int rb, K, n_out, cols;
    int split, gap;          // an output row r >= split is written at r + gap
    float inv, out_f;        // 1 / (the columns' factor * kUp)
};

// PARTS waves share a row tile: SLICES of K for each matrix (GLU: the gate's, then the up's), summed through shared memory
template <class T, int SLICES, bool GLU>
__global__ void __launch_bounds__(kThreads) gg_window_kernel(const Win a) {
#if defined(BASALT_HIP_GFX12)
    constexpr int PARTS = SLICES * (GLU ? 2 : 1), G = T::kGrid * T::kWide;
    __shared__ uint64_t grid[G > 0 ? G : 1];
    __shared__ float ps[PARTS > 1 ? kThreads : 1][8];
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = tid & 31, r = lane & 15, h = lane >> 4;
    if constexpr (G > 0) {
        for (int i = tid; i < G; i += kThreads) {
            const uint32_t g = T::entry(i / T::kWide, i % T::kWide);
            const v4h v = {(_Float16) (float) (g & 255), (_Float16) (float) ((g >> 8) & 255), (_Float16) (float) ((g >> 16) & 255), (_Float16) (float) (g >> 24)};
            grid[i] = __builtin_bit_cast(uint64_t, v);
        }
        __syncthreads();
    }
    const int part = wave % PARTS, row0 = (int) (blockIdx.x * (8 / PARTS) + wave / PARTS) * 16;
    const int slice = part % SLICES, B = a.K / 256, b0 = B * slice / SLICES, b1 = B * (slice + 1) / SLICES;
    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    if (row0 < a.n_out) {
        const uint8_t* p = (GLU && part >= SLICES ? a.w2 : a.w) + (size_t) min(row0 + r, a.n_out - 1) * a.rb;
        const uint16_t* x = a.x + (size_t) (r % a.cols) * a.K + 128 * h;
        typename T::R c, n;
        T::load(p + (size_t) b0 * T::kBytes, h, c);
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            T::load(p + (size_t) (b + 1 < b1 ? b + 1 : b0) * T::kBytes, h, n);
            v8h xv[16];
#pragma unroll
            for (int s = 0; s < 16; ++s) xv[s] = __builtin_bit_cast(v8h, ld16((const uint8_t*) (x + 256 * b + 8 * s)));
#pragma unroll
            for (int s = 0; s < 16; ++s) acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::vals(c, s, grid), xv[s], acc);
            c = n;
        }
    }
    v8f up = acc;
    if constexpr (PARTS > 1) {
        if (part)
#pragma unroll
            for (int e = 0; e < 8; ++e) ps[tid][e] = acc[e];
        __syncthreads();
        if (part) return;
#pragma unroll
        for (int q = 1; q < SLICES; ++q)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] += ps[tid + 32 * q][e];
        if constexpr (GLU) {
#pragma unroll
            for (int e = 0; e < 8; ++e) up[e] = ps[tid + 32 * SLICES][e];
#pragma unroll
            for (int q = 1; q < SLICES; ++q)
#pragma unroll
                for (int e = 0; e < 8; ++e) up[e] += ps[tid + 32 * (SLICES + q)][e];
        }
    }
    if (r >= a.cols) return;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int row = row0 + h * 8 + e;
        if (row >= a.n_out) continue;
        if constexpr (GLU) {
            const float g = acc[e] * a.inv, v = g / (1.0f + expf(-g)) * (up[e] * a.inv) * a.out_f;
            a.h[(size_t) r * a.n_out + row] = __builtin_bit_cast(uint16_t, (_Float16) fminf(fmaxf(v, -65504.0f), 65504.0f));
        } else {
            a.y[(size_t) r * a.ld + row + (row >= a.split ? a.gap : 0)] = acc[e] * a.inv;
        }
    }
#endif
}

// bf16 to FP16 times f
__global__ void __launch_bounds__(kThreads) gg_f16_kernel(const uint16_t* __restrict__ x, float f, int64_t n, uint16_t* __restrict__ out) {
    const int64_t i0 = ((int64_t) blockIdx.x * kThreads + threadIdx.x) * 8;
    if (i0 >= n) return;
    const uint4 in = *reinterpret_cast<const uint4*>(x + i0);
    const uint32_t w[4] = {in.x, in.y, in.z, in.w};
    uint32_t o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = __uint_as_float(w[j] << 16) * f, b = __uint_as_float(w[j] & 0xffff0000u) * f;
        const v2h v = {(_Float16) fminf(fmaxf(a, -65504.0f), 65504.0f), (_Float16) fminf(fmaxf(b, -65504.0f), 65504.0f)};
        o[j] = __builtin_bit_cast(uint32_t, v);
    }
    *reinterpret_cast<uint4*>(out + i0) = make_uint4(o[0], o[1], o[2], o[3]);
}

__global__ void __launch_bounds__(kThreads) gg_rms_kernel(float* __restrict__ x, int n, float eps) {
    float* row = x + (size_t) blockIdx.x * n;
    __shared__ float part[8];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += kThreads) ss += row[i] * row[i];
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += part[i];
    const float inv = 1.0f / sqrtf(ss / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += kThreads) row[i] *= inv;
}

// A prompt chunk against a strip of FP16 rows, after prompt_g11.cu: a block is 8 waves over 128 tokens x 128 weight rows (GLU: 64 of the
// gate and the same 64 of the up matrix), 64 values of K a step through 32 KiB of shared memory, the next step's loads beside
// this step's products.
template <bool GLU>
__global__ void __launch_bounds__(kThreads) gg_prompt_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ w2,
                                                            int tokens, int n_out, int K, float inv, float out_f, float* __restrict__ y,
                                                            uint16_t* __restrict__ hh, int64_t ld, int group) {
#if defined(BASALT_HIP_GFX12)
    __shared__ __align__(16) u32x4 sa[128][8];
    __shared__ __align__(16) u32x4 sw[128][8];
    constexpr int kRowsB = GLU ? 64 : 128;
    const int nx = (int) gridDim.x, ny = (int) gridDim.y, lin = (int) (blockIdx.y * gridDim.x + blockIdx.x);
    const int gi = lin / (group * nx), y0 = gi * group, gy = min(ny - y0, group), rem = lin - gi * group * nx;
    const int t0 = rem / gy * 128, r0 = (y0 + rem % gy) * kRowsB;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = tid & 31, l16 = lane & 15, half = lane >> 4;
    const int wm = wave >> 1, wn = wave & 1;
    const int la = tid >> 2, sub = tid & 3, lb = la + 64;   // the two rows a lane carries, and its 16 of a step's 64 values
    const uint16_t *pa = x + (size_t) min(t0 + la, tokens - 1) * K + 16 * sub, *pb = x + (size_t) min(t0 + lb, tokens - 1) * K + 16 * sub;
    const uint16_t *qa = w + (size_t) min(r0 + la, n_out - 1) * K + 16 * sub;
    const uint16_t *qb = (GLU ? w2 : w) + (size_t) min(r0 + (GLU ? la : lb), n_out - 1) * K + 16 * sub;
    v8f acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
    // (vectors, not arrays: an array captured by a lambda stayed in scratch memory, 144 bytes a lane, read and written every step)
    V8 ua, ub, uc, ud;
    const auto load = [](const uint16_t* p) {
        const u32x4 __attribute__((address_space(1)))* q = (const u32x4 __attribute__((address_space(1)))*) (uintptr_t) p;
        return V8{q[0], q[1]};
    };
    const auto held = [half](const u32x4* row, int ks, int r) {   // rows are swizzled by 8 against bank conflicts
        static_assert(basalt::gpu::kKrVals == 8);
        return __builtin_bit_cast(basalt::gpu::kr_f16, row[(2 * ks + basalt::gpu::kr_from(half) / 8) ^ (r & 7)]);
    };
    const int nk = K / 64, s0 = (2 * sub) ^ (la & 7), s1 = (2 * sub + 1) ^ (la & 7);   // lb & 7 is la & 7
    ua = load(pa), ub = load(pb), uc = load(qa), ud = load(qb);
#pragma unroll 1
    for (int k = 0; k < nk; ++k) {
        sa[la][s0] = ua.a, sa[la][s1] = ua.b, sa[lb][s0] = ub.a, sa[lb][s1] = ub.b;
        sw[la][s0] = uc.a, sw[la][s1] = uc.b, sw[lb][s0] = ud.a, sw[lb][s1] = ud.b;
        __syncthreads();
        const int n = 64 * min(k + 1, nk - 1);   // (the last step loads its own values again: no branch)
        ua = load(pa + n), ub = load(pb + n), uc = load(qa + n), ud = load(qb + n);
        const int ma = wm * 32 + l16, wr = wn * 64 + l16;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const auto a0 = held(sa[ma], ks, ma), a1 = held(sa[ma + 16], ks, ma + 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = GLU ? wn * 32 + (j & 1) * 16 + (j >> 1) * 64 + l16 : wr + j * 16;   // GLU: a wave holds both factors
                const auto b = held(sw[r], ks, r);
                acc[0][j] = basalt::gpu::kr_mul_f16(a0, b, acc[0][j]);
                acc[1][j] = basalt::gpu::kr_mul_f16(a1, b, acc[1][j]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int t = t0 + wm * 32 + i * 16 + basalt::gpu::kr_row(half, m);
            if (t >= tokens) continue;
            if constexpr (GLU) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int r = r0 + wn * 32 + j * 16 + l16;
                    if (r >= n_out) continue;
                    const float g = acc[i][j][m] * inv, v = g / (1.0f + expf(-g)) * (acc[i][j + 2][m] * inv) * out_f;
                    hh[(size_t) t * ld + r] = __builtin_bit_cast(uint16_t, (_Float16) fminf(fmaxf(v, -65504.0f), 65504.0f));
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = r0 + wn * 64 + j * 16 + l16;
                    if (r < n_out) y[(size_t) t * ld + r] = acc[i][j][m] * inv;
                }
            }
        }
#endif
}

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer gg_dense ") + what + ": " + cudaGetErrorString(e));
}

template <int SLICES, bool GLU>
void launch_window(int type, const Win& a, cudaStream_t s) {
    constexpr int per = 128 / (SLICES * (GLU ? 2 : 1));
    const unsigned g = (unsigned) ((a.n_out + per - 1) / per);
    switch (type) {
        case 12: gg_window_kernel<Q4k, SLICES, GLU><<<g, kThreads, 0, s>>>(a); break;
        case 13: gg_window_kernel<Q5k, SLICES, GLU><<<g, kThreads, 0, s>>>(a); break;
        case 18: gg_window_kernel<Iq3xxs, SLICES, GLU><<<g, kThreads, 0, s>>>(a); break;
        case 21: gg_window_kernel<Iq3s, SLICES, GLU><<<g, kThreads, 0, s>>>(a); break;
        case 22: gg_window_kernel<Iq2s, SLICES, GLU><<<g, kThreads, 0, s>>>(a); break;
        default: throw std::runtime_error("museglimmer gg_dense: type " + std::to_string(type));
    }
}

constexpr int kCols = 16;           // columns a launch
constexpr int kGroup = 8;           // a prompt launch's row tiles a group: neighbours share rows and tokens in the caches

}  // namespace
#endif

bool gg_type(int type) { return type == 12 || type == 13 || type == 18 || type == 21 || type == 22; }

bool gg_here() {
#if defined(BASALT_BACKEND_HIP)
    static const bool on = basalt::gpu::kr_gfx_major() == 12;
    return on;
#else
    return false;
#endif
}

void gg_f16(const void* bf16, float f, int64_t n, uint16_t* out, void* stream) {
#if defined(BASALT_BACKEND_HIP)
    gg_f16_kernel<<<(unsigned) ((n + 8 * kThreads - 1) / (8 * kThreads)), kThreads, 0, (cudaStream_t) stream>>>((const uint16_t*) bf16, f, n, out);
    check("f16");
#endif
}

void gg_embed(const GgMat& table, const int32_t* tokens, int rows, float eps, float* x, void* stream) {
#if defined(BASALT_BACKEND_HIP)
    kernels::iq_embed_rows(table.type, table.w, table.rb, tokens, rows, table.K, x, stream);
    if (eps >= 0.0f) gg_rms_kernel<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(x, (int) table.K, eps);
    check("embed");
#endif
}

void gg_product(const GgMat& m, const uint16_t* x, float f, int cols, float* y, int64_t ld, void* stream, int64_t split, int64_t gap) {
#if defined(BASALT_BACKEND_HIP)
    for (int c = 0; c < cols; c += kCols) {
        Win a{};
        a.w = m.w, a.x = x + (size_t) c * m.K, a.y = y + (size_t) c * ld, a.ld = ld, a.rb = (int) m.rb, a.K = (int) m.K, a.n_out = (int) m.rows;
        a.cols = std::min(cols - c, kCols), a.split = split > 0 ? (int) split : a.n_out, a.gap = (int) gap, a.inv = 1.0f / (f * kUp);
        launch_window<4, false>(m.type, a, (cudaStream_t) stream);
    }
    check("product");
#endif
}

void gg_swiglu(const GgMat& gate, const GgMat& up, const uint16_t* x, float f, int cols, uint16_t* h, float out_f, void* stream) {
#if defined(BASALT_BACKEND_HIP)
    if (gate.type != up.type || gate.rows != up.rows || gate.K != up.K) throw std::runtime_error("museglimmer gg_swiglu: gate and up differ");
    for (int c = 0; c < cols; c += kCols) {
        Win a{};
        a.w = gate.w, a.w2 = up.w, a.x = x + (size_t) c * gate.K, a.h = h + (size_t) c * gate.rows, a.rb = (int) gate.rb, a.K = (int) gate.K;
        a.n_out = (int) gate.rows, a.cols = std::min(cols - c, kCols), a.inv = 1.0f / (f * kUp), a.out_f = out_f;
        launch_window<1, true>(gate.type, a, (cudaStream_t) stream);
    }
    check("swiglu");
#endif
}

void gg_prompt_product(const GgMat& m, int64_t r0, int64_t rows, const uint16_t* x, float f, int tokens, float* y, int64_t ld,
                       uint16_t* strip, int64_t strip_values, void* stream) {
#if defined(BASALT_BACKEND_HIP)
    const int64_t per = strip_values / m.K / 128 * 128;
    if (per <= 0) throw std::runtime_error("museglimmer gg_prompt_product: no room for a strip");
    for (int64_t r = 0; r < rows; r += per) {
        const int n = (int) std::min(per, rows - r);
        kernels::iq_dequant_f16(m.type, m.w + (size_t) (r0 + r) * m.rb, (int64_t) n * m.K, strip, stream);
        gg_prompt_kernel<false><<<dim3((unsigned) ((tokens + 127) / 128), (unsigned) ((n + 127) / 128)), kThreads, 0, (cudaStream_t) stream>>>(
            x, strip, nullptr, tokens, n, (int) m.K, 1.0f / f, 1.0f, y + r, nullptr, ld, kGroup);
    }
    check("prompt product");
#endif
}

void gg_prompt_swiglu(const GgMat& gate, const GgMat& up, const uint16_t* x, float f, int tokens, uint16_t* h, float out_f, uint16_t* strip,
                      int64_t strip_values, void* stream) {
#if defined(BASALT_BACKEND_HIP)
    const int64_t per = strip_values / 2 / gate.K / 128 * 128;
    if (per <= 0) throw std::runtime_error("museglimmer gg_prompt_swiglu: no room for a strip");
    for (int64_t r = 0; r < gate.rows; r += per) {
        const int n = (int) std::min(per, gate.rows - r);
        uint16_t* const s2 = strip + (size_t) per * gate.K;
        kernels::iq_dequant_f16(gate.type, gate.w + (size_t) r * gate.rb, (int64_t) n * gate.K, strip, stream);
        kernels::iq_dequant_f16(up.type, up.w + (size_t) r * up.rb, (int64_t) n * up.K, s2, stream);
        gg_prompt_kernel<true><<<dim3((unsigned) ((tokens + 127) / 128), (unsigned) ((n + 63) / 64)), kThreads, 0, (cudaStream_t) stream>>>(
            x, strip, s2, tokens, n, (int) gate.K, 1.0f / f, out_f, nullptr, h + r, gate.rows, 2 * kGroup);
    }
    check("prompt swiglu");
#endif
}

}  // namespace basalt::models::museglimmer
