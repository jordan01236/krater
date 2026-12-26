// Krater (RX 7900 XTX): the int8 and FP8 products of a short prompt read (17 to some hundred tokens).  The 64 x 64 tiles of
// i8_gemm.cu and fp8_gemm.cu fetch 64 columns, wait, multiply, wait: with so few tokens the card stands at the memory's
// latency, and a wide K with few rows leaves most of it empty.  Here a wave owns 16 weight rows and a K range, holds the next
// 128 bytes of each row in registers while it multiplies the last, and reads the activations from the L2; SP waves of a
// group share K and add up in the LDS.
//   int8: exact int32 sums, the tile kernels' bits.   FP8: FP32 sums in K order within a range, then the ranges in order.
// Rows are a multiple of 16, K a multiple of 128 * SP.
#pragma once
#if defined(BASALT_BACKEND_HIP)
#include <cstdlib>
#include <cstring>
#include <type_traits>
namespace basalt::prefill::krater {
#if defined(BASALT_HIP_KR)
using v4i32 = int __attribute__((ext_vector_type(4)));
using v8i32 = int __attribute__((ext_vector_type(8)));
using v8f32 = float __attribute__((ext_vector_type(8)));
using v8u32 = uint32_t __attribute__((ext_vector_type(8)));
using v16f16 = _Float16 __attribute__((ext_vector_type(16)));
// two E4M3 codes in the high bytes of a word -> two FP16 (exact): sign kept, exponent and fraction one down, times 2^8
__device__ __forceinline__ uint32_t e4m3x2(uint32_t hi) {
    using s2 = short __attribute__((ext_vector_type(2)));
    using f2 = _Float16 __attribute__((ext_vector_type(2)));
    s2 s;
    __builtin_memcpy(&s, &hi, 4);
    s = s >> (s2){1, 1};
    uint32_t u;
    __builtin_memcpy(&u, &s, 4);
    u &= 0xBFFFBFFFu;
    f2 f;
    __builtin_memcpy(&f, &u, 4);
    f = f * (f2){(_Float16) 256.0f, (_Float16) 256.0f};
    __builtin_memcpy(&u, &f, 4);
    return u;
}
__device__ __forceinline__ v16f16 e4m3x16(const v4i32& v) {
    v8u32 o;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = (uint32_t) v[i];
        o[2 * i] = e4m3x2(((q & 0xFFu) << 8) | ((q & 0xFF00u) << 16));
        o[2 * i + 1] = e4m3x2(((q >> 8) & 0xFF00u) | (q & 0xFF000000u));
    }
    v16f16 r;
    __builtin_memcpy(&r, &o, 32);
    return r;
}
#endif

// M: 16-token groups of a tile, SP: waves sharing K, F8: FP8 codes and BF16 row scales (else int8 and FP32)
template <int M, int SP, bool F8>
__global__ void __launch_bounds__(256) krater_gemm_kernel(const void* __restrict__ w_, const void* __restrict__ ws, int rows, int K,
                                                          const void* __restrict__ a_, const float* __restrict__ as, int tokens,
                                                          void* __restrict__ dst, int64_t ld, int epi) {
#if defined(BASALT_HIP_KR)
    using Acc = std::conditional_t<F8, v8f32, v8i32>;
    using S = std::conditional_t<F8, float, int>;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l = lane & 15, half = lane >> 4;
    const int sp = wave % SP, KS = K / SP;
    const int r = ((int) blockIdx.x * (8 / SP) + wave / SP) * 16 + l, t0 = (int) blockIdx.y * M * 16;
    if (r - l >= rows) return;   // (a whole wave; no barrier follows when SP == 1, else the group's rows end together)
    const uint8_t* w = (const uint8_t*) w_ + (size_t) r * K + sp * KS;
    const uint8_t* a = (const uint8_t*) a_ + sp * KS;
    const uint8_t* ar[M];
#pragma unroll
    for (int m = 0; m < M; ++m) ar[m] = a + (size_t) min(t0 + m * 16 + l, tokens - 1) * K;   // past the end: read, not stored
    Acc acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = {0, 0, 0, 0, 0, 0, 0, 0};
    v4i32 b[2][8];
#pragma unroll
    for (int j = 0; j < 8; ++j) b[0][j] = __builtin_nontemporal_load((const v4i32*) (w + 16 * j));
#pragma unroll
    for (int j = 0; j < 8; ++j) b[1][j] = __builtin_nontemporal_load((const v4i32*) (w + 128 + 16 * j));
#pragma unroll 1
    for (int k = 0; k < KS; k += 256)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                // the next activations are asked for once the last are used: hoisted, the loads fill the registers and spill
                int off = k + 128 * h + 16 * j;
#pragma unroll
                for (int m = 0; m < M; ++m) asm("" : "+v"(off) : "v"(acc[m][0]));
                v4i32 x[M][2];
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const v4i32* p = (const v4i32*) (ar[m] + off);
                    x[m][0] = p[0];
                    x[m][1] = p[1];
                }
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    if constexpr (F8) {
                        const v16f16 bv = e4m3x16(b[h][j + u]);
#pragma unroll
                        for (int m = 0; m < M; ++m) acc[m] = basalt::gpu::kr_wmma_f16(e4m3x16(x[m][u]), bv, acc[m]);
                    } else {
#pragma unroll
                        for (int m = 0; m < M; ++m)
                            acc[m] = basalt::gpu::kr_wmma_i8(x[m][u], b[h][j + u], acc[m]);
                    }
                }
            }
            int kn = k + 128 * h + 256;
#pragma unroll
            for (int m = 0; m < M; ++m) asm("" : "+v"(kn) : "v"(acc[m][0]));
            if (k + 256 < KS)
#pragma unroll
                for (int j = 0; j < 8; ++j) b[h][j] = __builtin_nontemporal_load((const v4i32*) (w + kn + 16 * j));
        }
    if constexpr (SP > 1) {
        __shared__ S part[8][M][8][32];
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int i = 0; i < 8; ++i) part[wave][m][i][lane] = acc[m][i];
        __syncthreads();
        const int w0 = wave - sp;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m % SP != sp) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                asm volatile("" ::: "memory");
                S s = part[w0][m][i][lane];
#pragma unroll
                for (int q = 1; q < SP; ++q) s += part[w0 + q][m][i][lane];
                acc[m][i] = s;
            }
        }
    }
    const float sw = F8 ? basalt::kernels::f32_from_bf16(((const uint16_t*) ws)[r]) : ((const float*) ws)[r];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        if (SP > 1 && m % SP != sp) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            asm volatile("" ::: "memory");
            const int t = t0 + m * 16 + half + 2 * i;
            if (t >= tokens) continue;
            const float v = (float) acc[m][i] * as[t] * sw;
            const int64_t at = (int64_t) t * ld + r;
            if (epi == 0) ((float*) dst)[at] = v;
            else if (epi == 1) ((float*) dst)[at] += v;
            else ((uint16_t*) dst)[at] = basalt::kernels::bf16_from_f32(v);
        }
    }
#endif
}

// the most tokens these take: -1 as measured on the card (gemm_shape), 0 none (BASALT_KRATER_GEMM)
inline int64_t& gemm_max_tokens() {
    static int64_t v = [] { const char* e = std::getenv("BASALT_KRATER_GEMM"); return e ? (int64_t) std::atoll(e) : (int64_t) -1; }();
    return v;
}
inline bool gemm_gfx11() {
    static const bool ok = [] { hipDeviceProp_t p{}; int d = 0; hipGetDevice(&d); return hipGetDeviceProperties(&p, d) == hipSuccess && std::strncmp(p.gcnArchName, "gfx11", 5) == 0; }();
    return ok;
}
struct GemmShape { int m = 0, sp = 1; unsigned tiles = 1; };
inline GemmShape gemm_shape(int64_t rows, int64_t K, int64_t tokens, bool f8) {
    GemmShape g;
    // measured against the tiles (a bench of both): ahead by a factor of 1.5 to 6 below these, behind above
    const int64_t set = gemm_max_tokens(), most = set >= 0 ? set : f8 || rows <= 1024 ? 343 : 128;
    if (tokens <= 0 || tokens > most || !gemm_gfx11() || rows % 16 != 0 || K % 256 != 0) return g;
    // the weights are read once a tile: as few tiles as the registers allow, then K shared until the card is full
    const int mmax = f8 ? 4 : 8;
    g.tiles = (unsigned) ((tokens + mmax * 16 - 1) / (mmax * 16));
    int64_t m = (tokens + g.tiles * 16 - 1) / (g.tiles * 16);
    g.m = m <= 2 ? 2 : m <= 4 ? 4 : m <= 6 ? 6 : 8;
    while (g.sp < 8 && rows / 16 * g.tiles * g.sp < 768 && g.m * g.sp * 2 <= 32 && K % (512 * g.sp) == 0) g.sp *= 2;
    if (rows % (16 * (8 / g.sp)) != 0) g.m = 0;
    return g;
}
template <bool F8>
inline void gemm_launch(const GemmShape& g, const void* w, const void* ws, int64_t rows, int64_t K, const void* a, const float* as,
                        int64_t tokens, void* dst, int64_t ld, int epi, void* stream) {
    const dim3 grid((unsigned) (rows / (16 * (8 / g.sp))), g.tiles);
    const auto go = [&]<int M, int SP>() {
        krater_gemm_kernel<M, SP, F8><<<grid, 256, 0, (cudaStream_t) stream>>>(w, ws, (int) rows, (int) K, a, as, (int) tokens, dst, ld, epi);
    };
    const auto bysp = [&]<int M>() {
        if (g.sp == 1) go.template operator()<M, 1>();
        else if (g.sp == 2) go.template operator()<M, 2>();
        else if constexpr (M * 4 <= 32) {
            if (g.sp == 4) go.template operator()<M, 4>();
            else if constexpr (M * 8 <= 32) go.template operator()<M, 8>();
        }
    };
    if (g.m == 2) bysp.template operator()<2>();
    else if (g.m == 4) bysp.template operator()<4>();
    else if constexpr (!F8) {
        if (g.m == 6) bysp.template operator()<6>();
        else bysp.template operator()<8>();
    }
}
}  // namespace basalt::prefill::krater
#endif
