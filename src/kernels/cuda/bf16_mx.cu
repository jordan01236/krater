// src/kernels/cuda/bf16_mx.cu - Krater (gfx11): see bf16_mx.hpp. A wave owns a tile of NT x NW products of 16 x 16 and reads both
// inputs straight from the caches (no local memory, no barrier): the eight waves of a block share rows and columns, so most of
// their loads hit. The next step's loads run beside this step's products.
#include "basalt/core/code_unit.hpp"
#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/gpu/hip_mma.cuh"
#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/bf16_mx.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kWavesB = 8;

#if defined(BASALT_HIP_KR)
using v16b = basalt::gpu::wmma_v16bf16;
using v8f = basalt::gpu::wmma_v8f32;
using v4u = unsigned __attribute__((ext_vector_type(4), aligned(4)));
using gv4 = const __attribute__((address_space(1))) v4u;

__device__ __forceinline__ basalt::gpu::kr_bf16 row_of(const uint16_t* p, int half) {   // this lane's values of the sixteen of its row
    v4u a[basalt::gpu::kKrVals / 8];
#pragma unroll
    for (int i = 0; i < basalt::gpu::kKrVals / 8; ++i) a[i] = *(gv4*) (uintptr_t) (p + basalt::gpu::kr_from(half) + 8 * i);
    basalt::gpu::kr_bf16 r;
    __builtin_memcpy(&r, a, sizeof r);
    return r;
}
__device__ __forceinline__ v16b row16(const uint16_t* p) {   // sixteen values of this lane's row
    v4u a[2];
    a[0] = *(gv4*) (uintptr_t) p;
    a[1] = *(gv4*) (uintptr_t) (p + 8);
    v16b r;
    __builtin_memcpy(&r, a, 32);
    return r;
}
#endif

// NT * 16 rows of x and NW * 16 rows of w a wave; BX waves of a block along x, the others along w.
template <int NT, int NW, int BX, bool LO>
__global__ void __launch_bounds__(kWavesB * 32) bf16_mx_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ xl,
                                                             const uint16_t* __restrict__ w, float* __restrict__ y, int rows,
                                                             int n_out, int K, int64_t ld, int add) {
#if defined(BASALT_HIP_KR)
    constexpr int BW = kWavesB / BX;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31, r = lane & 15, half = lane >> 4;
    const int t0 = (int) (blockIdx.y * BX + wave / BW) * NT * 16, n0 = (int) (blockIdx.x * BW + wave % BW) * NW * 16;
    if (t0 >= rows || n0 >= n_out) return;
    v8f acc[NT][NW];
    const uint16_t *px[NT], *pl[NT], *pw[NW];
    basalt::gpu::kr_bf16 a[NT], l[NT], b[NW];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
#pragma unroll
        for (int j = 0; j < NW; ++j) acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
        const size_t t = (size_t) min(t0 + i * 16 + r, rows - 1);
        px[i] = x + t * K, a[i] = row_of(px[i], half);
        if constexpr (LO) pl[i] = xl + t * K, l[i] = row_of(pl[i], half);
    }
#pragma unroll
    for (int j = 0; j < NW; ++j) pw[j] = w + (size_t) min(n0 + j * 16 + r, n_out - 1) * K, b[j] = row_of(pw[j], half);
#pragma unroll 1
    for (int k = 0; k < K; k += 16) {
        const int q = k + 16 < K ? k + 16 : 0;
        basalt::gpu::kr_bf16 a2[NT], l2[NT], b2[NW];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            a2[i] = row_of(px[i] + q, half);
            if constexpr (LO) l2[i] = row_of(pl[i] + q, half);
        }
#pragma unroll
        for (int j = 0; j < NW; ++j) b2[j] = row_of(pw[j] + q, half);
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                acc[i][j] = basalt::gpu::kr_mul_bf16(a[i], b[j], acc[i][j]);
                if constexpr (LO) acc[i][j] = basalt::gpu::kr_mul_bf16(l[i], b[j], acc[i][j]);
            }
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            a[i] = a2[i];
            if constexpr (LO) l[i] = l2[i];
        }
#pragma unroll
        for (int j = 0; j < NW; ++j) b[j] = b2[j];
    }
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int n = n0 + j * 16 + r;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int t = t0 + i * 16 + basalt::gpu::kr_row(half, m);
                if (t < rows && n < n_out) y[(size_t) t * ld + n] = add ? y[(size_t) t * ld + n] + acc[i][j][m] : acc[i][j][m];
            }
        }
#endif
}

template <int NT, int NW, int BX, bool LO>
void launch(const uint16_t* w, int n_out, int K, const uint16_t* x, const uint16_t* xl, int rows, float* y, int64_t ld, void* stream, bool add) {
    constexpr int R = NT * 16 * BX, N = NW * 16 * (kWavesB / BX);
    const dim3 grid((unsigned) ((n_out + N - 1) / N), (unsigned) ((rows + R - 1) / R));
    bf16_mx_kernel<NT, NW, BX, LO><<<grid, kWavesB * 32, 0, (cudaStream_t) stream>>>(x, xl, w, y, rows, n_out, K, ld, add);
}

}  // namespace

bool bf16_mx_here() {
#if defined(BASALT_BACKEND_HIP)
    static const bool on = std::getenv("BASALT_KRATER_ROCBLAS") == nullptr;   // measuring: the library's product instead
    return on && basalt::gpu::kr_card("bf16mx");
#else
    return false;
#endif
}

bool bf16_mx_product(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, const uint16_t* x_lo, int64_t rows, float* y,
                     int64_t ld_y, void* stream, bool add) {
#if defined(BASALT_BACKEND_HIP)
    if (K <= 0 || K % 16 != 0 || !bf16_mx_here()) return false;
    constexpr int64_t kSlice = 1536;   // more rows at once fall out of the caches
    for (int64_t t = 0; t < rows; t += kSlice) {
        const int n = (int) std::min(kSlice, rows - t);
        const uint16_t *xs = x + t * K, *ls = x_lo ? x_lo + t * K : nullptr;
        float* ys = y + t * ld_y;
        if (x_lo) launch<2, 4, 4, true>(w, (int) n_out, (int) K, xs, ls, n, ys, ld_y, stream, add);
        else if (n_out < 384) launch<2, 2, 4, false>(w, (int) n_out, (int) K, xs, ls, n, ys, ld_y, stream, add);
        else launch<4, 4, 2, false>(w, (int) n_out, (int) K, xs, ls, n, ys, ld_y, stream, add);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "bf16_mx_product: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#else
    return false;
#endif
}

}  // namespace basalt::kernels

BASALT_CODE_UNIT(bf16_mx)
