// src/kernels/cuda/bf16_mx_attn.cu - Krater (gfx11): see bf16_mx_attention in bf16_mx.hpp. A wave takes 16 queries of a head over
// all keys: a step's 16 scores a query on the matrix unit, their exponentials beside a running maximum, their values on the
// matrix unit again. Nothing but the tiles is read, nothing but the result written; a block's waves walk the same tiles.
#include "basalt/core/code_unit.hpp"
#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/gpu/hip_mma.cuh"
#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/bf16_mx.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kWaves = 8, kT = 16, kTile = kT * kT;   // values a tile

// Head h's rows c * 16 .. + 15 as tiles [heads][chunks][hd / 16][16][16]: a row's 16 values together, or (`cols`) a value's 16 rows.
__global__ void tiles_kernel(const uint16_t* __restrict__ x, int n, int width, int hd, int cols, uint16_t* __restrict__ out) {
    const int c = blockIdx.x, h = blockIdx.y, chunks = (n + kT - 1) / kT;
    uint16_t* o = out + ((size_t) h * chunks + c) * hd * kT;
    for (int i = threadIdx.x; i < hd * kT; i += blockDim.x) {
        const int t = i / kTile, a = i % kTile / kT, b = i % kT, r = c * kT + (cols ? b : a), v = t * kT + (cols ? a : b);
        o[i] = r < n ? x[(size_t) r * width + h * hd + v] : 0;
    }
}

#if defined(BASALT_HIP_KR)
using v16b = basalt::gpu::wmma_v16bf16;
using v8f = basalt::gpu::wmma_v8f32;
using v4u = unsigned __attribute__((ext_vector_type(4), aligned(4)));
using gv4 = const __attribute__((address_space(1))) v4u;
__device__ __forceinline__ v16b row16(const uint16_t* p) {
    v4u a[2];
    a[0] = *(gv4*) (uintptr_t) p;
    a[1] = *(gv4*) (uintptr_t) (p + 8);
    v16b r;
    __builtin_memcpy(&r, a, 32);
    return r;
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}
__device__ __forceinline__ float other_half(float v) {   // the lane 16 away
    const uint32_t u = __float_as_uint(v);
    return __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
}
#endif

// HT = hd / 16 tiles a chunk, G of them loaded ahead.
template <int HT, int G>
__global__ void __launch_bounds__(kWaves * 32) bf16_mx_attn_kernel(const uint16_t* __restrict__ qt, const uint16_t* __restrict__ kt,
                                                                  const uint16_t* __restrict__ vt, int n, int heads, float scale,
                                                                  uint16_t* __restrict__ out) {
#if defined(BASALT_HIP_KR)
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31, r = lane & 15, half = lane >> 4;
    const int tile = (int) blockIdx.x * kWaves + wave, h = blockIdx.y, chunks = (n + kT - 1) / kT;
    if (tile >= chunks) return;
    const size_t head = (size_t) h * chunks * HT * kTile;
    const uint16_t *kp = kt + head + r * kT, *vp = vt + head + r * kT;
    v16b q[HT];
    v8f o[HT];
#pragma unroll
    for (int t = 0; t < HT; ++t) q[t] = row16(qt + head + ((size_t) tile * HT + t) * kTile + r * kT), o[t] = {0, 0, 0, 0, 0, 0, 0, 0};
    float mo = -INFINITY, sum = 0.f;
    const auto load = [&](int c, int t0, v16b* d) {   // tiles t0.. of chunk c: its keys' HT, then its values'
#pragma unroll
        for (int i = 0; i < G; ++i) {
            const int t = t0 + i;
            d[i] = row16((t < HT ? kp : vp) + ((size_t) c * HT + (t < HT ? t : t - HT)) * kTile);
        }
        asm volatile("" ::: "memory");
    };
    v16b cur[G];
    load(0, 0, cur);
#pragma unroll 1
    for (int c = 0; c < chunks; ++c) {
        v8f s = {0, 0, 0, 0, 0, 0, 0, 0};
        v16b p;
#pragma unroll
        for (int t0 = 0; t0 < 2 * HT; t0 += G) {
            v16b nxt[G];
            if (t0 + G < 2 * HT) load(c, t0 + G, nxt);
            else load(c + 1 < chunks ? c + 1 : c, 0, nxt);
            if (t0 == HT) {   // the scores are in: this lane has its query's keys 2m + half
                float mx = -INFINITY, e[8];
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    e[m] = c * kT + 2 * m + half < n ? s[m] * scale : -INFINITY;
                    mx = fmaxf(mx, e[m]);
                }
                mx = fmaxf(mx, other_half(mx));
                if (mx > mo) {
                    const float f = __expf(mo - mx);
#pragma unroll
                    for (int t = 0; t < HT; ++t) o[t] *= f;
                    sum *= f, mo = mx;
                }
                uint32_t w[8];
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const float a = __expf(e[m] - mo), b = other_half(a);
                    sum += a;
                    w[m] = half ? pack_bf16(b, a) : pack_bf16(a, b);
                }
                __builtin_memcpy(&p, w, 32);
            }
#pragma unroll
            for (int i = 0; i < G; ++i) {
                const int t = t0 + i;
                if (t < HT) s = basalt::gpu::kr_wmma_bf16(cur[i], q[t], s);
                else o[t - HT] = basalt::gpu::kr_wmma_bf16(cur[i], p, o[t - HT]);
            }
#pragma unroll
            for (int i = 0; i < G; ++i) cur[i] = nxt[i];
        }
    }
    const float inv = 1.f / (sum + other_half(sum));
    const int row = tile * kT + r;
    if (row >= n) return;
    uint16_t* y = out + ((size_t) row * heads + h) * HT * kT;
#pragma unroll
    for (int t = 0; t < HT; ++t)
#pragma unroll
        for (int m = 0; m < 8; ++m) y[t * kT + 2 * m + half] = (uint16_t) pack_bf16(o[t][m] * inv, 0.f);
#endif
}

}  // namespace

size_t bf16_mx_attention_scratch(int64_t n, int64_t heads, int64_t hd) { return (size_t) (3 * ((n + kT - 1) / kT * kT) * heads * hd * 2); }

bool bf16_mx_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, int n, int heads, int hd, float scale, uint16_t* out,
                       void* scratch, void* stream) {
    if (n <= 0 || (hd != 64 && hd != 128) || !bf16_mx_here()) return false;
    const int chunks = (n + kT - 1) / kT;
    const size_t part = (size_t) chunks * kT * heads * hd;
    uint16_t* t = (uint16_t*) scratch;
    const cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid((unsigned) chunks, (unsigned) heads), waves((unsigned) ((chunks + kWaves - 1) / kWaves), (unsigned) heads);
    const uint16_t* from[3] = {q, k, v};
    for (int i = 0; i < 3; ++i) tiles_kernel<<<grid, 256, 0, st>>>(from[i], n, heads * hd, hd, i == 2, t + i * part);
    if (hd == 128) bf16_mx_attn_kernel<8, 2><<<waves, kWaves * 32, 0, st>>>(t, t + part, t + 2 * part, n, heads, scale, out);
    else bf16_mx_attn_kernel<4, 2><<<waves, kWaves * 32, 0, st>>>(t, t + part, t + 2 * part, n, heads, scale, out);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "bf16_mx_attention: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace basalt::kernels

BASALT_CODE_UNIT(bf16_mx_attn)
