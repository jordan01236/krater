// src/kernels/cuda/bf16_jobs.cu - Krater (gfx11): see bf16_jobs.hpp. A group's four waves share four rows of the weights, a wave a
// quarter of the columns: every weight is asked for in the wave's first instructions, and the launch is one wave deep.
#include "basalt/core/code_unit.hpp"
#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/bf16_jobs.hpp"
#include "basalt/log.hpp"

#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kPR = 4, kPW = 4, kPT = 4;   // rows of the weights and waves a group, tokens a launch column

#if defined(BASALT_HIP_KR)
template <int XMASK>
__device__ __forceinline__ float lane_xor(float v) {
    const int b = (int) __float_as_uint(v);
    return __uint_as_float((uint32_t) __builtin_amdgcn_update_dpp(b, b, 0x160 + XMASK, 15, 15, true));
}
#endif

struct JobSet {
    Bf16Job j[kBf16Jobs];
    int first[kBf16Jobs];   // the launch's first block of each
};

/// N4: float4 a lane (K = 512 N4)
template <int N4>
__global__ void __launch_bounds__(kPW * 32) bf16_jobs_kernel(JobSet js, int rows) {
#if defined(BASALT_HIP_KR)
    constexpr int K = 512 * N4;
    __shared__ float part[kPW][16];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, bx = (int) blockIdx.x;
    const int k = bx >= js.first[2] ? 2 : bx >= js.first[1] ? 1 : 0;
    const Bf16Job j = js.j[k];
    const int row = (bx - js.first[k]) * kPR, t0 = blockIdx.y * kPT, nt = min(kPT, rows - t0);
    const float* x = j.x;
    const uint16_t* w = j.w + (size_t) row * K;
    float* y = j.y + (size_t) t0 * j.ld + row;
    uint2 wv[kPR][N4];
    float4 xv[kPT][N4];
#pragma unroll
    for (int r = 0; r < kPR; ++r)
#pragma unroll
        for (int c = 0; c < N4; ++c) wv[r][c] = reinterpret_cast<const uint2*>(w + (size_t) r * K)[tid + c * kPW * 32];
#pragma unroll
    for (int t = 0; t < kPT; ++t)
#pragma unroll
        for (int c = 0; c < N4; ++c) xv[t][c] = reinterpret_cast<const float4*>(x + (size_t) (t0 + (t < nt ? t : 0)) * K)[tid + c * kPW * 32];
    float a[16];
#pragma unroll
    for (int r = 0; r < kPR; ++r)
#pragma unroll
        for (int t = 0; t < kPT; ++t) {
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < N4; ++c) {
                s = fmaf(__uint_as_float(wv[r][c].x << 16), xv[t][c].x, s);
                s = fmaf(__uint_as_float(wv[r][c].x & 0xffff0000u), xv[t][c].y, s);
                s = fmaf(__uint_as_float(wv[r][c].y << 16), xv[t][c].z, s);
                s = fmaf(__uint_as_float(wv[r][c].y & 0xffff0000u), xv[t][c].w, s);
            }
            a[t * kPR + r] = s;
        }
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = (lane & 1 ? a[2 * i + 1] : a[2 * i]) + lane_xor<1>(lane & 1 ? a[2 * i] : a[2 * i + 1]);
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = (lane & 2 ? a[2 * i + 1] : a[2 * i]) + lane_xor<2>(lane & 2 ? a[2 * i] : a[2 * i + 1]);
#pragma unroll
    for (int i = 0; i < 2; ++i) a[i] = (lane & 4 ? a[2 * i + 1] : a[2 * i]) + lane_xor<4>(lane & 4 ? a[2 * i] : a[2 * i + 1]);
    const float v = (lane & 8 ? a[1] : a[0]) + lane_xor<8>(lane & 8 ? a[0] : a[1]);
    const uint32_t o = __builtin_amdgcn_permlanex16(__float_as_uint(v), __float_as_uint(v), 0x76543210u, 0xfedcba98u, false, false);
    if (lane < 16) part[wave][lane] = v + __uint_as_float(o);   // lane l: row l & 3 of token l >> 2
    __syncthreads();
    if (tid < nt * kPR) y[(size_t) (tid >> 2) * j.ld + (tid & 3)] = (part[0][tid] + part[2][tid]) + (part[1][tid] + part[3][tid]);
#endif
}

}  // namespace

bool bf16_jobs_product(const Bf16Job* jobs, int n_jobs, int64_t K, int rows, void* stream) {
#if defined(BASALT_BACKEND_HIP)
    static const bool on = std::getenv("BASALT_KRATER_PAIR") == nullptr;   // measuring: a launch each
    if (!on || !basalt::gpu::kr_card("jobs") || rows <= 0 || rows > 16 || n_jobs < 1 || n_jobs > kBf16Jobs || (K != 3072 && K != 2048)) return false;
    JobSet js;
    int blocks = 0;
    for (int i = 0; i < kBf16Jobs; ++i) {
        js.first[i] = i < n_jobs ? blocks : 1 << 30;
        if (i >= n_jobs) continue;
        if (jobs[i].n <= 0 || jobs[i].n % kPR != 0 || jobs[i].ld < jobs[i].n) return false;
        js.j[i] = jobs[i];
        blocks += (int) jobs[i].n / kPR;
    }
    const dim3 g((unsigned) blocks, (unsigned) ((rows + kPT - 1) / kPT));
    const auto s = (cudaStream_t) stream;
    if (K == 3072) bf16_jobs_kernel<6><<<g, kPW * 32, 0, s>>>(js, rows);
    else bf16_jobs_kernel<4><<<g, kPW * 32, 0, s>>>(js, rows);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "bf16_jobs_product: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#else
    return false;
#endif
}

}  // namespace basalt::kernels

BASALT_CODE_UNIT(bf16_jobs)
