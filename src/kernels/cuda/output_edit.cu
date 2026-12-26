// src/kernels/cuda/output_edit.cu - the directions of an output edit taken out of rows (basalt/kernels/output_edit.hpp).
#include "basalt/core/code_unit.hpp"
#include "basalt/kernels/output_edit.hpp"

#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kHeld = 32;   // values a thread holds: rows up to 8192

// The block's sums of v[0 .. n) (every thread gets them), in a fixed order.
__device__ __forceinline__ void block_sums(float* v, int n, float (*part)[kThreads / 32], float* total) {
    for (int j = 0; j < n; ++j) {
        float t = v[j];
#pragma unroll
        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if ((threadIdx.x & 31) == 0) part[j][threadIdx.x >> 5] = t;
    }
    __syncthreads();
    if (threadIdx.x < n) {
        float t = 0.f;
        for (int i = 0; i < kThreads / 32; ++i) t += part[threadIdx.x][i];
        total[threadIdx.x] = t;
    }
    __syncthreads();
    for (int j = 0; j < n; ++j) v[j] = total[j];
    __syncthreads();
}

__global__ void __launch_bounds__(kThreads) output_edit_kernel(float* __restrict__ y1, float* __restrict__ y2, const float* __restrict__ b,
                                                               int rank, int rows, int width, float eps) {
    pdl_wait();
    __shared__ float part[kEditRank][kThreads / 32];
    __shared__ float total[kEditRank];
    const int tid = threadIdx.x, n = width / kThreads, r = blockIdx.x;
    float* y = (r < rows ? y1 + (size_t) r * width : y2 + (size_t) (r - rows) * width) + tid;
    float v[kHeld];
#pragma unroll
    for (int i = 0; i < kHeld; ++i) v[i] = i < n ? y[i * kThreads] : 0.f;
    float c[kEditRank];
    for (int j = 0; j < rank; ++j) {
        const float* d = b + (size_t) j * width + tid;
        float t = 0.f;
        for (int i = 0; i < n; ++i) t += d[i * kThreads] * v[i];
        c[j] = t;
    }
    block_sums(c, rank, part, total);
    const float* s = b + (size_t) rank * width;
    for (int j = 0; j < rank; ++j) {
        const float* d = b + (size_t) j * width + tid;
        const float f = c[j] * s[j];
        for (int i = 0; i < n; ++i) v[i] -= f * d[i * kThreads];
    }
    if (eps >= 0.f) {
        float t = 0.f;
        for (int i = 0; i < n; ++i) t += v[i] * v[i];
        block_sums(&t, 1, part, total);
        const float inv = 1.0f / sqrtf(t / (float) width + eps);
        for (int i = 0; i < n; ++i) v[i] *= inv;
    }
#pragma unroll
    for (int i = 0; i < kHeld; ++i)
        if (i < n) y[i * kThreads] = v[i];
}

}  // namespace

void output_edit(float* y, float* y2, const EditSite& e, int rows, int width, float renorm_eps, void* stream) {
    if (rows <= 0 || !e) return;
    if (width % kThreads || width > kHeld * kThreads || e.rank > kEditRank)
        throw std::invalid_argument("output_edit: a width not a multiple of 256 up to 8192, or more than 8 directions");
    launch_pdl(output_edit_kernel, dim3((unsigned) (y2 ? 2 * rows : rows)), dim3(kThreads), 0, (cudaStream_t) stream, y, y2, e.b, e.rank, rows,
               width, renorm_eps);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess)
        throw std::runtime_error(std::string("output_edit: ") + cudaGetErrorString(err));
}

}  // namespace basalt::kernels
