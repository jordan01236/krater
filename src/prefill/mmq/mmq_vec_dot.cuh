// SPDX-License-Identifier: MIT
// The int8 tensor-core dot products over shared-memory tiles.
// llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d (https://github.com/ggml-org/llama.cpp),
// ggml/src/ggml-cuda/mmq-vec-dot.cuh.  Copyright (c) 2023-2026 The ggml authors.  MIT licence: see THIRD_PARTY_LICENSES.
#pragma once

#include "vecdotq.cuh"
#include "mma.cuh"

using namespace ggml_cuda_mma;

#include "mmq.cuh"

#if defined(__HIPCC__) && (defined(BASALT_HIP_GFX11) || defined(BASALT_HIP_GFX12))
#define BASALT_MMQ_HIP_WMMA 1
#if defined(BASALT_HIP_GFX12)
#define BASALT_MMQ_HIP_GFX12 1
#endif

typedef int mmq_v2i32 __attribute__((ext_vector_type(2)));
typedef int mmq_v4i32 __attribute__((ext_vector_type(4)));
typedef int mmq_v8i32 __attribute__((ext_vector_type(8)));

template <ggml_type type, int J, bool fallback, mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_q8_1_wmma(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp / 16;

    const int lane = threadIdx.x;
    const int l16  = lane & 15;
    const int lh   = lane >> 4;

    y += (threadIdx.y % ntx) * (16 * MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2 * MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;
    const half2 * y_ds = (const half2 *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    float dA[ntx][8][MMQ_TILE_NE_K / QI8_0];
#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
#if defined(BASALT_MMQ_HIP_GFX12)
            const int i = i0 + n * 16 + lh * 8 + r;
#else
            const int i = i0 + n * 16 + lh + 2 * r;
#endif
#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
                dA[n][r][k01 / QI8_0] = x_df[i * sram_stride + (k00 + k01) / QI8_0];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * 16) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            const int k0 = k00 + k01;
            const int kb = k01 / QI8_0;
            const int * yp = y_qs + (j0 + l16) * MMQ_TILE_Y_K + k01;
            const float dB = (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4)
                ?             y_df[(j0 + l16) * MMQ_TILE_Y_K + k01 / QI8_1]
                : __low2float(y_ds[(j0 + l16) * MMQ_TILE_Y_K + k01 / QI8_1]);
#if defined(BASALT_MMQ_HIP_GFX12)
            const mmq_v2i32 vb0 = {yp[lh * 2 + 0], yp[lh * 2 + 1]};
            const mmq_v2i32 vb1 = {yp[4 + lh * 2 + 0], yp[4 + lh * 2 + 1]};
#else
            const mmq_v4i32 vb0 = {yp[0], yp[1], yp[2], yp[3]};
            const mmq_v4i32 vb1 = {yp[4], yp[5], yp[6], yp[7]};
#endif
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                const int * xp = x_qs + (i0 + n * 16 + l16) * sram_stride + k0;
                mmq_v8i32 ci = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(BASALT_MMQ_HIP_GFX12)
                const mmq_v2i32 va0 = {xp[lh * 2 + 0], xp[lh * 2 + 1]};
                const mmq_v2i32 va1 = {xp[4 + lh * 2 + 0], xp[4 + lh * 2 + 1]};
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va0, true, vb0, ci, false);
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va1, true, vb1, ci, false);
#else
                const mmq_v4i32 va0 = {xp[0], xp[1], xp[2], xp[3]};
                const mmq_v4i32 va1 = {xp[4], xp[5], xp[6], xp[7]};
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va0, true, vb0, ci, false);
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va1, true, vb1, ci, false);
#endif
                float * sp = sum + ((j0 / 16) + n) * 8;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    sp[r] += (float) ci[r] * dA[n][r][kb] * dB;
                }
            }
        }
    }
}

// The other tile layouts on WMMA.  A warp's 16 rows and 16 columns are the product's own: no lane shuffles.
static __device__ __forceinline__ int mmq_wmma_row(const int lh, const int r) {   // the row of a lane's rth result
#if defined(BASALT_MMQ_HIP_GFX12)
    return lh * 8 + r;
#else
    return lh + 2 * r;
#endif
}

struct mmq_wmma_op {   // 16 bytes of a row (or column) as the instruction takes them
#if defined(BASALT_MMQ_HIP_GFX12)
    mmq_v2i32 v;
#else
    mmq_v4i32 v;
#endif
    __device__ __forceinline__ mmq_wmma_op(const int * p, const int lh) {
#if defined(BASALT_MMQ_HIP_GFX12)
        v = mmq_v2i32{p[lh * 2 + 0], p[lh * 2 + 1]};
#else
        v = mmq_v4i32{p[0], p[1], p[2], p[3]};
#endif
    }
    explicit __device__ __forceinline__ mmq_wmma_op(const int fill) { v = fill; }
};

static __device__ __forceinline__ mmq_v8i32 mmq_wmma(const mmq_wmma_op & a, const mmq_wmma_op & b, const mmq_v8i32 c) {
#if defined(BASALT_MMQ_HIP_GFX12)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a.v, true, b.v, c, false);
#else
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a.v, true, b.v, c, false);
#endif
}

// A scale and a minimum per 32 values (Q5_1, Q4_K, Q5_K, IQ1_S) against DS4 activations.
template <ggml_type type, int J, bool fallback>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_1_q8_1_wmma(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp / 16;
    const int l16 = threadIdx.x & 15, lh = threadIdx.x >> 4;

    y += (threadIdx.y % ntx) * (16 * MMQ_TILE_Y_K);
    const half2 * x_dm = (const half2 *) x + 2 * MMQ_TILE_NE_K;
    const int   * y_qs = y + 4;
    const half2 * y_dm = (const half2 *) y;
    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    float2 dmA[ntx][8][MMQ_TILE_NE_K / QI8_1];
#pragma unroll
    for (int n = 0; n < ntx; ++n)
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int kb = 0; kb < MMQ_TILE_NE_K / QI8_1; ++kb)
                dmA[n][r][kb] = __half22float2(x_dm[(i0 + n * 16 + mmq_wmma_row(lh, r)) * sram_stride + k00 / QI8_1 + kb]);

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * 16) {
#pragma unroll
        for (int kb = 0; kb < MMQ_TILE_NE_K / QI8_1; ++kb) {
            const int k01 = kb * QI8_1;
            const int * yp = y_qs + (j0 + l16) * MMQ_TILE_Y_K + k01;
            const float2 dsB = __half22float2(y_dm[(j0 + l16) * MMQ_TILE_Y_K + kb]);
            const mmq_wmma_op b0(yp, lh), b1(yp + 4, lh);
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                const int * xp = x + (i0 + n * 16 + l16) * sram_stride + k00 + k01;
                mmq_v8i32 c = {0, 0, 0, 0, 0, 0, 0, 0};
                c = mmq_wmma(mmq_wmma_op(xp, lh), b0, c);
                c = mmq_wmma(mmq_wmma_op(xp + 4, lh), b1, c);
                float * sp = sum + ((j0 / 16) + n) * 8;
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    sp[r] += dmA[n][r][kb].x * dsB.x * (float) c[r] + dmA[n][r][kb].y * dsB.y;
            }
        }
    }
}

// A scale per 16 values (Q3_K, Q6_K, IQ1_M, IQ2_XS, IQ2_S, NVFP4) against D4 activations.
template <ggml_type type, int J, bool fallback>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_wmma(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp / 16;
    const int l16 = threadIdx.x & 15, lh = threadIdx.x >> 4;

    y += (threadIdx.y % ntx) * (16 * MMQ_TILE_Y_K);
    const float * x_df = (const float *) x + 2 * MMQ_TILE_NE_K;
    const int   * y_qs = y + 4;
    const float * y_df = (const float *) y;
    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#pragma unroll 1
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;
        float dA[ntx][8][2];
#pragma unroll
        for (int n = 0; n < ntx; ++n)
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    dA[n][r][h] = x_df[(i0 + n * 16 + mmq_wmma_row(lh, r)) * sram_stride + k0 / 4 + h];
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx * 16) {
            const int * yp = y_qs + (j0 + l16) * MMQ_TILE_Y_K + k01;
            const float dB = y_df[(j0 + l16) * MMQ_TILE_Y_K + k01 / QI8_1];
            const mmq_wmma_op b0(yp, lh), b1(yp + 4, lh);
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                const int * xp = x + (i0 + n * 16 + l16) * sram_stride + k0;
                const mmq_v8i32 z = {0, 0, 0, 0, 0, 0, 0, 0};
                const mmq_v8i32 c0 = mmq_wmma(mmq_wmma_op(xp, lh), b0, z);
                const mmq_v8i32 c1 = mmq_wmma(mmq_wmma_op(xp + 4, lh), b1, z);
                float * sp = sum + ((j0 / 16) + n) * 8;
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    sp[r] += dB * ((float) c0[r] * dA[n][r][0] + (float) c1[r] * dA[n][r][1]);
            }
        }
    }
}

// Q2_K: a scale and a minimum per 16 values, against D2S6 activations (the last 32 values' sums come from the product
// with ones, as in the mma variant).
template <ggml_type type, int J, bool fallback>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q2_K_q8_1_wmma(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp / 16;
    const int l16 = threadIdx.x & 15, lh = threadIdx.x >> 4;

    y += (threadIdx.y % ntx) * (16 * MMQ_TILE_Y_K);
    const half2 * x_dm = (const half2 *) x + 2 * MMQ_TILE_NE_K;
    const int   * y_qs = y + 4;
    const half2 * y_ds = (const half2 *) y;
    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#pragma unroll
    for (int kb = 0; kb < MMQ_TILE_NE_K / QI8_1; ++kb) {
        const int k01 = kb * QI8_1, k0 = k00 + k01;
        float2 dmA[ntx][8][2];
#pragma unroll
        for (int n = 0; n < ntx; ++n)
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    dmA[n][r][h] = __half22float2(x_dm[(i0 + n * 16 + mmq_wmma_row(lh, r)) * sram_stride + k0 / 4 + h]);
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx * 16) {
            const int j = j0 + l16;
            const int * yp = y_qs + j * MMQ_TILE_Y_K + k01;
            const float2 d2 = __half22float2(y_ds[j * MMQ_TILE_Y_K]);
            const float dB = kb < 2 ? d2.x : d2.y;
            const mmq_wmma_op b0(yp, lh), b1(yp + 4, lh);
            const mmq_v8i32 z = {0, 0, 0, 0, 0, 0, 0, 0};
            float2 sB;                                    // the activations' sums over the two groups of 16
            if (kb < 3) {
                sB = __half22float2(y_ds[j * MMQ_TILE_Y_K + 1 + kb]);
            } else {
                const mmq_wmma_op one(0x01010101);
                sB.x = (float) mmq_wmma(one, b0, z)[0] * dB;
                sB.y = (float) mmq_wmma(one, b1, z)[0] * dB;
            }
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                const int * xp = x + (i0 + n * 16 + l16) * sram_stride + k0;
                const mmq_v8i32 c0 = mmq_wmma(mmq_wmma_op(xp, lh), b0, z);
                const mmq_v8i32 c1 = mmq_wmma(mmq_wmma_op(xp + 4, lh), b1, z);
                float * sp = sum + ((j0 / 16) + n) * 8;
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    sp[r] += dB * ((float) c0[r] * dmA[n][r][0].x + (float) c1[r] * dmA[n][r][1].x)
                             - dmA[n][r][0].y * sB.x - dmA[n][r][1].y * sB.y;
            }
        }
    }
}
#endif

template <ggml_type type, int J, bool fallback, mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;
    const half2 * y_ds = (const half2 *) y;

    tile_A A[ntx][MMQ_TILE_NE_K/QI8_0];
    float dA[ntx][tile_C::ne/2][MMQ_TILE_NE_K/QI8_0];

    const int i0 = (threadIdx.y/ntx)*rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/QI8_0], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_A::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
                const int k0 = k00 + k01;

                dA[n][l][k01/QI8_0] = x_df[i*sram_stride + k0/QI8_0];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            tile_B B;
            float dB[tile_C::ne/2];

            load_generic(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K); // faster than load_ldmatrix

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                    dB[l] =             y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
                } else {
                    dB[l] = __low2float(y_ds[j*MMQ_TILE_Y_K + k01/QI8_1]);
                }
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n][k01/QI8_0], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l]*dA[n][l/2][k01/QI8_0]*dB[l%2];
                }
            }
        }
    }
}

// Formats with a per-block scale and minimum (Q5_1, Q4_K, Q5_K) against DS4 activations: d_x*d_y*dot + m_x*s_y.
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    typedef tile<16,  8, int> tile_A;
    typedef tile< 8,  8, int> tile_B;
    typedef tile<16,  8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_dm = (const half2 *) y;

    tile_A   A[ntx][MMQ_TILE_NE_K/QI8_1];
    float2 dmA[ntx][tile_C::ne/2][MMQ_TILE_NE_K/QI8_1];

    const int i0 = (threadIdx.y/ntx)*rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/QI8_1], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_A::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
                const int k0 = k00 + k01;

                dmA[n][l][k01/QI8_1] = __half22float2(x_dm[i*sram_stride + k0/QI8_1]);
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            tile_B   B;
            float2 dsB[tile_C::ne/2];

            load_generic(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K); // faster than load_ldmatrix

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dsB[l] = __half22float2(y_dm[j*MMQ_TILE_Y_K + k01/QI8_1]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n][k01/QI8_1], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA[n][l/2][k01/QI8_1].x*dsB[l%2].x*C.x[l];
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA[n][l/2][k01/QI8_1].y*dsB[l%2].y;
                }
            }
        }
    }
}

// Q2_K: a scale and a minimum per 16 values, against D2S6 activations
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q2_K_q8_1_mma(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {

    typedef tile<16, 4, int> tile_A;
    typedef tile<16, 8, int> tile_A_8;
    typedef tile< 8, 4, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + MMQ_TILE_NE_K*2;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

    const int i0 = (threadIdx.y / ntx) * (ntx*tile_A::I);

    tile_A  A[ntx][8];
    float  dA[ntx][tile_C::ne/2][8];
    float  mA[ntx][tile_C::ne/2][8];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            const int k0 = k00 + k01;

            load_ldmatrix(((tile_A_8 *) A[n])[k01/QI8_1], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }
    }

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1/2) {
                const int k0 = k00 + k01;

                const float2 dm = __half22float2(x_dm[i*sram_stride + k0/(QI8_1/2)]);

                dA[n][l][k01/(QI8_1/2)] = dm.x;
                mA[n][l][k01/(QI8_1/2)] = dm.y;
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
        float2 dB[tile_C::ne/2];

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int j = j0 + tile_C::get_j(l);

            dB[l] = __half22float2(y_ds[j*MMQ_TILE_Y_K]);
        }

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            tile_B B[2];

            // Here load_generic is faster than load_ldmatrix.
            load_generic(B[0], y_qs + j0*MMQ_TILE_Y_K + (k01 + 0),         MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0*MMQ_TILE_Y_K + (k01 + tile_B::J), MMQ_TILE_Y_K);

            tile_C Cm[2];
            if (k01 >= MMQ_TILE_NE_K * 3/4) {
                tile_A A1;
                A1.x[0] = 0x01010101;
                A1.x[1] = 0x01010101;
                mma(Cm[0], A1, B[0]);
                mma(Cm[1], A1, B[1]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C Cd[2];

                mma(Cd[0], A[n][k01/4 + 0], B[0]);
                mma(Cd[1], A[n][k01/4 + 1], B[1]);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    float tmp = Cd[0].x[l]*dA[n][l/2][k01/4 + 0] + Cd[1].x[l]*dA[n][l/2][k01/4 + 1];
                    if (k01 >= MMQ_TILE_NE_K * 3/4) {
                        tmp -= Cm[0].x[l]*mA[n][l/2][k01/4 + 0] + Cm[1].x[l]*mA[n][l/2][k01/4 + 1];
                    }
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += tmp*(k01 < MMQ_TILE_NE_K/2 ? dB[l%2].x : dB[l%2].y);
                }
            }
        }

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K * 3/4; k01 += QI8_1) {
            float2 sB[tile_C::ne/2];

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                sB[l] = __half22float2(y_ds[j*MMQ_TILE_Y_K + (1 + k01/QI8_1)]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] -= mA[n][l/2][k01/4 + 0]*sB[l%2].x;
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] -= mA[n][l/2][k01/4 + 1]*sB[l%2].y;
                }
            }
        }
    }
}

// Used for Q3_K, IQ2_S, and IQ2_XS:
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {

    typedef tile<16, 4, int> tile_A;
    typedef tile<16, 8, int> tile_A_8;
    typedef tile< 8, 4, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * (ntx*tile_A::I);

#if defined(__HIPCC__)
#pragma unroll 1
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QR3_K*VDR_Q3_K_Q8_1_MMQ) {
        tile_A A0[ntx], A1[ntx];
        float dA0[ntx][tile_C::ne/2], dA1[ntx][tile_C::ne/2];
        const int k0 = k00 + k01;
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            tile_A_8 a8;
            load_ldmatrix(a8, x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
            A0[n].x[0] = a8.x[0]; A0[n].x[1] = a8.x[1];
            A1[n].x[0] = a8.x[2]; A1[n].x[1] = a8.x[3];
#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);
                dA0[n][l] = x_df[i*sram_stride + (k0 + 0)/4];
                dA1[n][l] = x_df[i*sram_stride + (k0 + 4)/4];
            }
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B[2];
            float dB[tile_C::ne/2];

            load_generic(B[0], y_qs + j0*MMQ_TILE_Y_K + (k01 + 0),         MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0*MMQ_TILE_Y_K + (k01 + tile_B::J), MMQ_TILE_Y_K);

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);
                dB[l] = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C[2];
                mma(C[0], A0[n], B[0]);
                mma(C[1], A1[n], B[1]);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dB[l%2]*(C[0].x[l]*dA0[n][l/2] + C[1].x[l]*dA1[n][l/2]);
                }
            }
        }
    }
#else
    tile_A  A[ntx][8];
    float  dA[ntx][tile_C::ne/2][8];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            const int k0 = k00 + k01;

            load_ldmatrix(((tile_A_8 *) A[n])[k01/8], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
                const int k0 = k00 + k01;

                dA[n][l][k01/4] = x_df[i*sram_stride + k0/4];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QR3_K*VDR_Q3_K_Q8_1_MMQ) {
            tile_B B[2];
            float dB[tile_C::ne/2];

            // Here load_generic is faster than load_ldmatrix.
            load_generic(B[0], y_qs + j0*MMQ_TILE_Y_K + (k01 + 0),         MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0*MMQ_TILE_Y_K + (k01 + tile_B::J), MMQ_TILE_Y_K);

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dB[l] = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C[2];
                mma(C[0], A[n][k01/4 + 0], B[0]);
                mma(C[1], A[n][k01/4 + 1], B[1]);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dB[l%2]*(C[0].x[l]*dA[n][l/2][k01/4 + 0] + C[1].x[l]*dA[n][l/2][k01/4 + 1]);
                }
            }
        }
    }
#endif
}
