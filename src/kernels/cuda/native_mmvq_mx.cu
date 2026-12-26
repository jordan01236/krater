// src/kernels/cuda/native_mmvq_mx.cu - native_mmvq for MXFP8 (type 46) and BF16 (type 30) rows on tensor cores, against
// the Q8_1 activations of every other native_mmvq type (see include/basalt/kernels/native_mmvq.hpp).
//
// The arithmetic of nvfp4_grouped_mma.cuh's MXFP8 experts (mx_tile_mma): a block of 8 or 16 weight rows, its 8 logical
// warps taking the rows' 32-value blocks u = w + 8 j in turn; each block is two k16 MMAs from zero on exact operands
// (E4M3 codes and int8 values as f16, or BF16 weights and int8 values as bf16), then added as (d_x d_w) times that to
// one of four fp32 chains (j mod 4). Each logical warp's chains are added as (c0 + c2) + (c1 + c3), the warps as
// ((w0 + w4) + (w2 + w6)) + ((w1 + w5) + (w3 + w7)). A 16-warp block pairs (c0, c2) on warps 0..7 and (c1, c3) on
// warps 8..15; a 32-warp block splits all four chains across four physical warps per logical warp (wp = 8 c + w). All
// variants replay the exact same tree, so every output is bitwise identical across warp counts, row block sizes, load
// widths, and column counts.
#include "basalt/core/code_unit.hpp"
#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "mx_mma.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace basalt::kernels {
namespace {

constexpr int kMxBlock = 132;   // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes
constexpr int kRowsPerBlock = 16;

template <int TY>
__host__ __device__ constexpr int64_t row_bytes(int n_in) {
    return TY == 46 ? (int64_t) n_in / 128 * kMxBlock : (int64_t) n_in * 2;
}

int device_sms(cudaStream_t stream) {
    static std::atomic<int> known[64];
    int dev = -1;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && !defined(__HIPCC__)
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        // cudaStreamGetDevice is disallowed on a capturing stream (even under Relaxed mode) and invalidates the
        // capture; fall through to cudaGetDevice while capturing.
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (cudaStreamGetDevice(stream, &dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = -1;
            }
        } else if (ce != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#else
    (void) stream;
#endif
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    if (dev < 0 || dev >= 64) return 0;
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            v = sms;
        } else {
            (void) cudaGetLastError();
            v = -1;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

#if defined(__HIPCC__)
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    return *reinterpret_cast<const uint4*>(p);
}

template <int WPB>
__device__ __forceinline__ uint32_t ld_mx_u32(const void* p) {
    return __ldg(reinterpret_cast<const uint32_t*>(p));
}
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Read-only weight load for MXFP8: wide blocks (16 or 32 warps, >= 4 superblocks per step) add a 256B L2 prefetch
// hint on the read-only path (without evict_first, so resident L2 data for adjacent kernels is not displaced); 8-warp
// blocks keep plain __ldg to avoid L2 over-fetching across high concurrent row counts.
template <int WPB>
__device__ __forceinline__ uint32_t ld_mx_u32(const void* p) {
    if constexpr (WPB >= 16) {
        uint32_t v;
        asm volatile("ld.global.nc.L2::256B.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
        return v;
    } else {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
}
#endif

/// Stage: rows [row0, row0 + RPB) of `w_base` times columns [col0, col0 + 8 CT) of `x_base` (column c at
/// `x_base + c * x_col_words`), written to `y_base + (col0 + col) * y_col_stride + row0 + row`.
/// WPB is 8 (4 chains/warp), 16 (2 chains/warp), or 32 (1 chain/warp); RPB is 8 or 16 rows/block.
/// BF16_U4 uses 16-byte cache-streaming loads for BF16. GATHER: the block's rows are w_base's rows gather[row0 + i]
/// (written at row0 + i as before), each the bits it has in place.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, bool GATHER = false>
__device__ __forceinline__ void mx_mmvq_stage(const uint8_t* __restrict__ w_base, const uint32_t* __restrict__ x_base,
                                              float* __restrict__ y_base, int n_in, int ncols, int64_t x_col_words,
                                              int64_t y_col_stride, int row0, int col0, int tid, float* s_part,
                                              const int* __restrict__ gather = nullptr, int n_listed = 0) {
#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
    static_assert(WPB == 8 || WPB == 16 || WPB == 32);
    static_assert(RPB == 8 || RPB == 16);
    constexpr int kThreads = 32 * WPB;
    constexpr int kChains = 32 / WPB;
    constexpr int kQ = RPB == 16 ? 4 : 2;
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wp_lo = wp & 7, wp_hi = wp >> 3;
    const int nb = n_in / 32;
    const int64_t rb = row_bytes<TY>(n_in);
    // a list's last block: the places past its count hold whatever the buffer had, so they read the block's first row
    const auto listed = [&](int i) { return (int64_t) gather[row0 + i < n_listed ? row0 + i : row0]; };
    const uint8_t* wra = w_base + (GATHER ? listed(g) : (int64_t) (row0 + g)) * rb;
    const uint8_t* wrb = GATHER ? w_base + listed(8 + g) * rb : wra + 8 * rb;
    // the thread's activation columns: B fragment column 8 ct + g, C fragment columns 8 ct + 2 t and the next
    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g, c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = cg < ncols ? x_base + (int64_t) cg * x_col_words : nullptr;
        x0[ct] = c0 < ncols ? x_base + (int64_t) c0 * x_col_words : nullptr;
        x1[ct] = c0 + 1 < ncols ? x_base + (int64_t) (c0 + 1) * x_col_words : nullptr;
    }
    float acc[CT][kChains][kQ] = {};
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int src0 = (g << 2) | (t >> 1), src1 = src0 | 2;
#pragma unroll 4
    for (int m = 0; m < (nb + WPB - 1) / WPB; ++m) {
        const int u = wp + WPB * m;
        if (u >= nb) break;   // warp-uniform: the warps past the row's last block
        const int s = kChains == 1 ? 0 : (m & (kChains - 1));
        uint32_t a0[4], a1[4];
        float dwa = 1.0f, dwb = 1.0f;
        if constexpr (TY == 46) {
            const uint8_t* ba = wra + (u >> 2) * kMxBlock;
            const uint8_t* qa = ba + 4 + 32 * (u & 3) + 4 * t;
            const uint32_t wa0 = ld_mx_u32<WPB>(qa);
            const uint32_t wa1 = ld_mx_u32<WPB>(qa + 16);
            a0[0] = mxmma::e4m3x2_half2(wa0);
            a0[2] = mxmma::e4m3x2_half2(wa0 >> 16);
            a1[0] = mxmma::e4m3x2_half2(wa1);
            a1[2] = mxmma::e4m3x2_half2(wa1 >> 16);
            // Keep the 4-byte UE8M0 header on read-only L1 (__ldg): 4 warps share each superblock's header.
            dwa = mxmma::ue8m0_f32(__ldg(ba + (u & 3)));
            if constexpr (RPB == 16) {
                const uint8_t* bb = wrb + (u >> 2) * kMxBlock;
                const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;
                const uint32_t wb0 = ld_mx_u32<WPB>(qb);
                const uint32_t wb1 = ld_mx_u32<WPB>(qb + 16);
                a0[1] = mxmma::e4m3x2_half2(wb0);
                a0[3] = mxmma::e4m3x2_half2(wb0 >> 16);
                a1[1] = mxmma::e4m3x2_half2(wb1);
                a1[3] = mxmma::e4m3x2_half2(wb1 >> 16);
                dwb = mxmma::ue8m0_f32(__ldg(bb + (u & 3)));
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        } else if constexpr (BF16_U4) {   // four lanes read 64 contiguous bytes via 16-byte streaming loads, then shuffle
            const uint4 qa = ld_cs_u4(wra + 64 * u + 16 * t);
            const uint32_t a0_lo_x = __shfl_sync(0xffffffffu, qa.x, src0);
            const uint32_t a0_lo_y = __shfl_sync(0xffffffffu, qa.y, src0);
            const uint32_t a0_hi_x = __shfl_sync(0xffffffffu, qa.z, src0);
            const uint32_t a0_hi_y = __shfl_sync(0xffffffffu, qa.w, src0);
            const uint32_t a1_lo_x = __shfl_sync(0xffffffffu, qa.x, src1);
            const uint32_t a1_lo_y = __shfl_sync(0xffffffffu, qa.y, src1);
            const uint32_t a1_hi_x = __shfl_sync(0xffffffffu, qa.z, src1);
            const uint32_t a1_hi_y = __shfl_sync(0xffffffffu, qa.w, src1);
            a0[0] = (t & 1) ? a0_hi_x : a0_lo_x; a0[2] = (t & 1) ? a0_hi_y : a0_lo_y;
            a1[0] = (t & 1) ? a1_hi_x : a1_lo_x; a1[2] = (t & 1) ? a1_hi_y : a1_lo_y;
            if constexpr (RPB == 16) {
                const uint4 qb = ld_cs_u4(wrb + 64 * u + 16 * t);
                const uint32_t b0_lo_x = __shfl_sync(0xffffffffu, qb.x, src0);
                const uint32_t b0_lo_y = __shfl_sync(0xffffffffu, qb.y, src0);
                const uint32_t b0_hi_x = __shfl_sync(0xffffffffu, qb.z, src0);
                const uint32_t b0_hi_y = __shfl_sync(0xffffffffu, qb.w, src0);
                const uint32_t b1_lo_x = __shfl_sync(0xffffffffu, qb.x, src1);
                const uint32_t b1_lo_y = __shfl_sync(0xffffffffu, qb.y, src1);
                const uint32_t b1_hi_x = __shfl_sync(0xffffffffu, qb.z, src1);
                const uint32_t b1_hi_y = __shfl_sync(0xffffffffu, qb.w, src1);
                a0[1] = (t & 1) ? b0_hi_x : b0_lo_x; a0[3] = (t & 1) ? b0_hi_y : b0_lo_y;
                a1[1] = (t & 1) ? b1_hi_x : b1_lo_x; a1[3] = (t & 1) ? b1_hi_y : b1_lo_y;
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        } else {   // values 4 t .. 4 t + 3 and 16 + 4 t .. as bf16 pairs
            const uint2 va0 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 4 * t)));
            const uint2 va1 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 16 + 4 * t)));
            a0[0] = va0.x; a0[2] = va0.y;
            a1[0] = va1.x; a1[2] = va1.y;
            if constexpr (RPB == 16) {
                const uint2 vb0 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 4 * t)));
                const uint2 vb1 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 16 + 4 * t)));
                a0[1] = vb0.x; a0[3] = vb0.y;
                a1[1] = vb1.x; a1[3] = vb1.y;
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        }
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform: the column tiles past the call's columns
            const uint32_t q0 = xg[ct] ? __ldg(xg[ct] + 9 * u + 1 + t) : 0u;
            const uint32_t q1 = xg[ct] ? __ldg(xg[ct] + 9 * u + 5 + t) : 0u;
            const float d0 = x0[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
            const float d1 = x1[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
            float c[4];
            if constexpr (TY == 46) {
                uint32_t b00, b01, b10, b11;
                mxmma::s8x4_half2(q0, b00, b01);
                mxmma::s8x4_half2(q1, b10, b11);
                mxmma::mma_f16_k16(c, a0, b00, b01, kZero);
                mxmma::mma_f16_k16(c, a1, b10, b11, c);
                acc[ct][s][0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc[ct][s][0]);
                acc[ct][s][1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc[ct][s][1]);
                if constexpr (RPB == 16) {
                    acc[ct][s][2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[ct][s][2]);
                    acc[ct][s][3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[ct][s][3]);
                }
            } else {
                mxmma::mma_bf16_k16(c, a0, mxmma::s8x2_bf16x2(q0), mxmma::s8x2_bf16x2(q0 >> 16), kZero);
                mxmma::mma_bf16_k16(c, a1, mxmma::s8x2_bf16x2(q1), mxmma::s8x2_bf16x2(q1 >> 16), c);
                acc[ct][s][0] = __fmaf_rn(d0, c[0], acc[ct][s][0]);
                acc[ct][s][1] = __fmaf_rn(d1, c[1], acc[ct][s][1]);
                if constexpr (RPB == 16) {
                    acc[ct][s][2] = __fmaf_rn(d0, c[2], acc[ct][s][2]);
                    acc[ct][s][3] = __fmaf_rn(d1, c[3], acc[ct][s][3]);
                }
            }
        }
    }
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform
        if (ct > 0) __syncthreads();
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            const int col = 2 * t + (q & 1), row = 8 * (q >> 1) + g;
            float val;
            if constexpr (WPB == 8) {
                const float u0 = __fadd_rn(acc[ct][0][q], acc[ct][2][q]);
                const float u1 = __fadd_rn(acc[ct][1][q], acc[ct][3][q]);
                val = __fadd_rn(u0, u1);
            } else if constexpr (WPB == 16) {
                val = __fadd_rn(acc[ct][0][q], acc[ct][1][q]);
            } else {
                val = acc[ct][0][q];
            }
            s_part[(col * RPB + row) * (WPB + 1) + wp_hi * 8 + wp_lo] = val;
        }
        __syncthreads();
        for (int idx = tid; idx < 8 * RPB; idx += kThreads) {
            const int row = idx & (RPB - 1), col = idx / RPB;
            if (col0 + 8 * ct + col >= ncols) continue;
            const float* p = s_part + (col * RPB + row) * (WPB + 1);
            float wv[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if constexpr (WPB == 8) {
                    wv[w] = p[w];
                } else if constexpr (WPB == 16) {
                    wv[w] = __fadd_rn(p[w], p[8 + w]);
                } else {
                    const float u0 = __fadd_rn(p[w], p[16 + w]);
                    const float u1 = __fadd_rn(p[8 + w], p[24 + w]);
                    wv[w] = __fadd_rn(u0, u1);
                }
            }
            const float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
            const float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
            y_base[(int64_t) (col0 + 8 * ct + col) * y_col_stride + row0 + row] = __fadd_rn(r0, r1);
        }
    }
#else
    (void) w_base; (void) x_base; (void) y_base; (void) n_in; (void) ncols;
    (void) x_col_words; (void) y_col_stride; (void) row0; (void) col0; (void) tid; (void) s_part; (void) gather;
    __trap();
#endif
}

/// Rows [RPB * blockIdx.x, + RPB) times columns [8 CT blockIdx.y, + 8 CT) of the Q8_1 activations X (column c's blocks at
/// X + 9 c (n_in / 32) words). TY 46: block_mxfp8 rows; TY 30: BF16 rows.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, int Width = 0>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                           float* __restrict__ Y, int n_in, int n_out, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    if constexpr (Width) n_in = Width;
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, BF16_U4, RPB>(W, X, Y, n_in, ncols, x_col_words, (int64_t) n_out,
                                             (int) blockIdx.x * RPB, (int) blockIdx.y * 8 * CT, (int) threadIdx.x,
                                             s_part);
}

/// Two equal-shape matrices sharing one Q8_1 input: blockIdx.y selects matrix 0 or 1, blockIdx.z the column tile.
template <int TY, int CT, int WPB, int RPB = 16>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_pair_kernel(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1, const uint32_t* __restrict__ X,
    float* __restrict__ Y0, float* __restrict__ Y1, int n_in, int n_out, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const uint8_t* W = blockIdx.y == 0 ? W0 : W1;
    float* Y = blockIdx.y == 0 ? Y0 : Y1;
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, false, RPB>(W, X, Y, n_in, ncols, x_col_words, (int64_t) n_out,
                                           (int) blockIdx.x * RPB, (int) blockIdx.z * 8 * CT, (int) threadIdx.x,
                                           s_part);
}

/// Block-diagonal grouped variant: group blockIdx.y, rows [RPB * blockIdx.x, + RPB), columns [8 CT blockIdx.z, + 8 CT).
template <int TY, int CT, int WPB = 8, int RPB = 16>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_grouped_kernel(const uint8_t* __restrict__ W,
                                                                   const uint32_t* __restrict__ X,
                                                                   float* __restrict__ Y, int n_in, int n_out,
                                                                   int n_groups, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const int grp = (int) blockIdx.y;
    const int64_t rb = row_bytes<TY>(n_in);
    const int64_t group_x_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, false, RPB>(W + (int64_t) grp * n_out * rb, X + (int64_t) grp * group_x_words,
                                           Y + (int64_t) grp * n_out, n_in, ncols, (int64_t) n_groups * group_x_words,
                                           (int64_t) n_groups * n_out, (int) blockIdx.x * RPB,
                                           (int) blockIdx.z * 8 * CT, (int) threadIdx.x, s_part);
}

/// Listed rows: column blockIdx.y's rows list[c * cap + i] for i < count[c] (16 a block), their logits into
/// y[c * cap + i]. A last block that the list does not fill reads its first row in the places left over.
__global__ void __launch_bounds__(512) mx_mmvq_rows_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                           int n_in, const int* __restrict__ list,
                                                           const int* __restrict__ count, int cap, float* __restrict__ Y) {
    __shared__ float s_part[8 * 16 * (16 + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const int c = (int) blockIdx.y, row0 = (int) blockIdx.x * 16;
    if (row0 >= count[c]) return;   // block-uniform
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<46, 1, 16, false, 16, true>(W, X + (int64_t) c * x_col_words, Y + (int64_t) c * cap, n_in, 1,
                                              x_col_words, 0, row0, 0, (int) threadIdx.x, s_part, list + (int64_t) c * cap, count[c]);
}

#if defined(__HIPCC__)
// E4M3 codes (two bytes of `word` picked by `sel`) as F16 at 2^-8 of their value by a shift, exactly, subnormals too.
__device__ __forceinline__ uint32_t e4m3x2_f16x2_256th(uint32_t word, uint32_t sel) {
    using s16x2 = short __attribute__((ext_vector_type(2)));
    const s16x2 p = __builtin_bit_cast(s16x2, __builtin_amdgcn_perm(0u, word, sel)) >> (short) 1;   // the sign doubled ...
    return __builtin_bit_cast(uint32_t, p) & 0xBF80BF80u;                                            // ... and its copy cleared
}

// Krater: MXFP8 rows for gfx11 without its matrix units (a WMMA product was half as fast and lost the device twice at the
// first reading, LiveKernelEvent 141, though it passed its tests: do not try it again). A wave reads one row's 128 codes at once, lane l the four at 4 l,
// and multiplies them with its own four activations of up to four columns (F16 pair dots into FP32): a row's code word is
// converted once for all columns. The 16 rows' sums fold across the lanes in halves, every step half the values, so that
// lane l ends with row l & 15; the waves, which share the row's superblocks in turn, are added in halves too. A column's bits
// depend on neither the columns beside it nor the row's place: the listed rows (GATHER) have those of the whole matrix.
constexpr int kDotRows = 16, kDotWaves = 4;

// ACT: a group takes 32 rows (two teams of four waves) and leaves relu(cap tanh(y / cap))^2 of them as one q8_1 block in Y
// ([ncols][y_stride / 32] blocks) in place of the sums: a gateless expert's hidden row, for the product after it.
// LOAD: the scheduler spreads the sixteen rows' loads between the four columns' products, and a wave then waits for memory many
// times a pass (4096 -> 3072, four columns: 26.6 us for 13 MB). 1: a pass's loads all go out at the end of the pass before, 18.0
// us. 0: as the compiler places them, the fastest with ACT and, inside a window, for tall matrices. The bits are the same.
template <int CT, bool GATHER, bool ACT = false, int LOAD = 0>
__global__ void __launch_bounds__(kDotWaves * (ACT ? 64 : 32)) mxfp8_mmvq_dot_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                                      float* __restrict__ Y, int n_in, int64_t y_stride, int ncols,
                                                                      const int* __restrict__ list, const int* __restrict__ count,
                                                                      float cap) {
#if defined(BASALT_HIP_KR)
    using half2 = _Float16 __attribute__((ext_vector_type(2)));
    __shared__ float part[kDotWaves * (ACT ? 2 : 1)][CT][32];
    pdl_wait();
    const int tid = threadIdx.x, lane = tid & 31, put = tid >> 5, y0 = blockIdx.y * CT;
    const int wave = LOAD != 0 ? (int) __builtin_amdgcn_readfirstlane(put % kDotWaves) : put % kDotWaves;
    const int row0 = ACT ? (blockIdx.x * 2 + put / kDotWaves) * kDotRows : blockIdx.x * kDotRows;
    if (GATHER && row0 >= count[y0]) return;   // block-uniform
    const int64_t rb = (int64_t) (n_in / 128) * kMxBlock;
    const uint8_t* wr[kDotRows];
#pragma unroll
    for (int r = 0; r < kDotRows; ++r) {
        if constexpr (GATHER) wr[r] = W + (int64_t) list[y0 * y_stride + (row0 + r < count[y0] ? row0 + r : row0)] * rb;   // each column its own list
        else wr[r] = W + (int64_t) (row0 + r) * rb;
    }
    // A column past the last multiplies the matrix's first bytes and is dropped: column 0 twice made three columns slower
    // than four, and a branch around the load made every width up to twice as slow.
    const uint32_t* xc[CT];
#pragma unroll
    for (int c = 0; c < CT; ++c) xc[c] = y0 + c < ncols ? X + (int64_t) (y0 + c) * (n_in / 32 * 9) : reinterpret_cast<const uint32_t*>(W);
    float acc[kDotRows][CT];
#pragma unroll
    for (int r = 0; r < kDotRows; ++r)
#pragma unroll
        for (int c = 0; c < CT; ++c) acc[r][c] = 0.0f;
    const int b = lane >> 3;   // the lane's 32-value block of a superblock
    struct Pass { uint32_t w[kDotRows], s[kDotRows], x[CT], d[CT]; } now;
    const auto fetch = [&](int j) {
#pragma unroll
        for (int c = 0; c < CT; ++c) {
            const uint32_t* q = xc[c] + j * 36 + 9 * b;
            now.x[c] = q[1 + (lane & 7)], now.d[c] = q[0];
        }
#pragma unroll
        for (int r = 0; r < kDotRows; ++r) {
            const uint8_t* blk = wr[r] + j * kMxBlock;
            now.w[r] = reinterpret_cast<const uint32_t*>(blk + 4)[lane];
            now.s[r] = blk[b];
        }
        __asm__ volatile("" ::: "memory");   // no load sinks below this
    };
    if constexpr (LOAD != 0) fetch(wave);
#pragma unroll 1
    for (int j = wave; j < n_in / 128; j += kDotWaves) {
        if constexpr (LOAD != 0) {
#pragma unroll
            for (int r = 0; r < kDotRows; ++r) __asm__ volatile("" : "+v"(now.w[r]), "+v"(now.s[r]));
        }
        half2 xv[CT][2];
        float d[CT];
#pragma unroll
        for (int c = 0; c < CT; ++c) {
            uint32_t lo, hi;
            if constexpr (LOAD != 0) {
                mxmma::s8x4_half2(now.x[c], lo, hi);
                xv[c][0] = __builtin_bit_cast(half2, lo), xv[c][1] = __builtin_bit_cast(half2, hi);
                d[c] = __half2float(__ushort_as_half((unsigned short) (now.d[c] & 0xffffu))) * 512.0f;   // 2^8 the codes', 2 the bias'
            } else {   // the order of these lines decides the schedule: taking both words first made four columns 1.7 times slower
                const uint32_t* q = xc[c] + j * 36 + 9 * b;
                mxmma::s8x4_half2(q[1 + (lane & 7)], lo, hi);
                xv[c][0] = __builtin_bit_cast(half2, lo), xv[c][1] = __builtin_bit_cast(half2, hi);
                d[c] = __half2float(__ushort_as_half((unsigned short) (q[0] & 0xffffu))) * 512.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < kDotRows; ++r) {
            const uint8_t* blk = wr[r] + j * kMxBlock;
            const uint32_t w = LOAD != 0 ? now.w[r] : reinterpret_cast<const uint32_t*>(blk + 4)[lane];
            const int e = (int) (LOAD != 0 ? now.s[r] : blk[b]) - 128;   // the scale's exponent, biased by 128
            const half2 a0 = __builtin_bit_cast(half2, e4m3x2_f16x2_256th(w, 0x010C000Cu));
            const half2 a1 = __builtin_bit_cast(half2, e4m3x2_f16x2_256th(w, 0x030C020Cu));
#pragma unroll
            for (int c = 0; c < CT; ++c) {
                const float dot = __builtin_amdgcn_fdot2(a1, xv[c][1], __builtin_amdgcn_fdot2(a0, xv[c][0], 0.0f, false), false);
                acc[r][c] = __fmaf_rn(__builtin_amdgcn_ldexpf(d[c], e), dot, acc[r][c]);
            }
        }
        if constexpr (LOAD != 0)
            if (j + kDotWaves < n_in / 128) fetch(j + kDotWaves);
    }
    // The dpp builtin is an integer one: given a float it returns the bits as a NUMBER (v_cvt_f32_i32_dpp), so the bits are cast.
    // xmask 1, 2, 4, 8: each lane keeps the half of the rows its bit names and takes its partner's part of them
    const auto fold = [&](float a, float z, bool bit, auto swap) { return (bit ? z : a) + swap(bit ? a : z); };
#pragma unroll
    for (int c = 0; c < CT; ++c) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i][c] = fold(acc[2 * i][c], acc[2 * i + 1][c], lane & 1, [](float v) { return __uint_as_float((uint32_t) __builtin_amdgcn_update_dpp((int) __float_as_uint(v), (int) __float_as_uint(v), 0x161, 15, 15, true)); });
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i][c] = fold(acc[2 * i][c], acc[2 * i + 1][c], lane & 2, [](float v) { return __uint_as_float((uint32_t) __builtin_amdgcn_update_dpp((int) __float_as_uint(v), (int) __float_as_uint(v), 0x162, 15, 15, true)); });
#pragma unroll
        for (int i = 0; i < 2; ++i) acc[i][c] = fold(acc[2 * i][c], acc[2 * i + 1][c], lane & 4, [](float v) { return __uint_as_float((uint32_t) __builtin_amdgcn_update_dpp((int) __float_as_uint(v), (int) __float_as_uint(v), 0x164, 15, 15, true)); });
        const float v = fold(acc[0][c], acc[1][c], lane & 8, [](float u) { return __uint_as_float((uint32_t) __builtin_amdgcn_update_dpp((int) __float_as_uint(u), (int) __float_as_uint(u), 0x168, 15, 15, true)); });
        const uint32_t o = __builtin_amdgcn_permlanex16(__float_as_uint(v), __float_as_uint(v), 0x76543210u, 0xfedcba98u, false, false);
        part[put][c][lane] = v + __uint_as_float(o);
    }
    __syncthreads();
    if constexpr (ACT) {
        if (put >= CT || y0 + put >= ncols) return;   // whole waves
        const int r = lane & 15, t = lane >> 4 << 2;
        const float y = (part[t][put][r] + part[t + 2][put][r]) + (part[t + 1][put][r] + part[t + 3][put][r]);
        const float g = fmaxf(cap * tanhf(y / cap), 0.0f), v = g * g;
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = q8_1_finite(amax / 127.0f);
        uint8_t* q = reinterpret_cast<uint8_t*>(Y) + ((int64_t) (y0 + put) * (y_stride / 32) + blockIdx.x) * 36;
        reinterpret_cast<int8_t*>(q + 4)[lane] = q8_1_quant(v, d, amax);
        if (lane == 0) *reinterpret_cast<decltype(q8_1_ds(d, sum))*>(q) = q8_1_ds(d, sum);
        return;
    }
    if (tid >= kDotRows * CT) return;
    const int r = tid & 15, c = tid >> 4;
    if (y0 + c >= ncols) return;
    Y[(int64_t) (y0 + c) * y_stride + row0 + r] = (part[0][c][r] + part[2][c][r]) + (part[1][c][r] + part[3][c][r]);
#endif
}

// BASALT_KRATER_DOT=0: the replayed fragments instead.
bool dot_product() {
    static const bool on = std::getenv("BASALT_KRATER_DOT") == nullptr || std::getenv("BASALT_KRATER_DOT")[0] != '0';
    return on && basalt::gpu::kr_card("dot");
}
#endif

template <int TY>
void launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % (TY == 46 ? 128 : 32) != 0)
        throw std::invalid_argument(TY == 46 ? "native MXFP8 MMVQ requires n_in a positive multiple of 128"
                                             : "native BF16 MMVQ requires n_in a positive multiple of 32");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 / BF16 MMVQ requires n_out a multiple of 16");
    if (ncols <= 0) throw std::invalid_argument("native MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native MXFP8 / BF16 MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const int row_blocks = n_out / kRowsPerBlock;
    const int y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int nb = n_in / 32;
    const dim3 grid((unsigned) row_blocks, (unsigned) y_tiles);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
#if defined(__HIPCC__)
    if (TY == 46 && dot_product()) {
        const auto go = [&](auto kernel, int ct) {
            launch_pdl(kernel, dim3((unsigned) (n_out / kDotRows), (unsigned) ((ncols + ct - 1) / ct)), dim3(kDotWaves * 32), 0, s, w, x, y,
                       n_in, (int64_t) n_out, ncols, (const int*) nullptr, (const int*) nullptr, 0.0f);
        };
        const auto width = [&](auto load) {
            constexpr int L = decltype(load)::value;
            if (ncols == 1) go(mxfp8_mmvq_dot_kernel<1, false, false, L>, 1);
            else if (ncols == 2) go(mxfp8_mmvq_dot_kernel<2, false, false, L>, 2);
            else go(mxfp8_mmvq_dot_kernel<4, false, false, L>, 4);   // 3 too: a kernel of three columns took 2.5 times as long
        };
        static const bool as_was = std::getenv("BASALT_KRATER_MMVQ_LOADS") != nullptr && std::getenv("BASALT_KRATER_MMVQ_LOADS")[0] == '0';   // measuring
        if (as_was) width(std::integral_constant<int, 0>{});
        else if (n_in >= 4096 || (ncols > 2 && basalt::gpu::kr_gfx_major() == 12)) width(std::integral_constant<int, 1>{});   // RDNA4 waits most with four columns
        else width(std::integral_constant<int, 0>{});   // alone the bundled loads win here too, in the engine's window they lost
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
            throw std::runtime_error(std::string("native MXFP8 MMVQ launch: ") + cudaGetErrorString(e));
        return;
    }
#endif
    if constexpr (TY == 46) {
        const int sms = device_sms(s);
        const int blocks = row_blocks * y_tiles;
        // Wave-fit warp and row-block selection from SM count and K length:
        // - <= sms/4 blocks with long K (ct==1): 8 rows/block x 32 warps doubles active SM occupancy.
        // - <= sms blocks with long K: 32 warps/block fills a single wave at 1 block/SM.
        // - <= 2*sms blocks (nb>=48) or multi-wave rows of nb>=96: 16 warps/block fits 2 blocks/SM in one wave and
        //   widens contiguous per-row bursts without spilling into a partial 32-warp tail wave (a [18432 x 3072] at
        //   T=1: 41.0 -> 38.9 us; [3072 x 1536]: 8.2 -> 6.1 us; a [262144 x 3072] head: 537 -> 500 us).
        const bool narrow_32w = ct == 1 && nb >= 128 && sms > 0 && blocks <= sms / 4;
        const bool wide_32w = ct <= 2 && nb >= 128 && sms > 0 && blocks <= sms;
        const bool mid_16w = ct <= 2 && sms > 0 && ((blocks <= 2 * sms && nb >= 48) || nb >= 96);
        if (ct == 1) {
            if (narrow_32w) {
                const dim3 grid8((unsigned) (n_out / 8), (unsigned) y_tiles);
                launch_pdl(mx_mmvq_kernel<46, 1, 32, false, 8>, grid8, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (wide_32w) {
                launch_pdl(mx_mmvq_kernel<46, 1, 32, false, 16>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w && n_out == 3072 && n_in == 1536) {
                // Three full iterations for the short output projection.
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 16, 1536>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w && n_out == 3072 && (n_in == 12288 || (n_in == 4096 && ncols <= 4))) {
                // Spread longer rows over more blocks without changing which warps sum a row.
                const dim3 grid8((unsigned) (n_out / 8), (unsigned) y_tiles);
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 8>, grid8, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w && n_in == 3072) {
                // Six full iterations per warp. Keep the same two accumulation chains and reduction.
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 16, 3072>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w) {
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else {
                launch_pdl(mx_mmvq_kernel<46, 1, 8, false, 16>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            }
        } else if (ct == 2) {
            if (wide_32w) {
                launch_pdl(mx_mmvq_kernel<46, 2, 32, false, 16>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w) {
                launch_pdl(mx_mmvq_kernel<46, 2, 16, false, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else {
                launch_pdl(mx_mmvq_kernel<46, 2, 8, false, 16>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            }
        } else {
            launch_pdl(mx_mmvq_kernel<46, 4, 8, false, 16>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        }
    } else {
        const bool aligned16 = (reinterpret_cast<uintptr_t>(weights) & 15) == 0;
        if (ct == 1) {
            if (aligned16 && nb >= 128)
                launch_pdl(mx_mmvq_kernel<30, 1, 32, true>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            else if (aligned16)
                launch_pdl(mx_mmvq_kernel<30, 1, 8, true>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            else
                launch_pdl(mx_mmvq_kernel<30, 1, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        } else if (ct == 2) {
            if (aligned16)
                launch_pdl(mx_mmvq_kernel<30, 2, 8, true>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            else
                launch_pdl(mx_mmvq_kernel<30, 2, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        } else {
            launch_pdl(mx_mmvq_kernel<30, 4, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 / BF16 MMVQ launch: ") + cudaGetErrorString(e));
}

template <int TY>
void launch_pair(const void* weights0, const void* weights1, const void* x_q8_1, float* y0, float* y1, int n_in,
                 int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ requires n_in a positive multiple of 128");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ requires n_out a multiple of 16");
    if (ncols <= 0) throw std::invalid_argument("native MXFP8 paired MMVQ requires ncols > 0");
    if (!weights0 || !weights1 || !x_q8_1 || !y0 || !y1 || (reinterpret_cast<uintptr_t>(weights0) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(weights1) & 7) != 0 || (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(y0) & 3) != 0 || (reinterpret_cast<uintptr_t>(y1) & 3) != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const int row_blocks = n_out / kRowsPerBlock;
    const int y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int nb = n_in / 32;
    const auto s = static_cast<cudaStream_t>(stream);
    const int sms = device_sms(s);
    const int blocks = 2 * row_blocks * y_tiles;
    const bool wide_32w = ct <= 2 && nb >= 128 && sms > 0 && blocks <= sms;
    const bool mid_16w = ct <= 2 && sms > 0 && ((blocks <= 2 * sms && nb >= 48) || nb >= 96);
    const dim3 grid((unsigned) row_blocks, 2u, (unsigned) y_tiles);
    const auto* w0 = static_cast<const uint8_t*>(weights0);
    const auto* w1 = static_cast<const uint8_t*>(weights1);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    if (ct == 1) {
        if (wide_32w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 32>, grid, dim3(1024), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else if (mid_16w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 16>, grid, dim3(512), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    } else if (ct == 2) {
        if (wide_32w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 32>, grid, dim3(1024), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else if (mid_16w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 16>, grid, dim3(512), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    } else {
        launch_pdl(mx_mmvq_pair_kernel<TY, 4, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("native MXFP8 paired MMVQ launch: ") + cudaGetErrorString(e));
}

template <int TY>
void launch_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_groups, int ncols,
                    void* stream) {
    if (n_in <= 0 || n_in % (TY == 46 ? 128 : 32) != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_in a positive multiple of 128");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_out a multiple of 16");
    if (n_groups <= 0 || n_groups > 65535)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_groups in 1..65535");
    if (ncols <= 0) throw std::invalid_argument("native MXFP8 grouped MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const dim3 grid((unsigned) (n_out / kRowsPerBlock), (unsigned) n_groups,
                    (unsigned) ((ncols + 8 * ct - 1) / (8 * ct)));
    const dim3 threads(256);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ct == 1) launch_pdl(mx_mmvq_grouped_kernel<TY, 1>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    else if (ct == 2) launch_pdl(mx_mmvq_grouped_kernel<TY, 2>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    else launch_pdl(mx_mmvq_grouped_kernel<TY, 4>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 grouped MMVQ launch: ") + cudaGetErrorString(e));
}

}  // namespace

void native_mxfp8_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<46>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_mxfp8_mmvq_pair(const void* weights0, const void* weights1, const void* x_q8_1, float* y0, float* y1,
                            int n_in, int n_out, int ncols, void* stream) {
    launch_pair<46>(weights0, weights1, x_q8_1, y0, y1, n_in, n_out, ncols, stream);
}

void native_mxfp8_mmvq_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_groups,
                               int ncols, void* stream) {
    launch_grouped<46>(weights, x_q8_1, y, n_in, n_out, n_groups, ncols, stream);
}

void native_mxfp8_mmvq_rows(const void* weights, const void* x_q8_1, int n_in, const int* list, const int* count, int cap,
                            int ncols, float* y, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0 || cap <= 0 || cap % 16 != 0 || ncols <= 0)
        throw std::invalid_argument("native_mxfp8_mmvq_rows: n_in a multiple of 128, cap a multiple of 16");
#if defined(__HIPCC__)
    if (dot_product()) {
        launch_pdl(mxfp8_mmvq_dot_kernel<1, true>, dim3((unsigned) (cap / kDotRows), (unsigned) ncols), dim3(kDotWaves * 32), 0,
                   (cudaStream_t) stream, (const uint8_t*) weights, (const uint32_t*) x_q8_1, y, n_in, (int64_t) cap, ncols, list, count, 0.0f);
        return;
    }
#endif
    launch_pdl(mx_mmvq_rows_kernel, dim3((unsigned) (cap / 16), (unsigned) ncols), dim3(512), 0, (cudaStream_t) stream,
               (const uint8_t*) weights, (const uint32_t*) x_q8_1, n_in, list, count, cap, y);
}

bool native_mxfp8_mmvq_relu2_q8(const void* weights, const void* x_q8_1, void* y_q8_1, int n_in, int n_out, int ncols, float cap,
                                void* stream) {
#if defined(__HIPCC__)
    if (!dot_product() || n_in <= 0 || n_in % 128 != 0 || n_out <= 0 || n_out % 32 != 0 || ncols <= 0) return false;
    const auto go = [&](auto kernel, int ct) {
        launch_pdl(kernel, dim3((unsigned) (n_out / 32), (unsigned) ((ncols + ct - 1) / ct)), dim3(kDotWaves * 64), 0,
                   (cudaStream_t) stream, (const uint8_t*) weights, (const uint32_t*) x_q8_1, (float*) y_q8_1, n_in, (int64_t) n_out,
                   ncols, (const int*) nullptr, (const int*) nullptr, cap);
    };
    if (ncols == 1) go(mxfp8_mmvq_dot_kernel<1, false, true>, 1);
    else if (ncols == 2) go(mxfp8_mmvq_dot_kernel<2, false, true>, 2);
    else if (basalt::gpu::kr_gfx_major() == 12) go(mxfp8_mmvq_dot_kernel<4, false, true, 1>, 4);
    else go(mxfp8_mmvq_dot_kernel<4, false, true>, 4);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("native MXFP8 MMVQ with a squared ReLU: ") + cudaGetErrorString(e));
    return true;
#else
    (void) weights, (void) x_q8_1, (void) y_q8_1, (void) n_in, (void) n_out, (void) ncols, (void) cap, (void) stream;
    return false;
#endif
}

void native_bf16_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<30>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

}  // namespace basalt::kernels

BASALT_CODE_UNIT(native_mmvq_mx)
