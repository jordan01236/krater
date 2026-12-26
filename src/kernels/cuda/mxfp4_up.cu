// src/kernels/cuda/mxfp4_up.cu - Krater (gfx11): see mxfp4_up.hpp. A wave reads sixteen whole rows at once, lane l block l of each,
// so every weight is asked for in the wave's first instructions; the rows' sums fold across the lanes in halves. The two waves
// of a group leave 32 values, one q8_1 block a token.
#include "basalt/core/code_unit.hpp"
#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/mxfp4_up.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/log.hpp"

#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kR = 16, kWavesU = 2, CT_MAX = 4;

#if defined(BASALT_HIP_KR)
using v4ua = unsigned __attribute__((ext_vector_type(4), aligned(1)));
using gv4a = const __attribute__((address_space(1))) v4ua;
using gu8 = const __attribute__((address_space(1))) uint8_t;

// four codes (one nibble a byte) as signed bytes of twice their value
__device__ __forceinline__ uint32_t twice_of(uint32_t n) {
    const uint32_t mag = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, n & 0x07070707u);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, n & 0x07070707u);
    const uint32_t s = n & 0x08080808u, m = (s << 5) - (s >> 3);
    return (neg & m) | (mag & ~m);
}
template <int XMASK>
__device__ __forceinline__ float across(float v) {   // the value of lane ^ XMASK (below 16)
    const int b = (int) __float_as_uint(v);
    return __uint_as_float((uint32_t) __builtin_amdgcn_update_dpp(b, b, 0x160 + XMASK, 15, 15, true));
}

// Tokens e .. e + n - 1 (n <= CT) of one expert: the block's 32 rows from row0.
template <int CT>
__device__ __forceinline__ void pass(const uint8_t* w0, const uint8_t* xq, const int32_t* tok, int e, int n, int nb, float cap,
                                     uint8_t* hq, int64_t hq_row, float part[kWavesU][CT_MAX][16], int tid) {
    const int lane = tid & 31, wave = tid >> 5;
    const bool in = lane < nb;
    const int b = in ? lane : 0;
    uint32_t q[CT][8];
    float d[CT];
#pragma unroll
    for (int c = 0; c < CT; ++c) {
        const uint32_t* x = reinterpret_cast<const uint32_t*>(xq + ((size_t) tok[e + (c < n ? c : 0)] * nb + b) * 36);
        d[c] = in ? __half2float(__ushort_as_half((unsigned short) (x[0] & 0xffffu))) : 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) q[c][k] = x[1 + k];
    }
    v4ua w[kR];
    int ex[kR];
#pragma unroll
    for (int r = 0; r < kR; ++r) {
        const uint8_t* p = w0 + (size_t) (r * nb + b) * 17;
        ex[r] = *(gu8*) (uintptr_t) p;
        w[r] = *(gv4a*) (uintptr_t) (p + 1);
    }
    float acc[kR][CT];
#pragma unroll
    for (int r = 0; r < kR; ++r) {
        int sum[CT] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {   // low nibbles: values 0-15 of the block, high ones: 16-31
            const uint32_t lo = twice_of(w[r][k]), hi = twice_of(w[r][k] >> 4);
#pragma unroll
            for (int c = 0; c < CT; ++c) {
                sum[c] = __builtin_amdgcn_sudot4(true, lo, true, q[c][k], sum[c], false);
                sum[c] = __builtin_amdgcn_sudot4(true, hi, true, q[c][4 + k], sum[c], false);
            }
        }
#pragma unroll
        for (int c = 0; c < CT; ++c) acc[r][c] = __builtin_amdgcn_ldexpf((float) sum[c], ex[r] - 128) * d[c];   // half of twice
    }
#pragma unroll
    for (int c = 0; c < CT; ++c) {   // sixteen rows' sums across sixteen lanes: lane l ends with row l & 15
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i][c] = (lane & 1 ? acc[2 * i + 1][c] : acc[2 * i][c]) + across<1>(lane & 1 ? acc[2 * i][c] : acc[2 * i + 1][c]);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i][c] = (lane & 2 ? acc[2 * i + 1][c] : acc[2 * i][c]) + across<2>(lane & 2 ? acc[2 * i][c] : acc[2 * i + 1][c]);
#pragma unroll
        for (int i = 0; i < 2; ++i) acc[i][c] = (lane & 4 ? acc[2 * i + 1][c] : acc[2 * i][c]) + across<4>(lane & 4 ? acc[2 * i][c] : acc[2 * i + 1][c]);
        const float v = (lane & 8 ? acc[1][c] : acc[0][c]) + across<8>(lane & 8 ? acc[0][c] : acc[1][c]);
        const uint32_t o = __builtin_amdgcn_permlanex16(__float_as_uint(v), __float_as_uint(v), 0x76543210u, 0xfedcba98u, false, false);
        if (lane < 16) part[wave][c][lane] = v + __uint_as_float(o);
    }
    __syncthreads();
#pragma unroll
    for (int c = wave; c < CT; c += kWavesU) {
        if (c >= n) break;
        const float y = part[lane >> 4][c][lane & 15];
        const float g = fmaxf(cap * tanhf(y / cap), 0.0f), v = g * g;
        float amax = v, sum = v;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float dq = q8_1_finite(amax / 127.0f);
        uint8_t* z = hq + (size_t) (e + c) * hq_row;
        reinterpret_cast<int8_t*>(z + 4)[lane] = q8_1_quant(v, dq, amax);
        if (lane == 0) *reinterpret_cast<decltype(q8_1_ds(dq, sum))*>(z) = q8_1_ds(dq, sum);
    }
    __syncthreads();
}
#endif

__global__ void __launch_bounds__(kWavesU * 32) mxfp4_up_relu2_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                      const int32_t* __restrict__ grp_start,
                                                                      const int32_t* __restrict__ n_groups,
                                                                      const int32_t* __restrict__ ent_tok, const uint8_t* __restrict__ xq,
                                                                      size_t up_off, int nb, int64_t hq_row, float cap,
                                                                      uint8_t* __restrict__ hq) {
#if defined(BASALT_HIP_KR)
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    __shared__ float part[kWavesU][CT_MAX][16];
    const int tid = threadIdx.x;
    const uint8_t* w = (const uint8_t*) grp_ptr[g] + up_off + (size_t) (blockIdx.x * 32 + (tid >> 5) * kR) * nb * 17;
    uint8_t* out = hq + (size_t) blockIdx.x * 36;
    const int e1 = grp_start[g + 1];
#pragma unroll 1
    for (int e = grp_start[g]; e < e1; e += CT_MAX) {
        const int n = e1 - e;
        if (n == 1) pass<1>(w, xq, ent_tok, e, 1, nb, cap, out, hq_row, part, tid);
        else if (n == 2) pass<2>(w, xq, ent_tok, e, 2, nb, cap, out, hq_row, part, tid);
        else pass<CT_MAX>(w, xq, ent_tok, e, n < CT_MAX ? n : CT_MAX, nb, cap, out, hq_row, part, tid);
    }
#endif
}

}  // namespace

bool mxfp4_up_relu2_fits(int64_t rows, int64_t cols) {
#if defined(BASALT_BACKEND_HIP)
    static const bool on = std::getenv("BASALT_KRATER_UP") == nullptr;   // measuring: the generic kernel and its activation
    return on && rows > 0 && rows % 32 == 0 && cols > 0 && cols % 32 == 0 && cols <= 1024 && basalt::gpu::kr_card("up");
#else
    return false;
#endif
}

void mxfp4_up_relu2(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                    const void* xq, size_t up_off, int64_t rows, int64_t cols, float cap, int64_t cap_groups, void* hq, void* stream) {
    mxfp4_up_relu2_kernel<<<dim3((unsigned) (rows / 32), (unsigned) cap_groups), kWavesU * 32, 0, (cudaStream_t) stream>>>(
        grp_ptr, grp_start, n_groups, ent_tok, (const uint8_t*) xq, up_off, (int) (cols / 32), rows / 32 * 36, cap, (uint8_t*) hq);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "mxfp4_up_relu2: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels

BASALT_CODE_UNIT(mxfp4_up)
