// src/kernels/cuda/krater_dq.cuh - Krater (gfx11, T <= 8): the drafter's Q8 projections on the int8 matrix instruction, for
// q8_mma.cu.  The weights keep the Q8 planes' form but share one scale a row (krater_row_scales, done once in place, so every
// other kernel still reads them); the activations become int8 with a scale per 32 (dq_quant_kernel).  A block takes 16 rows, each
// of its eight waves an eighth of every 1024 columns; weights go straight from global memory to the instruction's registers.
constexpr int kDqRows = 16;

__global__ void __launch_bounds__(256) dq_row_scale_kernel(int8_t* codes, uint16_t* scales, int k) {   // a block a row
    __shared__ float part[8];
    const int tid = threadIdx.x, r = (int) blockIdx.x;
    int8_t* const c = codes + (size_t) r * k;
    uint16_t* const s = scales + (size_t) r * (k / 32);
    float m = 0.0f;
    for (int i = tid; i < k; i += 256) m = fmaxf(m, fabsf((float) c[i] * __half2float(__ushort_as_half(s[i >> 5]))));
    m = __reduce_max_sync(0xffffffffu, m);
    if ((tid & 31) == 0) part[tid >> 5] = m;
    __syncthreads();
    m = 0.0f;
    for (int i = 0; i < 8; ++i) m = fmaxf(m, part[i]);
    __syncthreads();
    // the scale rounded up a little: the largest value stays within 127 steps of the FP16 that is stored
    const uint16_t h = __half_as_ushort(__float2half_rn(m / 126.9f));
    const float inv = __half2float(__ushort_as_half(h)) > 0.0f ? 1.0f / __half2float(__ushort_as_half(h)) : 0.0f;
    for (int i = tid; i < k; i += 256) {
        const int q = __float2int_rn((float) c[i] * __half2float(__ushort_as_half(s[i >> 5])) * inv);
        c[i] = (int8_t) (q < -127 ? -127 : q > 127 ? 127 : q);
    }
    __syncthreads();   // every code is read with its old scale before a scale is written
    for (int i = tid; i < k / 32; i += 256) s[i] = h;
}

// BF16 [t][k] to int8 [t][k] and an FP16 scale per 32 behind them [t][k / 32]
__global__ void __launch_bounds__(256) dq_quant_kernel(const uint16_t* __restrict__ x, int8_t* __restrict__ q, int n) {
    const int i = (int) (blockIdx.x * 256 + threadIdx.x);
    if (i >= n) return;   // n is a multiple of 256
    const float v = __uint_as_float((uint32_t) x[i] << 16);
    const float m = __reduce_max_sync(0xffffffffu, fabsf(v));
    const uint16_t h = __half_as_ushort(__float2half_rn(m / 126.9f));
    const float d = __half2float(__ushort_as_half(h));
    int c = d > 0.0f ? __float2int_rn(v / d) : 0;
    c = c < -127 ? -127 : c > 127 ? 127 : c;
    q[i] = (int8_t) c;
    if ((i & 31) == 0) reinterpret_cast<uint16_t*>(q + n)[i >> 5] = h;
}

// W waves a block, each 128 columns of every W * 128: sixteen for the wide matrices, whose blocks are few
template <int T, int K, int W>
__global__ void __launch_bounds__(W * 32) dq_kernel(const int8_t* __restrict__ x, Segs segs, int t_cnt) {
#if defined(BASALT_HIP_KR)
    using v4i32 = int __attribute__((ext_vector_type(4)));
    using v8i32 = int __attribute__((ext_vector_type(8)));
    using v4u16 = uint16_t __attribute__((ext_vector_type(4)));
    using gop = const __attribute__((address_space(1))) basalt::gpu::kr_i8;   // a lane's values of a step's sixteen
    using gh4 = const __attribute__((address_space(1))) v4u16;
    using gh = const __attribute__((address_space(1))) uint16_t;
    constexpr int S = K / (W * 128), ST = W * 8;   // steps, and a step in 16-byte words
    __shared__ float part[W][T][16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l = lane & 15, half = lane >> 4;
    int si = 0, g = (int) blockIdx.x * kDqRows;
    while (g >= segs.s[si].rows) g -= segs.s[si++].rows;
    const uint8_t *codes = segs.s[si].codes, *scales = segs.s[si].scales;
    float* const y = segs.s[si].y;
    const int64_t ld = segs.s[si].ld_y;
    const uintptr_t w = (uintptr_t) (codes + (size_t) (g + l) * K + warp * 128 + basalt::gpu::kr_from(half));
    const uintptr_t xc = (uintptr_t) (x + (size_t) l * K + warp * 128 + basalt::gpu::kr_from(half));
    gh4* const xs = (gh4*) (uintptr_t) (x + (size_t) t_cnt * K) + ((size_t) l * K + warp * 128) / 128;
    basalt::gpu::kr_i8 a[2][8];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) a[i][j] = __builtin_nontemporal_load((gop*) (w + (size_t) (i * ST + j) * 16));
    float acc[8] = {};
#pragma unroll 1
    for (int i2 = 0; i2 < S; i2 += 2)
#pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            const int i = i2 + ii;
            if (i >= S) break;
            basalt::gpu::kr_i8 b[8] = {};
            float s[4] = {};
            if (l < T && l < t_cnt) {
                const v4u16 h = xs[i * W];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint16_t hc = h[c];
                    s[c] = (float) __builtin_bit_cast(_Float16, hc);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) b[j] = *(gop*) (xc + (size_t) (i * ST + j) * 16);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                v8i32 d = {0, 0, 0, 0, 0, 0, 0, 0};
                d = basalt::gpu::kr_mul_i8(a[ii][2 * c], b[2 * c], d);
                d = basalt::gpu::kr_mul_i8(a[ii][2 * c + 1], b[2 * c + 1], d);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] = fmaf(s[c], (float) d[e], acc[e]);
            }
            if (i + 2 < S)
#pragma unroll
                for (int j = 0; j < 8; ++j) a[ii][j] = __builtin_nontemporal_load((gop*) (w + (size_t) ((i + 2) * ST + j) * 16));
        }
    asm volatile("" : : "v"(acc[0]));   // KRATER: the matrix instruction stays in front of the branch, whose lanes alone would feed it wrong inputs
    if (l < T)
#pragma unroll
        for (int e = 0; e < 8; ++e) part[warp][l][basalt::gpu::kr_row(half, e)] = acc[e];
    __syncthreads();
    if (tid < T * 16 && (tid >> 4) < t_cnt) {
        const int t = tid >> 4, r = tid & 15;
        float v = 0.0f;
#pragma unroll
        for (int i = 0; i < W; ++i) v += part[i][t][r];
        const uint16_t h = *((gh*) (uintptr_t) scales + (size_t) (g + r) * (K / 32));
        y[(int64_t) t * ld + g + r] = v * (float) __builtin_bit_cast(_Float16, h);
    }
#endif
}

template <int T>
void launch_dq(const int8_t* x, const Segs& segs, int k, int t, cudaStream_t s) {
    int total = 0;
    for (int i = 0; i < segs.n; ++i) total += segs.s[i].rows;
    const unsigned blocks = (unsigned) (total / kDqRows);
    if (k == 2048) dq_kernel<T, 2048, 8><<<blocks, 256, 0, s>>>(x, segs, t);
    else if (k == 6144) dq_kernel<T, 6144, 16><<<blocks, 512, 0, s>>>(x, segs, t);
    else dq_kernel<T, 10240, 16><<<blocks, 512, 0, s>>>(x, segs, t);
}

// The same product on 4-bit weights: a signed 4-bit code a weight and an FP16 scale per 32 of a row (the activations' groups).
//   codes  [rows][K / 32][16]: byte i holds column i in its low and column i + 16 in its high nibble
//   scales [rows / 16][K / 32][2][8]: rows 0, 2, .. 14 of the 16, then 1, 3, .. 15, as the instruction's results lie
// A nibble in a byte's upper half is the code times 16 as an int8: two masks widen it, the stored scale is a sixteenth.
__global__ void __launch_bounds__(256) dq4_pack_kernel(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                                       uint8_t* __restrict__ out, int rows, int k) {   // a warp 32 weights
    const int64_t g = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, groups = k / 32;
    if (g >= (int64_t) rows * groups) return;
    const int row = (int) (g / groups), c = (int) (g % groups);
    const float v = (float) codes[g * 32 + lane] * __half2float(__ushort_as_half(scales[g]));
    const float top = __reduce_max_sync(0xffffffffu, fabsf(v));
    float best = 0.0f, err = 1e30f;
    for (int t = 0; t < 40; ++t) {   // the scale of the least square error; both signs, for the code -8 has no +8
        const float s = top / 7.0f * (1.05f - 0.025f * (float) (t >> 1)) * (t & 1 ? -1.0f : 1.0f);
        const float q = s != 0.0f ? fminf(fmaxf(rintf(v / s), -8.0f), 7.0f) : 0.0f;
        const float d = v - q * s, e = __reduce_add_sync(0xffffffffu, d * d);
        if (e < err) { err = e; best = s; }
    }
    const uint16_t h = __half_as_ushort(__float2half_rn(best / 16.0f));
    const float s = __half2float(__ushort_as_half(h)) * 16.0f;
    const int q = s != 0.0f ? (int) fminf(fmaxf(rintf(v / s), -8.0f), 7.0f) : 0;
    const int hi = __shfl_xor_sync(0xffffffffu, q, 16);
    if (lane < 16) out[g * 16 + lane] = (uint8_t) ((q & 15) | (hi & 15) << 4);
    if (lane == 0) reinterpret_cast<uint16_t*>(out + (size_t) rows * k / 2)[((size_t) (row / 16) * groups + c) * 16 + (row & 1) * 8 + (row & 15) / 2] = h;
}

template <int T, int K, int W>
__global__ void __launch_bounds__(W * 32) dq4_kernel(const int8_t* __restrict__ x, Segs segs, int t_cnt) {
#if defined(BASALT_HIP_KR)
    using v4i32 = int __attribute__((ext_vector_type(4)));
    using v8i32 = int __attribute__((ext_vector_type(8)));
    using v4u16 = uint16_t __attribute__((ext_vector_type(4)));
    using gop = const __attribute__((address_space(1))) basalt::gpu::kr_i8;   // a lane's values of a step's sixteen
    using gh4 = const __attribute__((address_space(1))) v4u16;
    struct Scales {   // the result's rows' own, in its registers' order (stored: the even rows' eight, then the odd ones')
#if defined(BASALT_HIP_GFX12)
        using v4f16 = _Float16 __attribute__((ext_vector_type(4)));
        v4f16 h[2];
        __device__ __forceinline__ _Float16 at(int e) const { return h[e & 1][e >> 1]; }
        __device__ __forceinline__ void load(uintptr_t p, int half) {
            using g4 = const __attribute__((address_space(1))) v4f16;
            h[0] = __builtin_nontemporal_load((g4*) (p + half * 8)), h[1] = __builtin_nontemporal_load((g4*) (p + 16 + half * 8));
        }
#else
        using v8f16 = _Float16 __attribute__((ext_vector_type(8)));
        v8f16 h;
        __device__ __forceinline__ _Float16 at(int e) const { return h[e]; }
        __device__ __forceinline__ void load(uintptr_t p, int half) {
            using g8 = const __attribute__((address_space(1))) v8f16;
            h = __builtin_nontemporal_load((g8*) (p + half * 16));
        }
#endif
    };
    constexpr int S = K / (W * 128);
    __shared__ float part[W][16][16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l = lane & 15, half = lane >> 4;
    int si = 0, g = (int) blockIdx.x * kDqRows;
    while (g >= segs.s[si].rows) g -= segs.s[si++].rows;
    float* const y = segs.s[si].y;
    const int64_t ld = segs.s[si].ld_y;
    const uintptr_t w = (uintptr_t) (segs.s[si].codes + (size_t) (g + l) * (K / 2) + warp * 64 + basalt::gpu::kr_from(half));
    const uintptr_t ws = (uintptr_t) (segs.s[si].scales + (size_t) (g / 16) * K + warp * 128);
    const uintptr_t xc = (uintptr_t) (x + (size_t) l * K + warp * 128 + basalt::gpu::kr_from(half));
    gh4* const xs = (gh4*) (uintptr_t) (x + (size_t) t_cnt * K) + ((size_t) l * K + warp * 128) / 128;
    basalt::gpu::kr_i8 a[2][4];   // two steps ahead, not all of them: with every step in registers the wide kernel spills
    Scales as[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            a[i][c] = __builtin_nontemporal_load((gop*) (w + (size_t) (i * W * 4 + c) * 16));
            as[i][c].load(ws + (size_t) (i * W * 4 + c) * 32, half);
        }
    float acc[8] = {};
#pragma unroll
    for (int i = 0; i < S; ++i) {
        basalt::gpu::kr_i8 b[8] = {};
        float s[4] = {};
        if (l < T && l < t_cnt) {
            const v4u16 h = xs[i * W];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint16_t hc = h[c];
                s[c] = (float) __builtin_bit_cast(_Float16, hc);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) b[j] = *(gop*) (xc + (size_t) (i * W * 8 + j) * 16);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const basalt::gpu::kr_i8 lo = (a[i & 1][c] << 4) & (int) 0xf0f0f0f0, hi = a[i & 1][c] & (int) 0xf0f0f0f0;
            v8i32 d = {0, 0, 0, 0, 0, 0, 0, 0};
            d = basalt::gpu::kr_mul_i8(lo, b[2 * c], d);
            d = basalt::gpu::kr_mul_i8(hi, b[2 * c + 1], d);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const _Float16 sw = as[i & 1][c].at(e);
                acc[e] = fmaf(s[c] * (float) d[e], (float) sw, acc[e]);
            }
        }
        if (i + 2 < S)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                a[i & 1][c] = __builtin_nontemporal_load((gop*) (w + (size_t) ((i + 2) * W * 4 + c) * 16));
                as[i & 1][c].load(ws + (size_t) ((i + 2) * W * 4 + c) * 32, half);
            }
    }
    // every lane stores, also those past T: under `if (l < T)` the compiler computes the masks above for those lanes only, and
    // the instruction reads all 16 rows whatever lanes are active
#pragma unroll
    for (int e = 0; e < 8; ++e) part[warp][l][basalt::gpu::kr_row(half, e)] = acc[e];
    __syncthreads();
    if (tid < T * 16 && (tid >> 4) < t_cnt) {
        const int t = tid >> 4, r = tid & 15;
        float v = 0.0f;
#pragma unroll
        for (int i = 0; i < W; ++i) v += part[i][t][r];
        y[(int64_t) t * ld + g + r] = v;
    }
#endif
}

template <int T>
void launch_dq4(const int8_t* x, const Segs& segs, int k, int t, cudaStream_t s) {
    int total = 0;
    for (int i = 0; i < segs.n; ++i) total += segs.s[i].rows;
    const unsigned blocks = (unsigned) (total / kDqRows);
    if (k == 2048) dq4_kernel<T, 2048, 8><<<blocks, 256, 0, s>>>(x, segs, t);
    else dq4_kernel<T, 6144, 16><<<blocks, 512, 0, s>>>(x, segs, t);
}
