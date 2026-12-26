// src/kernels/cuda/krater_q8.cuh - Krater (gfx11, T <= 8): a Q8 projection over a few BF16 rows, for q8_mma.cu.
//
// The row-a-wave kernel beside it reads the activations again for every row, sixteen times the row's own bytes at eight
// tokens.  Here a block keeps them in shared memory, 2048 columns at a time, as FP16 on a power of two of their own (a
// BF16 value has 8 bits: exact, but for values 2^-24 below the largest), and takes rows two a wave: the codes become FP16
// without a conversion (1024 + u has u as its mantissa) and meet the tokens in FP16 pair products summed in FP32.
constexpr int kKrK = 2048, kKrRows = 64;
struct KrRow {
    const uint8_t* codes;
    const uint8_t* scales;
    float* y;
    int64_t ld;
};
// `sg`: the segments in shared memory (indexed in the kernel's arguments they would be copied to every lane's stack)
__device__ __forceinline__ KrRow kr_row_at(const Seg* segs, int g, int k) {
    int si = 0;
    while (g >= segs[si].rows) g -= segs[si++].rows;
    const Seg& sg = segs[si];
    return KrRow{sg.codes + (int64_t) g * k, sg.scales + (int64_t) g * (k >> 5) * 2, sg.y + g, sg.ld_y};
}
#if defined(BASALT_HIP_KR)
using kr_v4u = unsigned __attribute__((ext_vector_type(4)));
using kr_gv4u = __attribute__((address_space(1))) kr_v4u;
using kr_gu16 = __attribute__((address_space(1))) uint16_t;
using kr_v2h = _Float16 __attribute__((ext_vector_type(2)));
struct KrRaw {   // a lane's 64 codes of two rows, in runs of 16, and each run's scale
    kr_v4u w[2][4];
    float s[2][4];
};
__device__ __forceinline__ void kr_load(const Seg* segs, int g, int end, int k, int k0, int lane, KrRaw& o) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool on = g + i < end;
        const KrRow r = kr_row_at(segs, on ? g + i : g, k);
        // said to be global: addresses out of shared memory would be read as flat ones, the scales each waiting for the codes
        const kr_gv4u* const w = (const kr_gv4u*) (uintptr_t) (r.codes + k0) + lane;
        const kr_gu16* const h = (const kr_gu16*) (uintptr_t) r.scales + (k0 >> 5) + (lane >> 1);
#pragma unroll
        for (int c = 0; c < 4; ++c) o.w[i][c] = __builtin_nontemporal_load(w + 32 * c);
#pragma unroll
        for (int c = 0; c < 4; ++c) o.s[i][c] = (float) __builtin_bit_cast(_Float16, (uint16_t) h[16 * c]);
    }
}
// a[t] summed over the wave, for lane t alone
template <int TC>
__device__ __forceinline__ float kr_token_sum(float (&a)[TC], int lane) {
#pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        if (bit < TC) {
            const bool up = (lane & bit) != 0;
#pragma unroll
            for (int t = 0; t < TC / 2 / bit; ++t) {
                const float own = up ? a[2 * t + 1] : a[2 * t], other = up ? a[2 * t] : a[2 * t + 1];
                a[t] = own + __shfl_xor_sync(0xffffffffu, other, bit);
            }
        } else {
            a[0] += __shfl_xor_sync(0xffffffffu, a[0], bit);
        }
    }
    return a[0];
}
#endif

template <int TC>
__global__ void __launch_bounds__(256) kr_q8_kernel(const uint16_t* __restrict__ x, Segs segs, int k, int t_cnt, int total, int per) {
#if defined(BASALT_HIP_KR)
    alignas(16) __shared__ uint4 sx[TC][4][2][32];   // [token][512 columns][half of a lane's 16][lane]
    __shared__ float unit[TC];
    __shared__ unsigned char seg_bytes[sizeof(Seg) * kMaxSegs];
    Seg* const sg = reinterpret_cast<Seg*>(seg_bytes);
    __shared__ float sum[kKrRows][TC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = (int) blockIdx.x * per, row1 = min(total, row0 + per), g0 = row0 + 2 * warp;
    for (int i = tid; i < kKrRows * TC; i += 256) sum[i / TC][i % TC] = 0.0f;
#pragma unroll
    for (int i = 0; i < kMaxSegs; ++i)
        if (tid == i) sg[i] = segs.s[i];
    __syncthreads();
    for (int k0 = 0; k0 < k; k0 += kKrK) {
        KrRaw cur;
        if (g0 < row1) kr_load(sg, g0, row1, k, k0, lane, cur);
        __syncthreads();
        for (int t = warp; t < TC; t += 8) {   // a wave a token
            const uint16_t* xt = x + (int64_t) (t < t_cnt ? t : 0) * k + k0;
            uint4 v[4][2];
            uint32_t m = 0u;
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    v[c][h] = reinterpret_cast<const uint4*>(xt + 512 * c)[2 * lane + h];
                    const uint32_t p[4] = {v[c][h].x, v[c][h].y, v[c][h].z, v[c][h].w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) m = max(m, max((p[j] << 16) & 0x7f800000u, p[j] & 0x7f800000u));
                }
            m = __reduce_max_sync(0xffffffffu, m);   // the largest exponent; 2^(8 - e) brings it to 256 .. 511
            const int e = m == 0u ? 0 : (int) (m >> 23) - 127;
            const float down = ldexpf(1.0f, 8 - e);
            if (lane == 0) unit[t] = ldexpf(1.0f, e - 8);
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t p[4] = {v[c][h].x, v[c][h].y, v[c][h].z, v[c][h].w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const kr_v2h q = {(_Float16) (bf16_lo_f32(p[j]) * down), (_Float16) (bf16_hi_f32(p[j]) * down)};
                        p[j] = __builtin_bit_cast(uint32_t, q);
                    }
                    sx[t][c][h][lane] = make_uint4(p[0], p[1], p[2], p[3]);
                }
        }
        __syncthreads();
        for (int g = g0; g < row1; g += 16) {
            float acc[2][TC] = {};
            int at = lane;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float part[2][TC] = {};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    kr_v2h q[2][4];
                    // a token is read once the one before it is summed: the compiler would read them all first and spill
                    if (c + h > 0) asm("" : "+v"(at) : "v"(h > 0 ? part[1][TC - 1] : acc[1][TC - 1]));
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const uint32_t w = cur.w[i][c][2 * h + j] ^ 0x80808080u;
                            const kr_v2h off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
                            q[i][2 * j] = __builtin_bit_cast(kr_v2h, __builtin_amdgcn_perm(0x64646464u, w, 0x04010400u)) + off;
                            q[i][2 * j + 1] = __builtin_bit_cast(kr_v2h, __builtin_amdgcn_perm(0x64646464u, w, 0x04030402u)) + off;
                        }
#pragma unroll
                    for (int t = 0; t < TC; ++t) {
                        if (TC > 1 && t > 0) asm("" : "+v"(at) : "v"(part[1][t - 1]), "v"(part[0][t - 1]));
                        const uint4 xv = sx[t][c][h][at];
                        const kr_v2h a[4] = {__builtin_bit_cast(kr_v2h, xv.x), __builtin_bit_cast(kr_v2h, xv.y),
                                             __builtin_bit_cast(kr_v2h, xv.z), __builtin_bit_cast(kr_v2h, xv.w)};
#pragma unroll
                        for (int i = 0; i < 2; ++i)
#pragma unroll
                            for (int j = 0; j < 4; ++j) part[i][t] = __builtin_amdgcn_fdot2(q[i][j], a[j], part[i][t], false);
                    }
                }
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int t = 0; t < TC; ++t) acc[i][t] = fmaf(part[i][t], cur.s[i][c], acc[i][t]);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float v = kr_token_sum<TC>(acc[i], lane);
                if (lane < TC && g + i < row1) sum[g + i - row0][lane] += v * unit[lane];
            }
            if (g + 16 < row1) kr_load(sg, g + 16, row1, k, k0, lane, cur);
        }
    }
    __syncthreads();
    for (int i = tid; i < (row1 - row0) * TC; i += 256) {
        const int g = i / TC, t = i % TC;
        if (t < t_cnt) {
            const KrRow r = kr_row_at(sg, row0 + g, k);
            r.y[(int64_t) t * r.ld] = sum[g][t];
        }
    }
#endif
}

template <int TC>
void launch_kr(const uint16_t* x, const Segs& segs, int k, int t, cudaStream_t s) {
    int total = 0;
    for (int i = 0; i < segs.n; ++i) total += segs.s[i].rows;
    if (total <= 0) return;
    const int per = total >= 6144 ? 64 : total >= 3072 ? 32 : 16;
    kr_q8_kernel<TC><<<(unsigned) ((total + per - 1) / per), 256, 0, s>>>(x, segs, k, t, total, per);
}
// few rows stay with the row-a-wave kernel (BASALT_KRATER_Q8_MIN: from how many on; the drafter's 512 are 15 % slower here)
inline bool krater_takes(const Segs& segs, int64_t k) {
    int total = 0;
    for (int i = 0; i < segs.n; ++i) total += segs.s[i].rows;
    static const bool on = [] {
        const char* e = std::getenv("BASALT_KRATER_Q8");
        int dev = 0;
        hipDeviceProp_t prop{};
        return (e == nullptr || std::atoi(e) != 0) && hipGetDevice(&dev) == hipSuccess &&
               basalt::gpu::kr_card("q8");
    }();
    static const int from = [] {
        const char* e = std::getenv("BASALT_KRATER_Q8_MIN");
        return e != nullptr && std::atoi(e) > 0 ? std::atoi(e) : 1024;
    }();
    return on && k % kKrK == 0 && total >= from;
}
