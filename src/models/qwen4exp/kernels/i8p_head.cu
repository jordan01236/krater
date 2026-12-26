// src/models/qwen4exp/kernels/i8p_head.cu - see include/basalt/models/qwen4exp/kernels/i8p_head.hpp.
//
// A warp takes a row at a time, lane L its blocks L and L + 32 (the planes' bytes of a row read in coalesced runs), the
// next row loaded while this one is computed.  The window's activations sit in shared memory per block half, so the
// lanes' 16-byte reads are contiguous.
#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/i8p_screen.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "smem_opt_in.cuh"
#include "basalt/log.hpp"

#include "basalt/gpu/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace basalt::kernels {
using namespace i8p_screen;
namespace {

// The exact pass.  Every row (k null or 0): one resident wave walks the rows (ids[i], or i), a warp a row, the next row
// loaded while this one is computed.  Otherwise a slice of rows per block: the (row, column) pairs whose upper edge in y
// reaches the column's threshold, a warp per listed row.
template <int NC>
__global__ void __launch_bounds__(NT) i8p_rows_kernel(const uint8_t* __restrict__ w, const float* __restrict__ sw,
                                                  const int8_t* x, const float* xs, float* __restrict__ y, int n_rows,
                                                  int ld, const int32_t* ids, int per_block, const int* __restrict__ k,
                                                  const VScratch* __restrict__ vs) {
    __shared__ __align__(16) int4 sx[NC][2][i8p::kBlocks];
    __shared__ float sa[NC];
    __shared__ uint32_t list[kListCap];
    __shared__ int cnt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = k != nullptr ? __ldg(k) : 0;   // set before the launch
    i8p::Block cur[2], nxt[2];
    if (keep == 0) {
        const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
        // the weights are constant: the first row before the wait (a listed row's id may be the launch before's output)
        if (ids == nullptr && row0 < n_rows) load_row<true, true>(w, row0, lane, cur);
        pdl_wait();
        if (ids != nullptr && row0 < n_rows)
            load_row<true, false>(w, max(ids[row0], 0), lane, cur);
        load_x<NC>(x, sx);
        if (tid < NC) sa[tid] = xs[tid];
        __syncthreads();
        for (int i = row0; i < n_rows; i += stride) {
            const int r = ids != nullptr ? max(ids[i], 0) : i;
            if (i + stride < n_rows) {
                const int rn = ids != nullptr ? max(ids[i + stride], 0) : i + stride;
                if (ids != nullptr) load_row<true, false>(w, rn, lane, nxt);
                else load_row<true, true>(w, rn, lane, nxt);
            }
            int s[NC];
            row_sums<NC>(cur, sx, lane, s);
            const float swr = __ldg(sw + r);
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j) y[(size_t) j * ld + i] = i8_value(s[j], sa[j], swr);
            cur[0] = nxt[0];
            cur[1] = nxt[1];
        }
        return;
    }
    pdl_wait();
    const int r0 = blockIdx.x * per_block, r1 = min(n_rows, r0 + per_block);
    load_x<NC>(x, sx);
    if (tid < NC) sa[tid] = xs[tid];
    if (tid == 0) cnt = 0;
    __syncthreads();
    {
        float thr[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) thr[j] = __ldcg(&vs->thr[j]);
        for (int i = tid; i < r1 - r0; i += blockDim.x) {
            uint32_t m = 0u;
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (!(__ldcg(y + (size_t) j * ld + r0 + i) < thr[j])) m |= 1u << j;   // NaN: scored
            if (m != 0u) list[atomicAdd(&cnt, 1)] = (uint32_t) i | m << 16;
        }
    }
    __syncthreads();
    const int n = cnt;
    if (warp < n) load_row<true, false>(w, (r0 + (int) (list[warp] & 0xffffu)), lane, cur);
    for (int i = warp; i < n; i += WPB) {
        if (i + WPB < n)
            load_row<true, false>(w, (r0 + (int) (list[i + WPB] & 0xffffu)), lane, nxt);
        int s[NC];
        row_sums<NC>(cur, sx, lane, s);
        const uint32_t e = list[i];
        const int r = r0 + (int) (e & 0xffffu);
        const float swr = __ldg(sw + r);
#pragma unroll
        for (int j = 0; j < NC; ++j)
            if (lane == j && ((e >> (16 + j)) & 1u)) y[(size_t) j * ld + r] = i8_value(s[j], sa[j], swr);
        cur[0] = nxt[0];
        cur[1] = nxt[1];
    }
}

// One resident wave of each kernel: the screen's for eight columns at every column count (its blocks, so its
// thresholds, do not depend on the window's width), the exact pass's for its own column count.
template <int NC>
void grids(int& screen, int& rows, bool& is_gfx12) {
    static std::atomic<bool> set[64];
    static int g[64][3];
    const int dev = opt_in_device("i8p head");
    if (!set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!set[dev].load(std::memory_order_relaxed)) {
            int sms = 0, a = 0, b = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, i8p_screen_kernel<kCols>, NT, 0);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, i8p_rows_kernel<NC>, NT, 0);
            g[dev][0] = (sms > 0 ? sms : 1) * (a > 0 ? a : 1);
            g[dev][1] = (sms > 0 ? sms : 1) * (b > 0 ? b : 1);
            int g12 = 0;
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, dev) == hipSuccess && basalt::gpu::kr_gfx_major() == 12 && !basalt::gpu::kr_card("screen"))
                g12 = 1;
#endif
            g[dev][2] = g12;
            set[dev].store(true, std::memory_order_release);
        }
    }
    screen = g[dev][0];
    rows = g[dev][1];
    is_gfx12 = g[dev][2] != 0;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Act {
    const int8_t* codes;
    const float* scales;
};
Act act_of(const void* x_key, int n_in, int ncols) {
    const void* p = w8a8_act(x_key, n_in, ncols);
    return Act{static_cast<const int8_t*>(p), basalt::prefill::i8::plane_scales(const_cast<void*>(p), ncols, n_in)};
}
const float* row_scales(const void* planes, int n_out) {
    return basalt::prefill::i8::plane_scales(const_cast<void*>(planes), n_out, i8p::kIn);
}

// the exact pass over n_rows rows (ids, or every row), or with k the screen and the listed rows
template <int NC>
void launch(const uint8_t* w, const float* sw, Act x, float* y, int n_rows, int ld, const int32_t* ids, const int* k,
            VScratch* vs, cudaStream_t s) {
    int screen = 0, grid = 0;
    bool is_gfx12 = false;
    grids<NC>(screen, grid, is_gfx12);
    if (is_gfx12 && k != nullptr) {
        // 4-bit bitplane screening on 2048-dim heads prunes too few rows on gfx12 to amortize the
        // extra 50% weight-bandwidth pass; run the streaming nontemporal exact pass directly.
        launch_pdl(i8p_rows_kernel<NC>, dim3((unsigned) grid), dim3(NT), 0, s, w, sw, x.codes, x.scales, y, n_rows, ld, ids,
                   0, (const int*) nullptr, (const VScratch*) nullptr);
        return;
    }
    if (k != nullptr)
        launch_pdl(i8p_screen_kernel<NC>, dim3((unsigned) screen), dim3(NT), 0, s, w, sw, x.codes, x.scales, y, n_rows, k, vs,
                   (const int32_t*) nullptr, kLowSpread, 0.0f);
    if ((long long) grid * kListCap < n_rows) grid = (n_rows + kListCap - 1) / kListCap;
    const int per_block = (n_rows + grid - 1) / grid;
    grid = (n_rows + per_block - 1) / per_block;
    launch_pdl(i8p_rows_kernel<NC>, dim3((unsigned) grid), dim3(NT), 0, s, w, sw, x.codes, x.scales, y, n_rows, ld, ids,
               per_block, k, (const VScratch*) vs);
}

void launch_cols(const uint8_t* w, const float* sw, Act x, float* y, int n_rows, int ld, const int32_t* ids, int ncols,
                 const int* k, VScratch* vs, cudaStream_t s) {
    switch (ncols) {
        case 1: launch<1>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 2: launch<2>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 3: launch<3>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 4: launch<4>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 5: launch<5>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 6: launch<6>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 7: launch<7>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        default: launch<8>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
    }
}

// one block of NT threads per WPB rows, a warp a row: the row read whole, then written back as planes
__global__ void __launch_bounds__(NT) i8p_pack_kernel(uint8_t* __restrict__ w, int64_t n) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * WPB + (threadIdx.x >> 5);
    if (r >= n) return;
    uint8_t* row = w + r * i8p::kRowBytes;
    uint8_t u[2][32];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint4* src = reinterpret_cast<const uint4*>(row + 32 * (lane + 32 * i));
        const uint4 a = src[0], b = src[1];
        const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int k = 0; k < 32; ++k) u[i][k] = (uint8_t) ((v[k / 4] >> (8 * (k % 4))) & 0xffu) ^ 0x80u;
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int blk = lane + 32 * i;
        uint32_t hi4[4], lo4[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t h = 0, l = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                h |= ((uint32_t) ((u[i][8 * p + j] >> 4) & 15u) | ((uint32_t) ((u[i][8 * p + 4 + j] >> 4) & 15u) << 4))
                     << (8 * j);
                l |= ((uint32_t) (u[i][8 * p + j] & 15u) | ((uint32_t) (u[i][8 * p + 4 + j] & 15u) << 4)) << (8 * j);
            }
            hi4[p] = h;
            lo4[p] = l;
        }
        *reinterpret_cast<uint4*>(row + i8p::hi4_at(blk, r)) = make_uint4(hi4[0], hi4[1], hi4[2], hi4[3]);
        *reinterpret_cast<uint4*>(row + i8p::lo4_at(blk, r)) = make_uint4(lo4[0], lo4[1], lo4[2], lo4[3]);
    }
}

void need(bool ok, const char* who, int n_in, int n_out, int ncols) {
    if (!ok) {
        basalt::log::error("basalt", "%s: unsupported shape (n_in %d, n_out %d, ncols %d)", who, n_in, n_out, ncols);
        std::exit(1);
    }
}

}  // namespace

bool i8p_supported(int n_in) { return n_in == i8p::kIn; }

void i8p_pack(void* plane, int n_in, int64_t n, void* stream) {
    need(i8p_supported(n_in), "i8p_pack", n_in, (int) n, 0);
    if (n <= 0) return;
    i8p_pack_kernel<<<(unsigned) ((n + WPB - 1) / WPB), NT, 0, (cudaStream_t) stream>>>((uint8_t*) plane, n);
    check("i8p_pack");
}

void i8p_head(const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y, void* stream) {
    need(i8p_supported(n_in) && n_out > 0 && ncols >= 1 && planes && y, "i8p_head", n_in, n_out, ncols);
    const Act x = act_of(x_key, n_in, ncols);
    if (ncols <= kCols)
        launch_cols((const uint8_t*) planes, row_scales(planes, n_out), x, y, n_out, n_out, nullptr, ncols, nullptr, nullptr,
                    (cudaStream_t) stream);
    else {   // a wider window on the int8 tensor cores: prefill/i8_gemm's product, its stages decoded from the planes
        const basalt::prefill::i8::Segment seg{planes, n_out, y, n_out, nullptr, true};
        basalt::prefill::i8::gemm_segmented(&seg, 1, n_in, w8a8_act(x_key, n_in, ncols), ncols,
                                            basalt::prefill::i8::Epilogue::Store, stream);
    }
    check("i8p_head");
}

void i8p_head_rows(const void* planes, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_key, int ncols,
                   float* y, void* stream) {
    need(i8p_supported(n_in) && n_out > 0 && n_rows > 0 && ncols >= 1 && ncols <= kCols && planes && ids && y,
         "i8p_head_rows", n_in, n_out, ncols);
    launch_cols((const uint8_t*) planes, row_scales(planes, n_out), act_of(x_key, n_in, ncols), y, n_rows, n_rows, ids,
                ncols, nullptr, nullptr, (cudaStream_t) stream);
    check("i8p_head_rows");
}

size_t i8p_vhead_scratch_bytes() { return sizeof(VScratch); }
int i8p_vhead_columns() { return kCols; }

void i8p_vhead(const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y, const int* k,
               void* scratch, void* stream) {
    need(i8p_supported(n_in) && n_out > 0 && ncols >= 1 && ncols <= kCols && planes && y &&
             k && scratch,
         "i8p_vhead", n_in, n_out, ncols);
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    static int gfx11_cache = -1;
    if (gfx11_cache < 0) {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            gfx11_cache = (prop.gcnArchName[0] == 'g' && prop.gcnArchName[1] == 'f' && prop.gcnArchName[2] == 'x' &&
                           prop.gcnArchName[3] == '1' && prop.gcnArchName[4] == '1') ? 1 : 0;
        } else {
            gfx11_cache = 0;
        }
    }
    static const bool screen11 = [] { const char* e = std::getenv("BASALT_KRATER_HEAD"); return e == nullptr || std::atoi(e) != 0; }();
    if (gfx11_cache == 1 && !screen11) {
        launch_cols((const uint8_t*) planes, row_scales(planes, n_out), act_of(x_key, n_in, ncols), y, n_out, n_out, nullptr,
                    ncols, nullptr, nullptr, (cudaStream_t) stream);
        check("i8p_vhead");
        return;
    }
#endif
    launch_cols((const uint8_t*) planes, row_scales(planes, n_out), act_of(x_key, n_in, ncols), y, n_out, n_out, nullptr,
                ncols, k, (VScratch*) scratch, (cudaStream_t) stream);
    check("i8p_vhead");
}

}  // namespace basalt::kernels
