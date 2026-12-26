// tests/kernels/gg_dense_check.cpp FILE - gg_dense.hpp's products against references computed elsewhere (tools/convert/
// museglimmer_gguf.py's decoder: gg_cases.py), and their speed. FILE: a count, then per case i64 type rows K cols row_bytes,
// the blocks, fp32 x [cols][K], fp32 y [cols][rows].
#include "basalt/models/museglimmer/gg_dense.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace basalt::models::museglimmer;

int main(int argc, char** argv) {
    FILE* f = argc > 1 ? fopen(argv[1], "rb") : nullptr;
    int64_t n = 0;
    if (!f || fread(&n, 8, 1, f) != 1) return 1;
    cudaStream_t st;
    cudaStreamCreate(&st);
    int bad = 0;
    for (int64_t c = 0; c < n; ++c) {
        int64_t h[5];
        if (fread(h, 8, 5, f) != 5) return 1;
        const int64_t rows = h[1], K = h[2], cols = h[3], rb = h[4];
        std::vector<uint8_t> w((size_t) (rows * rb));
        std::vector<float> x((size_t) (cols * K)), want((size_t) (cols * rows)), got(want.size());
        if (fread(w.data(), 1, w.size(), f) != w.size() || fread(x.data(), 4, x.size(), f) != x.size() || fread(want.data(), 4, want.size(), f) != want.size()) return 1;
        const float fac = 256.f;
        std::vector<uint16_t> xh(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            const _Float16 v = (_Float16) (x[i] * fac);
            memcpy(&xh[i], &v, 2);
        }
        void *W, *X, *Y, *S, *H;
        const int64_t strip = std::max<int64_t>(6656 * 6656, 256 * K);
        cudaMalloc(&W, w.size() + 64), cudaMalloc(&X, xh.size() * 2), cudaMalloc(&Y, want.size() * 4), cudaMalloc(&S, (size_t) strip * 2), cudaMalloc(&H, want.size() * 2);
        cudaMemcpy(W, w.data(), w.size(), cudaMemcpyHostToDevice), cudaMemcpy(X, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        const GgMat m{(const uint8_t*) W, (int) h[0], rows, K, (size_t) rb};
        const auto gap = [&](const std::vector<float>& a, const std::vector<float>& b) {
            double e = 0, s = 0;
            for (size_t i = 0; i < a.size(); ++i) e += (a[i] - b[i]) * (double) (a[i] - b[i]), s += b[i] * (double) b[i];
            return std::sqrt(e / s);
        };
        const auto us = [&](auto fn, int times) {
            cudaEvent_t a, b;
            cudaEventCreate(&a), cudaEventCreate(&b);
            fn();
            cudaEventRecord(a, st);
            for (int i = 0; i < times; ++i) fn();
            cudaEventRecord(b, st);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            return 1000.0 * ms / times;
        };
        std::vector<float> glu(want.size()), gh(want.size());
        for (size_t i = 0; i < want.size(); ++i) glu[i] = want[i] / (1.f + std::exp(-want[i])) * want[i];
        const auto read_h = [&] {
            std::vector<uint16_t> r(want.size());
            cudaMemcpy(r.data(), H, r.size() * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < r.size(); ++i) {
                _Float16 v;
                memcpy(&v, &r[i], 2);
                gh[i] = (float) v / 16.f;
            }
        };
        const int win = (int) std::min<int64_t>(cols, 8);
        double t1 = us([&] { gg_product(m, (const uint16_t*) X, fac, win, (float*) Y, rows, st); }, 20);
        gg_product(m, (const uint16_t*) X, fac, (int) cols, (float*) Y, rows, st);
        cudaMemcpy(got.data(), Y, got.size() * 4, cudaMemcpyDeviceToHost);
        const double e1 = gap(got, want);
        double t2 = us([&] { gg_swiglu(m, m, (const uint16_t*) X, fac, win, (uint16_t*) H, 16.f, st); }, 20);
        gg_swiglu(m, m, (const uint16_t*) X, fac, (int) cols, (uint16_t*) H, 16.f, st);
        read_h();
        const double e2 = gap(gh, glu);
        cudaMemset(Y, 0, want.size() * 4);
        double t3 = us([&] { gg_prompt_product(m, 0, rows, (const uint16_t*) X, fac, (int) cols, (float*) Y, rows, (uint16_t*) S, strip, st); }, 2);
        cudaMemcpy(got.data(), Y, got.size() * 4, cudaMemcpyDeviceToHost);
        const double e3 = gap(got, want);
        double t4 = us([&] { gg_prompt_swiglu(m, m, (const uint16_t*) X, fac, (int) cols, (uint16_t*) H, 16.f, (uint16_t*) S, strip, st); }, 2);
        read_h();
        const double e4 = gap(gh, glu), tm = (double) rows * K * cols / 1e6;
        const bool ok = e1 < 3e-3 && e2 < 6e-3 && e3 < 3e-3 && e4 < 6e-3;
        bad += !ok;
        printf("type %2d %6lld x %5lld, %lld columns: window %5.0f us %.1e, SwiGLU %5.0f us %.1e | prompt %6.0f us (%.1f TMAC/s) %.1e, SwiGLU %6.0f us (%.1f) %.1e %s\n",
               (int) h[0], (long long) rows, (long long) K, (long long) cols, t1, e1, t2, e2, t3, tm / t3, e3, t4, 2 * tm / t4, e4, ok ? "ok" : "BAD");
        fflush(stdout);
        for (void* p : {W, X, Y, S, H}) cudaFree(p);
    }
    printf(bad ? "FAILED %d\n" : "all ok\n", bad);
    return bad != 0;
}
