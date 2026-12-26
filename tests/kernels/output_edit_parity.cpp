// tests/kernels/output_edit_parity.cpp - output_edit against the sums in double, and a row's bits against the same row alone.
#include "basalt/kernels/output_edit.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace bk = basalt::kernels;

namespace {
template <class T>
T* up(const std::vector<T>& v) {
    T* p = nullptr;
    if (cudaMalloc(&p, v.size() * sizeof(T)) != cudaSuccess || cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
    return p;
}
}  // namespace

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    int bad = 0;
    for (const int width : {3072, 6656, 8192, 256})
        for (const int rank : {1, 3, 8})
            for (const int rows : {1, 5, 300})
                for (const bool two : {false, true})
                    for (const float eps : {-1.f, 1e-5f}) {
                        std::vector<float> b((size_t) rank * width + rank), y((size_t) rows * width), z(y.size());
                        for (int j = 0; j < rank; ++j) {
                            double n = 0;
                            for (int i = 0; i < width; ++i) b[(size_t) j * width + i] = nd(rng), n += (double) b[(size_t) j * width + i] * b[(size_t) j * width + i];
                            for (int i = 0; i < width; ++i) b[(size_t) j * width + i] /= (float) std::sqrt(n);
                            b[(size_t) rank * width + j] = 1.f + 0.1f * j;
                        }
                        for (float& v : y) v = nd(rng) + 0.3f;
                        for (float& v : z) v = 5.f * nd(rng);
                        const auto want = [&](const std::vector<float>& in) {
                            std::vector<double> o(in.begin(), in.end());
                            for (int r = 0; r < rows; ++r) {
                                std::vector<double> c((size_t) rank);
                                for (int j = 0; j < rank; ++j)
                                    for (int i = 0; i < width; ++i) c[(size_t) j] += (double) b[(size_t) j * width + i] * in[(size_t) r * width + i];
                                double ss = 0;
                                for (int i = 0; i < width; ++i) {
                                    double& v = o[(size_t) r * width + i];
                                    for (int j = 0; j < rank; ++j) v -= c[(size_t) j] * b[(size_t) rank * width + j] * b[(size_t) j * width + i];
                                    ss += v * v;
                                }
                                if (eps >= 0)
                                    for (int i = 0; i < width; ++i) o[(size_t) r * width + i] /= std::sqrt(ss / width + eps);
                            }
                            return o;
                        };
                        const std::vector<double> wy = want(y), wz = want(z);
                        float *db = up(b), *dy = up(y), *dz = two ? up(z) : nullptr;
                        const std::vector<float> last(y.end() - width, y.end());
                        float* d1 = up(last);
                        if (!db || !dy || (two && !dz) || !d1) return std::printf("out of device memory\n"), 1;
                        bk::output_edit(dy, dz, {db, rank}, rows, width, eps, nullptr);
                        bk::output_edit(d1, nullptr, {db, rank}, 1, width, eps, nullptr);
                        std::vector<float> gy(y.size()), gz(z.size()), g1(last.size());
                        cudaMemcpy(gy.data(), dy, gy.size() * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(g1.data(), d1, g1.size() * 4, cudaMemcpyDeviceToHost);
                        if (two) cudaMemcpy(gz.data(), dz, gz.size() * 4, cudaMemcpyDeviceToHost);
                        double e = 0, n = 0;
                        for (size_t i = 0; i < gy.size(); ++i) e += (gy[i] - wy[i]) * (gy[i] - wy[i]), n += wy[i] * wy[i];
                        double e2 = 0, n2 = 1;
                        for (size_t i = 0; two && i < gz.size(); ++i) e2 += (gz[i] - wz[i]) * (gz[i] - wz[i]), n2 += wz[i] * wz[i];
                        const bool alone = std::memcmp(g1.data(), gy.data() + gy.size() - width, (size_t) width * 4) == 0;
                        const bool ok = std::sqrt(e / n) < 1e-6 && std::sqrt(e2 / n2) < 1e-6 && alone;
                        if (!ok) std::printf("FAIL width %d rank %d rows %d two %d eps %g: %.2e %.2e alone %d\n", width, rank, rows, two, eps, std::sqrt(e / n), std::sqrt(e2 / n2), alone), ++bad;
                        for (void* p : {(void*) db, (void*) dy, (void*) dz, (void*) d1})
                            if (p) cudaFree(p);
                    }
    std::printf("output_edit_parity: %s\n", bad ? "FAILED" : "all ok");
    return bad ? 1 : 0;
}
