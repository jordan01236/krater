// src/models/mistral5/kernels/kernels_parity.cpp - GPU parity of the Mistral 5 kernels (basalt/models/mistral5/kernels.hpp)
// against FP64 host references, the row-independence every kernel promises (a row's bits the same whether it runs alone,
// in a window or in a chunk), and one microbench line each for the kernels a prompt chunk spends its time in:
//   1. the wide residual: stream_step (write, reads, q8_1 codes); the glue: relu2, relu2_q8_1, latent_combine, mtp_concat
//   2. the DeltaProduct: gdp_conv, gdp_prep and gdp_scan (one call against row by row, bitwise),
//      gdp_gate_norm
//   3. the sparse MQA: kv_store (FP8, int8) and sdsa_attend over the stored rows; idx_prepare, idx_scores, idx_topk
//   4. the vision glue: v_qkv_rope, v_softmax_bf16, v_unfold2, v_swiglu
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mxfp4_col.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "bench_mma_peak.hpp"
#include "cold_start.hpp"
#include "conv_prompt_parity.hpp"
#include "decode_bench.hpp"
#include "down_col_parity.hpp"
#include "kernel_test.hpp"
#include "latent_parity.hpp"
#include "scan_parity.hpp"
#include "moe_ring_parity.hpp"
#include "prompt_prefill_bench.hpp"

#include <chrono>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::mistral5;
using namespace basalt::models::mistral5::kernel_test;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

bool g_step_bench = false;   // --step

// ---- 1. the wide residual and the glue -------------------------------------------------------------------------------
void test_residual() {
    const int R = 5, W = 3072;
    const float eps = 1e-5f, mf = 0.1f;
    auto st = seeded_uniform((size_t) R * kStreams * W, -2, 2, 1), lg = seeded_uniform(kStreams, -2, 2, 2), w = seeded_uniform(W, 0.5f, 1.5f, 3);
    auto up = seeded_uniform((size_t) R * W, -1, 1, 4), wl = seeded_uniform(kStreams, -1, 1, 5), rl = seeded_uniform(kStreams, -1, 1, 6);
    float *d_st = dev(st), *d_lg = dev(lg), *d_w = dev(w), *d_up = dev(up), *d_wl = dev(wl), *d_rl = dev(rl);
    auto up2 = seeded_uniform((size_t) R * W, -1, 1, 11), lg2 = seeded_uniform(kStreams, -2, 2, 12), w2 = seeded_uniform(W, 0.5f, 1.5f, 13);
    float *d_up2 = dev(up2), *d_lg2 = dev(lg2), *d_w2 = dev(w2);
    float *d_out = zeros<float>((size_t) R * W), *d_out2 = zeros<float>((size_t) R * W);
    const size_t qb = (size_t) R * W / 32 * 36;
    uint8_t *d_q = zeros<uint8_t>(qb), *d_qref = zeros<uint8_t>(qb);
    // the write of update + update2, then two reads (the second with its q8_1 codes)
    cudaStream_t qs;
    cudaStreamCreate(&qs);
    StreamRead rd[2];
    rd[0].logit = d_lg, rd[0].norm = d_w, rd[0].out = d_out;
    rd[1].logit = d_lg2, rd[1].norm = d_w2, rd[1].out = d_out2, rd[1].out_q = d_q;
    stream_step(d_st, d_up, d_up2, d_wl, d_rl, mf, rd, 2, eps, R, W, nullptr);
    std::vector<double> rs(st.size());
    for (int r = 0; r < R; ++r)
        for (int s = 0; s < kStreams; ++s)
            for (int i = 0; i < W; ++i) {
                const size_t at = ((size_t) r * kStreams + s) * W + i;
                rs[at] = st[at] * (1 - mf * sig(-rl[s])) + 2 * sig(wl[s]) * ((double) up[(size_t) r * W + i] + up2[(size_t) r * W + i]);
            }
    const auto st_got = host(d_st, rs.size());
    report_error("step write", st_got, rs);
    expect(rel_err(st_got, rs, 1e-2) < 3e-5, "stream_step write");   // update + update2 rounds once more
    const auto read_ref = [&](const std::vector<float>& lgv, const std::vector<float>& wv) {
        std::vector<double> ref((size_t) R * W);
        for (int r = 0; r < R; ++r) {
            double ss = 0;
            for (int i = 0; i < W; ++i) {
                double v = 0;
                for (int s = 0; s < kStreams; ++s) v += sig(lgv[s]) * rs[((size_t) r * kStreams + s) * W + i];
                ref[(size_t) r * W + i] = v;
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / W + eps);
            for (int i = 0; i < W; ++i) ref[(size_t) r * W + i] *= inv * wv[i];
        }
        return ref;
    };
    const auto a0 = host(d_out, (size_t) R * W), a1 = host(d_out2, (size_t) R * W);
    const auto ref0 = read_ref(lg, w), ref1 = read_ref(lg2, w2);
    report_error("step read 0", a0, ref0);
    report_error("step read 1", a1, ref1);
    expect(rel_err(a0, ref0, 1e-2) < 1e-4 && rel_err(a1, ref1, 1e-2) < 1e-4, "stream_step reads");
    basalt::kernels::native_quantize_q8_1(d_out2, d_qref, W, R, qs);
    cudaStreamSynchronize(qs);
    const auto codes = host(d_q, qb);
    expect(codes == host(d_qref, qb), "stream_step q8_1 codes are native_quantize_q8_1's bits");
#if !defined(BASALT_BACKEND_HIP)
    // Frozen on the general cluster kernel at 3072 columns.
    expect(fnv1a64(st_got.data(), st_got.size() * sizeof(float)) == 0x58ff585fd217c5fdull &&
               fnv1a64(a0.data(), a0.size() * sizeof(float)) == 0x12e4cf128c3f5b52ull &&
               fnv1a64(a1.data(), a1.size() * sizeof(float)) == 0xb9a129744a1fabd6ull &&
               fnv1a64(codes.data(), qb) == 0xb8cc57ba337cdfdeull, "stream_step: frozen streams, reads and codes");
#endif
    // a read alone (no write) of one row from the written streams: the same bits as in the call
    float* d_o1 = zeros<float>(W);
    StreamRead one = rd[0];
    one.out = d_o1;
    stream_step(d_st + (size_t) 3 * kStreams * W, nullptr, nullptr, nullptr, nullptr, mf, &one, 1, eps, 1, W, nullptr);
    const auto o_one = host(d_o1, W);
    expect(std::equal(o_one.begin(), o_one.end(), a0.begin() + (size_t) 3 * W), "stream_step: a row alone is bitwise the call");
    const double us = time_us([&] { stream_step(d_st, d_up, d_up2, d_wl, d_rl, mf, rd, 2, eps, 4, W, nullptr); }, 200);
    if (g_step_bench) {   // 1 to 4 rows as a window's launches follow each other, the clocks up
        cudaStream_t ws;
        cudaStreamCreateWithFlags(&ws, cudaStreamNonBlocking);
        for (int rows = 1; rows <= 4; ++rows) {
            const auto go = [&](int n) {
                for (int i = 0; i < n; ++i) stream_step(d_st, d_up, d_up2, d_wl, d_rl, mf, rd, 2, eps, rows, W, ws);
                cudaStreamSynchronize(ws);
            };
            go(4000);
            const auto t0 = std::chrono::steady_clock::now();
            go(4000);
            std::printf("bench stream_step chained, %d rows: %.2f us\n", rows,
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 4000);
        }
        cudaStreamDestroy(ws);
    }
    const size_t bytes = (4 * W * (2 * kStreams + 4) + 2 * W + 4 * kStreams) * sizeof(float) + (4 * W / 32) * 36;
    std::printf("bench stream_step write + 2 reads + q8_1, 4 rows: %.2f us %.1f GB/s\n", us, bytes / (us * 1000));

    for (int WB : {3072, 4096}) {   // prompt rows must match windows at both widths
        const int RB = 512;
        auto sb = rnd((size_t) RB * kStreams * WB, -2, 2, 41), ub = rnd((size_t) RB * WB, -1, 1, 42), u2 = rnd((size_t) RB * WB, -1, 1, 43);
        auto nb = rnd(WB, 0.5f, 1.5f, 44), nb2 = rnd(WB, 0.5f, 1.5f, 45);
        float *sa = dev(sb), *sc = dev(sb), *dub = dev(ub), *du2 = dev(u2), *dnb = dev(nb), *dnb2 = dev(nb2);
        float *oa = zeros<float>((size_t) RB * WB), *oa2 = zeros<float>((size_t) RB * WB), *ob = zeros<float>((size_t) RB * WB),
              *ob2 = zeros<float>((size_t) RB * WB);
        const size_t qn = (size_t) RB * WB / 32 * 36;
        uint8_t *qa = zeros<uint8_t>(qn), *qb2 = zeros<uint8_t>(qn);
        StreamRead ra[2], rb[2];
        ra[0].logit = d_lg, ra[0].norm = dnb, ra[0].out = oa;
        ra[1].logit = d_lg2, ra[1].norm = dnb2, ra[1].out = oa2, ra[1].out_q = qa;
        rb[0] = ra[0], rb[0].out = ob;
        rb[1] = ra[1], rb[1].out = ob2, rb[1].out_q = qb2;
        stream_step(sa, dub, du2, d_wl, d_rl, mf, ra, 2, eps, RB, WB, nullptr);
        for (int r = 0; r < RB; r += 128) {   // fewer rows than the block path takes
            StreamRead rr[2] = {rb[0], rb[1]};
            rr[0].out = ob + (size_t) r * WB, rr[1].out = ob2 + (size_t) r * WB;
            rr[1].out_q = qb2 + (size_t) r * WB / 32 * 36;
            stream_step(sc + (size_t) r * kStreams * WB, dub + (size_t) r * WB, du2 + (size_t) r * WB, d_wl, d_rl, mf, rr, 2, eps, 128, WB, nullptr);
        }
        expect(host(sa, sb.size()) == host(sc, sb.size()) && host(oa, (size_t) RB * WB) == host(ob, (size_t) RB * WB) &&
                   host(oa2, (size_t) RB * WB) == host(ob2, (size_t) RB * WB) && host(qa, qn) == host(qb2, qn),
               "stream_step: a chunk's rows (a block a row) are bitwise the cluster kernel's");
        for (void* p : {(void*) sa, (void*) sc, (void*) dub, (void*) du2, (void*) dnb, (void*) dnb2, (void*) oa, (void*) oa2, (void*) ob,
                        (void*) ob2, (void*) qa, (void*) qb2})
            cudaFree(p);
    }

    // relu2
    auto x = rnd(4096, -30, 30, 7);
    float *d_x = dev(x), *d_y = zeros<float>(x.size());
    relu2(d_x, d_y, (int64_t) x.size(), 16.f, nullptr);
    std::vector<double> r2(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = std::max(16.0 * std::tanh(x[i] / 16.0), 0.0);
        r2[i] = v * v;
    }
    expect(rel_err(host(d_y, r2.size()), r2, 1e-3) < 1e-5, "relu2");
    float* d_y2 = zeros<float>(x.size());
    uint8_t *d_rq = zeros<uint8_t>(x.size() / 32 * 36), *d_rqr = zeros<uint8_t>(x.size() / 32 * 36);
    relu2_q8_1(d_x, d_y2, d_rq, (int64_t) x.size(), 16.f, nullptr);
    basalt::kernels::native_quantize_q8_1(d_y, d_rqr, (int) x.size(), 1, qs);
    cudaStreamSynchronize(qs);
    cudaStreamDestroy(qs);
    expect(host(d_y2, x.size()) == host(d_y, x.size()), "relu2_q8_1: relu2's bits");
    expect(host(d_rq, x.size() / 32 * 36) == host(d_rqr, x.size() / 32 * 36), "relu2_q8_1: native_quantize_q8_1's codes");
    {
        float* b_h = dev(rnd(4096, -30, 30, 14));
        uint8_t* b_q = zeros<uint8_t>(4096 / 32 * 36);
        std::printf("bench relu2_q8_1 4096 values (the shared expert's window row): %.1f us\n",
                    time_us([&] { relu2_q8_1(b_h, b_h, b_q, 4096, 16.f, nullptr); }));
        cudaFree(b_h);
        cudaFree(b_q);
    }

    // mtp_concat
    auto he = rnd((size_t) R * W, -1, 1, 11), hh = rnd((size_t) R * W, -3, 3, 12);
    float *d_he = dev(he), *d_hh = dev(hh), *d_cat = zeros<float>((size_t) R * 2 * W);
    mtp_concat(d_he, d_hh, d_w, d_w, eps, R, W, d_cat, nullptr);
    std::vector<double> cat((size_t) R * 2 * W);
    for (int r = 0; r < R; ++r) {
        double se = 0, sh = 0;
        for (int i = 0; i < W; ++i) {
            se += (double) he[(size_t) r * W + i] * he[(size_t) r * W + i];
            sh += (double) hh[(size_t) r * W + i] * hh[(size_t) r * W + i];
        }
        for (int i = 0; i < W; ++i) {
            cat[(size_t) r * 2 * W + i] = he[(size_t) r * W + i] / std::sqrt(se / W + eps) * w[i];
            cat[(size_t) r * 2 * W + W + i] = hh[(size_t) r * W + i] / std::sqrt(sh / W + eps) * w[i];
        }
    }
    expect(rel_err(host(d_cat, cat.size()), cat, 1e-2) < 1e-4, "mtp_concat");
    for (void* p : {(void*) d_st, (void*) d_lg, (void*) d_w, (void*) d_up, (void*) d_wl, (void*) d_rl, (void*) d_out,
                    (void*) d_x, (void*) d_y, (void*) d_he,
                    (void*) d_hh, (void*) d_cat, (void*) d_up2, (void*) d_lg2, (void*) d_w2, (void*) d_out2, (void*) d_q,
                    (void*) d_qref, (void*) d_o1, (void*) d_y2, (void*) d_rq, (void*) d_rqr})
        cudaFree(p);
}

// ---- 2. the DeltaProduct --------------------------------------------------------------------------------------------
// Partial acceptance replays a prefix of each layer's window, with a full window between records.
void test_gdp_commit() {
    const GdpShape s;
    constexpr int layers = 32;
    const int C = s.conv_cols(), A = s.heads * (1 + s.n);
    const size_t S = (size_t) s.heads * kGdpV * kGdpK;
    Rng rng(73);
    const auto random_rows = [&](size_t n, float scale, float bias) {
        std::vector<float> v(n);
        for (float& x : v) x = scale * rng.unit() + bias;
        return dev(v);
    };
    float* conv = random_rows((size_t) layers * kRows * C, 0.25f, -0.125f);
    float* ab = random_rows((size_t) layers * kRows * A, 0.5f, 0.5f);
    float* initial = random_rows(layers * S, 0.5f, -0.25f);
    float* ref = zeros<float>(layers * S);
    const auto serial = [&](int n) {
        for (int l = 0; l < layers; ++l)
            gdp_scan(conv + (size_t) l * kRows * C, ab + (size_t) l * kRows * A, A, ref + l * S, ref + l * S,
                     n, s, nullptr, nullptr);
    };
    float* got = zeros<float>(layers * S);
    const size_t bytes = layers * S * sizeof(float);
    const uint64_t hashes[] = {0x92ca6fac71944a62ull, 0xb159d1125efe0031ull, 0xb4dc7fe8075fc122ull, 0x9e462745ae805510ull};
    int i = 0;
    for (int n : {1, 2, 3, kRows - 1}) {
        cudaMemcpy(ref, initial, bytes, cudaMemcpyDeviceToDevice);
        cudaMemcpy(got, initial, bytes, cudaMemcpyDeviceToDevice);
        serial(n);
        gdp_commit(conv, ab, got, layers, n, s, nullptr);
        const auto expected = host(ref, layers * S), actual = host(got, layers * S);
        expect(std::memcmp(actual.data(), expected.data(), bytes) == 0, "gdp_commit: the bits of separate layers");
        expect(fnv1a64(actual.data(), bytes) == hashes[i++], "gdp_commit: frozen state");
        if (n <= 3) {
            const double before = time_us([&] { serial(n); });
            const double after = time_us([&] { gdp_commit(conv, ab, got, layers, n, s, nullptr); });
            const double traffic = 2.0 * bytes + (double) layers * n * (C - s.q_cols() + A) * sizeof(float);
            std::printf("bench gdp_commit %d rows: separate %.2f us, together %.2f us (%.0f effective GB/s, warm)\n", n, before, after,
                        traffic / (after * 1e3));
        }
    }
    for (float* p : {conv, ab, initial, ref, got}) cudaFree(p);
}

// one add of 4 KiB in each of the blocks' 2 MiB pages, 64 launch-free: a launch a block would be too slow, so 8 launches take turns
static void touch_all(const std::vector<char*>& big, float* sum, cudaStream_t ws) {
    static size_t at = 0;
    // blocks of consecutive memory: relu2 over a stride is not possible, so `add` reads two places at a time
    for (int j = 0; j < 8; ++j) {
        const size_t a = at++ * 7919, b = at++ * 7919, n = big.size() * 128;
        add((const float*) (big[a % n / 128] + (a % n % 128) * (2 << 20)), (const float*) (big[b % n / 128] + (b % n % 128) * (2 << 20)), sum, 1024, ws);
    }
}

void test_gdp() {
    GdpShape s;
    const int R = 37, C = s.conv_cols(), H = s.heads, N = s.n, ABW = H * (1 + N);
    const int64_t ld = C + 64;
    auto proj = rnd((size_t) R * ld, -1, 1, 21), w = rnd((size_t) C * s.conv, -0.5f, 0.5f, 22);
    auto st0 = rnd((size_t) (s.conv - 1) * C, -1, 1, 23);
    auto ab = rnd((size_t) R * ABW, -2, 2, 24), alog = rnd(H, -1, 1, 25), dtb = rnd(H, -1, 1, 26);
    auto S0 = rnd((size_t) H * kGdpV * kGdpK, -0.2f, 0.2f, 27);
    float *d_proj = dev(proj), *d_w = dev(w), *d_st0 = dev(st0), *d_ab = dev(ab), *d_al = dev(alog), *d_dt = dev(dtb);
    float* d_conv = zeros<float>((size_t) R * C);
    float* d_inc = zeros<float>((size_t) R * C);
    gdp_conv(d_proj, ld, d_w, d_st0, R, s, d_conv, d_inc, nullptr);
    {
        const auto inc = host(d_inc, (size_t) R * C);
        bool same = true;
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) same = same && inc[(size_t) r * C + c] == proj[(size_t) r * ld + c];
        expect(same, "gdp_conv: the inputs' copy");
        cudaFree(d_inc);
    }
    const auto conv = host(d_conv, (size_t) R * C);
    std::vector<double> cref((size_t) R * C);
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            double a = 0;
            for (int j = 0; j < s.conv; ++j) {
                const int t = r - (s.conv - 1) + j;
                a += (double) w[(size_t) c * s.conv + j] * (t >= 0 ? proj[(size_t) t * ld + c] : st0[(size_t) (s.conv - 1 + t) * C + c]);
            }
            cref[(size_t) r * C + c] = a * sig(a);
        }
    expect(rel_err(conv, cref, 1e-2) < 1e-5, "gdp_conv");

    // the scan: FP64 reference from the GPU's conv rows
    std::vector<double> S(S0.begin(), S0.end()), oref((size_t) R * H * kGdpV);
    const int qc = H * kGdpK, kc = H * N * kGdpK;
    for (int r = 0; r < R; ++r) {
        const float* cr = conv.data() + (size_t) r * C;
        for (int h = 0; h < H; ++h) {
            const double sp = std::log1p(std::exp((double) ab[(size_t) r * ABW + h] + dtb[h]));
            const double decay = std::exp(-std::exp((double) alog[h]) * sp);
            double* Sh = S.data() + (size_t) h * kGdpV * kGdpK;
            for (int i = 0; i < kGdpV * kGdpK; ++i) Sh[i] *= decay;
            for (int j = 0; j < N; ++j) {
                const float* kr = cr + qc + ((size_t) h * N + j) * kGdpK;
                double kk = 0;
                for (int i = 0; i < kGdpK; ++i) kk += (double) kr[i] * kr[i];
                const double kinv = 1.0 / std::sqrt(kk + 1e-6);
                const double beta = sig(ab[(size_t) r * ABW + H + h * N + j]);
                for (int v = 0; v < kGdpV; ++v) {
                    double sk = 0;
                    for (int i = 0; i < kGdpK; ++i) sk += Sh[v * kGdpK + i] * kr[i] * kinv;
                    const double d = beta * (cr[qc + kc + ((size_t) h * N + j) * kGdpV + v] - sk);
                    for (int i = 0; i < kGdpK; ++i) Sh[v * kGdpK + i] += d * kr[i] * kinv;
                }
            }
            const float* qr = cr + (size_t) h * kGdpK;
            double qq = 0;
            for (int i = 0; i < kGdpK; ++i) qq += (double) qr[i] * qr[i];
            const double qinv = 1.0 / std::sqrt(qq + 1e-6);
            for (int v = 0; v < kGdpV; ++v) {
                double o = 0;
                for (int i = 0; i < kGdpK; ++i) o += Sh[v * kGdpK + i] * qr[i] * qinv;
                oref[((size_t) r * H + h) * kGdpV + v] = o / std::sqrt((double) kGdpK);
            }
        }
    }
    float* d_S = dev(S0);
    float* d_out = zeros<float>((size_t) R * H * kGdpV);
    {   // the fused window form: the bits of gdp_conv then gdp_prep
        float *f_conv = zeros<float>((size_t) R * C), *f_ab = dev(ab), *f_in = zeros<float>((size_t) R * C);
        gdp_conv_prep(d_proj, ld, d_w, d_st0, R, s, f_conv, f_in, f_ab, ABW, d_al, d_dt, nullptr);
        float *p_conv = dev(conv), *p_ab = dev(ab);
        gdp_prep(p_conv, p_ab, ABW, d_al, d_dt, R, s, nullptr);
        expect(host(f_conv, (size_t) R * C) == host(p_conv, (size_t) R * C), "gdp_conv_prep: conv and norms are bitwise");
        expect(host(f_ab, ab.size()) == host(p_ab, ab.size()), "gdp_conv_prep: decays and betas are bitwise");
        for (void* p : {(void*) f_conv, (void*) f_ab, (void*) f_in, (void*) p_conv, (void*) p_ab}) cudaFree(p);
    }
    expect(test_conv_prompt(), "prompt convolution, gate, history and strided scan");
    {   // a batch window's segments in one launch each (gdp_conv_prep_segs, gdp_scan_segs): each segment the bits of its own
        // window's calls on its own buffers
        const int row0[2] = {0, 16}, rows[2] = {16, R - 16};
        GdpSeg sg_h[2];
        std::vector<void*> own;
        float* d_abin = dev(ab);
        float* d_go = zeros<float>((size_t) R * H * kGdpV);
        float* d_go_ref = zeros<float>((size_t) R * H * kGdpV);
        bool same = true;
        std::vector<float*> refs;
        for (int k = 0; k < 2; ++k) {
            float *in = zeros<float>((size_t) rows[k] * C), *cv = zeros<float>((size_t) rows[k] * C), *abk = zeros<float>((size_t) rows[k] * ABW);
            float *st = dev(S0), *sw = zeros<float>(S0.size());
            sg_h[k] = GdpSeg{d_st0, in, cv, abk, st, sw, row0[k], rows[k]};
            // the reference: the segment's own window
            float *rin = zeros<float>((size_t) rows[k] * C), *rcv = zeros<float>((size_t) rows[k] * C);
            float* rab = dev(std::vector<float>(ab.begin() + (size_t) row0[k] * ABW, ab.begin() + (size_t) (row0[k] + rows[k]) * ABW));
            float* rsw = zeros<float>(S0.size());
            gdp_conv_prep(d_proj + (size_t) row0[k] * ld, ld, d_w, d_st0, rows[k], s, rcv, rin, rab, ABW, d_al, d_dt, nullptr);
            gdp_scan(rcv, rab, ABW, st, rsw, rows[k], s, d_go_ref + (size_t) row0[k] * H * kGdpV, nullptr);
            refs.insert(refs.end(), {rin, rcv, rab, rsw});
            own.insert(own.end(), {in, cv, abk, st, sw, rin, rcv, rab, rsw});
        }
        GdpSeg* d_sg = nullptr;
        cudaMalloc((void**) &d_sg, sizeof sg_h);
        cudaMemcpy(d_sg, sg_h, sizeof sg_h, cudaMemcpyHostToDevice);
        gdp_conv_prep_segs(d_proj, ld, d_w, R, s, d_abin, ABW, d_al, d_dt, d_sg, 2, GdpOff{}, nullptr);
        gdp_scan_segs(ABW, s, d_go, d_sg, 2, GdpOff{}, nullptr);
        for (int k = 0; k < 2; ++k) {
            same = same && host(sg_h[k].rec_in, (size_t) rows[k] * C) == host(refs[4 * k], (size_t) rows[k] * C);
            same = same && host(sg_h[k].rec_conv, (size_t) rows[k] * C) == host(refs[4 * k + 1], (size_t) rows[k] * C);
            same = same && host(sg_h[k].rec_ab, (size_t) rows[k] * ABW) == host(refs[4 * k + 2], (size_t) rows[k] * ABW);
            same = same && host(sg_h[k].state_win, S0.size()) == host(refs[4 * k + 3], S0.size());
        }
        same = same && host(d_go, (size_t) R * H * kGdpV) == host(d_go_ref, (size_t) R * H * kGdpV);
        std::printf("gdp segments in one launch: %s\n", same ? "each the bits of its own window" : "DIFFER");
        expect(same, "gdp_conv_prep_segs / gdp_scan_segs");
        own.insert(own.end(), {(void*) d_sg, (void*) d_abin, (void*) d_go, (void*) d_go_ref});
        for (void* p : own) cudaFree(p);
    }
    gdp_prep(d_conv, d_ab, ABW, d_al, d_dt, R, s, nullptr);
    gdp_scan(d_conv, d_ab, ABW, d_S, d_S, R, s, d_out, nullptr);
    const auto out = host(d_out, oref.size());
    expect(rel_err(out, oref, 1e-2) < 1e-3, "gdp_scan output");
    expect(rel_err(host(d_S, S.size()), S, 1e-2) < 1e-3, "gdp_scan state");

    {   // Rebuild the same state from partial windows at different offsets.
        float* committed = dev(S0);
        for (int r = 0; r < R; r += kRows - 1)
            gdp_commit(d_conv + (size_t) r * C, d_ab + (size_t) r * ABW, committed, 1, std::min(kRows - 1, R - r), s, nullptr);
        const auto got = host(committed, S.size());
        expect(got == host(d_S, S.size()), "gdp_commit: prefix splits are bitwise the full scan");
        double abs_err = 0;
        for (size_t i = 0; i < S.size(); ++i) abs_err = std::max(abs_err, std::fabs(got[i] - S[i]));
        std::printf("gdp_commit vs FP64: max abs %.2e, max relative %.2e\n", abs_err, rel_err(got, S, 0));
        expect(rel_err(got, S, 1e-2) < 1e-3, "gdp_commit vs FP64");
        cudaFree(committed);
    }
    // row by row from the same state: the same bits
    float* d_S1 = dev(S0);
    float* d_o1 = zeros<float>(oref.size());
    for (int r = 0; r < R; ++r)
        gdp_scan(d_conv + (size_t) r * C, d_ab + (size_t) r * ABW, ABW, d_S1, d_S1, 1, s,
                 d_o1 + (size_t) r * H * kGdpV, nullptr);
    expect(host(d_o1, oref.size()) == out, "gdp_scan row by row is bitwise the call");
    expect(host(d_S1, S.size()) == host(d_S, S.size()), "gdp_scan state row by row is bitwise the call");

    {   // the prompt scan: the inner products of gdp_gram and one reduction a row, the same recurrence (the sums associate differently)
        const int LW = ABW + H * s.rec_n();
        float* d_abw = zeros<float>((size_t) R * LW);
        cudaMemcpy2D(d_abw, (size_t) LW * 4, d_ab, (size_t) ABW * 4, (size_t) ABW * 4, R, cudaMemcpyDeviceToDevice);
        gdp_gram(d_conv, C, d_abw, LW, R, s, nullptr);
        float* d_S2 = dev(S0);
        float* d_o2 = zeros<float>(oref.size());
        gdp_scan_prompt(d_conv, C, d_abw, LW, d_S2, d_S2, R, s, d_o2, nullptr);
        report_error("prompt scan output", host(d_o2, oref.size()), oref);
        report_error("prompt scan state", host(d_S2, S.size()), S);
        expect(rel_err(host(d_o2, oref.size()), oref, 1e-2) < 1e-3, "gdp_scan_prompt output");
        expect(rel_err(host(d_S2, S.size()), S, 1e-2) < 1e-3, "gdp_scan_prompt state");
        std::printf("gdp_scan vs FP64: output %.2e state %.2e; gdp_scan_prompt: output %.2e state %.2e\n", rel_err(out, oref, 1e-2),
                    rel_err(host(d_S, S.size()), S, 1e-2), rel_err(host(d_o2, oref.size()), oref, 1e-2),
                    rel_err(host(d_S2, S.size()), S, 1e-2));
        cudaFree(d_abw), cudaFree(d_S2), cudaFree(d_o2);
    }

    // the gated group norm
    auto gate = rnd((size_t) R * ld, -2, 2, 28), gw = rnd((size_t) H * kGdpV, 0.5f, 1.5f, 29);
    float *d_g = dev(gate), *d_gw = dev(gw), *d_y = zeros<float>(oref.size());
    const size_t gq = (size_t) R * H * kGdpV / 32 * 36;
    uint8_t *d_gq = zeros<uint8_t>(gq), *d_gqr = zeros<uint8_t>(gq);
    gdp_gate_norm(d_out, d_g, ld, d_gw, 1e-5f, R, s, d_y, d_gq, nullptr);
    if (g_step_bench) {   // a window's three launches, each alone and as they follow each other
        cudaStream_t ws;
        cudaStreamCreateWithFlags(&ws, cudaStreamNonBlocking);
        float *b_conv = zeros<float>((size_t) R * C), *b_in = zeros<float>((size_t) R * C), *b_ab = dev(ab), *b_S = dev(S0), *b_Sw = zeros<float>(S0.size());
        const char* names[] = {"prep", "scan", "gate", "chain", "chain with stamps", "chain, 2nd stream busy", "chain, polled", "chain after reads", "reads alone", "chain after reads all over", "reads all over alone"};
        std::vector<char*> big;
        for (int i = 0; i < 40; ++i) { char* q = nullptr; if (cudaMalloc((void**) &q, (size_t) 256 << 20) == cudaSuccess) big.push_back(q); }
        std::printf("%zu blocks of 256 MiB\n", big.size());
        float* b_sum = zeros<float>(1 << 20);
        std::vector<cudaEvent_t> evs(12000);
        for (auto& e : evs) cudaEventCreate(&e);
        cudaStream_t ws2;
        cudaStreamCreateWithFlags(&ws2, cudaStreamNonBlocking);
        float* b_ab2 = dev(ab);
        for (int rows : {1, 4})
            for (int k = 0; k < 11; ++k) {
                const int kk = k;
                const auto go = [&](int n) {
                    for (int i = 0; i < n; ++i) {
                        // 32 MB in one place, or the same number of bytes 512 KiB at a time from all over the card
                        if (kk == 7 || kk == 8) relu2((const float*) big[(size_t) i % big.size()], b_sum, 1 << 20, 1.f, ws);
                        if (kk == 9 || kk == 10)
                            for (int j = 0; j < 1; ++j) touch_all(big, b_sum, ws);
                        const int k = kk == 7 || kk == 9 ? 3 : kk == 8 || kk == 10 ? -1 : kk;
                        if (k == 0 || k >= 3) gdp_conv_prep(d_proj, ld, d_w, d_st0, rows, s, b_conv, b_in, b_ab, ABW, d_al, d_dt, ws);
                        if (k == 4) cudaEventRecord(evs[(size_t) i % 4000 * 3], ws);
                        if (k == 1 || k >= 3) gdp_scan(b_conv, b_ab, ABW, b_S, b_Sw, rows, s, d_out, ws);
                        if (k == 4) cudaEventRecord(evs[(size_t) i % 4000 * 3 + 1], ws);
                        if (k == 2 || k >= 3) gdp_gate_norm(d_out, d_g, ld, d_gw, 1e-5f, rows, s, d_y, d_gq, ws);
                        if (k == 4) cudaEventRecord(evs[(size_t) i % 4000 * 3 + 2], ws);
                        if (k == 5) gdp_prep(b_conv, b_ab2, ABW, d_al, d_dt, 1, s, ws2);
                        if (k == 6) while (cudaStreamQuery(ws) != cudaSuccess) {}
                    }
                    cudaStreamSynchronize(ws);
                };
                go(2000);
                const auto t0 = std::chrono::steady_clock::now();
                go(4000);
                std::printf("bench gdp window %s, %d rows: %.2f us\n", names[k], rows,
                            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 4000);
            }
        // the chain after the card had nothing to do for a while (a wait for the CPU's experts)
        for (int gap : {0, 20, 100, 300, 1000}) {
            double us = 0;
            for (int i = 0; i < 500; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() < gap) {}
                const auto t1 = std::chrono::steady_clock::now();
                for (int c = 0; c < 4; ++c) {
                    gdp_conv_prep(d_proj, ld, d_w, d_st0, 4, s, b_conv, b_in, b_ab, ABW, d_al, d_dt, ws);
                    gdp_scan(b_conv, b_ab, ABW, b_S, b_Sw, 4, s, d_out, ws);
                    gdp_gate_norm(d_out, d_g, ld, d_gw, 1e-5f, 4, s, d_y, d_gq, ws);
                }
                while (cudaStreamQuery(ws) != cudaSuccess) {}
                us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count();
            }
            std::printf("bench gdp window after %d us idle, 4 rows: %.2f us for four chains\n", gap, us / 500);
        }
        cudaStreamDestroy(ws);
        for (float* p : {b_conv, b_in, b_ab, b_S, b_Sw, b_sum}) cudaFree(p);
        for (char* q : big) cudaFree(q);
    }
    cudaStream_t qs;
    cudaStreamCreate(&qs);
    basalt::kernels::native_quantize_q8_1(d_y, d_gqr, H * kGdpV, R, qs);
    cudaStreamSynchronize(qs);
    cudaStreamDestroy(qs);
    {   // gfx1100: the two compiled files may round one tie differently, so a code may be one step off, in at most 1 of 10,000 bytes
        const auto qa = host(d_gq, gq), qb = host(d_gqr, gq);
        size_t diff = 0, scales = 0, sums = 0;
        int ulp = 0;
        int worst = 0;
        for (size_t i = 0; i < gq; ++i)
            if (i % 36 < 4) {   // a block's scale and sum, two FP16: the scale the same bits, the sum to one unit in its last place
                if (i % 36 != 0) continue;
                uint16_t a[2], b[2];
                std::memcpy(a, &qa[i], 4), std::memcpy(b, &qb[i], 4);
                scales += a[0] != b[0], sums += a[1] != b[1];
                ulp = std::max(ulp, std::abs((int) a[1] - (int) b[1]));
            }
            else if (qa[i] != qb[i]) ++diff, worst = std::max(worst, std::abs((int) (int8_t) qa[i] - (int) (int8_t) qb[i]));
        std::printf("gdp_gate_norm q8_1: %zu of %zu bytes differ, by %d at most; %zu scales, %zu sums (by %d ulp)\n", diff, gq, worst, scales, sums, ulp);
        expect(diff * 10000 <= gq && worst <= 1 && scales == 0 && sums <= 4 && ulp <= 1, "gdp_gate_norm: q8_1 codes are native_quantize_q8_1's to one step");
    }
    cudaFree(d_gq);
    cudaFree(d_gqr);
    std::vector<double> yref(oref.size());
    for (int r = 0; r < R; ++r)
        for (int h = 0; h < H; ++h) {
            double t[kGdpV], ss = 0;
            for (int v = 0; v < kGdpV; ++v) {
                const double g = gate[(size_t) r * ld + h * kGdpV + v];
                t[v] = out[((size_t) r * H + h) * kGdpV + v] * g * sig(g);
                ss += t[v] * t[v];
            }
            for (int v = 0; v < kGdpV; ++v) yref[((size_t) r * H + h) * kGdpV + v] = t[v] / std::sqrt(ss / kGdpV + 1e-5) * gw[h * kGdpV + v];
        }
    expect(rel_err(host(d_y, yref.size()), yref, 1e-2) < 1e-4, "gdp_gate_norm");

    // microbench: a 2,048-row chunk of the release's 24 heads
    GdpShape full;
    const int RB = 2048, CB = full.conv_cols(), AB = full.heads * (1 + full.n);
    float *b_conv = dev(rnd((size_t) RB * CB, -1, 1, 30)), *b_ab = dev(rnd((size_t) RB * AB, -2, 2, 31));
    float *b_al = dev(rnd(full.heads, -1, 1, 32)), *b_dt = dev(rnd(full.heads, -1, 1, 33));
    float *b_S = zeros<float>((size_t) full.heads * kGdpV * kGdpK), *b_o = zeros<float>((size_t) RB * full.heads * kGdpV);
    gdp_prep(b_conv, b_ab, AB, b_al, b_dt, RB, full, nullptr);
    std::printf("bench gdp_prep 2048 rows x 24 heads: %.0f us\n",
                time_us([&] { gdp_prep(b_conv, b_ab, AB, b_al, b_dt, RB, full, nullptr); }, 5));
    std::printf("bench gdp_scan 2048 rows x 24 heads: %.0f us\n",
                time_us([&] { gdp_scan(b_conv, b_ab, AB, b_S, b_S, RB, full, b_o, nullptr); }, 5));
    {
        const int LW = AB + full.heads * full.rec_n();
        float* b_abw = zeros<float>((size_t) RB * LW);
        cudaMemcpy2D(b_abw, (size_t) LW * 4, b_ab, (size_t) AB * 4, (size_t) AB * 4, RB, cudaMemcpyDeviceToDevice);
        gdp_gram(b_conv, CB, b_abw, LW, RB, full, nullptr);
        const double gram = time_us([&] { gdp_gram(b_conv, CB, b_abw, LW, RB, full, nullptr); }, 5);
        const double scan = time_us([&] { gdp_scan_prompt(b_conv, CB, b_abw, LW, b_S, b_S, RB, full, b_o, nullptr); }, 5);
        const int records = full.heads * full.rec_n();
        const double gram_bytes = 4. * RB * (full.q_cols() + full.k_cols() + records);
        const double scan_bytes = 4. * (RB * (CB + records + full.out_cols()) + 2 * full.out_cols() * kGdpK);
        std::printf("bench gdp_gram 2048 rows x 24 heads: %.1f us, %.0f effective GB/s\n", gram, gram_bytes / (gram * 1000.));
        std::printf("bench gdp_scan_prompt 2048 rows x 24 heads: %.1f us, %.0f effective GB/s\n", scan, scan_bytes / (scan * 1000.));
        cudaFree(b_abw);
    }
    for (void* p : {(void*) d_proj, (void*) d_w, (void*) d_st0, (void*) d_ab, (void*) d_al, (void*) d_dt, (void*) d_conv,
                    (void*) d_S, (void*) d_out, (void*) d_S1, (void*) d_o1, (void*) d_g, (void*) d_gw, (void*) d_y,
                    (void*) b_conv, (void*) b_ab, (void*) b_al, (void*) b_dt, (void*) b_S, (void*) b_o})
        cudaFree(p);
}

// ---- 3. the sparse MQA ------------------------------------------------------------------------------------------------
// The value of element i of part (0 key, 1 value) of a host copy of a cache row.
double kv_host(const uint8_t* row, int part, int i, KvFmt f) {
    float s;
    std::memcpy(&s, row + 2 * kSdsaHeadDim + 4 * (part * 2 + (i >> 7)), 4);
    const uint8_t c = row[part * 256 + i];
    return (f == KvFmt::Fp8 ? e4m3(c) : (float) (int8_t) c) * (double) s;
}

void test_sdsa(KvFmt fmt) {
    const char* tag = fmt == KvFmt::Fp8 ? "fp8" : "int8";
    const int P = 300, heads = 16, D = kSdsaHeadDim, topk = 64, R = 6;
    const int64_t ld = 2 * D + 32;
    auto kv = rnd((size_t) P * ld, -3, 3, 41);
    std::vector<int32_t> pos(P);
    std::iota(pos.begin(), pos.end(), 0);
    SdsaCache c;
    c.fmt = fmt;
    c.kv = zeros<uint8_t>((size_t) P * kv_row_bytes(fmt));
    c.idx = zeros<uint8_t>((size_t) P * kIdxRowBytes);
    float* d_kv = dev(kv);
    int32_t* d_pos = dev(pos);
    kv_store(d_kv, d_kv + D, ld, d_pos, P, c, nullptr);
    const auto rows = host(c.kv, (size_t) P * kv_row_bytes(fmt));
    double qerr = 0;
    for (int p = 0; p < P; ++p)
        for (int part = 0; part < 2; ++part)
            for (int i = 0; i < D; ++i) {
                const double ref = kv[(size_t) p * ld + part * D + i];
                qerr = std::max(qerr, std::fabs(kv_host(rows.data() + (size_t) p * kv_row_bytes(fmt), part, i, fmt) - ref));
            }
    std::printf("kv_store %s: max |stored - value| %.4f\n", tag, qerr);
    expect(qerr < (fmt == KvFmt::Fp8 ? 0.26 : 0.013), "kv_store rounding");

    // rows at the last positions, a selection of every other key for the rows past top_k
    std::vector<int32_t> qpos = {3, 63, 64, 150, 298, 299};
    auto q = rnd((size_t) R * heads * D, -1, 1, 42);
    std::vector<int32_t> sel((size_t) R * topk, 0);
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < topk; ++j) sel[(size_t) r * topk + j] = std::min(j * 2, qpos[r]);
    float* d_q = dev(q);
    int32_t *d_qp = dev(qpos), *d_sel = dev(sel);
    const float scale = 1.0f / 16.0f;
    void* scr = zeros<uint8_t>(attn_scratch_bytes(R, heads, topk, P));
    float* d_o = zeros<float>((size_t) R * heads * D);
    sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, P, scr, d_o, nullptr);
    const auto o = host(d_o, (size_t) R * heads * D);
    std::vector<double> oref(o.size());
    for (int r = 0; r < R; ++r) {
        std::vector<int> keys;
        if (qpos[r] + 1 > topk) keys.assign(sel.begin() + (size_t) r * topk, sel.begin() + (size_t) (r + 1) * topk);
        else for (int k = 0; k <= qpos[r]; ++k) keys.push_back(k);
        for (int h = 0; h < heads; ++h) {
            std::vector<double> sc(keys.size());
            double mx = -1e300;
            for (size_t j = 0; j < keys.size(); ++j) {
                const uint8_t* row = rows.data() + (size_t) keys[j] * kv_row_bytes(fmt);
                double d = 0;
                for (int i = 0; i < D; ++i) d += bf16_round(q[((size_t) r * heads + h) * D + i]) * kv_host(row, 0, i, fmt);
                sc[j] = d * scale;
                mx = std::max(mx, sc[j]);
            }
            double sum = 0;
            for (double& v : sc) sum += (v = std::exp(v - mx));
            for (int i = 0; i < D; ++i) {
                double a = 0;
                for (size_t j = 0; j < keys.size(); ++j)
                    a += sc[j] * kv_host(rows.data() + (size_t) keys[j] * kv_row_bytes(fmt), 1, i, fmt);
                oref[((size_t) r * heads + h) * D + i] = a / sum;
            }
        }
    }
    // the query rounds to BF16 and each probability x value scale to BF16: a few parts in a thousand of the values' scale
    const double aerr = rel_err(o, oref, 1.0);
    std::printf("sdsa_attend %s: max rel err %.2e\n", tag, aerr);
    // each row alone: the same bits
    bool same = true;
    for (int r = 0; r < R; ++r) {
        sdsa_attend(d_q + (size_t) r * heads * D, (int64_t) heads * D, d_qp + r, d_sel + (size_t) r * topk, 1, heads, topk,
                    scale, c, P, scr, d_o, nullptr);
        const auto one = host(d_o, (size_t) heads * D);
        same = same && std::equal(one.begin(), one.end(), o.begin() + (size_t) r * heads * D);
    }
    expect(same, "sdsa_attend row alone is bitwise the window");
    // a prompt chunk's rows: one block a row over all its keys, against the same reference and the chunked kernel
    {
        float* d_o2 = zeros<float>((size_t) R * heads * D);
        sdsa_attend_rows(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, d_o2, nullptr);
        const auto o2 = host(d_o2, (size_t) R * heads * D);
        const double rerr = rel_err(o2, oref, 1.0);
        std::vector<double> ow(o.begin(), o.end());
        const double werr = rel_err(o2, ow, 1.0);
        std::printf("sdsa_attend_rows %s: max rel err %.2e, against the chunked kernel %.2e\n", tag, rerr, werr);
        expect(rerr <= aerr * 1.05 + 1e-6 && werr < 1e-5, "sdsa_attend_rows");
    }

    // the indexer: keys and queries prepared, scores against FP64 over the stored codes, the top-k of those scores
    if (fmt == KvFmt::Fp8) {
        const int ih = 4, itop = 32;
        auto kw = rnd((size_t) P * (kIdxDim + ih), -2, 2, 43), kn = rnd(kIdxDim, 0.5f, 1.5f, 44), kb = rnd(kIdxDim, -0.1f, 0.1f, 45);
        auto iq = rnd((size_t) P * ih * kIdxDim, -2, 2, 46);
        float *d_kw = dev(kw), *d_kn = dev(kn), *d_kb = dev(kb), *d_iq = dev(iq);
        float *d_qf = zeros<float>((size_t) P * ih * kIdxDim), *d_qw = zeros<float>((size_t) P * ih);
        idx_prepare(d_iq, d_kw, kIdxDim + ih, d_kn, d_kb, 1e-6f, d_pos, P, ih, 0.125f, c, d_qf, d_qw, nullptr);
        const auto irow = host(c.idx, (size_t) P * kIdxRowBytes);
        const auto qf = host(d_qf, (size_t) P * ih * kIdxDim), qw = host(d_qw, (size_t) P * ih);
        const int64_t lds = P;
        float* d_sc = zeros<float>((size_t) P * lds);
        idx_scores(d_qf, d_qw, d_pos, P, ih, itop, c, P, d_sc, lds, nullptr);
        const auto sc = host(d_sc, (size_t) P * lds);
        std::vector<double> sref, sgot;
        for (int r = itop; r < P; r += 17)
            for (int k = 0; k <= r; ++k) {
                const uint8_t* row = irow.data() + (size_t) k * kIdxRowBytes;
                float ks;
                std::memcpy(&ks, row + kIdxDim, 4);
                double s = 0;
                for (int h = 0; h < ih; ++h) {
                    double d = 0;
                    for (int i = 0; i < kIdxDim; ++i) d += (double) qf[((size_t) r * ih + h) * kIdxDim + i] * e4m3(row[i]);
                    s += qw[(size_t) r * ih + h] * std::max(d, 0.0) * ks;
                }
                sref.push_back(s);
                sgot.push_back(sc[(size_t) r * lds + k]);
            }
        expect(rel_err(std::vector<float>(sgot.begin(), sgot.end()), sref, 1e-1) < 1e-4, "idx_scores");
        {   // a row alone: the same bits
            float* d_one = zeros<float>((size_t) lds);
            bool same_s = true;
            for (int r = itop; r < P; r += 37) {
                idx_scores(d_qf + (size_t) r * ih * kIdxDim, d_qw + (size_t) r * ih, d_pos + r, 1, ih, itop, c, P, d_one, lds, nullptr);
                const auto one = host(d_one, (size_t) r + 1);
                same_s = same_s && std::equal(one.begin(), one.end(), sc.begin() + (size_t) r * lds);
            }
            expect(same_s, "idx_scores row alone is bitwise the window");
            cudaFree(d_one);
        }
        int32_t* d_isel = zeros<int32_t>((size_t) P * itop);
        idx_topk(d_sc, lds, d_pos, P, itop, P, d_isel, nullptr, nullptr);
        const auto isel = host(d_isel, (size_t) P * itop);
        bool ok = true;
        for (int r = itop; r < P; ++r) {   // the larger score first, the lower position on a tie, in position order
            std::vector<int> k(r + 1);
            std::iota(k.begin(), k.end(), 0);
            std::stable_sort(k.begin(), k.end(), [&](int a, int b) { return sc[(size_t) r * lds + a] > sc[(size_t) r * lds + b]; });
            k.resize(itop);
            std::sort(k.begin(), k.end());
            ok = ok && std::equal(k.begin(), k.end(), isel.begin() + (size_t) r * itop);
        }
        expect(ok, "idx_topk");
        {   // the caches in one range, a position's cells side by side (SdsaCache::cs): the same bits as packed rows
            const int64_t kvb = ((int64_t) kv_row_bytes(fmt) + 15) / 16 * 16, cs = kvb + ((int64_t) kIdxRowBytes + 15) / 16 * 16 + 48;
            uint8_t* range = zeros<uint8_t>((size_t) P * cs);
            SdsaCache c2;
            c2.fmt = fmt, c2.kv = range, c2.idx = range + kvb, c2.cs = cs;
            kv_store(d_kv, d_kv + D, ld, d_pos, P, c2, nullptr);
            idx_prepare(d_iq, d_kw, kIdxDim + ih, d_kn, d_kb, 1e-6f, d_pos, P, ih, 0.125f, c2, d_qf, d_qw, nullptr);
            float *d_o3 = zeros<float>((size_t) R * heads * D), *d_o4 = zeros<float>((size_t) R * heads * D);
            float* d_sc2 = zeros<float>((size_t) P * lds);
            sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c2, P, scr, d_o3, nullptr);
            sdsa_attend_rows(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c2, d_o4, nullptr);
            idx_scores(d_qf, d_qw, d_pos, P, ih, itop, c2, P, d_sc2, lds, nullptr);
            sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, P, scr, d_o, nullptr);   // packed again
            const auto o3 = host(d_o3, (size_t) R * heads * D), o4 = host(d_o4, (size_t) R * heads * D), op = host(d_o, (size_t) R * heads * D);
            float* d_o5 = zeros<float>((size_t) R * heads * D);
            sdsa_attend_rows(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, d_o5, nullptr);
            const auto o5 = host(d_o5, (size_t) R * heads * D), sc2 = host(d_sc2, (size_t) P * lds);
            // a launch's rows from a table of caches (as a batch's conversations): each row the same bits
            const uint8_t* tab_h[64];
            for (int r = 0; r < R; ++r) tab_h[r] = c2.kv;
            const uint8_t** tab = nullptr;
            cudaMalloc((void**) &tab, sizeof(void*) * (size_t) R);
            cudaMemcpy(tab, tab_h, sizeof(void*) * (size_t) R, cudaMemcpyHostToDevice);
            float* d_o6 = zeros<float>((size_t) R * heads * D);
            SdsaCache none = c2;
            none.kv = nullptr;
            sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, none, P, scr, d_o6, nullptr, tab);
            const bool rows_same = host(d_o6, (size_t) R * heads * D) == o3;
            std::printf("sdsa_attend with a row table: %s\n", rows_same ? "the same bits" : "DIFFER");
            expect(rows_same, "sdsa_attend row table");
            for (void* q : {(void*) tab, (void*) d_o6}) cudaFree(q);
            const bool same = o3 == op && o4 == o5 && sc2 == sc;
            std::printf("sdsa cells %lld bytes apart in one range: %s\n", (long long) cs, same ? "the same bits" : "DIFFER");
            expect(same, "sdsa caches in one range");
            for (void* q : {(void*) range, (void*) d_o3, (void*) d_o4, (void*) d_o5, (void*) d_sc2}) cudaFree(q);
        }
        // microbench: 2,048 rows at the end of 16,384 keys
        const int64_t BK = 16384;
        const int BR = 2048;
        SdsaCache bc;
        bc.kv = zeros<uint8_t>((size_t) BK * kv_row_bytes(KvFmt::Fp8));
        bc.idx = zeros<uint8_t>((size_t) BK * kIdxRowBytes);
        std::vector<int32_t> bp(BR);
        for (int r = 0; r < BR; ++r) bp[r] = (int32_t) (BK - BR + r);
        int32_t* d_bp = dev(bp);
        float *b_qf = dev(rnd((size_t) BR * ih * kIdxDim, -1, 1, 47)), *b_qw = dev(rnd((size_t) BR * ih, 0, 1, 48));
        float* b_sc = zeros<float>((size_t) BR * BK);
        int32_t* b_sel = zeros<int32_t>((size_t) BR * 2048);
        float *b_q = dev(rnd((size_t) BR * heads * D, -1, 1, 49)), *b_o = zeros<float>((size_t) BR * heads * D);
        void* b_scr = zeros<uint8_t>(attn_scratch_bytes(BR, heads, 2048, BK));
        std::printf("bench idx_scores 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_scores(b_qf, b_qw, d_bp, BR, ih, 2048, bc, BK, b_sc, BK, nullptr); }, 3));
        std::printf("bench idx_topk 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_topk(b_sc, BK, d_bp, BR, 2048, BK, b_sel, nullptr, nullptr); }, 3));
        std::printf("bench sdsa_attend 2048 rows x 2048 keys x 16 heads: %.0f us\n",
                    time_us([&] { sdsa_attend(b_q, (int64_t) heads * D, d_bp, b_sel, BR, heads, 2048, scale, bc, BK, b_scr, b_o, nullptr); }, 3));
        for (const int dk : {1024, 2048}) {   // a decode window's row: the last position, its dk chosen keys
            std::printf("bench sdsa_attend 1 row x %d keys x 16 heads: %.1f us\n", dk,
                        time_us([&] { sdsa_attend(b_q, (int64_t) heads * D, d_bp + BR - 1, b_sel, 1, heads, dk, scale, bc, BK, b_scr,
                                                  b_o, nullptr); }, 200));
        }
        std::printf("bench sdsa_attend_rows 2048 rows x 2048 keys x 16 heads: %.0f us\n",
                    time_us([&] { sdsa_attend_rows(b_q, (int64_t) heads * D, d_bp, b_sel, BR, heads, 2048, scale, bc, b_o, nullptr); }, 3));
        {   // a decode window at a long context: its rows are the last positions of 131,072 keys
            const int64_t LK = 131072;
            const int jh = 4;
            SdsaCache lc;
            lc.kv = zeros<uint8_t>((size_t) LK * kv_row_bytes(KvFmt::Fp8));
            lc.idx = zeros<uint8_t>((size_t) LK * kIdxRowBytes);
            for (const int LR : {1, 6, 16}) {
                std::vector<int32_t> lp(LR), ls((size_t) LR * 2048);
                for (int r = 0; r < LR; ++r) lp[r] = (int32_t) (LK - LR + r);
                for (int r = 0; r < LR; ++r)
                    for (int j = 0; j < 2048; ++j) ls[(size_t) r * 2048 + j] = (int32_t) (j * (LK / 2048));
                int32_t *d_lp = dev(lp), *d_ls = dev(ls);
                float *l_qf = dev(rnd((size_t) LR * jh * kIdxDim, -1, 1, 51)), *l_qw = dev(rnd((size_t) LR * jh, 0, 1, 52));
                float* l_sc = dev(rnd((size_t) LR * LK, -1, 1, 53));
                int32_t* l_sel = zeros<int32_t>((size_t) LR * 2048);
                float *l_q = dev(rnd((size_t) LR * heads * D, -1, 1, 54)), *l_o = zeros<float>((size_t) LR * heads * D);
                void* l_scr = zeros<uint8_t>(attn_scratch_bytes(LR, heads, 2048, LK));
                void* l_top = zeros<uint8_t>(idx_topk_scratch_bytes(LR, 2048, LK));
                std::printf("bench decode %2d rows x 131072 keys: idx_scores %.0f us, idx_topk %.0f us, sdsa_attend %.0f us\n", LR,
                            time_us([&] { idx_scores(l_qf, l_qw, d_lp, LR, jh, 2048, lc, LK, l_sc, LK, nullptr); }, 10),
                            time_us([&] { idx_topk(l_sc, LK, d_lp, LR, 2048, LK, l_sel, l_top, nullptr); }, 10),
                            time_us([&] { sdsa_attend(l_q, (int64_t) heads * D, d_lp, d_ls, LR, heads, 2048, scale, lc, LK, l_scr, l_o, nullptr); }, 10));
                for (void* p : {(void*) d_lp, (void*) d_ls, (void*) l_qf, (void*) l_qw, (void*) l_sc, (void*) l_sel, (void*) l_q, (void*) l_o, l_scr, l_top})
                    cudaFree(p);
            }
            cudaFree(lc.kv);
            cudaFree(lc.idx);
        }
        for (void* p : {(void*) d_kw, (void*) d_kn, (void*) d_kb, (void*) d_iq, (void*) d_qf, (void*) d_qw, (void*) d_sc,
                        (void*) d_isel, (void*) bc.kv, (void*) bc.idx, (void*) d_bp, (void*) b_qf, (void*) b_qw,
                        (void*) b_sc, (void*) b_sel, (void*) b_q, (void*) b_o, b_scr})
            cudaFree(p);
    }
    for (void* p : {(void*) c.kv, (void*) c.idx, (void*) d_kv, (void*) d_pos, (void*) d_q, (void*) d_qp, (void*) d_sel, scr,
                    (void*) d_o})
        cudaFree(p);
}

// The top-k of long rows over several blocks: the keys the reference takes, in position order, and the same keys as one block
// a row (`wide` rows fill any card, so those take the whole-row kernel).
void test_topk_split() {
    const int top_k = 2048, wide = 512;
    const int64_t LK = 200000;
    struct Case {
        const char* name;
        int64_t n;
        int kind;
    };
    for (const Case cs : {Case{"random", 200000, 0}, Case{"ties", 150001, 1}, Case{"ties above the rest", 66000, 2},
                          Case{"two chunks", 40000, 0}, Case{"one chunk", 20000, 0}}) {
        auto v = rnd((size_t) LK, -1, 1, 70 + cs.kind);
        if (cs.kind == 1)
            for (auto& x : v) x = std::floor(x * 8.f) / 8.f;
        if (cs.kind == 2)
            for (size_t i = 0; i < v.size(); i += 13) v[i] = 2.f;
        float* d_s = dev(v);
        const std::vector<int32_t> p1(1, (int32_t) (cs.n - 1)), pw(wide, (int32_t) (cs.n - 1));
        int32_t *d_p1 = dev(p1), *d_pw = dev(pw);
        int32_t *d_a = zeros<int32_t>(top_k), *d_b = zeros<int32_t>((size_t) wide * top_k);
        void* scr = zeros<uint8_t>(idx_topk_scratch_bytes(1, top_k, LK));
        idx_topk(d_s, 0, d_p1, 1, top_k, LK, d_a, scr, nullptr);
        idx_topk(d_s, 0, d_pw, wide, top_k, LK, d_b, nullptr, nullptr);
        cudaDeviceSynchronize();
        const auto a = host(d_a, (size_t) top_k), b = host(d_b, (size_t) wide * top_k);
        std::vector<int> k((size_t) cs.n);
        std::iota(k.begin(), k.end(), 0);
        std::stable_sort(k.begin(), k.end(), [&](int x, int y) { return v[(size_t) x] > v[(size_t) y]; });
        k.resize(top_k);
        std::sort(k.begin(), k.end());
        bool one = true;
        for (int r = 0; r < wide; ++r) one = one && std::equal(a.begin(), a.end(), b.begin() + (size_t) r * top_k);
        expect(std::equal(k.begin(), k.end(), a.begin()), (std::string("idx_topk over blocks matches the reference: ") + cs.name).c_str());
        expect(one, (std::string("idx_topk over blocks is the whole-row kernel's: ") + cs.name).c_str());
        for (void* p : {(void*) d_s, (void*) d_p1, (void*) d_pw, (void*) d_a, (void*) d_b, scr}) cudaFree(p);
    }
}

// ---- 4. the vision glue ---------------------------------------------------------------------------------------------
void test_vision() {
    const int gx = 6, gy = 4, rows = gx * gy, heads = 2, hd = 64;
    const float theta = 10000.f;
    auto qkv = rnd((size_t) rows * 3 * heads * hd, -2, 2, 61);
    float* d_qkv = dev(qkv);
    uint16_t *d_q = zeros<uint16_t>((size_t) rows * heads * hd), *d_k = zeros<uint16_t>((size_t) rows * heads * hd),
             *d_v = zeros<uint16_t>((size_t) rows * heads * hd);
    v_qkv_rope(d_qkv, rows, gx, heads, hd, theta, d_q, d_k, d_v, nullptr);
    const auto q = host(d_q, (size_t) rows * heads * hd), v = host(d_v, (size_t) rows * heads * hd);
    // pair i of a head: (2i, 2i + 1); the first half of the pairs turn by the row, the second by the column, frequency
    // theta^(-2m / hd) with m = 2i (first half) or 2(i - half) + 1 (second half)
    double qerr = 0, verr = 0;
    const int half = hd / 4;
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h)
            for (int i = 0; i < hd / 2; ++i) {
                const int m = i < half ? 2 * i : 2 * (i - half) + 1;
                const double f = std::pow((double) theta, -2.0 * m / hd), a = (i < half ? r / gx : r % gx) * f;
                const double x0 = qkv[(size_t) r * 3 * heads * hd + h * hd + 2 * i], x1 = qkv[(size_t) r * 3 * heads * hd + h * hd + 2 * i + 1];
                const double y0 = x0 * std::cos(a) - x1 * std::sin(a), y1 = x0 * std::sin(a) + x1 * std::cos(a);
                const size_t at = ((size_t) r * heads + h) * hd + 2 * i;
                qerr = std::max({qerr, std::fabs(bf16(q[at]) - y0), std::fabs(bf16(q[at + 1]) - y1)});
                verr = std::max(verr, (double) std::fabs(bf16(v[at]) - qkv[(size_t) r * 3 * heads * hd + 2 * heads * hd + h * hd + 2 * i]));
            }
    expect(qerr < 0.02 && verr < 0.01, "v_qkv_rope");

    auto s = rnd(5 * 77, -8, 8, 62);
    float* d_s = dev(s);
    uint16_t* d_p = zeros<uint16_t>(s.size());
    v_softmax_bf16(d_s, 5, 77, d_p, nullptr);
    const auto p = host(d_p, s.size());
    double perr = 0;
    for (int r = 0; r < 5; ++r) {
        double mx = -1e300, sum = 0;
        for (int i = 0; i < 77; ++i) mx = std::max(mx, (double) s[r * 77 + i]);
        for (int i = 0; i < 77; ++i) sum += std::exp(s[r * 77 + i] - mx);
        for (int i = 0; i < 77; ++i) perr = std::max(perr, std::fabs(bf16(p[r * 77 + i]) - std::exp(s[r * 77 + i] - mx) / sum));
    }
    expect(perr < 4e-3, "v_softmax_bf16");

    // unfold: merged row (y, x) holds, for each channel c, the patches (2y + dy, 2x + dx) at c * 4 + dy * 2 + dx
    const int w = 8;
    std::vector<uint16_t> xin((size_t) rows * w);
    for (size_t i = 0; i < xin.size(); ++i) xin[i] = (uint16_t) i;
    uint16_t* d_x = dev(xin);
    uint16_t* d_u = zeros<uint16_t>(xin.size());
    v_unfold2(d_x, gx, gy, w, d_u, nullptr);
    const auto u = host(d_u, xin.size());
    bool ok = true;
    for (int y = 0; y < gy / 2; ++y)
        for (int x = 0; x < gx / 2; ++x)
            for (int c = 0; c < w; ++c)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        ok = ok && u[((size_t) y * (gx / 2) + x) * 4 * w + c * 4 + dy * 2 + dx] ==
                                       xin[((size_t) (2 * y + dy) * gx + 2 * x + dx) * w + c];
    expect(ok, "v_unfold2");

    auto gu = rnd(3 * 2 * 40, -4, 4, 63);
    float* d_gu = dev(gu);
    uint16_t* d_h = zeros<uint16_t>(3 * 40);
    v_swiglu(d_gu, 3, 40, d_h, nullptr);
    const auto hh = host(d_h, 3 * 40);
    double herr = 0;
    for (int r = 0; r < 3; ++r)
        for (int i = 0; i < 40; ++i) {
            const double g = gu[r * 80 + i], ref = g * sig(g) * gu[r * 80 + 40 + i];
            herr = std::max(herr, std::fabs(bf16(hh[r * 40 + i]) - ref) / (std::fabs(ref) + 1e-2));
        }
    expect(herr < 8e-3, "v_swiglu");
    for (void* x : {(void*) d_qkv, (void*) d_q, (void*) d_k, (void*) d_v, (void*) d_s, (void*) d_p, (void*) d_x, (void*) d_u,
                    (void*) d_gu, (void*) d_h})
        cudaFree(x);
}


// native_mxfp8_mmvq against FP64 on the Q8_1 activations, over the window's shapes; a column's bits alone and beside others;
// and, with `bench`, its time.
void test_mxfp8_dense(bool bench) {
    std::mt19937 g(5);
    cudaStream_t st;
    cudaStreamCreate(&st);
    const auto e4m3 = [](uint8_t c) {
        const int e = (c >> 3) & 15, m = c & 7;
        const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
        return c >> 7 ? -v : v;
    };
    const int shapes[][2] = {{18432, 3072}, {3072, 1536}, {3072, 12288}, {3072, 4096}, {4096, 3072}, {1024, 3072}, {3072, 6144}, {96, 768}};
    for (const auto& sh : shapes) {
        const int N = sh[0], K = sh[1], T = 19, rb = K / 128 * 132;
        std::vector<uint8_t> w((size_t) N * rb);
        for (size_t i = 0; i < w.size(); ++i) {
            if (i % 132 < 4) w[i] = (uint8_t) (g() % 50 == 0 ? 0 : 112 + g() % 12);   // the scales, some the smallest there is
            else do w[i] = (uint8_t) g(); while ((w[i] & 0x7f) == 0x7f);
        }
        auto x = rnd((size_t) T * K, -3, 3, 71 + N + K);
        uint8_t *d_w = dev(w), *d_xq = zeros<uint8_t>((size_t) T * K / 32 * 36);
        float *d_x = dev(x), *d_y = zeros<float>((size_t) T * N), *d_one = zeros<float>((size_t) T * N);
        basalt::kernels::native_quantize_q8_1(d_x, d_xq, K, T, st);
        basalt::kernels::native_mxfp8_mmvq(d_w, d_xq, d_y, K, N, T, st);
        const size_t xb = (size_t) K / 32 * 36;
        int c0 = 0;
        for (int n : {1, 2, 3, 5, 8}) basalt::kernels::native_mxfp8_mmvq(d_w, d_xq + c0 * xb, d_one + (size_t) c0 * N, K, N, n, st), c0 += n;
        cudaStreamSynchronize(st);
        const auto y = host(d_y, (size_t) T * N), one = host(d_one, (size_t) T * N);
        const auto xq = host(d_xq, (size_t) T * xb);
        expect(std::memcmp(y.data(), one.data(), y.size() * 4) == 0, "native_mxfp8_mmvq: a column's bits on any width");
        double worst = 0;
        for (int c : {0, 7, 18})
            for (int r = 0; r < N; r += N > 4096 ? 37 : 5) {
                double sum = 0, mag = 0;
                for (int b = 0; b < K / 32; ++b) {
                    const uint8_t* q = xq.data() + c * xb + (size_t) b * 36;
                    const uint8_t* wb = w.data() + (size_t) r * rb + b / 4 * 132;
                    uint16_t h;
                    std::memcpy(&h, q, 2);
                    const double d = std::ldexp((h & 0x7c00) ? 1024.0 + (h & 1023) : (double) (h & 1023), ((h & 0x7c00) ? (h >> 10 & 31) - 1 : 0) - 24);
                    const double sc = d * std::ldexp(1.0, (int) wb[b % 4] - 127);
                    for (int i = 0; i < 32; ++i) {
                        const double p = sc * (int8_t) q[4 + i] * e4m3(wb[4 + b % 4 * 32 + i]);
                        sum += p, mag += std::fabs(p);
                    }
                }
                const double got = y[(size_t) c * N + r];
                worst = std::max(worst, std::isfinite(got) ? std::fabs(got - sum) / mag : 1e9);
            }
        std::printf("native_mxfp8_mmvq [%d x %d]: vs FP64 %.2e of the terms' sum\n", N, K, worst);
        expect(worst < 1e-6, "native_mxfp8_mmvq: against FP64");
        if (N % 32 == 0) {   // the product with its squared ReLU and codes in one launch: the bits of the three
            const size_t qb = (size_t) N / 32 * 36;
            float* d_h = zeros<float>((size_t) T * N);
            uint8_t *d_a = zeros<uint8_t>(T * qb), *d_b = zeros<uint8_t>(T * qb);
            for (int n : {1, 2, 3, 4, T}) {
                if (n > T) continue;
                basalt::kernels::native_mxfp8_mmvq(d_w, d_xq, d_h, K, N, n, st);
                relu2_q8_1(d_h, d_h, d_a, (int64_t) n * N, 16.f, st);
                const bool ran = basalt::kernels::native_mxfp8_mmvq_relu2_q8(d_w, d_xq, d_b, K, N, n, 16.f, st);
                cudaStreamSynchronize(st);
                expect(!ran || host(d_a, n * qb) == host(d_b, n * qb), "native_mxfp8_mmvq_relu2_q8: the three launches' bits");
                if (ran && n <= 4) {
                    const double three = time_us([&] {
                        basalt::kernels::native_mxfp8_mmvq(d_w, d_xq, d_h, K, N, n, st);
                        relu2_q8_1(d_h, d_h, d_a, (int64_t) n * N, 16.f, st);
                    }, 50);
                    const double one_us = time_us([&] { basalt::kernels::native_mxfp8_mmvq_relu2_q8(d_w, d_xq, d_b, K, N, n, 16.f, st); }, 50);
                    std::printf("bench up + relu2 + codes [%d x %d] %d columns: %.1f us apart, %.1f us in one launch\n", N, K, n, three, one_us);
                }
            }
            for (void* p : {(void*) d_h, (void*) d_a, (void*) d_b}) cudaFree(p);
        }
        if (bench) {
            for (int n : {1, 3, 6}) {
                const double us = time_us([&] { basalt::kernels::native_mxfp8_mmvq(d_w, d_xq, d_y, K, N, n, st); }, 20);
                std::printf("bench native_mxfp8_mmvq [%d x %d] %d columns: %.1f us, %.0f GB/s\n", N, K, n, us, (double) w.size() / us / 1000);
            }
        }
        for (void* p : {(void*) d_w, (void*) d_xq, (void*) d_x, (void*) d_y, (void*) d_one}) cudaFree(p);
    }
}

// The head's 2-bit screen (mx_screen_top1) and its exact rows (native_mxfp8_mmvq_rows) against the full MXFP8 head.
void test_head_screen() {
    constexpr int K = 3072, N = 32768, kBlk = 132;
    std::mt19937 g(77);
    std::vector<uint8_t> head((size_t) N * (K / 128) * kBlk);
    std::vector<float> deq((size_t) N * K);
    auto e4m3 = [](uint8_t c) {
        const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
        const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
        return s ? -v : v;
    };
    for (int r = 0; r < N; ++r)
        for (int b = 0; b < K / 128; ++b) {
            uint8_t* blk = head.data() + ((size_t) r * (K / 128) + b) * kBlk;
            for (int j = 0; j < 4; ++j) blk[j] = (uint8_t) (118 + g() % 4);
            for (int i = 0; i < 128; ++i) {
                uint8_t c;
                do c = (uint8_t) (g() & 0xff); while ((c & 0x7f) == 0x7f || ((c >> 3) & 15) > 9);
                blk[4 + i] = c;
                deq[(size_t) r * K + b * 128 + i] = std::ldexp(1.0f, blk[i / 32] - 127) * e4m3(c);
            }
        }
    cudaStream_t st;
    cudaStreamCreate(&st);
    uint8_t* d_head = dev(head);
    const size_t sb = basalt::kernels::mx_screen_bytes(K, N), scr = basalt::kernels::mx_screen_scratch_bytes(N);
    uint8_t *d_screen = zeros<uint8_t>(sb), *d_scr = zeros<uint8_t>(scr);
    basalt::kernels::mx_screen_pack(d_head, K, N, d_screen, st);
    float* d_y = zeros<float>(N);
    uint8_t* d_xq = zeros<uint8_t>((size_t) K / 32 * 36);
    int32_t* d_id = zeros<int32_t>(1);
    float* d_lp = zeros<float>(1);
    int* d_list = zeros<int>(64);
    int* d_cnt = zeros<int>(1);
    float* d_ex = zeros<float>(64);
    int found = 0, trials = 0, rows_same = 1;
    double worst_lp = 0;
    for (int t = 0; t < 24; ++t) {
        // an activation near row `plant` (a confident pick) or, every fourth, a random one
        const int plant = (int) (g() % N);
        auto x = rnd(K, -1, 1, 900 + t);
        if (t % 4) for (int i = 0; i < K; ++i) x[i] = 0.3f * x[i] + deq[(size_t) plant * K + i] * 40.0f;
        float* d_x = dev(x);
        basalt::kernels::native_quantize_q8_1(d_x, d_xq, K, 1, st);
        basalt::kernels::native_mxfp8_mmvq(d_head, d_xq, d_y, K, N, 1, st);
        cudaStreamSynchronize(st);
        const auto y = host(d_y, N);
        int best = 0;
        for (int r = 1; r < N; ++r) if (y[r] > y[best]) best = r;
        double mx = y[best], sum = 0;
        for (int r = 0; r < N; ++r) sum += std::exp((double) y[r] - mx);
        std::vector<int> list(64);
        for (int& v : list) v = (int) (g() % N);
        const int cnt = 40;
        cudaMemcpy(d_list, list.data(), 64 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_cnt, &cnt, 4, cudaMemcpyHostToDevice);
        basalt::kernels::native_mxfp8_mmvq_rows(d_head, d_xq, K, d_list, d_cnt, 64, 1, d_ex, st);
        cudaStreamSynchronize(st);
        const auto ex = host(d_ex, 64);
        for (int i = 0; i < cnt; ++i) rows_same &= std::memcmp(&ex[i], &y[list[i]], 4) == 0;
        basalt::kernels::mx_screen_top1(d_screen, d_head, d_xq, K, N, nullptr, d_scr, d_id, nullptr, d_lp, st);
        cudaStreamSynchronize(st);
        const int id = host(d_id, 1)[0];
        const float lp = host(d_lp, 1)[0];
        ++trials;
        found += id == best;
        if (id == best) worst_lp = std::max(worst_lp, std::fabs(lp - (-std::log(sum))));
        if (t % 4) expect(id == best, "mx_screen_top1: a confident pick is the head's argmax");
        cudaFree(d_x);
    }
    std::printf("head screen: %d/%d picks the full head's, log prob within %.2e; listed rows %s\n", found, trials, worst_lp,
                rows_same ? "the bits of the head" : "DIFFER");
    expect(rows_same, "native_mxfp8_mmvq_rows: the bits of native_mxfp8_mmvq");
    {   // three columns, each its own list and count
        constexpr int C = 3, cap = 64;
        auto x = rnd((size_t) C * K, -3, 3, 4711);
        float *d_x = dev(x), *d_all = zeros<float>((size_t) C * N), *d_sel = zeros<float>((size_t) C * cap);
        uint8_t* d_q = zeros<uint8_t>((size_t) C * K / 32 * 36);
        std::vector<int> list((size_t) C * cap), cnt = {40, 7, 64};
        for (int& v : list) v = (int) (g() % N);
        int *d_l = dev(list), *d_c = dev(cnt);
        basalt::kernels::native_quantize_q8_1(d_x, d_q, K, C, st);
        basalt::kernels::native_mxfp8_mmvq(d_head, d_q, d_all, K, N, C, st);
        basalt::kernels::native_mxfp8_mmvq_rows(d_head, d_q, K, d_l, d_c, cap, C, d_sel, st);
        cudaStreamSynchronize(st);
        const auto all = host(d_all, (size_t) C * N), sel = host(d_sel, (size_t) C * cap);
        bool same = true;
        for (int col = 0; col < C; ++col)
            for (int i = 0; i < cnt[(size_t) col]; ++i)
                same &= std::memcmp(&sel[(size_t) col * cap + i], &all[(size_t) col * N + list[(size_t) col * cap + i]], 4) == 0;
        expect(same, "native_mxfp8_mmvq_rows: three columns with their own lists");
        for (void* q : {(void*) d_x, (void*) d_all, (void*) d_sel, (void*) d_q, (void*) d_l, (void*) d_c}) cudaFree(q);
    }
    {   // rows rewritten in place and repacked: the copy a whole pack of the new head makes
        std::vector<uint8_t> h2(head.rbegin(), head.rend());   // another head of the same size
        const int64_t rb = K / 128 * kBlk, row0 = 1000, n = 37;
        uint8_t* d_h2 = dev(h2);
        uint8_t *d_s2 = zeros<uint8_t>(sb), *d_s3 = zeros<uint8_t>(sb);
        basalt::kernels::mx_screen_pack(d_h2, K, N, d_s2, st);
        std::copy(head.begin() + row0 * rb, head.begin() + (row0 + n) * rb, h2.begin() + row0 * rb);
        cudaMemcpyAsync(d_h2 + row0 * rb, d_head + row0 * rb, (size_t) (n * rb), cudaMemcpyDeviceToDevice, st);
        basalt::kernels::mx_screen_pack_rows(d_h2, K, N, row0, n, d_s2, st);
        basalt::kernels::mx_screen_pack(d_h2, K, N, d_s3, st);
        cudaStreamSynchronize(st);
        const auto a = host(d_s2, sb), b = host(d_s3, sb);
        const bool same = std::memcmp(a.data(), b.data(), sb) == 0;
        std::printf("head screen: rows repacked in place %s\n", same ? "the whole pack's bytes" : "DIFFER");
        expect(same, "mx_screen_pack_rows: the bytes of a whole pack");
        for (void* p : {(void*) d_h2, (void*) d_s2, (void*) d_s3}) cudaFree(p);
    }
    for (void* p : {(void*) d_head, (void*) d_screen, (void*) d_scr, (void*) d_y, (void*) d_xq, (void*) d_id, (void*) d_lp,
                    (void*) d_list, (void*) d_cnt, (void*) d_ex})
        cudaFree(p);
    cudaStreamDestroy(st);
}


}  // namespace

// Krater: moe_plan over 512 experts, a third of them on the card, against a plain grouping
void test_plan_512() {
    const int NE = 512, K = 10;
    std::mt19937 rng(7);
    std::vector<unsigned long long> blobs((size_t) NE);
    for (int e = 0; e < NE; ++e) blobs[(size_t) e] = rng() % 3 == 0 ? 0x1000ull + (unsigned long long) e * 256 : 0;
    unsigned long long *db, *ptr;
    int32_t *ids, *start, *ng, *dst, *tok;
    const int P = 24 * K;
    cudaMalloc(&db, NE * 8), cudaMalloc(&ptr, P * 8), cudaMalloc(&ids, P * 4), cudaMalloc(&start, (P + 2) * 4), cudaMalloc(&ng, 4);
    cudaMalloc(&dst, P * 4), cudaMalloc(&tok, P * 4);
    cudaMemcpy(db, blobs.data(), NE * 8, cudaMemcpyHostToDevice);
    bool ok = true;
    for (const int rows : {1, 4, 8, 24})
        for (int round = 0; round < 8; ++round) {
            const int n = rows * K;
            std::vector<int32_t> id((size_t) n);
            for (int i = 0; i < n; ++i) id[(size_t) i] = (int32_t) (round & 1 ? rng() % NE : 480 + rng() % 32);   // spread, or crowded at the end
            cudaMemcpy(ids, id.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
            basalt::kernels::moe_plan(ids, rows, K, NE, db, ptr, start, ng, dst, tok, nullptr);
            std::vector<unsigned long long> wp, gp((size_t) P);
            std::vector<int32_t> ws, wd, gs((size_t) P + 2), gd((size_t) P), gt((size_t) P);
            for (int e = 0; e < NE; ++e) {
                if (!blobs[(size_t) e]) continue;
                const size_t at = wd.size();
                for (int i = 0; i < n; ++i)
                    if (id[(size_t) i] == e) wd.push_back(i);
                if (wd.size() > at) wp.push_back(blobs[(size_t) e]), ws.push_back((int32_t) at);
            }
            int32_t g = -1;
            cudaMemcpy(&g, ng, 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gp.data(), ptr, P * 8, cudaMemcpyDeviceToHost), cudaMemcpy(gs.data(), start, (P + 2) * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gd.data(), dst, P * 4, cudaMemcpyDeviceToHost), cudaMemcpy(gt.data(), tok, P * 4, cudaMemcpyDeviceToHost);
            ok = ok && g == (int32_t) wp.size() && std::equal(wp.begin(), wp.end(), gp.begin()) && std::equal(ws.begin(), ws.end(), gs.begin()) &&
                 gs[wp.size()] == (int32_t) wd.size() && std::equal(wd.begin(), wd.end(), gd.begin());
            for (size_t i = 0; ok && i < wd.size(); ++i) ok = gt[i] == wd[i] / K;
        }
    expect(ok, "moe_plan over 512 experts groups as the plain reference");
    for (void* q : {(void*) db, (void*) ptr, (void*) ids, (void*) start, (void*) ng, (void*) dst, (void*) tok}) cudaFree(q);
}

// Krater: the prompt's expert products on the matrix units against the scalar kernel, tiles of every fill, then their time at
// a 512-row chunk. The scalar kernel gets few pairs only: a long launch holds the desktop's card.
void test_moe_products() {
    namespace mx = basalt::prefill::mxfp8;
    const int NB = 16, H = 768, F = 4096;
    const size_t blob = (size_t) F * (H / 32) * 17 + (size_t) H * (F / 32) * 17, down = (size_t) F * (H / 32) * 17;
    std::mt19937 rng(11);
    std::vector<uint8_t> hb(blob * NB);
    for (size_t o = 0; o < hb.size(); o += 17) {
        hb[o] = (uint8_t) (119 + rng() % 4);
        for (int j = 1; j < 17; ++j) hb[o + (size_t) j] = (uint8_t) rng();
    }
    std::vector<void*> own;
    auto dev = [&](size_t n, const void* from) {
        void* p = nullptr;
        if (cudaMalloc(&p, n) != cudaSuccess) throw std::runtime_error("moe products: no memory");
        own.push_back(p);
        if (from) cudaMemcpy(p, from, n, cudaMemcpyHostToDevice);
        else cudaMemset(p, 0, n);
        return p;
    };
    auto* db = (uint8_t*) dev(hb.size(), hb.data());
    {   // the same down matrices in the column form
        const std::vector<uint8_t> by_rows = hb;
        for (int e = 0; e < NB; ++e)
            basalt::kernels::mxfp4_rows_to_cols(by_rows.data() + (size_t) e * blob + down, H, F, hb.data() + (size_t) e * blob + down);
    }
    auto* dc = (uint8_t*) dev(hb.size(), hb.data());
    auto run = [&](const std::vector<int>& fill, int rows, bool check) {
        const int NE = (int) fill.size();
        std::vector<int32_t> bounds(1, 0), tok;
        std::vector<unsigned long long> up, dn;
        for (int e = 0; e < NE; ++e) {
            for (int i = 0; i < fill[(size_t) e]; ++i) tok.push_back((int32_t) (rng() % (unsigned) rows));
            bounds.push_back((int32_t) tok.size());
            up.push_back((unsigned long long) (uintptr_t) (db + (size_t) (e % NB) * blob)), dn.push_back(up.back() + down);
        }
        const int P = (int) tok.size();
        std::vector<int32_t> dst((size_t) P);
        for (int i = 0; i < P; ++i) dst[(size_t) i] = i;
        std::shuffle(dst.begin(), dst.end(), rng);
        std::vector<float> x((size_t) rows * H);
        for (float& v : x) v = ((float) (rng() % 20001) - 10000.f) * 3e-4f;
        void* act = dev(mx::act_bytes(rows, H), nullptr);
        mx::quantize_tokens((float*) dev(x.size() * 4, x.data()), rows, H, H, act, nullptr);
        auto* b = (int32_t*) dev(bounds.size() * 4, bounds.data());
        auto* blk = (int32_t*) dev(bounds.size() * 4, nullptr);
        mx::plan_blocks_w4(b, NE, blk, nullptr);
        void* h[2] = {dev(mx::act_bytes(P, F), nullptr), dev(mx::act_bytes(P, F), nullptr)};
        float* out[2] = {(float*) dev((size_t) P * H * 4, nullptr), (float*) dev((size_t) P * H * 4, nullptr)};
        mx::Product u;
        u.blobs = (unsigned long long*) dev(up.size() * 8, up.data());
        u.w_rows = F, u.w_cols = H, u.n = NE, u.act = act, u.act_rows = rows, u.bounds = b, u.blk_off = blk;
        u.blocks = mx::max_blocks_w4(P, NE), u.ids = (int32_t*) dev((size_t) P * 4, tok.data()), u.w_mxfp4 = true;
        u.relu2_rows = P, u.relu2_cap = 16.f;
        mx::Product d = u;
        d.relu2_act = nullptr, d.ids = nullptr, d.blobs = (unsigned long long*) dev(dn.size() * 8, dn.data());
        d.w_rows = H, d.w_cols = F, d.act_rows = P, d.dst_ids = (int32_t*) dev((size_t) P * 4, dst.data()), d.ld_dst = H;
        double ms[2][2] = {}, ms_col = 0;
        std::vector<unsigned long long> cn;
        for (int e = 0; e < NE; ++e) cn.push_back((unsigned long long) (uintptr_t) (dc + (size_t) (e % NB) * blob) + down);
        auto* dcn = (unsigned long long*) dev(cn.size() * 8, cn.data());
        auto* out_c = (float*) dev((size_t) P * H * 4, nullptr);
        for (int s = check ? 1 : 0; s >= 0; --s) {   // the scalar kernel first; both down products read its H
            u.scalar_check = d.scalar_check = s == 1;
            u.relu2_act = h[s], d.act = h[check ? 1 : 0], d.dst = out[s];
            for (int part = 0; part < 2; ++part)
                for (int again = 0; again < (s ? 1 : 4); ++again) {
                    cudaDeviceSynchronize();
                    const auto t0 = std::chrono::steady_clock::now();
                    mx::run(part ? d : u, nullptr);
                    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("moe products: launch failed");
                    ms[s][part] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                }
        }
        {
            mx::Product c = d;
            c.scalar_check = false, c.w_by_cols = true, c.blobs = dcn, c.dst = out_c;
            for (int again = 0; again < 4; ++again) {
                cudaDeviceSynchronize();
                const auto t0 = std::chrono::steady_clock::now();
                mx::run(c, nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("moe products: launch failed");
                ms_col = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            std::vector<float> a((size_t) P * H), b2((size_t) P * H);
            cudaMemcpy(a.data(), out[0], a.size() * 4, cudaMemcpyDeviceToHost), cudaMemcpy(b2.data(), out_c, b2.size() * 4, cudaMemcpyDeviceToHost);
            expect(std::memcmp(a.data(), b2.data(), a.size() * 4) == 0, "moe products: the column form gives the row form's bits");
        }
        std::printf("moe products %d pairs, %d experts: up %.2f ms, down %.2f ms, by columns %.2f ms", P, NE, ms[0][0], ms[0][1], ms_col);
        if (check) std::printf(" (scalar %.2f and %.2f ms)", ms[1][0], ms[1][1]);
        std::printf("\n");
        if (check) {
            std::vector<uint8_t> hv[2];
            std::vector<float> ov[2];
            for (int s = 0; s < 2; ++s) {
                hv[s].resize(mx::act_bytes(P, F)), ov[s].resize((size_t) P * H);
                cudaMemcpy(hv[s].data(), h[s], hv[s].size(), cudaMemcpyDeviceToHost);
                cudaMemcpy(ov[s].data(), out[s], ov[s].size() * 4, cudaMemcpyDeviceToHost);
            }
            const size_t so = ((size_t) P * F + 15) & ~(size_t) 15;
            size_t codes = 0, scales = 0, live = 0;
            int step = 0;
            for (size_t i = 0; i < (size_t) P * F; ++i) {
                live += hv[1][i] != 0;
                if (hv[0][i] != hv[1][i]) ++codes, step = std::max(step, std::abs((int) hv[0][i] - (int) hv[1][i]));
            }
            for (size_t i = 0; i < (size_t) P * (F / 32); ++i) scales += hv[0][so + i] != hv[1][so + i];
            double worst = 0;
            bool finite = true;
            for (int r = 0; r < P; ++r) {
                double top = 0, off = 0;
                for (int c = 0; c < H; ++c) {
                    const size_t i = (size_t) r * H + (size_t) c;
                    if (!std::isfinite(ov[0][i]) || !std::isfinite(ov[1][i])) finite = false;   // std::max would drop a NaN
                    top = std::max(top, (double) std::fabs(ov[1][i])), off = std::max(off, (double) std::fabs(ov[0][i] - ov[1][i]));
                }
                worst = std::max(worst, top > 0 ? off / top : off > 0 ? 1.0 : 0.0);
            }
            std::printf("  H: %zu of %zu codes differ (at most %d step, %zu live), %zu scales; down: %.2e of the row's largest\n", codes,
                        (size_t) P * F, step, live, scales, worst);
            expect(live > (size_t) P * F / 20 && codes < (size_t) P * F / 20000 && step <= 1 && scales <= 2, "moe products: the scalar kernel's H planes");
            expect(finite && worst < 1e-5, "moe products: the scalar kernel's down rows");
        }
        for (size_t i = 2; i < own.size(); ++i) cudaFree(own[i]);
        own.resize(2);
    };
    run({0, 1, 5, 10, 31, 32, 33, 63, 64, 65, 0, 17, 48, 7, 16, 3}, 40, true);
    std::vector<int> fill(512);
    for (int i = 0; i < 5120; ++i) ++fill[rng() % 512];
    run(fill, 512, false);
    cudaFree(own[0]), cudaFree(own[1]);
}

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mistral5_kernels_parity: no GPU\n");
        return 1;
    }
    try {
        if (argc > 1 && std::strcmp(argv[1], "--cold") == 0) return basalt::models::mistral5::cold_start(argc, argv);
        if (argc > 1 && std::strcmp(argv[1], "--step") == 0) {   // the residual step alone
            g_step_bench = true;
            test_residual();
            test_gdp();
            return g_fail ? 1 : 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--col") == 0) {   // the column form alone
            expect(test_down_col(true), "mxfp4_down_col gives the row form's product");
            return g_fail ? 1 : 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--products") == 0) {
            test_moe_products();
            std::printf(g_fail ? "%d failed\n" : "products: all passed\n", g_fail);
            return g_fail ? 1 : 0;
        }
        test_moe_products();
        test_residual();
        expect(test_latent_combine(), "latent_combine: weighted rows, normalization and offset");
        expect(test_moe_ring(), "moe_ring host visibility, masks and abort");
        test_gdp();
        expect(test_scan_bits(), "gdp_scan_prompt seeded state and output");
        test_gdp_commit();
        test_sdsa(KvFmt::Fp8);
        test_sdsa(KvFmt::Int8);
        test_plan_512();
        test_topk_split();
        test_vision();
        test_mxfp8_dense(do_bench);
        expect(test_down_col(do_bench), "mxfp4_down_col gives the row form's product");
        test_head_screen();
        if (do_bench) {
            decode_bench_detail::run_decode_grouped_bench();
            mma_peak_detail::run_mma_peak_bench();
            prefill_bench_detail::run_prompt_prefill_bench();
        }
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf(g_fail ? "mistral5_kernels_parity: %d failed\n" : "mistral5_kernels_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
