// src/models/mistral5/prompt_mix.cpp - Krater: a short prompt's experts shared out between the card and the CPU (prompt.hpp, Mix).
//
// Per MoE layer the host waits for the choices and the latent rows, counts the rows of every expert off the card and
// splits those that have any by a fixed cost (so a prompt is always split the same way): the ones with the fewest rows go to the CPU
// pool, which reads them where they lie, the others are copied in. The card computes its own experts meanwhile, then the
// copied ones part by part as they land, and takes the CPU's rows last.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/log.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <thread>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace cpu = kernels::cpu;
namespace mx = prefill::mxfp8;

namespace {
constexpr int kRoundSlots = 64;   // the staging slots of a layer the copies ahead leave to those chosen by its rows (two rounds' worth)
constexpr int kMixPairs = 8192;   // the pairs the CPU takes of a layer at most (24 MiB of rows)

/// Microseconds, measured on a Ryzen 9800X3D with DDR5-6400: an expert read by the CPU, a row through it, another group of
/// eight rows; an expert copied in (0: timed once, 128 on PCIe 4.0 x16, 240 on x8); the time the next layer's copies ahead may take, for
/// any chunk and for each of its rows.
/// BASALT_KRATER_SPLIT_COSTS=a,b,c,d,e,f,rows sets others, a single 0 turns the split off.
struct Cost {
    double expert = 35, row = 5.5, group = 10, copy = 0, between = 0, between_row = 5;
    int rows = 16384;   // the widest pass that is split
    bool on = true, fitted = false;
    Cost() {
        if (const char* e = std::getenv("BASALT_KRATER_SPLIT_COSTS"))
            on = std::sscanf(e, "%lf,%lf,%lf,%lf,%lf,%lf,%d", &expert, &row, &group, &copy, &between, &between_row, &rows) > 1, fitted = true;
    }
};
Cost& cost() {
    static Cost c;
    return c;
}

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
}  // namespace

struct PromptPath::Mix {
    int rows = 0;                       // what the host buffers hold
    float* lat = nullptr;               // pinned [rows][n_latent]
    int32_t* ids = nullptr;             // pinned [3][rows * n_used]: the choices, the card's own (with those copied ahead), the copied ones
    int32_t* to = nullptr;              // pinned [kMixPairs] the CPU rows' pairs
    float* out = nullptr;               // pinned [kMixPairs][n_latent]
    unsigned long long* tab = nullptr;  // pinned [n_moe][2][n_expert] a layer's tables
    int32_t* d_ids = nullptr;           // device [2][rows * n_used], of the open buffers
    cudaEvent_t ready = nullptr;
    uint8_t* acts = nullptr;            // [rows][kNativeActBytes]
    std::vector<cpu::ExpertJobMulti> jobs;
    double cpu_ms = 0, cpu_said = 0;    // the pool's time in the first split pass, and what the costs had said
    std::vector<int> round_e;           // the runs of experts of a layer's rounds
    std::vector<int32_t> count, order, job_of, act_of;
    std::vector<uint8_t> where;         // [n_expert] 0 the card, 1 the CPU, 2 copied in, 3 copied ahead
    std::vector<float> often;           // [n_moe * n_expert] the share of a prompt's rows that chose the expert, lately
    std::vector<int32_t> ahead;         // the experts of layer ahead_l copied in before its choices are known, slot by slot
    int ahead_l = -1;
    int64_t n_ahead = 0, n_hit = 0, n_late = 0;
    cudaEvent_t came[2] = {};
    double t_wait = 0, t_plan = 0, t_issue = 0, t_cpu = 0;
    int64_t n_cpu = 0, n_pairs = 0, n_copied = 0, n_layers = 0;

    void close() {
        for (void* p : {(void*) lat, (void*) ids, (void*) to, (void*) out, (void*) tab})
            if (p) cudaFreeHost(p);
        if (acts) platform::free_aligned(acts);
        lat = nullptr, ids = nullptr, to = nullptr, out = nullptr, tab = nullptr, acts = nullptr, rows = 0;
    }
    ~Mix() {
        close();
        for (cudaEvent_t e : {ready, came[0], came[1]})
            if (e) cudaEventDestroy(e);
    }
};

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    free_all();
    for (cudaEvent_t e : copied_) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : done_) if (e) cudaEventDestroy(e);
    if (staged_) cudaEventDestroy(staged_);
    if (io_h_) cudaFreeHost(io_h_);
    if (seen_) cudaFreeHost(seen_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
}

bool PromptPath::may_split() const {
    core::ExpertTier* tier = m_.tier();
    // an elastic tier too: begin() settled it and wrote its tables, and nothing moves in it until end()
    static const bool elastic = [] { const char* e = std::getenv("BASALT_KRATER_SPLIT_ELASTIC"); return !e || e[0] != '0'; }();
    return cost().on && tier && tier->peers().empty() && tier->pool() && (elastic || !tier->partial_lend());
}

// Whether the pass of `rows` rows about to start is split; its buffers opened.
bool PromptPath::mix_open(int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    if (!may_split() || rows > cost().rows || staging_.empty() || pass_cap() != 1 || ring_n_ * stage_n_ < 2 * kRoundSlots)
        return false;
    const auto refuse = [&] {
        cudaGetLastError();
        if (mix_) mix_->close();
        return false;
    };
    if (!mix_) mix_ = std::make_unique<Mix>();
    Mix& x = *mix_;
    const int R = rows_ < cost().rows ? rows_ : cost().rows;
    for (cudaEvent_t* e : {&x.ready, &x.came[0], &x.came[1]})
        if (!*e && cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) return refuse();
    if (x.rows < R) {
        cudaStreamSynchronize(copy_);
        x.close();
        const auto pin = [&](auto*& p, size_t n) { return cudaHostAlloc((void**) &p, n * sizeof(*p), cudaHostAllocMapped) == cudaSuccess; };
        const size_t P = (size_t) R * g.n_used;
        if (!pin(x.lat, (size_t) R * g.n_latent) || !pin(x.ids, 3 * P + 8) || !pin(x.to, kMixPairs) || !pin(x.out, (size_t) kMixPairs * g.n_latent) ||
            !pin(x.tab, (size_t) g.n_moe * 2 * g.n_expert) || !(x.acts = (uint8_t*) platform::alloc_aligned((size_t) R * cpu::kNativeActBytes, 64)))
            return refuse();
        x.rows = R;
    }
    if (!mix_ids_) {
        bool ok = true;
        mix_ids_ = (int32_t*) bufs_.take(((size_t) 2 * R * g.n_used + 8) * 4, ok);
        if (!ok) {
            mix_ids_ = nullptr;
            return refuse();
        }
    }
    x.d_ids = mix_ids_;
    static const bool behind_on = [] { const char* e = std::getenv("BASALT_KRATER_BEHIND"); return !e || e[0] != '0'; }();
    if (behind_on && !mix_upd_) {
        bool ok = true;
        float* u = (float*) bufs_.take((size_t) R * (g.n_embd + g.n_latent) * 4, ok);
        if (ok) mix_upd_ = u, mix_lat_ = u + (size_t) R * g.n_embd, work_upd_ = w_->upd, work_lat_ = w_->lat;
        else cudaGetLastError();
    }
    if (mix_upd_) w_->upd = mix_upd_, w_->lat = mix_lat_;
    asked_ = -1;
    x.t_wait = x.t_plan = x.t_issue = x.t_cpu = 0, x.n_cpu = x.n_pairs = x.n_copied = x.n_layers = x.n_ahead = x.n_hit = x.n_late = 0;
    x.often.resize((size_t) g.n_moe * g.n_expert, 0.f);
    if (seen_rows_ > 0) {   // the last whole pass's choices
        cudaStreamSynchronize(st);
        for (int l = 0; l < g.n_moe; ++l)
            for (int e = 0; e < g.n_expert; ++e) {
                const int32_t* b = seen_ + (size_t) l * seen_stride();
                mix_learn(l, e, b[e + 1] - b[e], seen_rows_);
            }
        seen_rows_ = 0;
    }
    if (cost().copy <= 0) {   // the bus of this machine, in steps of 20 us so that every start splits alike
        std::vector<int> some;   // of those off the card
        for (int e = 0; e < g.n_expert && (int) some.size() < std::min(16, stage_n_); ++e)
            if (!tier->locate(0, e).dev && tier->host_blob(0, e)) some.push_back(e);
        const int n = (int) some.size();
        double best = 1e9;
        for (int t = 0; t < 3 && n > 0; ++t) {
            cudaStreamSynchronize(copy_);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < n; ++i)
                cudaMemcpyAsync(stage_at(0, i), tier->host_blob(0, some[(size_t) i]), m_.pack().experts[0].blob_bytes, cudaMemcpyHostToDevice, copy_);
            cudaStreamSynchronize(copy_);
            best = std::min(best, ms_since(t0) * 1000 / n);
        }
        cost().copy = n > 0 ? std::max(20.0, std::round(best / 20) * 20) : 240;
        basalt::log::info("basalt mistral5", "short prompts: an expert takes %.0f us over the bus", cost().copy);
    }
    x.ahead_l = -1;
    cudaEventRecord(done_[0], st);   // the pass before has finished reading the staging
    cudaStreamWaitEvent(copy_, done_[0], 0);
    mix_ahead(0, rows);
    return true;
}

void PromptPath::mix_learn(int l, int e, int n, int rows) {
    float& f = mix_->often[(size_t) l * m_.geo().n_expert + e];
    const float w = 0.5f * std::min(1.f, (float) rows / 1500.f);
    f += w * ((float) n / (float) rows - f);
}

// The experts of layer `l` that prompts chose the most of those off the card, copied in while the card computes the blocks before
// it: as many as that takes. They are chosen by what earlier prompts used, so the same requests in the same order give the same split.
void PromptPath::mix_ahead(int l, int rows) {
    Mix& x = *mix_;
    x.ahead.clear();
    x.ahead_l = l;
    const Geometry& g = m_.geo();
    if (l >= g.n_moe) return;
    const Cost& c = cost();
    const int half = ring_n_ * stage_n_ / 2;
    const int most = std::min((int) ((c.between + c.between_row * rows) / c.copy), half - std::min(kRoundSlots, half / 2));
    const float* f = x.often.data() + (size_t) l * g.n_expert;
    core::ExpertTier* tier = m_.tier();
    for (int e = 0; e < g.n_expert; ++e)
        if (f[e] * rows >= 1.f && tier->locate(l, e).dev == nullptr) x.ahead.push_back(e);
    std::stable_sort(x.ahead.begin(), x.ahead.end(), [&](int a, int b) { return f[a] > f[b]; });
    if ((int) x.ahead.size() > most) x.ahead.resize((size_t) std::max(0, most));
    for (size_t i = 0; i < x.ahead.size(); ++i)
        cudaMemcpyAsync(stage_at(0, (l & 1) * (ring_n_ * stage_n_ / 2) + (int) i), tier->host_blob(l, x.ahead[i]),
                        m_.pack().experts[(size_t) l].blob_bytes, cudaMemcpyHostToDevice, copy_);
    cudaEventRecord(x.came[l & 1], copy_);
    cudaStreamQuery(copy_);
}

uint64_t PromptPath::mix_bytes(const Geometry& g, int rows) {
    if (!cost().on || rows > cost().rows) return 0;
    return (uint64_t) rows * ((uint64_t) (g.n_embd + g.n_latent) * 4 + 2 * (uint64_t) g.n_used * 4) + 4096;
}

void PromptPath::ask(int l, const float* lat, const int32_t* ids, int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    Mix& x = *mix_;
    carry(x.ids, ids, (size_t) rows * g.n_used * 4, st);
    carry(x.lat, lat, (size_t) rows * g.n_latent * 4, st);
    cudaEventRecord(x.ready, st);
    cudaStreamQuery(st);
    asked_ = l;
}

void PromptPath::experts_mixed(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, k = g.n_used;
    const int P = rows * k;
    Mix& x = *mix_;
    core::ExpertTier* tier = m_.tier();
    auto t0 = std::chrono::steady_clock::now();
    const auto lap = [&](double& to) { to += ms_since(t0), t0 = std::chrono::steady_clock::now(); };
    if (asked_ != l) ask(l, lat, ids, rows, st);
    asked_ = -1;
    mx::quantize_tokens(lat, rows, LT, LT, act_, st);
    cudaStreamQuery(st);
    if (cudaEventSynchronize(x.ready) != cudaSuccess) throw std::runtime_error("mistral5 prompt: the experts' choices did not arrive");
    lap(x.t_wait);

    // the rows of each expert; those off the card with any, the fewest first
    const size_t base = (size_t) l * NE;
    const auto on_card = [&](int e) { return tier->locate(l, e).dev != nullptr; };
    x.count.assign((size_t) NE, 0);
    for (int p = 0; p < P; ++p) {
        const int e = x.ids[p];
        if (e < 0 || e >= NE) throw std::runtime_error("mistral5 prompt: expert " + std::to_string(e) + " chosen (is the card lost?)");
        ++x.count[(size_t) e];
    }
    x.order.clear();
    x.where.assign((size_t) NE, 0);
    unsigned long long *up = x.tab + (size_t) l * 2 * NE, *dn = up + NE;
    for (int e = 0; e < NE; ++e) up[e] = (unsigned long long) up_h_[base + e], dn[e] = (unsigned long long) dn_h_[base + e];
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    const int half = ring_n_ * stage_n_ / 2, first = (l & 1) * half;
    int n_ahead = 0;
    if (x.ahead_l != l) x.ahead.clear();
    for (const int e : x.ahead) {
        uint8_t* to = stage_at(0, first + n_ahead++);
        up[e] = (unsigned long long) to, dn[e] = (unsigned long long) (to + L.down_off);
        x.where[(size_t) e] = 3;
        x.n_hit += x.count[(size_t) e] > 0;
    }
    x.n_ahead += n_ahead;
    // Landed already, as nearly always: one product with the card's own (an expert's rows come out the same either way).
    const bool landed = n_ahead > 0 && cudaEventQuery(x.came[l & 1]) == cudaSuccess;
    x.n_late += n_ahead > 0 && !landed;
    for (int e = 0; e < NE; ++e) mix_learn(l, e, x.count[(size_t) e], rows);
    for (int e = 0; e < NE; ++e)
        if (x.where[(size_t) e] != 3 && x.count[(size_t) e] > 0 && !on_card(e)) x.order.push_back(e), x.where[(size_t) e] = 2;
    std::stable_sort(x.order.begin(), x.order.end(), [&](int a, int b) { return x.count[(size_t) a] < x.count[(size_t) b]; });
    const Cost& c = cost();
    const int off = (int) x.order.size(), slots = half - n_ahead;
    static const double share = [] { const char* e = std::getenv("BASALT_KRATER_AHEAD_SHARE"); return e ? std::atof(e) : 0.5; }();
    const double also = share * c.copy * n_ahead;   // the bus has the next layer's copies ahead to bring too, about as many as this layer's
    double cpu_us = 0;
    int n_cpu = 0, n_rows = 0;
    while (n_cpu < off) {   // one more to the CPU while that ends the later of the two sides sooner
        const int n = x.count[(size_t) x.order[(size_t) n_cpu]];
        const double more = c.expert + c.row * n + c.group * ((n - 1) / cpu::MAXT);
        if (n_rows + n > kMixPairs || cpu_us + more > (off - n_cpu) * c.copy + also) break;
        cpu_us += more, n_rows += n;
        x.where[(size_t) x.order[(size_t) n_cpu++]] = 1;
    }
    if (off > n_cpu && slots < 2) throw std::runtime_error("mistral5 prompt: no staging for the experts to copy in");

    // the pairs of each side, the CPU's jobs
    const size_t each = ((size_t) x.rows * k + 3) / 4 * 4;
    int32_t *own = x.ids + each, *in = own + each;
    x.job_of.assign((size_t) NE, -1);
    x.act_of.assign((size_t) rows, -1);
    x.jobs.clear();
    int n_act = 0, n_out = 0;
    for (int p = 0; p < P; ++p) {
        const int e = x.ids[p], r = p / k, w = x.where[(size_t) e];
        own[p] = w == 0 || (landed && w == 3) ? e : -1;
        in[p] = w == 2 || (!landed && w == 3) ? e : -1;
        if (w != 1) continue;
        int& j = x.job_of[(size_t) e];
        if (j < 0 || x.jobs[(size_t) j].nt == cpu::MAXT) {
            j = (int) x.jobs.size();
            x.jobs.emplace_back();
            x.jobs.back().blob = tier->host_blob(l, e);
        }
        if (x.act_of[(size_t) r] < 0) x.act_of[(size_t) r] = n_act++;
        cpu::ExpertJobMulti& job = x.jobs[(size_t) j];
        job.nact[job.nt] = x.acts + (size_t) x.act_of[(size_t) r] * cpu::kNativeActBytes;
        job.out[job.nt++] = x.out + (size_t) n_out * LT;
        x.to[n_out++] = p;
    }
    lap(x.t_plan);

    // the copies in: all at once where they fit, else in rounds through the two halves of the slots left, each round's copies
    // behind the products of the round before the last. A round is a run of experts, so one sort serves them all.
    const int n_in = off - n_cpu;
    const bool rounds = n_in > slots;
    const int per = rounds ? slots / 2 : std::max(1, n_in);
    x.round_e.assign(1, 0);
    int done = 0;
    for (int e = 0; e < NE && done < n_in; ++e) {
        if (x.where[(size_t) e] != 2) continue;
        if (done > 0 && done % per == 0) x.round_e.push_back(e);
        uint8_t* to = stage_at(0, first + n_ahead + (rounds ? done % (2 * per) : done));
        up[e] = (unsigned long long) to, dn[e] = (unsigned long long) (to + L.down_off);
        ++done;
    }
    x.round_e.push_back(NE);
    const int n_rounds = (int) x.round_e.size() - 1;
    const auto copy_round = [&](int q) {
        for (int e = x.round_e[(size_t) q]; e < x.round_e[(size_t) q + 1]; ++e)
            if (x.where[(size_t) e] == 2)
                cudaMemcpyAsync((void*) up[e], tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes, cudaMemcpyHostToDevice, copy_);
        cudaEventRecord(copied_[q & 1], copy_);
        cudaStreamQuery(copy_);
    };
    mix_wrote_ = true;
    carry((void*) (up_ptrs_ + base), up, (size_t) NE * 8, st);
    carry((void*) (dn_ptrs_ + base), dn, (size_t) NE * 8, st);
    carry(x.d_ids, own, (size_t) P * 4, st);
    const auto* d_up = reinterpret_cast<const unsigned long long*>(up_ptrs_ + base);
    const auto* d_dn = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + base);
    expert_sort(g, eb_, x.d_ids, rows, st);
    expert_range(g, eb_, d_up, d_dn, act_, rows, P, out, 0, NE, st);
    cudaStreamQuery(st);
    lap(x.t_issue);

    // Handing a copy to the card costs its thread up to 60 us, so one of their own does it while the pool computes. It launches the
    // copied experts' products too, each round behind its copies, and then the next layer's copies ahead. The stream is its own till it is joined.
    std::exception_ptr fault;
    std::thread bus([&] {
        try {
            cudaSetDevice(m_.device());
            // Windows: the driver takes a wait together with the launches before it, and copies count as landed only once those behind them are through
#ifdef _WIN32
            const bool host_waits = true;
#else
            const bool host_waits = false;
#endif
            const auto await = [&](cudaEvent_t e) {
                if ((host_waits ? cudaEventSynchronize(e) : cudaStreamWaitEvent(st, e, 0)) != cudaSuccess)
                    throw std::runtime_error("mistral5 prompt: the experts' copies did not arrive");
            };
            if (n_in)
                for (int q = 0; q < std::min(2, n_rounds); ++q) copy_round(q);
            const cudaEvent_t came = x.came[l & 1];
            const bool early = !host_waits && n_rounds <= 2;
            if (early) mix_ahead(l + 1, rows);
            if (n_in || (n_ahead && !landed)) {
                int32_t* d_in = x.d_ids + (P + 3) / 4 * 4;
                carry(d_in, in, (size_t) P * 4, st);
                expert_sort(g, eb_, d_in, rows, st);
                if (n_ahead && !landed) await(came);
                for (int q = 0; q < n_rounds; ++q) {
                    if (n_in) await(copied_[q & 1]);
                    expert_range(g, eb_, d_up, d_dn, act_, rows, P, out, x.round_e[(size_t) q], x.round_e[(size_t) q + 1], st);
                    if (q + 2 >= n_rounds) continue;
                    cudaEventRecord(done_[q & 1], st);
                    cudaStreamQuery(st);
                    cudaStreamWaitEvent(copy_, done_[q & 1], 0);
                    copy_round(q + 2);
                }
                cudaStreamQuery(st);
            }
            if (!early) mix_ahead(l + 1, rows);
        } catch (...) {
            fault = std::current_exception();
        }
    });
    struct Join {
        std::thread& t;
        ~Join() { if (t.joinable()) t.join(); }
    } join{bus};
    if (!x.jobs.empty()) {
        const cpu::NativeFmt& f = tier->fmt(l);
        for (int r = 0; r < rows; ++r)
            if (x.act_of[(size_t) r] >= 0) cpu::native_quant_act(f, x.lat + (size_t) r * LT, x.acts + (size_t) x.act_of[(size_t) r] * cpu::kNativeActBytes);
        const auto t1 = std::chrono::steady_clock::now();
        tier->pool()->run_split_multi_native(f, x.jobs.data(), (int) x.jobs.size());
        x.cpu_ms += ms_since(t1), x.cpu_said += cpu_us / 1000;
    }
    bus.join();
    if (fault) std::rethrow_exception(fault);
    if (!x.jobs.empty()) {
        scatter_rows(x.out, x.to, n_out, LT, out, st);
        cudaStreamQuery(st);
    }
    lap(x.t_cpu);
    if (Cost& k = cost(); !k.fitted && l + 1 == g.n_moe && x.cpu_said > 0) {   // this CPU's speed, once, from the read that warms the start up; in steps so that every start splits alike
        const double by = std::clamp(std::round(x.cpu_ms / x.cpu_said * 4) / 4, 0.5, 6.0);
        k.expert *= by, k.row *= by, k.group *= by, k.fitted = true;
        basalt::log::info("basalt mistral5", "short prompts: the CPU takes %.2f times the time of a Ryzen 9800X3D", by);
    }
    x.n_cpu += n_cpu, x.n_pairs += n_out, x.n_copied += n_in;
    static const bool say = std::getenv("BASALT_KRATER_TIME") != nullptr || std::getenv("BASALT_KRATER_SPLIT_LOG") != nullptr;
    if (++x.n_layers == g.n_moe && say)
        basalt::log::info("basalt mistral5", "SPLIT %d rows: wait %.0f ms, plan %.0f, issue %.0f, CPU %.0f; per layer %.0f experts (%.0f pairs) "
                          "on the CPU, %.0f copied, %.0f ahead (%.0f used, too late in %d layers)", rows, x.t_wait, x.t_plan, x.t_issue, x.t_cpu, (double) x.n_cpu / g.n_moe,
                          (double) x.n_pairs / g.n_moe, (double) x.n_copied / g.n_moe, (double) x.n_ahead / g.n_moe, (double) x.n_hit / g.n_moe, (int) x.n_late);
}

}  // namespace basalt::models::mistral5
