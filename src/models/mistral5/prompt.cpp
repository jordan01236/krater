// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "basalt/core/budget_watch.hpp"
#include "basalt/core/device_take_local.hpp"
#include "basalt/core/card_alive.hpp"
#include "basalt/core/krater_time.hpp"
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/bf16_mx.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"

#include <functional>
#include <cstring>
#include <unistd.h>
#include <cstdlib>
#include <cublas_v2.h>

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) (kStreams + g.mtp_fuse) * g.n_embd * 4 + 2 * 4; }

// The prompt products run on one stream. A router's BF16 rows, the experts' latent planes and a
// dense product's input planes are never live together. Keep disjoint sizes for the tier budget.
size_t input_bytes(const Geometry& g, int64_t rows, bool share) {
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);
    const size_t dense = mx::act_bytes(rows, wide), latent = mx::act_bytes(rows, g.n_latent);
    const size_t bf = (size_t) rows * g.n_embd * sizeof(uint16_t);
    return share ? std::max({dense, latent, bf}) : dense + latent + bf;
}

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");



bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    int peer_homes = 0;
    if (tier && !tier->peers().empty()) {
        for (int l = 0; l < m_.pack().geo.n_moe; ++l) {
            int cnt = 0;
            for (int e = 0; e < m_.pack().geo.n_expert; ++e)
                if (tier->locate(l, e).peer != nullptr) ++cnt;
            peer_homes = std::max(peer_homes, cnt);
        }
    }
    if (!tier || tier->peers().empty() || peer_homes <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        cudaSetDevice(peers[c]->device());
        ok = cudaStreamCreateWithFlags(&bounce_.st[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2 + 1], cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(prev);
    // a second card whose memory the main card reaches, and the other way: its experts are copied card to card in one hop in
    // place of two through the bounce. Peer access is enabled here for each pair that allows it.
    direct_.assign(peers.size(), 0);
    const auto reach = [&](int from, int to) {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can) {
            cudaGetLastError();
            return false;
        }
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(from);
        const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
        cudaGetLastError();
        cudaSetDevice(cur);
        return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
    };
    for (size_t c = 0; c < peers.size(); ++c)
        direct_[c] = reach(m_.device(), peers[c]->device()) && reach(peers[c]->device(), m_.device()) &&
                     core::peer_copy_verified(peers[c]->device(), copy_);
    basalt::log::info("basalt mistral5", "the prompt's staging copies the experts of %d of %zu second cards card to card, the others through the host",
                      (int) std::count(direct_.begin(), direct_.end(), 1), peers.size());
    const size_t bytes = (size_t) 2 * peer_homes * m_.stage_slot();
    if (!ok || cudaHostAlloc((void**) &bounce_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = peer_homes;
    return true;
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    std::vector<cudaEvent_t*> events{&staged_};
    for (int i = 0; i < kRing; ++i) events.insert(events.end(), {&copied_[i], &done_[i]});
    for (cudaEvent_t* e : events)
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    if (cudaHostAlloc((void**) &seen_, (size_t) m_.geo().n_moe * seen_stride() * 4, cudaHostAllocMapped) != cudaSuccess) {
        seen_ = nullptr;
        err = "cannot pin the prompt's expert counts";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    // Krater: rocBLAS gives a handle 32 MiB of its own and frees them at the first cublasSetWorkspace, which came in the middle of
    // the first prompt's products. Freed here, with the card idle.
    if (!std::getenv("BASALT_KRATER_LATE_BLAS")) {
        cudaDeviceSynchronize();
        cublasSetWorkspace(h, nullptr, 0);
    }
    return open_bounce(err);
}

// Placement budget before sharing buffers (the staging apart).
uint64_t PromptPath::buffer_bytes(const Geometry& g, int64_t context, int rows) {
    const int64_t R = rows, P = R * g.n_used;
    uint64_t sum = prompt_work_bytes(g, rows, context, false);
    sum += input_bytes(g, R, false);
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += kBlasWorkspace;
    return sum + 32 * kMiB;   // the allocations' granules
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context) {
    return buffer_bytes(g, context, kHomeChunk) + kMargin;
}

uint64_t PromptPath::work_bytes(int rows) const { return buffer_bytes(m_.geo(), m_.context(), rows); }

void* PromptBuffers::take(size_t bytes, bool& ok) {
    if (!ok) return nullptr;
    const size_t n = (std::max<size_t>(bytes, 16) + 255) & ~size_t(255);
    if (n > left) return probe ? core::device_take_local(owned, bytes, ok, local, probe) : core::device_take(owned, bytes, ok);
    // Carve from the end. The untouched prefix holds the shallowest displaced experts.
    left -= n;
    return base + left;
}

static core::BudgetWatch budget_watch;   // over the first prompts after a load (while the crumbs are on)

// Measuring: the card's room as the runtime and as the OS see it.
static void say_room(const char* when) {
    if (!core::KraterTime::get().on()) return;
    size_t f = 0, t = 0, hf = 0, ht = 0;
    core::gpu_mem_info(&f, &t);
    cudaMemGetInfo(&hf, &ht);
    hipDeviceProp_t p;
    uint64_t budget = 0, used = 0;
    if (hipGetDeviceProperties(&p, 0) != hipSuccess || !basalt::platform::local_vram_budget(budget, used, p.luid)) return;
    basalt::log::info("basalt mistral5", "ROOM %s: free %llu MiB (runtime %llu), budget %llu, used %llu, left %lld", when, (unsigned long long) (f >> 20),
                      (unsigned long long) (hf >> 20), (unsigned long long) (budget >> 20), (unsigned long long) (used >> 20),
                      ((long long) budget - (long long) used) / (1 << 20));
}

// A test: every fresh buffer touched page by page on the stream the prompt runs on, a crumb after each, so that the crumbs
// name the buffer whose touch loses the card.
void PromptPath::touch_all(cudaStream_t st) {
    auto& z = core::KraterTime::get();
    static uint32_t* wrong = nullptr;
    const size_t n = bufs_.owned.size();
    if (wrong == nullptr && cudaHostAlloc((void**) &wrong, 4096, cudaHostAllocDefault) != cudaSuccess) return;
    std::memset(wrong, 0, 4096);
    static std::vector<std::string> names;   // the crumbs keep the pointers
    names.reserve(1024);
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < n && i < 1000; ++i) {
        void* b0 = nullptr;
        size_t bytes = 0;
        if (hipMemGetAddressRange((hipDeviceptr_t*) &b0, &bytes, (hipDeviceptr_t) bufs_.owned[i]) != hipSuccess) continue;
        char t[96];
        std::snprintf(t, sizeof t, "touch %d: %p, %.2f MiB", (int) i, bufs_.owned[i], (double) bytes / 1048576.0);
        names.push_back(t);
        bk::touch_pages(bufs_.owned[i], bytes, (uint32_t) i * 7919u + 1u, wrong + i, st);
        z.step(names.back().c_str(), st);
    }
    cudaStreamSynchronize(st);
    size_t bad = 0;
    for (size_t i = 0; i < n && i < 1000; ++i)
        if (wrong[i]) ++bad, basalt::log::error("basalt mistral5", "TOUCH: %u pages of buffer %d lost what was written", wrong[i], (int) i);
    basalt::log::info("basalt mistral5", "TOUCH: %d fresh buffers touched in %.1f ms, %d with lost pages", (int) n,
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), (int) bad);
    for (void* p : staging_) cudaMemsetAsync(p, 0, 4096, st);
    core::card_alive(true, "the touch of the fresh buffers");
}

cudaError_t PromptPath::alloc_all() {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used;
    // When both fit in the loan, put work at the deep end. The first layers have many
    // copies there and we can read them before work starts. On a smaller loan take staging first.
    const size_t bytes = staging_bytes();   // includes a zeroed page past each block's last blob
    const bool deep = stage_n_ > 0 && bufs_.left >= bytes + prompt_work_bytes(g, rows_, m_.context(), true);
    bool ok = true;
    bufs_.probe = copy_, bufs_.local = true;
    // Krater: the staging in blocks. The Windows driver puts an allocation into one free piece of the card or into host
    // memory, and the free room lies in pieces; the work's largest buffer cannot be split, so it goes before the staging.
    const auto take_staging = [&] {
        for (int left = ring_n_ * stage_n_; ok && left > 0; left -= stage_block_) {
            const size_t n = (size_t) std::min(left, stage_block_) * m_.stage_slot() + 4096;
            void* p = bufs_.take(n, ok);
            if (!ok) break;
            staging_.push_back((uint8_t*) p);
            cudaMemsetAsync(p, 0, n, copy_);
        }
    };
    const bool split = stage_block_ < ring_n_ * stage_n_;
    if (stage_n_ > 0 && !deep && !split) take_staging();
    if (ok) ok = work_layout(*w_, g, rows_, m_.context(), bufs_);
    if (ok && stage_n_ > 0 && (deep || split)) take_staging();
    const auto a = [&](size_t b) { return bufs_.take(b, ok); };
    act_ = (uint16_t*) a(input_bytes(g, R, true));
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P * 4), eb_.dst = (int32_t*) a((size_t) P * 4), eb_.exp = (int32_t*) a((size_t) P * 4);
    eb_.xq_h = w_->proj;
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    blas_ws_ = a(kBlasWorkspace);
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? hipErrorUnknown : status;
    }
    if (core::KraterTime::get().on()) {   // measuring: is every buffer really on the card? (host memory fills at PCIe speed)
        for (void* p : bufs_.owned) {
            void* b0 = nullptr;
            size_t n = 0;
            if (hipMemGetAddressRange((hipDeviceptr_t*) &b0, &n, (hipDeviceptr_t) p) != hipSuccess || n < (size_t) kMiB) continue;
            cudaMemsetAsync(p, 0, n, copy_);
            cudaStreamSynchronize(copy_);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 3; ++i) cudaMemsetAsync(p, 0, n, copy_);
            cudaStreamSynchronize(copy_);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const char* is = std::find(staging_.begin(), staging_.end(), p) != staging_.end() ? "staging" : p == w_->proj ? "proj" : p == w_->xa ? "xa" : p == w_->scores ? "scores" : p == w_->routed ? "routed" : p == w_->streams ? "streams" : "";
            basalt::log::info("basalt mistral5", "PLACE %8.1f MiB %7.0f GB/s %s", n / 1048576.0, 3.0 * n / s / 1e9, is);
        }
    }
    plan_rows_ = 0;
    return cudaSuccess;
}

void PromptPath::free_all() {
    // No transfer may outlive the scratch it uses, including the initial clear on an error path.
    if (copy_) cudaStreamSynchronize(copy_);
    for (void* p : bufs_.owned) cudaFree(p);
    bufs_.owned.clear();
    bufs_.base = nullptr;
    bufs_.left = 0;
    staging_.clear();
    stage_n_ = 0;
    mix_ids_ = nullptr;
    mix_upd_ = mix_lat_ = work_upd_ = work_lat_ = nullptr;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    pass_streams_.clear();
    pass_io_.clear();
    hold_ = false;
}

int PromptPath::pass_limit() const { return kPassChunks; }

void PromptPath::use(int s) {
    w_->streams = pass_streams_[(size_t) s];
    w_->io = pass_io_[(size_t) s];
}

// A test (BASALT_KRATER_TIERCHECK=1): every expert the tier says is on the card against its RAM copy, and the card's table.
static void tier_check(core::ExpertTier* tier, int NL, int NE, const std::function<size_t(int)>& bytes, cudaStream_t st, const char* when) {
    static const bool on = std::getenv("BASALT_KRATER_TIERCHECK") != nullptr;
    if (!on) return;
    cudaStreamSynchronize(st);
    int dev = 0, bad = 0, late = 0, again = 0;
    std::string list;
    std::vector<uint8_t> v;
    for (int l = 0; l < NL; ++l)
        for (int e = 0; e < NE; ++e) {
            const uint8_t *d = tier->locate(l, e).dev, *h = tier->host_blob(l, e);
            if (!d || !h) continue;
            ++dev;
            v.resize(bytes(l));
            cudaMemcpy(v.data(), d, v.size(), cudaMemcpyDeviceToHost);
            if (std::memcmp(v.data(), h, v.size()) == 0) continue;
            size_t at = 0, zero = 0;
            while (v[at] == h[at]) ++at;
            for (const uint8_t b : v) zero += b == 0;
            usleep(20000);
            cudaMemcpy(v.data(), d, v.size(), cudaMemcpyDeviceToHost);
            late += std::memcmp(v.data(), h, v.size()) == 0;
            cudaMemcpy((void*) d, h, v.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(v.data(), d, v.size(), cudaMemcpyDeviceToHost);
            again += std::memcmp(v.data(), h, v.size()) == 0;
            if (bad++ < 6) list += " " + std::to_string(l) + "/" + std::to_string(e) + " from byte " + std::to_string(at) + " of " + std::to_string(v.size()) + " (" + std::to_string(zero) + " zero, slot at " + std::to_string((d - tier->locate_base()) >> 20) + " MiB)";
        }
    basalt::log::info("basalt mistral5", "TIERCHECK %s: %d experts on the card, %d wrong (%d right after a wait, %d after another copy)%s", when, dev, bad, late, again, list.c_str());
}

bool PromptPath::begin(cudaStream_t st, int rows, bool& windows, std::string& err) {
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) fit_ = kMaxChunk;   // a fresh read tries the widest buffers again
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    if (const char* e = std::getenv("BASALT_KRATER_NOROOM"); e && std::atoi(e) == 2) {   // a test: windows with nothing lent before
        windows = true;
        return true;
    }
    tier_check(tier, NL, NE, [&](int l) { return (size_t) m_.pack().experts[(size_t) l].blob_bytes; }, st, "before the lend");
    uint8_t* loan = nullptr;   // Krater: the block that held expert copies while decoding; the buffers are carved from it
    size_t loan_b = 0;
    if (!tier->borrow_ext(loan, loan_b)) loan = nullptr, loan_b = 0;
    const auto fallback = [&] {
        free_all();
        if (!restore_tier(st, err)) return false;
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        windows = true;
        return true;
    };
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return most;
    };
    // the room: the buffers, and two layers' staging of the experts off the card, which grows as the tier lends
    const auto savings = [&] {
        const uint64_t budget = prompt_work_bytes(g, rows_, m_.context(), false) + input_bytes(g, rows_, false);
        const uint64_t used = prompt_work_bytes(g, rows_, m_.context(), true) + input_bytes(g, rows_, true);
        return budget > used ? budget - used : 0;
    };
    // Krater: the room the buffers really take. They share space (alloc_all lays them out so); asking for the disjoint budget
    // of the tier's plan made the chunks smaller than the card can hold, and every pass copies the experts in again.
    uint64_t own = work_bytes(rows_) - savings() + mix_bytes(g, rows_) + kMargin;
    int most = most_off();
    const bool fixed = most > 0 && !tier->partial_lend();   // fixed homes: nothing to lend, so the plan fits the free room
    wide_ = false;
    int parts = 1, chosen = 1;                               // a layer's parts, the chunks of a pass
    ring_n_ = 2;
    if (fixed) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        free_b += loan_b;
        parts = tier->peers().empty() ? kParts : 1;
        // a long read: wide chunks beat many buffers (small parts, few of them, and the room goes to the chunk's rows)
        static const int wide_from = [] { const char* e = std::getenv("BASALT_KRATER_WIDE"); return e ? std::atoi(e) : kWideRead; }();
        wide_ = parts > 1 && rows > wide_from;
        if (wide_) parts = kWideParts;
        const uint64_t part_b = (uint64_t) ((most + parts - 1) / parts) * slot;
        const char* air = std::getenv("BASALT_KRATER_HEADROOM");   // measuring: MiB left alone above the floor
        const uint64_t base = tier->free_floor() + kMargin + (air ? (uint64_t) std::max(0, std::atoi(air)) * kMiB : 0);
        const char* force = std::getenv("BASALT_KRATER_RING");   // measuring: this many buffers
        std::vector<int> rings = parts == 1 ? std::vector<int>{2} : wide_ ? std::vector<int>{4, 3, 2} : std::vector<int>{8, 6, 4, 3, 2};
        if (force && parts > 1) rings = {std::clamp(std::atoi(force), 2, (int) kRing)};
        // The fewest passes (each copies every expert the card lacks), then the most buffers, then the fewest chunks.
        bool found = false;
        // a read the split takes (prompt_mix.cpp): one chunk, which few buffers serve
        if (may_split() && mix_bytes(g, rows) > 0)
            for (const int ring : rings) {
                const int width = (rows + kMinChunk - 1) / kMinChunk * kMinChunk;
                rows_ = width;
                if (width > kMaxChunk || free_b < base + ring * part_b + work_bytes(width) - savings() + mix_bytes(g, width)) continue;
                found = true, chosen = 1, ring_n_ = ring;
                break;
            }
        for (int passes = (rows + kPassRows - 1) / kPassRows; !found && passes <= (rows + kMinChunk - 1) / kMinChunk; ++passes) {
            const int reach = ((rows + passes - 1) / passes + kMinChunk - 1) / kMinChunk * kMinChunk;
            for (const int ring : rings) {
                for (int chunks = 1; !found && chunks <= (ring >= parts ? 8 : 1); ++chunks) {
                    const int width = ((reach + chunks - 1) / chunks + kMinChunk - 1) / kMinChunk * kMinChunk;
                    rows_ = width;
                    const uint64_t need = base + ring * part_b + work_bytes(width) - savings() +
                                          (uint64_t) (chunks - 1) * width * pass_row_bytes(g);
                    if (free_b < need) continue;
                    found = true, chosen = chunks, ring_n_ = ring;
                }
                if (found) break;
            }
        }
        if (!found) {
            rows_ = fit_ = kMinChunk;
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB free are too few for any chunk", (unsigned long long) (free_b >> 20));
            return fallback();
        }
        fit_ = rows_;
        own = work_bytes(rows_) - savings() + mix_bytes(g, rows_) + kMargin;
    }
    if (!fixed && most > 0 && tier->peers().empty()) {   // a small card: a layer's copied experts in kParts parts, one layer of staging and not two
        size_t free_b = 0, total_b = 0;
        static const char* ring = std::getenv("BASALT_KRATER_RING");   // measuring: 2 = two whole layers
        if (core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && (ring ? std::atoi(ring) > 2 : 2 * (uint64_t) most * slot > total_b / 8)) parts = ring_n_ = kParts;
    }
    const auto stage_room = [&] { return (uint64_t) ring_n_ * (uint64_t) ((most + parts - 1) / parts) * slot; };
    // the streams of the chunks beside the first one of a pass (a pass copies each layer's experts in once for all of them)
    uint64_t extra = most > 0 && tier->partial_lend() ? (uint64_t) (std::min(pass_limit(), (rows + rows_ - 1) / rows_) - 1) * rows_ * pass_row_bytes(g) : 0;
    for (int round = 0;; ++round) {
        const uint64_t need = own + extra + stage_room();   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        free_b += loan_b;
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) break;
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = need - avail;
        // lend() is asked for the whole room, not for what is short: it counts what the card has free already. Past the block on
        // loan it closes that block too, so the buffers then come from fresh memory.
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(need);
        if (lent) loan = nullptr, loan_b = 0;
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them
            extra = 0;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {   // narrower buffers: more chunks, each with the same copies
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) - savings() + mix_bytes(g, rows_) + kMargin;
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle();
        most = most_off();
    }
    static const int no_room = [] { const char* e = std::getenv("BASALT_KRATER_NOROOM"); return e ? std::atoi(e) : 0; }();   // a test: 1 = as if the lend was not enough
    if (no_room == 1) return fallback();
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = chosen;
    if (!fixed && most > 0 && rows > rows_) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        const uint64_t need = tier->free_floor() + own + stage_room();
        const uint64_t spare = free_b > need ? free_b - need : 0;
        pass = (int) std::min<uint64_t>({(uint64_t) kMaxPass, 1 + spare / (rows_ * pass_row_bytes(g)),
                                        (uint64_t) ((rows + rows_ - 1) / rows_)});
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    bufs_.base = loan;
    bufs_.left = loan_b & ~size_t(4095);   // carved from the end: every buffer aligned
    stage_n_ = (most + parts - 1) / parts;
    stage_block_ = fixed ? kStageBlock : ring_n_ * stage_n_;
    if (std::getenv("BASALT_KRATER_TIME"))
        basalt::log::info("basalt mistral5", "ROOM chunks of %d rows, %d a pass, %d buffers of %d experts, work %llu MiB, staging %llu MiB", rows_, pass, ring_n_, stage_n_,
                          (unsigned long long) (own >> 20), (unsigned long long) (stage_room() >> 20));
    if (core::KraterTime::get().crumbs_on()) budget_watch.start();
    say_room("before");
    const cudaError_t status = alloc_all();
    say_room("after");
    if (static bool first = true; first && status == cudaSuccess && core::KraterTime::get().crumbs_on()) {   // tests against the card's loss at the first product
        first = false;
        if (const char* e = std::getenv("BASALT_KRATER_REST")) std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(e)));
        if (std::getenv("BASALT_KRATER_TOUCH")) touch_all(st);
    }
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    for (int s = 1; s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) rows_ * (kStreams + g.mtp_fuse) * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
    }
    if (pass_cap() > 1)
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_);
    if (fixed)
        basalt::log::info("basalt mistral5", "prompt path: %d rows a chunk, %d a pass, staging of %d buffers of %d experts (%llu MiB)", rows_,
                          pass_cap(), ring_n_, stage_n_, (unsigned long long) (staging_bytes() >> 20));
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    say_room("with pass");
    ram_.clear();
    parts_.clear();
    part_of_.assign(1, 0);
    auto &up = up_h_, &dn = dn_h_;
    up.assign((size_t) NL * NE, nullptr), dn.assign((size_t) NL * NE, nullptr);
    mix_wrote_ = false;
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0;
        ram_.emplace_back();
        parts_.push_back({0, NE});
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                if (k == stage_n_) {   // the part is full: the next one starts here
                    parts_.back().e1 = e;
                    parts_.push_back({e, NE});
                    ram_.emplace_back();
                    k = 0;
                }
                uint8_t* to = stage_at((int) (parts_.size() - 1) % ring_n_, k);
                dev = to;
                Staged x{k++, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                x.batch = false;
                if (!x.host) {   // a second card's home
                    int pc = -1;
                    core::PeerExperts* pl = tier->peer_for(l);
                    for (size_t ci = 0; ci < tier->peers().size(); ++ci)
                        if (tier->peers()[ci].get() == pl) { pc = (int) ci; break; }
                    if (!src.peer || pc < 0 || nb >= bounce_.n) {
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = pc, x.bk = nb++;
                }
                ram_.back().push_back(x);
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + L.down_off;
        }
        part_of_.push_back((int) parts_.size());
    }
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    eb_.down_by_cols = m_.experts()->down_by_cols();
    core::card_alive(true, "the prompt's buffers");
    if (auto& z = core::KraterTime::get(); z.crumbs_on()) {   // two tests against the loss of the card at the first product
        if (std::getenv("BASALT_KRATER_ICINV")) bk::drop_code_cache(z.outside(), st), z.step("code cache dropped", st);
        if (std::getenv("BASALT_KRATER_WARMUP")) {
            for (uint32_t g = 64; g <= 6144; g += 160) bk::warm_card(z.outside(), g, 20000, st);
            z.step("warmed", st);
        }
    }
    began_ = true;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    const auto t0 = std::chrono::steady_clock::now();
    cudaStreamSynchronize(st);
    budget_watch.stop();
    free_all();
    const auto t1 = std::chrono::steady_clock::now();
    const bool ok = restore_tier(st, err);
    if (std::getenv("BASALT_KRATER_TIME"))
        basalt::log::info("basalt mistral5", "TOOK free %.1f ms, copies back %.1f ms", std::chrono::duration<double, std::milli>(t1 - t0).count(),
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
    return ok;
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    return work_bytes(rows_) + (staging_.empty() ? 0 : staging_bytes());
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
    if (!tier->reclaim(err, true)) {
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
        err.clear();
    }
    tier->grow();
    const auto size = [&](int l) { return (size_t) m_.pack().experts[(size_t) l].blob_bytes; };
    tier_check(tier, m_.geo().n_moe, m_.geo().n_expert, size, st, "handed back");
    if (!m_.experts()->prompt_begin(st, err)) return false;
    tier_check(tier, m_.geo().n_moe, m_.geo().n_expert, size, st, "tables written");
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::issue(int q) {
    const int b = q % ring_n_;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    core::KraterTime::get().copied(copy_);   // odd marks: before a buffer's copies, even ones: after them
    // a layer's second-card homes are all on one card; where it reaches the main card they go card to card (below)
    int card = -1;
    for (const Staged& x : ram_[(size_t) q])
        if (!x.host) {
            card = x.card;
            break;
        }
    const bool direct = card >= 0 && !direct_.empty() && direct_[(size_t) card];
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    if (card >= 0 && !direct) {
        cudaSetDevice(m_.tier()->peers()[(size_t) card]->device());
        cudaStreamWaitEvent(bounce_.st[(size_t) card], copied_[b], 0);
        for (const Staged& x : ram_[(size_t) q]) {
            if (x.host) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[(size_t) card]);
        cudaEventRecord(bounce_.out[(size_t) card * 2 + b], bounce_.st[(size_t) card]);
        cudaSetDevice(m_.device());
    }
    const auto queue = [&](int half, const Staged& x) {
        batch_dst_.push_back(stage_at(half, x.k));
        batch_src_.push_back(x.host);
        batch_len_.push_back(x.bytes);
    };
    for (Staged& x : ram_[(size_t) q]) {
        if (!x.host) continue;
        if (x.ready) {
            x.ready = false;
        } else if (x.batch) {
            queue(b, x);
        } else {
            uint8_t* to = stage_at(b, x.k);
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
        }
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    if (direct) {   // one hop: the second card's memory into the staging, on the main card's copy stream
        for (const Staged& x : ram_[(size_t) q]) {
            if (x.host) continue;
            batch_dst_.push_back(stage_at(b, x.k));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToDevice, copy_);
    } else if (card >= 0) {
        cudaStreamWaitEvent(copy_, bounce_.out[(size_t) card * 2 + b], 0);
        for (const Staged& x : ram_[(size_t) q]) {
            if (x.host) continue;
            batch_dst_.push_back(stage_at(b, x.k));
            batch_src_.push_back(bounce_slot(b, x.bk));
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
    }
    core::KraterTime::get().copied(copy_);
    cudaEventRecord(copied_[b], copy_);
    cudaStreamQuery(copy_);   // Krater: the Windows driver may hold queued work back until the stream is asked
}

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    if (!(ok && core::memcpy_batch_async(batch_dst_, batch_src_, batch_len_, st))) {
        ok = false;
        for (size_t i = 0; i < batch_dst_.size(); ++i) cudaMemcpyAsync(batch_dst_[i], batch_src_[i], batch_len_[i], kind, st);
    }
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
}

void PromptPath::start(cudaStream_t st, int rows) {
    mix_on_ = mix_open(rows, st);
    if (!mix_on_ && mix_upd_) w_->upd = work_upd_, w_->lat = work_lat_;
    if (mix_on_) {
        first_pending_ = false;
        return;
    }
    if (mix_wrote_) {
        cudaMemcpyAsync((void*) up_ptrs_, up_h_.data(), up_h_.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync((void*) dn_ptrs_, dn_h_.data(), dn_h_.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
        mix_wrote_ = false;
    }
    first_pending_ = !staging_.empty() && m_.geo().n_moe > 0;
    if (!first_pending_) return;
    for (int i = 0; i < ring_n_; ++i) cudaEventRecord(done_[i], st);   // the previous pass has finished reading the buffers
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t own[2] = {0, rows};
    const int32_t* b = own;
#if defined(BASALT_BACKEND_HIP)
    if (plan_rows_ == 0) {
        if (std::getenv("BASALT_KRATER_FORCE"))   // a test: the bounds on an address HIP takes for registered RAM
            if (int32_t* p = static_cast<int32_t*>(gpu::HostAlias::get().provoke(4096))) p[0] = 0, p[1] = rows, b = p;
        const auto& alias = gpu::HostAlias::get();
        const auto a = alias.stats();
        basalt::log::info("basalt mistral5", "ALIAS: stack %p %s the card's addresses of registered RAM (%llu ranges, %.1f GiB, %llx..%llx, "
                          "%llu pieces were in use, %llu copies rerouted, guard %s)", (const void*) b, alias.shares(b, 8) ? "INSIDE" : "outside",
                          (unsigned long long) a.ranges, (double) a.bytes / (1ull << 30), (unsigned long long) a.lo, (unsigned long long) a.hi,
                          (unsigned long long) a.taken, (unsigned long long) a.rerouted, alias.on() ? "on" : "OFF");
    }
#endif
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

// Krater, a test: host memory for the work groups' marks of `p`, told with the crumbs once the card is lost.
static volatile uint32_t* trace_product(const mx::Product& p) {
    const size_t n = (size_t) mx::trace_groups(p);
    uint32_t* t = nullptr;
    if (cudaHostAlloc((void**) &t, n * mx::kTraceWords * 4, cudaHostAllocDefault) != cudaSuccess) return nullptr;
    std::memset(t, 0, n * mx::kTraceWords * 4);
    core::KraterTime::get().more([t, n] {
        const volatile uint32_t* w = t;
        size_t entered = 0, knew = 0, came = 0, first = 0, ended = 0, odd = 0;
        std::map<std::string, int> open, done;
        std::string list, strange;
        for (size_t g = 0, shown = 0; g < n; ++g, w += mx::kTraceWords) {
            if (!w[7]) continue;
            ++entered;   // nothing read yet
            const uint32_t id = w[7];   // HW_ID1: wave 0-4, SIMD 8-9, WGP 10-13, SA 16, SE 18-20
            const std::string at = "SE" + std::to_string((id >> 18) & 7) + ".SA" + std::to_string((id >> 16) & 1) + ".WGP" + std::to_string((id >> 10) & 15);
            knew += w[0] != 0;   // the block plan read
            if ((w[0] && w[0] != 2) || (w[3] && (w[1] != 0 || w[2] != 128 || w[3] != 1064))) {
                if (odd++ < 4) strange += " " + std::to_string(g) + ":plan " + std::to_string(w[0] - 1) + " rows " + std::to_string(w[1]) + ".." + std::to_string(w[2]) + " tile " + std::to_string((int) w[3] - 1000);
            }
            if (w[0] && !w[3]) continue;   // a group past the plan's end
            came += w[3] != 0;    // the bounds read
            first += w[4] != 0;   // the first inputs and weights read
            if (w[6]) {
                ++ended, ++done[at];
                continue;
            }
            ++open[at];
            if (shown++ < 40) list += " " + std::to_string(g) + ":" + (w[0] ? "" : "no plan ") + std::to_string(w[4]) + "/" + std::to_string(w[5]) + "@" + at + ".SIMD" + std::to_string((id >> 8) & 3);
        }
        std::string s = "first slice, of " + std::to_string(n) + " groups: " + std::to_string(entered) + " entered, " + std::to_string(knew) + " read the plan, " + std::to_string(came) + " their bounds, " + std::to_string(first) + " their first inputs, " + std::to_string(ended) + " ended; " + std::to_string(odd) + " read strange values" + strange + "; units with open groups:";
        for (const auto& [k, v] : open) s += " " + k + "=" + std::to_string(v);
        s += "; units that ended groups:";
        for (const auto& [k, v] : done) s += " " + k + "=" + std::to_string(v);
        return s + "; open (group:steps first/last wave):" + list;
    });
    return t;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    auto& crumb = core::KraterTime::get();
    plan_rows(rows, st);
    crumb.step("  block plan", st);
    mx::quantize_tokens(x, rows, m.K, m.K, act_, st);
    crumb.step("  quantize", st);
    mx::Product p = one(m, act_, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    static const bool slices = std::getenv("BASALT_KRATER_SLICES") != nullptr;
    if (static bool first = true; first && slices && crumb.crumbs_on()) {   // a test: the first product after a load, 128 rows a launch
        first = false;
        for (int r = 0, i = 0; r < rows; r += 128, ++i) {
            const int32_t b[2] = {r, std::min(r + 128, rows)};
            int32_t *at = eb_.tok + 64 * i, *blk = at + 32;
            cudaMemcpyAsync(at, b, 8, cudaMemcpyHostToDevice, st);
            mx::plan_blocks(at, 1, blk, st);
            crumb.step("  slice plan", st);
            mx::Product s = p;
            s.bounds = at, s.blk_off = blk, s.blocks = mx::max_blocks(b[1] - b[0], 1);
            if (i == 0 && std::getenv("BASALT_KRATER_TRACE")) s.trace = trace_product(s);
            mx::run(s, st);
            crumb.step("  slice", st);
        }
        return;
    }
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    plan_rows(rows, st);
    mx::quantize_tokens(x, rows, up.K, up.K, act_, st);
    mx::Product u = one(up, act_, rows);
    u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
    u.relu2_rows = rows;
    u.relu2_cap = m_.geo().clamp;
    mx::run(u, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, act_, (int64_t) rows * K, st);
    if (bk::bf16_mx_product(w, n_out, K, act_, nullptr, rows, y, ld_y, st)) return;
    gemm_xb(w, n_out, K, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= act_ [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, bool accumulate,
                         cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          act_, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    // A kernel's first load can wait for the copy stream. Submit the dense blocks first, then
    // stage the first layer alongside their execution and the router's products.
    if (first_pending_) {
        for (int q = 0; q < std::min(ring_n_, (int) parts_.size()); ++q) issue(q);
        first_pending_ = false;
    }
    bk::f32_to_bf16_bulk(x, act_, n, st);
    uint16_t* const act_lo = (uint16_t*) eb_.xq_h;   // free until this layer's experts
    if (bk::bf16_mx_product(lat_down, g.n_latent, E, act_, nullptr, rows, lat, g.n_latent, st)) {
        cudaMemcpyAsync(act_lo, act_, (size_t) n * 2, cudaMemcpyDeviceToDevice, st);
        bf16_lo(x, act_lo, n, st);
        bk::bf16_mx_product(router, g.n_expert, E, act_, act_lo, rows, rlog, g.n_expert, st);
    } else {
        gemm_xb(lat_down, g.n_latent, E, rows, lat, g.n_latent, false, st);
        gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, false, st);
        bf16_lo(x, act_, n, st);
        gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, true, st);
    }
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
    if (auto& z = core::KraterTime::get(); z.crumbs_on()) bk::note_outside(ids, (int64_t) rows * ra.k, g.n_expert, z.outside(), st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st) {
    expert_sort(g, b, ids, rows, st);
    expert_range(g, b, up_blobs, dn_blobs, xq_lat, lat_rows, max_pairs, out, 0, g.n_expert, st);
}

void expert_sort(const Geometry& g, const ExpertBufs& b, const int32_t* ids, int rows, cudaStream_t st) {
    bk::moe_sort(ids, rows, g.n_used, g.n_expert, b.sort_scr, b.bounds, b.tok, b.dst, b.exp, st);
}

void expert_range(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs, const unsigned long long* dn_blobs,
                  const void* xq_lat, int64_t lat_rows, int64_t max_pairs, float* out, int e0, int e1, cudaStream_t st) {
    const int NE = e1 - e0, LT = g.n_latent, F = g.n_ff_exp;
    mx::plan_blocks_w4(b.bounds + e0, NE, b.blk, st);   // the pairs' numbers stay the layer's, the blocks count from this run's
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs + e0;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds + e0;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks_w4(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.w_by_cols = b.down_by_cols;
    dn.blobs = dn_blobs + e0;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    if (mix_on_) return experts_mixed(l, lat, ids, rows, out, st);
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent;
    mx::quantize_tokens(lat, rows, LT, LT, act_, st);
    const auto* up = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
    const auto* dn = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE);
    const int64_t pairs = (int64_t) rows * g.n_used;
    expert_sort(g, eb_, ids, rows, st);
    carry(seen_ + (size_t) l * seen_stride(), eb_.bounds, (size_t) (NE + 1) * 4, st);   // not behind the layer's copies
    seen_rows_ = rows;
    if (static const char* log = std::getenv("BASALT_KRATER_PAIRS"); log) {   // measuring: the choices and the places, per chunk and layer
        std::vector<int32_t> h((size_t) pairs + 3 + (size_t) NE);
        h[0] = l, h[1] = rows, h[2] = NE;
        for (int e = 0; e < NE; ++e) h[3 + (size_t) e] = m_.tier()->locate(l, e).dev != nullptr;
        cudaMemcpyAsync(h.data() + 3 + NE, ids, (size_t) pairs * 4, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        if (FILE* f = std::fopen(log, "ab")) std::fwrite(h.data(), 4, h.size(), f), std::fclose(f);
    }
    for (int q = part_of_[(size_t) l]; q < part_of_[(size_t) l + 1]; ++q) {
        const int b = q % ring_n_;
        if (!staging_.empty()) cudaStreamWaitEvent(st, copied_[b], 0);
        expert_range(g, eb_, up, dn, act_, rows, pairs, out, parts_[(size_t) q].e0, parts_[(size_t) q].e1, st);
        if (staging_.empty() || hold_) continue;   // only the last chunk releases the layer's staging
        cudaEventRecord(done_[b], st);
        cudaStreamQuery(st);
        if (q + ring_n_ < (int) parts_.size()) issue(q + ring_n_);
    }
}

}  // namespace basalt::models::mistral5
