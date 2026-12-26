// src/models/mistral5/session_forward.cpp - a Mistral 5 session's forward: a call's staging, the window's graph, the
// blocks' launches and the draw.
#include "basalt/core/krater_time.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/small_copy.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/gpu/stream_fork.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/mx_sample.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <string>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

// A call's tokens and positions (pos0..) to the card.
void Session::stage(Work& w, const int32_t* tokens, int rows, int64_t pos0) {
    const int slot = (int) (stage_n_++ % kStage);
    if (stage_read_[slot].marked()) (void) polled(stage_read_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 2 * kRows;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    basalt::core::small_copy({{w.io, io, (size_t) 2 * w.R * 4}}, stream_);
    stage_read_[slot].mark(stream_, false);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// A window of `rows` rows at pos0 (rows <= kRows): its graph by shape, launched once its staging is out. `embeds`
// (device rows) stand in for the tokens' embeddings, launched direct.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err) {
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err) || !ex->launch_peers(rows, err)) return false;
    stage(w_, tokens, rows, pos0);
    const int64_t keys = keys_of(pos0 + rows - 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    bool ok = true;
    try {
        const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
        if (embeds) {
            replicate_streams(embeds, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true);
        } else {
            const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
            auto it = graphs_.find(key);
            if (it != graphs_.end()) {
                ok = it->second.launch(stream_, err);
            } else if (core::KraterTime::get().window() || direct_.insert(key).second || nocapture_.count(key) != 0) {   // a shape's first window runs direct, as does one whose graph found no device memory
                core::KraterTime::get().event(nullptr, stream_);
                embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                body(w_, rows, head, keys, true);
                core::KraterTime::get().event("F head", stream_);
            } else {
                core::CapturedGraph gr;
                ok = gr.begin(stream_, err);
                if (ok) {
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true);
                    ok = gr.end(stream_, err) && gr.launch(stream_, err);
                }
                if (ok) {
                    graphs_.emplace(key, std::move(gr));
                } else if (gr.status() == cudaErrorMemoryAllocation) {   // the graph found no device memory and nothing ran: run the window direct
                    (void) cudaGetLastError();
                    err.clear();
                    graphs_.clear();
                    nocapture_.insert(key);
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true);
                    ok = true;
                }
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    ex->end_window(rows, stream_, head == 0);   // with head rows the pick follows: decode_window sends both off, then issues the copies
    if (head == 0) ex->issue_copies();
    win_pos_ = pos0;
    win_rows_ = rows;
    win_row0_ = 0;
    head_rows_ = head;
    late_ = head > 0 && head_late(true);
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return ok && check(err) && !ex->failed(err);
}

// Krater: a prompt chunk's stages on the clock (BASALT_KRATER_TIME)
#define STAGE(name) do { if (prompt_rows(rows)) basalt::core::KraterTime::get().mark(name, stream_); \
                        else basalt::core::KraterTime::get().event(name, stream_); } while (0)
#define FINE_STAGE(name) do { if (basalt::core::KraterTime::get().fine()) { STAGE(name); STAGE("~ empty"); } } while (0)
#define STAGE_SIDE(name) basalt::core::KraterTime::get().event(name, stream_, 1)

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantize) {
    if (prompt_rows(rows)) {   // a prompt chunk: the tensor cores
        prompt_->mx8(m, x, rows, y, stream_);
        return;
    }
    if (quantize) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
    bk::native_mxfp8_mmvq(m.w, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
}

void Session::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y) {
    if (prompt_rows(rows)) {
        prompt_->bf16(w, n_out, K, x, rows, y, ld_y, stream_);
        return;
    }
    bk::bf16_gemv_fp32_mmvf_multi(x, K, w, y, ld_y, K, n_out, rows, stream_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. A window leaves the kept state as it is and records its
// rows; a prompt slice's rows are kept as they go. A batch window's products run over every row, the recurrence over each
// segment's rows on its session's state and records.
float* Session::gdp_ab(const Work& w, const BlockWeights& b, bool window, int64_t& ld) const {
    const GdpShape& s = g_.gdp;
    const int64_t abw = (int64_t) s.heads * (1 + s.n);
    ld = window ? abw : abw + (int64_t) s.heads * s.rec_n();   // a prompt slice's rows keep their inner products after the decays
    return window && segs_.empty() ? rec_ab_ + (size_t) b.state * kRows * abw : w.ab;
}

// Measuring (BASALT_KRATER_SUMS): the first number of a layer's own stages that is not finite.
static void look_in(const char* what, int state, const float* v, int64_t n, cudaStream_t st) {
    static const bool on = std::getenv("BASALT_KRATER_SUMS") != nullptr;
    auto& z = basalt::core::KraterTime::get();
    if (on && z.crumbs_on()) bk::note_nan(v, n, z.nan_word(), z.nan_place("state " + std::to_string(state) + " " + what), st);
}

void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window, bool xq, bool ab_done) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    STAGE("other");
    mx8(w, b.gdp.in, w.xa, rows, w.proj, !xq);
    STAGE("gdp in");
    const bool batch = !segs_.empty();
    int64_t lab = 0;
    float* ab = gdp_ab(w, b, window, lab);
    if (!ab_done) bf16(b.gdp.ab.w, abw, E, w.xa, rows, ab, lab);
    STAGE("gdp down");
    float* st = gs_ + (size_t) b.state * sf;
    float* cst = gconv_ + (size_t) b.state * (s.conv - 1) * cc;
    look_in("gdp proj", b.state, w.proj, (int64_t) rows * P, stream_);
    look_in("gdp ab", b.state, ab, (int64_t) rows * lab, stream_);
    look_in("gdp kept state", b.state, st, (int64_t) sf, stream_);
    look_in("gdp kept conv", b.state, cst, (s.conv - 1) * cc, stream_);
    if (window) {
        if (batch) {   // every segment in one launch each, on its own session's history, records and states
            const GdpOff off{(int64_t) b.state * (s.conv - 1) * cc, (int64_t) b.state * kRows * cc, (int64_t) b.state * kRows * abw,
                             (int64_t) b.state * (int64_t) sf};
            const int nseg = (int) segs_.size();
            gdp_conv_prep_segs(w.proj, P, b.gdp.conv, rows, s, w.ab, abw, b.gdp.a_log, b.gdp.dt_bias, m_.batch().gseg, nseg, off,
                               stream_);
            gdp_scan_segs(abw, s, w.go, m_.batch().gseg, nseg, off, stream_);
        } else {
            float* in = rec_in_ + (size_t) b.state * kRows * cc;
            float* conv = rec_conv_ + (size_t) b.state * kRows * cc;
            // the records keep the inputs and the prepared rows
            gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, conv, in, ab, abw, b.gdp.a_log, b.gdp.dt_bias, stream_);
            look_in("gdp conv", b.state, conv, (int64_t) rows * cc, stream_);
            look_in("gdp ab after prep", b.state, ab, (int64_t) rows * abw, stream_);
            STAGE("gdp prep");
            gdp_scan(conv, ab, abw, st, gs_win_ + (size_t) b.state * sf, rows, s, w.go, stream_);
            look_in("gdp scan", b.state, gs_win_ + (size_t) b.state * sf, (int64_t) sf, stream_);
        }
    } else {
        gdp_conv_prompt(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, ab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
        STAGE("gdp conv");
        gdp_gram(w.proj, P, ab, lab, rows, s, stream_);
        STAGE("gdp gram");
        gdp_scan_prompt(w.proj, P, ab, lab, st, st, rows, s, w.go, stream_);
        STAGE("gdp scan");
    }
    STAGE("gdp step");
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, w.gn, prompt_rows(rows) ? nullptr : w.xq, stream_);
    look_in("gdp gate", b.state, w.gn, (int64_t) rows * b.gdp.out.K, stream_);
    STAGE("gdp gate");
    mx8(w, b.gdp.out, w.gn, rows, w.upd, prompt_rows(rows));
    STAGE("gdp out");
}

const SdsaCache& Session::seg_cache(const Seg& sg, int state) const {
    return state == kMtpState ? sg.s->mtp_cache_ : sg.s->caches_[(size_t) state];
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's query codes and head
// weights into w.qf and w.qw unless `keys_only`. In a batch window (`state` the layer's cache index) each segment's rows go
// to its session's cache; the products run over every row.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only, bool xq, int state, bool kw_done) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    const int H = keys_only ? 0 : g_.idx_heads;
    mx8(w, s.qkv, x, rows, w.proj, !xq);
    STAGE("sdsa qkv");
    if (!kw_done) bf16(s.idx_kw.w, kwr, E, x, rows, w.kw, kwr);
    STAGE("sdsa kw");
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
        mx8(w, s.idx_q, w.xln, rows, w.iq);
    }
    STAGE("sdsa iq");
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    const auto keys_of_rows = [&](const SdsaCache& sc, int r0, int n) {
        kv_store(w.proj + (size_t) r0 * ld + qd, w.proj + (size_t) r0 * ld + qd + g_.head_dim, ld, pos + r0, n, sc, stream_);
        idx_prepare(w.iq + (size_t) r0 * g_.idx_heads * g_.idx_dim, w.kw + (size_t) r0 * kwr, kwr, s.k_norm, s.k_norm_b,
                    g_.idx_eps, pos + r0, n, H, head_scale, sc, w.qf + (size_t) r0 * g_.idx_heads * g_.idx_dim,
                    w.qw + (size_t) r0 * g_.idx_heads, stream_);
    };
    if (segs_.empty() || state == -1) keys_of_rows(c, 0, rows);
    else
        for (const Seg& sg : segs_) keys_of_rows(seg_cache(sg, state), sg.row0, sg.rows);
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`. In a batch window each
// segment's rows read its session's cache (layer `state`) up to its own keys' bound.
void Session::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   int64_t keys, float* out, bool xq, int state, bool kw_done) {
    STAGE("other");
    sdsa_keys(w, s, c, x, rows, pos, false, xq, state, kw_done);
    STAGE("sdsa keys");
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows;
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const bool use_q8 = !prompt_rows(rows);
    const size_t q8_row_bytes = (size_t) g_.n_head * (size_t) (g_.head_dim / 32) * 36;
    const auto attend = [&](const SdsaCache& sc, int row0, int nrows, int64_t kb) {
        const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(kb, 1)));
        for (int r0 = row0; r0 < row0 + nrows; r0 += pass) {   // the scores' scratch holds a pass
            const int n = std::min(pass, row0 + nrows - r0);
            idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, sc, kb, w.scores,
                       kb, stream_);
            STAGE("sdsa search");
            idx_topk(w.scores, kb, pos + r0, n, g_.top_k, kb, w.sel, w.top_scr, stream_);
            STAGE("sdsa top");
            if (use_q8)
                sdsa_attend_q8_1(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc, kb,
                                 w.attn_scr, static_cast<uint8_t*>(w.xq) + (size_t) r0 * q8_row_bytes, stream_);
            else   // a prompt chunk: a block per row, no chunk scratch
                sdsa_attend_rows(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc,
                                 w.att + (size_t) r0 * qd, stream_);
            STAGE("sdsa read");
        }
    };
    if (segs_.empty() || state == -1) {
        attend(c, 0, rows, keys);
    } else {
        // each segment's indexer picks into its rows of w.sel, then one attention over every row, each on its own
        // session's cache (the batch's row table): a row's chunks and merge are what its own window's are
        int64_t most = 1;
        for (const Seg& sg : segs_) {
            const SdsaCache& sc = seg_cache(sg, state);
            idx_scores(w.qf + (size_t) sg.row0 * H * g_.idx_dim, w.qw + (size_t) sg.row0 * H, pos + sg.row0, sg.rows, H, g_.top_k,
                       sc, sg.keys, w.scores, sg.keys, stream_);
            idx_topk(w.scores, sg.keys, pos + sg.row0, sg.rows, g_.top_k, sg.keys, w.sel + (size_t) sg.row0 * g_.top_k, w.top_scr,
                     stream_);
            most = std::max(most, sg.keys);
        }
        const SdsaCache& c0 = seg_cache(segs_[0], state);
        sdsa_attend_q8_1(w.proj, ld, pos, w.sel, rows, g_.n_head, g_.top_k, scale, c0, most, w.attn_scr, w.xq, stream_,
                         m_.batch().row_kv + (size_t) (state == kMtpState ? g_.sdsa_layers() : state) * kBatchCap);
    }
    mx8(w, s.out, w.att, rows, out, !use_q8);
    STAGE("sdsa out");
}

// The routed experts of the rows' inputs `x` (normed) into `out`: the router, the latent projection, the experts on the
// card from the tier's table (and those off it through the doorbell, `ring`), their weighted sum's norm and the projection
// back. moe_start up to the experts' launch (the CPU's begin at once), moe_finish from their merge: the block reads its
// experts' input before its mixer, so the mixer and the shared expert run while the CPU works.
void Session::moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out) {
    moe_start(w, mw, x, rows, ring);
    moe_finish(w, mw, rows, ring, out);
}

void Session::moe_ask(Work& w, const MoeWeights& mw, const float* x, int rows) {
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = g_.n_embd, ra.k = g_.n_used, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    STAGE("other");
    prompt_->route(x, rows, mw.router.w, mw.bias, ra, mw.lat_down.w, w.rlog, w.ids, w.rw, w.lat, stream_);
    prompt_->ask(mw.layer, w.lat, w.ids, rows, stream_);
    STAGE("route");
}

void Session::moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring) {
    const int E = g_.n_embd, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    if (prompt_rows(rows)) {   // a prompt chunk: the products on the tensor cores, every expert on the card or staged
        STAGE("other");
        prompt_->route(x, rows, mw.router.w, mw.bias, ra, mw.lat_down.w, w.rlog, w.ids, w.rw, w.lat, stream_);
        STAGE("route");
        prompt_->experts(mw.layer, w.lat, w.ids, rows, w.ex_rows, stream_);
        STAGE("experts");
    } else {
        const int32_t* ids = moe_route(w, mw, x, rows, ring);
        decode_own(w, mw, rows, ids);
    }
}

// `warm`: the next block's first matrix, pulled into L2 while the merge waits on the host.
void Session::moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out, const Mx8* warm) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    if (!prompt_rows(rows) && ring && m_.experts()->off_card())
        m_.experts()->merge(mw.layer, rows, w.ex_rows, stream_, warm ? warm->w : nullptr,
                            warm ? (size_t) warm->rows * (size_t) (warm->K / 128) * 132 : 0);
    else if (!prompt_rows(rows) && m_.experts()->off_card() && m_.experts()->peer())
        m_.experts()->merge_peer(mw.layer, rows, w.ids, w.ex_rows, stream_);
    FINE_STAGE("f event");
    latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, stream_);
    FINE_STAGE("f latent_combine");
    bf16(mw.lat_up.w, E, LT, w.latn, rows, out, E);
}

// A window's routed experts: the router, the latent projection and what leaves the card (the doorbell), then the card's own
// experts from the tier's table. Those off the card are rung through the doorbell (merged by moe_finish); without `ring` (the
// drafter's: a draft only has to be likely, and the window verifies it) those in RAM add nothing and a second card's still come
// (its doorbell visit costs no CPU pool).
const int32_t* Session::moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, const bk::Bf16Job* beside) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    TierExperts& ex = *m_.experts();
    const bool off = ex.off_card() && ring;
    int32_t* ids = off ? ex.choices(mw.layer) : w.ids;
    const bk::Bf16Job jobs[bk::kBf16Jobs] = {{x, mw.router.w, w.rlog, g_.n_expert, g_.n_expert}, {x, mw.lat_down.w, w.lat, LT, LT},
                                             beside ? *beside : bk::Bf16Job{}};
    if (bk::bf16_jobs_product(jobs, beside ? 3 : 2, E, rows, stream_)) {
        FINE_STAGE("f lat_down");
        bk::router_select(w.rlog, mw.bias, rows, ra, ids, w.rw, stream_);
        FINE_STAGE("f router");
    } else {
        bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, ids, w.rw, stream_);
        FINE_STAGE("f router");
        bf16(mw.lat_down.w, LT, E, x, rows, w.lat, LT);
        FINE_STAGE("f lat_down");
        if (beside) bf16(beside->w, beside->n, E, beside->x, rows, beside->y, beside->ld);
    }
    if (ring) ex.peer_send(mw.layer, rows, w.lat, ids, stream_);   // the second card starts before the card's own experts
    if (off) ex.ring(mw.layer, rows, w.lat, stream_);
    else if (ex.off_card()) {   // the cards' alone: a second card's pairs through the doorbell, the RAM tier's left out
        cudaMemsetAsync(w.ex_rows, 0, (size_t) rows * k * LT * 4, stream_);
        if (ex.peer()) ex.ring_peer(mw.layer, rows, w.lat, ids, stream_);
    }
    return ids;
}

void Session::decode_own(Work& w, const MoeWeights& mw, int rows, const int32_t* ids) {
    const int LT = g_.n_latent, k = g_.n_used;
    TierExperts& ex = *m_.experts();
    bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);   // the card's own: after the doorbell, which the CPU waits on
    FINE_STAGE("f codes");
    bk::moe_plan(ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
    FINE_STAGE("f plan");
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
    bk::native_expert_gateless(L, g_.clamp);
    L.down_by_cols = ex.down_by_cols();
    const int pairs = rows * k;
    bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, g_.n_expert), pairs, w.exq,
                              w.ex_scr, w.ex_rows, stream_);
}

// A window's squared ReLU in place, its q8_1 codes in w.xq for the product after it.
void Session::glu(Work& w, float* h, int64_t n) {
    relu2_q8_1(h, h, w.xq, n, g_.clamp, stream_);
}

// A window's gateless MLP; `xq`: w.xq holds x's codes. The hidden rows' codes go into w.ffh when one launch makes them.
void Session::mlp_window(Work& w, const Mx8& up, const Mx8& down, const float* x, int rows, float* out, bool xq) {
    static const bool fused = std::getenv("BASALT_KRATER_SEPARATE") == nullptr;   // measuring: the three launches
    if (!xq) bk::native_quantize_q8_1(x, w.xq, (int) up.K, rows, stream_);
    if (fused && bk::native_mxfp8_mmvq_relu2_q8(up.w, w.xq, w.ffh, (int) up.K, (int) up.rows, rows, g_.clamp, stream_)) {
        bk::native_mxfp8_mmvq(down.w, w.ffh, out, (int) down.K, (int) down.rows, rows, stream_);
        return;
    }
    mx8(w, up, x, rows, w.ffh, false);
    glu(w, w.ffh, (int64_t) rows * up.rows);
    mx8(w, down, w.ffh, rows, out, false);
}

void Session::shared_expert(Work& w, const MoeWeights& mw, const float* x, int rows, float* out, bool xq) {
    if (prompt_rows(rows)) {
        prompt_->mlp(mw.sh_up, mw.sh_down, x, rows, out, stream_);
        return;
    }
    mlp_window(w, mw.sh_up, mw.sh_down, x, rows, out, xq);
}

// The blocks and the head over `rows` rows (tokens and positions staged, the streams embedded): every row's final normed
// state into the session's tap for a window or w.hn for a prompt, the head over the last `head` rows into the logits. A
// sublayer's write into the streams waits for the next reads, and goes with them in one stream_step; a window's reads
// for a product also leave their q8_1 codes in w.xq.
void Session::body(Work& w, int rows, int head, int64_t keys, bool window, int only_block) {
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + w.R;
    void* xq = prompt_rows(rows) ? nullptr : w.xq;   // a window's, a batch window's too (w.xq holds its rows)
    const bool fork = !prompt_rows(rows);
    if (fork) STAGE("L draft to window");
    struct Write {
        const float *u = nullptr, *u2 = nullptr, *write = nullptr, *retain = nullptr;
    } pend;
    const auto step = [&](StreamRead a, StreamRead b, int n) {
        const StreamRead rd[2] = {a, b};
        stream_step(w.streams, pend.u, pend.u2, pend.write, pend.retain, g_.max_forget, rd, n, eps, rows, E, stream_);
        pend = {};
    };
    const auto& blocks = m_.blocks();
    size_t bi = 0;
    const auto tap = [&] {   // the mixer input of block bi, for a fused MTP block
        if (!g_.mtp_fuse || !m_.mtp()) return;
        int mixer = 0;
        for (size_t i = 0; i < bi; ++i) mixer += blocks[i].b.kind != Kind::Mlp;
        for (int t = 0; t < 2; ++t)
            if (mixer == kFuseTaps[t])
                tap_store(w.xa, eps, rows, E, (uint16_t*) (w.streams + (size_t) w.R * kStreams * E) + (size_t) t * E, 2 * (int64_t) E, stream_);
    };
    auto& kz = basalt::core::KraterTime::get();
    const auto look = [&](const char* what, const float* v, int64_t n) {   // the first prompts: where a number stops being finite
        static const bool windows = std::getenv("BASALT_KRATER_SUMS") != nullptr;   // measuring: the windows' rows too
        if (!(prompt_rows(rows) || windows) || !kz.crumbs_on()) return;
        static const char* kinds[] = {"gdp", "sdsa", "mlp"};
        const Kind k = blocks[bi].b.kind;
        bk::note_nan(v, n, kz.nan_word(), kz.nan_place("block " + std::to_string(bi) + " (" + kinds[k == Kind::Gdp ? 0 : k == Kind::Sdsa ? 1 : 2] + ") " + what), stream_);
    };
    const size_t first = only_block < 0 ? 0 : (size_t) only_block;
    const size_t end = only_block < 0 ? blocks.size() : first + 1;
    for (bi = first; bi < end; ++bi) {
        const BlockWeights& b = blocks[bi];
        if (b.b.kind == Kind::Mlp) {
            step({b.ffn.read, b.ffn_norm, w.xf, xq}, {}, 1);
            STAGE(fork ? "F stream" : "stream");
            if (prompt_rows(rows)) {
                look("input", w.xf, (int64_t) rows * E);
                prompt_->mlp(b.up, b.down, w.xf, rows, w.upd, stream_);
                look("mlp", w.upd, (int64_t) rows * E);
                STAGE("mlp");
            } else {
                look("input", w.xf, (int64_t) rows * E);
                mlp_window(w, b.up, b.down, w.xf, rows, w.upd, xq != nullptr);
                look("mlp", w.upd, (int64_t) rows * E);
                STAGE("F mlp");
            }
            bk::output_edit(w.upd, nullptr, b.edit_ffn, rows, E, -1.f, stream_);
            pend = {w.upd, nullptr, b.ffn.write, b.ffn.retain};
            continue;
        }
        bool small_done = false;   // the mixer's BF16 product went with the router's
        bool behind = false;       // a prompt's experts run behind the mixer and the shared expert
        if (b.moe.layer >= 0) {
            step({b.moe.read, b.moe.norm, w.xr, nullptr}, {b.attn.read, b.attn_norm, w.xa, xq}, 2);
            tap();
            STAGE(fork ? "F stream" : "stream");
            if (fork) {   // the card's own experts beside the mixer
                // The router, the latent projection and what leaves the card go first, on this stream: the mixer's first
                // product fills every SM for a while, and a kernel forked behind it waits for that. The route ends with
                // the doorbell when experts are off the card, otherwise with the latent projection, a
                // kernel that calls pdl_wait before it reads or writes anything; the product's own pdl_wait therefore
                // still covers everything before it
                // the mixer's own small product goes with the router's: its input is ready too
                bk::Bf16Job small;
                if (b.b.kind == Kind::Gdp) {
                    int64_t lab = 0;
                    float* ab = gdp_ab(w, b, window, lab);
                    if (ab != w.ab || !w.shared) small = {w.xa, b.gdp.ab.w, ab, b.gdp.ab.rows, lab};
                } else {
                    small = {w.xa, b.sdsa.idx_kw.w, w.kw, b.sdsa.idx_kw.rows, b.sdsa.idx_kw.rows};
                }
                look("router input", w.xr, (int64_t) rows * E);
                look("mixer input", w.xa, (int64_t) rows * E);
                const int32_t* ids = moe_route(w, b.moe, w.xr, rows, true, small.n ? &small : nullptr);
                look("latent", w.lat, (int64_t) rows * g_.n_latent);
                small_done = small.n != 0;
                STAGE("F route+bell");
                if (!basalt::gpu::stream_forks_pay()) {
                    decode_own(w, b.moe, rows, ids);
                    STAGE("F card experts");
                } else {
                    cudaEventRecord(fork_ev_, stream_);
                    cudaStreamWaitEvent(side_, fork_ev_, 0);
                    std::swap(stream_, side_);
                    const bk::PdlScope pdl(true, true);
                    STAGE_SIDE(nullptr);
                    decode_own(w, b.moe, rows, ids);
                    STAGE_SIDE("F side: experts");
                    std::swap(stream_, side_);
                    cudaEventRecord(join_ev_, side_);
                }
            } else {
                look("router input", w.xr, (int64_t) rows * E);
                behind = only_block < 0 && prompt_->behind();
                if (behind) moe_ask(w, b.moe, w.xr, rows);   // the experts' products wait for the mixer and the shared expert
                else {
                    moe(w, b.moe, w.xr, rows, true, w.routed);   // release the expert rows for the mixer
                    look("experts", w.routed, (int64_t) rows * E);
                    STAGE("merge");
                }
            }
        } else {
            step({b.attn.read, b.attn_norm, w.xa, xq}, {}, 1);
            tap();
        }
        if (b.b.kind == Kind::Gdp) gdp(w, b, rows, window, xq != nullptr, small_done);
        else sdsa(w, b.sdsa, caches_[(size_t) b.state], w.xa, rows, pos, keys, w.upd, xq != nullptr, b.state, small_done);
        look("mixer", w.upd, (int64_t) rows * E);
        bk::output_edit(w.upd, nullptr, b.edit_mix, rows, E, -1.f, stream_);
        pend = {w.upd, nullptr, b.attn.write, b.attn.retain};
        if (b.moe.layer < 0) continue;
        step({b.ffn.read, b.ffn_norm, w.xf, xq}, {}, 1);
        STAGE(fork ? "F stream" : "stream");
        shared_expert(w, b.moe, w.xf, rows, w.upd, xq != nullptr);
        if (!fork) STAGE("shared");
        look("shared expert", w.upd, (int64_t) rows * E);
        if (behind) {
            prompt_->experts(b.moe.layer, w.lat, w.ids, rows, w.ex_rows, stream_);
            STAGE("experts");
            moe_finish(w, b.moe, rows, true, w.routed);
            look("experts", w.routed, (int64_t) rows * E);
            STAGE("merge");
        }
        if (fork) {
            STAGE("F shared expert");
            if (basalt::gpu::stream_forks_pay()) {
                cudaStreamWaitEvent(stream_, join_ev_, 0);
                STAGE("F wait for side");
            }
            const BlockWeights* nb = bi + 1 < blocks.size() ? &blocks[bi + 1] : nullptr;
            const Mx8* warm = !nb ? nullptr : nb->b.kind == Kind::Gdp ? &nb->gdp.in : nb->b.kind == Kind::Mlp ? &nb->up : &nb->sdsa.qkv;
            moe_finish(w, b.moe, rows, true, w.routed, warm);
            STAGE("F merge (CPU)");
            look("expert rows", w.ex_rows, (int64_t) rows * g_.n_used * g_.n_latent);
            look("experts", w.routed, (int64_t) rows * E);
        }
        bk::output_edit(w.upd, w.routed, b.edit_ffn, rows, E, -1.f, stream_);
        pend = {w.upd, w.routed, b.ffn.write, b.ffn.retain};
    }
    if (only_block >= 0) {
        step({}, {}, 0);   // commit the pending residual before another chunk reuses the scratch
        return;
    }
    float* hn = window && segs_.empty() ? tap_ : w.hn;
    step({m_.readout(), m_.output_norm(), hn, nullptr}, {}, 1);
    if (fork) STAGE("K last stream");
    if (!segs_.empty()) {   // a batch window: each segment's taps to its session, every row's logits to the shared rows
        for (const Seg& sg : segs_)
            cudaMemcpyAsync(sg.s->tap_, w.hn + (size_t) sg.row0 * E, (size_t) sg.rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
        if (head > 0) mx8(w, m_.head(), w.hn, rows, m_.batch().logits);
        if (g_.mtp_fuse && m_.mtp()) {
            fuse_rows(w, w.hn, rows, w.hn);
            for (const Seg& sg : segs_)
                cudaMemcpyAsync(sg.s->mtap_, w.hn + (size_t) sg.row0 * E, (size_t) sg.rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
        }
        return;
    }
    if (window && g_.mtp_fuse && m_.mtp()) fuse_rows(w, tap_, rows, mtap_);
    if (head_late(window)) return;
    if (head > 0) mx8(w, m_.head(), hn + (size_t) (rows - head) * E, head, logits_);
    if (fork) STAGE("K head");
}

bool Session::head_late(bool window) const { return window && segs_.empty() && m_.sample_copy() != nullptr; }

bool Session::full_head(bool wait) {
    if (!late_) return true;
    late_ = false;
    mx8(w_, m_.head(), tap_ + (size_t) (win_rows_ - head_rows_) * g_.n_embd, head_rows_, logits_);
    return cudaGetLastError() == cudaSuccess && (!wait || cudaStreamSynchronize(stream_) == cudaSuccess);
}

// The picks are on the host: those of a row whose candidates were too many come again, from the full head.  BASALT_KRATER_TARGET_HEAD=2
// draws every window from both and counts the picks that differ.
bool Session::picked(int rows, const model::DecodeRequest&, int, std::string& err) {
    if (!listed_) return true;
    static const bool both = [] {
        const char* t = std::getenv("BASALT_KRATER_TARGET_HEAD");
        return t && std::atoi(t) == 2;
    }();
    static std::atomic<int64_t> n_rows{0}, n_fell{0}, n_diff{0};
    int fell = 0;
    for (int i = 0; i < rows; ++i) fell += pick_h_[kRows + i] != 0;
    const int64_t before = n_rows.fetch_add(rows);
    n_fell += fell;
    if (fell || both) {
        std::array<int32_t, kRows> was{}, none{};
        std::copy(pick_h_, pick_h_ + rows, was.begin());
        std::copy(pick_h_ + kRows, pick_h_ + kRows + rows, none.begin());
        if (!full_head()) return err = "the head failed", false;
        bk::sample_tokens(logits_, rows, g_.n_vocab, nullptr, 0, drawn_sp_, pick_, stream_);
        if (basalt::core::small_copy({{pick_h_, pick_, (size_t) rows * 4}}, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return err = "the pick failed", false;
        for (int i = 0; i < rows; ++i)
            if (!none[(size_t) i] && was[(size_t) i] != pick_h_[i]) ++n_diff;
    }
    if (before / 5000 != (before + rows) / 5000)
        basalt::log::info("basalt mistral5", "head copy: %lld rows picked, %lld fell back to the full head%s%s", (long long) n_rows.load(),
                          (long long) n_fell.load(), both ? ", checked, wrong: " : "", both ? std::to_string(n_diff.load()).c_str() : "");
    return true;
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) kRows * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) alloc(n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice,
                        st);
    }
    sampling_ = sp;   // without a proposal: a row drawn again (resample_row) follows the reply's distribution alone
    sampling_.drafts = sampling_.q_ids = nullptr, sampling_.q_p = nullptr, sampling_.q_n = sampling_.n_drawn = 0;
    sp.drafts = sp.q_ids = nullptr, sp.q_p = nullptr, sp.q_n = sp.n_drawn = 0;
    const int own = !r.row_tokens ? 0 : r.drawn_drafts ? r.n_tokens - 1 : std::min(r.drawn_rows, r.n_tokens - 1);
    if (t0 == 0 && own > 0 && rows > own && ds_.drawn && ds_.pos == r.pos && ds_.anchor == r.tokens[0] && own <= ds_.n_made &&
        sp.draw_drafts && !sp.greedy && sp.temperature > 0.0f && std::equal(ds_.made, ds_.made + own, r.tokens + 1)) {
        sp.drafts = ds_.io + kMaxDrafts + 1, sp.q_ids = ds_.q_ids, sp.q_p = ds_.q_p;
        sp.q_n = bk::kScreenDrawK, sp.n_drawn = own;
    }
    listed_ = late_ && rows <= bk::kSampleRows && bk::mx_sample_serves(sp, (int) g_.n_vocab, history_len_ > 0);
    if (listed_) {
        drawn_sp_ = sp;
        bk::native_quantize_q8_1(tap_ + (size_t) (win_rows_ - rows) * g_.n_embd, w_.xq, (int) g_.n_embd, rows, st);
        if (!bk::mx_sample(m_.sample_copy(), m_.head().w, w_.xq, (int) g_.n_embd, m_.head().rows, rows, sp, logits_, m_.sample_scratch(),
                           pick_, pick_ + kRows, st)) {
            err = "the pick from the head's copy failed";
            return nullptr;
        }
        basalt::core::KraterTime::get().event("K select", st);
        if (basalt::core::small_copy({{pick_h_, pick_, (size_t) rows * 4}, {pick_h_ + kRows, pick_ + kRows, (size_t) rows * 4}}, st) != cudaSuccess) {
            err = "the pick failed";
            return nullptr;
        }
        return pick_h_;
    }
    if (!full_head()) {
        err = "the head failed";
        return nullptr;
    }
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    basalt::core::KraterTime::get().event("K draw", st);
    if (basalt::core::small_copy({{pick_h_, pick_, (size_t) rows * 4}}, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::mistral5
