// src/models/museglimmer/prompt.cpp - the prompt path of a Muse Glimmer session (prompt.hpp).
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/device_take_local.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/kernels/bf16_mx.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split_blas.hpp"
#include "models/museglimmer/stage_clock.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>

namespace basalt::models::museglimmer {

namespace wg = basalt::kernels::wgemm;
namespace bk = basalt::kernels;
namespace fp4d = basalt::prefill::fp4_dense;

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g, bool drafter, bool has_stq) {
    const size_t C = kChunk, E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd, F = (size_t) g.n_ff;
    const bool use_draft = drafter && g.draft.layers > 0;
    io_ = c.take<int32_t>(2 * C);
    x_ = c.take<float>(C * E);
    const size_t idle_at = (c.at + 255) & ~(size_t) 255;
    tmp_ = c.take<float>(C * E), mlp_ = c.take<float>(C * E);
    strip_ = E * E;
    wb_ = use_draft || g.gg ? c.take<uint16_t>(strip_) : nullptr;   // the drafter's matrices (its fc blocks [E][E] the largest); beside mlp_: attn_prompt_g11's room
    idle_ = (size_t) (c.at - idle_at);
    // Lay out qp_, qg_, att_ contiguously with qp_ first: during attn_qgkv (writes qg_) and attn_output (reads att_)
    // qp_ is dead and holds STQ's single-matrix hi_in[0]; during the MLP all three (qp_ + qg_ + att_) are dead and hold
    // both hi_in[0..1] and hi_down, saving ~130 MiB per card without touching attention/MLP lifetimes.
    const size_t qp_at = (c.at + 255) & ~(size_t) 255;
    qp_ = c.take<float>(C * qd);
    const size_t qp_bytes = c.at - qp_at;
    qg_ = c.take<float>(C * (2 * qd + 2 * kd));
    att_ = c.take<float>(C * qd);
    const size_t attn_pool_bytes = c.at - qp_at;
    // the FP4 inputs; the FP16 ones (mx_) live in tmp_ and the attention's buffers. A split keeps to FP4 and never gets here with both.
    if (!prompt_g11_here() || has_stq) {
        a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, qd))), a4d_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) F));
        gs_ = c.take<float>(C), gsd_ = c.take<float>(C);
    }
    if (has_stq) {
        const int64_t max_e = (int64_t) std::max(E, qd);
        const size_t hi_in_one = C * (size_t) max_e * sizeof(uint16_t);
        const size_t hi_in_all = 2u * hi_in_one;
        const size_t hi_down_off = (hi_in_all + 255) & ~(size_t) 255;
        const size_t hi_down_bytes = C * F * sizeof(uint16_t);
        if (hi_in_one <= qp_bytes && hi_down_off + hi_down_bytes <= attn_pool_bytes) {
            stq_.max_rows = (int) C;
            stq_.max_e = max_e;
            stq_.max_f = (int64_t) F;
            stq_.hi_in = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at) : nullptr;
            stq_.hi_down = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at + hi_down_off) : nullptr;
            stq_.attn_pool_bytes = qp_bytes;
            stq_.mlp_pool_bytes = attn_pool_bytes;
            stq_.inv_in = c.take<float>(2u * C * (size_t) (max_e / 128));
            stq_.inv_down = c.take<float>(C * (F / 128));
            stq_.u_gu = c.take<float>(2u * C * (size_t) StqPromptScratch::kStripRows);
        } else {
            uint8_t* p = c.take<uint8_t>(stq_prompt_scratch_bytes((int) C, max_e, (int64_t) F));
            stq_prompt_scratch_init(stq_, p, (int) C, max_e, (int64_t) F);
        }
    } else {
        stq_ = StqPromptScratch{};
    }
    blas_ws_ = nullptr, zero_ = nullptr, dacc_ = nullptr, dact_ = nullptr, cpos_ = nullptr;
    if (use_draft) {
        blas_ws_ = c.take<uint8_t>(kBlasWorkspace);
        zero_ = c.take<float>(1);
        dacc_ = c.take<float>(C * E), dact_ = c.take<uint16_t>(C * E), cpos_ = c.take<int32_t>(C * 3);
    }
}

uint64_t PromptPath::bytes(const Geometry& g, bool drafter, bool has_stq) {
    PromptPath p;
    Carve c;
    p.layout(c, g, drafter, has_stq);
    return c.at;
}

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    for (cudaEvent_t e : {tap_sent_, tap_used_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err) {
    m_ = &m;
    const bool use_draft = m.has_drafter();
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    if (use_draft) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            err = "cannot open cuBLAS for the prompt path";
            return false;
        }
        blas_ = h;
        int dev = 0;
        cudaGetDevice(&dev);
        if (m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms
            main_bits_ = std::make_unique<MainCardBlas>();
            if (!main_bits_->init(m.device(), err)) return false;
            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;
            const core::OnDevice on(m.device());
            ok = ok && cudaEventCreateWithFlags(&tap_used_, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "cannot create the prompt path's tap events";
                return false;
            }
        }
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);   // the matrices' tensor scales are on the device
    }
    mx_ = prompt_g11_here() && !m.pack().has_stq;
    if (mx_ && m.cut().split()) {
        err = "a split over several cards needs BASALT_KRATER_GLIMMER_READ=0";
        return false;
    }
    if (m.geo().gg && !mx_) {
        err = "a pack of GGUF blocks needs the FP16 prompt path (BASALT_KRATER_GLIMMER_READ)";
        return false;
    }
    if (mx_ && !factors(err)) return false;
    return unpark(err);
}

// Every layer's power of two that brings its inputs near FP16's top: a normed row's values are at most sqrt(E) |w|; the
// SwiGLU's have the release's calibrated largest value (6 * 448 input scales), with room for 32 times that.
bool PromptPath::factors(std::string& err) {
    const Geometry& g = m_->geo();
    std::vector<float> w((size_t) g.n_embd);
    const auto below = [](float top, float most) { return most > 0.f && std::isfinite(most) ? std::exp2(std::floor(std::log2(top / most))) : 1.f; };
    const auto normed = [&](const float* v, float& f) {
        if (cudaMemcpy(w.data(), v, w.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        float most = 0.f;
        for (float x : w) most = std::max(most, std::fabs(x));
        f = below(65504.f, most * std::sqrt((float) g.n_embd));
        return true;
    };
    f_attn_.resize((size_t) g.n_layers), f_ffn_.resize((size_t) g.n_layers), f_down_.resize((size_t) g.n_layers);
    for (int l = 0; l < g.n_layers; ++l) {
        const LayerWeights& lw = m_->layer(l);
        float s = 0.f;
        if (!normed(lw.attn_norm, f_attn_[(size_t) l]) || !normed(lw.ffn_norm, f_ffn_[(size_t) l]) ||
            cudaMemcpy(&s, lw.in_down, 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot read the norms for the prompt path";
            return false;
        }
        f_down_[(size_t) l] = below(65504.f / 32.f, s * 6.f * 448.f);
    }
    if (g.gg && (!normed(m_->output_norm(), f_head_) || (m_->has_drafter() && !normed(m_->drafter().norm, f_draft_)))) {
        cudaGetLastError();
        err = "cannot read the final norms";
        return false;
    }
    return true;
}

void PromptPath::park() {
    if (!base_) return;
    cudaDeviceSynchronize();   // every chunk's stream has finished with them
    cudaFree(base_);
    base_ = nullptr;
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    const bool use_draft = m_->has_drafter();
    const bool has_stq = m_->pack().has_stq;
    Carve c;
    layout(c, m_->geo(), use_draft, has_stq);
    std::vector<void*> got;
    bool ok = true, local = true;   // (the driver may answer with host memory: tried again, then a warning)
    base_ = core::device_take_local(got, c.at, ok, local, nullptr);
    if (!ok) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m_->geo(), use_draft, has_stq);
    if (zero_ && (cudaMemset(zero_, 0, sizeof(float)) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess)) {   // HIP clears later otherwise
        err = "clearing the prompt path's buffers failed";
        return false;
    }
    return true;
}

const int32_t* PromptPath::positions(int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) io_h_[kChunk + i] = (int32_t) (pos0 + i);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    return io_ + kChunk;
}

void PromptPath::picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(n, pos0, st);
    cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);   // `rows` may be pageable and go away after the call
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, n, pos0, pos, caches, st, false);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced,
                       int l1) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    if (g.gg) {
        gg_embed(m.gg_embedding(), io_, rows, g.rms_eps, x_, st);
    } else {
        const Mat& em = m.embedding();
        embed_rows(em.w, em.scale, em.rows, io_, rows, g.n_embd, g.rms_eps, x_, st);
    }
    bk::output_edit(x_, nullptr, m.embd_edit(), rows, g.n_embd, g.rms_eps, st);
    const int32_t* pos = io_ + kChunk;
    forward(0, l1 < 0 ? g.n_layers : l1, rows, pos0, pos, caches, st, paced);
}

// The drafter's products: the release's NVFP4 weights against bf16 rows on the BF16 tensor cores (cuBLAS, FP32
// accumulation) from the matrix's values written out as bf16 for the call (exact), its tensor scale applied to the sums.
void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st) {
    bk::nvfp4p::to_bf16(w.w, w.rows, w.K, wb_, st);
    const uint16_t* wb = wb_;
    if (!main_bits_ && ld == w.rows && bk::bf16_mx_product(wb, w.rows, w.K, (const uint16_t*) act, nullptr, rows, y, ld, st)) {
        bk::scale_values(y, w.scale, (int64_t) rows * ld, st);
        return;
    }
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    if (main_bits_) {   // [split] a later card: the main card's algorithm
        if (!main_bits_->gemm(w.rows, rows, w.K, w.scale, wb, act, zero_, y, ld, blas_ws_, kBlasWorkspace, st))
            throw std::runtime_error("museglimmer prompt: the main card's cuBLAS algorithm does not run on this card");
        return;
    }
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) w.rows, rows, (int) w.K, w.scale, wb, CUDA_R_16BF,
                                          (int) w.K, act, CUDA_R_16BF, (int) w.K, zero_, y, CUDA_R_32F, (int) ld,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    bk::PdlScope pdl(m.pack().has_stq, true);
    // a layer's attention input, its norm on the card of the layer before (model.cpp): the next layer's at a layer's end
    const auto attn_input = [&](int l) {
        if (mx_) prompt_g11_f16(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, f_attn_[(size_t) l], reinterpret_cast<uint16_t*>(tmp_), st);
        else if (m.layer(l).stq_qgkv.blob) stq_rms_norm_f32(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, tmp_, st);
        else fp4d::rms_norm_quantize(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, a4_, gs_, nullptr, st);
    };
    stage_time(nullptr, st);
    if (l0 == 0) attn_input(0);
    constexpr int kSlice = 4;
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        // the prompt path's last layer gives nothing but its keys and values: no logits, no tap after it
        const bool last = mx_ && l + 1 == g.n_layers && kTapLayers[kTaps - 1] < l;
        if (g.gg) {   // y's rows: q, the gate, k, v
            const uint16_t* in = reinterpret_cast<const uint16_t*>(tmp_);
            const float f = f_attn_[(size_t) l];
            if (!last) {
                gg_prompt_product(w.gg_qkv, 0, qd, in, f, rows, qg_, QG, wb_, (int64_t) strip_, st);
                gg_prompt_product(w.gg_qgate, 0, qd, in, f, rows, qg_ + qd, QG, wb_, (int64_t) strip_, st);
            }
            gg_prompt_product(w.gg_qkv, qd, 2 * kd, in, f, rows, qg_ + 2 * qd, QG, wb_, (int64_t) strip_, st);
        } else if (mx_) prompt_g11_rows(w.qgkv.w, w.qgkv.scale, QG, last ? 2 * qd : 0, last ? 2 * kd : QG, E, reinterpret_cast<const uint16_t*>(tmp_),
                                 f_attn_[(size_t) l], rows, qg_, QG, st);
        else if (w.stq_qgkv.blob) stq_prompt_gemm(dense_of(w.stq_qgkv), tmp_, false, qg_, QG, rows, stq_, st);
        else fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
        stage_time("L qgkv", st);
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        stage_time("L prep", st);
        if (last) {
            if (paced) cudaEventRecord(pace_[(l / kSlice) % 2], st);
            break;
        }
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        // (tmp_, mlp_ and wb_, side by side, hold nothing during the FP16 path's attention)
        const bool tiled = mx_ && attn_prompt_g11(a, rows, tmp_, idle_, st);
        if (!tiled) attn_prompt(a, rows, st);
        stage_time(tiled ? s.window > 0 ? "L attn window g11" : "L attn global g11" : s.window > 0 ? "L attn window old" : "L attn global old", st);
        if (mx_) {   // qp_ (the queries) is spent
            prompt_g11_f16(att_, nullptr, 0.f, rows, (int) qd, 1.f, reinterpret_cast<uint16_t*>(qp_), st);
            if (g.gg) gg_prompt_product(w.gg_o, 0, E, reinterpret_cast<const uint16_t*>(qp_), 1.f, rows, tmp_, E, wb_, (int64_t) strip_, st);
            else prompt_g11_product(w.o.w, w.o.scale, E, qd, reinterpret_cast<const uint16_t*>(qp_), 1.f, rows, tmp_, E, st);
        } else if (w.stq_o.blob) {
            stq_prompt_gemm(dense_of(w.stq_o), att_, false, tmp_, E, rows, stq_, st);
        } else {
            fp4d::quantize(att_, rows, qd, qd, a4_, gs_, st);
            fp4d::product(w.o.w, w.o.scale, E, qd, a4_, gs_, rows, tmp_, E, false, st);
        }
        bk::output_edit(tmp_, nullptr, w.edit_attn, rows, E, -1.f, st);
        stage_time("L o", st);
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        if (mx_) {   // qp_, qg_ and att_, one after the other, are spent: the SwiGLU's rows
            uint16_t *in = reinterpret_cast<uint16_t*>(tmp_), *mid = reinterpret_cast<uint16_t*>(qp_);
            const float fi = f_ffn_[(size_t) l], fd = f_down_[(size_t) l];
            prompt_g11_f16(x_, w.ffn_norm, g.rms_eps, rows, E, fi, in, st);
            stage_time("L norms", st);
            if (g.gg) gg_prompt_swiglu(w.gg_gate, w.gg_up, in, fi, rows, mid, fd, wb_, (int64_t) strip_, st);
            else prompt_g11_swiglu(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, in, fi, rows, mid, fd, st);
            stage_time("L gate+up", st);
            if (g.gg) gg_prompt_product(w.gg_down, 0, E, mid, fd, rows, mlp_, E, wb_, (int64_t) strip_, st);
            else prompt_g11_product(w.down.w, w.down.scale, E, F, mid, fd, rows, mlp_, E, st);
            stage_time("L down", st);
        } else if (w.stq_gate.blob && w.stq_up.blob && w.stq_down.blob) {
            stq_prompt_norm_mlp(dense_of(w.stq_gate), dense_of(w.stq_up), dense_of(w.stq_down), x_, w.ffn_norm,
                                g.rms_eps, mlp_, E, rows, stq_, st);
        } else if (!w.stq_gate.blob && !w.stq_up.blob && !w.stq_down.blob) {
            fp4d::rms_norm_quantize_static(x_, w.ffn_norm, g.rms_eps, rows, E, w.in_gate_up, a4_, gs_, st);
            stage_time("L norms", st);
            fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, rows, w.in_down, a4d_, gsd_, st);
            stage_time("L gate+up", st);
            fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, rows, mlp_, E, false, st);
            stage_time("L down", st);
        } else {
            throw std::runtime_error("museglimmer prompt: mixed STQ and NVFP4 within one layer's MLP is not supported");
        }
        bk::output_edit(mlp_, nullptr, w.edit_ffn, rows, E, -1.f, st);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        const bool next_stq = (l + 1 < g.n_layers) && (m.layer(l + 1).stq_qgkv.blob != nullptr);
        if (next_stq) fe.next_w = m.layer(l + 1).attn_norm, fe.xn = tmp_;
        ffn_end(fe, rows, E, st);
        if (l + 1 < g.n_layers && !next_stq) attn_input(l + 1);
        stage_time("L norms", st);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st), stage_time("L tap", st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

}  // namespace basalt::models::museglimmer
