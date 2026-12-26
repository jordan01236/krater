// include/basalt/core/krater_time.hpp - Krater: where a prompt's time goes, stage by stage (BASALT_KRATER_TIME=1).
// Every mark waits for the stream, so the sum is longer than the run without it. Off: one branch a mark.
#pragma once

#include "basalt/gpu/runtime.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace basalt::core {

/// The card's own lap clock: the 100 MHz ticks since the last lap go to s[1 + 2 id], a count to s[2 + 2 id]; s[0]: the last lap.
/// id < 0: only a start. A kernel of its own, so it also runs in a replayed graph.
void gpu_lap(unsigned long long* s, int id, void* stream);

class KraterTime {
public:
    static KraterTime& get() {
        static KraterTime z;
        return z;
    }
    bool on() const { return on_; }
    /// The time since the last mark goes to `name`.
    void mark(const char* name, cudaStream_t st) {
        if (leave_ != nullptr && name != nullptr) crumb(name, st);
        if (!on_) return;
        cudaStreamSynchronize(st);
        const auto now = std::chrono::steady_clock::now();
        if (name != nullptr) {
            auto& s = sum_[name];
            const double ms = std::chrono::duration<double, std::milli>(now - last_).count();
            s.ms += ms, s.n += 1, s.most = std::max(s.most, ms);
        }
        last_ = now;
    }
    void report(const char* area) {
        if (!on_ || sum_.empty()) return;
        std::vector<std::pair<std::string, S>> v(sum_.begin(), sum_.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
        for (const auto& [k, s] : v) basalt::log::info(area, "TIME %-14s %9.1f ms %6d times, longest %7.2f ms", k.c_str(), s.ms, s.n, s.most);
        sum_.clear();
    }

    /// Crumbs: during the first prompts after a load the card writes each stage's number into host memory as it passes it
    /// (`leave`, basalt::kernels::leave_word). After a driver reset last_crumb() names the stage the card reached.
    using Leave = void (*)(uint32_t*, uint32_t, void*);
    void crumbs(Leave leave) {
        if (word_ == nullptr && cudaHostAlloc((void**) &word_, 256, cudaHostAllocDefault) != cudaSuccess) word_ = nullptr;
        if (word_ != nullptr) word_[0] = word_[1] = word_[2] = word_[3] = 0, names_.clear(), copies_ = 0;
        leave_ = word_ != nullptr ? leave : nullptr;
    }
    bool crumbs_on() const { return leave_ != nullptr; }
    /// A crumb inside a stage, and one on the copy stream (counted apart: the two streams run beside each other).
    void step(const char* name, cudaStream_t st) { if (leave_ != nullptr) crumb(name, st); }
    void copied(cudaStream_t st) { if (leave_ != nullptr) leave_(word_ + 3, ++copies_, st); }
    uint32_t reached() const { return word_ != nullptr ? *(const volatile uint32_t*) word_ : 0; }
    size_t queued() const { return names_.size(); }
    /// The host word for a number out of its range (basalt::kernels::note_outside), 0 while none was seen.
    uint32_t* outside() { return word_ + 1; }
    /// The host word for the first number that is not finite (basalt::kernels::note_nan) and the value that names its place.
    uint32_t* nan_word() { return word_ + 2; }
    uint32_t nan_place(const std::string& name) {
        const auto at = std::find(places_.begin(), places_.end(), name);   // a replayed graph keeps the number it was captured with
        if (at != places_.end()) return (uint32_t) (at - places_.begin()) + 1;
        places_.push_back(name);
        return (uint32_t) places_.size();
    }
    std::string first_nan() const { return word_ != nullptr && word_[2] && word_[2] <= places_.size() ? places_[word_[2] - 1] : ""; }
    void nan_clear() { if (word_ != nullptr) word_[2] = 0; }
    std::string last_crumb() const {
        if (word_ == nullptr || names_.empty()) return "";
        const uint32_t k = *(const volatile uint32_t*) word_;
        const auto name = [&](size_t i) { return i >= 1 && i <= names_.size() ? names_[i - 1] : "-"; };
        std::string s = "stage " + std::to_string(k) + " of " + std::to_string(names_.size()) + " queued was done ('" + name(k) + "'), then '" + name((size_t) k + 1) + "', '" + name((size_t) k + 2) + "'; copy stream: mark " + std::to_string(((const volatile uint32_t*) word_)[3]) + " of " + std::to_string(copies_);
        if (word_[1]) s += "; a number out of range at place " + std::to_string(word_[1] - 1);
        return more_ ? s + "; " + more_() : s;
    }
    /// What a test adds to last_crumb().
    void more(std::function<std::string()> f) { more_ = std::move(f); }

    /// BASALT_KRATER_TIME=2: a decode window's stages from events on the card, without waiting between them. A lane is a stream
    /// (0 the main one, 1 the side one); the time since the lane's last event goes to `name` (null: only a start).
    bool window() const { return window_; }
    void event(const char* name, cudaStream_t st, int lane = 0) {
        if (lap_) return lap(name, st);
        if (!window_) return;
        if (used_ == evs_.size()) {
            evs_.push_back({});
            if (cudaEventCreate(&evs_.back()) != cudaSuccess) return;
        }
        cudaEventRecord(evs_[used_], st);
        marks_.push_back({name, used_++, lane});
    }
    bool fine() const { return fine_ || lap_; }   // BASALT_KRATER_TIME=3: single launches too
    void window_end(const char* area, cudaStream_t st, int every) {
        if (lap_) return laps(area, st, every);
        if (!window_ || marks_.empty()) return;
        cudaStreamSynchronize(st);
        int last[2] = {-1, -1};
        for (const M& m : marks_) {
            float ms = 0.f;
            if (m.name && last[m.lane] >= 0 && cudaEventElapsedTime(&ms, evs_[(size_t) last[m.lane]], evs_[m.ev]) == cudaSuccess) {
                auto& s = sum_[m.name];
                s.ms += ms, s.n += 1, s.most = std::max(s.most, (double) ms);
            }
            last[m.lane] = (int) m.ev;
        }
        marks_.clear(), used_ = 0;
        if (++windows_ % every == 0) report(area);
    }

private:
    void crumb(const char* name, cudaStream_t st) {
        names_.push_back(name);
        leave_(word_, (uint32_t) names_.size(), st);
    }
    std::function<std::string()> more_;
    Leave leave_ = nullptr;
    uint32_t* word_ = nullptr;
    uint32_t copies_ = 0;
    std::vector<const char*> names_;
    std::vector<std::string> places_;
    struct M {
        const char* name;
        size_t ev;
        int lane;
    };
    const bool window_ = std::getenv("BASALT_KRATER_TIME") != nullptr && std::getenv("BASALT_KRATER_TIME")[0] >= '2' && std::getenv("BASALT_KRATER_TIME")[0] <= '3';
    const bool fine_ = window_ && std::getenv("BASALT_KRATER_TIME")[0] == '3';
    const bool lap_ = std::getenv("BASALT_KRATER_TIME") != nullptr && std::getenv("BASALT_KRATER_TIME")[0] == '4';
    std::vector<cudaEvent_t> evs_;
    std::vector<M> marks_;
    size_t used_ = 0;
    int64_t windows_ = 0;
    struct S {
        double ms = 0, most = 0;
        int n = 0;
    };
    /// BASALT_KRATER_TIME=4: the stages on the card's own clock (gpu_lap), in replayed graphs too.
    static constexpr int kLaps = 63;
    void lap(const char* name, cudaStream_t st) {
        if (laps_ == nullptr) {
            if (cudaMalloc(&laps_, (1 + 2 * kLaps) * 8) != cudaSuccess) return;
            cudaMemset(laps_, 0, (1 + 2 * kLaps) * 8); cudaStreamSynchronize(nullptr);
        }
        if (name == nullptr) name = "- gap";   // between the windows' own stages
        int id = 0;
        while (id < (int) lap_names_.size() && lap_names_[(size_t) id] != name) ++id;
        if (id == (int) lap_names_.size()) lap_names_.push_back(name);
        if (id >= kLaps) return;
        gpu_lap(laps_, id, st);
    }
    void laps(const char* area, cudaStream_t st, int every) {
        if (laps_ == nullptr || ++windows_ % every != 0) return;
        std::vector<unsigned long long> v(1 + 2 * kLaps);
        cudaStreamSynchronize(st);
        if (const cudaError_t e = cudaMemcpy(v.data(), laps_, v.size() * 8, cudaMemcpyDeviceToHost); e != cudaSuccess) return basalt::log::warn(area, "TIME: %s", cudaGetErrorString(e));
        cudaMemset(laps_, 0, v.size() * 8); cudaStreamSynchronize(nullptr);   // else HIP runs the memset only before the next copy, over the laps
        for (size_t i = 0; i < lap_names_.size(); ++i)
            if (v[2 + 2 * i])
                basalt::log::info(area, "TIME %-20s %9.3f ms %6llu times", lap_names_[i].c_str(), (double) v[1 + 2 * i] * 1e-5, v[2 + 2 * i]);
    }
    unsigned long long* laps_ = nullptr;
    std::vector<std::string> lap_names_;
    const bool on_ = std::getenv("BASALT_KRATER_TIME") != nullptr;
    std::map<std::string, S> sum_;
    std::chrono::steady_clock::time_point last_;
};

}  // namespace basalt::core
