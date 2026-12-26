// src/models/deepseek41/ring_reader.hpp - experts only the file holds, read into the prompt path's pinned ring in the order
// a prompt wants them: the ones a layer asked for first, then the ones the next layers will likely ask for, best first.
//
// A key is layer * n_expert + expert. A slot is free, being read, ready, or held while a copy out of it runs. A guess that
// was read and is not asked for gives its slot back when its layer has passed, or earlier when a wanted expert finds no
// free one. Free of CUDA so a CPU test can drive it.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41 {

class RingReader {
public:
    /// Reads the expert `key` into ring slot `slot`; false when the file could not be read. Called by the reader threads.
    using Read = std::function<bool(int key, int slot)>;

    ~RingReader() { stop(); }

    void start(int n_layers, int n_expert, int n_slots, int n_threads, Read read) {
        stop();
        ne_ = n_expert;
        slot_of_.assign((size_t) n_layers * n_expert, -1);
        slots_.assign((size_t) n_slots, {});
        free_.clear();
        for (int s = n_slots - 1; s >= 0; --s) free_.push_back(s);
        want_.clear();
        guess_.clear();
        layer_ = 0;
        stop_ = failed_ = false;
        seq_ = 0;
        guessed_ = used_guesses_ = wanted_ = 0;
        read_ = std::move(read);
        for (int i = 0; i < n_threads && n_slots > 0; ++i) threads_.emplace_back([this] { run(); });
    }
    void stop() {
        {
            std::lock_guard<std::mutex> g(mu_);
            stop_ = true;
        }
        work_.notify_all();
        for (std::thread& t : threads_) t.join();
        threads_.clear();
    }
    bool on() const { return !threads_.empty(); }

    /// `layer` starts: what was read for the layers before it and is not held goes back.
    void enter(int layer) {
        std::lock_guard<std::mutex> g(mu_);
        layer_ = layer;
        guess_.clear();
        for (size_t s = 0; s < slots_.size(); ++s)
            if (slots_[s].state == Ready && slots_[s].key / ne_ < layer) drop((int) s);
        work_.notify_all();
    }
    /// The experts of the current layer that are asked for: read ahead of every guess.
    void want(const std::vector<int>& keys) {
        {
            std::lock_guard<std::mutex> g(mu_);
            for (int k : keys) {
                ++wanted_;
                if (slot_of_[(size_t) k] < 0) want_.push_back(k);
                else ++used_guesses_;
            }
        }
        work_.notify_all();
    }
    /// The next layers' likely experts, best first; replaces the guesses not started yet.
    void guess(std::vector<int> keys) {
        {
            std::lock_guard<std::mutex> g(mu_);
            guess_.assign(keys.begin(), keys.end());
        }
        work_.notify_all();
    }
    /// Takes the ready ones of `keys` out of it, at most `most`, into `got` with their slots, which are held until
    /// `release`. Waits up to `wait_us` for `least` of them (fewer when fewer are left). False when a read failed.
    bool take(std::vector<int>& keys, int least, int most, int wait_us, std::vector<std::pair<int, int>>& got) {
        std::unique_lock<std::mutex> lk(mu_);
        auto ready = [&] {
            int n = 0;
            for (int k : keys) n += is_ready(k);
            return n;
        };
        if (wait_us > 0) {
            const int need = std::min<int>(least, (int) keys.size());
            got_.wait_for(lk, std::chrono::microseconds(wait_us), [&] { return failed_ || ready() >= need; });
        }
        if (failed_) return false;
        if (ready() < std::min<int>(least, (int) keys.size())) return true;
        size_t out = 0;
        for (size_t i = 0; i < keys.size(); ++i) {
            const int k = keys[i];
            if ((int) got.size() < most && is_ready(k)) {
                const int s = slot_of_[(size_t) k];
                slots_[(size_t) s].state = Held;
                got.emplace_back(k, s);
            } else {
                keys[out++] = k;
            }
        }
        keys.resize(out);
        return true;
    }
    void release(const std::vector<int>& slots) {
        {
            std::lock_guard<std::mutex> g(mu_);
            for (int s : slots) drop(s);
        }
        work_.notify_all();
    }
    /// Experts asked for so far, and how many of them a guess had read or was reading.
    void counts(int64_t& wanted, int64_t& guessed_right, int64_t& guesses) {
        std::lock_guard<std::mutex> g(mu_);
        wanted = wanted_;
        guessed_right = used_guesses_;
        guesses = guessed_;
    }

private:
    enum State : uint8_t { Free, Reading, Ready, Held };
    struct Slot {
        int key = -1;
        State state = Free;
        int64_t seq = 0;
    };

    bool is_ready(int k) const {
        const int s = slot_of_[(size_t) k];
        return s >= 0 && slots_[(size_t) s].state == Ready;
    }
    void drop(int s) {
        Slot& sl = slots_[(size_t) s];
        if (sl.key >= 0) slot_of_[(size_t) sl.key] = -1;
        sl.key = -1;
        sl.state = Free;
        free_.push_back(s);
    }
    // a free slot, or the one of the guess that is needed last
    int slot_for_wanted() {
        if (free_.empty()) {
            int worst = -1;
            for (size_t s = 0; s < slots_.size(); ++s) {
                const Slot& a = slots_[s];
                if (a.state != Ready || a.key / ne_ <= layer_) continue;
                if (worst < 0) { worst = (int) s; continue; }
                const Slot& b = slots_[(size_t) worst];
                if (a.key / ne_ > b.key / ne_ || (a.key / ne_ == b.key / ne_ && a.seq > b.seq)) worst = (int) s;
            }
            if (worst < 0) return -1;
            drop(worst);
        }
        const int s = free_.back();
        free_.pop_back();
        return s;
    }
    bool pick(int& key, int& slot) {
        while (!want_.empty()) {
            key = want_.front();
            if (slot_of_[(size_t) key] >= 0) { want_.pop_front(); continue; }
            slot = slot_for_wanted();
            if (slot < 0) return false;
            want_.pop_front();
            return true;
        }
        while (!guess_.empty() && !free_.empty()) {
            key = guess_.front();
            guess_.pop_front();
            if (slot_of_[(size_t) key] >= 0 || key / ne_ <= layer_) continue;
            slot = free_.back();
            free_.pop_back();
            ++guessed_;
            return true;
        }
        return false;
    }
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            int key = -1, slot = -1;
            work_.wait(lk, [&] { return stop_ || pick(key, slot); });
            if (key >= 0 && slot >= 0) {
                slots_[(size_t) slot] = {key, Reading, seq_++};
                slot_of_[(size_t) key] = slot;
            }
            if (stop_) return;
            lk.unlock();
            const bool ok = read_(key, slot);
            lk.lock();
            slots_[(size_t) slot].state = Ready;
            if (!ok) failed_ = true;
            if (key / ne_ < layer_) {
                drop(slot);
                work_.notify_one();
            }
            got_.notify_all();
        }
    }

    int ne_ = 1, layer_ = 0;
    std::vector<int> slot_of_;   // [key] its slot, -1
    std::vector<Slot> slots_;
    std::vector<int> free_;
    std::deque<int> want_, guess_;
    int64_t seq_ = 0, guessed_ = 0, used_guesses_ = 0, wanted_ = 0;
    bool stop_ = true, failed_ = false;
    Read read_;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable work_, got_;
};

}  // namespace basalt::models::deepseek41
