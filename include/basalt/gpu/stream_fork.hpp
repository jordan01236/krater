#pragma once
// include/basalt/gpu/stream_fork.hpp - Krater: whether work forked to a second stream runs beside the first.
#include <cstdlib>

namespace basalt::gpu {
/// HIP: off. On Windows two launches never run at once, and a captured graph with forks costs 9 to 23 us a launch instead of about
/// one. On Linux they do, but an RX 9070 XT runs both so much slower that a Mistral 5 Nano window took half as long again
/// (78 against 116 tokens/s); an RX 7900 XT does not care (87 both ways). BASALT_KRATER_FORK=1 forks all the same.
inline bool stream_forks_pay() {
#if defined(BASALT_BACKEND_HIP)
    static const bool on = [] { const char* e = std::getenv("BASALT_KRATER_FORK"); return e != nullptr && e[0] == '1'; }();
    return on;
#else
    return true;
#endif
}
}  // namespace basalt::gpu
