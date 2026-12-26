#pragma once
// include/basalt/gpu/main_stream.hpp - Krater: the priority of the stream a model decodes on.
#include "basalt/gpu/runtime.hpp"

#include <cstdlib>

namespace basalt::gpu {
/// `otherwise`, or the greatest with BASALT_KRATER_MAIN_PRIO=1 (HIP keeps the queues of high priority apart from the others).
inline int main_stream_priority(int otherwise) {
#if defined(BASALT_BACKEND_HIP)
    static const bool on = [] { const char* e = std::getenv("BASALT_KRATER_MAIN_PRIO"); return e && e[0] == '1'; }();
    int least = 0, greatest = 0;
    if (on && cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess) return greatest;
#endif
    return otherwise;
}
}  // namespace basalt::gpu
