#pragma once
// include/basalt/gpu/gfx11_wmma.hpp - Krater: whether this device runs the kernels written for gfx11's matrix units.
// gfx12 (RDNA4) runs the same sources through kr_wmma_* (runtime.hpp). BASALT_KRATER_NO12=name,name (or "all") sends the
// named ones back to upstream's path there, for measuring.
#if defined(__HIPCC__) || defined(BASALT_BACKEND_HIP)
#include "basalt/gpu/runtime.hpp"

#include <cstdlib>
#include <string>

namespace basalt::gpu {
inline int kr_gfx_major() {
    static const int major = [] {
        int d = 0;
        hipDeviceProp_t p;
        if (hipGetDevice(&d) != hipSuccess || hipGetDeviceProperties(&p, d) != hipSuccess) return 0;
        const std::string a(p.gcnArchName);
        return a.rfind("gfx11", 0) == 0 ? 11 : a.rfind("gfx12", 0) == 0 ? 12 : 0;
    }();
    return major;
}
inline bool kr_card(const char* name) {
    const int m = kr_gfx_major();
    if (m != 12) return m == 11;
    static const std::string off = [] { const char* e = std::getenv("BASALT_KRATER_NO12"); return "," + std::string(e ? e : "") + ","; }();
    return off.find(",all,") == std::string::npos && off.find("," + std::string(name) + ",") == std::string::npos;
}
}  // namespace basalt::gpu
#endif
