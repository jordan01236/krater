// src/core/mxfp4_rows_to_cols.cpp - the host half of mxfp4_col.hpp. The loader (core) calls it, and `kernels` links core, not the
// other way round: in the kernels library it left basalt-device without the symbol on Linux.
#include "basalt/kernels/mxfp4_col.hpp"

#include <cstddef>

namespace basalt::kernels {

void mxfp4_rows_to_cols(const uint8_t* src, int rows, int cols, uint8_t* dst) {
    const size_t row = (size_t) (cols / 32) * 17;
    for (int s = 0; s < rows / kColStripe; ++s, src += kColStripe * row)
        for (int b = 0; b < cols / 32; ++b, dst += kColCell)
            for (int j = 0; j < 64; ++j) {
                const uint8_t *lo = src + (size_t) j * row + (size_t) b * 17, *hi = lo + 64 * row;
                dst[j] = lo[0], dst[64 + j] = hi[0];
                uint8_t* o = dst + 128 + j;
                for (int c = 0; c < 16; ++c, o += 64) {
                    o[0] = (uint8_t) ((lo[1 + c] & 15) | hi[1 + c] << 4);
                    o[1024] = (uint8_t) (lo[1 + c] >> 4 | (hi[1 + c] & 0xf0));
                }
            }
}

}  // namespace basalt::kernels
