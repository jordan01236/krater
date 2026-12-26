// include/basalt/models/museglimmer/gg_dense.hpp - Krater (gfx12): a Muse Glimmer's dense products with a GGUF's own blocks
// (kernels/gg_dense.cu), for cards the release's NVFP4 weights do not fit.
#pragma once
#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer {

/// A matrix [rows][K] of ggml blocks: `rb` bytes a row, K whole blocks of 256.
struct GgMat {
    const uint8_t* w = nullptr;
    int type = 0;   ///< 12 Q4_K, 13 Q5_K, 18 IQ3_XXS, 21 IQ3_S, 22 IQ2_S
    int64_t rows = 0, K = 0;
    size_t rb = 0;
};
bool gg_type(int type);   ///< the types above
bool gg_here();           ///< this card runs the products
/// out[i] = FP16 of f * bf16[i] (n a multiple of 8), clamped to its range.
void gg_f16(const void* bf16, float f, int64_t n, uint16_t* out, void* stream);
/// Rows `tokens` of the embedding (its table may be page-locked host memory) as fp32, each over its RMS (eps >= 0).
void gg_embed(const GgMat& table, const int32_t* tokens, int rows, float eps, float* x, void* stream);
/// y[c * ld + r] = m[r] . x[c] / f of `cols` FP16 columns x [cols][K]; output rows from `split` on are written `gap` further.
void gg_product(const GgMat& m, const uint16_t* x, float f, int cols, float* y, int64_t ld, void* stream, int64_t split = 0, int64_t gap = 0);
/// h[c][r] = FP16 of out_f * silu(gate[r] . x[c] / f) * (up[r] . x[c] / f).
void gg_swiglu(const GgMat& gate, const GgMat& up, const uint16_t* x, float f, int cols, uint16_t* h, float out_f, void* stream);
/// The same for a prompt chunk: rows r0 .. r0 + rows - 1 of m, unpacked strip by strip into `strip` (strip_values FP16 values).
void gg_prompt_product(const GgMat& m, int64_t r0, int64_t rows, const uint16_t* x, float f, int tokens, float* y, int64_t ld,
                       uint16_t* strip, int64_t strip_values, void* stream);
void gg_prompt_swiglu(const GgMat& gate, const GgMat& up, const uint16_t* x, float f, int tokens, uint16_t* h, float out_f, uint16_t* strip,
                      int64_t strip_values, void* stream);

}  // namespace basalt::models::museglimmer
