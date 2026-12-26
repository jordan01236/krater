// include/basalt/kernels/output_edit.hpp - removes a few directions from rows a model's blocks write.
//
// An edit of the kind W' = W - B diag(s) B^T W on every matrix that writes into the residual stream (a "directional" or
// low-rank edit) is the same as taking those directions out of what the matrix writes: y' = y - B diag(s) B^T y. Done here, on
// the rows, it needs neither other weights nor another quantization of them.
#pragma once

#include <cstdint>

namespace basalt::kernels {

inline constexpr int kEditRank = 8;   ///< directions a site may have

/// One site's directions on the card: `b` [rank][width] fp32, then `s` [rank] behind them. rank 0: nothing to do.
struct EditSite {
    const float* b = nullptr;
    int rank = 0;
    explicit operator bool() const { return rank > 0; }
};

/// y[r] -= sum_j s[j] (b[j] . y[r]) b[j], every product taken from y as it came; `y2` (may be null) the same way. Rows of
/// `width` fp32 values (a multiple of 256, at most 8192) one after the other. `renorm_eps` >= 0: each row is then divided by
/// sqrt(mean(y^2) + renorm_eps), for rows that were normed before the edit. A block a row: a row's bits do not depend on the
/// rows beside it.
void output_edit(float* y, float* y2, const EditSite& e, int rows, int width, float renorm_eps, void* stream);

}  // namespace basalt::kernels
