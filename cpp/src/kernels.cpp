#include "kernels.h"

#ifndef __ARM_NEON
#error "The kernels are written for 64-bit ARM (NEON)."
#endif
#include <arm_neon.h>

#include <algorithm>
#include <cmath>

namespace {

// R rows of W times C rows of x at once: R*C dot products sharing their loads.
//
// An M4 performance core can start 4 fused multiply-adds per cycle, each with a latency
// of about 4 cycles, so ~16 must be in flight to keep it busy, and each needs its own
// accumulator. U adds extra accumulators per dot product when R*C alone is too few.
// 4x4x1 uses 16 accumulators and 8 inputs, which fits the 32 vector registers.
template <int R, int C, int U>
inline void dot_block(const float* x, const float* w, std::size_t n, float* y, std::size_t y_stride) {
    float32x4_t acc[R][C][U];
    for (auto& row : acc)
        for (auto& cell : row)
            for (auto& a : cell) a = vdupq_n_f32(0);

    std::size_t i = 0;
    for (; i + 4 * U <= n; i += 4 * U) {
        for (int u = 0; u < U; ++u) {
            const std::size_t at = i + 4 * static_cast<std::size_t>(u);
            float32x4_t xs[C];
            for (int c = 0; c < C; ++c) xs[c] = vld1q_f32(x + static_cast<std::size_t>(c) * n + at);
            for (int r = 0; r < R; ++r) {
                const float32x4_t wr = vld1q_f32(w + static_cast<std::size_t>(r) * n + at);
                for (int c = 0; c < C; ++c) acc[r][c][u] = vfmaq_f32(acc[r][c][u], wr, xs[c]);
            }
        }
    }
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            float32x4_t total = acc[r][c][0];
            for (int u = 1; u < U; ++u) total = vaddq_f32(total, acc[r][c][u]);
            float sum = vaddvq_f32(total);
            for (std::size_t k = i; k < n; ++k)
                sum += w[static_cast<std::size_t>(r) * n + k] * x[static_cast<std::size_t>(c) * n + k];
            y[static_cast<std::size_t>(c) * y_stride + static_cast<std::size_t>(r)] = sum;
        }
    }
}

template <int R>
inline void row_block(const float* x, std::size_t t, const float* w, std::size_t n, float* y, std::size_t y_stride) {
    std::size_t c = 0;
    for (; c + 4 <= t; c += 4) dot_block<R, 4, 1>(x + c * n, w, n, y + c * y_stride, y_stride);
    for (; c < t; ++c) dot_block<R, 1, 4>(x + c * n, w, n, y + c * y_stride, y_stride);
}

}  // namespace

void matmul(const float* x, std::size_t t, const float* w, std::size_t rows, std::size_t n, float* y,
            std::size_t y_stride) {
    // W is the big operand, so it goes in the outer loop: each block of its rows is
    // fetched from memory once and used for every token while still in cache.
    std::size_t r = 0;
    for (; r + kRowBlock <= rows; r += kRowBlock) row_block<kRowBlock>(x, t, w + r * n, n, y + r, y_stride);
    for (; r < rows; ++r) row_block<1>(x, t, w + r * n, n, y + r, y_stride);
}

void add_scaled(float* y, float a, const float* x, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) y[i] += a * x[i];
}

void softmax(float* x, std::size_t n) {
    // Subtracting the maximum cancels out in the ratio but keeps exp() from overflowing.
    const float max = *std::max_element(x, x + n);
    float sum = 0;
    for (std::size_t i = 0; i < n; ++i) sum += x[i] = std::exp(x[i] - max);
    for (std::size_t i = 0; i < n; ++i) x[i] /= sum;
}

void rms_norm(const float* x, const float* weight, std::size_t n, float eps, float* out) {
    float sum_sq;
    matmul(x, 1, x, 1, n, &sum_sq, 1);
    const float scale = 1.0f / std::sqrt(sum_sq / static_cast<float>(n) + eps);
    for (std::size_t i = 0; i < n; ++i) out[i] = x[i] * scale * weight[i];
}
