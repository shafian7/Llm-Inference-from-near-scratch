// Float32 kernels for the forward pass, written with NEON.
#pragma once

#include <cstddef>

// y = x * W^T, for x [t, n] and W [rows, n] giving y [t, rows], all row-major.
// Every output is the dot product of one row of x with one row of W.
// Rows of y start y_stride apart, so a caller can compute y in vertical strips.
void matmul(const float* x, std::size_t t, const float* w, std::size_t rows, std::size_t n, float* y,
            std::size_t y_stride);

// matmul handles rows of W in blocks of this many. Strips that start on a multiple of it
// give exactly the same bits as one big call.
constexpr std::size_t kRowBlock = 4;

// y += a * x
void add_scaled(float* y, float a, const float* x, std::size_t n);

// Turns scores into probabilities, in place. n must be at least 1.
void softmax(float* x, std::size_t n);

// out = x / rms(x) * weight
void rms_norm(const float* x, const float* weight, std::size_t n, float eps, float* out);
