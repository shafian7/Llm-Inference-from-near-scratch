// Metal kernels for one decode step (one new token) of Qwen2.
//
// Compiled at runtime from this source (MTLDevice newLibraryWithSource), so only the
// Command Line Tools are needed, not Xcode. engine/gpu.py builds the list of dispatches.
//
// Vocabulary: a *thread* runs the kernel once; 32 threads form a *simdgroup* that executes
// in lockstep and can reduce across its lanes in one instruction (simd_sum); up to 1024
// threads form a *threadgroup* that shares fast threadgroup memory and can barrier.

#include <metal_stdlib>
using namespace metal;

// Written by the CPU before each step; every kernel that needs it reads the same buffer,
// so the recorded list of dispatches never changes from one token to the next.
struct Step {
    uint token;  // id being fed in
    uint pos;    // its absolute position (= tokens already in the KV cache)
};

// ---------------------------------------------------------------- matrix x vector
//
// y[r] = sum_c W[r, c] * x[c]   (+ bias[r])   (+ y[r], to add into the residual stream)
//
// One simdgroup per output row: its 32 lanes stride across the row, then simd_sum adds
// their partial sums. 8 simdgroups (256 threads) per threadgroup = 8 rows per threadgroup.
// Decode is memory-bound: each weight byte is read exactly once per token, so the point
// of the INT8/INT4 variants is fewer bytes, not fewer flops.

constant uint ROWS_PER_TG = 8;
constant uint FLAG_BIAS = 1;
constant uint FLAG_ACCUMULATE = 2;

struct MatvecArgs {
    uint rows;
    uint cols;
    uint flags;
};

inline void store_row(float acc, uint row, device const float* bias, device float* y,
                      constant MatvecArgs& a) {
    if (a.flags & FLAG_BIAS) acc += bias[row];
    if (a.flags & FLAG_ACCUMULATE) acc += y[row];
    y[row] = acc;
}

kernel void matvec_f32(device const float* W     [[buffer(0)]],
                       device const float* x     [[buffer(1)]],
                       device float* y           [[buffer(2)]],
                       device const float* bias  [[buffer(3)]],
                       constant MatvecArgs& a    [[buffer(4)]],
                       uint tg   [[threadgroup_position_in_grid]],
                       uint sg   [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint row = tg * ROWS_PER_TG + sg;
    if (row >= a.rows) return;  // uniform across the simdgroup
    device const float4* w4 = (device const float4*)(W + (ulong)row * a.cols);
    device const float4* x4 = (device const float4*)x;
    float acc = 0.0f;
    for (uint i = lane; i < a.cols / 4; i += 32) acc += dot(w4[i], x4[i]);
    acc = simd_sum(acc);
    if (lane == 0) store_row(acc, row, bias, y, a);
}

// Rows per simdgroup. With NR > 1 every value of x a lane loads is reused NR times, but
// there are NR times fewer threadgroups in flight. Measured on M4 (ms per decode step):
//   INT8  NR=1 5.85   2 6.12   4 6.76   8 8.81    -> 1: plenty of memory requests in flight
//   INT4  NR=1 5.28   2 4.48   4 4.72   8 5.37    -> 2: unpacking is ALU work; sharing x helps
constant uint NR8 = 1;
constant uint NR4 = 2;

// INT8: q [rows, cols] int8, one float scale per row. The scale is per OUTPUT row, so
// it factors out of the dot product and is applied once at the end.
kernel void matvec_q8(device const char* Q       [[buffer(0)]],
                      device const float* scale  [[buffer(1)]],
                      device const float* x      [[buffer(2)]],
                      device float* y            [[buffer(3)]],
                      device const float* bias   [[buffer(4)]],
                      constant MatvecArgs& a     [[buffer(5)]],
                      uint tg   [[threadgroup_position_in_grid]],
                      uint sg   [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint row0 = (tg * ROWS_PER_TG + sg) * NR8;
    if (row0 >= a.rows) return;
    uint nr = min(NR8, a.rows - row0);
    device const float4* x4 = (device const float4*)x;
    float acc[NR8];
    for (uint r = 0; r < NR8; r++) acc[r] = 0.0f;
    for (uint i = lane; i < a.cols / 4; i += 32) {
        float4 xv = x4[i];
        for (uint r = 0; r < nr; r++)
            acc[r] += dot(float4(((device const char4*)(Q + (ulong)(row0 + r) * a.cols))[i]), xv);
    }
    for (uint r = 0; r < nr; r++) {
        float v = simd_sum(acc[r]) * scale[row0 + r];
        if (lane == 0) store_row(v, row0 + r, bias, y, a);
    }
}

// INT4, groups of 32, Q4_0 layout: packed [rows, cols/32, 16] bytes, byte k of a group
// holds element k (low nibble) and element k+16 (high nibble); half scale per group.
// Each lane takes half a group (8 bytes = elements k..k+7 and k+16..k+23).
//
// Sign extension without per-value work: XOR the byte with 0x88 flips the top bit of
// both nibbles, turning each two's-complement q in [-8, 7] into m = q + 8 in [0, 15].
// Then sum q*x = sum m*x - 8 * sum x, and sum x is shared by every row.
kernel void matvec_q4(device const uchar* P      [[buffer(0)]],
                      device const half* scale   [[buffer(1)]],
                      device const float* x      [[buffer(2)]],
                      device float* y            [[buffer(3)]],
                      device const float* bias   [[buffer(4)]],
                      constant MatvecArgs& a     [[buffer(5)]],
                      uint tg   [[threadgroup_position_in_grid]],
                      uint sg   [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint row0 = (tg * ROWS_PER_TG + sg) * NR4;
    if (row0 >= a.rows) return;
    uint nr = min(NR4, a.rows - row0);
    uint G = a.cols / 32;
    float acc[NR4];
    for (uint r = 0; r < NR4; r++) acc[r] = 0.0f;
    for (uint u = lane; u < 2 * G; u += 32) {
        uint g = u >> 1, h = u & 1;
        device const float4* xl = (device const float4*)(x + g * 32 + h * 8);       // elements k..k+7
        device const float4* xh = (device const float4*)(x + g * 32 + 16 + h * 8);  // elements k+16..k+23
        float4 xl0 = xl[0], xl1 = xl[1], xh0 = xh[0], xh1 = xh[1];
        float xsum = dot(xl0 + xl1 + xh0 + xh1, float4(1.0f));
        for (uint r = 0; r < nr; r++) {
            ulong at = (ulong)(row0 + r) * G + g;
            device const uchar4* b = (device const uchar4*)(P + at * 16 + h * 8);
            uchar4 b0 = b[0] ^ uchar4(0x88), b1 = b[1] ^ uchar4(0x88);
            float d = dot(float4(b0 & uchar4(15)), xl0) + dot(float4(b1 & uchar4(15)), xl1)
                    + dot(float4(b0 >> uchar4(4)), xh0) + dot(float4(b1 >> uchar4(4)), xh1);
            acc[r] += float(scale[at]) * (d - 8.0f * xsum);
        }
    }
    for (uint r = 0; r < nr; r++) {
        float v = simd_sum(acc[r]);
        if (lane == 0) store_row(v, row0 + r, bias, y, a);
    }
}

// ---------------------------------------------------------------- embedding lookup
// out[c] = W[token, c], dequantized. One thread per column.

struct EmbedArgs { uint cols; };

kernel void embed_f32(device const float* W [[buffer(0)]], device float* out [[buffer(1)]],
                      device const Step& st [[buffer(2)]], constant EmbedArgs& a [[buffer(3)]],
                      uint c [[thread_position_in_grid]]) {
    if (c < a.cols) out[c] = W[(ulong)st.token * a.cols + c];
}

kernel void embed_q8(device const char* Q [[buffer(0)]], device const float* scale [[buffer(1)]],
                     device float* out [[buffer(2)]], device const Step& st [[buffer(3)]],
                     constant EmbedArgs& a [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    if (c < a.cols) out[c] = float(Q[(ulong)st.token * a.cols + c]) * scale[st.token];
}

kernel void embed_q4(device const uchar* P [[buffer(0)]], device const half* scale [[buffer(1)]],
                     device float* out [[buffer(2)]], device const Step& st [[buffer(3)]],
                     constant EmbedArgs& a [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    if (c >= a.cols) return;
    uint G = a.cols / 32, g = c / 32, k = c % 32;
    uchar b = P[((ulong)st.token * G + g) * 16 + (k % 16)];
    int v = k < 16 ? (b & 15) : (b >> 4);
    out[c] = float((v ^ 8) - 8) * float(scale[(ulong)st.token * G + g]);
}

// ---------------------------------------------------------------- RMSNorm
// out = x / sqrt(mean(x^2) + eps) * w. One threadgroup of 256 threads.

struct NormArgs { uint n; float eps; };

kernel void rmsnorm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                    device float* out [[buffer(2)]], constant NormArgs& a [[buffer(3)]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    float ss = 0.0f;
    for (uint i = tid; i < a.n; i += 256) ss += x[i] * x[i];
    ss = simd_sum(ss);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8; i++) total += partial[i];
    float rms = sqrt(total / float(a.n) + a.eps);
    for (uint i = tid; i < a.n; i += 256) out[i] = (x[i] / rms) * w[i];
}

// ---------------------------------------------------------------- RoPE + KV cache write
// Rotate q (all query heads) and k (all KV heads) by the angles for position pos, then
// store the rotated k and the v of this token in the cache at [layer, kv_head, pos].
// Rotate-half convention: dimension j pairs with j + 32. cos/sin come from a table the CPU
// fills in float64-then-float32, exactly like the NumPy path (pos * freq in float32 would
// lose ~1e-4 rad at position 4000).
// One thread per (head, pair): grid = (n_q + n_kv) * 32.

struct RopeArgs { uint layer; uint max_len; uint n_q; uint n_kv; };

kernel void rope_cache(device float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                       device const float* v [[buffer(2)]],
                       device const float* cos_t [[buffer(3)]], device const float* sin_t [[buffer(4)]],
                       device float* cache_k [[buffer(5)]], device float* cache_v [[buffer(6)]],
                       device const Step& st [[buffer(7)]], constant RopeArgs& a [[buffer(8)]],
                       uint t [[thread_position_in_grid]]) {
    uint head = t / 32, j = t % 32;
    if (head >= a.n_q + a.n_kv) return;
    float c = cos_t[st.pos * 64 + j], s = sin_t[st.pos * 64 + j];
    if (head < a.n_q) {
        device float* h = q + head * 64;
        float x0 = h[j], x1 = h[j + 32];
        h[j] = x0 * c - x1 * s;
        h[j + 32] = x1 * c + x0 * s;
    } else {
        uint kv = head - a.n_q;
        device const float* h = k + kv * 64;
        float x0 = h[j], x1 = h[j + 32];
        ulong at = (((ulong)a.layer * a.n_kv + kv) * a.max_len + st.pos) * 64;
        cache_k[at + j] = x0 * c - x1 * s;
        cache_k[at + j + 32] = x1 * c + x0 * s;
        cache_v[at + j] = v[kv * 64 + j];
        cache_v[at + j + 32] = v[kv * 64 + j + 32];
    }
}

// ---------------------------------------------------------------- attention
// One threadgroup (256 threads) per query head. The new token attends to cached positions
// 0..pos inclusive: no mask needed, since nothing after pos is in the cache yet.
//   1. scores[t] = q . k_t / 8          (threads split the positions)
//   2. softmax: max, exp, sum           (simdgroup + threadgroup reductions)
//   3. out[d] = sum_t p_t v_t[d] / sum  (thread = (dim, quarter of the positions))
// Scores live in threadgroup memory, which caps the context at MAX_CTX.

constant uint MAX_CTX = 4096;

struct AttnArgs { uint layer; uint max_len; uint n_q; uint n_kv; };

kernel void attention(device const float* q [[buffer(0)]],
                      device const float* cache_k [[buffer(1)]], device const float* cache_v [[buffer(2)]],
                      device float* out [[buffer(3)]],
                      device const Step& st [[buffer(4)]], constant AttnArgs& a [[buffer(5)]],
                      uint h [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[MAX_CTX];
    threadgroup float qs[64];
    threadgroup float red[8];
    threadgroup float part[4 * 64];

    uint S = st.pos + 1;
    uint kv = h / (a.n_q / a.n_kv);  // GQA: 7 query heads share each KV head
    ulong base = ((ulong)a.layer * a.n_kv + kv) * a.max_len * 64;
    if (tid < 64) qs[tid] = q[h * 64 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = -INFINITY;
    for (uint t = tid; t < S; t += 256) {
        device const float4* k4 = (device const float4*)(cache_k + base + (ulong)t * 64);
        threadgroup const float4* q4 = (threadgroup const float4*)qs;
        float d = 0.0f;
        for (uint i = 0; i < 16; i++) d += dot(q4[i], k4[i]);
        d *= 0.125f;  // 1 / sqrt(64)
        scores[t] = d;
        m = max(m, d);
    }
    m = simd_max(m);
    if (lane == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = red[0];
    for (uint i = 1; i < 8; i++) m = max(m, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // everyone has read red[] before it's reused

    float sum = 0.0f;
    for (uint t = tid; t < S; t += 256) {
        float e = exp(scores[t] - m);
        scores[t] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (lane == 0) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);  // also makes every scores[t] visible
    float total = 0.0f;
    for (uint i = 0; i < 8; i++) total += red[i];

    uint d = tid % 64, quarter = tid / 64;
    float acc = 0.0f;
    for (uint t = quarter; t < S; t += 4) acc += scores[t] * cache_v[base + (ulong)t * 64 + d];
    part[quarter * 64 + d] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) out[h * 64 + tid] = (part[tid] + part[64 + tid] + part[128 + tid] + part[192 + tid]) / total;
}

// ---------------------------------------------------------------- SwiGLU
// out = silu(gate) * up, silu(x) = x / (1 + exp(-x)).

struct SwigluArgs { uint n; };

kernel void swiglu(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                   device float* out [[buffer(2)]], constant SwigluArgs& a [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    if (i < a.n) out[i] = g[i] / (1.0f + exp(-g[i])) * u[i];
}
