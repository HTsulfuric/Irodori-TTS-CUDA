// SM86. One channel plane is a row-major grid with zero guard columns.
// Rows also have one zero row on both sides. K order is C, dy, dx.
#include <cuda_runtime.h>
#define ENTRY extern "C" __global__ void
// pitch = round_up(width + 1, 4). Adjacent rows share the zero at
// column zero. An extra 128 floats per plane cover the last vector tile.
// Compile with --fmad=false. Only the two convolutions use explicit FFMA.
namespace gate96 {
__device__ __forceinline__ void copy16(float *s, const float *g) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(unsigned(__cvta_generic_to_shared(s))),
        "l"(g)
        : "memory");
}
template <int M, int N, int C> struct Stage {
    alignas(16) float weights[C * 9][M];
    alignas(16) float patch[C * 3][N + 4];
    __device__ __forceinline__ void fetch(const float *x, const float *w, int pitch, int plane,
                                          int offset) {
        constexpr int threads = M * N / 64;
        int t = threadIdx.x;
#pragma unroll
        for (int j = t; j < C * 9 * M / 4; j += threads) {
            int k = j / (M / 4), o = j % (M / 4) * 4;
            copy16(weights[k] + o, w + k * 192 + o % (M / 2) + offset + 96 * (o / (M / 2)));
        }
#pragma unroll
        for (int j = t; j < C * 3 * (N / 4 + 1); j += threads) {
            int r = j / (N / 4 + 1), a = j % (N / 4 + 1) * 4;
            copy16(patch[r] + a, x + (r / 3) * plane + (r % 3) * pitch + a);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
};
__device__ __forceinline__ float4 get4(const float *p) {
    return *reinterpret_cast<const float4 *>(p);
}
__device__ __forceinline__ void outer(float (&acc)[8][8], float4 va, float4 ga, float4 xa,
                                      float4 xb) {
    float w[8] = {va.x, va.y, va.z, va.w, ga.x, ga.y, ga.z, ga.w};
    float x[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
    for (int i = 0; i < 8; i++) {
#pragma unroll
        for (int j = 0; j < 8; j++)
            acc[i][j] = __fmaf_rn(w[i], x[j], acc[i][j]);
    }
}
template <int M, int N, int C, int U>
__device__ __forceinline__ void fused(const float *__restrict__ x, const float *__restrict__ w,
                                      const float *__restrict__ bias, const float *__restrict__ gb,
                                      float *__restrict__ out, int width, int pitch, int plane) {
    static_assert(M % 32 == 0 && 192 % M == 0 && N % 64 == 0 && 96 % C == 0);
    // One warp covers 16 value/gate pairs by 64 consecutive positions.
    // Each lane holds 4 pairs at 8 positions. Shared tiles are double buffered.
    constexpr int steps = 96 / C;
    __shared__ Stage<M, N, C> s[2];
    const int warp = threadIdx.x / 32;
    const int m = warp % (M / 32) * 16 + ((threadIdx.x / 8) % 4) * 4;
    const int n = warp / (M / 32) * 64 + (threadIdx.x % 8) * 4;
    const int oc = blockIdx.y * (M / 2);
    const int start = blockIdx.x * N;
    float acc[8][8] = {};
    s[0].fetch(x + start, w, pitch, plane, oc);
#pragma unroll 1
    for (int block = 0; block < steps; block++) {
        int st = block & 1;
        // Also finishes all previous consumers before the other stage is reused.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (block < steps - 1)
            s[1 - st].fetch(x + start + (block + 1) * C * plane, w + (block + 1) * C * 9 * 192,
                            pitch, plane, oc);
#pragma unroll U
        for (int r = 0; r < C * 3; r++) {
            auto a = s[st].patch[r] + n;
            float4 a0 = get4(a), a1 = get4(a + 4), b0 = get4(a + 32), b1 = get4(a + 36);
#pragma unroll
            for (int dx = 0; dx < 3; dx++) {
                auto row = s[st].weights[r * 3 + dx] + m;
                float4 u = dx == 0   ? a0
                           : dx == 1 ? make_float4(a0.y, a0.z, a0.w, a1.x)
                                     : make_float4(a0.z, a0.w, a1.x, a1.y);
                float4 v = dx == 0   ? b0
                           : dx == 1 ? make_float4(b0.y, b0.z, b0.w, b1.x)
                                     : make_float4(b0.z, b0.w, b1.x, b1.y);
                outer(acc, get4(row), get4(row + M / 2), u, v);
            }
        }
    }
// Only the combined result goes to global memory. The compact output
// excludes all padding so the old 256-lane statistics order is unchanged.
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int p = start + n + (j % 4) + (j / 4) * 32;
        int f = p / pitch, t = p % pitch;
        if (f < 2049 && t < width) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int ch = oc + m + i;
                out[(ch * 2049 + f) * width + t] =
                    (acc[i][j] + bias[ch]) * (1.f / (1.f + expf(-(acc[4 + i][j] + gb[ch]))));
            }
        }
    }
}
} // namespace gate96

// Reorder two OIHW filters once at session setup. Both originals are kept
// for the cuDNN fallback. The two halves are value and gate respectively.
ENTRY sc96_pack(const float *value, const float *gate, float *packed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 192 * 864)
        return;
    int ch = i % 192, k = i / 192;
    packed[i] = (ch < 96 ? value : gate)[(ch % 96) * 864 + k];
}

// The payload and carrier use compact coordinates, as in scmerge.
ENTRY sc96_merge(const float *features, const float *carrier, const float *weight,
                 const float *bias, float *out, int width, unsigned long long payload, int pitch,
                 int plane) {
    int p = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
    if (p >= plane)
        return;
    int f = p / pitch - 1, t = p % pitch - 1;
    float v = 0.f;
    if (unsigned(f) < 2049u && unsigned(t) < unsigned(width)) {
        int i = f * width + t;
        if (c < 32)
            v = features[c * 2049 * width + i];
        else if (c < 64)
            v = carrier[i];
        else if (f < 1024) {
            int j = t % 21;
            int sym = j == 20 ? 0 : 1 + int((payload >> (38 - 2 * j)) & 3ull);
            v = weight[f * 5 + sym] + bias[f];
        }
    }
    out[c * plane + p] = v;
}

// Normalize the compact result into the previous input buffer. Guard
// locations remain zero across all three layers.
ENTRY sc96_apply(const float *x, const float *stats, const float *w, const float *bias, float *dst,
                 int width, int pitch, int plane) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
    if (i >= 2049 * width)
        return;
    int f = i / width, t = i % width;
    float v = x[c * 2049 * width + i];
    dst[c * plane + (f + 1) * pitch + t + 1] =
        (v - stats[2 * c]) * stats[2 * c + 1] * w[c] + bias[c];
}

ENTRY __launch_bounds__(128, 3)
    sc96_gate(const float *x, const float *weights, const float *b, const float *gb, float *out,
              int width, int pitch, int plane) {
    gate96::fused<64, 128, 2, 1>(x, weights, b, gb, out, width, pitch, plane);
}
