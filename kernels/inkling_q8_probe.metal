#include <metal_stdlib>
using namespace metal;

// GGML Q8_0: 2 little-endian bytes of FP16 scale + 32 signed bytes.
// One 32-lane SIMD group per matrix row. No dense weight expansion.
kernel void q8_matvec(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& blocks [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    float acc = 0.0f;
    for (uint b = 0; b < blocks; b++) {
        device const uchar* p = w + (row * blocks + b) * 34;
        ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
        float scale = float(as_type<half>(bits));
        int q = int(as_type<char>(p[2 + lane]));
        acc += scale * float(q) * x[b*32 + lane];
    }
    float total = simd_sum(acc);
    if (lane == 0) y[row] = total;
}
