inline float gx_signed_dot(device const uchar *w, device const float4 *x, device const char4 *table,
                           uint kind, uint lane) {
    uint bytes = kind == 16 ? 66 : kind == 17 ? 74 : kind == 18 ? 98 : 82;
    float acc = 0;
    for (uint b = 0; b < 9; ++b) {
        device const uchar *p = w + b*bytes;
        ApIQ code = ap_iq(p,kind,lane);
        uint lo = code.index / 4, hi = lo + 1;
        if (kind == 18) {
            lo = 14336/4 + p[2+2*lane];
            hi = 14336/4 + p[3+2*lane];
        }
        float4 low = float4(table[lo*16 + (code.signs & 15)]);
        float4 high = float4(table[hi*16 + (code.signs >> 4)]);
        acc += code.scale * (dot(low,x[b*64+2*lane]) + dot(high,x[b*64+2*lane+1]));
    }
    return acc;
}
kernel void gx_signed_gate(device const uchar *weights [[buffer(0)]], device const float4 *x [[buffer(1)]],
                           device float *h [[buffer(2)]], constant AllParams &p [[buffer(3)]],
                           device const char4 *table [[buffer(4)]], device const uint *ids [[buffer(5)]],
                           device const float *scales [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
                           uint3 threads [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.x*(threads.x/32)+sg, e=group.y;
    device const uchar *g = weights + (ulong(ids[e])*2304+row)*p.row_bytes;
    float a = simd_sum(gx_signed_dot(g,x,table,p.kind,lane))*scales[e];
    float b = simd_sum(gx_signed_dot(g+1152*p.row_bytes,x,table,p.kind,lane))*scales[e];
    if (lane==0) h[e*1152+row] = (4.0f*tanh(a/4.0f)*nx_sigmoid(a))*(25.0f*tanh(b/25.0f));
}
