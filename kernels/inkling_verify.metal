kernel void gx_dense_two(device const uchar *weights [[buffer(0)]],
                         device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                         constant DenseParams &p [[buffer(3)]],
                         device const float *x2 [[buffer(4)]], device float *y2 [[buffer(5)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = group * 4 + sg;
    if (row >= p.rows) return;
    device const uchar *w = weights + ulong(row) * p.stride;
    float2 acc = 0;
    if (p.kind == 8) {
        for (uint b = lane / 8; b < p.cols / 32; b += 4) {
            device const ushort *q = reinterpret_cast<device const ushort *>(w + b * 34);
            uint i = lane % 8;
            uint packed = uint(q[1 + 2*i]) | (uint(q[2 + 2*i]) << 16);
            float4 v = float4(as_type<char4>(packed));
            uint j = b * 8 + i;
            acc += float(as_type<half>(q[0])) * float2(
                dot(v, reinterpret_cast<device const float4 *>(x)[j]),
                dot(v, reinterpret_cast<device const float4 *>(x2)[j]));
        }
    } else if (p.kind == 13) {
        for (uint b = 0; b < p.cols / 256; ++b) {
            device const uchar *u = w + b * 176;
            uint hi = u[16 + lane];
            for (uint g = 0; g < 8; ++g) {
                uint q = ((u[48 + (g/2)*32 + lane] >> (4*(g%2))) & 15u) | (((hi >> g) & 1u) << 4);
                float v = h16(u) * (float(k_scale(u+4,g)) * float(q)) - h16(u+2) * float(k_min(u+4,g));
                uint j = b * 256 + g * 32 + lane;
                acc += v * float2(x[j], x2[j]);
            }
        }
    } else {
        for (uint j = lane; j < p.cols; j += 32) {
            acc += dense_value(w, j, p.kind) * float2(x[j], x2[j]);
        }
    }
    acc = float2(simd_sum(acc.x), simd_sum(acc.y));
    if (lane == 0) { y[row] = acc.x; y2[row] = acc.y; }
}

inline uint gx_match(device const uint *ids, uint expert) {
    for (uint i = 0; i < 8; ++i) if (ids[i] == expert) return i;
    return 8;
}

inline float2 gx_iq_two(device const uchar *row, device const float4 *x,
                        device const float4 *x2, device const uchar *grid,
                        uint kind, uint lane) {
    uint bytes = kind == 16 ? 66 : kind == 17 ? 74 : kind == 18 ? 98 : 82;
    float2 acc = 0;
    for (uint b = 0; b < 9; ++b) {
        device const uchar *w = row + b * bytes;
        ApIQ code = ap_iq(w, kind, lane);
        uint lo = code.index, hi = lo + 4;
        if (kind == 18) {
            lo = 14336 + 4 * uint(w[2 + lane*2]);
            hi = 14336 + 4 * uint(w[3 + lane*2]);
        }
        float4 v = ap_grid4(grid, lo, code.signs, 0), u = ap_grid4(grid, hi, code.signs, 4);
        uint j = b * 64 + lane * 2;
        acc += code.scale * float2(dot(v,x[j]) + dot(u,x[j+1]), dot(v,x2[j]) + dot(u,x2[j+1]));
    }
    return acc;
}

inline float gx_situ(float g, float u) {
    return (4.0f*tanh(g/4.0f)*nx_sigmoid(g))*(25.0f*tanh(u/25.0f));
}

kernel void gx_gate_two(device const uchar *weights [[buffer(0)]],
                        device const float *x [[buffer(1)]], device float *h [[buffer(2)]],
                        constant AllParams &p [[buffer(3)]], device const uchar *grid [[buffer(4)]],
                        device const uint *ids [[buffer(5)]], device const float *scale [[buffer(6)]],
                        device const float *x2 [[buffer(7)]], device float *h2 [[buffer(8)]],
                        device const uint *ids2 [[buffer(9)]], device const float *scale2 [[buffer(10)]],
                        uint3 group [[threadgroup_position_in_grid]], uint3 threads [[threads_per_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = (threads.x/32)*group.x + sg, slot = group.y % 8;
    bool second = group.y >= 8;
    uint expert = second ? ids2[slot] : ids[slot];
    uint match = gx_match(second ? ids : ids2, expert);
    if (second && match < 8) return;
    device const uchar *gate = weights + (ulong(expert) * 2304 + row) * p.row_bytes;
    device const uchar *up = gate + 1152 * p.row_bytes;
    if (match == 8) {
        float2 z = ap_pair_iq(gate, up, second ? x2 : x, 2304, p.kind, grid, lane);
        float s = second ? scale2[slot] : scale[slot];
        float g = simd_sum(z.x) * s, u = simd_sum(z.y) * s;
        if (lane == 0) (second ? h2 : h)[slot*1152+row] = gx_situ(g,u);
    } else {
        device const float4 *a = reinterpret_cast<device const float4 *>(x);
        device const float4 *b = reinterpret_cast<device const float4 *>(x2);
        float2 g = gx_iq_two(gate,a,b,grid,p.kind,lane), u = gx_iq_two(up,a,b,grid,p.kind,lane);
        float g0 = simd_sum(g.x)*scale[slot], u0 = simd_sum(u.x)*scale[slot];
        float g1 = simd_sum(g.y)*scale2[match], u1 = simd_sum(u.y)*scale2[match];
        if (lane == 0) {
            h[slot*1152+row] = gx_situ(g0,u0);
            h2[match*1152+row] = gx_situ(g1,u1);
        }
    }
}

kernel void gx_down_two(device const uchar *weights [[buffer(0)]],
                        device const float *h [[buffer(1)]], device float *y [[buffer(2)]],
                        constant AllParams &p [[buffer(3)]], device const uchar *grid [[buffer(4)]],
                        device const uint *ids [[buffer(5)]], device const float *h2 [[buffer(6)]],
                        device float *y2 [[buffer(7)]], device const uint *ids2 [[buffer(8)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.x * 4 + sg, slot = group.y % 8;
    bool second = group.y >= 8;
    uint expert = second ? ids2[slot] : ids[slot];
    uint match = gx_match(second ? ids : ids2, expert);
    if (second && match < 8) return;
    device const uchar *w = weights + (ulong(expert)*2304 + row)*p.row_bytes;
    if (match == 8) {
        device const float *x = (second ? h2 : h) + slot * 1152;
        float z = simd_sum(ap_down_dot(w, x, 1152, 40, grid, lane));
        if (lane == 0) (second ? y2 : y)[slot*2304+row] = z;
    } else {
        device const float *x = h + slot*1152, *x2 = h2 + match*1152;
        float2 acc = 0;
        for (uint b = 0; b < 18; ++b) {
            device const uchar *block = w + b*36;
            uint q = block[4+lane], i = b*64+(lane/8)*16+lane%8;
            float lo = ap_nv_values[q&15], hi = ap_nv_values[q>>4];
            acc += ap_nv_scales[block[lane/8]] *
                (lo*float2(x[i],x2[i]) + hi*float2(x[i+8],x2[i+8]));
        }
        float a = simd_sum(acc.x), b = simd_sum(acc.y);
        if (lane == 0) { y[slot*2304+row] = a; y2[match*2304+row] = b; }
    }
}
