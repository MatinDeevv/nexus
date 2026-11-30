kernel void wide_q8_two(device const uchar* w [[buffer(0)]], device const float4* x [[buffer(1)]],
                        device float* y [[buffer(2)]], constant DenseParams& p [[buffer(3)]],
                        device const float4* x2 [[buffer(4)]], device float* y2 [[buffer(5)]],
                        uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint row = 16 * g + 4 * sg;
    if (row >= p.rows) return;
    uint unit = lane % 8;
    float4 a = 0.0f, b = 0.0f;
    for (uint block = lane / 8; block < p.cols / 32; block += 4) {
        uint i = block * 8 + unit;
        float4 v0 = x[i], v1 = x2[i];
        for (uint r = 0; r < 4; ++r) {
            device const uchar* weights = w + ulong(min(row + r, p.rows - 1)) * p.stride;
            float4 v = wide_q8_values(weights, block, unit);
            float scale = h16(weights + 34 * block);
            a[r] += scale * dot(v, v0);
            b[r] += scale * dot(v, v1);
        }
    }
    for (uint r = 0; r < 4; ++r) {
        float a0 = simd_sum(a[r]), b0 = simd_sum(b[r]);
        if (lane == 0 && row + r < p.rows) {
            y[row + r] = a0;
            y2[row + r] = b0;
        }
    }
}

kernel void wide_q5_two(device const uchar* w [[buffer(0)]], device const float4* x [[buffer(1)]],
                        device float* y [[buffer(2)]], constant DenseParams& p [[buffer(3)]],
                        device const float4* x2 [[buffer(4)]], device float* y2 [[buffer(5)]],
                        uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint row = 8 * group + 2 * sg;
    if (row >= p.rows) return;
    device const uchar* weights = w + ulong(min(row + lane / 16, p.rows - 1)) * p.stride;
    uint segment = lane % 16;
    float2 acc = 0.0f;
    for (uint block = 0; block < p.cols / 256; ++block) {
        float4 v0, v1, v2, v3;
        wide_q5_block(weights + block * 176, segment, v0, v1, v2, v3);
        uint i = 64 * block + 4 * segment;
        acc += float2(wide_dot16(v0,v1,v2,v3,x+i), wide_dot16(v0,v1,v2,v3,x2+i));
    }
    float a = simd_sum(lane < 16 ? acc.x : 0.0f), b = simd_sum(lane >= 16 ? acc.x : 0.0f);
    float c = simd_sum(lane < 16 ? acc.y : 0.0f), d = simd_sum(lane >= 16 ? acc.y : 0.0f);
    if (lane == 0) {
        y[row] = a;
        y2[row] = c;
        if (row + 1 < p.rows) { y[row + 1] = b; y2[row + 1] = d; }
    }
}

// First-token ranks own shared experts. Each second-token rank without a
// match is computed by its own SIMD group, then both outputs sum in rank order.
kernel void wide_nv_down_two(
    device const uchar* w [[buffer(0)]], device const float4* h [[buffer(1)]],
    device float* y [[buffer(2)]], constant AllParams& p [[buffer(3)]],
    device const uint* ids [[buffer(5)]], device const float* ds [[buffer(6)]],
    device const float* route [[buffer(7)]], device const float4* h2 [[buffer(8)]],
    device float* y2 [[buffer(9)]], device const uint* ids2 [[buffer(10)]],
    device const float* ds2 [[buffer(11)]], device const float* route2 [[buffer(12)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 partial[8], partial2[8];
    uint row = group * 2, sub = lane / 8, unit = lane % 2;
    uint expert = ids[sg], match = gx_match(ids2, expert), stride = p.cols / 4;
    device const uchar* w0 = w + (ulong(expert) * p.rows + row) * p.row_bytes;
    device const uchar* w1 = w0 + p.row_bytes;
    float2 a = 0.0f, b = 0.0f;
    for (uint block = (lane % 8) / 2; block < p.cols / 64; block += 4) {
        uint i = block * 16 + 4 * sub + unit;
        float4 lo = h[sg * stride + i], hi = h[sg * stride + i + 2];
        if (match < 8) {
            float4 lo2 = h2[match * stride + i], hi2 = h2[match * stride + i + 2];
            float2 u = wide_nv_chunk_two(w0 + 36 * block, sub, unit, lo, hi, lo2, hi2);
            float2 v = wide_nv_chunk_two(w1 + 36 * block, sub, unit, lo, hi, lo2, hi2);
            a += float2(u.x, v.x);
            b += float2(u.y, v.y);
        } else {
            a += float2(wide_nv_chunk(w0 + 36 * block, sub, unit, lo, hi),
                        wide_nv_chunk(w1 + 36 * block, sub, unit, lo, hi));
        }
    }
    float2 z = float2(simd_sum(a.x), simd_sum(a.y));
    if (lane == 0) partial[sg] = (z * ds[sg]) * route[sg];
    if (match < 8) {
        z = float2(simd_sum(b.x), simd_sum(b.y));
        if (lane == 0) partial2[match] = (z * ds2[match]) * route2[match];
    }
    if (gx_match(ids, ids2[sg]) == 8) {
        device const uchar* v0 = w + (ulong(ids2[sg]) * p.rows + row) * p.row_bytes;
        device const uchar* v1 = v0 + p.row_bytes;
        float2 c = 0.0f;
        for (uint block = (lane % 8) / 2; block < p.cols / 64; block += 4) {
            uint i = sg * stride + block * 16 + 4 * sub + unit;
            float4 lo = h2[i], hi = h2[i + 2];
            c += float2(wide_nv_chunk(v0 + 36 * block, sub, unit, lo, hi),
                        wide_nv_chunk(v1 + 36 * block, sub, unit, lo, hi));
        }
        z = float2(simd_sum(c.x), simd_sum(c.y));
        if (lane == 0) partial2[sg] = (z * ds2[sg]) * route2[sg];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float2 first = 0.0f, second = 0.0f;
        for (uint i = 0; i < 8; ++i) { first += partial[i]; second += partial2[i]; }
        y[row] = first.x;
        y[row + 1] = first.y;
        y2[row] = second.x;
        y2[row + 1] = second.y;
    }
}
