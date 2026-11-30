inline float4 wide_q8_values(device const uchar* row, uint block, uint unit) {
    device const ushort* p = reinterpret_cast<device const ushort*>(row + 34 * block);
    uint packed = uint(p[1 + 2 * unit]) | (uint(p[2 + 2 * unit]) << 16);
    return float4(as_type<char4>(packed));
}

// Keep each output's original Q8_0 lane and summation order. Reuse activations across four rows.
kernel void wide_q8(device const uchar* w [[buffer(0)]], device const float4* x [[buffer(1)]],
                    device float* y [[buffer(2)]], constant DenseParams& p [[buffer(3)]],
                    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint row = 16 * group + 4 * sg;
    if (row >= p.rows) return;
    uint unit = lane % 8;
    float4 acc = 0.0f;
    for (uint block = lane / 8; block < p.cols / 32; block += 4) {
        float4 v = x[block * 8 + unit];
        for (uint r = 0; r < 4; ++r) {
            device const uchar* weights = w + ulong(min(row + r, p.rows - 1)) * p.stride;
            acc[r] += h16(weights + 34 * block) * dot(wide_q8_values(weights, block, unit), v);
        }
    }
    for (uint r = 0; r < 4; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0 && row + r < p.rows) y[row + r] = sum;
    }
}

// Byte as the significand of a subnormal half, converted to FP32 before arithmetic.
inline float4 wide_q5_values(uint q) {
    half2 even = as_type<half2>(q & 0x00ff00ffu);
    half2 odd = as_type<half2>((q >> 8) & 0x00ff00ffu);
    return float4(even.x, odd.x, even.y, odd.y);
}

inline void wide_q5_block(device const uchar* b, uint segment,
                          thread float4& v0, thread float4& v1, thread float4& v2, thread float4& v3) {
    uint sub = segment / 2, offset = 16 * (segment % 2);
    uint4 lo = *reinterpret_cast<device const uint4*>(b + 48 + 32 * (sub / 2) + offset);
    uint4 hi = *reinterpret_cast<device const uint4*>(b + 16 + offset);
    uint4 q = ((lo >> (4 * (sub % 2))) & 0x0f0f0f0fu) | (((hi >> sub) & 0x01010101u) << 4);
    float d = h16(b) * float(k_scale(b + 4, sub)) * 0x1p24f;
    float m = h16(b + 2) * float(k_min(b + 4, sub));
    v0 = d * wide_q5_values(q.x) - m;
    v1 = d * wide_q5_values(q.y) - m;
    v2 = d * wide_q5_values(q.z) - m;
    v3 = d * wide_q5_values(q.w) - m;
}

inline float wide_dot16(float4 v0, float4 v1, float4 v2, float4 v3, device const float4* x) {
    return dot(v0,x[0]) + dot(v1,x[1]) + dot(v2,x[2]) + dot(v3,x[3]);
}

// Each half-SIMD computes one row, with one aligned 16-byte load for each packed plane.
kernel void wide_q5(device const uchar* w [[buffer(0)]], device const float4* x [[buffer(1)]],
                    device float* y [[buffer(2)]], constant DenseParams& p [[buffer(3)]],
                    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint row = 8 * group + 2 * sg;
    if (row >= p.rows) return;
    device const uchar* weights = w + ulong(min(row + lane / 16, p.rows - 1)) * p.stride;
    uint segment = lane % 16;
    float acc = 0.0f;
    for (uint block = 0; block < p.cols / 256; ++block) {
        float4 v0, v1, v2, v3;
        wide_q5_block(weights + block * 176, segment, v0, v1, v2, v3);
        acc += wide_dot16(v0,v1,v2,v3,x + 64 * block + 4 * segment);
    }
    float a = simd_sum(lane < 16 ? acc : 0.0f);
    float b = simd_sum(lane >= 16 ? acc : 0.0f);
    if (lane == 0) {
        y[row] = a;
        if (row + 1 < p.rows) y[row + 1] = b;
    }
}

inline float4 wide_nv_values(uint q, uint shift) {
    q >>= shift;
    uint even = ((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12);
    q >>= 8;
    uint odd = ((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12);
    half2 a = as_type<half2>(even), b = as_type<half2>(odd);
    return float4(a.x, b.x, a.y, b.y);
}

inline float wide_nv_chunk(device const uchar* row, uint sub, uint unit, float4 lo, float4 hi) {
    uint p = *reinterpret_cast<device const uint*>(row + 4 + sub * 8 + unit * 4);
    float scale = ap_nv_scales[row[sub]] * 0x1p14f;
    return scale * (dot(wide_nv_values(p, 0), lo) + dot(wide_nv_values(p, 4), hi));
}

// A group reduces the same eight experts for two adjacent output rows.
kernel void wide_nv_down(device const uchar* w [[buffer(0)]], device const float4* h [[buffer(1)]],
                         device float* y [[buffer(2)]], constant AllParams& p [[buffer(3)]],
                         device const uint* ids [[buffer(5)]], device const float* ds [[buffer(6)]],
                         device const float* route [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 partial[8];
    uint row = group * 2;
    device const uchar* w0 = w + (ulong(ids[sg]) * p.rows + row) * p.row_bytes;
    device const uchar* w1 = w0 + p.row_bytes;
    uint sub = lane / 8, unit = lane % 2;
    float2 acc = 0.0f;
    for (uint block = (lane % 8) / 2; block < p.cols / 64; block += 4) {
        uint v = sg * (p.cols / 4) + block * 16 + 4 * sub + unit;
        float4 lo = h[v], hi = h[v + 2];
        acc += float2(wide_nv_chunk(w0 + 36 * block, sub, unit, lo, hi),
                      wide_nv_chunk(w1 + 36 * block, sub, unit, lo, hi));
    }
    float2 z = float2(simd_sum(acc.x), simd_sum(acc.y));
    if (lane == 0) partial[sg] = (z * ds[sg]) * route[sg];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float2 sum = 0.0f;
        for (uint i = 0; i < 8; ++i) sum += partial[i];
        y[row] = sum.x;
        y[row + 1] = sum.y;
    }
}

inline float2 wide_nv_chunk_two(device const uchar* row, uint sub, uint unit,
                                float4 lo, float4 hi, float4 lo2, float4 hi2) {
    uint p = *reinterpret_cast<device const uint*>(row + 4 + sub * 8 + unit * 4);
    float scale = ap_nv_scales[row[sub]] * 0x1p14f;
    float4 a = wide_nv_values(p, 0), b = wide_nv_values(p, 4);
    return scale * float2(dot(a, lo) + dot(b, hi), dot(a, lo2) + dot(b, hi2));
}
