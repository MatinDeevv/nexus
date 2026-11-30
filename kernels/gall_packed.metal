// Packed IQ grid contraction adapted from Gall (Copyright 2026 Louis Goddard).
// The MIT notice for the adapted code is in kernels/GALL-LICENSE.

inline float4 gall_iq4(uint magnitudes, uint spread, uint even_shift, uint odd_shift) {
    const uint bytes = 0x00ff00ffu, signs = 0x80008000u;
    half2 even = as_type<half2>((magnitudes & bytes) | ((spread << even_shift) & signs));
    half2 odd = as_type<half2>(((magnitudes >> 8) & bytes) | ((spread << odd_shift) & signs));
    return float4(even.x, odd.x, even.y, odd.y);
}

inline float gall_iq8(uint lo, uint hi, uint signs, float4 x0, float4 x1) {
    uint spread = signs * 0x01000400u;
    return dot(gall_iq4(lo, spread, 5, 4), x0) + dot(gall_iq4(hi, spread, 1, 0), x1);
}

template <uint Kind>
inline float gall_iq_unit(ApIQ code, device const uchar* block, uint lane, float4 x0, float4 x1,
                          threadgroup const uint* grid, constant uint* direct) {
    uint lo, hi;
    if (Kind == 18) {
        uint codes = read16(block + 2 + lane * 2);
        lo = grid[codes & 255];
        hi = grid[codes >> 8];
    } else if (Kind == 22) {
        lo = direct[code.index / 4];
        hi = direct[code.index / 4 + 1];
    } else {
        uint base = Kind == 17 ? 2048 : 0;
        uint index = (code.index - base) / 4;
        lo = grid[index];
        hi = grid[index + 1];
    }
    return gall_iq8(lo, hi, code.signs, x0, x1);
}

template <uint Kind>
inline float2 gall_iq_double(device const uchar* p, uint lane, device const float4* x,
                            threadgroup const uint* grid, constant uint* direct) {
    uint tags = p[(Kind == 17 ? 66 : 74) + lane / 4] >> (4 * ((lane / 2) & 1));
    float scale = h16(p) * (0.5f + float(tags & 15)) * 0x1p22f;
    ApIQ a = {0, 0, 0}, b = {0, 0, 0};
    if (Kind == 17) {
        uint qa = read16(p + 2 + lane * 2), qb = read16(p + 4 + lane * 2);
        a.signs = even_sign(qa >> 9);
        b.signs = even_sign(qb >> 9);
        a.index = 2048 + (qa & 511) * 8;
        b.index = 2048 + (qb & 511) * 8;
    } else {
        uint q = read16(p + 2 + lane), s = read16(p + 34 + lane);
        uint hi = p[66 + lane / 4] >> (2 * (lane & 3));
        a.signs = s & 255;
        b.signs = s >> 8;
        a.index = 6144 + ((q & 255) | ((hi & 3) << 8)) * 8;
        b.index = 6144 + ((q >> 8) | ((hi & 12) << 6)) * 8;
    }
    return scale * float2(gall_iq_unit<Kind>(a, p, lane, x[0], x[1], grid, direct),
                          gall_iq_unit<Kind>(b, p, lane + 1, x[2], x[3], grid, direct));
}

template <uint Kind>
inline float2 gall_gate_rows(device const uchar* gate, device const uchar* up,
                             device const float4* x, uint cols, uint lane,
                             threadgroup const uint* grid, constant uint* direct) {
    const uint bytes = Kind == 16 ? 66 : Kind == 17 ? 74 : Kind == 18 ? 98 : 82;
    float2 acc = 0;
    if (Kind == 17 || Kind == 22) {
        // Each half of the SIMD computes one row, taking two adjacent IQ units.
        device const uchar* row = lane < 16 ? gate : up;
        uint unit = 2 * (lane & 15);
        for (uint b = 0; b < cols / 256; ++b) {
            acc += gall_iq_double<Kind>(row + b * bytes, unit, x + b * 64 + unit * 2, grid, direct);
        }
        // Restore the original lane order before the FP32 reduction.
        float2 g = simd_shuffle(acc, lane / 2);
        float2 u = simd_shuffle(acc, 16 + lane / 2);
        return float2(simd_sum(g[lane & 1]), simd_sum(u[lane & 1]));
    }
    for (uint b = 0; b < cols / 256; ++b) {
        device const uchar* wg = gate + b * bytes;
        device const uchar* wu = up + b * bytes;
        ApIQ g = ap_iq(wg, Kind, lane), u = ap_iq(wu, Kind, lane);
        float4 x0 = x[b * 64 + lane * 2], x1 = x[b * 64 + lane * 2 + 1];
        acc += float2(g.scale, u.scale) * 0x1p24f *
            float2(gall_iq_unit<Kind>(g, wg, lane, x0, x1, grid, direct),
                   gall_iq_unit<Kind>(u, wu, lane, x0, x1, grid, direct));
    }
    return float2(simd_sum(acc.x), simd_sum(acc.y));
}

// All threads stage the same table before any SIMD group can return.
#define GALL_GATE(NAME, KIND, OFFSET, WORDS) \
kernel void NAME(device const uchar* w [[buffer(0)]], device const float4* x [[buffer(1)]], \
                 device float* y [[buffer(2)]], constant AllParams& p [[buffer(3)]], \
                 constant uint* codes [[buffer(4)]], device const uint* ids [[buffer(5)]], \
                 device const float* scales [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]], \
                 uint3 threads [[threads_per_threadgroup]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup uint table[(WORDS) == 0 ? 1 : (WORDS)]; \
    if (WORDS != 0) { \
        for (uint i = tid; i < WORDS; i += threads.x) table[i] = codes[OFFSET + i]; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    uint j = (threads.x / 32) * group.x + sg, f = p.rows / 2; \
    if (j >= f) return; \
    device const uchar* rows = w + (ulong(ids[group.y]) * p.rows + j) * p.row_bytes; \
    float2 gu = gall_gate_rows<KIND>(rows, rows + ulong(f) * p.row_bytes, x, p.cols, lane, table, codes); \
    gu *= scales[group.y]; \
    if (lane == 0) y[group.y * f + j] = (4.0f * tanh(gu.x / 4.0f) * nx_sigmoid(gu.x)) * \
                                        (25.0f * tanh(gu.y / 25.0f)); \
}
GALL_GATE(gall_gate_iq2_xxs, 16, 0, 512)
GALL_GATE(gall_gate_iq2_xs, 17, 512, 1024)
GALL_GATE(gall_gate_iq3_xxs, 18, 3584, 256)
GALL_GATE(gall_gate_iq2_s, 22, 0, 0)
#undef GALL_GATE

inline float gall_nv_value(uint q) {
    return float(as_type<half>(ushort(((q & 7) << 9) | ((q & 8) << 12))));
}

inline float gall_nv_dot(device const uchar* w, device const float* x, uint cols, uint lane) {
    uint sub = lane / 8, j = lane % 8;
    float acc = 0;
    for (uint b = 0; b < cols / 64; ++b) {
        device const uchar* p = w + b * 36;
        uint q = p[4 + lane], i = b * 64 + sub * 16 + j;
        // E2M1 nibble magnitude is encoded at 2^-14. Keep NEXUS's full E4M3 scale table.
        acc += (ap_nv_scales[p[sub]] * 0x1p14f) *
               (gall_nv_value(q & 15) * x[i] + gall_nv_value(q >> 4) * x[i + 8]);
    }
    return acc;
}

kernel void gall_nv_down(device const uchar* w [[buffer(0)]], device const float* h [[buffer(1)]],
                         device float* y [[buffer(2)]], constant AllParams& p [[buffer(3)]],
                         device const uint* ids [[buffer(5)]], device const float* ds [[buffer(6)]],
                         device const float* route [[buffer(7)]], uint row [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    device const uchar* weights = w + (ulong(ids[sg]) * p.rows + row) * p.row_bytes;
    float z = simd_sum(gall_nv_dot(weights, h + sg * p.cols, p.cols, lane));
    if (lane == 0) partial[sg] = (z * ds[sg]) * route[sg];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float sum = 0;
        for (uint i = 0; i < 8; ++i) sum += partial[i];
        y[row] = sum;
    }
}

template <uint KIND>
inline float gall_k_dot(device const uchar* w, device const float* x, uint cols, uint lane) {
    const uint bytes = KIND == 12 ? 144 : KIND == 13 ? 176 : 210;
    float acc = 0;
    for (uint b = 0; b < cols / 256; ++b) {
        device const uchar* p = w + b * bytes;
        if (KIND == 14) {
            float d = h16(p + 208) * 0x1p24f;
            for (uint h = 0; h < 2; ++h) {
                uint hi = p[128 + h * 32 + lane];
                for (uint j = 0; j < 4; ++j) {
                    uint lo = (p[h * 64 + (j % 2) * 32 + lane] >> (4 * (j / 2))) & 15;
                    uint v = lo | (((hi >> (2 * j)) & 3) << 4);
                    int sc = int(as_type<char>(p[192 + h * 8 + j * 2 + lane / 16]));
                    float q = float(as_type<half>(ushort(v))) - 0x1p-19f;
                    acc += d * (float(sc) * q) * x[b * 256 + h * 128 + j * 32 + lane];
                }
            }
        } else {
            device const uchar* qs = p + (KIND == 12 ? 16 : 48);
            float d = h16(p) * 0x1p24f, dm = h16(p + 2);
            uint hi = KIND == 13 ? p[16 + lane] : 0;
            for (uint g = 0; g < 8; ++g) {
                uint v = ((qs[(g / 2) * 32 + lane] >> (4 * (g & 1))) & 15) |
                         (((hi >> g) & 1) << 4);
                float q = float(as_type<half>(ushort(v)));
                float weight = d * (float(k_scale(p + 4, g)) * q) - dm * float(k_min(p + 4, g));
                acc += weight * x[b * 256 + g * 32 + lane];
            }
        }
    }
    return acc;
}

#define GALL_K(NAME, KIND) \
kernel void NAME(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]], \
                 device float* y [[buffer(2)]], constant DenseParams& p [[buffer(3)]], \
                 uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    uint row = group * 4 + sg; \
    if (row >= p.rows) return; \
    float z = simd_sum(gall_k_dot<KIND>(w + ulong(row) * p.stride, x, p.cols, lane)); \
    if (lane == 0) y[row] = z; \
}
GALL_K(gall_q4_k, 12)
GALL_K(gall_q5_k, 13)
GALL_K(gall_q6_k, 14)
#undef GALL_K
