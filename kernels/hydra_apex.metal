// APEX: original HYDRA kernels, using the already verified NEXUS packed layouts.
// A lane decodes a complete IQ group and consumes two gate/up rows with the same x.
struct ApIQ { uint signs; uint index; float scale; };
inline ApIQ ap_iq(device const uchar* p,uint kind,uint lane) {
    uint j=lane*8; ApIQ a={0,0,h16(p)};
    if(kind==16){device const uchar* q=p+2+(j/32)*8;uint z=read32(q+4);a.signs=even_sign((z>>(7*(lane%4)))&127);a.index=uint(q[lane%4])*8;a.scale*=(0.5f+float(z>>28))*0.25f;}
    else if(kind==17){uint q=read16(p+2+2*lane);a.signs=even_sign(q>>9);a.index=2048+(q&511)*8;uint sc=(p[66+j/32]>>(4*((j%32)/16)))&15;a.scale*=(0.5f+float(sc))*0.25f;}
    else if(kind==22){uint q=uint(p[2+lane])|(((uint(p[66+lane/4])>>(2*(lane%4)))&3)<<8);a.signs=p[34+lane];a.index=6144+q*8;uint sc=(p[74+j/32]>>(4*((j%32)/16)))&15;a.scale*=(0.5f+float(sc))*0.25f;}
    else {uint z=read32(p+66+4*(j/32));a.signs=even_sign((z>>(7*(lane%4)))&127);a.scale*=(0.5f+float(z>>28))*0.5f;}
    return a;
}
inline float4 ap_grid4(device const uchar* grid,uint i,uint signs,uint k){
    return float4(signed_mag(float(grid[i]),signs,k),signed_mag(float(grid[i+1]),signs,k+1),signed_mag(float(grid[i+2]),signs,k+2),signed_mag(float(grid[i+3]),signs,k+3));
}
inline float2 ap_pair_iq(device const uchar* w0,device const uchar* w1,device const float* x,uint cols,uint kind,device const uchar* grid,uint lane){
    if(kind!=16&&kind!=17&&kind!=18&&kind!=22)return float2(nx_expert_dot(w0,x,cols,kind,grid,lane),nx_expert_dot(w1,x,cols,kind,grid,lane));
    uint bytes=kind==16?66:kind==17?74:kind==18?98:82;
    float2 accum=float2(0.0f);
    for(uint b=0;b<cols/256;b++){
        device const uchar* p=w0+b*bytes;device const uchar* q=w1+b*bytes;
        ApIQ a=ap_iq(p,kind,lane),c=ap_iq(q,kind,lane);
        uint a0=a.index,a1=a.index+4,c0=c.index,c1=c.index+4;
        if(kind==18){a0=14336+uint(p[2+lane*2])*4;a1=14336+uint(p[3+lane*2])*4;c0=14336+uint(q[2+lane*2])*4;c1=14336+uint(q[3+lane*2])*4;}
        device const float4* v=reinterpret_cast<device const float4*>(x)+b*64+lane*2;
        float4 x0=v[0],x1=v[1];
        float g=dot(ap_grid4(grid,a0,a.signs,0),x0)+dot(ap_grid4(grid,a1,a.signs,4),x1);
        float u=dot(ap_grid4(grid,c0,c.signs,0),x0)+dot(ap_grid4(grid,c1,c.signs,4),x1);
        accum+=float2(a.scale*g,c.scale*u);
    }
    return accum;
}
kernel void ap_gate_pair(device const uchar* weights [[buffer(0)]],device const float* x [[buffer(1)]],device float* h [[buffer(2)]],constant AllParams& p [[buffer(3)]],device const uchar* grid [[buffer(4)]],device const uint* ids [[buffer(5)]],device const float* scales [[buffer(6)]],uint3 group [[threadgroup_position_in_grid]],uint3 threads [[threads_per_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    uint j=(threads.x/32)*group.x+sg,e=group.y,f=p.rows/2;if(j>=f)return;ulong base=ulong(ids[e])*p.rows;
    float2 z=ap_pair_iq(weights+(base+j)*p.row_bytes,weights+(base+j+f)*p.row_bytes,x,p.cols,p.kind,grid,lane);
    float g=simd_sum(z.x)*scales[e],u=simd_sum(z.y)*scales[e];if(lane==0)h[e*f+j]=(4.0f*tanh(g/4.0f)*nx_sigmoid(g))*(25.0f*tanh(u/25.0f));
}
// The four subgroups use exact E4M3 scales without reconstructing exponents.
constant float ap_nv_scales[256] = {
    0.000000000000f, 0.001953125000f, 0.003906250000f, 0.005859375000f, 0.007812500000f, 0.009765625000f, 0.011718750000f, 0.013671875000f,
    0.015625000000f, 0.017578125000f, 0.019531250000f, 0.021484375000f, 0.023437500000f, 0.025390625000f, 0.027343750000f, 0.029296875000f,
    0.031250000000f, 0.035156250000f, 0.039062500000f, 0.042968750000f, 0.046875000000f, 0.050781250000f, 0.054687500000f, 0.058593750000f,
    0.062500000000f, 0.070312500000f, 0.078125000000f, 0.085937500000f, 0.093750000000f, 0.101562500000f, 0.109375000000f, 0.117187500000f,
    0.125000000000f, 0.140625000000f, 0.156250000000f, 0.171875000000f, 0.187500000000f, 0.203125000000f, 0.218750000000f, 0.234375000000f,
    0.250000000000f, 0.281250000000f, 0.312500000000f, 0.343750000000f, 0.375000000000f, 0.406250000000f, 0.437500000000f, 0.468750000000f,
    0.500000000000f, 0.562500000000f, 0.625000000000f, 0.687500000000f, 0.750000000000f, 0.812500000000f, 0.875000000000f, 0.937500000000f,
    1.000000000000f, 1.125000000000f, 1.250000000000f, 1.375000000000f, 1.500000000000f, 1.625000000000f, 1.750000000000f, 1.875000000000f,
    2.000000000000f, 2.250000000000f, 2.500000000000f, 2.750000000000f, 3.000000000000f, 3.250000000000f, 3.500000000000f, 3.750000000000f,
    4.000000000000f, 4.500000000000f, 5.000000000000f, 5.500000000000f, 6.000000000000f, 6.500000000000f, 7.000000000000f, 7.500000000000f,
    8.000000000000f, 9.000000000000f, 10.000000000000f, 11.000000000000f, 12.000000000000f, 13.000000000000f, 14.000000000000f, 15.000000000000f,
    16.000000000000f, 18.000000000000f, 20.000000000000f, 22.000000000000f, 24.000000000000f, 26.000000000000f, 28.000000000000f, 30.000000000000f,
    32.000000000000f, 36.000000000000f, 40.000000000000f, 44.000000000000f, 48.000000000000f, 52.000000000000f, 56.000000000000f, 60.000000000000f,
    64.000000000000f, 72.000000000000f, 80.000000000000f, 88.000000000000f, 96.000000000000f, 104.000000000000f, 112.000000000000f, 120.000000000000f,
    128.000000000000f, 144.000000000000f, 160.000000000000f, 176.000000000000f, 192.000000000000f, 208.000000000000f, 224.000000000000f, 240.000000000000f,
    256.000000000000f, 288.000000000000f, 320.000000000000f, 352.000000000000f, 384.000000000000f, 416.000000000000f, 448.000000000000f, 0.000000000000f,
    0.000000000000f, 0.001953125000f, 0.003906250000f, 0.005859375000f, 0.007812500000f, 0.009765625000f, 0.011718750000f, 0.013671875000f,
    0.015625000000f, 0.017578125000f, 0.019531250000f, 0.021484375000f, 0.023437500000f, 0.025390625000f, 0.027343750000f, 0.029296875000f,
    0.031250000000f, 0.035156250000f, 0.039062500000f, 0.042968750000f, 0.046875000000f, 0.050781250000f, 0.054687500000f, 0.058593750000f,
    0.062500000000f, 0.070312500000f, 0.078125000000f, 0.085937500000f, 0.093750000000f, 0.101562500000f, 0.109375000000f, 0.117187500000f,
    0.125000000000f, 0.140625000000f, 0.156250000000f, 0.171875000000f, 0.187500000000f, 0.203125000000f, 0.218750000000f, 0.234375000000f,
    0.250000000000f, 0.281250000000f, 0.312500000000f, 0.343750000000f, 0.375000000000f, 0.406250000000f, 0.437500000000f, 0.468750000000f,
    0.500000000000f, 0.562500000000f, 0.625000000000f, 0.687500000000f, 0.750000000000f, 0.812500000000f, 0.875000000000f, 0.937500000000f,
    1.000000000000f, 1.125000000000f, 1.250000000000f, 1.375000000000f, 1.500000000000f, 1.625000000000f, 1.750000000000f, 1.875000000000f,
    2.000000000000f, 2.250000000000f, 2.500000000000f, 2.750000000000f, 3.000000000000f, 3.250000000000f, 3.500000000000f, 3.750000000000f,
    4.000000000000f, 4.500000000000f, 5.000000000000f, 5.500000000000f, 6.000000000000f, 6.500000000000f, 7.000000000000f, 7.500000000000f,
    8.000000000000f, 9.000000000000f, 10.000000000000f, 11.000000000000f, 12.000000000000f, 13.000000000000f, 14.000000000000f, 15.000000000000f,
    16.000000000000f, 18.000000000000f, 20.000000000000f, 22.000000000000f, 24.000000000000f, 26.000000000000f, 28.000000000000f, 30.000000000000f,
    32.000000000000f, 36.000000000000f, 40.000000000000f, 44.000000000000f, 48.000000000000f, 52.000000000000f, 56.000000000000f, 60.000000000000f,
    64.000000000000f, 72.000000000000f, 80.000000000000f, 88.000000000000f, 96.000000000000f, 104.000000000000f, 112.000000000000f, 120.000000000000f,
    128.000000000000f, 144.000000000000f, 160.000000000000f, 176.000000000000f, 192.000000000000f, 208.000000000000f, 224.000000000000f, 240.000000000000f,
    256.000000000000f, 288.000000000000f, 320.000000000000f, 352.000000000000f, 384.000000000000f, 416.000000000000f, 448.000000000000f, 480.000000000000f
};
constant float ap_nv_values[16] = {0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0};
inline float ap_down_dot(device const uchar* w, device const float* x,
                         uint cols, uint kind, device const uchar* grid, uint lane) {
    if (kind != 40) return nx_expert_dot(w, x, cols, kind, grid, lane);
    float acc = 0.0f;
    uint sub = lane / 8, j = lane % 8;
    for (uint b = 0; b < cols / 64; ++b) {
        device const uchar* block = w + b * 36;
        uint q = block[4 + lane], i = b * 64 + sub * 16 + j;
        acc += ap_nv_scales[block[sub]] * (ap_nv_values[q & 15] * x[i] + ap_nv_values[q >> 4] * x[i+8]);
    }
    return acc;
}
kernel void ap_down4(device const uchar* weights [[buffer(0)]],
                      device const float* h [[buffer(1)]],
                      device float* out [[buffer(2)]],
                      constant AllParams& p [[buffer(3)]],
                      device const uchar* grid [[buffer(4)]],
                      device const uint* ids [[buffer(5)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint row = 4 * group.x + sg, e = group.y;
    if (row >= p.rows) return;
    device const uchar* w = weights + (ulong(ids[e]) * p.rows + row) * p.row_bytes;
    float sum = simd_sum(ap_down_dot(w, h + e*p.cols, p.cols, p.kind, grid, lane));
    if (lane == 0) out[e*p.rows + row] = sum;
}
// Contract expert dimension at the down projection boundary, no K x D temporary.
// Exactly eight SIMD groups, each contributes one expert for the same output row.
kernel void ap_down_mix(device const uchar* weights [[buffer(0)]],device const float* h [[buffer(1)]],device float* out [[buffer(2)]],constant AllParams& p [[buffer(3)]],device const uchar* grid [[buffer(4)]],device const uint* ids [[buffer(5)]],device const float* ds [[buffer(6)]],device const float* route [[buffer(7)]],uint row [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup float partial[8];
    device const uchar* w=weights+(ulong(ids[sg])*p.rows+row)*p.row_bytes;
    float z=simd_sum(ap_down_dot(w,h+sg*p.cols,p.cols,p.kind,grid,lane));
    if(lane==0)partial[sg]=(z*ds[sg])*route[sg];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0&&lane==0){float sum=0.0f;for(uint e=0;e<8;e++)sum+=partial[e];out[row]=sum;}
}
// Two vocabulary rows per SIMD group. Share activation loads for the Q5_K output head.
kernel void ap_head_pair(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],device float* y [[buffer(2)]],constant DenseParams& p [[buffer(3)]],uint3 group [[threadgroup_position_in_grid]],uint3 threads [[threads_per_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    uint row=2*((threads.x/32)*group.x+sg);if(row>=p.rows)return;
    device const uchar* a=w+ulong(row)*p.stride;device const uchar* c=w+ulong(min(row+1,p.rows-1))*p.stride;
    float2 acc=float2(0.0f);
    if(p.kind==13){for(uint b=0;b<p.cols/256;b++){
        device const uchar* u=a+b*176;device const uchar* v=c+b*176;
        float2 d=float2(h16(u),h16(v)),dm=float2(h16(u+2),h16(v+2));uint2 hi=uint2(u[16+lane],v[16+lane]);
        for(uint g=0;g<8;g++){uint2 q=uint2(u[48+(g/2)*32+lane],v[48+(g/2)*32+lane]);q=((q>>(4*(g%2)))&15u)|(((hi>>g)&1u)<<4);float2 sc=float2(k_scale(u+4,g),k_scale(v+4,g)),mn=float2(k_min(u+4,g),k_min(v+4,g));acc+=(d*(sc*float2(q))-dm*mn)*x[b*256+g*32+lane];}
    }}else{acc=float2(nx_dense_dot(a,x,p.cols,p.kind,lane),nx_dense_dot(c,x,p.cols,p.kind,lane));}
    float r0=simd_sum(acc.x),r1=simd_sum(acc.y);if(lane==0){y[row]=r0;if(row+1<p.rows)y[row+1]=r1;}
}

// Represent each distinct expert once. Members retain their original token/rank slots.
kernel void ap_group_experts(device const uint* ids [[buffer(0)]],
                            device uint* expert_ids [[buffer(1)]],
                            device uint* counts [[buffer(2)]],
                            device uint* members [[buffer(3)]],
                            constant uint& slots [[buffer(4)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    uint groups = 0;
    for (uint i = 0; i < slots; ++i) counts[i] = 0;
    for (uint i = 0; i < slots; ++i) {
        uint g = 0;
        while (g < groups && expert_ids[g] != ids[i]) ++g;
        if (g == groups) expert_ids[groups++] = ids[i];
        members[g * 8 + counts[g]++] = i;
    }
}

kernel void ap_group_projection(device const uchar* weights [[buffer(0)]],
                                device const float* x [[buffer(1)]],
                                device float* y [[buffer(2)]],
                                constant AllParams& p [[buffer(3)]],
                                device const uchar* grid [[buffer(4)]],
                                device const uint* ids [[buffer(5)]],
                                device const uint* counts [[buffer(6)]],
                                device const uint* members [[buffer(7)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.x * 4 + sg, g = group.y;
    uint count = counts[g];
    if (count == 0 || row >= p.rows) return;
    device const uchar* w = weights + (ulong(ids[g]) * p.rows + row) * p.row_bytes;
    device const uint* slots = members + g * 8;
    uint offsets[8];
    float accum[8];
    for (uint t = 0; t < count; ++t) {
        offsets[t] = (p.shared_input ? slots[t] / 8 : slots[t]) * p.cols;
        accum[t] = 0.0f;
    }
    if (count == 1) {
        float z = simd_sum(nx_expert_dot(w, x + offsets[0], p.cols, p.kind, grid, lane));
        if (lane == 0) y[slots[0] * p.rows + row] = z;
        return;
    }
    if (p.kind == 40) {
        for (uint b = 0; b < p.cols / 64; ++b) {
            device const uchar* block = w + b * 36;
            uint sub = lane / 8, j = lane % 8;
            uint packed = block[4 + sub * 8 + j];
            uint a = packed & 15, c = packed >> 4;
            float scale = nv_scale(block[sub]);
            float v0 = signed_mag(e2m1[a & 7], a, 3);
            float v1 = signed_mag(e2m1[c & 7], c, 3);
            uint i = b * 64 + sub * 16 + j;
            for (uint t = 0; t < count; ++t) {
                uint at = offsets[t] + i;
                accum[t] += scale * (v0 * x[at] + v1 * x[at + 8]);
            }
        }
    } else if (p.kind == 20) {
        for (uint b = 0; b < p.cols / 32; ++b) {
            device const uchar* block = w + b * 18;
            uint q = (block[2 + lane % 16] >> (4 * (lane / 16))) & 15;
            float v = h16(block) * iq4nl_values[q];
            for (uint t = 0; t < count; ++t) accum[t] += v * x[offsets[t] + b * 32 + lane];
        }
    } else {
        uint bytes = p.kind == 16 ? 66 : p.kind == 17 ? 74 : p.kind == 18 ? 98 : 82;
        uint j = lane * 8;
        for (uint b = 0; b < p.cols / 256; ++b) {
            device const uchar* block = w + b * bytes;
            ApIQ iq = ap_iq(block, p.kind, lane);
            float part[8];
            for (uint t = 0; t < count; ++t) part[t] = 0.0f;
            for (uint k = 0; k < 8; ++k) {
                uint index = p.kind == 18
                    ? 14336 + uint(block[2 + (j + k) / 4]) * 4 + k % 4
                    : iq.index + k;
                float v = signed_mag(float(grid[index]), iq.signs, k);
                for (uint t = 0; t < count; ++t) part[t] += v * x[offsets[t] + b * 256 + j + k];
            }
            for (uint t = 0; t < count; ++t) accum[t] += iq.scale * part[t];
        }
    }
    for (uint t = 0; t < count; ++t) {
        float z = simd_sum(accum[t]);
        if (lane == 0) y[slots[t] * p.rows + row] = z;
    }
}

kernel void ap_group_situ(device const float* gu [[buffer(0)]],
                         device const float* scales [[buffer(1)]],
                         device float* hidden [[buffer(2)]],
                         uint2 id [[thread_position_in_grid]]) {
    uint j = id.x, e = id.y;
    float g = gu[e * 2304 + j] * scales[e];
    float u = gu[e * 2304 + 1152 + j] * scales[e];
    hidden[e * 1152 + j] = (4.0f * tanh(g / 4.0f) * nx_sigmoid(g)) * (25.0f * tanh(u / 25.0f));
}

kernel void ap_route32(device const float* logits [[buffer(0)]],
                       device const float* bias [[buffer(1)]],
                       device const float* up [[buffer(2)]],
                       device const float* down [[buffer(3)]],
                       device uint* ids [[buffer(4)]],
                       device float* route [[buffer(5)]],
                       device float* us [[buffer(6)]],
                       device float* ds [[buffer(7)]],
                       uint lane [[thread_index_in_simdgroup]]) {
    float4 prob, rank;
    for (uint j = 0; j < 4; ++j) {
        uint i = lane + 32 * j;
        prob[j] = nx_sigmoid(logits[i]);
        rank[j] = prob[j] + bias[i];
    }
    float total = 0.0f;
    float selected[8];
    uint indices[8];
    for (uint e = 0; e < 8; ++e) {
        uint j = 0;
        for (uint k = 1; k < 4; ++k) if (rank[k] > rank[j]) j = k;
        float best = simd_max(rank[j]);
        uint id = simd_min(rank[j] == best ? lane + 32 * j : 128u);
        float p = simd_shuffle(prob[id / 32], ushort(id % 32));
        if (lane == id % 32) rank[id / 32] = -INFINITY;
        indices[e] = id;
        selected[e] = p;
        total += p;
    }
    if (lane != 0) return;
    for (uint e = 0; e < 8; ++e) {
        uint id = indices[e];
        ids[e] = id;
        route[e] = 8.0f * selected[e] / (total + 1e-20f);
        us[e] = up[id];
        ds[e] = down[id];
    }
}

kernel void ap_dense4(device const uchar* w [[buffer(0)]],
                       device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]],
                       constant DenseParams& p [[buffer(3)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint row = 4 * group + sg;
    if (row >= p.rows) return;
    device const uchar* r = w + ulong(row) * p.stride;
    float acc = 0.0f;
    if (p.kind == 8) {
        // Eight lanes cover one 32-weight block. Each lane loads four
        // consecutive activations and two aligned 16-bit packed pairs.
        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        for (uint b = lane / 8; b < p.cols / 32; b += 4) {
            device const ushort* q = reinterpret_cast<device const ushort*>(r + b * 34);
            uint i = lane % 8;
            uint bits = uint(q[1 + 2 * i]) | (uint(q[2 + 2 * i]) << 16);
            acc += float(as_type<half>(q[0])) * dot(float4(as_type<char4>(bits)), x4[b * 8 + i]);
        }
    } else {
        acc = nx_dense_dot(r, x, p.cols, p.kind, lane);
    }
    float sum = simd_sum(acc);
    if (lane == 0) y[row] = sum;
}

// Each 144-byte block stores a shared FP32 base, 16 four-bit subscales,
// and 32 words of signed magnitude indices. The lookup has eight values.
constant float ap_iq2_mag[8] = {8,25,43,0,0,0,0,0};
constant float ap_iq3_mag[8] = {4,12,20,28,36,44,52,62};
inline float4 ap_unpacked4(uint codes, constant float* mag) {
    return float4(
        signed_mag(mag[codes & 7], codes, 3),
        signed_mag(mag[(codes >> 4) & 7], codes, 7),
        signed_mag(mag[(codes >> 8) & 7], codes, 11),
        signed_mag(mag[(codes >> 12) & 7], codes, 15));
}
kernel void ap_repacked_gate(device const uint* weights [[buffer(0)]],
                              device const float4* x [[buffer(1)]],
                              device float* h [[buffer(2)]],
                              constant AllParams& p [[buffer(3)]],
                              device const uint* ids [[buffer(4)]],
                              device const float* scales [[buffer(5)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint3 threads [[threads_per_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint row = threads.x / 32 * group.x + sg, expert = group.y, f = p.rows / 2;
    if (row >= f) return;
    uint stride = p.cols / 256 * 36;
    device const uint* gate = weights + (ulong(ids[expert]) * p.rows + row) * stride;
    device const uint* up = gate + f * stride;
    constant float* mag = p.kind == 18 ? ap_iq3_mag : ap_iq2_mag;
    float2 acc = float2(0.0f);
    for (uint b = 0; b < p.cols / 256; ++b) {
        device const uint* g = gate + b * 36;
        device const uint* u = up + b * 36;
        uint c0 = g[3 + lane], c1 = u[3 + lane];
        uint shift = (lane / 2 % 8) * 4;
        float2 scales = float2(as_type<float>(g[0]), as_type<float>(u[0]))
            * (0.5f + float2((g[1 + lane / 16] >> shift) & 15, (u[1 + lane / 16] >> shift) & 15));
        float4 x0 = x[b * 64 + lane * 2], x1 = x[b * 64 + lane * 2 + 1];
        acc += scales * float2(
            dot(ap_unpacked4(c0, mag), x0) + dot(ap_unpacked4(c0 >> 16, mag), x1),
            dot(ap_unpacked4(c1, mag), x0) + dot(ap_unpacked4(c1 >> 16, mag), x1));
    }
    float g = simd_sum(acc.x) * scales[expert], u = simd_sum(acc.y) * scales[expert];
    if (lane == 0) h[expert * f + row] =
        (4.0f * tanh(g / 4.0f) * nx_sigmoid(g)) * (25.0f * tanh(u / 25.0f));
}

// Fused scheduling path: raw projections remain GPU-resident until attention completes.
struct FaClip { uint width; float limit; float tau; };
kernel void fa_clip(device const float* x [[buffer(0)]],device const float* w [[buffer(1)]],device float* y [[buffer(2)]],constant FaClip& p [[buffer(3)]],uint h [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float ss=0;
    for(uint j=lane;j<p.width;j+=32){uint i=h*p.width+j;float a=x[i]*w[i];ss+=a*a;}
    float scale=min(1.0f,p.limit/(sqrt(simd_sum(ss))+1e-6f))*p.tau;
    for(uint j=lane;j<p.width;j+=32){uint i=h*p.width+j;y[i]=x[i]*w[i]*scale;}
}
kernel void fa_clip_long(device const float* x [[buffer(0)]],device const float* w [[buffer(1)]],device float* y [[buffer(2)]],constant FaClip& p [[buffer(3)]],constant uint& pos [[buffer(4)]],uint h [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float ss=0;
    for(uint j=lane;j<p.width;j+=32){uint i=h*p.width+j;float a=x[i]*w[i];ss+=a*a;}
    float scale=min(1.0f,p.limit/(sqrt(simd_sum(ss))+1e-6f))*(1.0f+0.1f*log(max(1.0f,float(pos+1)/8192.0f)));
    for(uint j=lane;j<p.width;j+=32){uint i=h*p.width+j;y[i]=x[i]*w[i]*scale;}
}
struct FaConv {uint width;uint past;uint taps;uint pos;uint value;};
kernel void fa_conv_cache(device const float* x [[buffer(0)]],device const float* w [[buffer(1)]],device const float* past [[buffer(2)]],device const float* dynamic [[buffer(3)]],device float* cache [[buffer(4)]],constant FaConv& p [[buffer(5)]],uint h [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float a[4];float ss=0;
    for(uint j=0;j<4;j++){
        uint i=h*128+j*32+lane;float z=x[i];
        for(uint lag=0;lag<=p.past;lag++){
            float d=p.taps?dynamic[(i/(p.width/p.taps))*4+lag]:0.0f;
            float v=lag?past[(lag-1)*p.width+i]:x[i];
            z+=v*(w[i*4+3-lag]+d);
        }
        z/=p.taps?3.0f:sqrt(5.0f);a[j]=z;ss+=z*z;
    }
    float sum=simd_sum(ss);
    float s=p.value?1.0f/sqrt(sum/128.0f+1e-6f):min(1.0f,22.6274166f/(sqrt(sum)+1e-6f));
    for(uint j=0;j<4;j++)cache[ulong(p.pos)*p.width+h*128+j*32+lane]=a[j]*s;
}
