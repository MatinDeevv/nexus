// Appended after the existing quantization and Turbo kernels.
// Selection bias affects the ranking only; normalization uses original sigmoid probabilities.
inline float nx_sigmoid(float x) { float t=exp(-abs(x)); return x>=0.0f ? 1.0f/(1.0f+t) : t/(1.0f+t); }
kernel void nx_route(device const float* logits [[buffer(0)]],device const float* bias [[buffer(1)]],device const float* up [[buffer(2)]],device const float* down [[buffer(3)]],device uint* ids [[buffer(4)]],device float* route [[buffer(5)]],device float* us [[buffer(6)]],device float* ds [[buffer(7)]],uint tid [[thread_position_in_grid]]) {
    if(tid!=0)return;
    float prob[128]; float rank[128];
    for(uint i=0;i<128;i++){prob[i]=nx_sigmoid(logits[i]);rank[i]=prob[i]+bias[i];}
    float total=0.0f;
    for(uint e=0;e<8;e++){uint best=0;float score=-3.402823e38f;for(uint i=0;i<128;i++){if(rank[i]>score){score=rank[i];best=i;}}rank[best]=-3.402823e38f;ids[e]=best;total+=prob[best];}
    for(uint e=0;e<8;e++){uint i=ids[e];route[e]=8.0f*prob[i]/(total+1e-20f);us[e]=up[i];ds[e]=down[i];}
}
// Block-local dot products: assign one complete 8-value IQ codebook group
// to each lane. Decode block scale, signs and grid index once rather than per element.
inline float nx_expert_dot(device const uchar* w,device const float* x,uint cols,uint kind,device const uchar* grid,uint lane){
    float acc=0.0f;
    if(kind==40){
        for(uint b=0;b<cols/64;b++){device const uchar* p=w+b*36;uint group=lane/8,j=lane%8;uint packed=p[4+group*8+j];uint a=packed&15,c=packed>>4;float scale=nv_scale(p[group]);uint i=b*64+group*16+j;float v0=e2m1[a&7]*(a&8?-1.0f:1.0f),v1=e2m1[c&7]*(c&8?-1.0f:1.0f);acc+=scale*(v0*x[i]+v1*x[i+8]);}
        return acc;
    }
    if(kind==20){for(uint b=0;b<cols/32;b++){device const uchar* p=w+b*18;uint q=(p[2+lane%16]>>(4*(lane/16)))&15;acc+=h16(p)*iq4nl_values[q]*x[b*32+lane];}return acc;}
    if(kind!=16&&kind!=17&&kind!=18&&kind!=22)return as_type<float>(0x7fc00000u);
    uint bytes=kind==16?66:kind==17?74:kind==18?98:82;
    for(uint b=0;b<cols/256;b++){
        device const uchar* p=w+b*bytes;uint j=lane*8,signs=0,index=0;float scale=h16(p);
        if(kind==16){device const uchar* q=p+2+(j/32)*8;uint a=read32(q+4);signs=even_sign((a>>(7*(lane%4)))&127);index=uint(q[lane%4])*8;scale*=(0.5f+float(a>>28))*0.25f;}
        else if(kind==17){uint q=read16(p+2+2*lane);signs=even_sign(q>>9);index=2048+(q&511)*8;uint sc=(p[66+j/32]>>(4*((j%32)/16)))&15;scale*=(0.5f+float(sc))*0.25f;}
        else if(kind==22){uint q=uint(p[2+lane])|(((uint(p[66+lane/4])>>(2*(lane%4)))&3)<<8);signs=p[34+lane];index=6144+q*8;uint sc=(p[74+j/32]>>(4*((j%32)/16)))&15;scale*=(0.5f+float(sc))*0.25f;}
        else {uint a=read32(p+66+4*(j/32));signs=even_sign((a>>(7*(lane%4)))&127);scale*=(0.5f+float(a>>28))*0.5f;}
        float part=0.0f;for(uint k=0;k<8;k++){uint gidx=kind==18?14336+uint(p[2+(j+k)/4])*4+(j+k)%4:index+k;part+=signed_mag(float(grid[gidx]),signs,k)*x[b*256+j+k];}acc+=scale*part;
    }return acc;
}
kernel void nx_expert_block4(device const uchar* weights [[buffer(0)]],device const float* x [[buffer(1)]],device float* y [[buffer(2)]],constant AllParams& p [[buffer(3)]],device const uchar* grid [[buffer(4)]],device const uint* ids [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    uint row=4*group.x+sg,e=group.y;if(row>=p.rows)return;
    device const uchar* w=weights+(ulong(ids[e])*p.rows+row)*p.row_bytes;device const float* v=x+(p.shared_input?0:e*p.cols);
    float z=simd_sum(nx_expert_dot(w,v,p.cols,p.kind,grid,lane));if(lane==0)y[e*p.rows+row]=z;
}
// Hoist K-quant scale and minimum decoding out of the scalar-index loop.
inline float nx_dense_dot(device const uchar* w,device const float* x,uint cols,uint kind,uint lane){
    float acc=0.0f;
    if(kind==12||kind==13){uint bytes=kind==12?144:176;for(uint b=0;b<cols/256;b++){device const uchar* p=w+b*bytes;device const uchar* qs=p+(kind==12?16:48);float d=h16(p),dm=h16(p+2);uint high=kind==13?p[16+lane]:0;for(uint g=0;g<8;g++){uint q=(qs[(g/2)*32+lane]>>(4*(g%2)))&15;if(kind==13)q|=((high>>g)&1)<<4;acc+=(d*float(k_scale(p+4,g)*q)-dm*float(k_min(p+4,g)))*x[b*256+g*32+lane];}}return acc;}
    if(kind==14){for(uint b=0;b<cols/256;b++){device const uchar* p=w+b*210;float d=h16(p+208);for(uint h=0;h<2;h++){uint hi=p[128+h*32+lane];for(uint q=0;q<4;q++){uint lo=(p[h*64+(q%2)*32+lane]>>(4*(q/2)))&15;int v=int(lo|(((hi>>(2*q))&3)<<4))-32;int sc=int(as_type<char>(p[192+h*8+q*2+lane/16]));acc+=d*float(sc*v)*x[b*256+h*128+q*32+lane];}}}return acc;}
    for(uint i=lane;i<cols;i+=32)acc+=dense_value(w,i,kind)*x[i];return acc;
}
kernel void nx_dense_block4(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],device float* y [[buffer(2)]],constant DenseParams& p [[buffer(3)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    uint row=4*group+sg;if(row>=p.rows)return;device const uchar* r=w+ulong(row)*p.stride;float z=simd_sum(nx_dense_dot(r,x,p.cols,p.kind,lane));if(lane==0)y[row]=z;
}
// Four SIMD groups each compute a pair of gate/up rows and consume them immediately.
// No 8 x 2304 gate/up intermediate, and no separate activation dispatch.
kernel void nx_gate_situ(device const uchar* weights [[buffer(0)]],device const float* x [[buffer(1)]],device float* h [[buffer(2)]],constant AllParams& p [[buffer(3)]],device const uchar* grid [[buffer(4)]],device const uint* ids [[buffer(5)]],device const float* scales [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    uint j=4*group.x+sg,e=group.y,f=p.rows/2;if(j>=f)return;
    ulong base=ulong(ids[e])*p.rows;
    device const uchar* wg=weights+(base+j)*p.row_bytes;
    device const uchar* wu=weights+(base+j+f)*p.row_bytes;
    float g=nx_expert_dot(wg,x,p.cols,p.kind,grid,lane),u=nx_expert_dot(wu,x,p.cols,p.kind,grid,lane);
    g=simd_sum(g)*scales[e];u=simd_sum(u)*scales[e];
    if(lane==0)h[e*f+j]=(4.0f*tanh(g/4.0f)*nx_sigmoid(g))*(25.0f*tanh(u/25.0f));
}
// Each SIMD handles one head and one tile of up to 32 cached keys.
// Stable streaming log-sum-exp. Each lane owns four V channels.
struct NxAttn {uint n;uint heads;uint kv;uint extent;uint tiles;};
template<bool Window>
inline void nx_tile_body(device const float* keys, device const float* values, device const float* q,
                         device const float* rel, device const float* bias, device float* partial,
                         constant NxAttn& p, uint2 group, uint lane) {
    uint h=group.x,tile=group.y,kh=h/(p.heads/p.kv);
    uint first=Window && p.n>1024 ? p.n-1024 : 0;
    uint begin=first+tile*32,end=min(begin+32,p.n);
    float m=0.0f,z=0.0f;float4 a=float4(0.0f);
    float4 qv=float4(q[h*128+lane],q[h*128+lane+32],q[h*128+lane+64],q[h*128+lane+96]);
    for(uint i=begin;i<end;i++){
        ulong base=(ulong(Window ? i%1025u : i)*p.kv+kh)*128;
        float4 k=float4(keys[base+lane],keys[base+lane+32],keys[base+lane+64],keys[base+lane+96]);
        float score=simd_sum(dot(qv,k))*0.08838834764831844f;
        uint dist=p.n-1-i;
        float rb=0.0f;if(lane<16&&dist<p.extent)rb=rel[h*16+lane]*bias[dist*16+lane];
        score+=simd_sum(rb);
        float nm=i==begin?score:max(m,score),old=i==begin?0.0f:exp(m-nm),w=i==begin?1.0f:exp(score-nm);
        float4 v=float4(values[base+lane],values[base+lane+32],values[base+lane+64],values[base+lane+96]);
        a=a*old+w*v;z=z*old+w;m=nm;
    }
    ulong o=(ulong(h)*p.tiles+tile)*130;
    if(lane==0){partial[o]=m;partial[o+1]=z;}
    partial[o+2+lane]=a.x;partial[o+2+lane+32]=a.y;partial[o+2+lane+64]=a.z;partial[o+2+lane+96]=a.w;
}

kernel void nx_attn_tile(device const float* keys [[buffer(0)]],device const float* values [[buffer(1)]],device const float* q [[buffer(2)]],device const float* rel [[buffer(3)]],device const float* bias [[buffer(4)]],device float* partial [[buffer(5)]],constant NxAttn& p [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    nx_tile_body<false>(keys,values,q,rel,bias,partial,p,group,lane);
}
kernel void gx_window_tile(device const float* keys [[buffer(0)]],device const float* values [[buffer(1)]],device const float* q [[buffer(2)]],device const float* rel [[buffer(3)]],device const float* bias [[buffer(4)]],device float* partial [[buffer(5)]],constant NxAttn& p [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    nx_tile_body<true>(keys,values,q,rel,bias,partial,p,group,lane);
}
// Merge tile sufficient statistics and the single learned sink (zero value).
// Gate is applied in the same kernel, avoiding another intermediate.
kernel void nx_attn_merge(device const float* partial [[buffer(0)]],device const float* sink [[buffer(1)]],device const float* gate [[buffer(2)]],device float* out [[buffer(3)]],constant NxAttn& p [[buffer(4)]],uint h [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float m=sink[h],z=1.0f;float4 a=float4(0.0f);
    for(uint t=0;t<p.tiles;t++){
        ulong o=(ulong(h)*p.tiles+t)*130;
        float tm=partial[o],nm=max(m,tm),old=exp(m-nm),w=exp(tm-nm);
        float4 v=float4(partial[o+2+lane],partial[o+2+lane+32],partial[o+2+lane+64],partial[o+2+lane+96]);
        a=a*old+w*v;z=z*old+w*partial[o+1];m=nm;
    }
    uint j=h*128+lane;
    out[j]=(a.x/z)*nx_sigmoid(gate[j]);out[j+32]=(a.y/z)*nx_sigmoid(gate[j+32]);out[j+64]=(a.z/z)*nx_sigmoid(gate[j+64]);out[j+96]=(a.w/z)*nx_sigmoid(gate[j+96]);
}
// Multi-vector quantized matmul: decode each packed weight once for up to 8 queries.
struct NxMulti {uint cols;uint rows;uint stride;uint kind;uint count;};
kernel void nx_dense_multi(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],device float* y [[buffer(2)]],constant NxMulti& p [[buffer(3)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    uint row=4*group+sg;if(row>=p.rows)return;
    device const uchar* r=w+ulong(row)*p.stride;
    float a[8];for(uint t=0;t<8;t++)a[t]=0.0f;
    for(uint i=lane;i<p.cols;i+=32){float v=dense_value(r,i,p.kind);for(uint t=0;t<p.count;t++)a[t]+=v*x[ulong(t)*p.cols+i];}
    for(uint t=0;t<p.count;t++){float z=simd_sum(a[t]);if(lane==0)y[ulong(t)*p.rows+row]=z;}
}
