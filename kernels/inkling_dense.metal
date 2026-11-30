// Additional packed formats for embedding and dense projections.
inline uint k_scale(device const uchar* s,uint g) {return g<4 ? (s[g]&63) : ((s[g+4]&15)|((s[g-4]>>6)<<4));}
inline uint k_min(device const uchar* s,uint g) {return g<4 ? (s[g+4]&63) : ((s[g+4]>>4)|((s[g]>>6)<<4));}
inline float dense_value(device const uchar* w,uint i,uint kind) {
    if(kind==0) return as_type<float>(read32(w+4*i));
    if(kind==1) return h16(w+2*i);
    if(kind==30) return as_type<float>(read16(w+2*i)<<16);
    if(kind==8) {device const uchar* p=w+(i/32)*34;return h16(p)*float(as_type<char>(p[2+i%32]));}
    if(kind==12 || kind==13) {
        uint j=i%256,g=j/32;device const uchar* p=w+(i/256)*(kind==12?144:176);
        device const uchar* qs=p+(kind==12?16:48);
        uint q=(qs[(g/2)*32+j%32]>>(4*(g%2)))&15;
        if(kind==13) q|=((uint(p[16+j%32])>>g)&1)<<4;
        return h16(p)*float(k_scale(p+4,g)*q)-h16(p+2)*float(k_min(p+4,g));
    }
    if(kind==14) {
        uint j=i%256,halfblock=j/128,t=j%128,quarter=t/32,l=t%32;
        device const uchar* p=w+(i/256)*210;
        uint lo=p[halfblock*64+(quarter%2)*32+l];
        lo=(lo>>(4*(quarter/2)))&15;
        uint hi=(p[128+halfblock*32+l]>>(2*quarter))&3;
        int q=int(lo|(hi<<4))-32;
        int sc=int(as_type<char>(p[192+halfblock*8+quarter*2+l/16]));
        return h16(p+208)*float(sc*q);
    }
    return as_type<float>(0x7fc00000u);
}
struct DenseParams {uint cols;uint rows;uint stride;uint kind;};
kernel void hydra_dense(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],device float* y [[buffer(2)]],constant DenseParams& p [[buffer(3)]],uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    device const uchar* r=w+row*p.stride;
    float sum=0;
    for(uint i=lane;i<p.cols;i+=32) sum+=dense_value(r,i,p.kind)*x[i];
    sum=simd_sum(sum);if(lane==0)y[row]=sum;
}
