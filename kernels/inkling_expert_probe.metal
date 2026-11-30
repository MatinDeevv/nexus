#include <metal_stdlib>
using namespace metal;
constant float e2m1[8] = {0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0};
inline float nv_scale(uchar x) {
    if (x == 0 || x == 127) return 0.0f;
    int e = (x >> 3) & 15; int m = x & 7;
    return e == 0 ? ldexp(float(m), -9) : ldexp(1.0f + float(m)/8.0f, e-7);
}
inline float nv_value(device const uchar* w, uint i) {
    device const uchar* p = w + (i/64)*36;
    uint j=i%64, s=j/16, k=j%16;
    uint c=(p[4+s*8+(k%8)] >> ((k/8)*4)) & 15;
    return nv_scale(p[s])*e2m1[c&7]*(c&8 ? -1.0f:1.0f);
}
inline float iq_value(device const uchar* w, uint i, device const uchar* grid) {
    device const uchar* p=w+(i/256)*66;
    float d=float(as_type<half>(ushort(uint(p[0]) | (uint(p[1])<<8))));
    uint j=i%256, g=j/32, l=(j%32)/8, k=j%8;
    device const uchar* q=p+2+g*8;
    uint a=uint(q[4]) | (uint(q[5])<<8) | (uint(q[6])<<16) | (uint(q[7])<<24);
    uint sign7=(a>>(7*l))&127;
    uint signs=sign7 | ((popcount(sign7)&1)<<7);
    return d*(0.5f+float(a>>28))*0.25f*float(grid[uint(q[l])*8+k])*((signs>>k)&1 ? -1.0f:1.0f);
}
struct Params { uint cols; uint row_bytes; uint kind; };
kernel void expert_matvec(device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]], device float* y [[buffer(2)]],
    constant Params& p [[buffer(3)]], device const uchar* grid [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const uchar* w=weights+row*p.row_bytes;
    float acc=0;
    for(uint i=lane;i<p.cols;i+=32) {
        float v=p.kind==40 ? nv_value(w,i):iq_value(w,i,grid);
        acc+=v*x[i];
    }
    float sum=simd_sum(acc);
    if(lane==0) y[row]=sum;
}
