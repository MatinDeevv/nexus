// Codebook offsets match install.sh. Existing IQ2_XXS and NVFP4 code is reused.
constant float iq4nl_values[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
inline uint read16(device const uchar* p) { return uint(p[0]) | (uint(p[1])<<8); }
inline uint read32(device const uchar* p) { return read16(p) | (read16(p+2)<<16); }
inline float h16(device const uchar* p) { return float(as_type<half>(ushort(read16(p)))); }
inline uint even_sign(uint s) { return s | ((popcount(s)&1)<<7); }
inline float signed_mag(float v,uint s,uint j) { return ((s>>j)&1) ? -v : v; }
inline float all_value(device const uchar* w,uint i,uint kind,device const uchar* grid) {
    if(kind==16) return iq_value(w,i,grid);
    if(kind==40) return nv_value(w,i);
    if(kind==20) {device const uchar* p=w+(i/32)*18; uint j=i%32;uint q=(p[2+j%16]>>(4*(j/16)))&15;return h16(p)*iq4nl_values[q];}
    if(kind==17) {device const uchar* p=w+(i/256)*74;uint j=i%256,g=j/8,k=j%8;
        uint q=read16(p+2+2*g);uint sc=(p[66+j/32]>>(4*((j%32)/16)))&15;
        return signed_mag(h16(p)*(0.5f+float(sc))*0.25f*float(grid[2048+(q&511)*8+k]),even_sign(q>>9),k);}
    if(kind==22) {device const uchar* p=w+(i/256)*82;uint j=i%256,g=j/8,k=j%8;
        uint q=uint(p[2+g]) | (((uint(p[66+g/4])>>(2*(g%4)))&3)<<8);
        uint sc=(p[74+j/32]>>(4*((j%32)/16)))&15;
        return signed_mag(h16(p)*(0.5f+float(sc))*0.25f*float(grid[6144+q*8+k]),p[34+g],k);}
    if(kind==18) {device const uchar* p=w+(i/256)*98;uint j=i%256,k=j%8;
        uint a=read32(p+66+4*(j/32));uint s=even_sign((a>>(7*((j%32)/8)))&127);
        return signed_mag(h16(p)*(0.5f+float(a>>28))*0.5f*float(grid[14336+uint(p[2+j/4])*4+j%4]),s,k);}
    return as_type<float>(0x7fc00000u);
}
struct AllParams {uint cols;uint rows;uint row_bytes;uint kind;uint shared_input;};
kernel void expert_all_batch(device const uchar* weights [[buffer(0)]],device const float* x [[buffer(1)]],device float* y [[buffer(2)]],constant AllParams& p [[buffer(3)]],device const uchar* grid [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint row=group.x,e=group.y;device const uchar* w=weights+(e*p.rows+row)*p.row_bytes;
    device const float* v=x+(p.shared_input?0:e*p.cols);float acc=0;
    for(uint i=lane;i<p.cols;i+=32) acc+=all_value(w,i,p.kind,grid)*v[i];
    float sum=simd_sum(acc);if(lane==0)y[e*p.rows+row]=sum;
}
