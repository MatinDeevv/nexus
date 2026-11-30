#include <metal_stdlib>
#ifndef GX_RING_SLOTS
#define GX_RING_SLOTS 3u
#endif
using namespace metal;
// NEXUS graph kernels. Persistent per-visit rings, GPU depth mixing and controllers.
inline float gx_sum128(float v, threadgroup float *t, uint sg, uint lane) {
    v=simd_sum(v);if(lane==0)t[sg]=v;threadgroup_barrier(mem_flags::mem_threadgroup);
    return t[0]+t[1]+t[2]+t[3];
}
kernel void gx_norm(device const float*x [[buffer(0)]],device const float*w [[buffer(1)]],device float*y [[buffer(2)]],constant uint& weighted [[buffer(3)]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup float t[4];float ss=0;for(uint i=tid;i<2304;i+=128)ss+=x[i]*x[i];float inv=1.0f/sqrt(gx_sum128(ss,t,sg,lane)/2304.0f+1e-6f);
    for(uint i=tid;i<2304;i+=128)y[i]=(x[i]*inv)*(weighted?w[i]:1.0f);
}
#ifdef GX_FUSE_CONTROLLER
kernel void gx_norm_pair(device const float* x [[buffer(0)]], device const float* message [[buffer(1)]],
                         device float* output [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[4];
    device const float* input = row == 0 ? x : message;
    float ss = 0.0f;
    for (uint i = tid; i < 2304; i += 128) ss += input[i] * input[i];
    float inv = 1.0f / sqrt(gx_sum128(ss, scratch, sg, lane) / 2304.0f + 1e-6f);
    for (uint i = tid; i < 2304; i += 128) output[row * 2304 + i] = input[i] * inv;
}
#endif
// Up to four saved normalized depth blocks + the current unnormalized residual.
kernel void gx_depth(device const float*b0 [[buffer(0)]],device const float*b1 [[buffer(1)]],device const float*b2 [[buffer(2)]],device const float*b3 [[buffer(3)]],device const float*cur [[buffer(4)]],device const float*q [[buffer(5)]],device float*out [[buffer(6)]],constant uint& count [[buffer(7)]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup float scores[5];threadgroup float inv;threadgroup float weights[5];
    if(sg<=count){device const float* x=sg==count?cur:sg==0?b0:sg==1?b1:sg==2?b2:b3;float dot=0,ss=0;for(uint i=lane;i<2304;i+=32){float v=x[i];dot+=v*q[i];if(sg==count)ss+=v*v;}dot=simd_sum(dot);ss=simd_sum(ss);if(lane==0){float a=sg==count?1.0f/sqrt(ss/2304.0f+1e-6f):1.0f;scores[sg]=dot*a/48.0f;if(sg==count)inv=a;}}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){float m=scores[0],z=0;for(uint j=1;j<=count;j++)m=max(m,scores[j]);for(uint j=0;j<=count;j++){weights[j]=exp(scores[j]-m);z+=weights[j];}for(uint j=0;j<=count;j++)weights[j]/=z;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<2304;i+=256){float v=0;if(count>0)v+=weights[0]*b0[i];if(count>1)v+=weights[1]*b1[i];if(count>2)v+=weights[2]*b2[i];if(count>3)v+=weights[3]*b3[i];out[i]=v+weights[count]*(cur[i]*inv);}
}
kernel void gx_control(device const float*x [[buffer(0)]],device const float*m [[buffer(1)]],device const float*g [[buffer(2)]],device const float*f [[buffer(3)]],device float*y [[buffer(4)]],uint i [[thread_position_in_grid]]){if(i<2304)y[i]=(1.0f-tanh(f[i]))*x[i]+tanh(g[i])*m[i];}
// Ring holds the raw, pre-convolution activations. Lag 3 is read before overwriting its slot.
struct GxConv {uint width;uint taps;uint value;uint window;};
kernel void gx_kv(device const float*x [[buffer(0)]],device const float*w [[buffer(1)]],device float*ring [[buffer(2)]],device const float*dynamic [[buffer(3)]],device float*cache [[buffer(4)]],constant GxConv&p [[buffer(5)]],constant uint&pos [[buffer(6)]],uint h [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    float a[4];float ss=0;uint past=min(pos,3u);for(uint j=0;j<4;j++){uint i=h*128+j*32+lane;float z=x[i];for(uint lag=0;lag<=past;lag++){float d=p.taps?dynamic[(i/(p.width/p.taps))*4+lag]:0.0f;float v=lag?ring[((pos-lag)%GX_RING_SLOTS)*p.width+i]:x[i];z+=v*(w[i*4+3-lag]+d);}ring[(pos%GX_RING_SLOTS)*p.width+i]=x[i];z/=p.taps?3.0f:sqrt(5.0f);a[j]=z;ss+=z*z;}
    float sum=simd_sum(ss);float s=p.value?1.0f/sqrt(sum/128.0f+1e-6f):min(1.0f,22.6274166f/(sqrt(sum)+1e-6f));for(uint j=0;j<4;j++)cache[ulong(p.window ? pos%1025u : pos)*p.width+h*128+j*32+lane]=a[j]*s;
}
kernel void gx_post(device const float*x [[buffer(0)]],device const float*w [[buffer(1)]],device float*ring [[buffer(2)]],device const float*res [[buffer(3)]],device float*y [[buffer(4)]],constant uint&pos [[buffer(5)]],constant uint&add_res [[buffer(6)]],uint i [[thread_position_in_grid]]){if(i>=2304)return;float z=x[i];for(uint lag=0;lag<=min(pos,3u);lag++){float v=lag?ring[((pos-lag)%GX_RING_SLOTS)*2304+i]:x[i];z+=v*w[i*4+3-lag];}ring[(pos%GX_RING_SLOTS)*2304+i]=x[i];y[i]=z/sqrt(5.0f)+(add_res?res[i]:0.0f);}

// Fused rank-64 gain/forget GEMV + residual. 4 independent rows per group.
kernel void gx_control_rank64(device const float*x [[buffer(0)]],device const float*m [[buffer(1)]],device const float*z [[buffer(2)]],device const float*gain [[buffer(3)]],device const float*forget [[buffer(4)]],device float*y [[buffer(5)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    uint row=group*4+sg;
    if(row>=2304)return;
    uint j=row*64+lane;
    float a=gain[j]*z[lane]+gain[j+32]*z[lane+32];
    float b=forget[j]*z[lane]+forget[j+32]*z[lane+32];
    a=simd_sum(a); b=simd_sum(b);
    if(lane==0)y[row]=(1.0f-tanh(b))*x[row]+tanh(a)*m[row];
}
