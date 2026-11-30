// Appended to the validated phase-3 shader source.
struct BatchParams { uint cols; uint rows; uint row_bytes; uint kind; uint shared_input; };
kernel void expert_batch(device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]], device float* y [[buffer(2)]],
    constant BatchParams& p [[buffer(3)]], device const uchar* grid [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=group.x, expert=group.y;
    device const uchar* w=weights+(expert*p.rows+row)*p.row_bytes;
    device const float* v=x+(p.shared_input ? 0 : expert*p.cols);
    float acc=0;
    for(uint i=lane;i<p.cols;i+=32) {
        acc+=(p.kind==40 ? nv_value(w,i):iq_value(w,i,grid))*v[i];
    }
    float sum=simd_sum(acc);
    if(lane==0) y[expert*p.rows+row]=sum;
}
// GGUF fused gate-up rows are contiguous halves in the reference graph.
kernel void situ_batch(device const float* gu [[buffer(0)]],
    device const float* scales [[buffer(1)]], device float* hidden [[buffer(2)]],
    uint2 id [[thread_position_in_grid]]) {
    uint j=id.x, e=id.y;
    float g=gu[e*2304+j]*scales[e];
    float u=gu[e*2304+1152+j]*scales[e];
    hidden[e*1152+j]=(4.0f*tanh(g/4.0f)/(1.0f+exp(-g)))*(25.0f*tanh(u/25.0f));
}
kernel void combine_experts(device const float* down [[buffer(0)]],
    device const float* scales [[buffer(1)]], device const float* route [[buffer(2)]],
    device float* out [[buffer(3)]], uint j [[thread_position_in_grid]]) {
    float acc=0;
    for(uint e=0;e<8;e++) acc+=down[e*2304+j]*scales[e]*route[e];
    out[j]=acc;
}
