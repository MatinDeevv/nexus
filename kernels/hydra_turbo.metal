// Four independent SIMD groups per threadgroup; each SIMD computes one row.
// Source tensors remain packed; only the selected expert rows are read.
kernel void hydra_dense_4rows(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],device float* y [[buffer(2)]],constant DenseParams& p [[buffer(3)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    uint row=4*group+sg;if(row>=p.rows)return;
    device const uchar* r=w+ulong(row)*p.stride;float sum=0;
    for(uint i=lane;i<p.cols;i+=32)sum+=dense_value(r,i,p.kind)*x[i];
    sum=simd_sum(sum);if(lane==0)y[row]=sum;
}
kernel void hydra_expert_indexed_4rows(device const uchar* weights [[buffer(0)]],device const float* x [[buffer(1)]],device float* y [[buffer(2)]],constant AllParams& p [[buffer(3)]],device const uchar* grid [[buffer(4)]],device const uint* ids [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    uint row=4*group.x+sg,e=group.y;if(row>=p.rows)return;
    device const uchar* w=weights+(ulong(ids[e])*p.rows+row)*p.row_bytes;
    device const float* v=x+(p.shared_input?0:e*p.cols);float acc=0;
    for(uint i=lane;i<p.cols;i+=32)acc+=all_value(w,i,p.kind,grid)*v[i];
    float sum=simd_sum(acc);if(lane==0)y[e*p.rows+row]=sum;
}
