#[path = "../inkling_gguf.rs"]
mod inkling_gguf;
use anyhow::{anyhow, ensure, Context, Result};
use inkling_gguf::Gguf;
use metal::*;
use std::{env,path::Path,time::Instant};
const GRID:&[u8;15360]=include_bytes!("../../kernels/all_iq_grids.bin");
const IQ4:[f32;16]=[-127.,-104.,-83.,-65.,-49.,-35.,-22.,-10.,1.,13.,25.,38.,53.,69.,89.,113.];
const FP4:[f32;8]=[0.,0.5,1.,1.5,2.,3.,4.,6.];
fn half(h:u16)->f32 {
    let s=if h&32768==0 {1.} else {-1.}; let e=((h>>10)&31) as i32;let m=(h&1023) as f32;
    match e {0=>s*m*2f32.powi(-24),31=>if m==0. {s*f32::INFINITY}else{f32::NAN},_=>s*(1.+m/1024.)*2f32.powi(e-15)}
}
fn ue4m3(v:u8)->f32 {
    if v==0||v==127 {return 0.;} let e=((v>>3)&15) as i32;let m=(v&7) as f32;
    if e==0 {m*2f32.powi(-9)} else {(1.+m/8.)*2f32.powi(e-7)}
}
fn nv_block(p:&[u8])->[f32;64] {
    let mut out=[0.;64];
    for s in 0..4 {let d=ue4m3(p[s]);for j in 0..8 {let b=p[4+s*8+j];for h in 0..2 {let c=(b>>(4*h))&15;out[s*16+j+8*h]=d*FP4[(c&7)as usize]*if c&8==0{1.}else{-1.};}}}
    out
}
fn iq_block(p:&[u8])->[f32;256] {
    let mut out=[0.;256];let d=half(u16::from_le_bytes([p[0],p[1]]));
    for g in 0..8 {let q=&p[2+g*8..10+g*8];let a=u32::from_le_bytes(q[4..8].try_into().unwrap());let scale=d*(0.5+(a>>28)as f32)*0.25;
        for l in 0..4 {let s=(a>>(7*l))&127;let signs=s|((s.count_ones()&1)<<7);for j in 0..8 {out[g*32+l*8+j]=scale*GRID[q[l]as usize*8+j]as f32*if signs&(1<<j)==0 {1.}else{-1.};}}
    }out
}
fn layout(kind:u32)->Result<(usize,usize)> {Ok(match kind {16=>(256,66),17=>(256,74),18=>(256,98),20=>(32,18),22=>(256,82),40=>(64,36),_=>anyhow::bail!("unsupported expert type {kind}")})}
fn h16(p:&[u8])->f32 {half(u16::from_le_bytes([p[0],p[1]]))}
fn sign7(s:u32)->u32{s|((s.count_ones()&1)<<7)}
fn signed(x:f32,s:u32,i:usize)->f32{if s&(1<<i)==0{x}else{-x}}
fn decode(p:&[u8],kind:u32)->Vec<f32>{
    match kind {
        16=>iq_block(p).to_vec(),40=>nv_block(p).to_vec(),
        20=>(0..32).map(|j|h16(p)*IQ4[((p[2+j%16]>>(4*(j/16)))&15)as usize]).collect(),
        17|22|18=>{
            let d=h16(p);let mut out=vec![0.;256];
            for g in 0..32 {let i=g*8;match kind {
                17=>{let q=u16::from_le_bytes([p[2+2*g],p[3+2*g]])as usize;let sc=(p[66+i/32]>>(4*((i%32)/16)))&15;let scale=d*(0.5+sc as f32)*0.25;
                    for j in 0..8 {out[i+j]=signed(scale*GRID[2048+(q&511)*8+j]as f32,sign7((q>>9)as u32),j);}},
                22=>{let q=p[2+g]as usize|((((p[66+g/4]>>(2*(g%4)))&3)as usize)<<8);let sc=(p[74+i/32]>>(4*((i%32)/16)))&15;let scale=d*(0.5+sc as f32)*0.25;
                    for j in 0..8 {out[i+j]=signed(scale*GRID[6144+q*8+j]as f32,p[34+g]as u32,j);}},
                18=>{let a=u32::from_le_bytes(p[66+4*(i/32)..70+4*(i/32)].try_into().unwrap());let s=sign7((a>>(7*(g%4)))&127);let scale=d*(0.5+(a>>28)as f32)*0.5;
                    for j in 0..8 {let k=i+j;out[k]=signed(scale*GRID[14336+p[2+k/4]as usize*4+k%4]as f32,s,j);}},_=>unreachable!()}}
            out
        },_=>unreachable!()
    }
}
fn cpu(w:&[u8],x:&[f32],kind:u32,rows:usize,stride:usize)->Vec<f32>{
    let (n,b)=layout(kind).expect("validated expert type");
    (0..rows).map(|r|{let mut sum=0.0f64;for (k,p) in w[r*stride..(r+1)*stride].chunks_exact(b).enumerate(){let vals=decode(p,kind);for j in 0..n {sum+=vals[j]as f64*x[k*n+j]as f64;}}sum as f32}).collect()
}
const D:usize=2304;
const F:usize=1152;
const E:usize=128;
const K:usize=8;
fn sigmoid(x:f32)->f32 { if x>=0. {1./(1.+(-x).exp())} else {let t=x.exp();t/(1.+t)} }
fn situ(g:f32,u:f32)->f32 { 4.*(g/4.).tanh()*sigmoid(g)*25.*(u/25.).tanh() }
fn route(logits:&[f32],bias:&[f32])->Result<Vec<(usize,f32)>> {
    ensure!(logits.len()==E&&bias.len()==E,"wrong router shape");
    ensure!(logits.iter().chain(bias).all(|x|x.is_finite()),"nonfinite router input");
    let probs:Vec<_>=logits.iter().map(|&x|sigmoid(x)).collect();
    let mut ids:Vec<_>=(0..E).collect();
    ids.sort_by(|&a,&b|(probs[b]+bias[b]).total_cmp(&(probs[a]+bias[a])).then(a.cmp(&b)));
    ids.truncate(K);let denom=ids.iter().map(|&i|probs[i]).sum::<f32>()+1e-20;
    Ok(ids.into_iter().map(|i|(i,8.*probs[i]/denom)).collect())
}
fn floats(g:&Gguf,name:&str,dims:&[u64])->Result<Vec<f32>> {
    let t=g.tensors.get(name).with_context(||format!("missing {name}"))?;
    ensure!(t.kind==0&&t.dims==dims,"expected F32 {name} with dimensions {dims:?}");
    let count=dims.iter().try_fold(1usize,|a,&b|a.checked_mul(usize::try_from(b).ok()?)).context("element count overflow")?;
    let n=count.checked_mul(4).context("byte count overflow")?;
    ensure!(n<=t.span,"truncated {name}");
    let out:Vec<_>=g.bytes[t.offset..t.offset+n].chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();
    ensure!(out.iter().all(|x|x.is_finite()),"nonfinite {name}");Ok(out)
}
fn scales(g:&Gguf,name:&str)->Result<Vec<f32>> {
    if g.tensors.contains_key(name) {floats(g,name,&[E as u64])} else {Ok(vec![1.;E])}
}
struct Packed { bytes:Vec<u8>, rows:usize,cols:usize,stride:usize,kind:u32 }
impl Packed {
    fn load(g:&Gguf,name:&str,cols:usize,rows:usize,ids:&[(usize,f32)])->Result<Self> {
        let t=g.tensors.get(name).with_context(||format!("missing {name}"))?;
        ensure!(t.dims==[cols as u64,rows as u64,E as u64],"wrong shape {name}: {:?}",t.dims);
        let (n,b)=layout(t.kind)?;
        ensure!(cols%n==0,"unaligned row");let stride=cols/n*b;let size=rows*stride;
        ensure!(size*E<=t.span,"truncated {name}");let mut bytes=Vec::with_capacity(size*K);
        for &(i,_) in ids {ensure!(i<E,"invalid expert");let start=t.offset+i*size;bytes.extend_from_slice(&g.bytes[start..start+size]);}
        Ok(Self{bytes,rows,cols,stride,kind:t.kind})
    }
    fn expert(&self,e:usize)->&[u8] {let n=self.rows*self.stride;&self.bytes[e*n..(e+1)*n]}
    fn params(&self,shared:bool)->[u32;5] {[self.cols as u32,self.rows as u32,self.stride as u32,self.kind,shared as u32]}
}
fn buffer<T>(dev:&DeviceRef,data:&[T])->Buffer {dev.new_buffer_with_data(data.as_ptr().cast(),std::mem::size_of_val(data) as u64,MTLResourceOptions::StorageModeShared)}
fn scratch(dev:&DeviceRef,n:usize)->Buffer {dev.new_buffer((n*4)as u64,MTLResourceOptions::StorageModeShared)}
fn pipeline(dev:&DeviceRef,lib:&LibraryRef,name:&str)->Result<ComputePipelineState> {
    let f=lib.get_function(name,None).map_err(|e|anyhow!("{name}: {e}"))?;
    dev.new_compute_pipeline_state_with_function(&f).map_err(|e|anyhow!("{name}: {e}"))
}
fn encode(cmd:&CommandBufferRef,p:&ComputePipelineStateRef,bufs:&[&Buffer],grid:MTLSize,groups:bool) {
    let enc=cmd.new_compute_command_encoder();enc.set_compute_pipeline_state(p);
    for(i,b) in bufs.iter().enumerate(){enc.set_buffer(i as u64,Some(*b),0);}
    let threads=MTLSize::new(32,1,1);
    if groups{enc.dispatch_thread_groups(grid,threads);}else{enc.dispatch_threads(grid,threads);}
    enc.end_encoding();
}
fn compare(got:&[f32],want:&[f32])->Result<(f64,f64)> {
    ensure!(got.len()==want.len(),"wrong output length");let(mut sq,mut base,mut max)=(0f64,0f64,0f64);
    for (&a,&b) in got.iter().zip(want){ensure!(a.is_finite()&&b.is_finite(),"nonfinite output");let e=(a as f64-b as f64).abs();max=max.max(e);sq+=e*e;base+=(b as f64).powi(2);}
    let rel=(sq/base.max(1e-30)).sqrt();ensure!(rel<2e-4,"MoE numerical mismatch rel={rel}, max={max}");Ok((max,rel))
}
// Drain autoreleased Objective-C command objects between physical layers.
#[link(name="objc")]
unsafe extern "C" {fn objc_autoreleasePoolPush()->*mut std::ffi::c_void;fn objc_autoreleasePoolPop(p:*mut std::ffi::c_void);}
struct AutoreleasePool(*mut std::ffi::c_void);
impl AutoreleasePool {fn new()->Self{Self(unsafe{objc_autoreleasePoolPush()})}}
impl Drop for AutoreleasePool {fn drop(&mut self){unsafe{objc_autoreleasePoolPop(self.0)}}}
fn check_oracle(g:&Gguf,path:&str,dev:&DeviceRef,q:&CommandQueueRef,mv:&ComputePipelineStateRef)->Result<()> {
    let _pool=AutoreleasePool::new();
    let doc:serde_json::Value=serde_json::from_reader(std::fs::File::open(path)?)?;
    let fixtures=doc.as_array().context("invalid oracle")?;
    let mut types=std::collections::BTreeSet::new();
    for item in fixtures {
        let name=item["name"].as_str().context("missing oracle name")?;let t=g.tensors.get(name).context("oracle tensor missing")?;
        let cols=t.dims[0]as usize;let rows=4usize;let (n,b)=layout(t.kind)?;ensure!(cols%n==0&&t.dims.len()>=2&&t.dims[1]>=rows as u64,"invalid oracle shape");let stride=cols/n*b;
        ensure!(stride*rows<=t.span,"oracle tensor truncated");let w=&g.bytes[t.offset..t.offset+stride*rows];
        let x:Vec<f32>=(0..cols).map(|i|((i*17%101)as f32-50.)/50.).collect();
        let want:Vec<f32>=item["expected"].as_array().context("missing oracle outputs")?.iter().map(|v|v.as_f64().map(|f|f as f32).context("bad oracle value")).collect::<Result<_>>()?;
        let actual=cpu(w,&x,t.kind,rows,stride);let (_,cr)=compare(&actual,&want)?;
        let wb=buffer(dev,w);let xb=buffer(dev,&x);let gb=buffer(dev,GRID);let pb=buffer(dev,&[cols as u32,rows as u32,stride as u32,t.kind,1]);let out=scratch(dev,rows);
        let cmd=q.new_command_buffer();encode(cmd,mv,&[&wb,&xb,&out,&pb,&gb],MTLSize::new(rows as u64,1,1),true);cmd.commit();cmd.wait_until_completed();ensure!(cmd.status()==MTLCommandBufferStatus::Completed,"oracle GPU failure");
        let got=unsafe{std::slice::from_raw_parts(out.contents().cast::<f32>(),rows)};let(_,gr)=compare(got,&want)?;
        println!("INDEPENDENT GGUF ORACLE PASS kind={} {name} CPU={cr:.3e} GPU={gr:.3e}",t.kind);types.insert(t.kind);
    }
    ensure!(types==[17,18,20,22].into_iter().collect(),"missing independent oracle formats: {types:?}");Ok(())
}
fn main()->Result<()> {
    let _pool=AutoreleasePool::new();
    let path=env::args().nth(1).context("Usage: inkling_all_moe model.gguf [oracle.json]")?;
    let g=Gguf::open(Path::new(&path))?;
    ensure!(g.text("general.architecture")?=="inkling2"&&g.uint("inkling2.embedding_length")?==D as u64&&g.uint("inkling2.expert_count")?==E as u64&&g.uint("inkling2.expert_used_count")?==K as u64&&g.uint("inkling2.expert_feed_forward_length")?==F as u64,"unexpected model architecture");
    println!("Physical-layer format inventory:");
    for l in 0..24 {let a=format!("blk.{l}.ffn_gate_up_exps.weight");let b=format!("blk.{l}.ffn_down_exps.weight");println!("layer {l:02}: gate/up={} down={}",g.tensors.get(&a).context("missing gate/up")?.kind,g.tensors.get(&b).context("missing down")?.kind);}
    let dev=Device::system_default().context("no Metal device")?;
    let source=concat!(include_str!("../../kernels/inkling_expert_probe.metal"),"\n",include_str!("../../kernels/inkling_moe.metal"),"\n",include_str!("../../kernels/inkling_all_moe.metal"));
    let lib=dev.new_library_with_source(source,&CompileOptions::new()).map_err(|e|anyhow!("{e}"))?;
    let mv=pipeline(&dev,&lib,"expert_all_batch")?;let act=pipeline(&dev,&lib,"situ_batch")?;let mix=pipeline(&dev,&lib,"combine_experts")?;
    ensure!(mv.thread_execution_width()==32,"expected SIMD width 32");
    let q=dev.new_command_queue();    // Optional independent Python GGUF decoder reference, generated from real model rows.
    if let Some(oracle)=env::args().nth(2) {check_oracle(&g,&oracle,&dev,&q,&mv)?;}
    let mut timings=Vec::new();
    for layer in 0..24 {
        let _pool=AutoreleasePool::new();
        let layer_start=Instant::now();
        let name=|suffix:&str|format!("blk.{layer}.{suffix}");
    // Deterministic synthetic hidden state, not a token embedding or full-layer output.
    let input:Vec<_>=(0..D).map(|i|((i*17%101) as f32-50.)/50.).collect();
    let norm=floats(&g,&name("ffn_norm.weight"),&[D as u64])?;
    let rms=(input.iter().map(|x|(*x as f64).powi(2)).sum::<f64>()/D as f64+1e-6).sqrt() as f32;
    let x:Vec<_>=input.iter().zip(&norm).map(|(&v,&w)|v/rms*w).collect();
    let router=floats(&g,&name("ffn_gate_inp.weight"),&[D as u64,E as u64])?;
    let bias=floats(&g,&name("exp_probs_b.bias"),&[E as u64])?;
    let logits:Vec<_>=router.chunks_exact(D).map(|r|r.iter().zip(&x).map(|(&a,&b)|a as f64*b as f64).sum::<f64>()as f32).collect();
    let routes=route(&logits,&bias)?;
    
    let up=Packed::load(&g,&name("ffn_gate_up_exps.weight"),D,2*F,&routes)?;
    let down=Packed::load(&g,&name("ffn_down_exps.weight"),F,D,&routes)?;
    let s1=scales(&g,&name("ffn_gate_up_exps.scale"))?;let s2=scales(&g,&name("ffn_down_exps.scale"))?;
    let us:Vec<_>=routes.iter().map(|&(i,_)|s1[i]).collect();let ds:Vec<_>=routes.iter().map(|&(i,_)|s2[i]).collect();let rw:Vec<_>=routes.iter().map(|&(_,w)|w).collect();
    
    let prepare_ms=layer_start.elapsed().as_secs_f64()*1000.;
    let start=Instant::now();let mut expected=vec![0f32;D];let mut expected_hidden=Vec::with_capacity(K*F);
    for e in 0..K {let gu=cpu(up.expert(e),&x,up.kind,up.rows,up.stride);
        let h:Vec<_>=(0..F).map(|i|situ(gu[i]*us[e],gu[i+F]*us[e])).collect();
        let y=cpu(down.expert(e),&h,down.kind,down.rows,down.stride);expected_hidden.extend_from_slice(&h);
        for i in 0..D{expected[i]+=y[i]*ds[e]*rw[e];}
    }
    let cpu_ms=start.elapsed().as_secs_f64()*1000.;
    let uw=buffer(&dev,&up.bytes);let dw=buffer(&dev,&down.bytes);let xb=buffer(&dev,&x);let grid=buffer(&dev,GRID);
    let up_p=buffer(&dev,&up.params(true));let dn_p=buffer(&dev,&down.params(false));let ub=buffer(&dev,&us);let db=buffer(&dev,&ds);let rb=buffer(&dev,&rw);
    let gu=scratch(&dev,K*2*F);let h=scratch(&dev,K*F);let dy=scratch(&dev,K*D);let out=scratch(&dev,D);
    let run=||->Result<f64>{let start=Instant::now();let cmd=q.new_command_buffer();
        encode(cmd,&mv,&[&uw,&xb,&gu,&up_p,&grid],MTLSize::new((2*F)as u64,K as u64,1),true);
        encode(cmd,&act,&[&gu,&ub,&h],MTLSize::new(F as u64,K as u64,1),false);
        encode(cmd,&mv,&[&dw,&h,&dy,&dn_p,&grid],MTLSize::new(D as u64,K as u64,1),true);
        encode(cmd,&mix,&[&dy,&db,&rb,&out],MTLSize::new(D as u64,1,1),false);
        cmd.commit();cmd.wait_until_completed();ensure!(cmd.status()==MTLCommandBufferStatus::Completed,"GPU execution failed");Ok(start.elapsed().as_secs_f64()*1000.)};
    run()?;
    let got_h=unsafe{std::slice::from_raw_parts(h.contents().cast::<f32>(),K*F)};
    let got=unsafe{std::slice::from_raw_parts(out.contents().cast::<f32>(),D)};
    let (hm,hr)=compare(got_h,&expected_hidden)?;let (om,or)=compare(got,&expected)?;
    let mut times=Vec::new();for _ in 0..5{times.push(run()?);}times.sort_by(f64::total_cmp);
    timings.push(times[2]);
    println!("PASS layer {layer:02} up={} down={} | SiTU rel={hr:.3e} max={hm:.3e} | MoE rel={or:.3e} max={om:.3e} | GPU+wait={:.3} ms CPU={cpu_ms:.3} ms prepare={prepare_ms:.3} ms",up.kind,down.kind,times[2]);
    }
    let total:f64=(0..48).map(|v|timings[inkling_gguf::physical_layer(v).unwrap()]).sum();
    println!("PASS all 24 physical MoE blocks | sum over 48 logical visits: {total:.3} ms (isolated GPU+wait only; NOT full token latency)");
    Ok(())
}
#[cfg(test)]mod tests{use super::*;
#[test]fn bias_selects_but_does_not_weight(){let mut b=vec![0.;E];b[127]=2.;let r=route(&vec![0.;E],&b).unwrap();assert_eq!(r[0].0,127);assert!(r.iter().all(|&(_,w)|w==1.));}
#[test]fn route_normalized(){let logits:Vec<_>=(0..E).map(|i|i as f32/32.).collect();let r=route(&logits,&vec![0.;E]).unwrap();assert_eq!(r[0].0,127);assert!((r.iter().map(|x|x.1).sum::<f32>()-8.).abs()<1e-5);}
#[test]fn new_layouts(){assert_eq!(layout(17).unwrap(),(256,74));assert_eq!(layout(22).unwrap(),(256,82));assert_eq!(layout(18).unwrap(),(256,98));assert_eq!(layout(20).unwrap(),(32,18));assert!(layout(99).is_err());}
#[test]fn zero_blocks(){for kind in [17,18,20,22]{let (_,b)=layout(kind).unwrap();assert!(decode(&vec![0;b],kind).iter().all(|&v|v==0.));}}
#[test]fn activation(){assert_eq!(situ(0.,1.),0.);assert_eq!(situ(2.,0.),0.);assert!(situ(2.,3.)>0.&&situ(-2.,3.)<0.);assert!(situ(1e3,1e3)<=100.);}
#[test]fn comparison_rejects_error(){assert!(compare(&[1.],&[2.]).is_err());assert!(compare(&[1.],&[1.]).is_ok());}
}
