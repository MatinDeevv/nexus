#[path = "../inkling_gguf.rs"]
mod inkling_gguf;
use anyhow::{anyhow, ensure, Context, Result};
use inkling_gguf::Gguf;
use metal::*;
use std::{env,path::Path,time::Instant};
const GRID:&[u8;2048]=include_bytes!("../../kernels/iq2xxs_grid.bin");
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
fn cpu(w:&[u8],x:&[f32],kind:u32,rows:usize,stride:usize)->Vec<f32>{
    let (n,b)=if kind==40 {(64,36)}else{(256,66)};
    (0..rows).map(|r|{let mut sum=0.0f64;for (k,p) in w[r*stride..(r+1)*stride].chunks_exact(b).enumerate(){
        let vals=if kind==40 {nv_block(p).to_vec()}else{iq_block(p).to_vec()};
        for j in 0..n {sum+=vals[j]as f64*x[k*n+j]as f64;}
    }sum as f32}).collect()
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
        let (n,b)=match t.kind {40=>(64,36),16=>(256,66),_=>anyhow::bail!("unsupported format {} for {name}",t.kind)};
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
fn main()->Result<()> {
    let path=env::args().nth(1).context("Usage: inkling_moe_probe model.gguf")?;
    let g=Gguf::open(Path::new(&path))?;
    ensure!(g.text("general.architecture")?=="inkling2"&&g.uint("inkling2.embedding_length")?==D as u64&&g.uint("inkling2.expert_count")?==E as u64&&g.uint("inkling2.expert_used_count")?==K as u64&&g.uint("inkling2.expert_feed_forward_length")?==F as u64,"unexpected model architecture");
    println!("Physical-layer format inventory:");
    for l in 0..24 {let a=format!("blk.{l}.ffn_gate_up_exps.weight");let b=format!("blk.{l}.ffn_down_exps.weight");println!("layer {l:02}: gate/up={} down={}",g.tensors.get(&a).context("missing gate/up")?.kind,g.tensors.get(&b).context("missing down")?.kind);}
    // Deterministic synthetic hidden state, not a token embedding or full-layer output.
    let input:Vec<_>=(0..D).map(|i|((i*17%101) as f32-50.)/50.).collect();
    let norm=floats(&g,"blk.0.ffn_norm.weight",&[D as u64])?;
    let rms=(input.iter().map(|x|(*x as f64).powi(2)).sum::<f64>()/D as f64+1e-6).sqrt() as f32;
    let x:Vec<_>=input.iter().zip(&norm).map(|(&v,&w)|v/rms*w).collect();
    let router=floats(&g,"blk.0.ffn_gate_inp.weight",&[D as u64,E as u64])?;
    let bias=floats(&g,"blk.0.exp_probs_b.bias",&[E as u64])?;
    let logits:Vec<_>=router.chunks_exact(D).map(|r|r.iter().zip(&x).map(|(&a,&b)|a as f64*b as f64).sum::<f64>()as f32).collect();
    let routes=route(&logits,&bias)?;
    println!("Selected experts: {routes:?}");
    let up=Packed::load(&g,"blk.0.ffn_gate_up_exps.weight",D,2*F,&routes)?;
    let down=Packed::load(&g,"blk.0.ffn_down_exps.weight",F,D,&routes)?;
    let s1=scales(&g,"blk.0.ffn_gate_up_exps.scale")?;let s2=scales(&g,"blk.0.ffn_down_exps.scale")?;
    let us:Vec<_>=routes.iter().map(|&(i,_)|s1[i]).collect();let ds:Vec<_>=routes.iter().map(|&(i,_)|s2[i]).collect();let rw:Vec<_>=routes.iter().map(|&(_,w)|w).collect();
    println!("Selected gate/up scales: {us:?}\nSelected down scales: {ds:?}");
    let start=Instant::now();let mut expected=vec![0f32;D];let mut expected_hidden=Vec::with_capacity(K*F);
    for e in 0..K {let gu=cpu(up.expert(e),&x,up.kind,up.rows,up.stride);
        let h:Vec<_>=(0..F).map(|i|situ(gu[i]*us[e],gu[i+F]*us[e])).collect();
        let y=cpu(down.expert(e),&h,down.kind,down.rows,down.stride);expected_hidden.extend_from_slice(&h);
        for i in 0..D{expected[i]+=y[i]*ds[e]*rw[e];}
    }
    println!("CPU reference: {:.3} ms",start.elapsed().as_secs_f64()*1000.);
    let dev=Device::system_default().context("no Metal device")?;
    let source=concat!(include_str!("../../kernels/inkling_expert_probe.metal"),"\n",include_str!("../../kernels/inkling_moe.metal"));
    let lib=dev.new_library_with_source(source,&CompileOptions::new()).map_err(|e|anyhow!("{e}"))?;
    let mv=pipeline(&dev,&lib,"expert_batch")?;let act=pipeline(&dev,&lib,"situ_batch")?;let mix=pipeline(&dev,&lib,"combine_experts")?;
    ensure!(mv.thread_execution_width()==32,"expected SIMD width 32");
    let q=dev.new_command_queue();let uw=buffer(&dev,&up.bytes);let dw=buffer(&dev,&down.bytes);let xb=buffer(&dev,&x);let grid=buffer(&dev,GRID);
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
    let mut times=Vec::new();for _ in 0..15{times.push(run()?);}times.sort_by(f64::total_cmp);
    println!("SiTU parity: max={hm:.3e} rel={hr:.3e}");println!("MoE parity: max={om:.3e} rel={or:.3e}");
    println!("PASS | {} | eight experts, four GPU dispatches, one command buffer | median {:.3} ms",dev.name(),times[7]);
    println!("Timing excludes CPU routing, host packing and buffer creation. No full transformer inference yet.");Ok(())
}
#[cfg(test)]mod tests{use super::*;
#[test]fn bias_selects_but_does_not_weight(){let mut b=vec![0.;E];b[127]=2.;let r=route(&vec![0.;E],&b).unwrap();assert_eq!(r[0].0,127);assert!(r.iter().all(|&(_,w)|w==1.));}
#[test]fn route_normalized(){let logits:Vec<_>=(0..E).map(|i|i as f32/32.).collect();let r=route(&logits,&vec![0.;E]).unwrap();assert_eq!(r[0].0,127);assert!((r.iter().map(|x|x.1).sum::<f32>()-8.).abs()<1e-5);}
#[test]fn activation(){assert_eq!(situ(0.,1.),0.);assert_eq!(situ(2.,0.),0.);assert!(situ(2.,3.)>0.&&situ(-2.,3.)<0.);assert!(situ(1e3,1e3)<=100.);}
#[test]fn comparison_rejects_error(){assert!(compare(&[1.],&[2.]).is_err());assert!(compare(&[1.],&[1.]).is_ok());}
}
