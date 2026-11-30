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
fn probe(g:&Gguf,device:&DeviceRef,pipe:&ComputePipelineStateRef,queue:&CommandQueueRef,name:&str,expert:usize)->Result<()> {
    let t=g.tensors.get(name).context("missing expert tensor")?;
    ensure!(t.dims.len()==3 && matches!(t.kind,16|40),"unsupported expert tensor layout");
    let cols=usize::try_from(t.dims[0])?;let rows=usize::try_from(t.dims[1])?;let experts=usize::try_from(t.dims[2])?;
    let (n,b)=if t.kind==40 {(64,36)}else{(256,66)};
    ensure!(cols%n==0&&expert<experts,"invalid dimensions or expert index");
    let stride=(cols/n).checked_mul(b).context("stride overflow")?;
    let size=rows.checked_mul(stride).context("size overflow")?;
    ensure!(size.checked_mul(experts).context("tensor overflow")?<=t.span,"truncated expert tensor");
    ensure!(cols<=u32::MAX as usize && stride<=u32::MAX as usize,"matrix too large");
    let start=t.offset+size*expert;
    let w=&g.bytes[start..start+size];
    let x:Vec<f32>=(0..cols).map(|i|((i*17%101)as f32-50.)/50.).collect();
    let expected=cpu(w,&x,t.kind,rows,stride);
    let opts=MTLResourceOptions::StorageModeShared;
    let wb=device.new_buffer_with_data(w.as_ptr().cast(),size as u64,opts);
    let xb=device.new_buffer_with_data(x.as_ptr().cast(),(cols*4)as u64,opts);
    let yb=device.new_buffer((rows*4)as u64,opts);
    let params=[cols as u32,stride as u32,t.kind];
    let pb=device.new_buffer_with_data(params.as_ptr().cast(),12,opts);
    let gb=device.new_buffer_with_data(GRID.as_ptr().cast(),2048,opts);
    let run=||->Result<f64>{let cmd=queue.new_command_buffer();let enc=cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        for(i,b)in[&wb,&xb,&yb,&pb,&gb].into_iter().enumerate(){enc.set_buffer(i as u64,Some(b),0);}
        enc.dispatch_thread_groups(MTLSize::new(rows as u64,1,1),MTLSize::new(32,1,1));enc.end_encoding();
        let now=Instant::now();cmd.commit();cmd.wait_until_completed();ensure!(cmd.status()==MTLCommandBufferStatus::Completed,"GPU command failed");Ok(now.elapsed().as_secs_f64()*1000.)};
    run()?;
    let got=unsafe{std::slice::from_raw_parts(yb.contents().cast::<f32>(),rows)};
    let mut sq=0.0f64;let mut base=0.0f64;let mut max=0.0f32;
    for(&a,&b)in got.iter().zip(&expected){ensure!(a.is_finite()&&b.is_finite(),"nonfinite result");let e=(a-b).abs();max=max.max(e);sq+=(e as f64).powi(2);base+=(b as f64).powi(2);}
    let rel=(sq/base.max(1e-30)).sqrt();
    ensure!(rel<1e-4 && max<1e-2,"parity failed: {name} expert {expert} rel={rel} max={max}");
    let mut times=Vec::new();for _ in 0..15{times.push(run()?);}times.sort_by(f64::total_cmp);
    println!("PASS {name} expert={expert} kind={} {rows}x{cols} bytes={size} max={max:.3e} rel={rel:.3e} median={:.3} ms",t.kind,times[7]);
    Ok(())
}
fn main()->Result<()> {
    let path=env::args().nth(1).context("Usage: inkling_expert_probe model.gguf")?;
    let g=Gguf::open(Path::new(&path))?;
    ensure!(g.text("general.architecture")?=="inkling2","wrong model");
    let dev=Device::system_default().context("no Metal device")?;
    let lib=dev.new_library_with_source(include_str!("../../kernels/inkling_expert_probe.metal"),&CompileOptions::new()).map_err(|e|anyhow!("{e}"))?;
    let f=lib.get_function("expert_matvec",None).map_err(|e|anyhow!("{e}"))?;
    let p=dev.new_compute_pipeline_state_with_function(&f).map_err(|e|anyhow!("{e}"))?;
    ensure!(p.thread_execution_width()==32,"unexpected SIMD width");let q=dev.new_command_queue();
    for kind in [40,16] {
        let (name,t)=g.tensors.iter().find(|(name,t)|name.contains("_exps.weight")&&t.kind==kind&&t.dims.len()==3).context("missing requested expert type")?;
        for e in [0,usize::try_from(t.dims[2])?-1] {probe(&g,&dev,&p,&q,name,e)?;}
    }
    println!("Expert kernel probes passed. Raw packed weights only; companion scales and routing are not yet applied.");Ok(())
}
#[cfg(test)]mod tests{use super::*;
#[test]fn nv_known(){let mut b=[0u8;36];b[..4].fill(0x38);b[4..].fill(0x92);let v=nv_block(&b);assert_eq!(v[0],1.);assert_eq!(v[8],-0.5);assert_eq!(ue4m3(1),1./512.);}
#[test]fn iq_known(){let mut b=[0u8;66];b[1]=0x3c;let v=iq_block(&b);assert!(v.iter().all(|&x|x==1.));b[6]=1;let v=iq_block(&b);assert_eq!(v[0],-1.);assert_eq!(v[7],-1.);assert_eq!(v[1],1.);}
}
