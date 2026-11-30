#[path = "../inkling_gguf.rs"]
mod inkling_gguf;
use anyhow::{anyhow, ensure, Context, Result};
use inkling_gguf::{Gguf, physical_layer};
use metal::*;
use std::{collections::BTreeMap, env, path::Path, time::Instant};

fn f16(bits:u16)->f32 {
    let sign=if bits&0x8000==0 {1.0} else {-1.0};
    let e=((bits>>10)&31) as i32; let m=(bits&1023) as f32;
    match e {0=>sign*m*2f32.powi(-24),31=>if m==0.0 {sign*f32::INFINITY} else {f32::NAN},_=>sign*(1.0+m/1024.0)*2f32.powi(e-15)}
}
fn cpu_q8(w:&[u8],x:&[f32],rows:usize,cols:usize)->Vec<f32>{
    let blocks=cols/32;
    (0..rows).map(|r| {
        let mut sum=0.0f64;
        for b in 0..blocks {
            let p=&w[(r*blocks+b)*34..(r*blocks+b+1)*34];
            let d=f16(u16::from_le_bytes([p[0],p[1]])) as f64;
            for j in 0..32 {sum+=d*(p[2+j] as i8 as f64)*(x[b*32+j] as f64);}
        }
        sum as f32
    }).collect()
}
fn main()->Result<()> {
    let path=env::args().nth(1).context("Usage: inkling_probe model.gguf [tensor]")?;
    let name=env::args().nth(2).unwrap_or_else(||"blk.0.attn_gate.weight".into());
    let g=Gguf::open(Path::new(&path))?;
    ensure!(g.text("general.architecture")?=="inkling2","expected original inkling2 layout");
    for (key,want) in [("block_count",48),("embedding_length",2304),("expert_count",128),("expert_used_count",8),("num_loops",3),("loop.core_start",6),("loop.core_end",18)] {
        ensure!(g.uint(&format!("inkling2.{key}"))?==want,"unexpected {key}");
    }
    for p in 0..24 { ensure!(g.tensors.contains_key(&format!("blk.{p}.attn_q.weight")),"missing physical layer {p}"); }
    ensure!(!g.tensors.contains_key("blk.24.attn_q.weight"),"unexpected expanded layout");
    println!("Validated original loop layout: {} tensors",g.tensors.len());
    println!("Visits: {:?}",(0..48).map(|v|physical_layer(v).unwrap()).collect::<Vec<_>>());
    let mut counts=BTreeMap::<u32,usize>::new();
    for t in g.tensors.values(){*counts.entry(t.kind).or_default()+=1;}
    println!("Quantization type IDs and counts: {counts:?}");
    let (w,rows,cols)=g.q8_matrix(&name)?;
    ensure!(rows <= u32::MAX as usize && cols/32<=u32::MAX as usize,"matrix too large");
    let x:Vec<f32>=(0..cols).map(|i|((i*17%101) as f32-50.0)/50.0).collect();
    let expected=cpu_q8(w,&x,rows,cols);
    let device=Device::system_default().context("no Metal device")?;
    let lib=device.new_library_with_source(include_str!("../../kernels/inkling_q8_probe.metal"),&CompileOptions::new()).map_err(|e|anyhow!("{e}"))?;
    let fun=lib.get_function("q8_matvec",None).map_err(|e|anyhow!("{e}"))?;
    let pipe=device.new_compute_pipeline_state_with_function(&fun).map_err(|e|anyhow!("{e}"))?;
    ensure!(pipe.thread_execution_width()==32,"expected SIMD width 32");
    let shared=MTLResourceOptions::StorageModeShared;
    // Copy ONLY the selected compressed tensor, not the full mapped model.
    let wb=device.new_buffer_with_data(w.as_ptr().cast(),w.len() as u64,shared);
    let xb=device.new_buffer_with_data(x.as_ptr().cast(),(cols*4) as u64,shared);
    let yb=device.new_buffer((rows*4) as u64,shared);
    let blocks=(cols/32) as u32;
    let cb=device.new_buffer_with_data((&blocks as *const u32).cast(),4,shared);
    let queue=device.new_command_queue();
    let execute=||->Result<f64>{
        let cmd=queue.new_command_buffer(); let enc=cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pipe);
        for (i,b) in [&wb,&xb,&yb,&cb].into_iter().enumerate(){enc.set_buffer(i as u64,Some(b),0);}
        enc.dispatch_thread_groups(MTLSize::new(rows as u64,1,1),MTLSize::new(32,1,1));enc.end_encoding();
        let start=Instant::now(); cmd.commit(); cmd.wait_until_completed();
        ensure!(cmd.status()==MTLCommandBufferStatus::Completed,"Metal command failed");
        Ok(start.elapsed().as_secs_f64()*1000.0)
    };
    execute()?;
    let got=unsafe{std::slice::from_raw_parts(yb.contents().cast::<f32>(),rows)};
    let mut max_abs=0.0f32; let mut sq=0.0f64; let mut ref_sq=0.0f64;
    for (&a,&b) in got.iter().zip(&expected){ensure!(a.is_finite()&&b.is_finite(),"non-finite result");let err=(a-b).abs();max_abs=max_abs.max(err);sq+=(err as f64).powi(2);ref_sq+=(b as f64).powi(2);}
    let rel=(sq/ref_sq.max(1e-30)).sqrt();
    println!("{name}: {rows} x {cols}; {} compressed bytes",w.len());
    println!("CPU vs Metal: max abs={max_abs:.6e}, relative L2={rel:.6e}");
    ensure!(rel<1e-4 && max_abs<1e-2,"numerical parity failed");
    let mut times=Vec::new();for _ in 0..20{times.push(execute()?);}times.sort_by(f64::total_cmp);
    println!("PASS | {} | median dispatch+wait {:.3} ms",device.name(),times[10]);
    Ok(())
}
#[cfg(test)] mod tests {use super::*;#[test]fn half_conversion(){assert_eq!(f16(0x3c00),1.0);assert_eq!(f16(0xc000),-2.0);assert_eq!(f16(1),2f32.powi(-24));} #[test]fn q8_known(){let mut w=vec![0u8;34];w[1]=0x3c;w[2..].fill(2);assert_eq!(cpu_q8(&w,&[1.0;32],1,32),vec![64.0]);}}
