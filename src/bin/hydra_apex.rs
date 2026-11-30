use hydra_metal::inkling_gguf;
use anyhow::{anyhow, ensure, Context, Result};
use inkling_gguf::Gguf;
use metal::*;
use std::{env,rc::Rc,path::Path,time::Instant,cell::{RefCell,Cell},collections::HashMap};
use foreign_types::{ForeignType,ForeignTypeRef};
use objc::{msg_send,sel,sel_impl};
const GRID:&[u8;15360]=include_bytes!("../../kernels/all_iq_grids.bin");
#[cfg(test)]
const IQ4:[f32;16]=[-127.,-104.,-83.,-65.,-49.,-35.,-22.,-10.,1.,13.,25.,38.,53.,69.,89.,113.];
#[cfg(test)]
const FP4:[f32;8]=[0.,0.5,1.,1.5,2.,3.,4.,6.];
fn half(h:u16)->f32 {
    let s=if h&32768==0 {1.} else {-1.}; let e=((h>>10)&31) as i32;let m=(h&1023) as f32;
    match e {0=>s*m*2f32.powi(-24),31=>if m==0. {s*f32::INFINITY}else{f32::NAN},_=>s*(1.+m/1024.)*2f32.powi(e-15)}
}
#[cfg(test)]
fn ue4m3(v:u8)->f32 {
    if v==0||v==127 {return 0.;} let e=((v>>3)&15) as i32;let m=(v&7) as f32;
    if e==0 {m*2f32.powi(-9)} else {(1.+m/8.)*2f32.powi(e-7)}
}
#[cfg(test)]
fn nv_block(p:&[u8])->[f32;64] {
    let mut out=[0.;64];
    for s in 0..4 {let d=ue4m3(p[s]);for j in 0..8 {let b=p[4+s*8+j];for h in 0..2 {let c=(b>>(4*h))&15;out[s*16+j+8*h]=d*FP4[(c&7)as usize]*if c&8==0{1.}else{-1.};}}}
    out
}
#[cfg(test)]
fn iq_block(p:&[u8])->[f32;256] {
    let mut out=[0.;256];let d=half(u16::from_le_bytes([p[0],p[1]]));
    for g in 0..8 {let q=&p[2+g*8..10+g*8];let a=u32::from_le_bytes(q[4..8].try_into().unwrap());let scale=d*(0.5+(a>>28)as f32)*0.25;
        for l in 0..4 {let s=(a>>(7*l))&127;let signs=s|((s.count_ones()&1)<<7);for j in 0..8 {out[g*32+l*8+j]=scale*GRID[q[l]as usize*8+j]as f32*if signs&(1<<j)==0 {1.}else{-1.};}}
    }out
}
fn layout(kind:u32)->Result<(usize,usize)> {Ok(match kind {16=>(256,66),17=>(256,74),18=>(256,98),20=>(32,18),22=>(256,82),40=>(64,36),_=>anyhow::bail!("unsupported expert type {kind}")})}
fn h16(p:&[u8])->f32 {half(u16::from_le_bytes([p[0],p[1]]))}
fn sign7(s:u32)->u32{s|((s.count_ones()&1)<<7)}
#[cfg(test)]
fn signed(x:f32,s:u32,i:usize)->f32{if s&(1<<i)==0{x}else{-x}}
#[cfg(test)]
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
const PACKED_IQ_WORDS: usize = 36;
const PACKED_IQ_LAYER_BYTES: usize = E * (2 * F) * (D / 256) * PACKED_IQ_WORDS * 4;
const IQ2_MAG: [u8; 3] = [8, 25, 43];
const IQ3_MAG: [u8; 8] = [4, 12, 20, 28, 36, 44, 52, 62];

const fn magnitude_indices(values: &[u8]) -> [u32; 64] {
    let mut table = [0; 64];
    let mut i = 0;
    while i < values.len() {
        table[values[i] as usize] = i as u32;
        i += 1;
    }
    table
}

fn repack_iq_block(p: &[u8], kind: u32, out: &mut [u32]) {
    const IQ2_INDEX: [u32; 64] = magnitude_indices(&IQ2_MAG);
    const IQ3_INDEX: [u32; 64] = magnitude_indices(&IQ3_MAG);
    let iq3 = kind == 18;
    let index = if iq3 { &IQ3_INDEX } else { &IQ2_INDEX };
    out[0] = (h16(p) * if iq3 { 0.5 } else { 0.25 }).to_bits();
    out[1..3].fill(0);
    for lane in 0..32 {
        let g = lane / 4;
        let (scale, signs, codebook, codebook_hi) = match kind {
            16 => {
                let q = &p[2 + g*8..10 + g*8];
                let tags = u32::from_le_bytes(q[4..8].try_into().unwrap());
                let address = q[lane % 4] as usize * 8;
                (tags >> 28, sign7((tags >> (7 * (lane % 4))) & 127), address, address + 4)
            }
            17 => {
                let q = u16::from_le_bytes([p[2+2*lane], p[3+2*lane]]) as u32;
                let scale = (p[66+g] as u32 >> (4 * ((lane / 2) % 2))) & 15;
                let address = 2048 + (q & 511) as usize * 8;
                (scale, sign7(q >> 9), address, address + 4)
            }
            22 => {
                let high = ((p[66+g] >> (2*(lane%4))) & 3) as usize;
                let q = p[2+lane] as usize | (high << 8);
                let scale = (p[74+g] as u32 >> (4 * ((lane / 2) % 2))) & 15;
                let address = 6144 + q * 8;
                (scale, p[34+lane] as u32, address, address + 4)
            }
            18 => {
                let tags = u32::from_le_bytes(p[66+4*g..70+4*g].try_into().unwrap());
                (tags >> 28, sign7((tags >> (7 * (lane % 4))) & 127),
                    14336 + p[2+2*lane] as usize * 4, 14336 + p[3+2*lane] as usize * 4)
            }
            _ => unreachable!("unsupported repack type"),
        };
        out[1 + lane / 16] |= scale << ((lane / 2 % 8) * 4);
        let mut packed = 0;
        for j in 0..4 {
            let lo = index[GRID[codebook + j] as usize] | (((signs >> j) & 1) << 3);
            let hi = index[GRID[codebook_hi + j] as usize] | (((signs >> (j + 4)) & 1) << 3);
            packed |= (lo | (hi << 16)) << (j * 4);
        }
        out[3 + lane] = packed;
    }
}
const D:usize=2304;
const F:usize=1152;
const E:usize=128;
const K:usize=8;
fn sigmoid(x:f32)->f32 { if x>=0. {1./(1.+(-x).exp())} else {let t=x.exp();t/(1.+t)} }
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
struct Packed { bytes:Vec<u8> }
impl Packed {
    fn load(g:&Gguf,name:&str,cols:usize,rows:usize,ids:&[(usize,f32)])->Result<Self> {
        let t=g.tensors.get(name).with_context(||format!("missing {name}"))?;
        ensure!(t.dims==[cols as u64,rows as u64,E as u64],"wrong shape {name}: {:?}",t.dims);
        let (n,b)=layout(t.kind)?;
        ensure!(cols%n==0,"unaligned row");let stride=cols/n*b;let size=rows*stride;
        ensure!(size*E<=t.span,"truncated {name}");let mut bytes=Vec::with_capacity(size*K);
        for &(i,_) in ids {ensure!(i<E,"invalid expert");let start=t.offset+i*size;bytes.extend_from_slice(&g.bytes[start..start+size]);}
        Ok(Self{bytes})
    }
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

// Correctness-first single-sequence text runtime. No llama.cpp inference linkage.
// Apple Accelerate's row-major SGEMV for the small F32 loop controllers.
#[link(name="Accelerate",kind="framework")]
unsafe extern "C"{fn cblas_sgemv(order:i32,trans:i32,m:i32,n:i32,alpha:f32,a:*const f32,lda:i32,x:*const f32,incx:i32,beta:f32,y:*mut f32,incy:i32);}
fn small_dense(w:&[u8],x:&[f32],r:usize,c:usize)->Vec<f32>{
    let mut y=vec![0.;r];if w.as_ptr().align_offset(std::mem::align_of::<f32>())==0 && !SCALAR_CONTROLLERS.load(std::sync::atomic::Ordering::Relaxed){unsafe{cblas_sgemv(101,111,r as i32,c as i32,1.,w.as_ptr().cast(),c as i32,x.as_ptr(),1,0.,y.as_mut_ptr(),1);}}else{for(i,row)in w.chunks_exact(c*4).enumerate(){y[i]=row.chunks_exact(4).zip(x).map(|(a,b)|f32::from_le_bytes(a.try_into().unwrap())*b).sum();}}y
}
static SCALAR_CONTROLLERS:std::sync::atomic::AtomicBool=std::sync::atomic::AtomicBool::new(false);
fn dense_layout(kind:u32)->Result<(usize,usize)> {Ok(match kind {0=>(1,4),1=>(1,2),30=>(1,2),8=>(32,34),12=>(256,144),13=>(256,176),14=>(256,210),_=>anyhow::bail!("unsupported dense type {kind}")})}
fn dense_decode(p:&[u8],kind:u32)->Result<Vec<f32>> {
    let(n,b)=dense_layout(kind)?;ensure!(p.len()==b,"bad dense block");
    let out=(0..n).map(|j|match kind {
        0=>f32::from_le_bytes(p.try_into().unwrap()),1=>h16(p),30=>f32::from_bits((u16::from_le_bytes(p.try_into().unwrap())as u32)<<16),
        8=>h16(p)*(p[2+j]as i8)as f32,
        12|13=>{let g=j/32;let s=&p[4..16];let sc=if g<4{s[g]&63}else{(s[g+4]&15)|((s[g-4]>>6)<<4)};let mn=if g<4{s[g+4]&63}else{(s[g+4]>>4)|((s[g]>>6)<<4)};
            let base=if kind==12{16}else{48};let mut q=(p[base+(g/2)*32+j%32]>>(4*(g%2)))&15;if kind==13{q|=((p[16+j%32]>>g)&1)<<4;}
            h16(p)*sc as f32*q as f32-h16(&p[2..])*mn as f32},
        14=>{let h=j/128;let t=j%128;let q=t/32;let l=t%32;let lo=(p[h*64+(q%2)*32+l]>>(4*(q/2)))&15;let hi=(p[128+h*32+l]>>(2*q))&3;let v=(lo|(hi<<4))as i32-32;let s=p[192+h*8+q*2+l/16]as i8;h16(&p[208..])*s as f32*v as f32},_=>unreachable!()}).collect();Ok(out)
}
fn dense_span<'a>(g:&'a Gguf,name:&str)->Result<(&'a [u8],usize,usize,usize,u32)> {
    let t=g.tensors.get(name).with_context(||format!("missing {name}"))?;
    ensure!(t.dims.len()==2,"expected matrix {name}, got {:?}",t.dims);
    let c=usize::try_from(t.dims[0])?;let r=usize::try_from(t.dims[1])?;let(n,b)=dense_layout(t.kind)?;
    ensure!(c%n==0,"bad block alignment {name}");let stride=c/n*b;let len=stride.checked_mul(r).context("matrix overflow")?;ensure!(len<=t.span,"truncated {name}");Ok((&g.bytes[t.offset..t.offset+len],c,r,stride,t.kind))
}
fn dense_row(g:&Gguf,name:&str,row:usize)->Result<Vec<f32>> {let(w,c,r,s,k)=dense_span(g,name)?;ensure!(row<r,"row outside {name}");let(_,b)=dense_layout(k)?;let mut v=Vec::with_capacity(c);for block in w[row*s..(row+1)*s].chunks_exact(b){v.extend(dense_decode(block,k)?);}Ok(v)}
fn dot(a:&[f32],b:&[f32])->f32 {debug_assert_eq!(a.len(),b.len());a.iter().zip(b).map(|(&x,&y)|x*y).sum()}
fn rms(x:&[f32])->Vec<f32>{let d=(dot(x,x)/x.len()as f32+1e-6).sqrt();x.iter().map(|v|v/d).collect()}
fn norm(x:&[f32],w:&[f32])->Vec<f32>{rms(x).iter().zip(w).map(|(a,b)|a*b).collect()}
fn add(a:&[f32],b:&[f32])->Vec<f32>{a.iter().zip(b).map(|(x,y)|x+y).collect()}
fn clip_heads(x:&mut[f32],w:Option<&[f32]>,width:usize,threshold:f32){if let Some(w)=w {for(v,s)in x.iter_mut().zip(w){*v*=s;}}for h in x.chunks_exact_mut(width){let scale=(threshold/(dot(h,h).sqrt()+1e-6)).min(1.);for v in h{*v*=scale;}}}
#[cfg(test)]
fn depth_mix(blocks:&[Vec<f32>],cur:&[f32],query:&[f32])->Vec<f32>{
    let states:Vec<_>=blocks.iter().map(|s|rms(s)).chain(std::iter::once(rms(cur))).collect();
    let scores:Vec<_>=states.iter().map(|s|dot(s,query)/(D as f32).sqrt()).collect();let m=scores.iter().copied().fold(f32::NEG_INFINITY,f32::max);
    let weights:Vec<_>=scores.iter().map(|s|(s-m).exp()).collect();let z=weights.iter().sum::<f32>();let mut out=vec![0.;D];
    for(s,w)in states.iter().zip(weights){for(i,v)in s.iter().enumerate(){out[i]+=v*w/z;}}out
}
fn depth_mix_cached(blocks:&[Vec<f32>],cur:&[f32],query:&[f32])->Vec<f32>{
    let last=rms(cur);let states:Vec<&[f32]>=blocks.iter().map(Vec::as_slice).chain(std::iter::once(last.as_slice())).collect();let scores:Vec<_>=states.iter().map(|v|dot(v,query)/(D as f32).sqrt()).collect();let m=scores.iter().copied().fold(f32::NEG_INFINITY,f32::max);let weights:Vec<_>=scores.iter().map(|s|(s-m).exp()).collect();let z=weights.iter().sum::<f32>();let mut out=vec![0.;D];for(v,w)in states.iter().zip(weights){for(i,x)in v.iter().enumerate(){out[i]+=x*w/z;}}out
}
#[derive(Default,Clone)]struct Conv{past:Vec<Rc<[f32]>>}
impl Conv{fn step(&mut self,x:&[f32],w:&[f32],dynamic:Option<&[f32]>)->Result<Vec<f32>>{
    ensure!(w.len()==4*x.len(),"bad convolution shape");if let Some(t)=dynamic{ensure!(t.len()%4==0&&t.len()>0&&x.len()%(t.len()/4)==0,"bad dynamic taps");}
    let mut out = x.to_vec();
    for lag in 0..4 {
        let source = if lag == 0 { Some(x) } else { self.past.get(lag - 1).map(AsRef::as_ref) };
        let Some(source) = source else { break };
        if let Some(taps) = dynamic {
            let width = x.len() / (taps.len() / 4);
            for (group, tap) in taps.chunks_exact(4).enumerate() {
                let start = group * width;
                let end = start + width;
                let d = tap[lag];
                for ((output, input), weight) in out[start..end].iter_mut().zip(&source[start..end])
                    .zip(w[4*start..4*end].chunks_exact(4)) {
                    *output += input * (weight[3-lag] + d);
                }
            }
        } else {
            for ((output, input), weight) in out.iter_mut().zip(source).zip(w.chunks_exact(4)) {
                *output += input * (weight[3-lag] + 0.0);
            }
        }
    }
    self.past.insert(0, Rc::from(x));self.past.truncate(3);let scale=if dynamic.is_some(){3.0}else{5f32.sqrt()};for v in &mut out{*v/=scale;}Ok(out)
}}
#[derive(Default)]struct Visit{key:Vec<Vec<f32>>,value:Vec<Vec<f32>>,kc:Conv,vc:Conv,ac:Conv,fc:Conv}
// Reference attention uses per-query sink in the denominator and a zero bias outside the relative table.
fn attend(s:&Visit,q:&[f32],r:&[f32],bias:&[f32],sink:&[f32],heads:usize,kv:usize)->Result<Vec<f32>>{
    ensure!(heads>0&&kv>0&&heads%kv==0&&q.len()==heads*128&&r.len()==heads*16&&sink.len()==heads&&bias.len()%16==0,"invalid attention shapes");
    ensure!(!s.key.is_empty()&&s.key.len()==s.value.len(),"invalid cache");let n=s.key.len();let mut out=vec![0.;heads*128];
    for h in 0..heads{let kh=h/(heads/kv);let qh=&q[h*128..(h+1)*128];let rh=&r[h*16..(h+1)*16];let mut scores=Vec::with_capacity(n);let mut max=sink[h];
        for(i,k)in s.key.iter().enumerate(){let dist=n-1-i;let rel=if dist<bias.len()/16{dot(rh,&bias[dist*16..(dist+1)*16])}else{0.};let score=dot(qh,&k[kh*128..(kh+1)*128])/128f32.sqrt()+rel;max=max.max(score);scores.push(score);}
        let mut z=(sink[h]-max).exp();for(i,score)in scores.into_iter().enumerate(){let w=(score-max).exp();z+=w;let v=&s.value[i][kh*128..(kh+1)*128];for j in 0..128{out[h*128+j]+=w*v[j];}}for j in 0..128{out[h*128+j]/=z;}
    }Ok(out)
}
// All weight views borrow the read-only GGUF mapping through Engine<'a>.
// The mapping is kept alive until every command completes and every view is dropped.
struct WeightView { buffer:Buffer, offset:u64 }
struct Timer<'a> { start:Instant, nanos:&'a Cell<u128> }
impl<'a> Timer<'a> { fn new(nanos:&'a Cell<u128>,calls:&'a Cell<u64>)->Self {calls.set(calls.get()+1);Self{start:Instant::now(),nanos}} }
impl Drop for Timer<'_>{fn drop(&mut self){self.nanos.set(self.nanos.get()+self.start.elapsed().as_nanos());}}
#[derive(Default)]struct Stats { dense_ns:Cell<u128>,dense_calls:Cell<u64>,moe_ns:Cell<u128>,moe_calls:Cell<u64>,copy_bytes:Cell<u64>,mapped_bytes:Cell<u64> }
fn dispatch_fast(enc: &ComputeCommandEncoderRef, p: &ComputePipelineStateRef,
                 bufs: &[(&Buffer, u64)], grid: MTLSize) {
    enc.set_compute_pipeline_state(p);
    for (i, (buffer, offset)) in bufs.iter().enumerate() {
        enc.set_buffer(i as u64, Some(*buffer), *offset);
    }
    enc.dispatch_thread_groups(grid, MTLSize::new(128,1,1));
}
fn encode_fast(cmd: &CommandBufferRef, p: &ComputePipelineStateRef,
               bufs: &[(&Buffer,u64)], grid: MTLSize) {
    let encoder = cmd.new_compute_command_encoder();
    dispatch_fast(encoder, p, bufs, grid);
    encoder.end_encoding();
}
fn encode_apex(cmd:&CommandBufferRef,p:&ComputePipelineStateRef,bufs:&[(&Buffer,u64)],grid:MTLSize,threads:u64){
    let enc=cmd.new_compute_command_encoder();enc.set_compute_pipeline_state(p);for(i,(b,o))in bufs.iter().enumerate(){enc.set_buffer(i as u64,Some(*b),*o);}enc.dispatch_thread_groups(grid,MTLSize::new(threads,1,1));enc.end_encoding();
}
// Encode dependent dispatches in one compute pass. Explicit resource barriers
// retain the original producer/consumer ordering without ending each encoder.
fn chain_dispatch(enc: &ComputeCommandEncoderRef, p: &ComputePipelineStateRef,
                  bufs: &[(&Buffer,u64)], grid: MTLSize, threads: u64, groups: bool) {
    enc.set_compute_pipeline_state(p);
    for (i, (b, offset)) in bufs.iter().enumerate() {
        enc.set_buffer(i as u64, Some(*b), *offset);
    }
    let size = MTLSize::new(threads, 1, 1);
    if groups { enc.dispatch_thread_groups(grid, size); }
    else { enc.dispatch_threads(grid, size); }
}
fn map_weight(dev:&DeviceRef,g:&Gguf,offset:usize,len:usize)->Option<WeightView>{
    // Metal requires page-aligned region. Apple Silicon macOS uses 16 KiB pages;
    // query the real page size instead of assuming that value.
    unsafe extern "C" { fn getpagesize()->std::ffi::c_int; }
    let page=usize::try_from(unsafe{getpagesize()}).ok()?;
    if !page.is_power_of_two() || len==0 || offset%4!=0{return None;}
    let start=offset&!(page-1);let end=offset.checked_add(len)?.checked_add(page-1)?&!(page-1);
    if end>g.bytes.len() || end<=start || (end-start) as u64>dev.max_buffer_length(){return None;}
    let ptr=unsafe{g.bytes.as_ptr().add(start)};
    if ptr as usize%page!=0{return None;}
    // metal-rs's convenience method returns a non-null Buffer; use ObjC directly
    // to check a possible nil allocation before constructing the Rust owner.
    let raw: *mut objc::runtime::Object=unsafe{
        let d: *mut objc::runtime::Object=dev.as_ptr().cast();
        let p: *const std::ffi::c_void=ptr.cast();
        let nil: *mut objc::runtime::Object=std::ptr::null_mut();
        msg_send![d, newBufferWithBytesNoCopy:p length:(end-start) as u64 options:MTLResourceOptions::StorageModeShared.bits() deallocator:nil]
    };
    if raw.is_null(){return None;}
    let buffer=unsafe{Buffer::from_ptr(raw.cast())};
    Some(WeightView{buffer,offset:(offset-start)as u64})
}
#[derive(Default)]struct TokenWork{cur:Vec<f32>,blocks:Vec<Vec<f32>>,prelude:Vec<Vec<f32>>,pre_cur:Vec<f32>,bank:Vec<Vec<f32>>,bank_last:Vec<f32>}
struct VisitPrep{inp:[Vec<f32>;3],messages:Option<[Vec<f32>;4]>,swa:bool,shared:bool}
struct KvGpu { key:Buffer,value:Buffer,width:usize }
struct Checkpoint {pos:usize,conv:Vec<(Conv,Conv,Conv,Conv,usize)>}
#[derive(Default)]
struct VisitPrefixes {
    keys: Vec<Conv>,
    values: Vec<Conv>,
    attention: Vec<Conv>,
    ffn: Vec<Conv>,
}
fn read_f32(b:&Buffer,n:usize)->Vec<f32>{assert!(n*4<=b.length() as usize);unsafe{std::slice::from_raw_parts(b.contents().cast::<f32>(),n)}.to_vec()}
fn write_shared<T:Copy>(b:&Buffer,data:&[T],offset:usize){let n=std::mem::size_of_val(data);assert!(offset+n<=b.length() as usize);unsafe{std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(),b.contents().cast::<u8>().add(offset),n);}}
fn graph_flag(args: &[String], flag: &str) -> bool {
    const FAST: &[&str] = &[
        "--apex-graph", "--apex-packed-quant", "--apex-wide-decode",
        "--apex-concurrent-projections", "--apex-graph-controller-fusion", "--hypercache",
    ];
    args.iter().any(|arg| arg == flag || (arg == "--apex-fast" && FAST.contains(&flag)))
}

struct Engine<'a>{decode_lib:Library,g:&'a Gguf,dev:Device,q:CommandQueue,dp:ComputePipelineState,mv:ComputePipelineState,act:ComputePipelineState,mix:ComputePipelineState,grid:Buffer,state:Vec<Visit>,pos:usize,ctx:usize,fast_dense:ComputePipelineState,fast_expert:ComputePipelineState,views:RefCell<HashMap<String,Option<WeightView>>>,stats:Stats,copy_only:bool,arena:RefCell<HashMap<String,Buffer>>,constants:RefCell<HashMap<String,Buffer>>,float_cache:RefCell<HashMap<String,Rc<[f32]>>>,gpu_kv:Vec<Option<KvGpu>>,multi_dense:ComputePipelineState,loop_queries:Vec<f32>,loop_kvqueries:Vec<f32>,route_gpu:ComputePipelineState,gate_situ:ComputePipelineState,attn_tile:ComputePipelineState,attn_merge:ComputePipelineState,ap_down_separate:ComputePipelineState,cpu_attention:bool,cpu_routing:bool,serial_projections:bool,gpu_moe_calls:Cell<u64>,attn_calls:Cell<u64>,batch_calls:Cell<u64>,multi_calls:Cell<u64>,arena_allocs:Cell<u64>,ap_gate:ComputePipelineState,ap_down:ComputePipelineState,ap_head:ComputePipelineState,ap_groups:u64,ap_fused:bool,ap_pair:bool,ap_vocab:bool,
    grouped_moe: bool,
    group_experts: ComputePipelineState,
    group_projection: ComputePipelineState,
    group_situ: ComputePipelineState,
    grouped_slots: Cell<u64>,
    distinct_experts: Cell<u64>,
    repack_gate: ComputePipelineState,
    repack_layers: usize,
    core_passes: usize,
    repacked: RefCell<HashMap<usize, Buffer>>,
    trace_gpu_time: bool,
    spin_wait: bool,
    concurrent_projections: bool,
    fuse_attention: bool,
    fa_clip: ComputePipelineState,
    fa_conv: ComputePipelineState,
    chain_moe: bool,
    gpu_seconds: Cell<[f64; 5]>,
    gpu_submissions: Cell<[u64; 5]>,

}
impl<'a> Engine<'a>{
fn new(g:&'a Gguf,ctx:usize,repack_mib:usize,core_passes:usize)->Result<Self>{
    // NEXUS_LOOP_COMPAT: both representations retain 48 logical visits.
    let arch = g.text("general.architecture")?;
    let mainline = arch == "inkling2_loop";
    ensure!(arch == "inkling2" || mainline, "unsupported model architecture {arch}");
    ensure!(g.tensors.len() == if mainline { 744 } else { 734 }, "unsupported model layout");
    for (k,v) in [("embedding_length",2304),("expert_count",128),("expert_used_count",8),("expert_feed_forward_length",1152),("vocab_size_unpadded",200058),("attention.sliding_window",1024)] {
        ensure!(g.uint(&format!("{arch}.{k}"))? == v, "unsupported Inkling metadata: {k}");
    }
    if mainline {
        for (k,v) in [("block_count",24),("loop.count",3),("loop.start",6),("loop.end",18),("loop.gate_rank",64),("loop.varying",0)] {
            ensure!(g.uint(&format!("{arch}.{k}"))? == v, "unsupported mainline metadata: {k}");
        }
        for (name,t) in &g.tensors {
            if name.ends_with("_exps.weight") { layout(t.kind).with_context(|| format!("unsupported expert tensor {name}"))?; }
            else if t.dims.len() == 2 { dense_layout(t.kind).with_context(|| format!("unsupported dense tensor {name}"))?; }
        }
    } else {
        for (k,v) in [("block_count",48),("num_loops",3),("loop.core_start",6),("loop.core_end",18)] {
            ensure!(g.uint(&format!("{arch}.{k}"))? == v, "unsupported Inkling metadata: {k}");
        }
    }
let flags: Vec<_> = env::args().collect();
    let graph_requested=graph_flag(&flags,"--apex-graph") || flags.iter().any(|a|a=="--effort");
    let ctx_limit=if graph_requested {65536}else{1024};
    ensure!((1..=ctx_limit).contains(&ctx),"context must be 1..={ctx_limit} with this backend");
    if ctx > 1024 {
        ensure!(g.uint(&format!("{arch}.context_length"))? >= ctx as u64
            && g.uint(&format!("{arch}.attention.log_scale_floor"))? == 8192, "unsupported long-context position scale");
        ensure!(!env::args().any(|a| a.starts_with("--self-test") || a=="--oracle"),"long context requires graph generation");
    }
    ensure!((1..=3).contains(&core_passes), "--apex-core-passes must be 1, 2 or 3");
    let dev=Device::system_default().context("no Metal")?;let source=concat!(include_str!("../../kernels/inkling_expert_probe.metal"),"\n",include_str!("../../kernels/inkling_moe.metal"),"\n",include_str!("../../kernels/inkling_all_moe.metal"),"\n",include_str!("../../kernels/inkling_dense.metal"),"\n",include_str!("../../kernels/hydra_turbo.metal"),"\n",include_str!("../../kernels/hydra_nexus.metal"),"\n",include_str!("../../kernels/hydra_apex.metal"));
    let pair_requested = graph_requested && (flags.windows(2).any(|a|a[0]=="--speculate" && a[1]=="2") || flags.iter().any(|a|a=="--bench-perfect-draft"));
    let lut_requested = flags.iter().any(|a|a=="--apex-graph-iq-table");
    let mut source = std::borrow::Cow::Borrowed(source);
    if pair_requested { source.to_mut().push_str(concat!("\n", include_str!("../../kernels/inkling_verify.metal"))); }
    if lut_requested { source.to_mut().push_str(concat!("\n",include_str!("../../kernels/inkling_iq_table.metal"))); }
    if graph_flag(&flags,"--apex-packed-quant") || flags.iter().any(|a| matches!(a.as_str(), "--self-test-packed" | "--self-test-wide")) {
        source.to_mut().push_str(concat!("\n", include_str!("../../kernels/gall_packed.metal")));
    }
    if graph_flag(&flags,"--apex-wide-decode") || flags.iter().any(|a| a == "--self-test-wide") {
        source.to_mut().push_str(concat!("\n", include_str!("../../kernels/inkling_wide_decode.metal")));
        if pair_requested {
            source.to_mut().push_str(concat!("\n", include_str!("../../kernels/inkling_wide_verify.metal")));
        }
    }
    let lib=dev.new_library_with_source(&source,&CompileOptions::new()).map_err(|e|anyhow!("Metal compile: {e}"))?;
    let dp=pipeline(&dev,&lib,"hydra_dense")?;let mv=pipeline(&dev,&lib,"expert_all_batch")?;let act=pipeline(&dev,&lib,"situ_batch")?;let mix=pipeline(&dev,&lib,"combine_experts")?;ensure!(dp.thread_execution_width()==32&&mv.thread_execution_width()==32,"expected SIMD32");
    let legacy_dot=env::args().any(|x|x=="--legacy-dot");let fast_dense=pipeline(&dev,&lib,if legacy_dot{"hydra_dense_4rows"}else if env::args().any(|x|x=="--apex-legacy-dense"){"nx_dense_block4"}else{"ap_dense4"})?;let fast_expert=pipeline(&dev,&lib,if legacy_dot{"hydra_expert_indexed_4rows"}else{"nx_expert_block4"})?;
    for p in [&fast_dense,&fast_expert]{ensure!(p.thread_execution_width()==32&&p.max_total_threads_per_threadgroup()>=128,"requires SIMD32 and 128 threads");}
    let multi_dense=pipeline(&dev,&lib,"nx_dense_multi")?;ensure!(multi_dense.thread_execution_width()==32&&multi_dense.max_total_threads_per_threadgroup()>=128,"multi-vector kernel requires SIMD32");let (loop_queries, loop_kvqueries) = if mainline {
        let mut qf = Vec::with_capacity(D*24);
        let mut kv = Vec::with_capacity(D*24);
        for l in 6..18 {
            let m = floats(g, &format!("blk.{l}.loop_msg_query.weight"), &[D as u64,4])?;
            // Mainline rows [Q,K,V,FFN] become old banks [Q,FFN] and [K,V].
            qf.extend_from_slice(&m[..D]); qf.extend_from_slice(&m[3*D..4*D]);
            kv.extend_from_slice(&m[D..3*D]);
        }
        (qf,kv)
    } else { (floats(g,"loop_res_query.weight",&[D as u64,24])?,floats(g,"loop_kv_res_query.weight",&[D as u64,24])?) };let route_gpu=pipeline(&dev,&lib,if env::args().any(|x|x=="--apex-legacy-route"){"nx_route"}else{"ap_route32"})?;let gate_situ=pipeline(&dev,&lib,"nx_gate_situ")?;let attn_tile=pipeline(&dev,&lib,"nx_attn_tile")?;let attn_merge=pipeline(&dev,&lib,"nx_attn_merge")?;
    ensure!(gate_situ.thread_execution_width()==32&&gate_situ.max_total_threads_per_threadgroup()>=128&&attn_tile.thread_execution_width()==32&&attn_merge.thread_execution_width()==32,"NEXUS requires SIMD32");
    let ap_down_separate = pipeline(&dev,&lib,"ap_down4")?;let ap_gate=pipeline(&dev,&lib,"ap_gate_pair")?;let ap_down=pipeline(&dev,&lib,"ap_down_mix")?;let ap_head=pipeline(&dev,&lib,"ap_head_pair")?;
    let ap_groups=env::var("HYDRA_APEX_GROUPS").unwrap_or_else(|_|"4".into()).parse::<u64>()?;ensure!([2,4,8].contains(&ap_groups),"HYDRA_APEX_GROUPS must be 2, 4 or 8");for p in [&ap_gate,&ap_head]{ensure!(p.thread_execution_width()==32&&p.max_total_threads_per_threadgroup()>=ap_groups*32,"unsupported APEX tile size");}
    let ap_fused=!env::args().any(|x|x=="--apex-legacy-down")&&ap_down.thread_execution_width()==32&&ap_down.max_total_threads_per_threadgroup()>=256;let ap_pair=!env::args().any(|x|x=="--apex-legacy-gate");let ap_vocab=!env::args().any(|x|x=="--apex-legacy-head");
    let group_experts = pipeline(&dev, &lib, "ap_group_experts")?;
    let group_projection = pipeline(&dev, &lib, "ap_group_projection")?;
    let group_situ = pipeline(&dev, &lib, "ap_group_situ")?;
    ensure!(group_projection.thread_execution_width() == 32
        && group_projection.max_total_threads_per_threadgroup() >= 128, "unsupported grouped expert pipeline");
    let repack_gate = pipeline(&dev, &lib, "ap_repacked_gate")?;
    ensure!(repack_gate.thread_execution_width() == 32
        && repack_gate.max_total_threads_per_threadgroup() >= ap_groups*32, "unsupported APEX repack tile size");
    let available = dev.recommended_max_working_set_size()
        .saturating_sub(g.bytes.len() as u64 + 512 * 1024 * 1024) as usize;
    let budget = repack_mib.checked_mul(1024 * 1024).context("repack budget overflow")?.min(available);
    let repack_layers = (budget / PACKED_IQ_LAYER_BYTES).min(24);
    if repack_mib != 0 {
        eprintln!("APEX REPACK layers={repack_layers} extra_MiB={} Metal_headroom_MiB={}",
            repack_layers * PACKED_IQ_LAYER_BYTES / (1024 * 1024), available / (1024 * 1024));
        ensure!(repack_layers > 0, "repack budget or Metal headroom is below one layer");
        ensure!(PACKED_IQ_LAYER_BYTES as u64 <= dev.max_buffer_length(), "repack buffer exceeds Metal device limit");
    }
    let fa_clip=pipeline(&dev,&lib,"fa_clip")?;let fa_conv=pipeline(&dev,&lib,"fa_conv_cache")?;
    ensure!(fa_clip.thread_execution_width()==32&&fa_conv.thread_execution_width()==32,"fused attention requires SIMD32");
    let grid=buffer(&dev,GRID);let q=dev.new_command_queue();Ok(Self{decode_lib:lib,g,dev,q,dp,mv,act,mix,grid,state:(0..48).map(|_|Visit::default()).collect(),pos:0,ctx,fast_dense,fast_expert,views:RefCell::new(HashMap::new()),stats:Stats::default(),copy_only:env::args().any(|x|x=="--copy-weights"),arena:RefCell::new(HashMap::new()),constants:RefCell::new(HashMap::new()),float_cache:RefCell::new(HashMap::new()),gpu_kv:(0..48).map(|_|None).collect(),multi_dense,loop_queries,loop_kvqueries,route_gpu,gate_situ,attn_tile,attn_merge,ap_down_separate,cpu_attention:env::args().any(|x|x=="--cpu-attention"),cpu_routing:env::args().any(|x|x=="--cpu-routing"),serial_projections:env::args().any(|x|x=="--serial-projections"),gpu_moe_calls:Cell::new(0),attn_calls:Cell::new(0),batch_calls:Cell::new(0),multi_calls:Cell::new(0),arena_allocs:Cell::new(0),ap_gate,ap_down,ap_head,ap_groups,ap_fused,ap_pair,ap_vocab,
        grouped_moe: env::args().any(|arg| arg == "--apex-grouped-moe"),
        group_experts, group_projection, group_situ,
        grouped_slots: Cell::new(0), distinct_experts: Cell::new(0),
        repack_gate, repack_layers, core_passes, repacked: RefCell::new(HashMap::new()),
        trace_gpu_time: env::args().any(|arg| arg == "--apex-profile"),
        spin_wait: env::args().any(|arg| arg == "--apex-spin-wait"),
        concurrent_projections: graph_flag(&flags,"--apex-concurrent-projections"),
        fuse_attention: env::args().any(|arg| arg == "--apex-fused-attention"),
        fa_clip, fa_conv,
        chain_moe: env::args().any(|arg| arg == "--apex-chain-moe"),
        gpu_seconds: Cell::new([0.;5]), gpu_submissions: Cell::new([0;5]),
    })
}
fn prepare_view(&self,name:&str,len:usize)->Result<()> {
    if self.copy_only || self.views.borrow().contains_key(name){return Ok(());}
    let t=self.g.tensors.get(name).context("missing tensor for Metal view")?;
    ensure!(len<=t.span,"mapped view beyond tensor");
    let view=map_weight(&self.dev,self.g,t.offset,len);
    if view.is_some(){self.stats.mapped_bytes.set(self.stats.mapped_bytes.get()+len as u64);}
    self.views.borrow_mut().insert(name.into(),view);Ok(())
}
fn copied(&self,n:usize){self.stats.copy_bytes.set(self.stats.copy_bytes.get()+n as u64);}
fn report(&self){eprintln!("TURBO PROFILE dense_calls={} dense_wall_ms={:.1} moe_calls={} moe_wall_ms={:.1} (includes router dense calls) mapped_views={} mapped_tensor_GiB={:.3} copied_weight_GiB={:.3}",self.stats.dense_calls.get(),self.stats.dense_ns.get() as f64/1e6,self.stats.moe_calls.get(),self.stats.moe_ns.get()as f64/1e6,self.views.borrow().values().filter(|v|v.is_some()).count(),self.stats.mapped_bytes.get() as f64/1073741824.,self.stats.copy_bytes.get() as f64/1073741824.);}
fn slot(&self,name:&str,bytes:usize)->Buffer{
    let mut a=self.arena.borrow_mut();let size=bytes.max(1).div_ceil(256)*256;
    if a.get(name).map_or(true,|b|b.length()<size as u64){a.insert(name.into(),self.dev.new_buffer(size as u64,MTLResourceOptions::StorageModeShared));self.arena_allocs.set(self.arena_allocs.get()+1);}
    (&**a.get(name).unwrap()).to_owned()
}
fn upload<T:Copy>(&self,name:&str,data:&[T])->Buffer{let b=self.slot(name,std::mem::size_of_val(data));write_shared(&b,data,0);b}
fn constant<T:Copy>(&self,name:&str,data:&[T])->Buffer{let mut c=self.constants.borrow_mut();let b=c.entry(name.into()).or_insert_with(||buffer(&self.dev,data));(&**b).to_owned()}
fn f(&self, name: &str) -> Result<Rc<[f32]>> {
    if let Some(values) = self.float_cache.borrow().get(name) { return Ok(Rc::clone(values)); }
    let tensor = self.g.tensors.get(name).with_context(|| format!("missing {name}"))?;
    let values: Rc<[f32]> = floats(self.g, name, &tensor.dims)?.into();
    self.float_cache.borrow_mut().insert(name.into(), Rc::clone(&values));
    Ok(values)
}
fn complete(&self, cmd: &CommandBufferRef, what: &str) -> Result<()> {
    cmd.commit();
    if self.spin_wait {
        let limit = Instant::now() + std::time::Duration::from_micros(1500);
        loop {
            let status = cmd.status();
            if matches!(status, MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
                || Instant::now() >= limit { break; }
            std::hint::spin_loop();
        }
    }
    // Always wait for Metal completion before reading shared buffer contents.
    if cmd.status() != MTLCommandBufferStatus::Completed { cmd.wait_until_completed(); }
    if cmd.status() != MTLCommandBufferStatus::Completed {
        let error: *mut objc::runtime::Object = unsafe { msg_send![cmd,error] };
        if !error.is_null() {
            let desc: *mut objc::runtime::Object = unsafe { msg_send![error,localizedDescription] };
            let code: isize = unsafe { msg_send![error,code] };
            if !desc.is_null() {
                let ptr: *const std::ffi::c_char = unsafe { msg_send![desc,UTF8String] };
                if !ptr.is_null() { anyhow::bail!("Metal failed: {what} (code {code}): {}",unsafe {std::ffi::CStr::from_ptr(ptr)}.to_string_lossy()); }
            }
        }
        anyhow::bail!("Metal failed: {what} (status {:?})",cmd.status());
    }
    if self.trace_gpu_time {
        let group = match what {
            "GPU MoE" | "grouped GPU MoE" => 0,
            "tiled attention" => 1,
            "batched projections" | "multi-vector projections" => 2,
            "mapped dense" | "copied dense" => 3,
            _ => 4,
        };
        let start: f64 = unsafe { msg_send![cmd, GPUStartTime] };
        let end: f64 = unsafe { msg_send![cmd, GPUEndTime] };
        let mut seconds = self.gpu_seconds.get();
        let mut submissions = self.gpu_submissions.get();
        seconds[group] += (end-start).max(0.);
        submissions[group] += 1;
        self.gpu_seconds.set(seconds);
        self.gpu_submissions.set(submissions);
    }
    Ok(())
}
fn nexus_report(&self){let a=self.arena.borrow();eprintln!("NEXUS PROFILE gpu_moe={} gpu_attention={} projection_batches={} multi_vector_dispatches={} arena_allocations={} arena_MiB={:.2} kv_MiB={:.2}",self.gpu_moe_calls.get(),self.attn_calls.get(),self.batch_calls.get(),self.multi_calls.get(),self.arena_allocs.get(),a.values().map(|b|b.length()).sum::<u64>() as f64/1048576.,self.gpu_kv.iter().flatten().map(|v|v.key.length()+v.value.length()).sum::<u64>() as f64/1048576.);}

fn dense(&self,name:&str,x:&[f32])->Result<Vec<f32>>{
    let _timer=Timer::new(&self.stats.dense_ns,&self.stats.dense_calls);let _pool=AutoreleasePool::new();let(w,c,r,s,k)=dense_span(self.g,name)?;ensure!(x.len()==c,"input dimension {name}: {} vs {c}",x.len());
    // Small controller matrices use CPU scalar reference. Large matrices stay packed on Metal.
    if k==0&&r*c<1_000_000 {let y=small_dense(w,x,r,c);ensure!(y.iter().all(|v|v.is_finite()),"nonfinite small dense {name}");return Ok(y);}
    // Tile large output matrix to cap temporary GPU memory and prevent u32 pointer overflow.
    let xb=self.upload("dense.x",x);
    self.prepare_view(name,w.len())?;
    {let views=self.views.borrow();if let Some(Some(wb))=views.get(name){
        let p=self.upload("dense.params",&[c as u32,r as u32,s as u32,k]);let y=self.slot("dense.y",r*4);
        let cmd=self.q.new_command_buffer();if self.ap_vocab&&name=="output.weight"{encode_apex(cmd,&self.ap_head,&[(&wb.buffer,wb.offset),(&xb,0),(&y,0),(&p,0)],MTLSize::new((r as u64).div_ceil(2*self.ap_groups),1,1),self.ap_groups*32);}else{encode_fast(cmd,&self.fast_dense,&[(&wb.buffer,wb.offset),(&xb,0),(&y,0),(&p,0)],MTLSize::new(r.div_ceil(4)as u64,1,1));}self.complete(cmd, "mapped dense").with_context(|| format!("dense {name}"))?;
        let out=unsafe{std::slice::from_raw_parts(y.contents().cast::<f32>(),r)}.to_vec();ensure!(out.iter().all(|v|v.is_finite()),"nonfinite dense {name}");return Ok(out);
    }}
    let tile=(32*1024*1024/s).max(1);let mut out=Vec::with_capacity(r);
    for start in (0..r).step_by(tile){let _tilepool=AutoreleasePool::new();let n=tile.min(r-start);self.copied(n*s);let wb=self.upload("dense.fallback.w",&w[start*s..(start+n)*s]);let p=self.upload("dense.fallback.params",&[c as u32,n as u32,s as u32,k]);let y=self.slot("dense.fallback.y",n*4);
        let cmd=self.q.new_command_buffer();encode(cmd,&self.dp,&[&wb,&xb,&y,&p],MTLSize::new(n as u64,1,1),true);self.complete(cmd, "copied dense").with_context(|| format!("dense {name}"))?;out.extend_from_slice(unsafe{std::slice::from_raw_parts(y.contents().cast::<f32>(),n)});
    }ensure!(out.iter().all(|v|v.is_finite()),"nonfinite dense output {name}");Ok(out)
}
fn dense_multi(&self, name: &str, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
    self.dense_multi_jobs(&[(name, &refs)])?.pop().context("missing projection")
}
fn dense_multi_jobs(&self, jobs: &[(&str, &[&[f32]])]) -> Result<Vec<Vec<Vec<f32>>>> {
    let _pool = AutoreleasePool::new();
    let mut shapes = Vec::with_capacity(jobs.len());
    for &(name, xs) in jobs {
        ensure!((1..=8).contains(&xs.len()), "multi-vector width must be 1..8");
        let (weights, cols, rows, stride, kind) = dense_span(self.g, name)?;
        ensure!(xs.iter().all(|x| x.len() == cols), "bad multi-vector dimensions");
        self.prepare_view(name, weights.len())?;
        shapes.push((cols, rows, stride, kind));
    }
    let views = self.views.borrow();
    if jobs.iter().any(|(name, xs)| xs.len() == 1 || !matches!(views.get(*name), Some(Some(_)))) {
        drop(views);
        return jobs.iter().map(|(name, xs)| xs.iter().map(|x| self.dense(name, x)).collect()).collect();
    }
    let cmd = self.q.new_command_buffer();
    let encoder = if self.concurrent_projections {
        cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent)
    } else {
        cmd.new_compute_command_encoder()
    };
    let mut outputs = Vec::with_capacity(jobs.len());
    let mut uploaded: Vec<(&[&[f32]], Buffer)> = Vec::with_capacity(jobs.len());
    for (i, (&(name, xs), &(cols, rows, stride, kind))) in jobs.iter().zip(&shapes).enumerate() {
        let view = views[name].as_ref().context("missing packed projection")?;
        let x = if let Some((_, existing)) = uploaded.iter().find(|(key, _)| std::ptr::eq(*key, xs)) {
            existing.clone()
        } else {
            let flat: Vec<_> = xs.iter().flat_map(|x| x.iter().copied()).collect();
            let x = self.upload(&format!("multi.{i}.x"), &flat);
            uploaded.push((xs, x.clone()));
            x
        };
        let params = self.upload(&format!("multi.{i}.params"),
            &[cols as u32, rows as u32, stride as u32, kind, xs.len() as u32]);
        let output = self.slot(&format!("multi.{i}.out"), xs.len() * rows * 4);
        dispatch_fast(encoder, &self.multi_dense,
            &[(&view.buffer,view.offset),(&x,0),(&output,0),(&params,0)],
            MTLSize::new(rows.div_ceil(4) as u64, 1, 1));
        outputs.push((output, xs.len(), rows));
    }
    encoder.end_encoding();
    self.complete(cmd, "multi-vector projections")?;
    self.multi_calls.set(self.multi_calls.get() + jobs.len() as u64);
    outputs.into_iter().map(|(buffer, count, rows)| {
        let out = read_f32(&buffer, count * rows);
        ensure!(out.iter().all(|x| x.is_finite()), "nonfinite multi-vector output");
        Ok(out.chunks_exact(rows).map(|x| x.to_vec()).collect())
    }).collect()
}
fn project_batch(&self,jobs:&[(&str,&[f32])])->Result<Vec<Vec<f32>>>{
    if self.serial_projections{return jobs.iter().map(|(n,x)|self.dense(n,x)).collect();}
    let _pool=AutoreleasePool::new();let mut shapes=Vec::with_capacity(jobs.len());
    for &(name,x) in jobs{let(w,c,r,s,k)=dense_span(self.g,name)?;ensure!(x.len()==c,"bad projection input {name}");self.prepare_view(name,w.len())?;shapes.push((c,r,s,k));}
    let views=self.views.borrow();if !jobs.iter().all(|(n,_)|matches!(views.get(*n),Some(Some(_)))){drop(views);return jobs.iter().map(|(n,x)|self.dense(n,x)).collect();}
    let cmd = self.q.new_command_buffer();
    let encoder = if self.concurrent_projections {
        cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent)
    } else {
        cmd.new_compute_command_encoder()
    };
    let mut outputs = Vec::with_capacity(jobs.len());
    let mut uploaded: Vec<(&[f32], Buffer)> = Vec::with_capacity(jobs.len());
    for (i, (&(name, x), &(cols, rows, stride, kind))) in jobs.iter().zip(&shapes).enumerate() {
        let view = views[name].as_ref().context("missing packed projection")?;
        let input = if let Some((_, buffer)) = uploaded.iter().find(|(key, _)| std::ptr::eq(*key, x)) {
            buffer.clone()
        } else {
            let buffer = self.upload(&format!("batch.{i}.x"), x);
            uploaded.push((x, buffer.clone()));
            buffer
        };
        let params = self.upload(&format!("batch.{i}.params"), &[cols as u32, rows as u32, stride as u32, kind]);
        let output = self.slot(&format!("batch.{i}.y"), rows * 4);
        dispatch_fast(encoder, &self.fast_dense, &[(&view.buffer,view.offset),(&input,0),(&output,0),(&params,0)],
            MTLSize::new(rows.div_ceil(4) as u64, 1, 1));
        outputs.push((output, rows));
    }
    encoder.end_encoding();
    self.complete(cmd, "batched projections")?;
    self.batch_calls.set(self.batch_calls.get()+1);
    outputs.iter().map(|(b,n)|{let v=read_f32(b,*n);ensure!(v.iter().all(|x|x.is_finite()),"nonfinite projection");Ok(v)}).collect()
}
fn control(&self,l:usize,kind:&str,x:&[f32],msg:&[f32])->Result<Vec<f32>>{let mut h=rms(x);h.extend(rms(msg));let p=format!("blk.{l}.loop_{kind}");let z=self.dense(&format!("{p}_down.weight"),&h)?;let gain=self.dense(&format!("{p}_gain.weight"),&z)?;let forget=self.dense(&format!("{p}_forget.weight"),&z)?;ensure!(gain.len()==D&&forget.len()==D,"bad controller shape");Ok((0..D).map(|i|(1.-forget[i].tanh())*x[i]+gain[i].tanh()*msg[i]).collect())}
fn repacked_gate_weights(&self, l: usize, name: &str, len: usize, kind: u32) -> Result<Option<Buffer>> {
    // Prioritize the twelve physical layers visited in all three loops.
    let priority = match l { 6..=17 => l - 6, 0..=5 => l + 12, _ => l };
    if priority >= self.repack_layers || !matches!(kind, 16 | 17 | 18 | 22) { return Ok(None); }
    let mut cached = self.repacked.borrow_mut();
    if let Some(weights) = cached.get(&l) { return Ok(Some(weights.clone())); }
    let tensor = self.g.tensors.get(name).context("missing repack tensor")?;
    let (_, block_bytes) = layout(kind)?;
    let input = &self.g.bytes[tensor.offset..tensor.offset + len];
    let blocks = PACKED_IQ_LAYER_BYTES / (PACKED_IQ_WORDS * 4);
    ensure!(input.len() == blocks * block_bytes, "invalid IQ repack tensor size");
    let weights = self.dev.new_buffer(PACKED_IQ_LAYER_BYTES as u64, MTLResourceOptions::StorageModeShared);
    // Fresh allocation, and no GPU command can reference it until all CPU workers join.
    let output = unsafe { std::slice::from_raw_parts_mut(weights.contents().cast::<u32>(), blocks * PACKED_IQ_WORDS) };
    let workers = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let chunk = blocks.div_ceil(workers);
    std::thread::scope(|scope| {
        for (source, dest) in input.chunks(chunk * block_bytes).zip(output.chunks_mut(chunk * PACKED_IQ_WORDS)) {
            scope.spawn(move || {
                for (block, packed) in source.chunks_exact(block_bytes).zip(dest.chunks_exact_mut(PACKED_IQ_WORDS)) {
                    repack_iq_block(block, kind, packed);
                }
            });
        }
    });
    cached.insert(l, weights.clone());
    Ok(Some(weights))
}
fn moe_gpu(&self, l: usize, input: &[f32]) -> Result<Option<Vec<f32>>> {
    Ok(self.moe_gpu_batch(l, &[input])?.and_then(|mut outputs| outputs.pop()))
}
fn moe_gpu_batch(&self,l:usize,inputs:&[&[f32]])->Result<Option<Vec<Vec<f32>>>>{
    let count = inputs.len();
    ensure!((1..=8).contains(&count), "invalid MoE batch width");
    let slots = count * K;
    if self.cpu_routing||self.copy_only{return Ok(None);}let _pool=AutoreleasePool::new();let name=|s:&str|format!("blk.{l}.{s}");
    let up_name=name("ffn_gate_up_exps.weight");let dn_name=name("ffn_down_exps.weight");
    let shape=|nm:&str,c:usize,r:usize,shared:bool|->Result<([u32;5],usize)>{let t=self.g.tensors.get(nm).context("missing expert tensor")?;ensure!(t.dims==[c as u64,r as u64,E as u64],"bad expert shape");let(n,b)=layout(t.kind)?;ensure!(c%n==0,"bad expert stride");let s=c/n*b;let len=s*r*E;ensure!(len<=t.span,"short expert tensor");Ok(([c as u32,r as u32,s as u32,t.kind,shared as u32],len))};
    let(up_params,up_len)=shape(&up_name,D,2*F,true)?;let(dn_params,dn_len)=shape(&dn_name,F,D,false)?;self.prepare_view(&up_name,up_len)?;self.prepare_view(&dn_name,dn_len)?;
    let views=self.views.borrow();let(Some(Some(up)),Some(Some(dn)))=(views.get(&up_name),views.get(&dn_name))else{return Ok(None);};
    let weights = self.f(&name("ffn_norm.weight"))?;
    let x: Vec<f32> = inputs.iter().flat_map(|input| norm(input, &weights)).collect();
    let xb = self.upload("moe.x", &x);
    let rn=name("ffn_gate_inp.weight");let(w,c,r,stride,kind)=dense_span(self.g,&rn)?;ensure!(c==D&&r==E&&kind==0,"bad router matrix");let router=self.constant(&rn,w);let rp=self.upload("moe.router.params",&[c as u32,r as u32,stride as u32,kind]);let logits=self.slot("moe.logits",count*E*4);
    let bn=name("exp_probs_b.bias");let bv=if self.g.tensors.contains_key(&bn){self.f(&bn)?}else{vec![0.;E].into()};ensure!(bv.len()==E,"bad bias shape");let bias=self.constant(&bn,&bv);
    let sn1=name("ffn_gate_up_exps.scale");let sn2=name("ffn_down_exps.scale");let us_all=self.constant(&sn1,&scales(self.g,&sn1)?);let ds_all=self.constant(&sn2,&scales(self.g,&sn2)?);
    let ids=self.slot("moe.ids",slots*4);let rw=self.slot("moe.route",slots*4);let us=self.slot("moe.us",slots*4);let ds=self.slot("moe.ds",slots*4);
    let up_p=self.upload("moe.up.params",&up_params);let dn_p=self.upload("moe.dn.params",&dn_params);let h=self.slot("moe.h",slots*F*4);let dy=self.slot("moe.dy",slots*D*4);let out=self.slot("moe.out",count*D*4);
    // Keep grouped, repacked and fallback modes on the original path.
    if self.chain_moe && count == 1 && self.repack_layers == 0 {
        let cmd = self.q.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        chain_dispatch(enc, &self.fast_dense,
            &[(&router,0),(&xb,0),(&logits,0),(&rp,0)],
            MTLSize::new(E.div_ceil(4) as u64,1,1),128,true);
        enc.memory_barrier_with_resources(&[&logits]);
        chain_dispatch(enc, &self.route_gpu,
            &[(&logits,0),(&bias,0),(&us_all,0),(&ds_all,0),
              (&ids,0),(&rw,0),(&us,0),(&ds,0)], MTLSize::new(1,1,1),32,true);
        enc.memory_barrier_with_resources(&[&ids,&rw,&us,&ds]);
        let gb = [(&up.buffer,up.offset),(&xb,0),(&h,0),(&up_p,0),(&self.grid,0),(&ids,0),(&us,0)];
        if self.ap_pair {
            chain_dispatch(enc,&self.ap_gate,&gb,
                MTLSize::new((F as u64).div_ceil(self.ap_groups),K as u64,1),self.ap_groups*32,true);
        } else {
            chain_dispatch(enc,&self.gate_situ,&gb,
                MTLSize::new(F.div_ceil(4) as u64,K as u64,1),128,true);
        }
        enc.memory_barrier_with_resources(&[&h]);
        if self.ap_fused {
            chain_dispatch(enc,&self.ap_down,
                &[(&dn.buffer,dn.offset),(&h,0),(&out,0),(&dn_p,0),(&self.grid,0),(&ids,0),(&ds,0),(&rw,0)],
                MTLSize::new(D as u64,1,1),256,true);
        } else {
            chain_dispatch(enc,&self.ap_down_separate,
                &[(&dn.buffer,dn.offset),(&h,0),(&dy,0),(&dn_p,0),(&self.grid,0),(&ids,0)],
                MTLSize::new(D.div_ceil(4) as u64,K as u64,1),128,true);
            enc.memory_barrier_with_resources(&[&dy]);
            chain_dispatch(enc,&self.mix,&[(&dy,0),(&ds,0),(&rw,0),(&out,0)],
                MTLSize::new(D as u64,1,1),32,false);
        }
        enc.end_encoding();
        self.complete(cmd,"GPU MoE")?;
        let values=read_f32(&out,D);
        ensure!(values.iter().all(|x|x.is_finite()),"nonfinite chained GPU MoE {l}");
        self.gpu_moe_calls.set(self.gpu_moe_calls.get()+1);
        return Ok(Some(vec![values]));
    }
    let cmd = self.q.new_command_buffer();
    for token in 0..count {
        let input_offset = (token * D * 4) as u64;
        let logit_offset = (token * E * 4) as u64;
        let route_offset = (token * K * 4) as u64;
        encode_fast(cmd, &self.fast_dense, &[(&router,0),(&xb,input_offset),(&logits,logit_offset),(&rp,0)],
            MTLSize::new(E.div_ceil(4) as u64, 1, 1));
        encode_apex(cmd, &self.route_gpu,
            &[(&logits,logit_offset),(&bias,0),(&us_all,0),(&ds_all,0),
              (&ids,route_offset),(&rw,route_offset),(&us,route_offset),(&ds,route_offset)],
            MTLSize::new(1,1,1), 32);
    }
    if count > 1 {
        let experts = self.slot("group.experts", slots * 4);
        let counts = self.slot("group.counts", slots * 4);
        let members = self.slot("group.members", slots * 8 * 4);
        let n = self.upload("group.slots", &[slots as u32]);
        let gu = self.slot("group.gate-up", slots * 2 * F * 4);
        encode_apex(cmd, &self.group_experts, &[(&ids,0),(&experts,0),(&counts,0),(&members,0),(&n,0)],
            MTLSize::new(1,1,1), 1);
        let group_grid = |rows: usize| MTLSize::new(rows.div_ceil(4) as u64, slots as u64, 1);
        encode_fast(cmd, &self.group_projection,
            &[(&up.buffer,up.offset),(&xb,0),(&gu,0),(&up_p,0),(&self.grid,0),
              (&experts,0),(&counts,0),(&members,0)], group_grid(2 * F));
        encode(cmd, &self.group_situ, &[&gu,&us,&h], MTLSize::new(F as u64, slots as u64, 1), false);
        encode_fast(cmd, &self.group_projection,
            &[(&dn.buffer,dn.offset),(&h,0),(&dy,0),(&dn_p,0),(&self.grid,0),
              (&experts,0),(&counts,0),(&members,0)], group_grid(D));
        for token in 0..count {
            let expert_offset = (token * K * D * 4) as u64;
            let route_offset = (token * K * 4) as u64;
            encode_apex(cmd, &self.mix,
                &[(&dy,expert_offset),(&ds,route_offset),(&rw,route_offset),(&out,(token * D * 4) as u64)],
                MTLSize::new((D / 32) as u64,1,1), 32);
        }
        self.complete(cmd, "grouped GPU MoE")?;
        let counts = unsafe { std::slice::from_raw_parts(counts.contents().cast::<u32>(), slots) };
        let distinct = counts.iter().take_while(|&&n| n != 0).count();
        self.grouped_slots.set(self.grouped_slots.get() + slots as u64);
        self.distinct_experts.set(self.distinct_experts.get() + distinct as u64);
        self.gpu_moe_calls.set(self.gpu_moe_calls.get() + count as u64);
        let values = read_f32(&out, count * D);
        ensure!(values.iter().all(|x| x.is_finite()), "nonfinite grouped GPU MoE {l}");
        return Ok(Some(values.chunks_exact(D).map(|x| x.to_vec()).collect()));
    }
    let gb=[(&up.buffer,up.offset),(&xb,0),(&h,0),(&up_p,0),(&self.grid,0),(&ids,0),(&us,0)];
    let gate_grid = MTLSize::new((F as u64).div_ceil(self.ap_groups), K as u64, 1);
    if self.ap_pair {
        if let Some(packed) = self.repacked_gate_weights(l, &up_name, up_len, up_params[3])? {
            encode_apex(cmd, &self.repack_gate, &[(&packed,0),(&xb,0),(&h,0),(&up_p,0),(&ids,0),(&us,0)],
                gate_grid, self.ap_groups * 32);
        } else {
            encode_apex(cmd, &self.ap_gate, &gb, gate_grid, self.ap_groups * 32);
        }
    } else {
        encode_fast(cmd, &self.gate_situ, &gb, MTLSize::new(F.div_ceil(4) as u64, K as u64, 1));
    }
    if self.ap_fused{encode_apex(cmd,&self.ap_down,&[(&dn.buffer,dn.offset),(&h,0),(&out,0),(&dn_p,0),(&self.grid,0),(&ids,0),(&ds,0),(&rw,0)],MTLSize::new(D as u64,1,1),256);}else{encode_fast(cmd,&self.ap_down_separate,&[(&dn.buffer,dn.offset),(&h,0),(&dy,0),(&dn_p,0),(&self.grid,0),(&ids,0)],MTLSize::new(D.div_ceil(4)as u64,K as u64,1));encode(cmd,&self.mix,&[&dy,&ds,&rw,&out],MTLSize::new(D as u64,1,1),false);}
    self.complete(cmd,"GPU MoE")?;let v=read_f32(&out,D);ensure!(v.iter().all(|x|x.is_finite()),"nonfinite GPU MoE {l}");self.gpu_moe_calls.set(self.gpu_moe_calls.get()+1);Ok(Some(vec![v]))
}
fn moe(&self,l:usize,input:&[f32])->Result<Vec<f32>>{let _timer=Timer::new(&self.stats.moe_ns,&self.stats.moe_calls);if let Some(v)=self.moe_gpu(l,input)?{return Ok(v);}
    let _pool=AutoreleasePool::new();let name=|s:&str|format!("blk.{l}.{s}");let x=norm(input,&self.f(&name("ffn_norm.weight"))?);let logits=self.dense(&name("ffn_gate_inp.weight"),&x)?;
    let bias=if self.g.tensors.contains_key(&name("exp_probs_b.bias")){self.f(&name("exp_probs_b.bias"))?}else{vec![0.;E].into()};let routes=route(&logits,&bias)?;
    let up_name=name("ffn_gate_up_exps.weight");let dn_name=name("ffn_down_exps.weight");
    let shape=|nm:&str,c:usize,r:usize,shared:bool|->Result<([u32;5],usize)>{let t=self.g.tensors.get(nm).context("missing expert tensor")?;ensure!(t.dims==[c as u64,r as u64,E as u64],"bad expert shape");let(n,b)=layout(t.kind)?;ensure!(c%n==0,"bad expert stride");let s=c/n*b;let len=s*r*E;ensure!(len<=t.span,"short expert tensor");Ok(([c as u32,r as u32,s as u32,t.kind,shared as u32],len))};
    let(up_params,up_len)=shape(&up_name,D,2*F,true)?;let(dn_params,dn_len)=shape(&dn_name,F,D,false)?;
    self.prepare_view(&up_name,up_len)?;self.prepare_view(&dn_name,dn_len)?;
    let s1=scales(self.g,&name("ffn_gate_up_exps.scale"))?;let s2=scales(self.g,&name("ffn_down_exps.scale"))?;
    let us:Vec<_>=routes.iter().map(|&(i,_)|s1[i]).collect();let ds:Vec<_>=routes.iter().map(|&(i,_)|s2[i]).collect();let rw:Vec<_>=routes.iter().map(|&(_,w)|w).collect();
    let xb=buffer(&self.dev,&x);let up_p=buffer(&self.dev,&up_params);let dn_p=buffer(&self.dev,&dn_params);let ub=buffer(&self.dev,&us);let db=buffer(&self.dev,&ds);let rb=buffer(&self.dev,&rw);
    let gu=scratch(&self.dev,K*2*F);let h=scratch(&self.dev,K*F);let dy=scratch(&self.dev,K*D);let out=scratch(&self.dev,D);
    let views=self.views.borrow();
    let mapped=match (views.get(&up_name),views.get(&dn_name)){(Some(Some(u)),Some(Some(d)))=>Some((u,d)),_=>None};
    let ids:Vec<u32>=routes.iter().map(|&(i,_)|i as u32).collect();let ids=buffer(&self.dev,&ids);
    let fallback=if mapped.is_none(){let up=Packed::load(self.g,&up_name,D,2*F,&routes)?;let down=Packed::load(self.g,&dn_name,F,D,&routes)?;self.copied(up.bytes.len()+down.bytes.len());Some((buffer(&self.dev,&up.bytes),buffer(&self.dev,&down.bytes)))}else{None};
    let cmd=self.q.new_command_buffer();
    if let Some((u,_))=mapped{encode_fast(cmd,&self.fast_expert,&[(&u.buffer,u.offset),(&xb,0),(&gu,0),(&up_p,0),(&self.grid,0),(&ids,0)],MTLSize::new((2*F).div_ceil(4)as u64,K as u64,1));}else{encode(cmd,&self.mv,&[&fallback.as_ref().unwrap().0,&xb,&gu,&up_p,&self.grid],MTLSize::new((2*F)as u64,K as u64,1),true);}
    encode(cmd,&self.act,&[&gu,&ub,&h],MTLSize::new(F as u64,K as u64,1),false);
    if let Some((_,d))=mapped{encode_fast(cmd,&self.fast_expert,&[(&d.buffer,d.offset),(&h,0),(&dy,0),(&dn_p,0),(&self.grid,0),(&ids,0)],MTLSize::new(D.div_ceil(4)as u64,K as u64,1));}else{encode(cmd,&self.mv,&[&fallback.as_ref().unwrap().1,&h,&dy,&dn_p,&self.grid],MTLSize::new(D as u64,K as u64,1),true);}
    encode(cmd,&self.mix,&[&dy,&db,&rb,&out],MTLSize::new(D as u64,1,1),false);cmd.commit();cmd.wait_until_completed();ensure!(cmd.status()==MTLCommandBufferStatus::Completed,"MoE Metal failure layer {l}");let v=unsafe{std::slice::from_raw_parts(out.contents().cast::<f32>(),D)}.to_vec();ensure!(v.iter().all(|x|x.is_finite()),"nonfinite MoE {l}");Ok(v)
}
fn attention_gpu(&mut self,visit:usize,pos:usize,k:&[f32],v:&[f32],q:&[f32],r:&[f32],bias:&[f32],sink:&[f32],gate:&[f32],heads:usize,kv:usize,bias_name:Option<&str>,projection:Option<&str>)->Result<Vec<f32>>{
    ensure!(pos<self.ctx&&heads>0&&kv>0&&heads%kv==0&&k.len()==kv*128&&v.len()==k.len()&&q.len()==heads*128&&r.len()==heads*16&&sink.len()==heads&&gate.len()==q.len()&&bias.len()%16==0,"bad GPU attention shape");
    let width=kv*128;if self.gpu_kv[visit].is_none(){self.gpu_kv[visit]=Some(KvGpu{key:scratch(&self.dev,self.ctx*width),value:scratch(&self.dev,self.ctx*width),width});}let cache=self.gpu_kv[visit].as_ref().unwrap();ensure!(cache.width==width,"KV width changed");write_shared(&cache.key,k,pos*width*4);write_shared(&cache.value,v,pos*width*4);
    let n=pos+1;let tiles=n.div_ceil(32);let qb=self.upload("attn.q",q);let rb=self.upload("attn.rel",r);let bb=match bias_name { Some(name) => self.constant(name, bias), None => self.upload("attn.bias", bias) };let sb=self.upload("attn.sink",sink);let gb=self.upload("attn.gate",gate);let partial=self.slot("attn.partial",heads*tiles*130*4);let out=self.slot("attn.out",heads*128*4);let p=self.upload("attn.params",&[n as u32,heads as u32,kv as u32,(bias.len()/16)as u32,tiles as u32]);
    let cmd=self.q.new_command_buffer();encode(cmd,&self.attn_tile,&[&cache.key,&cache.value,&qb,&rb,&bb,&partial,&p],MTLSize::new(heads as u64,tiles as u64,1),true);encode(cmd,&self.attn_merge,&[&partial,&sb,&gb,&out,&p],MTLSize::new(heads as u64,1,1),true);let projected = if let Some(name) = projection.filter(|_| !self.serial_projections) {
        let (weights, cols, rows, stride, kind) = dense_span(self.g, name)?;
        ensure!(cols == heads * 128, "bad attention projection input");
        self.prepare_view(name, weights.len())?;
        self.views.borrow().get(name).and_then(Option::as_ref).map(|view| {
            let params = self.upload("attn.project.params", &[cols as u32, rows as u32, stride as u32, kind]);
            let result = self.slot("attn.project.out", rows * 4);
            encode_fast(cmd, &self.fast_dense, &[(&view.buffer, view.offset), (&out, 0), (&result, 0), (&params, 0)],
                MTLSize::new(rows.div_ceil(4) as u64, 1, 1));
            (result, rows)
        })
    } else {
        None
    };
    self.complete(cmd, "tiled attention")?;
    self.attn_calls.set(self.attn_calls.get() + 1);
    if let Some((result, rows)) = projected {
        let values = read_f32(&result, rows);
        ensure!(values.iter().all(|v| v.is_finite()), "nonfinite attention projection");
        return Ok(values);
    }
    let attention = read_f32(&out, heads * 128);
    ensure!(attention.iter().all(|v| v.is_finite()), "nonfinite attention");
    match projection {
        Some(name) => self.dense(name, &attention),
        None => Ok(attention),
    }
}
fn start_token(&self,token:u32)->Result<TokenWork>{ensure!(token<200058,"token outside vocabulary");Ok(TokenWork{cur:norm(&dense_row(self.g,"token_embd.weight",token as usize)?,&self.f("token_embd_norm.weight")?),..TokenWork::default()})}
fn prepare_visit(&self,w:&mut TokenWork,visit:usize)->Result<VisitPrep>{
    let _lp=AutoreleasePool::new();let TokenWork{mut cur,mut blocks,mut prelude,mut pre_cur,mut bank,mut bank_last}=std::mem::take(w);
    let queries=&self.loop_queries;let kvqueries=&self.loop_kvqueries;
    let l=inkling_gguf::physical_layer(visit).context("invalid layer")?;let name=|s:&str|format!("blk.{l}.{s}");let core=(6..18).contains(&l);let pass=if core{(visit-6)/12}else{0};
        if core&&l==6{if pass==0{prelude=blocks.clone();pre_cur=cur.clone();}else{ensure!(blocks.len()>prelude.len(),"invalid loop bank");bank=blocks[prelude.len()+1..].to_vec();bank_last=cur.clone();blocks=prelude.clone();cur=pre_cur.clone();}}
        let messages=if core&&pass>0 {let row=2*(l-6)*D;Some([depth_mix_cached(&bank,&bank_last,&queries[row..row+D]),depth_mix_cached(&bank,&bank_last,&kvqueries[row..row+D]),depth_mix_cached(&bank,&bank_last,&kvqueries[row+D..row+2*D]),depth_mix_cached(&bank,&bank_last,&queries[row+D..row+2*D])])}else{None};
    let swa = self.g.tensors.contains_key(&name("attn_norm.weight"));
    let shared = swa && messages.is_none();
    let query = if l > 0 { Some(self.f(&name("attn_res_query.weight"))?) } else { None };
    if let Some(query) = &query {
        ensure!(query.len() == D * if swa { 1 } else { 3 }, "attention residual query shape layer {l}");
    }
    let input = |j: usize| -> Result<Vec<f32>> {
        let row = if swa { 0 } else { j };
        let mut x = if let Some(q) = &query {
            depth_mix_cached(&blocks, &cur, &q[row*D..(row+1)*D])
        } else {
            cur.clone()
        };
        if let Some(msgs) = &messages {
            x = self.control(l, ["attn","k","v"][j], &x, &msgs[j])?;
        }
        let suffix = if swa { "attn_norm.weight" } else {
            ["attn_q_inp_norm.weight","attn_k_inp_norm.weight","attn_v_inp_norm.weight"][j]
        };
        Ok(norm(&x, &self.f(&name(suffix))?))
    };
    let inp = if shared { [input(0)?, Vec::new(), Vec::new()] } else { [input(0)?, input(1)?, input(2)?] };
    *w = TokenWork{cur,blocks,prelude,pre_cur,bank,bank_last};
    Ok(VisitPrep{inp,messages,swa,shared})

}
fn project_visit(&self,visit:usize,preps:&[VisitPrep])->Result<Vec<Vec<Vec<f32>>>>{
    ensure!(!preps.is_empty(),"empty visit batch");let l=inkling_gguf::physical_layer(visit).context("invalid layer")?;let name=|s:&str|format!("blk.{l}.{s}");
    let names=[name("attn_q.weight"),name("attn_k.weight"),name("attn_v.weight"),name("attn_rel.weight"),name("attn_sink_proj.weight"),name("attn_gate.weight"),name("attn_k_conv_proj.weight"),name("attn_v_conv_proj.weight")];let inputs=[0usize,1,2,0,0,0,1,2];let count=if preps[0].swa{6}else{8};ensure!(preps.iter().all(|p|p.swa==preps[0].swa),"inconsistent visit layout");
    if preps.len()==1||self.serial_projections{return preps.iter().map(|p|{let jobs:Vec<_>=(0..count).map(|j|(names[j].as_str(),p.inp[if p.shared { 0 } else { inputs[j] }].as_slice())).collect();self.project_batch(&jobs)}).collect();}
    let mut out:Vec<Vec<Vec<f32>>>=(0..preps.len()).map(|_|Vec::with_capacity(count)).collect();
    for (chunk, outputs) in preps.chunks(8).zip(out.chunks_mut(8)) {
        let input_sets: [_; 3] = std::array::from_fn(|j|
            chunk.iter().map(|p| p.inp[if p.shared { 0 } else { j }].as_slice()).collect::<Vec<_>>());
        let jobs: Vec<_> = (0..count).map(|j|
            (names[j].as_str(), input_sets[if chunk[0].shared { 0 } else { inputs[j] }].as_slice())).collect();
        for ys in self.dense_multi_jobs(&jobs)? {
            for (output, y) in outputs.iter_mut().zip(ys) { output.push(y); }
        }
    }
    Ok(out)
}
// Single-token path. Retain raw convolution history on the CPU for compatibility
// with the existing batch and rollback paths. No readback between projections and attention.
fn fused_attention_visit(&mut self, visit:usize, prep:&VisitPrep, pos:usize) -> Result<Option<Vec<f32>>> {
    if !self.fuse_attention || self.cpu_attention || self.serial_projections || self.copy_only {return Ok(None);}
    let _pool=AutoreleasePool::new();
    let l=inkling_gguf::physical_layer(visit).context("invalid layer")?;
    let name=|s:&str|format!("blk.{l}.{s}");
    let names=[name("attn_q.weight"),name("attn_k.weight"),name("attn_v.weight"),name("attn_rel.weight"),name("attn_sink_proj.weight"),name("attn_gate.weight"),name("attn_k_conv_proj.weight"),name("attn_v_conv_proj.weight")];
    let inputs=[0usize,1,2,0,0,0,1,2];let count=if prep.swa{6}else{8};
    let mut shapes=Vec::with_capacity(count);
    for j in 0..count {let(w,c,r,s,k)=dense_span(self.g,&names[j])?;ensure!(prep.inp[if prep.shared{0}else{inputs[j]}].len()==c,"fused projection input");self.prepare_view(&names[j],w.len())?;shapes.push((c,r,s,k));}
    let oname=name("attn_output.weight");let(ow,oc,orows,os,ok)=dense_span(self.g,&oname)?;self.prepare_view(&oname,ow.len())?;
    if !{let views=self.views.borrow();names[..count].iter().chain(std::iter::once(&oname)).all(|n|matches!(views.get(n),Some(Some(_))))}{return Ok(None);}
    let qn=shapes[0].1;let width=shapes[1].1;let heads=qn/128;let kv=width/128;
    ensure!(pos<self.ctx&&heads>0&&kv>0&&heads%kv==0&&qn%128==0&&width%128==0&&shapes[2].1==width&&shapes[3].1==heads*16&&shapes[4].1==heads&&shapes[5].1==qn&&oc==qn,"fused attention shape");
    if self.gpu_kv[visit].is_none(){self.gpu_kv[visit]=Some(KvGpu{key:scratch(&self.dev,self.ctx*width),value:scratch(&self.dev,self.ctx*width),width});}
    let cache=self.gpu_kv[visit].as_ref().unwrap();ensure!(cache.width==width,"KV width changed");
    let cmd=self.q.new_command_buffer();
    let mut results=Vec::with_capacity(count);
    let mut ins=Vec::new();for j in 0..if prep.shared{1}else{3}{ins.push(self.upload(&format!("fa.input.{j}"),&prep.inp[j]));}
    {
        let views=self.views.borrow();let enc=cmd.new_compute_command_encoder();
        for j in 0..count {let(c,r,s,k)=shapes[j];let view=views[&names[j]].as_ref().unwrap();let x=&ins[if prep.shared{0}else{inputs[j]}];let params=self.upload(&format!("fa.proj.params.{j}"),&[c as u32,r as u32,s as u32,k]);let y=self.slot(&format!("fa.proj.{j}"),r*4);dispatch_fast(enc,&self.fast_dense,&[(&view.buffer,view.offset),(x,0),(&y,0),(&params,0)],MTLSize::new(r.div_ceil(4)as u64,1,1));results.push(y);}
        enc.end_encoding();
    }
    let tau=if prep.swa{1.0}else{1.+0.1*((pos+1)as f32/8192.).max(1.).ln()};
    let mut clipped=Vec::new();
    for (j,n,limit,head_width) in [(0usize,qn,22.6274166f32,128usize),(3,heads*16,8.,16)] {
        let nm=name(if j==0{"attn_q_clip.weight"}else{"attn_rel_clip.weight"});let weights=self.f(&nm)?;ensure!(weights.len()==n,"clip shape");let w=self.constant(&nm,&weights);let y=self.slot(&format!("fa.clip.{j}"),n*4);let p=self.upload(&format!("fa.clip.params.{j}"),&[head_width as u32,limit.to_bits(),tau.to_bits()]);encode_apex(cmd,&self.fa_clip,&[(&results[j],0),(&w,0),(&y,0),(&p,0)],MTLSize::new((n/head_width)as u64,1,1),32);clipped.push(y);
    }
    for j in 0..2 {let nm=name(if j==0{"attn_k_conv.weight"}else{"attn_v_conv.weight"});let wv=self.f(&nm)?;ensure!(wv.len()==4*width,"fused convolution weight shape");let w=self.constant(&nm,&wv);let past=if j==0{&self.state[visit].kc.past}else{&self.state[visit].vc.past};ensure!(past.len()<=3&&past.iter().all(|v|v.len()==width),"fused history shape");let mut flat=vec![0f32;3*width];for (i,v) in past.iter().enumerate(){flat[i*width..(i+1)*width].copy_from_slice(v);}let hist=self.upload(&format!("fa.hist.{j}"),&flat);let taps=if prep.swa{0}else{ensure!(shapes[6+j].1%4==0&&shapes[6+j].1>0&&width%(shapes[6+j].1/4)==0,"dynamic convolution shape");shapes[6+j].1/4};let dynamic=if prep.swa{&results[1+j]}else{&results[6+j]};let out=if j==0{&cache.key}else{&cache.value};let p=self.upload(&format!("fa.conv.params.{j}"),&[width as u32,past.len()as u32,taps as u32,pos as u32,j as u32]);encode_apex(cmd,&self.fa_conv,&[(&results[1+j],0),(&w,0),(&hist,0),(dynamic,0),(out,0),(&p,0)],MTLSize::new(kv as u64,1,1),32);}
    let n=pos+1;let tiles=n.div_ceil(32);let bn=name("attn_rel_bias.weight");let bv=self.f(&bn)?;ensure!(bv.len()%16==0,"relative bias shape");let bias=self.constant(&bn,&bv);let partial=self.slot("fa.partial",heads*tiles*130*4);let a=self.slot("fa.attn",qn*4);let p=self.upload("fa.attn.params",&[n as u32,heads as u32,kv as u32,(bv.len()/16)as u32,tiles as u32]);
    encode(cmd,&self.attn_tile,&[&cache.key,&cache.value,&clipped[0],&clipped[1],&bias,&partial,&p],MTLSize::new(heads as u64,tiles as u64,1),true);
    encode(cmd,&self.attn_merge,&[&partial,&results[4],&results[5],&a,&p],MTLSize::new(heads as u64,1,1),true);
    let out=self.slot("fa.out",orows*4);let p=self.upload("fa.out.params",&[oc as u32,orows as u32,os as u32,ok]);{
        let views=self.views.borrow();let v=views[&oname].as_ref().unwrap();encode_fast(cmd,&self.fast_dense,&[(&v.buffer,v.offset),(&a,0),(&out,0),(&p,0)],MTLSize::new(orows.div_ceil(4)as u64,1,1));}
    self.complete(cmd,"tiled attention")?;
    let y=read_f32(&out,orows);ensure!(y.iter().all(|v|v.is_finite()),"nonfinite fused attention");
    for j in 0..2 {let raw=read_f32(&results[1+j],width);ensure!(raw.iter().all(|v|v.is_finite()),"nonfinite raw convolution");let past=if j==0{&mut self.state[visit].kc.past}else{&mut self.state[visit].vc.past};past.insert(0,Rc::from(raw));past.truncate(3);}
    self.attn_calls.set(self.attn_calls.get()+1);self.batch_calls.set(self.batch_calls.get()+1);Ok(Some(y))
}

fn attend_visit(&mut self, swa: bool, projected: Vec<Vec<f32>>, visit: usize, pos: usize, project_output: bool) -> Result<Vec<f32>> {
    let _pool = AutoreleasePool::new();
    let l = inkling_gguf::physical_layer(visit).context("invalid layer")?;
    let name = |s: &str| format!("blk.{l}.{s}");
    let mut projections=projected.into_iter();let mut q=projections.next().context("Q")?;let mut k=projections.next().context("K")?;let mut v=projections.next().context("V")?;let mut r=projections.next().context("relative Q")?;let sink=projections.next().context("sink")?;let gate=projections.next().context("gate")?;
        ensure!(q.len()%128==0&&k.len()%128==0&&k.len()==v.len(),"invalid projection shape");let heads=q.len()/128;let kv=k.len()/128;let kc=self.f(&name("attn_k_conv.weight"))?;let vc=self.f(&name("attn_v_conv.weight"))?;
        let kd=if swa{None}else{Some(projections.next().context("K convolution projection")?)};let vd=if swa{None}else{Some(projections.next().context("V convolution projection")?)};
        k=self.state[visit].kc.step(&k,&kc,kd.as_deref())?;v=self.state[visit].vc.step(&v,&vc,vd.as_deref())?;
        clip_heads(&mut q,Some(&self.f(&name("attn_q_clip.weight"))?),128,22.6274166);clip_heads(&mut k,None,128,22.6274166);for vh in v.chunks_exact_mut(128){let a=rms(vh);vh.copy_from_slice(&a);}clip_heads(&mut r,Some(&self.f(&name("attn_rel_clip.weight"))?),16,8.);
        if !swa{let tau=1.+0.1*((pos+1)as f32/8192.).max(1.).ln();for x in q.iter_mut().chain(r.iter_mut()){*x*=tau;}}
    let bias_name = name("attn_rel_bias.weight");
    let rel = self.f(&bias_name)?;
    let output = name("attn_output.weight");
    if self.cpu_attention {
        let s = &mut self.state[visit];
        s.key.push(k);
        s.value.push(v);
        ensure!(s.key.len() == pos + 1, "CPU KV position mismatch");
        let mut a = attend(s, &q, &r, &rel, &sink, heads, kv)?;
        ensure!(a.len() == gate.len(), "gate shape");
        for (x, g) in a.iter_mut().zip(gate) { *x *= sigmoid(g); }
        if project_output { self.dense(&output, &a) } else { Ok(a) }
    } else {
        self.attention_gpu(visit, pos, &k, &v, &q, &r, &rel, &sink, &gate, heads, kv,
            Some(&bias_name), project_output.then_some(output.as_str()))
    }
}
fn prepare_ffn(&mut self, w: &mut TokenWork, prep: VisitPrep, attention: &[f32], visit: usize, l: usize) -> Result<Vec<f32>> {
    let ac = self.f(&format!("blk.{l}.attn_post_conv.weight"))?;
    let mut cur = self.state[visit].ac.step(attention, &ac, None)?;
    if l % 6 == 0 {
        w.blocks.push(rms(&w.cur));
    } else {
        cur = add(&w.cur, &cur);
    }
    w.cur = cur;
    let fq = self.f(&format!("blk.{l}.ffn_res_query.weight"))?;
    let input = depth_mix_cached(&w.blocks, &w.cur, &fq);
    match prep.messages {
        Some(messages) => self.control(l, "mlp", &input, &messages[3]),
        None => Ok(input),
    }
}
fn finish_ffn(&mut self, w: &mut TokenWork, ffn: &[f32], visit: usize, l: usize, trace: bool) -> Result<()> {
    let fc = self.f(&format!("blk.{l}.ffn_post_conv.weight"))?;
    w.cur = add(&w.cur, &self.state[visit].fc.step(ffn, &fc, None)?);
    ensure!(w.cur.len() == D && w.cur.iter().all(|x| x.is_finite()), "nonfinite state visit {visit}");
    if trace { eprintln!("visit {visit:02} physical {l:02} rms={:.6}", (dot(&w.cur, &w.cur) / D as f32).sqrt()); }
    Ok(())
}
fn finish_visit_batch(&mut self, work: &mut [TokenWork], preps: Vec<VisitPrep>,
    projected: Vec<Vec<Vec<f32>>>, visit: usize, base: usize, trace: bool,
    mut prefixes: Option<&mut VisitPrefixes>) -> Result<()> {
    let l = inkling_gguf::physical_layer(visit).context("invalid layer")?;
    if !self.grouped_moe || work.len() == 1 {
        for (i, ((w, prep), p)) in work.iter_mut().zip(preps).zip(projected).enumerate() {
            let attention = self.attend_visit(prep.swa, p, visit, base + i, true)?;
            let input = self.prepare_ffn(w, prep, &attention, visit, l)?;
            let ffn = self.moe(l, &input)?;
            self.finish_ffn(w, &ffn, visit, l, trace)?;
            if let Some(saved) = prefixes.as_deref_mut() {
                let state = &self.state[visit];
                saved.keys.push(state.kc.clone());
                saved.values.push(state.vc.clone());
                saved.attention.push(state.ac.clone());
                saved.ffn.push(state.fc.clone());
            }
        }
        return Ok(());
    }
    let mut attention = Vec::with_capacity(work.len());
    for (i, (prep, p)) in preps.iter().zip(projected).enumerate() {
        attention.push(self.attend_visit(prep.swa, p, visit, base + i, false)?);
        if let Some(saved) = prefixes.as_deref_mut() {
            saved.keys.push(self.state[visit].kc.clone());
            saved.values.push(self.state[visit].vc.clone());
        }
    }
    let mut output = Vec::with_capacity(work.len());
    for chunk in attention.chunks(8) {
        output.extend(self.dense_multi(&format!("blk.{l}.attn_output.weight"), chunk)?);
    }
    let mut inputs = Vec::with_capacity(work.len());
    for ((w, prep), a) in work.iter_mut().zip(preps).zip(output) {
        inputs.push(self.prepare_ffn(w, prep, &a, visit, l)?);
        if let Some(saved) = prefixes.as_deref_mut() {
            saved.attention.push(self.state[visit].ac.clone());
        }
    }
    let refs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
    let mut outputs = Vec::with_capacity(work.len());
    for chunk in refs.chunks(8) {
        if chunk.len() > 1 {
            let _timer = Timer::new(&self.stats.moe_ns, &self.stats.moe_calls);
            if let Some(batch) = self.moe_gpu_batch(l, chunk)? {
                outputs.extend(batch);
                continue;
            }
        }
        for &x in chunk { outputs.push(self.moe(l, x)?); }
    }
    for (w, ffn) in work.iter_mut().zip(outputs) {
        self.finish_ffn(w, &ffn, visit, l, trace)?;
        if let Some(saved) = prefixes.as_deref_mut() {
            saved.ffn.push(self.state[visit].fc.clone());
        }
    }
    Ok(())
}
fn finish(&self,w:TokenWork)->Result<Vec<f32>>{let final_q=self.f("output_res_query.weight")?;let cur=norm(&depth_mix_cached(&w.blocks,&w.cur,&final_q),&self.f("output_norm.weight")?);let mut logits=self.dense("output.weight",&cur)?;ensure!(logits.len()==201024,"output vocabulary mismatch");logits.truncate(200058);for v in &mut logits{*v=30.*(*v/30.).tanh();}Ok(logits)}
// Causal layer-major microbatch: every visit processes positions in increasing order.
// This retains the exact loop controller semantics and never attends to future tokens.
fn forward_many(&mut self, tokens: &[u32], all_logits: bool, last_logits: bool, trace: bool) -> Result<Vec<Option<Vec<f32>>>> {
    self.forward_recording(tokens, all_logits, last_logits, trace, None)
}
fn forward_recording(&mut self,tokens:&[u32],all_logits:bool,last_logits:bool,trace:bool,
    mut prefixes: Option<&mut [VisitPrefixes]>) -> Result<Vec<Option<Vec<f32>>>> {
    let _pool=AutoreleasePool::new();ensure!(!tokens.is_empty()&&self.pos.checked_add(tokens.len()).context("position overflow")?<=self.ctx,"context exhausted");let base=self.pos;let mut work=tokens.iter().map(|&t|self.start_token(t)).collect::<Result<Vec<_>>>()?;
    for visit in (0..6 + self.core_passes * 12).chain(42..48) {let _visit_pool=AutoreleasePool::new();let preps=work.iter_mut().map(|w|self.prepare_visit(w,visit)).collect::<Result<Vec<_>>>()?;if work.len()==1 && prefixes.is_none() {if let Some(attention)=self.fused_attention_visit(visit,&preps[0],base)?{let l=inkling_gguf::physical_layer(visit).context("invalid layer")?;let input=self.prepare_ffn(&mut work[0],preps.into_iter().next().unwrap(),&attention,visit,l)?;let ffn=self.moe(l,&input)?;self.finish_ffn(&mut work[0],&ffn,visit,l,trace)?;continue;}}let projected=self.project_visit(visit,&preps)?;self.finish_visit_batch(&mut work, preps, projected, visit, base, trace, prefixes.as_deref_mut().map(|p| &mut p[visit]))?;}
    self.pos+=tokens.len();let len=work.len();if all_logits&&len>1{let final_q=self.f("output_res_query.weight")?;let final_norm=self.f("output_norm.weight")?;let hidden:Vec<_>=work.iter().map(|w|norm(&depth_mix_cached(&w.blocks,&w.cur,&final_q),&final_norm)).collect();let mut out=Vec::with_capacity(len);for group in hidden.chunks(8){for mut logits in self.dense_multi("output.weight",group)?{ensure!(logits.len()==201024,"output vocabulary mismatch");logits.truncate(200058);for v in &mut logits{*v=30.*(*v/30.).tanh();}out.push(Some(logits));}}return Ok(out);}work.into_iter().enumerate().map(|(i,w)|if all_logits||(last_logits&&i+1==len){self.finish(w).map(Some)}else{Ok(None)}).collect()
}
fn forward(&mut self,token:u32,logits:bool,trace:bool)->Result<Option<Vec<f32>>>{Ok(self.forward_many(&[token],false,logits,trace)?.pop().unwrap())}
fn checkpoint(&self)->Checkpoint{Checkpoint{pos:self.pos,conv:self.state.iter().map(|s|(s.kc.clone(),s.vc.clone(),s.ac.clone(),s.fc.clone(),s.key.len())).collect()}}
fn rollback(&mut self,c:Checkpoint){self.pos=c.pos;for(s,(kc,vc,ac,fc,n))in self.state.iter_mut().zip(c.conv){s.kc=kc;s.vc=vc;s.ac=ac;s.fc=fc;s.key.truncate(n);s.value.truncate(n);}}
fn retain_verified_prefix(&mut self, base: usize, take: usize, prefixes: Vec<VisitPrefixes>) {
    self.pos = base + take;
    for (state, saved) in self.state.iter_mut().zip(prefixes) {
        if saved.keys.is_empty() { continue; }
        state.kc = saved.keys[take-1].clone();
        state.vc = saved.values[take-1].clone();
        state.ac = saved.attention[take-1].clone();
        state.fc = saved.ffn[take-1].clone();
        state.key.truncate(self.pos);
        state.value.truncate(self.pos);
    }
}

}
fn dense_oracle(e:&Engine,path:&str)->Result<()> {let doc:serde_json::Value=serde_json::from_reader(std::fs::File::open(path)?)?;for t in doc.as_array().context("invalid dense oracle")?{let name=t["name"].as_str().context("missing name")?;let (_,c,r,_,_)=dense_span(e.g,name)?;let x:Vec<f32>=(0..c).map(|i|((i*17%101)as f32-50.)/50.).collect();let want:Vec<f32>=t["expected"].as_array().context("missing expected")?.iter().map(|v|v.as_f64().map(|x|x as f32).context("bad fixture")).collect::<Result<_>>()?;ensure!(want.len()<=r,"oracle rows");let mut cpu_rows=Vec::new();for i in 0..want.len(){let v=dense_row(e.g,name,i)?;cpu_rows.push(dot(&v,&x));}compare(&cpu_rows,&want)?;
    let got=e.dense(name,&x)?;let(_,rel)=compare(&got[..want.len()],&want)?;println!("DENSE ORACLE PASS {name} rel={rel:.3e}");}Ok(())}
fn sample(scores:&[f32],history:&[u32],temp:f32,min_p:f32,penalty:f32,seed:&mut u64)->Result<usize>{
    if temp == 0. && penalty == 1. {
        return Ok(greedy_index(scores)? as usize);
    }
    ensure!(scores.iter().all(|v|v.is_finite())&&!scores.is_empty(),"invalid sampling logits");
    let mut s=scores.to_vec();let mut seen=std::collections::HashSet::new();for &id in history.iter().rev().take(64){if seen.insert(id){if let Some(v)=s.get_mut(id as usize){*v=if *v>=0.{*v/penalty}else{*v*penalty};}}}
    let (best,&max)=s.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1)).unwrap();if temp==0.{return Ok(best);}
    let w:Vec<f64>=s.iter().map(|&v|{let p=((v-max)as f64/temp as f64).exp();if p>=min_p as f64{p}else{0.}}).collect();let total=w.iter().sum::<f64>();
    *seed^=*seed<<13;*seed^=*seed>>7;*seed^=*seed<<17;let mut draw=((*seed>>11)as f64/9007199254740992.)*total;
    for(i,&p)in w.iter().enumerate(){if p>0.&&draw<p{return Ok(i);}draw-=p;}Ok(best)
}
fn nexus_gpu_tests(e:&mut Engine)->Result<()> {
    ensure!(e.ctx>=65,"GPU self-test requires --ctx >=65");
    let logits:Vec<f32>=(0..E).map(|i|((i*23%97)as f32-48.)/9.).collect();let bias:Vec<f32>=(0..E).map(|i|((i*11%31)as f32-15.)/30.).collect();let scales:Vec<f32>=(0..E).map(|i|0.01+i as f32*0.001).collect();let expected=route(&logits,&bias)?;
    let lb=e.upload("test.router.logits",&logits);let bb=e.upload("test.router.bias",&bias);let sb=e.upload("test.router.scale",&scales);let ids=e.slot("test.router.ids",K*4);let rw=e.slot("test.router.rw",K*4);let us=e.slot("test.router.us",K*4);let ds=e.slot("test.router.ds",K*4);let cmd=e.q.new_command_buffer();let enc=cmd.new_compute_command_encoder();enc.set_compute_pipeline_state(&e.route_gpu);for(i,b)in [&lb,&bb,&sb,&sb,&ids,&rw,&us,&ds].iter().enumerate(){enc.set_buffer(i as u64,Some(*b),0);}enc.dispatch_thread_groups(MTLSize::new(1,1,1),MTLSize::new(32,1,1));enc.end_encoding();e.complete(cmd,"route test")?;let got=unsafe{std::slice::from_raw_parts(ids.contents().cast::<u32>(),K)};ensure!(got.iter().map(|&v|v as usize).eq(expected.iter().map(|&(i,_)|i)),"router ID mismatch");compare(&read_f32(&rw,K),&expected.iter().map(|&(_,w)|w).collect::<Vec<_>>())?;compare(&read_f32(&us,K),&got.iter().map(|&i|scales[i as usize]).collect::<Vec<_>>())?;println!("PASS GPU routing IDs, normalized weights and companion scales");
    let mut cpu_state=Visit::default();let heads=4;let kv=2;let q:Vec<f32>=(0..heads*128).map(|i|((i*17%101)as f32-50.)/30.).collect();let r:Vec<f32>=(0..heads*16).map(|i|((i*7%29)as f32-14.)/12.).collect();let rel:Vec<f32>=(0..48*16).map(|i|((i*13%37)as f32-18.)/11.).collect();let sink=vec![-2.,0.5,2.,8.];let gate:Vec<f32>=(0..heads*128).map(|i|((i*11%71)as f32-35.)/11.).collect();
    for pos in 0..65{let k:Vec<f32>=(0..kv*128).map(|i|(((i+pos*19)*13%113)as f32-56.)/25.).collect();let v:Vec<f32>=(0..kv*128).map(|i|(((i+pos*29)*7%89)as f32-44.)/30.).collect();cpu_state.key.push(k.clone());cpu_state.value.push(v.clone());let got=e.attention_gpu(0,pos,&k,&v,&q,&r,&rel,&sink,&gate,heads,kv,None,None)?;if [0,30,31,32,63,64].contains(&pos){let mut want=attend(&cpu_state,&q,&r,&rel,&sink,heads,kv)?;for(x,g)in want.iter_mut().zip(&gate){*x*=sigmoid(*g);}let(_,err)=compare(&got,&want)?;println!("PASS tiled attention n={} rel={err:.3e}",pos+1);}}
    let name="blk.0.attn_gate.weight";let(_,cols,_,_,_)=dense_span(e.g,name)?;let xs:Vec<Vec<f32>>=(0..3).map(|j|(0..cols).map(|i|(((i+j*23)*19%103)as f32-51.)/50.).collect()).collect();let ys=e.dense_multi(name,&xs)?;for(x,y)in xs.iter().zip(ys){compare(&y,&e.dense(name,x)?)?;}println!("PASS multi-vector quantized projection parity");
    // The following parity test uses actual model weights and the same synthetic input for both routing paths.
    let input:Vec<f32>=(0..D).map(|i|((i*17%101)as f32-50.)/50.).collect();
    let fast=e.moe_gpu(0,&input)?.context("GPU MoE mapping unavailable; cannot certify GPU-resident path")?;e.cpu_routing=true;let old=e.moe(0,&input)?;e.cpu_routing=false;let(_,err)=compare(&fast,&old)?;println!("PASS fused MoE vs existing implementation rel={err:.3e}");Ok(())
}
fn apex_layer_tests(e:&mut Engine)->Result<()> {
    let input:Vec<f32>=(0..D).map(|i|((i*17%101)as f32-50.)/50.).collect();
    let (pair,fused,head)=(e.ap_pair,e.ap_fused,e.ap_vocab);
    for l in 0..24{let fast=e.moe_gpu(l,&input)?.context("missing mapped MoE")?;e.ap_pair=false;e.ap_fused=false;let old=e.moe_gpu(l,&input)?.context("missing baseline MoE")?;e.ap_pair=pair;e.ap_fused=fused;let (_,rel)=compare(&fast,&old)?;println!("APEX layer {l:02} parity rel={rel:.3e}");}
    if e.grouped_moe {
        // Duplicate two activations to guarantee repeated experts, plus an unrelated activation.
        let other: Vec<f32> = input.iter().rev().map(|x| -x).collect();
        let inputs: [&[f32]; 3] = [&input, &other, &input];
        for l in 0..24 {
            let batch = e.moe_gpu_batch(l, &inputs)?.context("missing grouped mapped MoE")?;
            for (output, input) in batch.iter().zip(inputs) {
                let serial = e.moe_gpu(l, input)?.context("missing serial mapped MoE")?;
                let (_, rel) = compare(output, &serial)?;
                println!("APEX grouped layer {l:02} parity rel={rel:.3e}");
            }
        }
        ensure!(e.distinct_experts.get() < e.grouped_slots.get(), "grouped test did not reuse experts");
    }
    let fast=e.dense("output.weight",&input)?;e.ap_vocab=false;let old=e.dense("output.weight",&input)?;e.ap_vocab=head;let(_,rel)=compare(&fast,&old)?;println!("APEX output head parity rel={rel:.3e}");Ok(())
}
fn nexus_state_tests(e:&mut Engine)->Result<()> {
    ensure!(e.ctx>=8,"state test requires --ctx >=8");let tokens=[1,220,37429,13];let checkpoint=e.checkpoint();let a=e.forward_many(&tokens,true,true,false)?;
    e.rollback(checkpoint);let checkpoint=e.checkpoint();let mut serial=Vec::new();for &id in &tokens{serial.push(e.forward(id,true,false)?.context("missing serial logits")?);}for (i,(x,y)) in a.iter().zip(&serial).enumerate(){let x=x.as_ref().context("missing batch logits")?;let(_,err)=compare(x,y)?;ensure!(greedy_index(x)?==greedy_index(y)?,"batch argmax mismatch");println!("PASS batched vs serial position {} rel={err:.3e}",i+1);}
    e.rollback(checkpoint);let checkpoint=e.checkpoint();let _=e.forward_many(&[1,2,3],true,true,false)?;e.rollback(checkpoint);let b=e.forward_many(&tokens,false,true,false)?.pop().flatten().context("missing replay logits")?;let(_,err)=compare(&b,&serial[3])?;println!("PASS KV and convolution rollback/replay rel={err:.3e}");
    let base = e.pos;
    let checkpoint = e.checkpoint();
    let mut prefixes: Vec<_> = (0..48).map(|_| VisitPrefixes::default()).collect();
    e.forward_recording(&[2, 3, 4], true, true, false, Some(&mut prefixes))?;
    e.retain_verified_prefix(base, 2, prefixes);
    let retained = e.forward(5, true, false)?.context("missing retained-prefix logits")?;
    e.rollback(checkpoint);
    for token in [2, 3] { e.forward(token, false, false)?; }
    let serial = e.forward(5, true, false)?.context("missing serial prefix logits")?;
    let (_, rel) = compare(&retained, &serial)?;
    ensure!(greedy_index(&retained)? == greedy_index(&serial)?, "retained prefix argmax mismatch");
    println!("PASS speculative prefix commit without replay rel={rel:.3e}");
    Ok(())
}
fn lookup_proposal(history:&[u32],limit:usize)->Vec<u32>{
    if limit==0||history.len()<3{return Vec::new();}let n=history.len();for order in (2..=8.min(n-1)).rev(){let suffix=&history[n-order..];for start in (0..n-order).rev(){let end=start+order;if &history[start..end]==suffix{return history[end..n.min(end+limit)].to_vec();}}}Vec::new()
}
include!("../inkling_output.inc.rs");
fn greedy_index(scores: &[f32]) -> Result<u32> {
    let mut best = scores.first().context("empty logits")?;
    let mut best_index = 0;
    for (index, score) in scores.iter().enumerate() {
        ensure!(score.is_finite(), "nonfinite logits");
        if !score.total_cmp(best).is_lt() {
            best = score;
            best_index = index;
        }
    }
    Ok(best_index as u32)
}
include!("../nexus_graph.inc.rs");
include!("../packed_quant.inc.rs");
fn main()->Result<()> {
    let _pool=AutoreleasePool::new();let args:Vec<String>=env::args().collect();ensure!(args.len()>=3,"usage: hydra_apex MODEL --ids 1,2 [--n 1] [--ctx 256] [--trace] [--logits path] | --text PROMPT --tokenizer tokenizer.json | --oracle fixtures.json");let get=|key:&str|args.iter().position(|x|x==key).and_then(|i|args.get(i+1)).map(String::as_str);
    SCALAR_CONTROLLERS.store(args.iter().any(|x|x=="--scalar-controllers"),std::sync::atomic::Ordering::Relaxed);let ctx=get("--ctx").unwrap_or("256").parse::<usize>()?;let requested=get("--n").unwrap_or("1");let trace=args.iter().any(|x|x=="--trace");let g=Gguf::open(Path::new(&args[1]))?;let repack_mib = get("--apex-repack-mib").unwrap_or("0").parse::<usize>()?;
    let core_passes = get("--apex-core-passes").unwrap_or("3").parse::<usize>()?;
    ensure!(!args.iter().any(|a| matches!(a.as_str(), "--apex-packed-quant" | "--apex-wide-decode")) ||
        get("--effort").is_some() || graph_flag(&args,"--apex-graph"),
        "--apex-packed-quant and --apex-wide-decode require --apex-graph or --effort");
    let mut e=Engine::new(&g,ctx,repack_mib,core_passes)?;
    if args.iter().any(|x|x=="--self-test-wide") { return check_packed_kernels(&e, true); }
    if args.iter().any(|x|x=="--self-test-packed") { return check_packed_kernels(&e, false); }
    if args.iter().any(|x|x=="--self-test-apex"){return apex_layer_tests(&mut e);}if args.iter().any(|x|x=="--self-test-gpu"){return nexus_gpu_tests(&mut e);}if args.iter().any(|x|x=="--self-test-state"){return nexus_state_tests(&mut e);}if let Some(path)=get("--oracle"){return dense_oracle(&e,path);}
    let tok=if let Some(p)=get("--tokenizer"){let t=tokenizers::Tokenizer::from_file(p).map_err(|x|anyhow!("tokenizer: {x}"))?;ensure!(t.get_vocab_size(true)==200058,"tokenizer vocabulary mismatch");Some(t)}else{None};
    let rendered; ensure!(get("--effort").is_none() || get("--ids").is_none(),"--effort requires a text prompt");let ids:Vec<u32>=if let Some(s)=get("--ids"){s.split(',').map(|x|x.trim().parse::<u32>()).collect::<std::result::Result<_,_>>()?}else{let text=get("--text").context("missing prompt")?;let text=if let Some(level)=get("--effort"){rendered=chat_prompt(text,level)?;rendered.as_str()}else{text};tok.as_ref().context("--text requires --tokenizer")?.encode(text,false).map_err(|x|anyhow!("tokenize: {x}"))?.get_ids().to_vec()};let n=if requested=="max"{ctx.saturating_sub(ids.len())}else{requested.parse::<usize>()?};ensure!(!ids.is_empty()&&n>0&&ids.len().checked_add(n).context("length overflow")?<=ctx,"prompt + generation exceeds context");
    if get("--effort").is_some() || graph_flag(&args,"--apex-graph"){if graph_flag(&args,"--hypercache"){let needed=if args.iter().any(|a|a=="--check-graph-pair"){n.max(36)}else{n};e.ctx=ctx.min(ids.len()+needed);}return gx_main(&mut e,&ids,tok.as_ref(),&args,n);}
    if args.iter().any(|a| a == "--bench-perfect-draft") {
        return bench_perfect_draft_serial_engine(&mut e, &ids, n);
    }
    eprintln!("HYDRA APEX | {} prompt tokens | {n} requested new tokens | {} | core_passes={} simdgroups={} fused_down={} paired_gate={} paired_head={}",ids.len(),e.dev.name(),e.core_passes,e.ap_groups,e.ap_fused,e.ap_pair,e.ap_vocab);let start=Instant::now();let batch=get("--prefill-batch").unwrap_or("8").parse::<usize>()?;ensure!((1..=32).contains(&batch),"prefill batch must be 1..32");let mut last=None;let mut done=0;for chunk in ids.chunks(batch){done+=chunk.len();last=e.forward_many(chunk,false,done==ids.len(),trace)?.pop().unwrap();eprintln!("prefill {}/{}",done,ids.len());}let mut scores=last.context("no logits")?;eprintln!("prefill elapsed {:.3}s",start.elapsed().as_secs_f64());
    if let Some(p)=get("--logits"){serde_json::to_writer(std::fs::File::create(p)?,&scores)?;}
    let temp=get("--temp").unwrap_or("0").parse::<f32>()?;let min_p=get("--min-p").unwrap_or("0.05").parse::<f32>()?;let penalty=get("--repeat-penalty").unwrap_or("1").parse::<f32>()?;let mut seed=get("--seed").unwrap_or("42").parse::<u64>()?.max(1);ensure!(temp.is_finite()&&temp>=0.&&(0. ..=1.).contains(&min_p)&&penalty.is_finite()&&penalty>=1.,"invalid sampler arguments");
    let spec=get("--speculate").unwrap_or("0").parse::<usize>()?;ensure!(spec<=8&&(spec==0||(temp==0.&&penalty==1.)),"speculation supports exact greedy decoding only (--temp 0 --repeat-penalty 1), max 8");
    e.gpu_seconds.set([0.;5]);
    e.gpu_submissions.set([0;5]);
    let mut output=TokenOutput::new(tok.as_ref(),args.iter().any(|x|x=="--stream"))?;let started=Instant::now();let mut generated=Vec::new();let mut history=ids.clone();let(mut attempts,mut proposed,mut accepted,mut rejected)=(0usize,0usize,0usize,0usize);
    while generated.len()<n{
        let id=sample(&scores,&generated,temp,min_p,penalty,&mut seed)? as u32;
        let remaining=n-generated.len();let mut draft=lookup_proposal(&history,spec.min(remaining.saturating_sub(1)));
        if let Some(j)=draft.iter().position(|&x|x==200006){draft.truncate(j);}
        if draft.len()>=2&&draft[0]==id{
            attempts += 1;
            proposed += draft.len();
            let base = e.pos;
            let mut prefixes: Vec<_> = (0..48).map(|_| VisitPrefixes::default()).collect();
            let verified = e.forward_recording(&draft, true, true, trace, Some(&mut prefixes))?;
            let mut take = 0;
            for(j,&candidate)in draft.iter().enumerate(){let prev=if j==0{&scores}else{verified[j-1].as_ref().context("missing speculative logits")?};if greedy_index(prev)?!=candidate{break;}take+=1;}
            ensure!(take>0,"first proposal mismatch");accepted+=take;
            if take < draft.len() { rejected += 1; e.retain_verified_prefix(base, take, prefixes); }
            for(j,&candidate)in draft[..take].iter().enumerate(){let prev=if j==0{&scores}else{verified[j-1].as_ref().unwrap()};output.emit(&mut generated,candidate,prev[candidate as usize])?;history.push(candidate);}
            scores = verified.into_iter().nth(take-1).flatten().context("missing verified logits")?;
            continue;
        }
        output.emit(&mut generated,id,scores[id as usize])?;history.push(id);if id==200006||generated.len()==n{break;}scores=e.forward(id,true,trace)?.context("missing logits")?;
    }
    if e.grouped_slots.get() != 0 {
        eprintln!("APEX EXPERT REUSE distinct={} slots={}", e.distinct_experts.get(), e.grouped_slots.get());
    }
    if spec>0{eprintln!("NEXUS SPEC attempts={attempts} proposed={proposed} accepted={accepted} rollbacks={rejected}");}
    output.finish(&generated)?;
    let elapsed = started.elapsed().as_secs_f64();
    if e.trace_gpu_time {
        let seconds = e.gpu_seconds.get();
        let counts = e.gpu_submissions.get();
        for (i, name) in ["moe", "attention", "projections", "dense", "other"].into_iter().enumerate() {
            eprintln!("APEX GPU decode {name} ms={:.2} submissions={}", seconds[i] * 1000., counts[i]);
        }
    }
    eprintln!("generated {} token IDs; decode loop {:.3}s (first token comes from prefill)",generated.len(),elapsed);if generated.len()>1{eprintln!("APEX generation {:.3} t/s",(generated.len()-1)as f64/elapsed);}e.report();e.nexus_report();Ok(())
}
#[cfg(test)]mod engine_tests{use super::*;
#[test]fn lookup(){assert_eq!(lookup_proposal(&[1,2,3,4,1,2],2),vec![3,4]);assert!(lookup_proposal(&[1,2,3],4).is_empty());assert!(lookup_proposal(&[1,2,3,1,2],0).is_empty());}
#[test]fn sampler(){let mut rng=42;assert_eq!(sample(&[1.,2.,3.],&[],0.,0.05,1.,&mut rng).unwrap(),2);assert_eq!(sample(&[1.,2.,3.],&[2],0.,0.05,2.,&mut rng).unwrap(),1);assert!(sample(&[f32::NAN],&[],0.,0.05,1.,&mut rng).is_err());}
#[test]
fn repacked_iq_matches_original_weights() {
    for kind in [16, 17, 18, 22] {
        let (_, bytes) = layout(kind).unwrap();
        let mag: &[u8] = if kind == 18 { &IQ3_MAG } else { &IQ2_MAG };
        for pattern in 0..97 {
            let mut block: Vec<_> = (0..bytes).map(|i| ((i * 47 + pattern * 59) % 256) as u8).collect();
            block[..2].copy_from_slice(&0x324fu16.to_le_bytes());
            let want = decode(&block, kind);
            let mut packed = [0; PACKED_IQ_WORDS];
            repack_iq_block(&block, kind, &mut packed);
            let base = f32::from_bits(packed[0]);
            for (i, &expected) in want.iter().enumerate() {
                let lane = i / 8;
                let scale = ((packed[1 + lane / 16] >> ((lane / 2 % 8) * 4)) & 15) as f32 + 0.5;
                let code = packed[3 + lane] >> ((i % 8) * 4);
                let actual = signed(base * scale * mag[(code & 7) as usize] as f32, code, 3);
                assert_eq!(actual.to_bits(), expected.to_bits(), "format {kind} index {i}");
            }
        }
    }
}
#[test]fn dense_zero(){for k in [0,8,12,13,14,30]{let(n,b)=dense_layout(k).unwrap();assert_eq!(dense_decode(&vec![0;b],k).unwrap(),vec![0.;n]);}}
#[test]fn conv_history(){let mut c=Conv::default();let w=[1.,2.,3.,4.];assert!((c.step(&[1.],&w,None).unwrap()[0]-5./5f32.sqrt()).abs()<1e-6);assert!((c.step(&[0.],&w,None).unwrap()[0]-3./5f32.sqrt()).abs()<1e-6);}
#[test]fn sink(){let mut s=Visit::default();s.key.push(vec![0.;128]);s.value.push(vec![2.;128]);let a=attend(&s,&vec![0.;128],&[0.;16],&[0.;16],&[0.],1,1).unwrap();assert!(a.iter().all(|x|(*x-1.).abs()<1e-6));}
#[test]fn cached_depth(){let a=vec![1.;D];let b=vec![2.;D];let q=vec![0.7;D];let baseline=depth_mix(&[a.clone()],&b,&q);let cached=depth_mix_cached(&[rms(&a)],&b,&q);assert_eq!(baseline,cached);}
#[test]fn depth(){let a=vec![1.;D];let b=vec![2.;D];let c=depth_mix(&[a],&b,&vec![0.;D]);assert!(c.iter().all(|x|(*x-1.).abs()<1e-5));}
}
