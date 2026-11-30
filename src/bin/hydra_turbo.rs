#[path = "../inkling_gguf.rs"]
mod inkling_gguf;
use anyhow::{anyhow, ensure, Context, Result};
use inkling_gguf::Gguf;
use metal::*;
use std::{env,path::Path,time::Instant,cell::{RefCell,Cell},collections::HashMap};
use foreign_types::{ForeignType,ForeignTypeRef};
use objc::{msg_send,sel,sel_impl};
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

// Correctness-first single-sequence text runtime. No llama.cpp inference linkage.
fn dense_layout(kind:u32)->Result<(usize,usize)> {Ok(match kind {0=>(1,4),30=>(1,2),8=>(32,34),12=>(256,144),13=>(256,176),14=>(256,210),_=>anyhow::bail!("unsupported dense type {kind}")})}
fn dense_decode(p:&[u8],kind:u32)->Result<Vec<f32>> {
    let(n,b)=dense_layout(kind)?;ensure!(p.len()==b,"bad dense block");
    let out=(0..n).map(|j|match kind {
        0=>f32::from_le_bytes(p.try_into().unwrap()),30=>f32::from_bits((u16::from_le_bytes(p.try_into().unwrap())as u32)<<16),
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
fn depth_mix(blocks:&[Vec<f32>],cur:&[f32],query:&[f32])->Vec<f32>{
    let states:Vec<_>=blocks.iter().map(|s|rms(s)).chain(std::iter::once(rms(cur))).collect();
    let scores:Vec<_>=states.iter().map(|s|dot(s,query)/(D as f32).sqrt()).collect();let m=scores.iter().copied().fold(f32::NEG_INFINITY,f32::max);
    let weights:Vec<_>=scores.iter().map(|s|(s-m).exp()).collect();let z=weights.iter().sum::<f32>();let mut out=vec![0.;D];
    for(s,w)in states.iter().zip(weights){for(i,v)in s.iter().enumerate(){out[i]+=v*w/z;}}out
}
#[derive(Default)]struct Conv{past:Vec<Vec<f32>>}
impl Conv{fn step(&mut self,x:&[f32],w:&[f32],dynamic:Option<&[f32]>)->Result<Vec<f32>>{
    ensure!(w.len()==4*x.len(),"bad convolution shape");if let Some(t)=dynamic{ensure!(t.len()%4==0&&t.len()>0&&x.len()%(t.len()/4)==0,"bad dynamic taps");}
    let mut out=x.to_vec();for lag in 0..4{let v=if lag==0{Some(x)}else{self.past.get(lag-1).map(Vec::as_slice)};if let Some(v)=v{for i in 0..x.len(){let d=dynamic.map(|t|t[4*(i/(x.len()/(t.len()/4)))+lag]).unwrap_or(0.);out[i]+=v[i]*(w[4*i+3-lag]+d);}}}
    self.past.insert(0,x.to_vec());self.past.truncate(3);let scale=if dynamic.is_some(){3.0}else{5f32.sqrt()};for v in &mut out{*v/=scale;}Ok(out)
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
struct Timer<'a> { start:Instant, nanos:&'a Cell<u128>, calls:&'a Cell<u64> }
impl<'a> Timer<'a> { fn new(nanos:&'a Cell<u128>,calls:&'a Cell<u64>)->Self {calls.set(calls.get()+1);Self{start:Instant::now(),nanos,calls}} }
impl Drop for Timer<'_>{fn drop(&mut self){self.nanos.set(self.nanos.get()+self.start.elapsed().as_nanos());}}
#[derive(Default)]struct Stats { dense_ns:Cell<u128>,dense_calls:Cell<u64>,moe_ns:Cell<u128>,moe_calls:Cell<u64>,copy_bytes:Cell<u64>,mapped_bytes:Cell<u64> }
fn encode_fast(cmd:&CommandBufferRef,p:&ComputePipelineStateRef,bufs:&[(&Buffer,u64)],grid:MTLSize) {
    let enc=cmd.new_compute_command_encoder();enc.set_compute_pipeline_state(p);
    for(i,(b,offset)) in bufs.iter().enumerate(){enc.set_buffer(i as u64,Some(*b),*offset);}
    enc.dispatch_thread_groups(grid,MTLSize::new(128,1,1));enc.end_encoding();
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
struct Engine<'a>{g:&'a Gguf,dev:Device,q:CommandQueue,dp:ComputePipelineState,mv:ComputePipelineState,act:ComputePipelineState,mix:ComputePipelineState,grid:Buffer,state:Vec<Visit>,pos:usize,ctx:usize,fast_dense:ComputePipelineState,fast_expert:ComputePipelineState,views:RefCell<HashMap<String,Option<WeightView>>>,stats:Stats,copy_only:bool}
impl<'a> Engine<'a>{
fn new(g:&'a Gguf,ctx:usize)->Result<Self>{
    for (k,v) in [("block_count",48),("embedding_length",2304),("num_loops",3),("loop.core_start",6),("loop.core_end",18),("expert_count",128),("expert_used_count",8),("expert_feed_forward_length",1152),("vocab_size_unpadded",200058),("attention.sliding_window",1024)]{ensure!(g.uint(&format!("inkling2.{k}"))?==v,"unsupported Inkling metadata: {k}");}
    ensure!(g.text("general.architecture")?=="inkling2"&&g.tensors.len()==734,"unsupported model layout");ensure!((1..=1024).contains(&ctx),"initial runtime context limit 1024");
    let dev=Device::system_default().context("no Metal")?;let source=concat!(include_str!("../../kernels/inkling_expert_probe.metal"),"\n",include_str!("../../kernels/inkling_moe.metal"),"\n",include_str!("../../kernels/inkling_all_moe.metal"),"\n",include_str!("../../kernels/inkling_dense.metal"),"\n",include_str!("../../kernels/hydra_turbo.metal"));
    let lib=dev.new_library_with_source(source,&CompileOptions::new()).map_err(|e|anyhow!("Metal compile: {e}"))?;
    let dp=pipeline(&dev,&lib,"hydra_dense")?;let mv=pipeline(&dev,&lib,"expert_all_batch")?;let act=pipeline(&dev,&lib,"situ_batch")?;let mix=pipeline(&dev,&lib,"combine_experts")?;ensure!(dp.thread_execution_width()==32&&mv.thread_execution_width()==32,"expected SIMD32");
    let fast_dense=pipeline(&dev,&lib,"hydra_dense_4rows")?;let fast_expert=pipeline(&dev,&lib,"hydra_expert_indexed_4rows")?;
    for p in [&fast_dense,&fast_expert]{ensure!(p.thread_execution_width()==32&&p.max_total_threads_per_threadgroup()>=128,"requires SIMD32 and 128 threads");}
    let grid=buffer(&dev,GRID);let q=dev.new_command_queue();Ok(Self{g,dev,q,dp,mv,act,mix,grid,state:(0..48).map(|_|Visit::default()).collect(),pos:0,ctx,fast_dense,fast_expert,views:RefCell::new(HashMap::new()),stats:Stats::default(),copy_only:env::args().any(|x|x=="--copy-weights")})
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
fn f(&self,name:&str)->Result<Vec<f32>>{let t=self.g.tensors.get(name).with_context(||format!("missing {name}"))?;floats(self.g,name,&t.dims)}
fn dense(&self,name:&str,x:&[f32])->Result<Vec<f32>>{
    let _timer=Timer::new(&self.stats.dense_ns,&self.stats.dense_calls);let _pool=AutoreleasePool::new();let(w,c,r,s,k)=dense_span(self.g,name)?;ensure!(x.len()==c,"input dimension {name}: {} vs {c}",x.len());
    // Small controller matrices use CPU scalar reference. Large matrices stay packed on Metal.
    if k==0&&r*c<1_000_000 {return Ok(w.chunks_exact(s).map(|row|row.chunks_exact(4).zip(x).map(|(a,b)|f32::from_le_bytes(a.try_into().unwrap())*b).sum()).collect());}
    // Tile large output matrix to cap temporary GPU memory and prevent u32 pointer overflow.
    let xb=buffer(&self.dev,x);
    self.prepare_view(name,w.len())?;
    {let views=self.views.borrow();if let Some(Some(wb))=views.get(name){
        let p=buffer(&self.dev,&[c as u32,r as u32,s as u32,k]);let y=scratch(&self.dev,r);
        let cmd=self.q.new_command_buffer();encode_fast(cmd,&self.fast_dense,&[(&wb.buffer,wb.offset),(&xb,0),(&y,0),(&p,0)],MTLSize::new(r.div_ceil(4)as u64,1,1));cmd.commit();cmd.wait_until_completed();ensure!(cmd.status()==MTLCommandBufferStatus::Completed,"Metal mapped dense failed {name}");
        let out=unsafe{std::slice::from_raw_parts(y.contents().cast::<f32>(),r)}.to_vec();ensure!(out.iter().all(|v|v.is_finite()),"nonfinite dense {name}");return Ok(out);
    }}
    let tile=(32*1024*1024/s).max(1);let mut out=Vec::with_capacity(r);
    for start in (0..r).step_by(tile){let _tilepool=AutoreleasePool::new();let n=tile.min(r-start);self.copied(n*s);let wb=buffer(&self.dev,&w[start*s..(start+n)*s]);let p=buffer(&self.dev,&[c as u32,n as u32,s as u32,k]);let y=scratch(&self.dev,n);
        let cmd=self.q.new_command_buffer();encode(cmd,&self.dp,&[&wb,&xb,&y,&p],MTLSize::new(n as u64,1,1),true);cmd.commit();cmd.wait_until_completed();ensure!(cmd.status()==MTLCommandBufferStatus::Completed,"Metal dense failed {name}");out.extend_from_slice(unsafe{std::slice::from_raw_parts(y.contents().cast::<f32>(),n)});
    }ensure!(out.iter().all(|v|v.is_finite()),"nonfinite dense output {name}");Ok(out)
}
fn control(&self,l:usize,kind:&str,x:&[f32],msg:&[f32])->Result<Vec<f32>>{let mut h=rms(x);h.extend(rms(msg));let p=format!("blk.{l}.loop_{kind}");let z=self.dense(&format!("{p}_down.weight"),&h)?;let gain=self.dense(&format!("{p}_gain.weight"),&z)?;let forget=self.dense(&format!("{p}_forget.weight"),&z)?;ensure!(gain.len()==D&&forget.len()==D,"bad controller shape");Ok((0..D).map(|i|(1.-forget[i].tanh())*x[i]+gain[i].tanh()*msg[i]).collect())}
fn moe(&self,l:usize,input:&[f32])->Result<Vec<f32>>{
    let _timer=Timer::new(&self.stats.moe_ns,&self.stats.moe_calls);let _pool=AutoreleasePool::new();let name=|s:&str|format!("blk.{l}.{s}");let x=norm(input,&self.f(&name("ffn_norm.weight"))?);let logits=self.dense(&name("ffn_gate_inp.weight"),&x)?;
    let bias=if self.g.tensors.contains_key(&name("exp_probs_b.bias")){self.f(&name("exp_probs_b.bias"))?}else{vec![0.;E]};let routes=route(&logits,&bias)?;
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
fn forward(&mut self,token:u32,logits:bool,trace:bool)->Result<Option<Vec<f32>>>{
    let _pool=AutoreleasePool::new();ensure!(self.pos<self.ctx,"context exhausted");ensure!(token<200058,"token outside vocabulary");
    let mut cur=norm(&dense_row(self.g,"token_embd.weight",token as usize)?,&self.f("token_embd_norm.weight")?);let mut blocks:Vec<Vec<f32>>=vec![];let mut prelude=Vec::new();let mut pre_cur=Vec::new();let mut bank=Vec::new();let mut bank_last=Vec::new();
    let queries=self.f("loop_res_query.weight")?;let kvqueries=self.f("loop_kv_res_query.weight")?;ensure!(queries.len()==24*D&&kvqueries.len()==24*D,"loop query shape");
    for visit in 0..48 {let _lp=AutoreleasePool::new();let l=inkling_gguf::physical_layer(visit).context("invalid layer")?;let name=|s:&str|format!("blk.{l}.{s}");let core=(6..18).contains(&l);let pass=if core{(visit-6)/12}else{0};
        if core&&l==6{if pass==0{prelude=blocks.clone();pre_cur=cur.clone();}else{ensure!(blocks.len()>prelude.len(),"invalid loop bank");bank=blocks[prelude.len()+1..].to_vec();bank_last=cur.clone();blocks=prelude.clone();cur=pre_cur.clone();}}
        let messages=if core&&pass>0 {let row=2*(l-6)*D;Some([depth_mix(&bank,&bank_last,&queries[row..row+D]),depth_mix(&bank,&bank_last,&kvqueries[row..row+D]),depth_mix(&bank,&bank_last,&kvqueries[row+D..row+2*D]),depth_mix(&bank,&bank_last,&queries[row+D..row+2*D])])}else{None};
        let residual=cur.clone();let swa=self.g.tensors.contains_key(&name("attn_norm.weight"));let mut inp=[cur.clone(),cur.clone(),cur.clone()];
        if l>0{let query=self.f(&name("attn_res_query.weight"))?;ensure!(query.len()==D*(if swa{1}else{3}),"attention residual query shape layer {l}");for j in 0..3{let row=if swa{0}else{j};inp[j]=depth_mix(&blocks,&cur,&query[row*D..(row+1)*D]);}}
        for j in 0..3 {if let Some(ref msgs)=messages{inp[j]=self.control(l,["attn","k","v"][j],&inp[j],&msgs[j])?;}let suffix=if swa{"attn_norm.weight"}else{["attn_q_inp_norm.weight","attn_k_inp_norm.weight","attn_v_inp_norm.weight"][j]};inp[j]=norm(&inp[j],&self.f(&name(suffix))?);}
        let mut q=self.dense(&name("attn_q.weight"),&inp[0])?;let mut k=self.dense(&name("attn_k.weight"),&inp[1])?;let mut v=self.dense(&name("attn_v.weight"),&inp[2])?;let mut r=self.dense(&name("attn_rel.weight"),&inp[0])?;
        ensure!(q.len()%128==0&&k.len()%128==0&&k.len()==v.len(),"invalid projection shape");let heads=q.len()/128;let kv=k.len()/128;let kc=self.f(&name("attn_k_conv.weight"))?;let vc=self.f(&name("attn_v_conv.weight"))?;
        let kd=if swa{None}else{Some(self.dense(&name("attn_k_conv_proj.weight"),&inp[1])?)};let vd=if swa{None}else{Some(self.dense(&name("attn_v_conv_proj.weight"),&inp[2])?)};
        k=self.state[visit].kc.step(&k,&kc,kd.as_deref())?;v=self.state[visit].vc.step(&v,&vc,vd.as_deref())?;
        clip_heads(&mut q,Some(&self.f(&name("attn_q_clip.weight"))?),128,22.6274166);clip_heads(&mut k,None,128,22.6274166);for vh in v.chunks_exact_mut(128){let a=rms(vh);vh.copy_from_slice(&a);}clip_heads(&mut r,Some(&self.f(&name("attn_rel_clip.weight"))?),16,8.);
        if !swa{let tau=1.+0.1*((self.pos+1)as f32/8192.).max(1.).ln();for x in q.iter_mut().chain(r.iter_mut()){*x*=tau;}}
        let sink=self.dense(&name("attn_sink_proj.weight"),&inp[0])?;let rel=self.f(&name("attn_rel_bias.weight"))?;let s=&mut self.state[visit];s.key.push(k);s.value.push(v);if swa&&s.key.len()>1024{s.key.remove(0);s.value.remove(0);}let mut a=attend(s,&q,&r,&rel,&sink,heads,kv)?;
        let gate=self.dense(&name("attn_gate.weight"),&inp[0])?;ensure!(a.len()==gate.len(),"gate shape");for(x,g)in a.iter_mut().zip(gate){*x*=sigmoid(g);}let a=self.dense(&name("attn_output.weight"),&a)?;let ac=self.f(&name("attn_post_conv.weight"))?;cur=self.state[visit].ac.step(&a,&ac,None)?;
        if l%6==0{blocks.push(residual);}else{cur=add(&residual,&cur);}let ffn_res=cur.clone();let fq=self.f(&name("ffn_res_query.weight"))?;cur=depth_mix(&blocks,&cur,&fq);if let Some(ref msgs)=messages{cur=self.control(l,"mlp",&cur,&msgs[3])?;}let f=self.moe(l,&cur)?;let fc=self.f(&name("ffn_post_conv.weight"))?;cur=add(&ffn_res,&self.state[visit].fc.step(&f,&fc,None)?);ensure!(cur.len()==D&&cur.iter().all(|x|x.is_finite()),"nonfinite state visit {visit}");
        if trace{eprintln!("visit {visit:02} physical {l:02} rms={:.6}", (dot(&cur,&cur)/D as f32).sqrt());}
    }
    self.pos+=1;if !logits{return Ok(None);}let final_q=self.f("output_res_query.weight")?;cur=norm(&depth_mix(&blocks,&cur,&final_q),&self.f("output_norm.weight")?);let mut logits=self.dense("output.weight",&cur)?;ensure!(logits.len()==201024,"output vocabulary mismatch");logits.truncate(200058);for v in &mut logits{*v=30.*(*v/30.).tanh();}Ok(Some(logits))
}
}
fn dense_oracle(e:&Engine,path:&str)->Result<()> {let doc:serde_json::Value=serde_json::from_reader(std::fs::File::open(path)?)?;for t in doc.as_array().context("invalid dense oracle")?{let name=t["name"].as_str().context("missing name")?;let (_,c,r,_,_)=dense_span(e.g,name)?;let x:Vec<f32>=(0..c).map(|i|((i*17%101)as f32-50.)/50.).collect();let want:Vec<f32>=t["expected"].as_array().context("missing expected")?.iter().map(|v|v.as_f64().map(|x|x as f32).context("bad fixture")).collect::<Result<_>>()?;ensure!(want.len()<=r,"oracle rows");let mut cpu_rows=Vec::new();for i in 0..want.len(){let v=dense_row(e.g,name,i)?;cpu_rows.push(dot(&v,&x));}compare(&cpu_rows,&want)?;
    let got=e.dense(name,&x)?;let(_,rel)=compare(&got[..want.len()],&want)?;println!("DENSE ORACLE PASS {name} rel={rel:.3e}");}Ok(())}
fn sample(scores:&[f32],history:&[u32],temp:f32,min_p:f32,penalty:f32,seed:&mut u64)->Result<usize>{
    ensure!(scores.iter().all(|v|v.is_finite())&&!scores.is_empty(),"invalid sampling logits");
    let mut s=scores.to_vec();let mut seen=std::collections::HashSet::new();for &id in history.iter().rev().take(64){if seen.insert(id){if let Some(v)=s.get_mut(id as usize){*v=if *v>=0.{*v/penalty}else{*v*penalty};}}}
    let (best,&max)=s.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1)).unwrap();if temp==0.{return Ok(best);}
    let w:Vec<f64>=s.iter().map(|&v|{let p=((v-max)as f64/temp as f64).exp();if p>=min_p as f64{p}else{0.}}).collect();let total=w.iter().sum::<f64>();
    *seed^=*seed<<13;*seed^=*seed>>7;*seed^=*seed<<17;let mut draw=((*seed>>11)as f64/9007199254740992.)*total;
    for(i,&p)in w.iter().enumerate(){if p>0.&&draw<p{return Ok(i);}draw-=p;}Ok(best)
}
fn main()->Result<()> {
    let _pool=AutoreleasePool::new();let args:Vec<String>=env::args().collect();ensure!(args.len()>=3,"usage: hydra_inkling MODEL --ids 1,2 [--n 1] [--ctx 256] [--trace] [--logits path] | --text PROMPT --tokenizer tokenizer.json | --oracle fixtures.json");let get=|key:&str|args.iter().position(|x|x==key).and_then(|i|args.get(i+1)).map(String::as_str);
    let ctx=get("--ctx").unwrap_or("256").parse::<usize>()?;let n=get("--n").unwrap_or("1").parse::<usize>()?;let trace=args.iter().any(|x|x=="--trace");let g=Gguf::open(Path::new(&args[1]))?;let mut e=Engine::new(&g,ctx)?;
    if let Some(path)=get("--oracle"){return dense_oracle(&e,path);}
    let tok=if let Some(p)=get("--tokenizer"){let t=tokenizers::Tokenizer::from_file(p).map_err(|x|anyhow!("tokenizer: {x}"))?;ensure!(t.get_vocab_size(true)==200058,"tokenizer vocabulary mismatch");Some(t)}else{None};
    let ids:Vec<u32>=if let Some(s)=get("--ids"){s.split(',').map(|x|x.trim().parse::<u32>()).collect::<std::result::Result<_,_>>()?}else{let text=get("--text").context("missing prompt")?;tok.as_ref().context("--text requires --tokenizer")?.encode(text,false).map_err(|x|anyhow!("tokenize: {x}"))?.get_ids().to_vec()};ensure!(!ids.is_empty()&&n>0&&ids.len().checked_add(n).context("length overflow")?<=ctx,"prompt + generation exceeds context");
    eprintln!("HYDRA native Inkling | {} prompt tokens | {n} requested new tokens | {}",ids.len(),e.dev.name());let start=Instant::now();let mut last=None;for(i,&id)in ids.iter().enumerate(){last=e.forward(id,i+1==ids.len(),trace)?;eprintln!("prefill {}/{}",i+1,ids.len());}let mut scores=last.context("no logits")?;eprintln!("prefill elapsed {:.3}s",start.elapsed().as_secs_f64());
    if let Some(p)=get("--logits"){serde_json::to_writer(std::fs::File::create(p)?,&scores)?;}
    let temp=get("--temp").unwrap_or("0").parse::<f32>()?;let min_p=get("--min-p").unwrap_or("0.05").parse::<f32>()?;let penalty=get("--repeat-penalty").unwrap_or("1").parse::<f32>()?;let mut seed=get("--seed").unwrap_or("42").parse::<u64>()?.max(1);ensure!(temp.is_finite()&&temp>=0.&&(0. ..=1.).contains(&min_p)&&penalty.is_finite()&&penalty>=1.,"invalid sampler arguments");
    let started=Instant::now();let mut generated=Vec::new();for i in 0..n {let id=sample(&scores,&generated,temp,min_p,penalty,&mut seed)? as u32;let score=scores[id as usize];generated.push(id);println!("token {} = {id} logit={score:.6}",i+1);if let Some(t)=tok.as_ref(){println!("text: {}",t.decode(&generated,false).map_err(|x|anyhow!("decode: {x}"))?);}if id==200006||i+1==n{break;}scores=e.forward(id,true,trace)?.context("missing logits")?;}
    let elapsed=started.elapsed().as_secs_f64();eprintln!("generated {} token IDs; decode loop {:.3}s (first token comes from prefill)",generated.len(),elapsed);if generated.len()>1{eprintln!("TURBO generation {:.3} t/s",(generated.len()-1)as f64/elapsed);}e.report();Ok(())
}
#[cfg(test)]mod engine_tests{use super::*;
#[test]fn sampler(){let mut rng=42;assert_eq!(sample(&[1.,2.,3.],&[],0.,0.05,1.,&mut rng).unwrap(),2);assert_eq!(sample(&[1.,2.,3.],&[2],0.,0.05,2.,&mut rng).unwrap(),1);assert!(sample(&[f32::NAN],&[],0.,0.05,1.,&mut rng).is_err());}
#[test]fn dense_zero(){for k in [0,8,12,13,14,30]{let(n,b)=dense_layout(k).unwrap();assert_eq!(dense_decode(&vec![0;b],k).unwrap(),vec![0.;n]);}}
#[test]fn conv_history(){let mut c=Conv::default();let w=[1.,2.,3.,4.];assert!((c.step(&[1.],&w,None).unwrap()[0]-5./5f32.sqrt()).abs()<1e-6);assert!((c.step(&[0.],&w,None).unwrap()[0]-3./5f32.sqrt()).abs()<1e-6);}
#[test]fn sink(){let mut s=Visit::default();s.key.push(vec![0.;128]);s.value.push(vec![2.;128]);let a=attend(&s,&vec![0.;128],&[0.;16],&[0.;16],&[0.],1,1).unwrap();assert!(a.iter().all(|x|(*x-1.).abs()<1e-6));}
#[test]fn depth(){let a=vec![1.;D];let b=vec![2.;D];let c=depth_mix(&[a],&b,&vec![0.;D]);assert!(c.iter().all(|x|(*x-1.).abs()<1e-5));}
}
