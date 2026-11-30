// Opt-in full-depth graph. Static operation plan, persistent buffers, no CPU visit readbacks.
struct GxOp { p:ComputePipelineState, args:Vec<(Buffer,u64)>, writes:Vec<Buffer>, grid:MTLSize, threads:u64, groups:bool, tiles:bool }
struct GxGraph { ops:Vec<GxOp>, head:Vec<GxOp>, pos:Buffer, input:Buffer, output:Buffer, attn:Vec<(Buffer,u32,u32,u32)>, ctx:usize }
struct GxBuild<'e,'g> { e:&'e Engine<'g>, ops:Vec<GxOp>, pos:Buffer, attn:Vec<(Buffer,u32,u32,u32)>, norm:ComputePipelineState, depth:ComputePipelineState, control:ComputePipelineState, control64:ComputePipelineState, kv:ComputePipelineState, post:ComputePipelineState }
impl<'e,'g> GxBuild<'e,'g> {
    fn tmp(&self,n:usize)->Buffer{scratch(&self.e.dev,n)}
    fn u(&self,v:&[u32])->Buffer{buffer(&self.e.dev,v)}
    fn f(&self,name:&str)->Result<Buffer>{let v=self.e.f(name)?;Ok(self.e.constant(name,&v))}
    fn weight(&self,name:&str,len:usize)->Result<(Buffer,u64)>{self.e.prepare_view(name,len)?;let views=self.e.views.borrow();if let Some(Some(v))=views.get(name){return Ok((v.buffer.clone(),v.offset));}drop(views);ensure!(len<=8*1024*1024,"graph requires mapped weight {name}");let t=self.e.g.tensors.get(name).context("missing graph tensor")?;Ok((self.e.constant(name,&self.e.g.bytes[t.offset..t.offset+len]),0))}
    fn op(&mut self,p:&ComputePipelineState,args:&[(&Buffer,u64)],writes:&[&Buffer],grid:MTLSize,threads:u64,groups:bool,tiles:bool){self.ops.push(GxOp{p:p.clone(),args:args.iter().map(|(b,o)|((*b).clone(),*o)).collect(),writes:writes.iter().map(|b|(*b).clone()).collect(),grid,threads,groups,tiles});}
    fn normalize(&mut self,x:&Buffer,w:Option<&Buffer>,y:&Buffer,offset:u64){let p=self.norm.clone();let flag=self.u(&[w.is_some() as u32]);self.op(&p,&[(x,0),(w.unwrap_or(x),0),(y,offset),(&flag,0)],&[y],MTLSize::new(1,1,1),128,true,false);}
    fn normalized(&mut self,x:&Buffer,w:Option<&Buffer>)->Buffer{let y=self.tmp(D);self.normalize(x,w,&y,0);y}
    fn depth_mix(&mut self,blocks:&[Buffer],cur:&Buffer,query:&Buffer)->Result<Buffer>{ensure!(blocks.len()<=4,"graph depth bank overflow");let p=self.depth.clone();let y=self.tmp(D);let n=self.u(&[blocks.len() as u32]);let b=|j|blocks.get(j).unwrap_or(cur);self.op(&p,&[(b(0),0),(b(1),0),(b(2),0),(b(3),0),(cur,0),(query,0),(&y,0),(&n,0)],&[&y],MTLSize::new(1,1,1),256,true,false);Ok(y)}
    fn dense(&mut self,name:&str,x:&Buffer)->Result<(Buffer,usize)>{let(w,c,r,s,k)=dense_span(self.e.g,name)?;let(wb,off)=self.weight(name,w.len())?;ensure!(x.length()>=c as u64*4,"graph dense input {name}");let y=self.tmp(r);let prm=self.u(&[c as u32,r as u32,s as u32,k]);let head=name=="output.weight"&&self.e.ap_vocab;let p=if head{self.e.ap_head.clone()}else{self.e.fast_dense.clone()};let (rows,threads)=if head{(2*self.e.ap_groups,self.e.ap_groups*32)}else{(4,128)};self.op(&p,&[(&wb,off),(x,0),(&y,0),(&prm,0)],&[&y],MTLSize::new((r as u64).div_ceil(rows),1,1),threads,true,false);Ok((y,r))}
    fn controller(&mut self,l:usize,kind:&str,x:&Buffer,msg:&Buffer)->Result<Buffer>{let h=self.tmp(2*D);self.normalize(x,None,&h,0);self.normalize(msg,None,&h,(D*4)as u64);let p=format!("blk.{l}.loop_{kind}");let (z,n)=self.dense(&format!("{p}_down.weight"),&h)?;ensure!(n==64,"controller rank");if std::env::args().any(|a|a=="--apex-graph-controller-fusion") {
        let gn=format!("{p}_gain.weight");let fnm=format!("{p}_forget.weight");
        let(gw,gc,gr,gs,gk)=dense_span(self.e.g,&gn)?;let(fw,fc,fr,fs,fk)=dense_span(self.e.g,&fnm)?;
        ensure!(gc==64&&fc==64&&gr==D&&fr==D&&gs==256&&fs==256&&gk==0&&fk==0,"rank64 controller dimensions");
        let(gb,go)=self.weight(&gn,gw.len())?;let(fb,fo)=self.weight(&fnm,fw.len())?;
        let y=self.tmp(D);let pipe=self.control64.clone();ensure!(pipe.thread_execution_width()==32&&pipe.max_total_threads_per_threadgroup()>=128,"controller SIMD32 required");
        self.op(&pipe,&[(x,0),(msg,0),(&z,0),(&gb,go),(&fb,fo),(&y,0)],&[&y],MTLSize::new(D.div_ceil(4) as u64,1,1),128,true,false);return Ok(y);
        }let(g,n)=self.dense(&format!("{p}_gain.weight"),&z)?;let(f,m)=self.dense(&format!("{p}_forget.weight"),&z)?;ensure!(n==D&&m==D,"controller width");let y=self.tmp(D);let p=self.control.clone();self.op(&p,&[(x,0),(msg,0),(&g,0),(&f,0),(&y,0)],&[&y],MTLSize::new(D as u64,1,1),32,false,false);Ok(y)}
    fn post_conv(&mut self,name:&str,x:&Buffer,res:&Buffer,add:bool)->Result<Buffer>{let w=self.f(name)?;ensure!(w.length()==(4*D*4)as u64,"post conv shape");let ring=self.tmp(3*D);let y=self.tmp(D);let pos=self.pos.clone();let flag=self.u(&[add as u32]);let p=self.post.clone();self.op(&p,&[(x,0),(&w,0),(&ring,0),(res,0),(&y,0),(&pos,0),(&flag,0)],&[&y,&ring],MTLSize::new(D as u64,1,1),32,false,false);Ok(y)}
    fn attention(&mut self,l:usize,swa:bool,inp:&[Buffer;3])->Result<Buffer>{let name=|s:&str|format!("blk.{l}.{s}");let mut ys=Vec::new();let mut ns=Vec::new();for (suffix,j) in [("attn_q.weight",0),("attn_k.weight",1),("attn_v.weight",2),("attn_rel.weight",0),("attn_sink_proj.weight",0),("attn_gate.weight",0),("attn_k_conv_proj.weight",1),("attn_v_conv_proj.weight",2)].into_iter().take(if swa{6}else{8}){let(y,n)=self.dense(&name(suffix),&inp[j])?;ys.push(y);ns.push(n);}
        let heads=ns[0]/128;let width=ns[1];let kv=width/128;ensure!(heads>0&&kv>0&&heads%kv==0&&ns[0]%128==0&&width%128==0&&ns[2]==width&&ns[3]==heads*16&&ns[4]==heads&&ns[5]==ns[0],"graph attention dimensions");
        let mut clip=Vec::new();for (j,lim,hw,suffix) in [(0,22.6274166f32,128,"attn_q_clip.weight"),(3,8.0,16,"attn_rel_clip.weight")]{let w=self.f(&name(suffix))?;let y=self.tmp(ns[j]);let prm=self.u(&[hw,lim.to_bits(),1.0f32.to_bits()]);let p=self.e.fa_clip.clone();self.op(&p,&[(&ys[j],0),(&w,0),(&y,0),(&prm,0)],&[&y],MTLSize::new((ns[j]/hw as usize)as u64,1,1),32,true,false);clip.push(y);}
        let mut caches=Vec::new();for j in 0..2 {let w=self.f(&name(if j==0{"attn_k_conv.weight"}else{"attn_v_conv.weight"}))?;ensure!(w.length()==(width*16)as u64,"graph KV convolution shape");let ring=self.tmp(3*width);let cache=self.tmp(self.e.ctx*width);let taps=if swa{0}else{ensure!(ns[6+j]>0&&ns[6+j]%4==0&&width%(ns[6+j]/4)==0,"graph dynamic taps");ns[6+j]/4};let dynw=if swa{&ys[1+j]}else{&ys[6+j]};let prm=self.u(&[width as u32,taps as u32,j as u32]);let pos=self.pos.clone();let p=self.kv.clone();self.op(&p,&[(&ys[1+j],0),(&w,0),(&ring,0),(dynw,0),(&cache,0),(&prm,0),(&pos,0)],&[&ring,&cache],MTLSize::new(kv as u64,1,1),32,true,false);caches.push(cache);}
        let bias=self.f(&name("attn_rel_bias.weight"))?;let extent=bias.length() as u32/64;let prm=self.u(&[1,heads as u32,kv as u32,extent,1]);self.attn.push((prm.clone(),heads as u32,kv as u32,extent));let partial=self.tmp(heads*self.e.ctx.div_ceil(32)*130);let a=self.tmp(ns[0]);let p=self.e.attn_tile.clone();self.op(&p,&[(&caches[0],0),(&caches[1],0),(&clip[0],0),(&clip[1],0),(&bias,0),(&partial,0),(&prm,0)],&[&partial],MTLSize::new(heads as u64,1,1),32,true,true);let p=self.e.attn_merge.clone();self.op(&p,&[(&partial,0),(&ys[4],0),(&ys[5],0),(&a,0),(&prm,0)],&[&a],MTLSize::new(heads as u64,1,1),32,true,false);let (out,n)=self.dense(&name("attn_output.weight"),&a)?;ensure!(n==D,"graph attention output");Ok(out)
    }
    fn moe(&mut self,l:usize,input:&Buffer)->Result<Buffer>{let name=|s:&str|format!("blk.{l}.{s}");let w=self.f(&name("ffn_norm.weight"))?;let x=self.normalized(input,Some(&w));let(logits,r)=self.dense(&name("ffn_gate_inp.weight"),&x)?;ensure!(r==E,"graph router shape");let bias=if self.e.g.tensors.contains_key(&name("exp_probs_b.bias")){self.f(&name("exp_probs_b.bias"))?}else{buffer(&self.e.dev,&[0f32;E])};let up_scale=buffer(&self.e.dev,&scales(self.e.g,&name("ffn_gate_up_exps.scale"))?);let dn_scale=buffer(&self.e.dev,&scales(self.e.g,&name("ffn_down_exps.scale"))?);let ids=self.tmp(K);let rw=self.tmp(K);let us=self.tmp(K);let ds=self.tmp(K);let p=self.e.route_gpu.clone();self.op(&p,&[(&logits,0),(&bias,0),(&up_scale,0),(&dn_scale,0),(&ids,0),(&rw,0),(&us,0),(&ds,0)],&[&ids,&rw,&us,&ds],MTLSize::new(1,1,1),32,true,false);
        let shape=|s:&str,c:usize,r:usize,shared:bool|->Result<([u32;5],usize)>{let t=self.e.g.tensors.get(s).context("graph missing expert")?;ensure!(t.dims==[c as u64,r as u64,E as u64],"graph expert dimensions");let(n,b)=layout(t.kind)?;ensure!(c%n==0,"graph expert stride");let stride=c/n*b;let len=stride*r*E;ensure!(len<=t.span,"graph expert span");Ok(([c as u32,r as u32,stride as u32,t.kind,shared as u32],len))};let up=name("ffn_gate_up_exps.weight");let dn=name("ffn_down_exps.weight");let(up_p,up_n)=shape(&up,D,2*F,true)?;let(dn_p,dn_n)=shape(&dn,F,D,false)?;let(upb,uo)=self.weight(&up,up_n)?;let(dnb,doff)=self.weight(&dn,dn_n)?;let up_p=self.u(&up_p);let dn_p=self.u(&dn_p);let h=self.tmp(K*F);let grid=self.e.grid.clone();let p=if self.e.ap_pair{self.e.ap_gate.clone()}else{self.e.gate_situ.clone()};let groups=if self.e.ap_pair{self.e.ap_groups}else{4};self.op(&p,&[(&upb,uo),(&x,0),(&h,0),(&up_p,0),(&grid,0),(&ids,0),(&us,0)],&[&h],MTLSize::new((F as u64).div_ceil(groups),K as u64,1),groups*32,true,false);let out=self.tmp(D);
        if self.e.ap_fused{let p=self.e.ap_down.clone();self.op(&p,&[(&dnb,doff),(&h,0),(&out,0),(&dn_p,0),(&grid,0),(&ids,0),(&ds,0),(&rw,0)],&[&out],MTLSize::new(D as u64,1,1),256,true,false);}else{let p=self.e.ap_down_separate.clone();let dy=self.tmp(K*D);self.op(&p,&[(&dnb,doff),(&h,0),(&dy,0),(&dn_p,0),(&grid,0),(&ids,0)],&[&dy],MTLSize::new(D.div_ceil(4)as u64,K as u64,1),128,true,false);let p=self.e.mix.clone();self.op(&p,&[(&dy,0),(&ds,0),(&rw,0),(&out,0)],&[&out],MTLSize::new(D as u64,1,1),32,false,false);}Ok(out)
    }
}
impl GxGraph {
    fn new(e:&Engine)->Result<Self>{ensure!(e.ctx<=1024&&e.core_passes==3,"graph requires full depth and context <=1024");ensure!(!e.cpu_attention&&!e.cpu_routing&&!e.copy_only&&!e.serial_projections&&e.repack_layers==0,"graph incompatible with CPU/copy/repack debugging modes");let lib=e.dev.new_library_with_source(include_str!("../kernels/nexus_graph.metal"),&CompileOptions::new()).map_err(|x|anyhow!("graph Metal compile: {x}"))?;let pos=buffer(&e.dev,&[0u32]);let input=scratch(&e.dev,D);let mut b=GxBuild{e,ops:Vec::new(),pos:pos.clone(),attn:Vec::new(),norm:pipeline(&e.dev,&lib,"gx_norm")?,depth:pipeline(&e.dev,&lib,"gx_depth")?,control:pipeline(&e.dev,&lib,"gx_control")?,control64:pipeline(&e.dev,&lib,"gx_control_rank64")?,kv:pipeline(&e.dev,&lib,"gx_kv")?,post:pipeline(&e.dev,&lib,"gx_post")?};ensure!(b.depth.max_total_threads_per_threadgroup()>=256&&b.norm.thread_execution_width()==32,"graph SIMD requirements");let mut cur=input.clone();let mut blocks:Vec<Buffer>=Vec::new();let mut prelude=Vec::new();let mut pre_cur=input.clone();let mut bank=Vec::new();let mut bank_last=input.clone();
        for visit in 0..48 {let l=inkling_gguf::physical_layer(visit).context("graph visit")?;let name=|s:&str|format!("blk.{l}.{s}");let core=(6..18).contains(&l);let pass=if core{(visit-6)/12}else{0};if core&&l==6{if pass==0{prelude=blocks.clone();pre_cur=cur.clone();}else{ensure!(blocks.len()>prelude.len(),"graph loop bank");bank=blocks[prelude.len()+1..].to_vec();bank_last=cur.clone();blocks=prelude.clone();cur=pre_cur.clone();}}
            let mut msg=Vec::new();if core&&pass>0{let row=2*(l-6)*D;for (queries,start) in [(&e.loop_queries,row),(&e.loop_kvqueries,row),(&e.loop_kvqueries,row+D),(&e.loop_queries,row+D)]{let q=buffer(&e.dev,&queries[start..start+D]);msg.push(b.depth_mix(&bank,&bank_last,&q)?);}}
            let swa=e.g.tensors.contains_key(&name("attn_norm.weight"));let shared=swa&&msg.is_empty();let q=if l>0{Some(e.f(&name("attn_res_query.weight"))?)}else{None};let mut ins=Vec::new();for j in 0..if shared{1}else{3}{let mut x=if let Some(q)=&q{let row=if swa{0}else{j};ensure!(q.len()==D*if swa{1}else{3},"graph residual query shape");let q=buffer(&e.dev,&q[row*D..(row+1)*D]);b.depth_mix(&blocks,&cur,&q)?}else{cur.clone()};if !msg.is_empty(){x=b.controller(l,["attn","k","v"][j],&x,&msg[j])?;}let w=b.f(&name(if swa{"attn_norm.weight"}else{["attn_q_inp_norm.weight","attn_k_inp_norm.weight","attn_v_inp_norm.weight"][j]}))?;ins.push(b.normalized(&x,Some(&w)));}if shared{ins.push(ins[0].clone());ins.push(ins[0].clone());}let inp:[Buffer;3]=ins.try_into().map_err(|_|anyhow!("graph input count"))?;
            let a=b.attention(l,swa,&inp)?;if l%6==0{blocks.push(b.normalized(&cur,None));}cur=b.post_conv(&name("attn_post_conv.weight"),&a,&cur,l%6!=0)?;let fq=b.f(&name("ffn_res_query.weight"))?;let mut x=b.depth_mix(&blocks,&cur,&fq)?;if !msg.is_empty(){x=b.controller(l,"mlp",&x,&msg[3])?;}let f=b.moe(l,&x)?;cur=b.post_conv(&name("ffn_post_conv.weight"),&f,&cur,true)?;
        }
        let ops=std::mem::take(&mut b.ops);let q=b.f("output_res_query.weight")?;let w=b.f("output_norm.weight")?;let x=b.depth_mix(&blocks,&cur,&q)?;let x=b.normalized(&x,Some(&w));let(output,n)=b.dense("output.weight",&x)?;ensure!(n==201024,"graph output head");eprintln!("NEXUS GRAPH compiled {} visit dispatches + {} head dispatches; 1 command buffer/token",ops.len(),b.ops.len());Ok(Self{ops,head:b.ops,pos,input,output,attn:b.attn,ctx:e.ctx})
    }
    fn run(&self,e:&Engine,id:u32,pos:usize,logits:bool)->Result<()>{let _pool=AutoreleasePool::new();ensure!(pos<self.ctx&&id<200058,"graph input outside context/vocabulary");let w=e.start_token(id)?;write_shared(&self.input,&w.cur,0);write_shared(&self.pos,&[pos as u32],0);let tiles=(pos+1).div_ceil(32) as u32;for (p,h,k,extent) in &self.attn{write_shared(p,&[(pos+1)as u32,*h,*k,*extent,tiles],0);}let cmd=e.q.new_command_buffer();let enc=cmd.new_compute_command_encoder();let mut prev_pipe=None;let mut bindings:Vec<Option<(usize,u64)>>=Vec::new();for op in self.ops.iter().chain(self.head.iter().take(if logits{self.head.len()}else{0})){let key=op.p.as_ptr() as usize;if prev_pipe!=Some(key){enc.set_compute_pipeline_state(&op.p);prev_pipe=Some(key);}
        for (i,(b,off)) in op.args.iter().enumerate(){let key=(b.as_ptr() as usize,*off);if bindings.len()<=i{bindings.resize(i+1,None);}if bindings[i]!=Some(key){enc.set_buffer(i as u64,Some(b),*off);bindings[i]=Some(key);}}let grid=if op.tiles{MTLSize::new(op.grid.width,tiles as u64,1)}else{op.grid};let threads=MTLSize::new(op.threads,1,1);if op.groups{enc.dispatch_thread_groups(grid,threads);}else{enc.dispatch_threads(grid,threads);}for b in &op.writes{enc.memory_barrier_with_resources(&[b]);}}
        enc.end_encoding();e.complete(cmd,"full GPU graph")
    }

    fn raw_scores(&self) -> &[f32] {
        // run() waits for completion before the CPU reads this shared buffer.
        unsafe { std::slice::from_raw_parts(self.output.contents().cast::<f32>(), 200058) }
    }

    fn scores(&self) -> Result<Vec<f32>> {
        self.raw_scores().iter().map(|&raw| {
            ensure!(raw.is_finite(), "graph nonfinite logits");
            Ok(softcap(raw))
        }).collect()
    }
}

fn gx_main(e:&Engine,ids:&[u32],tok:Option<&tokenizers::Tokenizer>,args:&[String],n:usize)->Result<()> {
    let get=|k:&str|args.iter().position(|x|x==k).and_then(|i|args.get(i+1)).map(String::as_str);
    ensure!(get("--speculate").unwrap_or("0")=="0","graph does not support speculative rollback yet");let temp=get("--temp").unwrap_or("0").parse::<f32>()?;let min_p=get("--min-p").unwrap_or("0.05").parse::<f32>()?;let penalty=get("--repeat-penalty").unwrap_or("1").parse::<f32>()?;let mut seed=get("--seed").unwrap_or("42").parse::<u64>()?.max(1);ensure!(temp.is_finite()&&temp>=0.&&(0. ..=1.).contains(&min_p)&&penalty.is_finite()&&penalty>=1.,"invalid sampler arguments");
    let g = GxGraph::new(e)?;
    let mut output = TokenOutput::new(tok, args.iter().any(|a| a == "--stream"))?;
    let start = Instant::now();
    for (i,&id) in ids.iter().enumerate() { g.run(e,id,i,i+1 == ids.len())?; }
    eprintln!("prefill elapsed {:.3}s",start.elapsed().as_secs_f64());
    if let Some(path) = get("--logits") {
        serde_json::to_writer(std::fs::File::create(path)?, &g.scores()?)?;
    }
    e.gpu_seconds.set([0.;5]);
    e.gpu_submissions.set([0;5]);
    let start = Instant::now();
    let mut generated = Vec::with_capacity(n);
    while generated.len() < n {
        let (id,score) = if temp == 0. && penalty == 1. {
            greedy_raw(g.raw_scores())?
        } else {
            let scores = g.scores()?;
            let i = sample(&scores,&generated,temp,min_p,penalty,&mut seed)?;
            (i as u32,scores[i])
        };
        output.emit(&mut generated,id,score)?;
        if id==200006 || generated.len()==n { break; }
        g.run(e,id,ids.len()+generated.len()-1,true)?;
    }
    output.finish(&generated)?;
    let elapsed = start.elapsed().as_secs_f64();
    eprintln!("generated {} token IDs; decode loop {:.6}s (first token comes from prefill)",generated.len(),elapsed);
    if generated.len()>1 { eprintln!("APEX generation {:.3} t/s",(generated.len()-1)as f64/elapsed); }
    if e.trace_gpu_time { eprintln!("GRAPH GPU decode ms={:.2} submissions={}",e.gpu_seconds.get()[4]*1000.,e.gpu_submissions.get()[4]); }
    Ok(())
}
