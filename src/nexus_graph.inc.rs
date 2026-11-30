// Opt-in full-depth graph. Static operation plan, persistent buffers, no CPU visit readbacks.
#[derive(Clone)]
struct GxOp { p:ComputePipelineState, args:Vec<(Buffer,u64)>, writes:Vec<Buffer>, grid:MTLSize, threads:u64, groups:bool, tiles:bool, barrier_after:bool, pair:Option<GxPairOp>, stage:GxStage }
struct GxGraph { draft:Option<(usize,Vec<GxOp>,Buffer)>, ops:Vec<GxOp>, head:Vec<GxOp>, lane:GxLane, pair:Option<GxPair>, ctx:usize, concurrent:bool }
struct GxBuild<'e,'g> { e:&'e Engine<'g>, window_tile:ComputePipelineState, signed_gate:Option<(ComputePipelineState,Buffer)>, packed:Option<PackedKernels>, wide:Option<WideKernels>, norm_pair:Option<ComputePipelineState>, ring_slots:usize, history:Vec<Buffer>, ops:Vec<GxOp>, pos:Buffer, attn:Vec<(Buffer,u32,u32,u32,bool)>, norm:ComputePipelineState, depth:ComputePipelineState, control:ComputePipelineState, control64:ComputePipelineState, kv:ComputePipelineState, post:ComputePipelineState }
impl<'e,'g> GxBuild<'e,'g> {
    fn tmp(&self,n:usize)->Buffer{scratch(&self.e.dev,n)}
    fn u(&self,v:&[u32])->Buffer{buffer(&self.e.dev,v)}
    fn f(&self,name:&str)->Result<Buffer>{let v=self.e.f(name)?;Ok(self.e.constant(name,&v))}
    fn weight(&self,name:&str,len:usize)->Result<(Buffer,u64)>{self.e.prepare_view(name,len)?;let views=self.e.views.borrow();if let Some(Some(v))=views.get(name){return Ok((v.buffer.clone(),v.offset));}drop(views);ensure!(len<=8*1024*1024,"graph requires mapped weight {name}");let t=self.e.g.tensors.get(name).context("missing graph tensor")?;Ok((self.e.constant(name,&self.e.g.bytes[t.offset..t.offset+len]),0))}
    fn op(&mut self,p:&ComputePipelineState,args:&[(&Buffer,u64)],writes:&[&Buffer],grid:MTLSize,threads:u64,groups:bool,tiles:bool){self.ops.push(GxOp{p:p.clone(),args:args.iter().map(|(b,o)|((*b).clone(),*o)).collect(),writes:writes.iter().map(|b|(*b).clone()).collect(),grid,threads,groups,tiles,barrier_after:true,pair:None,stage:GxStage::Other});}
    fn tag(&mut self, start: usize, stage: GxStage) {
        for op in &mut self.ops[start..] { op.stage = stage; }
    }
    fn last_op(&mut self) -> &mut GxOp {
        self.ops.last_mut().expect("graph operation was just recorded")
    }
    fn normalize(&mut self,x:&Buffer,w:Option<&Buffer>,y:&Buffer,offset:u64){let p=self.norm.clone();let flag=self.u(&[w.is_some() as u32]);self.op(&p,&[(x,0),(w.unwrap_or(x),0),(y,offset),(&flag,0)],&[y],MTLSize::new(1,1,1),128,true,false);}
    fn normalized(&mut self,x:&Buffer,w:Option<&Buffer>)->Buffer{let y=self.tmp(D);self.normalize(x,w,&y,0);y}
    fn depth_mix(&mut self,blocks:&[Buffer],cur:&Buffer,query:&Buffer)->Result<Buffer>{ensure!(blocks.len()<=4,"graph depth bank overflow");let p=self.depth.clone();let y=self.tmp(D);let n=self.u(&[blocks.len() as u32]);let b=|j|blocks.get(j).unwrap_or(cur);self.op(&p,&[(b(0),0),(b(1),0),(b(2),0),(b(3),0),(cur,0),(query,0),(&y,0),(&n,0)],&[&y],MTLSize::new(1,1,1),256,true,false);Ok(y)}
    fn dense(&mut self, name: &str, x: &Buffer) -> Result<(Buffer,usize)> {
        let (weights,cols,rows,stride,kind)=dense_span(self.e.g,name)?;
        let (wb,off)=self.weight(name,weights.len())?;
        ensure!(x.length() >= cols as u64*4,"graph dense input {name}");
        let vocab=name=="output.weight";
        if vocab { ensure!(rows==201024,"padded output tensor shape"); }
        let live_rows=if vocab {200058} else {rows};
        let y=self.tmp(live_rows);
        let params=self.u(&[cols as u32,live_rows as u32,stride as u32,kind]);
        let wide = self.wide.as_ref().and_then(|k| k.dense(kind, off, stride));
        let is_wide = wide.is_some();
        let (pipe,per_group,threads)=if let Some((pipe, rows_per_group))=wide {
            (pipe.clone(),rows_per_group,128)
        } else if let Some(pipe)=self.packed.as_ref().and_then(|k| k.dense.get(&kind)) {
            (pipe.clone(),4,128)
        } else if vocab && self.e.ap_vocab {
            (self.e.ap_head.clone(),2*self.e.ap_groups,self.e.ap_groups*32)
        } else {(self.e.fast_dense.clone(),4,128)};
        self.op(&pipe,&[(&wb,off),(x,0),(&y,0),(&params,0)],&[&y],
                MTLSize::new((live_rows as u64).div_ceil(per_group),1,1),threads,true,false);
        let allow_pair = is_wide || self.packed.as_ref().is_some_and(|k| k.dense.contains_key(&kind)) ||
            (vocab && self.e.ap_vocab) || !env::args().any(|a| a == "--legacy-dot" || a == "--apex-legacy-dense");
        if allow_pair && matches!(kind, 0|1|8|12|13|14|30) {
            self.last_op().pair = Some(GxPairOp::Dense { kind, rows: live_rows, wide: is_wide });
        }
        if vocab { self.last_op().stage = GxStage::Head; }
        Ok((y,live_rows))
    }
    fn controller(&mut self,l:usize,kind:&str,x:&Buffer,msg:&Buffer)->Result<Buffer>{let start = self.ops.len(); let h=self.tmp(2*D);
        if let Some(pipe) = self.norm_pair.clone() {
            self.op(&pipe,&[(x,0),(msg,0),(&h,0)],&[&h],MTLSize::new(2,1,1),128,true,false);
        } else {
            self.normalize(x,None,&h,0);
            self.normalize(msg,None,&h,(D*4)as u64);
        }
        let p=format!("blk.{l}.loop_{kind}");let (z,n)=self.dense(&format!("{p}_down.weight"),&h)?;ensure!(n==64,"controller rank");if self.norm_pair.is_some() {
        let gn=format!("{p}_gain.weight");let fnm=format!("{p}_forget.weight");
        let(gw,gc,gr,gs,gk)=dense_span(self.e.g,&gn)?;let(fw,fc,fr,fs,fk)=dense_span(self.e.g,&fnm)?;
        ensure!(gc==64&&fc==64&&gr==D&&fr==D&&gs==256&&fs==256&&gk==0&&fk==0,"rank64 controller dimensions");
        let(gb,go)=self.weight(&gn,gw.len())?;let(fb,fo)=self.weight(&fnm,fw.len())?;
        let y=self.tmp(D);let pipe=self.control64.clone();ensure!(pipe.thread_execution_width()==32&&pipe.max_total_threads_per_threadgroup()>=128,"controller SIMD32 required");
        self.op(&pipe,&[(x,0),(msg,0),(&z,0),(&gb,go),(&fb,fo),(&y,0)],&[&y],MTLSize::new(D.div_ceil(4) as u64,1,1),128,true,false);self.tag(start,GxStage::Controller);return Ok(y);
        }let(g,n)=self.dense(&format!("{p}_gain.weight"),&z)?;let(f,m)=self.dense(&format!("{p}_forget.weight"),&z)?;ensure!(n==D&&m==D,"controller width");let y=self.tmp(D);let p=self.control.clone();self.op(&p,&[(x,0),(msg,0),(&g,0),(&f,0),(&y,0)],&[&y],MTLSize::new(D as u64,1,1),32,false,false);self.tag(start,GxStage::Controller);Ok(y)}
    fn post_conv(&mut self,name:&str,x:&Buffer,res:&Buffer,add:bool)->Result<Buffer>{let w=self.f(name)?;ensure!(w.length()==(4*D*4)as u64,"post conv shape");let ring=self.tmp(self.ring_slots*D);self.history.push(ring.clone());let y=self.tmp(D);let pos=self.pos.clone();let flag=self.u(&[add as u32]);let p=self.post.clone();self.op(&p,&[(x,0),(&w,0),(&ring,0),(res,0),(&y,0),(&pos,0),(&flag,0)],&[&y,&ring],MTLSize::new(D as u64,1,1),32,false,false);Ok(y)}
    fn attention(&mut self,l:usize,swa:bool,inp:&[Buffer;3])->Result<Buffer>{let name=|s:&str|format!("blk.{l}.{s}");let mut ys=Vec::new();let mut ns=Vec::new();let projection_start=self.ops.len();for (suffix,j) in [("attn_q.weight",0),("attn_k.weight",1),("attn_v.weight",2),("attn_rel.weight",0),("attn_sink_proj.weight",0),("attn_gate.weight",0),("attn_k_conv_proj.weight",1),("attn_v_conv_proj.weight",2)].into_iter().take(if swa{6}else{8}){let(y,n)=self.dense(&name(suffix),&inp[j])?;ys.push(y);ns.push(n);}
        self.tag(projection_start, GxStage::Projection);
        let attention_start = self.ops.len();
        if self.e.concurrent_projections {
            let last = self.ops.len() - 1;
            for op in &mut self.ops[projection_start..last] { op.barrier_after = false; }
        }
        let heads=ns[0]/128;let width=ns[1];let kv=width/128;ensure!(heads>0&&kv>0&&heads%kv==0&&ns[0]%128==0&&width%128==0&&ns[2]==width&&ns[3]==heads*16&&ns[4]==heads&&ns[5]==ns[0],"graph attention dimensions");
        let mut clip=Vec::new();for (j,lim,hw,suffix) in [(0,22.6274166f32,128,"attn_q_clip.weight"),(3,8.0,16,"attn_rel_clip.weight")]{let w=self.f(&name(suffix))?;let y=self.tmp(ns[j]);let prm=self.u(&[hw,lim.to_bits(),1.0f32.to_bits()]);let long=!swa && self.e.ctx>8192;let p=if long{pipeline(&self.e.dev,&self.e.decode_lib,"fa_clip_long")?}else{self.e.fa_clip.clone()};let pos=self.pos.clone();let bindings=[(&ys[j],0),(&w,0),(&y,0),(&prm,0),(&pos,0)];self.op(&p,&bindings[..if long{5}else{4}],&[&y],MTLSize::new((ns[j]/hw as usize)as u64,1,1),32,true,false);clip.push(y);}
        let window=swa && self.e.ctx>1024;let cache_rows=if window{1025}else{self.e.ctx};let max_tiles=self.e.ctx.min(if window{1024}else{self.e.ctx}).div_ceil(32);let mut caches=Vec::new();for j in 0..2 {let w=self.f(&name(if j==0{"attn_k_conv.weight"}else{"attn_v_conv.weight"}))?;ensure!(w.length()==(width*16)as u64,"graph KV convolution shape");let ring=self.tmp(self.ring_slots*width);let cache=self.tmp(cache_rows*width);self.history.extend([ring.clone(),cache.clone()]);let taps=if swa{0}else{ensure!(ns[6+j]>0&&ns[6+j]%4==0&&width%(ns[6+j]/4)==0,"graph dynamic taps");ns[6+j]/4};let dynw=if swa{&ys[1+j]}else{&ys[6+j]};let prm=self.u(&[width as u32,taps as u32,j as u32,window as u32]);let pos=self.pos.clone();let p=self.kv.clone();self.op(&p,&[(&ys[1+j],0),(&w,0),(&ring,0),(dynw,0),(&cache,0),(&prm,0),(&pos,0)],&[&ring,&cache],MTLSize::new(kv as u64,1,1),32,true,false);caches.push(cache);}
        let bias=self.f(&name("attn_rel_bias.weight"))?;let extent=bias.length() as u32/64;let prm=self.u(&[1,heads as u32,kv as u32,extent,1]);self.attn.push((prm.clone(),heads as u32,kv as u32,extent,window));let partial=self.tmp(heads*max_tiles*130);let a=self.tmp(ns[0]);let p=if window{self.window_tile.clone()}else{self.e.attn_tile.clone()};self.op(&p,&[(&caches[0],0),(&caches[1],0),(&clip[0],0),(&clip[1],0),(&bias,0),(&partial,0),(&prm,0)],&[&partial],MTLSize::new(heads as u64,max_tiles as u64,1),32,true,true);let p=self.e.attn_merge.clone();self.op(&p,&[(&partial,0),(&ys[4],0),(&ys[5],0),(&a,0),(&prm,0)],&[&a],MTLSize::new(heads as u64,1,1),32,true,false);self.tag(attention_start,GxStage::Attention);let (out,n)=self.dense(&name("attn_output.weight"),&a)?;self.last_op().stage=GxStage::Projection;ensure!(n==D,"graph attention output");Ok(out)
    }
    fn moe(&mut self,l:usize,input:&Buffer)->Result<Buffer>{let name=|s:&str|format!("blk.{l}.{s}");let w=self.f(&name("ffn_norm.weight"))?;let x=self.normalized(input,Some(&w));let(logits,r)=self.dense(&name("ffn_gate_inp.weight"),&x)?;ensure!(r==E,"graph router shape");let bias=if self.e.g.tensors.contains_key(&name("exp_probs_b.bias")){self.f(&name("exp_probs_b.bias"))?}else{buffer(&self.e.dev,&[0f32;E])};let up_scale=buffer(&self.e.dev,&scales(self.e.g,&name("ffn_gate_up_exps.scale"))?);let dn_scale=buffer(&self.e.dev,&scales(self.e.g,&name("ffn_down_exps.scale"))?);let ids=self.tmp(K);let rw=self.tmp(K);let us=self.tmp(K);let ds=self.tmp(K);let p=self.e.route_gpu.clone();self.op(&p,&[(&logits,0),(&bias,0),(&up_scale,0),(&dn_scale,0),(&ids,0),(&rw,0),(&us,0),(&ds,0)],&[&ids,&rw,&us,&ds],MTLSize::new(1,1,1),32,true,false);
        let shape=|s:&str,c:usize,r:usize,shared:bool|->Result<([u32;5],usize)>{let t=self.e.g.tensors.get(s).context("graph missing expert")?;ensure!(t.dims==[c as u64,r as u64,E as u64],"graph expert dimensions");let(n,b)=layout(t.kind)?;ensure!(c%n==0,"graph expert stride");let stride=c/n*b;let len=stride*r*E;ensure!(len<=t.span,"graph expert span");Ok(([c as u32,r as u32,stride as u32,t.kind,shared as u32],len))};let up=name("ffn_gate_up_exps.weight");let dn=name("ffn_down_exps.weight");let(up_p,up_n)=shape(&up,D,2*F,true)?;let(dn_p,dn_n)=shape(&dn,F,D,false)?;let(upb,uo)=self.weight(&up,up_n)?;let(dnb,doff)=self.weight(&dn,dn_n)?;let signed=self.signed_gate.as_ref().filter(|_| self.e.ap_pair && matches!(up_p[3],16|17|18|22));let packed_gate = self.packed.as_ref().and_then(|k| k.gates.get(&up_p[3])).filter(|_| self.e.ap_pair).cloned();
        let wide_down = self.wide.as_ref()
            .filter(|_| dn_p[3] == 40 && doff % 4 == 0 && dn_p[2] % 4 == 0 && D % 2 == 0 && F % 64 == 0)
            .map(|k| k.nv_down.clone());
        let packed_down = self.packed.as_ref().filter(|_| dn_p[3] == 40).map(|k| k.nv_down.clone());
        let gate_pair = self.e.ap_pair && matches!(up_p[3],16|17|18|22)
            && (packed_gate.is_some() || signed.is_none());
        let nvfp4 = dn_p[3] == 40;
        let up_p=self.u(&up_p);let dn_p=self.u(&dn_p);let h=self.tmp(K*F);let grid=self.e.grid.clone();let (p,gate_grid)=if let Some(p)=packed_gate {(p,grid.clone())}else if let Some((p,table))=signed{(p.clone(),table.clone())}else{(if self.e.ap_pair{self.e.ap_gate.clone()}else{self.e.gate_situ.clone()},grid.clone())};let groups=if self.e.ap_pair{self.e.ap_groups}else{4};self.op(&p,&[(&upb,uo),(&x,0),(&h,0),(&up_p,0),(&gate_grid,0),(&ids,0),(&us,0)],&[&h],MTLSize::new((F as u64).div_ceil(groups),K as u64,1),groups*32,true,false);
        self.last_op().stage=GxStage::Gate;
        if gate_pair { self.last_op().pair=Some(GxPairOp::Gate); }
        let out=self.tmp(D);
        if self.e.ap_fused{let (p,rows_per_group)=if let Some(p)=wide_down{(p,2)}
            else{(packed_down.unwrap_or_else(||self.e.ap_down.clone()),1)};self.op(&p,&[(&dnb,doff),(&h,0),(&out,0),(&dn_p,0),(&grid,0),(&ids,0),(&ds,0),(&rw,0)],&[&out],MTLSize::new((D / rows_per_group) as u64,1,1),256,true,false);
            self.last_op().stage=GxStage::Down;
            if rows_per_group == 2 { self.last_op().pair=Some(GxPairOp::WideDown); }
        }else{let p=self.e.ap_down_separate.clone();let dy=self.tmp(K*D);self.op(&p,&[(&dnb,doff),(&h,0),(&dy,0),(&dn_p,0),(&grid,0),(&ids,0)],&[&dy],MTLSize::new(D.div_ceil(4)as u64,K as u64,1),128,true,false);
            self.last_op().stage=GxStage::Down;
            if nvfp4 { self.last_op().pair=Some(GxPairOp::SeparateDown); }
            let p=self.e.mix.clone();self.op(&p,&[(&dy,0),(&ds,0),(&rw,0),(&out,0)],&[&out],MTLSize::new(D as u64,1,1),32,false,false);}Ok(out)
    }
}
impl GxGraph {
    fn new(e:&Engine, paired:bool)->Result<Self>{ensure!(e.ctx<=65536&&e.core_passes==3,"graph requires full depth and context <=65536");ensure!(!e.cpu_attention&&!e.cpu_routing&&!e.copy_only&&!e.serial_projections&&e.repack_layers==0,"graph incompatible with CPU/copy/repack debugging modes");let ring_slots=if paired{4}else{3};let flags: Vec<_> = env::args().collect();let fuse_controller = graph_flag(&flags,"--apex-graph-controller-fusion");
        let controller_define = if fuse_controller { "#define GX_FUSE_CONTROLLER 1\n" } else { "" };
        let source=format!("#define GX_RING_SLOTS {ring_slots}u\n{controller_define}{}",include_str!("../kernels/nexus_graph.metal"));let lib=e.dev.new_library_with_source(&source,&CompileOptions::new()).map_err(|x|anyhow!("graph Metal compile: {x}"))?;let pos=buffer(&e.dev,&[0u32]);let input=scratch(&e.dev,D);let signed_gate=if env::args().any(|a|a=="--apex-graph-iq-table"){let pipe=pipeline(&e.dev,&e.decode_lib,"gx_signed_gate")?;ensure!(pipe.thread_execution_width()==32 && pipe.max_total_threads_per_threadgroup()>=e.ap_groups*32,"signed gate tile unsupported");Some((pipe,buffer(&e.dev,&signed_codebook(GRID))))}else{None};let packed=if graph_flag(&flags,"--apex-packed-quant"){
            Some(PackedKernels::new(e)?)
        } else {None};
        let wide = graph_flag(&flags,"--apex-wide-decode").then(|| WideKernels::new(e)).transpose()?;
        let norm_pair = fuse_controller.then(|| pipeline(&e.dev,&lib,"gx_norm_pair")).transpose()?;
        let mut b=GxBuild{e,packed,wide,norm_pair,window_tile:pipeline(&e.dev,&e.decode_lib,"gx_window_tile")?,signed_gate,ring_slots,history:Vec::new(),ops:Vec::new(),pos:pos.clone(),attn:Vec::new(),norm:pipeline(&e.dev,&lib,"gx_norm")?,depth:pipeline(&e.dev,&lib,"gx_depth")?,control:pipeline(&e.dev,&lib,"gx_control")?,control64:pipeline(&e.dev,&lib,"gx_control_rank64")?,kv:pipeline(&e.dev,&lib,"gx_kv")?,post:pipeline(&e.dev,&lib,"gx_post")?};ensure!(b.depth.max_total_threads_per_threadgroup()>=256&&b.norm.thread_execution_width()==32,"graph SIMD requirements");let mut cur=input.clone();let mut blocks:Vec<Buffer>=Vec::new();let mut prelude=Vec::new();let mut pre_cur=input.clone();let mut bank=Vec::new();let mut bank_last=input.clone();
        let shared_prefix=env::args().any(|a|a=="--shared-prefix");
        ensure!(!shared_prefix || paired, "shared prefix requires --speculate 2");
        let mut draft=None;
        for visit in 0..48 {let l=inkling_gguf::physical_layer(visit).context("graph visit")?;let name=|s:&str|format!("blk.{l}.{s}");let core=(6..18).contains(&l);let pass=if core{(visit-6)/12}else{0};if core&&l==6{if pass==0{prelude=blocks.clone();pre_cur=cur.clone();}else{ensure!(blocks.len()>prelude.len(),"graph loop bank");bank=blocks[prelude.len()+1..].to_vec();bank_last=cur.clone();blocks=prelude.clone();cur=pre_cur.clone();}}
            let mut msg=Vec::new();if core&&pass>0{let row=2*(l-6)*D;for (queries,start) in [(&e.loop_queries,row),(&e.loop_kvqueries,row),(&e.loop_kvqueries,row+D),(&e.loop_queries,row+D)]{let q=buffer(&e.dev,&queries[start..start+D]);msg.push(b.depth_mix(&bank,&bank_last,&q)?);}}
            let swa=e.g.tensors.contains_key(&name("attn_norm.weight"));let shared=swa&&msg.is_empty();let q=if l>0{Some(e.f(&name("attn_res_query.weight"))?)}else{None};let mut ins=Vec::new();
            let mut shared_residual=None;
            for j in 0..if shared{1}else{3}{
                let mut x=if let Some(x)=&shared_residual {
                    Buffer::clone(x)
                }else if let Some(q)=&q{
                    let row=if swa{0}else{j};
                    ensure!(q.len()==D*if swa{1}else{3},"graph residual query shape");
                    let q=buffer(&e.dev,&q[row*D..(row+1)*D]);
                    let mixed=b.depth_mix(&blocks,&cur,&q)?;
                    if swa {shared_residual=Some(mixed.clone());}
                    mixed
                }else{cur.clone()};
                if !msg.is_empty(){x=b.controller(l,["attn","k","v"][j],&x,&msg[j])?;}let w=b.f(&name(if swa{"attn_norm.weight"}else{["attn_q_inp_norm.weight","attn_k_inp_norm.weight","attn_v_inp_norm.weight"][j]}))?;ins.push(b.normalized(&x,Some(&w)));}if shared{ins.push(ins[0].clone());ins.push(ins[0].clone());}let inp:[Buffer;3]=ins.try_into().map_err(|_|anyhow!("graph input count"))?;
            let a=b.attention(l,swa,&inp)?;if l%6==0{blocks.push(b.normalized(&cur,None));}cur=b.post_conv(&name("attn_post_conv.weight"),&a,&cur,l%6!=0)?;let fq=b.f(&name("ffn_res_query.weight"))?;let mut x=b.depth_mix(&blocks,&cur,&fq)?;if !msg.is_empty(){x=b.controller(l,"mlp",&x,&msg[3])?;}let f=b.moe(l,&x)?;cur=b.post_conv(&name("ffn_post_conv.weight"),&f,&cur,true)?;
            if shared_prefix && visit==17 {
                let boundary=b.ops.len();
                let query=b.f("output_res_query.weight")?;
                let norm=b.f("output_norm.weight")?;
                let mix=b.depth_mix(&blocks,&cur,&query)?;
                let hidden=b.normalized(&mix,Some(&norm));
                let (out,_)=b.dense("output.weight",&hidden)?;
                draft=Some((boundary,b.ops.split_off(boundary),out));
            }
        }
        let mut ops=std::mem::take(&mut b.ops);let q=b.f("output_res_query.weight")?;let w=b.f("output_norm.weight")?;let x=b.depth_mix(&blocks,&cur,&q)?;let x=b.normalized(&x,Some(&w));let(output,n)=b.dense("output.weight",&x)?;ensure!(n==200058,"graph output head");if b.wide.is_some() && e.concurrent_projections {
            plan_barriers(&mut ops);
            plan_barriers(&mut b.ops);
        }
        let barriers = ops.iter().chain(&b.ops).filter(|op| op.barrier_after).count();
        eprintln!("NEXUS GRAPH compiled {} visit dispatches + {} head dispatches; {barriers} barrier stages; 1 command buffer/token",ops.len(),b.ops.len());if graph_flag(&flags,"--hypercache"){
            if let Some((split, draft_ops, draft_out)) = draft.as_mut() {
                let draft_len = draft_ops.len();
                ops.splice(*split..*split, std::mem::take(draft_ops));
                alias_graph(&mut ops,&mut b.ops,&b.history,&[&output,draft_out]);
                *draft_ops = ops.drain(*split..*split + draft_len).collect();
            } else {
                alias_graph(&mut ops,&mut b.ops,&b.history,&[&output]);
            }
        }let lane=GxLane{pos,input,output,attn:b.attn};let pair=if paired{Some(GxPair::new(e,&ops,&b.ops,&lane,&b.history,draft.as_ref().map(|d|d.0))?)}else{None};Ok(Self{draft,ops,head:b.ops,lane,pair,ctx:e.ctx,concurrent:e.concurrent_projections})
    }
    fn run(&self, e: &Engine, id: u32, pos: usize, head: bool) -> Result<()> {
        let _pool = AutoreleasePool::new();
        ensure!(pos < self.ctx, "graph context exhausted");
        let tiles = self.lane.prepare(e, id, pos)?;
        let cmd = e.q.new_command_buffer();
        let enc = if self.concurrent {
            cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent)
        } else {
            cmd.new_compute_command_encoder()
        };
        let mut bindings = GxBindings::default();
        bindings.encode_body(enc, &self.ops, tiles, self.concurrent);
        if head { bindings.encode_body(enc, &self.head, tiles, self.concurrent); }
        enc.end_encoding();
        e.complete(cmd, "full GPU graph")
    }
}

include!("inkling_verify.inc.rs");

include!("graph_memory.inc.rs");

include!("graph_profile.inc.rs");
