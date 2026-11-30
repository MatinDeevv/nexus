fn signed_codebook(magnitudes: &[u8]) -> Vec<i8> {
    let mut table = Vec::with_capacity(magnitudes.len()*16);
    for block in magnitudes.chunks_exact(4) {
        for signs in 0..16 {
            for (i,&magnitude) in block.iter().enumerate() {
                let value = i8::try_from(magnitude).expect("Inkling IQ grid fits signed bytes");
                table.push(if signs & (1<<i) == 0 { value } else { -value });
            }
        }
    }
    table
}

#[cfg(test)]
#[test]
fn signed_iq_grid_matches_every_magnitude_and_sign() {
    let table=signed_codebook(GRID);
    for (i,&value) in GRID.iter().enumerate() {
        for mask in 0..16 {
            let actual=table[(i/4*16+mask)*4+i%4] as f32;
            assert_eq!(actual,signed(value as f32,mask as u32,i%4));
        }
    }
}

struct GxLane {
    pos: Buffer,
    input: Buffer,
    output: Buffer,
    attn: Vec<(Buffer, u32, u32, u32, bool)>,
}

impl GxLane {
    fn prepare(&self, e: &Engine, id: u32, pos: usize) -> Result<u64> {
        write_shared(&self.input, &e.start_token(id)?.cur, 0);
        write_shared(&self.pos, &[pos as u32], 0);
        let n = pos as u32 + 1;
        let tiles = n.div_ceil(32);
        for (p, h, k, extent, window) in &self.attn {
            let live_tiles = if *window {tiles.min(32)} else {tiles};
            write_shared(p, &[n, *h, *k, *extent, live_tiles], 0);
        }
        Ok(tiles as u64)
    }

    fn scores(&self) -> Result<Vec<f32>> {
        let mut v = read_f32(&self.output, 200058);
        for value in &mut v {
            ensure!(value.is_finite(), "graph nonfinite logits");
            *value = softcap(*value);
        }
        Ok(v)
    }

    fn greedy(&self) -> Result<(u32, f32)> {
        // All command buffers using this lane have completed before selection.
        let raw = unsafe { std::slice::from_raw_parts(self.output.contents().cast::<f32>(), 200058) };
        greedy_raw(raw)
    }

    fn select(&self, history: &[u32], temp: f32, min_p: f32, penalty: f32, seed: &mut u64) -> Result<(u32, f32)> {
        if temp == 0. && penalty == 1. { return self.greedy(); }
        let scores = self.scores()?;
        let id = sample(&scores, history, temp, min_p, penalty, seed)?;
        Ok((id as u32,scores[id]))
    }

}

#[derive(Default)]
struct GxBindings {
    pipe: usize,
    buffers: [Option<(usize, u64)>; 16],
}

impl GxBindings {
    fn encode(&mut self, enc: &ComputeCommandEncoderRef, op: &GxOp, tiles: u64) {
        self.dispatch(enc, op, tiles);
        for b in &op.writes { enc.memory_barrier_with_resources(&[b]); }
    }

    fn encode_body(&mut self, enc: &ComputeCommandEncoderRef, ops: &[GxOp], tiles: u64, concurrent: bool) {
        if !concurrent {
            for op in ops { self.encode(enc, op, tiles); }
            return;
        }
        for op in ops {
            self.dispatch(enc, op, tiles);
            if op.barrier_after {
                // MTLBarrierScopeBuffers. Covers reads as well as writes for reused scratch.
                let _: () = unsafe { msg_send![enc, memoryBarrierWithScope: 1u64] };
            }
        }
    }

    fn dispatch(&mut self, enc: &ComputeCommandEncoderRef, op: &GxOp, tiles: u64) {
        let key = op.p.as_ptr() as usize;
        if self.pipe != key {
            enc.set_compute_pipeline_state(&op.p);
            self.pipe = key;
        }
        for (i, (b, offset)) in op.args.iter().enumerate() {
            let key = Some((b.as_ptr() as usize, *offset));
            if self.buffers[i] != key {
                enc.set_buffer(i as u64, Some(b), *offset);
                self.buffers[i] = key;
            }
        }
        let grid = if op.tiles { MTLSize::new(op.grid.width, tiles.min(op.grid.height), 1) } else { op.grid };
        let threads = MTLSize::new(op.threads, 1, 1);
        if op.groups { enc.dispatch_thread_groups(grid, threads); } else { enc.dispatch_threads(grid, threads); }
    }
}

#[derive(Clone, Copy)]
enum GxPairOp {
    Dense { kind: u32, rows: usize, wide: bool },
    Gate,
    SeparateDown,
    WideDown,
}

struct GxPair { second_prefix:Vec<GxOp>, suffix_start:usize,
    lane: GxLane,
    ops: Vec<(GxOp, usize)>,
}

impl GxPair {
    fn new(e: &Engine, body: &[GxOp], head: &[GxOp], first: &GxLane, history: &[Buffer], split:Option<usize>) -> Result<Self> {
        use std::collections::HashSet;
        let shared: HashSet<_> = history.iter().map(|b| b.as_ptr()).collect();
        let mut copies = HashMap::new();
        for b in body.iter().chain(head).flat_map(|op| op.writes.iter())
            .chain([&first.input, &first.pos]).chain(first.attn.iter().map(|a| &a.0))
        {
            if !shared.contains(&b.as_ptr()) {
                copies.entry(b.as_ptr()).or_insert_with(|| e.dev.new_buffer(b.length(), MTLResourceOptions::StorageModeShared));
            }
        }
        let copy = |b: &Buffer| copies.get(&b.as_ptr()).unwrap_or(b).clone();
        let lane = GxLane {
            input: copy(&first.input), output: copy(&first.output), pos: copy(&first.pos),
            attn: first.attn.iter().map(|(b,h,k,n,w)| (copy(b),*h,*k,*n,*w)).collect(),
        };
        let dense = pipeline(&e.dev, &e.decode_lib, "gx_dense_two")?;
        let gate = pipeline(&e.dev, &e.decode_lib, "gx_gate_two")?;
        let down = pipeline(&e.dev, &e.decode_lib, "gx_down_two")?;
        for (p, threads) in [(&dense,128),(&gate,e.ap_groups*32),(&down,128)] {
            ensure!(p.thread_execution_width()==32 && p.max_total_threads_per_threadgroup()>=threads,"unsupported verification tile");
        }
        let flag_args: Vec<_> = env::args().collect();
        let wide = graph_flag(&flag_args, "--apex-wide-decode");
        let wide_pipelines = wide.then(|| -> Result<_> {
            Ok((pipeline(&e.dev,&e.decode_lib,"wide_q8_two")?,
                pipeline(&e.dev,&e.decode_lib,"wide_q5_two")?,
                pipeline(&e.dev,&e.decode_lib,"wide_nv_down_two")?))
        }).transpose()?;
        if let Some((q8,q5,nv)) = &wide_pipelines {
            for (p, threads) in [(q8,128), (q5,128), (nv,256)] {
                ensure!(p.thread_execution_width()==32 && p.max_total_threads_per_threadgroup()>=threads,
                        "unsupported wide verification tile");
            }
        }
        let mut reused = 0;
        let mut ops = Vec::new();
        let mut second_prefix=Vec::new();
        let mut suffix_start=0;
        for (index,op) in body.iter().chain(head).enumerate() {
            if split==Some(index){suffix_start=ops.len();}
            if split.is_some_and(|n|index<n) {
                let mut next=op.clone();
                next.args=op.args.iter().map(|(b,o)|(copy(b),*o)).collect();
                next.writes=op.writes.iter().map(&copy).collect();
                second_prefix.push(next);
            }
            let paired: Option<(&ComputePipelineState, &[usize], u64, u64, u64)> = match op.pair {
                Some(GxPairOp::Dense { kind, rows, wide }) => {
                    let (pipe, rows_per_group) = match (kind, wide, &wide_pipelines) {
                        (8, true, Some((q8, _, _))) => (q8, 16),
                        (13, true, Some((_, q5, _))) => (q5, 8),
                        _ => (&dense, 4),
                    };
                    Some((pipe,&[1,2],(rows as u64).div_ceil(rows_per_group),1,128))
                }
                Some(GxPairOp::Gate) => Some((&gate,&[1,2,5,6],op.grid.width,16,op.threads)),
                Some(GxPairOp::SeparateDown) => Some((&down,&[1,2,5],op.grid.width,16,128)),
                Some(GxPairOp::WideDown) => wide_pipelines.as_ref().map(|(_,_,nv)| {
                    (nv,&[1usize,2,5,6,7][..],op.grid.width,1,256)
                }),
                None => None,
            };
            if let Some((pipeline, extra, width, height, threads)) = paired {
                let mut both = op.clone();
                both.p = pipeline.clone();
                both.grid = MTLSize::new(width, height, 1);
                both.threads = threads;
                for &i in extra { both.args.push((copy(&op.args[i].0),op.args[i].1)); }
                both.writes.extend(op.writes.iter().map(&copy));
                reused += 1;
                ops.push((both,0));
            } else {
                ops.push((op.clone(),0));
                let mut next = op.clone();
                next.args = op.args.iter().map(|(b,o)| (copy(b),*o)).collect();
                next.writes = op.writes.iter().map(&copy).collect();
                ops.push((next,1));
            }
        }
        eprintln!("GRAPH paired {} dispatches; {reused} shared weight operations", ops.len());
        Ok(Self { lane, ops,second_prefix,suffix_start })
    }

    fn shared_step(&self, graph:&GxGraph,e:&Engine,id:u32,pos:usize)->Result<u32>{
        let _pool=AutoreleasePool::new();
        let (split,head,out)=graph.draft.as_ref().context("missing prefix plan")?;
        ensure!(pos+1<graph.ctx,"verification exceeds context");
        let first=graph.lane.prepare(e,id,pos)?;
        let start=Instant::now();
        let cmd=e.q.new_command_buffer();
        let enc=cmd.new_compute_command_encoder();
        let mut bindings=GxBindings::default();
        for op in graph.ops[..*split].iter().chain(head){bindings.encode(enc,op,first);}
        enc.end_encoding();
        e.complete(cmd,"shared prefix and draft head")?;
        let logits = unsafe { std::slice::from_raw_parts(out.contents().cast::<f32>(), 200058) };
        let guess = greedy_raw(logits)?.0;
        let draft_time=start.elapsed();
        let start=Instant::now();
        let second=self.lane.prepare(e,guess,pos+1)?;
        let cmd=e.q.new_command_buffer();
        let enc=cmd.new_compute_command_encoder();
        let mut bindings=GxBindings::default();
        for op in &self.second_prefix {bindings.encode(enc,op,second);}
        for (op,lane) in &self.ops[self.suffix_start..]{bindings.encode(enc,op,[first,second][*lane]);}
        enc.end_encoding();
        e.complete(cmd,"shared suffix verification")?;
        if e.trace_gpu_time {eprintln!("SHARED draft_us={} verify_us={} dispatches={}",draft_time.as_micros(),start.elapsed().as_micros(),split+head.len()+self.second_prefix.len()+self.ops.len()-self.suffix_start);}
        Ok(guess)
    }

    fn run(&self, graph: &GxGraph, e: &Engine, ids: [u32;2], pos: usize) -> Result<()> {
        let _pool = AutoreleasePool::new();
        ensure!(pos+1 < graph.ctx,"verification exceeds context");
        let tiles = [graph.lane.prepare(e, ids[0], pos)?, self.lane.prepare(e, ids[1], pos+1)?];
        let cmd = e.q.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        let mut bindings = GxBindings::default();
        for (op, lane) in &self.ops { bindings.encode(enc, op, tiles[*lane]); }
        enc.end_encoding();
        e.complete(cmd,"full GPU graph")
    }
}

fn validate_pair(graph: &GxGraph, e: &Engine, prompt: &[u32]) -> Result<()> {
    let pair = graph.pair.as_ref().context("pair check needs --speculate 2")?;
    let count = 36;
    ensure!(prompt.len() + count <= graph.ctx, "pair check needs 36 free context positions");
    let prefill = || -> Result<()> {
        for (i,&id) in prompt.iter().enumerate() { graph.run(e,id,i,i+1==prompt.len())?; }
        Ok(())
    };
    prefill()?;
    let mut history = Vec::with_capacity(count);
    for j in 0..count {
        let id = graph.lane.greedy()?.0;
        graph.run(e,id,prompt.len()+j,true)?;
        history.push((id,graph.lane.scores()?));
    }
    prefill()?;
    let mut j = 0;
    let mut rejected = 0;
    let mut accepted = 0;
    let mut max_error = 0.0_f64;
    let check = |lane: &GxLane, reference: &[f32]| -> Result<f64> {
        let actual = lane.scores()?;
        let (abs,err) = compare(&actual,reference)?;
        ensure!(abs < 0.01 && greedy_index(&actual)? == greedy_index(reference)?, "paired verification differs, max error {abs}");
        Ok(err)
    };
    while j+1 < count {
        let first = history[j].0;
        let next = history[j+1].0;
        let reject = (accepted+rejected)%2 == 0;
        let guess = if reject { prompt.iter().copied().find(|id| *id != next).context("pair check needs a distinct prompt token")? } else { next };
        pair.run(graph,e,[first,guess],prompt.len()+j)?;
        max_error = max_error.max(check(&graph.lane,&history[j].1)?);
        j+=1;
        if reject { rejected+=1; } else {
            max_error = max_error.max(check(&pair.lane,&history[j].1)?);
            accepted+=1;
            j+=1;
        }
    }
    if j < count { graph.run(e,history[j].0,prompt.len()+j,true)?;max_error=max_error.max(check(&graph.lane,&history[j].1)?); }
    eprintln!("PASS paired full-vocabulary replay positions={count} accepted={accepted} rejected={rejected} max_rel={max_error:.3e}");
    if graph.draft.is_some() {
        prefill()?;
        let (mut offset, mut hits, mut error) = (0, 0, 0.0_f64);
        while offset + 1 < count {
            let guess = pair.shared_step(graph, e, history[offset].0, prompt.len() + offset)?;
            error = error.max(check(&graph.lane, &history[offset].1)?);
            offset += 1;
            if guess == history[offset].0 {
                error = error.max(check(&pair.lane, &history[offset].1)?);
                offset += 1;
                hits += 1;
            }
        }
        if offset < count {
            graph.run(e, history[offset].0, prompt.len() + offset, true)?;
            error = error.max(check(&graph.lane, &history[offset].1)?);
        }
        eprintln!("PASS shared-prefix full-vocabulary replay positions={count} accepted={hits} max_rel={error:.3e}");
    }
    Ok(())
}

fn check_oracle_logits(actual: &[f32], expected: &[f32]) -> Result<()> {
    let (max, _) = compare(actual, expected)?;
    ensure!(max < 0.01 && greedy_index(actual)? == greedy_index(expected)?,
            "perfect-draft logit mismatch, max error {max}");
    Ok(())
}

fn report_perfect_draft(backend: &str, width: usize, rows: usize, elapsed: f64) {
    eprintln!("PERFECT DRAFT backend={backend} width={width} rows={rows} wall_ms={:.3} verified_rows/s={:.3}",
              elapsed * 1000.0, rows as f64 / elapsed);
}

fn bench_perfect_draft_graph(graph: &GxGraph, e: &Engine, prompt: &[u32], n: usize) -> Result<()> {
    ensure!((2..=128).contains(&n), "paired oracle needs 2..=128 rows to bound logit memory");
    let pair = graph.pair.as_ref().context("missing paired graph")?;
    let prefill = || -> Result<()> {
        for (i, &id) in prompt.iter().enumerate() { graph.run(e, id, i, i + 1 == prompt.len())?; }
        Ok(())
    };
    prefill()?;
    let mut oracle = Vec::with_capacity(n);
    let mut serial_elapsed = 0.0;
    for pos in prompt.len()..prompt.len() + n {
        let id = graph.lane.greedy()?.0;
        if id == 200006 { break; }
        let start = Instant::now();
        graph.run(e, id, pos, true)?;
        serial_elapsed += start.elapsed().as_secs_f64();
        oracle.push((id, graph.lane.scores()?));
    }
    ensure!(oracle.len() >= 2, "oracle prompt stopped before 2 verification rows");
    report_perfect_draft("graph", 1, oracle.len(), serial_elapsed);
    prefill()?;
    let mut elapsed = 0.0;
    for (i, rows) in oracle.chunks_exact(2).enumerate() {
        let start = Instant::now();
        pair.run(graph, e, [rows[0].0, rows[1].0], prompt.len() + i * 2)?;
        elapsed += start.elapsed().as_secs_f64();
        check_oracle_logits(&graph.lane.scores()?, &rows[0].1)?;
        check_oracle_logits(&pair.lane.scores()?, &rows[1].1)?;
    }
    report_perfect_draft("graph", 2, oracle.len() / 2 * 2, elapsed);
    Ok(())
}

fn bench_perfect_draft_serial_engine(e: &mut Engine, prompt: &[u32], n: usize) -> Result<()> {
    ensure!(e.core_passes == 3, "perfect-draft benchmark requires all three recurrent passes");
    ensure!((8..=128).contains(&n), "batched oracle needs 8..=128 rows to bound logit memory");
    let mut scores = None;
    for (i, &id) in prompt.iter().enumerate() { scores = e.forward(id, i + 1 == prompt.len(), false)?; }
    let mut next = greedy_index(&scores.context("missing prompt logits")?)?;
    let checkpoint = e.checkpoint();
    let mut oracle = Vec::with_capacity(n);
    let mut serial_elapsed = 0.0;
    for _ in 0..n {
        let id = next;
        if id == 200006 { break; }
        let start = Instant::now();
        let scores = e.forward(id, true, false)?.context("missing serial logits")?;
        serial_elapsed += start.elapsed().as_secs_f64();
        next = greedy_index(&scores)?;
        oracle.push((id, scores));
    }
    ensure!(oracle.len() >= 8, "oracle prompt stopped before 8 verification rows");
    let backend = if e.grouped_moe { "layer-major-grouped" } else { "layer-major" };
    report_perfect_draft(backend, 1, oracle.len(), serial_elapsed);
    e.rollback(checkpoint);
    for width in 2..=8 {
        let checkpoint = e.checkpoint();
        let mut elapsed = 0.0;
        for rows in oracle.chunks_exact(width) {
            let tokens: Vec<_> = rows.iter().map(|row| row.0).collect();
            let start = Instant::now();
            let batch = e.forward_many(&tokens, true, true, false)?;
            elapsed += start.elapsed().as_secs_f64();
            for (actual, (_, expected)) in batch.iter().zip(rows) {
                check_oracle_logits(actual.as_deref().context("missing batched logits")?, expected)
                    .with_context(|| format!("width {width} at position {}", e.pos))?;
            }
        }
        report_perfect_draft(backend, width, oracle.len() / width * width, elapsed);
        e.rollback(checkpoint);
    }
    Ok(())
}

#[derive(Default)]
struct DraftCost {
    samples: usize,
    hit_rate: f64,
    time: f64,
    cooldown: usize,
}

#[derive(Default)]
struct PairStats {
    singles: usize,
    pairs: usize,
    hits: usize,
    single_time: f64,
    drafts: [DraftCost; 2],
}

fn observe_latency(average: f64, sample: f64, count: usize) -> f64 {
    if count == 0 { sample } else { 0.75 * average + 0.25 * sample }
}

impl PairStats {
    fn allow(&mut self, lookup: bool) -> bool {
        let draft = &mut self.drafts[usize::from(lookup)];
        if draft.cooldown > 0 { draft.cooldown -= 1; return false; }
        if self.singles < 2 { return false; }
        if draft.samples >= 2 && draft.time - self.single_time > draft.hit_rate * self.single_time {
            draft.cooldown = 8;
        }
        true
    }

    fn single(&mut self, elapsed: f64) {
        self.single_time = observe_latency(self.single_time, elapsed, self.singles);
        self.singles += 1;
    }

    fn pair(&mut self, lookup: bool, hit: bool, elapsed: f64) {
        let draft = &mut self.drafts[usize::from(lookup)];
        draft.time = observe_latency(draft.time, elapsed, draft.samples);
        draft.hit_rate = observe_latency(draft.hit_rate, if hit { 1.0 } else { 0.0 }, draft.samples);
        draft.samples += 1;
        self.pairs += 1;
        self.hits += usize::from(hit);
    }
}

fn gx_main(e: &mut Engine, ids: &[u32], tok: Option<&tokenizers::Tokenizer>, args: &[String], n: usize) -> Result<()> {
    let get = |k: &str| args.iter().position(|x|x==k).and_then(|i|args.get(i+1)).map(String::as_str);
    let temp = get("--temp").unwrap_or("0").parse::<f32>()?;
    let min_p = get("--min-p").unwrap_or("0.05").parse::<f32>()?;
    let penalty = get("--repeat-penalty").unwrap_or("1").parse::<f32>()?;
    let mut seed = get("--seed").unwrap_or("42").parse::<u64>()?.max(1);
    ensure!(temp.is_finite() && temp >= 0. && (0. ..=1.).contains(&min_p) && penalty.is_finite() && penalty >= 1., "invalid sampler arguments");
    let spec = get("--speculate").unwrap_or("0").parse::<usize>()?;
    ensure!(matches!(spec, 0|2), "graph speculation supports a two-token verification batch");
    let limit = e.ctx;
    let perfect = args.iter().any(|a| a == "--bench-perfect-draft");
    let grow = !perfect && spec == 0 && limit > 1024;
    if grow { e.ctx = (ids.len()+1).max(512).next_power_of_two().min(limit); }
    let mut graph = GxGraph::new(e, perfect || spec == 2)?;
    if perfect { return bench_perfect_draft_graph(&graph, e, ids, n); }
    if args.iter().any(|a|a=="--check-graph-pair") { return validate_pair(&graph,e,ids); }
    let mut output = TokenOutput::new(tok,args.iter().any(|x|x=="--stream"))?;
    let start = Instant::now();
    for (i, &id) in ids.iter().enumerate() { graph.run(e,id,i,i+1==ids.len())?; }
    eprintln!("prefill elapsed {:.3}s",start.elapsed().as_secs_f64());
    if args.iter().any(|a| a == "--apex-profile-stages") {
        return graph.profile_stages(e, graph.lane.greedy()?.0, ids.len());
    }
    if let Some(path) = get("--logits") { serde_json::to_writer(std::fs::File::create(path)?, &graph.lane.scores()?)?; }
    e.gpu_seconds.set([0.;5]);
    e.gpu_submissions.set([0;5]);
    let mut generated = Vec::with_capacity(n);
    let mut history = if spec == 2 { ids.to_vec() } else { Vec::new() };
    let mut stats = PairStats::default();
    let mut lane = &graph.lane;
    let mut correction = None;
    let start = Instant::now();
    while generated.len() < n {
        let (id,score) = match correction.take() {
            Some(selected) => selected,
            None => lane.select(&generated,temp,min_p,penalty,&mut seed)?,
        };
        output.emit(&mut generated,id,score)?;
        if generated.len()==n || id==200006 { break; }
        let pos = ids.len()+generated.len()-1;
        if grow && pos >= graph.ctx {
            drop(graph);
            e.ctx = (e.ctx*2).min(limit);
            graph = GxGraph::new(e,false)?;
            for (i,&prior) in ids.iter().chain(&generated[..generated.len()-1]).enumerate() {
                graph.run(e,prior,i,false)?;
            }
        }
        if let Some(pair) = &graph.pair {
            history.push(id);
            if generated.len()+1 < n {
                let timed=Instant::now();
                let lookup=lookup_proposal(&history,1).first().copied();
                let proposal=if (lookup.is_some() || graph.draft.is_some()) && stats.allow(lookup.is_some()) {
                    if let Some(guess)=lookup {
                        pair.run(&graph,e,[id,guess],pos)?;
                        Some(guess)
                    } else {
                        Some(pair.shared_step(&graph,e,id,pos)?)
                    }
                } else { None };
                if let Some(guess)=proposal {
                    let (actual,score) = graph.lane.select(&generated,temp,min_p,penalty,&mut seed)?;
                    stats.pair(lookup.is_some(), actual == guess, timed.elapsed().as_secs_f64());
                    if actual == guess {
                        output.emit(&mut generated,actual,score)?;
                        if actual == 200006 { break; }
                        history.push(actual);
                        lane = &pair.lane;
                    } else {
                        // The next write replaces the rejected KV row and ring slot.
                        // Four slots keep all three preceding convolution inputs intact.
                        correction = Some((actual,score));
                        lane = &graph.lane;
                    }
                    continue;
                }
            }
        }
        let timed = Instant::now();
        graph.run(e,id,pos,true)?;
        stats.single(timed.elapsed().as_secs_f64());
        lane = &graph.lane;
    }
    output.finish(&generated)?;
    let elapsed = start.elapsed().as_secs_f64();
    if graph.pair.is_some() { eprintln!("GRAPH verification pairs={} accepted_second={} singles={}",stats.pairs,stats.hits,stats.singles); }
    eprintln!("generated {} token IDs; decode loop {:.6}s (first token comes from prefill)",generated.len(),elapsed);
    if generated.len()>1 { eprintln!("APEX generation {:.3} t/s",(generated.len()-1)as f64/elapsed); }
    if e.trace_gpu_time { eprintln!("GRAPH GPU decode ms={:.2} submissions={}",e.gpu_seconds.get()[4]*1000.,e.gpu_submissions.get()[4]); }
    Ok(())
}

#[test]
fn speculative_scheduler_samples_serial_and_backs_off() {
    let mut stats = PairStats::default();
    assert!(!stats.allow(false));
    stats.single(0.06);
    stats.single(0.06);
    assert!(stats.allow(false));
    stats.pair(false, false, 0.12);
    stats.pair(false, false, 0.12);
    assert!(stats.allow(false));
    assert!(stats.allow(true));
    for _ in 0..8 { assert!(!stats.allow(false)); }
    assert!(stats.allow(false));
    for _ in 0..8 { stats.pair(false, true, 0.08); }
    for _ in 0..8 { assert!(!stats.allow(false)); }
    assert!(stats.allow(false));
    assert_eq!(stats.drafts[0].cooldown, 0);
    assert_eq!(stats.hits, 8);
}
