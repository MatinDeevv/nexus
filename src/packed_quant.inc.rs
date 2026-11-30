use std::collections::BTreeMap;

struct WideKernels {
    q8: ComputePipelineState,
    q5: ComputePipelineState,
    nv_down: ComputePipelineState,
}

impl WideKernels {
    fn new(e: &Engine) -> Result<Self> {
        let load = |name, threads| -> Result<_> {
            let p = pipeline(&e.dev, &e.decode_lib, name)?;
            ensure!(p.thread_execution_width() == 32 && p.max_total_threads_per_threadgroup() >= threads,
                    "{name} does not support {threads} threads");
            Ok(p)
        };
        Ok(Self { q8: load("wide_q8", 128)?, q5: load("wide_q5", 128)?,
                  nv_down: load("wide_nv_down", 256)? })
    }

    fn dense(&self, kind: u32, offset: u64, stride: usize) -> Option<(&ComputePipelineState, u64)> {
        match kind {
            8 if offset % 2 == 0 && stride % 2 == 0 => Some((&self.q8, 16)),
            13 if offset % 16 == 0 && stride % 16 == 0 => Some((&self.q5, 8)),
            _ => None,
        }
    }
}

struct PackedKernels {
    gates: BTreeMap<u32, ComputePipelineState>,
    dense: BTreeMap<u32, ComputePipelineState>,
    nv_down: ComputePipelineState,
}

impl PackedKernels {
    fn new(e: &Engine) -> Result<Self> {
        let load = |name: &str, threads| {
            let p = pipeline(&e.dev, &e.decode_lib, name)?;
            ensure!(p.thread_execution_width() == 32 && p.max_total_threads_per_threadgroup() >= threads,
                    "{name} does not support {threads} threads");
            Ok(p)
        };
        let gates = [(16, "gall_gate_iq2_xxs"), (17, "gall_gate_iq2_xs"),
                     (18, "gall_gate_iq3_xxs"), (22, "gall_gate_iq2_s")]
            .into_iter().map(|(k, name)| Ok((k, load(name, e.ap_groups * 32)?)))
            .collect::<Result<_>>()?;
        let dense = [(12, "gall_q4_k"), (13, "gall_q5_k"), (14, "gall_q6_k")]
            .into_iter().map(|(k, name)| Ok((k, load(name, 128)?))).collect::<Result<_>>()?;
        Ok(Self { gates, dense, nv_down: load("gall_nv_down", 256)? })
    }
}

fn benchmark_packed_kernel(
    e: &Engine, label: &str, output: &Buffer, len: usize,
    encode: impl Fn(&CommandBufferRef, bool),
) -> Result<()> {
    use std::time::Duration;
    let mut gpu_times = [Vec::new(), Vec::new()];
    let mut reference = Vec::new();
    let mut candidate = Vec::new();
    for round in 0..6 {
        for test in [round % 2 != 0, round % 2 == 0] {
            let _pool = AutoreleasePool::new();
            let cmd = e.q.new_command_buffer();
            encode(cmd, test);
            e.complete(cmd, label)?;
            if round == 0 {
                if test { candidate = read_f32(output, len); }
                else { reference = read_f32(output, len); }
            } else {
                let start: f64 = unsafe { msg_send![cmd, GPUStartTime] };
                let end: f64 = unsafe { msg_send![cmd, GPUEndTime] };
                ensure!(start > 0.0 && end > start, "{label} GPU timestamp unavailable");
                gpu_times[usize::from(test)].push(Duration::from_secs_f64(end - start));
            }
        }
    }
    let (max, relative) = compare(&candidate, &reference).with_context(|| label.to_owned())?;
    for samples in &mut gpu_times { samples.sort_unstable(); }
    let reference_us = gpu_times[0][2].as_secs_f64() * 1e6;
    let candidate_us = gpu_times[1][2].as_secs_f64() * 1e6;
    println!("PACKED {label} baseline_us={reference_us:.1} candidate_us={candidate_us:.1} max_abs={max:.3e} rel_l2={relative:.3e} faster={}", candidate_us < reference_us);
    Ok(())
}

fn check_packed_kernels(e: &Engine, use_wide: bool) -> Result<()> {
    let k = PackedKernels::new(e)?;
    let wide = use_wide.then(|| WideKernels::new(e)).transpose()?;
    let input = |n| (0..n).map(|i| ((i * 17 % 101) as f32 - 50.0) / 50.0).collect::<Vec<_>>();
    let ids = [0u32, 3, 13, 27, 54, 72, 101, 127];
    let ids_gpu = buffer(&e.dev, &ids);
    let gate_input = buffer(&e.dev, &input(D));
    let gate_out = scratch(&e.dev, K * F);
    let down_input = buffer(&e.dev, &input(K * F));
    let down_out = scratch(&e.dev, D);
    let route_gpu = buffer(&e.dev, &[1.25f32, 0.75, 1.125, 0.875, 1.5, 0.5, 1.0, 1.0]);

    for (suffix, cols, rows) in [("ffn_gate_up_exps", D, 2 * F), ("ffn_down_exps", F, D)] {
        let mut tested = std::collections::HashSet::new();
        for layer in 0..24 {
            let name = format!("blk.{layer}.{suffix}.weight");
            let t = e.g.tensors.get(&name).with_context(|| format!("missing {name}"))?;
            let down = suffix == "ffn_down_exps";
            if use_wide && !down { continue; }
            let Some(candidate) = (if down { (t.kind == 40).then_some(wide.as_ref().map_or(&k.nv_down, |w| &w.nv_down)) }
                                   else { k.gates.get(&t.kind) }) else { continue; };
            if !tested.insert(t.kind) { continue; }
            let (unit, bytes) = layout(t.kind)?;
            ensure!(t.dims == [cols as u64, rows as u64, E as u64] && cols % unit == 0,
                    "unexpected {name} dimensions");
            let stride = cols / unit * bytes;
            let len = stride * rows * E;
            let view = map_weight(&e.dev, e.g, t.offset, len).with_context(|| format!("cannot map {name}"))?;
            let params = buffer(&e.dev, &[cols as u32, rows as u32, stride as u32, t.kind, (!down) as u32]);
            let all_scales = scales(e.g, &format!("blk.{layer}.{suffix}.scale"))?;
            let selected = ids.map(|id| all_scales[id as usize]);
            let scales_gpu = buffer(&e.dev, &selected);
            let label = format!("{name} kind={} cols={cols} rows={rows} active={K}", t.kind);
            if down {
                ensure!(!use_wide || (view.offset % 4 == 0 && stride % 4 == 0 && rows % 2 == 0),
                        "wide NVFP4 shape or alignment");
                benchmark_packed_kernel(e, &label, &down_out, D, |cmd, test| {
                    let p = if test { candidate } else { &e.ap_down };
                    encode_apex(cmd, p, &[(&view.buffer,view.offset),(&down_input,0),(&down_out,0),
                        (&params,0),(&e.grid,0),(&ids_gpu,0),(&scales_gpu,0),(&route_gpu,0)],
                        MTLSize::new((if use_wide && test { D / 2 } else { D }) as u64,1,1),256);
                })?;
            } else {
                benchmark_packed_kernel(e, &label, &gate_out, K * F, |cmd, test| {
                    let p = if test { candidate } else { &e.ap_gate };
                    encode_apex(cmd, p, &[(&view.buffer,view.offset),(&gate_input,0),(&gate_out,0),
                        (&params,0),(&e.grid,0),(&ids_gpu,0),(&scales_gpu,0)],
                        MTLSize::new((F as u64).div_ceil(e.ap_groups),K as u64,1),e.ap_groups * 32);
                })?;
            }
        }
        let mut missing: Vec<_> = if suffix == "ffn_gate_up_exps" {
            k.gates.keys().copied().filter(|kind| !tested.contains(kind)).collect()
        } else { [40].into_iter().filter(|kind| !tested.contains(kind)).collect() };
        missing.sort_unstable();
        if !missing.is_empty() && (!use_wide || suffix == "ffn_down_exps") {
            println!("PACKED {suffix} absent_kinds={missing:?}");
        }
    }

    let kinds: Vec<_> = if use_wide { vec![8, 13] } else { k.dense.keys().copied().collect() };
    for kind in kinds {
        let preferred = e.g.tensors.get("output.weight")
            .filter(|t| t.kind == kind).map(|_| "output.weight");
        let preferred = preferred.or(Some("blk.0.attn_q.weight").filter(|&name| {
            e.g.tensors.get(name).is_some_and(|t| t.kind == kind)
        }));
        let name = preferred.or_else(|| e.g.tensors.iter()
            .find(|(_, t)| t.kind == kind && t.dims.len() == 2)
            .map(|(name, _)| name.as_str()));
        let Some(name) = name else { println!("PACKED dense absent_kind={kind}"); continue; };
        let (weights, cols, rows, stride, _) = dense_span(e.g, name)?;
        let t = &e.g.tensors[name];
        let view = map_weight(&e.dev, e.g, t.offset, weights.len())
            .with_context(|| format!("cannot map {name}"))?;
        let (candidate, candidate_rows) = if let Some(w) = &wide {
            w.dense(kind, view.offset, stride).context("wide dense shape or alignment")?
        } else { (&k.dense[&kind], 4) };
        let rows = if name == "output.weight" { 200058 } else { rows };
        let params = buffer(&e.dev, &[cols as u32, rows as u32, stride as u32, kind]);
        let x = buffer(&e.dev, &input(cols));
        let y = scratch(&e.dev, rows);
        benchmark_packed_kernel(e, &format!("{name} kind={kind} cols={cols} rows={rows}"), &y, rows,
            |cmd, test| {
                let (pipeline, per_group, threads) = if test {
                    (candidate, candidate_rows, 128)
                } else if name == "output.weight" {
                    (&e.ap_head, 2 * e.ap_groups, e.ap_groups * 32)
                } else { (&e.fast_dense, 4, 128) };
                encode_apex(cmd, pipeline, &[(&view.buffer,view.offset),(&x,0),(&y,0),(&params,0)],
                            MTLSize::new((rows as u64).div_ceil(per_group),1,1), threads);
            })?;
    }
    Ok(())
}
