#[derive(Clone, Copy, PartialEq, Eq)]
enum GxStage { Projection, Attention, Controller, Gate, Down, Head, Other }

impl GxStage {
    const LABELS: [&'static str; 7] = [
        "attention_projections", "attention_kv", "recurrent_controller", "expert_gate_up",
        "expert_down", "vocabulary", "other",
    ];
}

impl GxGraph {
    fn profile_stages(&self, e: &Engine, id: u32, pos: usize) -> Result<()> {
        let _pool = AutoreleasePool::new();
        ensure!(pos < self.ctx, "graph context exhausted");
        let tiles = self.lane.prepare(e, id, pos)?;
        let stages: Vec<_> = self.ops.chunk_by(|a,b| a.stage == b.stage)
            .chain(self.head.chunk_by(|a,b| a.stage == b.stage)).collect();
        ensure!(e.dev.supports_counter_sampling(MTLCounterSamplingPoint::AtStageBoundary),
                "Metal compute-stage counter sampling unavailable");
        let counter_set = e.dev.counter_sets().into_iter()
            .find(|set| set.name().eq_ignore_ascii_case("timestamp"))
            .context("Metal timestamp counter set unavailable")?;
        let sample_count = 2 * stages.len();
        let desc = CounterSampleBufferDescriptor::new();
        desc.set_counter_set(&counter_set);
        desc.set_sample_count(sample_count as u64);
        desc.set_storage_mode(MTLStorageMode::Private);
        let counter = e.dev.new_counter_sample_buffer_with_descriptor(&desc).map_err(|err| anyhow!(err))?;
        let resolved = e.dev.new_buffer((sample_count * 8) as u64, MTLResourceOptions::StorageModeShared);
        let cmd = e.q.new_command_buffer();
        for (i, ops) in stages.iter().enumerate() {
            let desc = ComputePassDescriptor::new();
            let attachment = ComputePassSampleBufferAttachmentDescriptor::new();
            attachment.set_sample_buffer(&counter);
            attachment.set_start_of_encoder_sample_index((2*i) as u64);
            attachment.set_end_of_encoder_sample_index((2*i+1) as u64);
            desc.sample_buffer_attachments().set_object_at(0, Some(&attachment));
            let enc = cmd.compute_command_encoder_with_descriptor(desc);
            GxBindings::default().encode_body(enc, ops, tiles, false);
            enc.end_encoding();
        }
        let blit = cmd.new_blit_command_encoder();
        blit.resolve_counters(&counter, NSRange::new(0, sample_count as u64), &resolved, 0);
        blit.end_encoding();
        let (mut cpu_start, mut gpu_start, mut cpu_end, mut gpu_end) = (0, 0, 0, 0);
        e.dev.sample_timestamps(&mut cpu_start, &mut gpu_start);
        e.complete(cmd, "graph stage profile")?;
        e.dev.sample_timestamps(&mut cpu_end, &mut gpu_end);
        ensure!(cpu_end > cpu_start && gpu_end > gpu_start, "invalid Metal clock calibration");
        let mut timebase = MachTimebase { numer: 0, denom: 0 };
        ensure!(unsafe { mach_timebase_info(&mut timebase) } == 0 && timebase.denom != 0,
                "unable to read macOS clock timebase");
        let gpu_ms = (cpu_end - cpu_start) as f64 * f64::from(timebase.numer) /
            ((gpu_end - gpu_start) as f64 * f64::from(timebase.denom) * 1e6);
        let times = unsafe { std::slice::from_raw_parts(resolved.contents().cast::<u64>(), sample_count) };
        let (mut ms, mut dispatches) = ([0.0; 7], [0usize; 7]);
        for (range, stamps) in stages.iter().zip(times.chunks_exact(2)) {
            let stage = range[0].stage as usize;
            let (start, end) = (stamps[0], stamps[1]);
            ensure!(end != u64::MAX && end >= start, "invalid Metal stage timestamp at {stage}");
            ms[stage] += (end - start) as f64 * gpu_ms;
            dispatches[stage] += range.len();
        }
        eprintln!("GRAPH PROFILE position={pos} passes={} (serial instrumentation)", stages.len());
        for (i, family) in GxStage::LABELS.iter().enumerate() {
            eprintln!("GRAPH STAGE {family} dispatches={} gpu_ms={:.3}", dispatches[i], ms[i]);
        }
        Ok(())
    }
}

#[repr(C)]
struct MachTimebase { numer: u32, denom: u32 }

unsafe extern "C" {
    fn mach_timebase_info(info: *mut MachTimebase) -> i32;
}
