use anyhow::{anyhow, ensure, Result};
use metal::*;
use std::time::Instant;

fn main() -> Result<()> {
    let device = Device::system_default()
        .ok_or_else(|| anyhow!("No Metal device"))?;

    let start = Instant::now();

    let library = device.new_library_with_source(
        include_str!("../../kernels/compute.metal"),
        &CompileOptions::new(),
    ).map_err(|e| anyhow!("{e}"))?;

    let function = library.get_function(
        "vector_add", None
    ).map_err(|e| anyhow!("{e}"))?;

    let pipeline = device
        .new_compute_pipeline_state_with_function(&function)
        .map_err(|e| anyhow!("{e}"))?;

    let n = 1_048_576usize;
    let bytes = (n * size_of::<f32>()) as u64;

    let a = vec![2.0f32; n];
    let b = vec![3.0f32; n];

    let options = MTLResourceOptions::StorageModeShared;

    let a_buf = device.new_buffer_with_data(
        a.as_ptr().cast(), bytes, options
    );

    let b_buf = device.new_buffer_with_data(
        b.as_ptr().cast(), bytes, options
    );

    let out = device.new_buffer(bytes, options);

    let queue = device.new_command_queue();
    let cmd = queue.new_command_buffer();
    let encoder = cmd.new_compute_command_encoder();

    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_buffer(0, Some(&a_buf), 0);
    encoder.set_buffer(1, Some(&b_buf), 0);
    encoder.set_buffer(2, Some(&out), 0);

    let width = pipeline.thread_execution_width();

    encoder.dispatch_threads(
        MTLSize::new(n as u64, 1, 1),
        MTLSize::new(width, 1, 1),
    );

    encoder.end_encoding();

    let gpu_start = Instant::now();

    cmd.commit();
    cmd.wait_until_completed();

    let elapsed = gpu_start.elapsed();

    ensure!(
        cmd.status() == MTLCommandBufferStatus::Completed,
        "GPU execution failed"
    );

    let results = unsafe {
        std::slice::from_raw_parts(
            out.contents() as *const f32, n
        )
    };

    ensure!(
        results.iter().all(|&v| v == 5.0),
        "Numerical validation failed"
    );

    println!("HYDRA METAL COMPUTE");
    println!("GPU: {}", device.name());
    println!("Elements: {}", n);
    println!("Execution: {:?}", elapsed);
    println!("Total: {:?}", start.elapsed());
    println!("SIMD width: {}", width);
    println!("Numerical validation: PASS");

    Ok(())
}
