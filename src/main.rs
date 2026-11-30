use anyhow::{ensure, Context, Result};
use memmap2::Mmap;
use std::{env, fs::File, io::{Cursor, Read}};

fn u32_le(r: &mut impl Read) -> Result<u32> {
    let mut bytes = [0u8; 4];
    r.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn u64_le(r: &mut impl Read) -> Result<u64> {
    let mut bytes = [0u8; 8];
    r.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn main() -> Result<()> {
    let path = env::args().nth(1)
        .context("Usage: hydra-metal <model.gguf>")?;

    let file = File::open(&path)?;
    let mapped = unsafe { Mmap::map(&file)? };
    let mut reader = Cursor::new(&mapped[..]);

    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;

    ensure!(&magic == b"GGUF", "Invalid GGUF file");

    let version = u32_le(&mut reader)?;
    ensure!(version == 3, "Unsupported GGUF version");

    let tensors = u64_le(&mut reader)?;
    let metadata = u64_le(&mut reader)?;

    let device = metal::Device::system_default()
        .context("Metal GPU unavailable")?;

    println!("HYDRA METAL");
    println!("GPU: {}", device.name());
    println!("Unified memory: {}", device.has_unified_memory());
    println!(
        "GPU working set: {:.2} GiB",
        device.recommended_max_working_set_size() as f64
            / 1073741824.0
    );
    println!("Model: {}", path);
    println!("GGUF version: {}", version);
    println!("Tensor count: {}", tensors);
    println!("Metadata entries: {}", metadata);
    println!(
        "Mapped weights: {:.2} GiB",
        mapped.len() as f64 / 1073741824.0
    );

    Ok(())
}
