# Nexus

Nexus is a Rust and Metal inference engine for the Inkling-2-Mini GGUF model on Apple Silicon. APEX is the current engine. The repository includes the earlier Nexus and Turbo implementations, custom Metal kernels, tokenizer, model tensor specification, parity checks, and saved benchmark runs.

## Build and run

Install Rust and the macOS command-line developer tools. Provide the Inkling-2-Mini UD-IQ3_XXS GGUF as a local file.

~~~sh
cargo build --release --bin hydra_nexus
cargo rustc --release --bin hydra_apex -- -C target-cpu=native
./target/release/hydra_apex "$HOME/Models/Inkling/Inkling-2-Mini-UD-IQ3_XXS.gguf" \
  --tokenizer assets/inkling-tokenizer.json --text 'Explain quantum mechanics:' \
  --n 64 --ctx 256
~~~

## Validation and performance

~~~sh
cargo test --release --bin hydra_apex
bash bench-apex.sh
bash bench-depth.sh
~~~

- A saved Apple M5 run reached 12.13 generated tokens per second on a 64-token greedy decode with all three recurrent passes and token parity against the reference used in that run.
- `--apex-grouped-moe` groups compatible expert work across tokens. `--speculate 8` enables greedy prompt lookup with verification. Throughput depends on draft acceptance and expert reuse.
- `--apex-repack-mib 768` enables bounded, lossless IQ weight repacking in unified memory when the device has headroom.
- `--apex-core-passes 1` or `2` reduces recurrent depth and can change generated output. Full-depth inference uses three passes.
- `--apex-profile` reports GPU execution time by decode stage.

The timed decode loop excludes prompt prefill. Saved benchmark logs are under `assets/` and `benches/results/`.
