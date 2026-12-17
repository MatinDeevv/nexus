<p align="center">
  ![Public](https://img.shields.io/badge/Public-1A7A3E?style=for-the-badge) ![Size](https://img.shields.io/badge/Size-12567KB-4A90E2?style=for-the-badge) ![Shell](https://img.shields.io/badge/Shell-4EAA25?style=for-the-badge&logo=gnu-bash&logoColor=white) ![Metal](https://img.shields.io/badge/Metal-00539C?style=for-the-badge) ![Rust](https://img.shields.io/badge/Rust-000000?style=for-the-badge&logo=rust&logoColor=white) ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
</p>

<h1 align="center">
  Nexus — GGUF/Metal Inference
</h1>

<p align="center">
  GGUF header probe + Metal kernels — main.rs does not run inference yet, fragmented across Nexus/Turbo/APEX.
</p>

<p align="center">
![gguf](https://img.shields.io/badge/gguf-2E86AB?style=flat-square) ![metal](https://img.shields.io/badge/metal-2E86AB?style=flat-square) ![inference](https://img.shields.io/badge/inference-2E86AB?style=flat-square) ![rust](https://img.shields.io/badge/rust-2E86AB?style=flat-square) ![kernels](https://img.shields.io/badge/kernels-2E86AB?style=flat-square) ![llm](https://img.shields.io/badge/llm-2E86AB?style=flat-square)
</p>

---

## 📖 Overview

A GGUF header probe with Metal kernels for LLM inference. main.rs does not run inference yet; engine is fragmented across Nexus/Turbo/APEX. No CI or tests. Rebuild candidate for focused Metal/LLM inference.

---

## 🚀 Quick Start

### Installation

```bash
cargo build
```

### Run

```bash
cargo run
```

---

## 🛠️ Architecture

```
nexus/
├── README.md          # This file
├── src/               # Core source code
├── tests/             # Test suite
├── docs/              # Documentation
└── config/            # Configuration files
```

---

## 📊 Project Health

| Metric | Status |
|--------|--------|
| Visibility | Public |
| Size | 12567 KB |
| Last Activity | 2026-12-02T14:33:03Z |
| Languages | Shell, Metal, Rust, Python |

---

## 🗺️ Roadmap

- [ ] Add comprehensive test coverage
- [ ] Configure CI/CD pipeline
- [ ] Add documentation and examples
- [ ] Harden security and secrets management
- [ ] Prepare for production release

---

## 📜 License

All Rights Reserved. Internal use only.

---

<p align="center">
  Built with ⚡ for the MatinDeevv portfolio
</p>
