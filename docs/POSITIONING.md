# Positioning: tiny-vllm, oktin, and what "better and smaller" actually means here

Status: honest comparison vs two reference points, 2026-12-27.

## The three reference points

**tiny-vllm** (jmaczan): C++/CUDA course+engine, Llama 3.2 1B, full decoder, KV cache, static/continuous batching, online softmax, cuBLAS, 1.2k ⭐, Apache-2.0, GPU-first. General LLM serving for learning/tinkers.
**oktin** (oktin-labs): Rust + native GPU kernels (CUDA/HIP/Metal/Vulkan), headless decoder-only LLM, SafeTensors mmap, 30 crates, 1.13 MiB CPU / 1.50 MiB CUDA, ZDR privacy defaults, 88 ⭐, MIT/Apache-2.0. Closest thing to our ethos that exists: private, tiny, zero Python, zero cuBLAS.
**mikroinfer** (us): C11, encoder embeddings only (MolnOS Eye / Eye Deft), zero dependencies, ≤34 KB today (≤150 KB gate), CPU-first incl. Pi-class, MIT, stdio JSONL, mikro-style hash pinning.

## Where oktin is better (take these seriously)

- GPU inference by ~100× on throughput; CUDA/HIP/Metal/Vulkan backends; parity oracle across 18 ops.
- Generation: decoder architecture, KV cache, continuous batching — they do the whole LLM thing.
- Quantization as a shipping feature (Q4_G64, 2–8 bit, KV-compress).
- ZDR discipline: named modes, 0600 socket, receipt-driven benchmarking. Worth stealing (we get it free via stdio pipes instead of sockets, but the *discipline* of declaring privacy as a feature, tested, is theirs).
- Benchmark receipts culture: `oktin bench --runs 3 --json` + issue template for hardware receipts.

## Where we are better (no asterisks)

| Axis | oktin | mikroinfer |
|---|---|---|
| Dependencies | 30 crates | **0** |
| Binary | 1.13 MiB CPU-only | **≤150 KB gate; 34 KB today** |
| Pi-class support | CI-compiled for aarch64, "awaiting physical receipt" | **first-class target (Pi 5 / Pi Zero)** |
| SBOM | 30 crates + kernels | **2 files** |
| Model provenance | loads any HF checkpoint | **only our own Eye family; every byte enumerable** |
| Attack surface | 30 crates + GPU driver surface | **libc + ~1.5k lines** |
| Supply chain pinning | reproducible builds, `Cargo.lock`, `deny.toml` | **mikro-style SHA-256 pin inside the CLI** |

## Where both lose to tiny-vllm

Generality of serving (decoder, any HF repo, generation at scale, GPU throughput ceiling), community size, course-grade teaching value. Do not fight this battle; it's not the one we're in.

## The strategy sentence

tiny-vllm is the *most capable*; oktin is the *most principled generalist*; mikroinfer is the *narrowest thing that can still be called real ML* — embeddings-only, zero-dep, smallest-binary-in-class, provable provenance end to end. Users who need generation choose oktin/tiny-vllm/vLLM; users who need "the smallest cloud understands its own logs with no third-party code anywhere" choose us.

## Enforced budgets (CI gates, not aspirations)

- Engine LOC ≤ 1,500 (wc -l src/*.c, CI fails above)
- Binary size ≤ 150 KB (`stat` in CI)
- Dependency count: 0 (CI fails on any non-libc `#include`)
- Twin-diff vs MLX reference: cosine ≥ 0.999 on 64 golden fixtures
- No telemetry, no network, no sockets (CI greps for `socket`, `connect`, `curl` — must be absent)

## Deliberate non-goals

Decoder/generation, KV cache, GPU kernels, multi-model support, continuous batching, tokenizer-as-service, any form of "chat." That market is occupied and well-filled. mikroinfer is the Raspberry-Pi-sized ML tier for ops, and says so on the tin.

## What to borrow from oktin (honesty checklist embedded)

- [ ] Named privacy mode (ours = "no socket exists") — document + test it like a feature
- [ ] `--bench` JSON output with `--runs N` and `--json` receipts
- [ ] 18-op parity oracle → our twin-diff across matmul/GELU/softmax/LayerNorm/BPE
- [ ] "awaiting physical receipt" language — never claim what hasn't run on hardware
