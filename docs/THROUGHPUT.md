# Throughput: what we can and cannot do

Status: engineering roadmap, 2026-12-27. Numbers labeled as **estimates** are
planning math, not measurements. Nothing in this document is a public claim
until an `--bench --runs N --json` receipt exists for the platform in question.

## The honest frame

mikroinfer is encoder-embeddings inference on CPU, zero dependencies, for
in-box ops intelligence. It will lose to oktin/tiny-vllm/vLLM on raw throughput
by design: no GPU kernels, no KV cache (encoder is fully bidirectional), no
continuous batching, no speculative anything. That market is occupied and
well-filled.

What we *can* do is make the narrow path fast enough that "the smallest cloud
understands its own logs" is true on the hardware the cloud actually runs on.
Every lever below is ordered by effort-to-payoff, with accept/reject criteria.

## Levers, in order

### 1. Dedup cache in the daemon (v0)

Ops logs are brutally repetitive. Key embeddings by SHA-256 of the
length-prefixed, normalized text; LRU in the daemon; hit ⇒ skip the model
entirely.

- **Effort:** ~40 lines of C11 (`mbedtls`-free — we need SHA-256; either
  vendor a tiny public-domain-class implementation or use a simpler key like
  FNV-1a/xxHash-style plus length, since collision risk is irrelevant *within
  a single process run* and the cache is in-memory and non-authoritative).
  Decision: start with FNV-1a-64 + text length as the key; revisit only if
  measurements justify it.
- **Expected effect:** 10–100× effective throughput on digest workloads
  (estimate, unmeasured). Cache is per-process; cold start = empty cache,
  documented.
- **Privacy:** zero — nothing leaves the process.
- **Accept criteria:** cache hit rate reported by `--bench`; identical output
  hash for repeat inputs; no observable semantic difference on miss path.
- **Reject criteria:** if hit rate < 30% on representative MolnOS log traffic,
  flag it as workload-dependent in the docs, keep the lever (it costs nothing).

### 2. Batch op in the stdio protocol (v0)

`{"op":"embed","texts":["a","b",…]}` → one response line carrying an array.
Amortizes protocol overhead and lets the hot loop stream tokens through
cache-friendly layouts.

- **Effort:** ~30 lines (protocol + loop).
- **Expected effect:** 1.3–2× over per-text calls (estimate).
- **Accept criteria:** batch of 64 vs 64 singles produces bit-identical
  vectors; per-text overhead < batch average.
- **Reject criteria:** none of substance; trivial to keep.

### 3. mmap the safetensors instead of read+copy (v0)

`mmap(2)`/POSIX-only weight access; bounds-checked header as spec'd; no
heap copy of weights; near-zero cold-start memory.

- **Effort:** ~60 lines (open/fstat/mmap/madvise(WILLNEED)); keep a read
  fallback for portability.
- **Expected effect:** large cold-start win (seconds → milliseconds); modest
  RSS win; negligible steady-state speed effect.
- **Accept criteria:** identical golden-fixture outputs vs read-path;
  `ru_maxrss` reduction measurable in `--bench` output.
- **Reject criteria:** if a target platform (Pi Zero, WSL1) can't mmap large
  files reliably, keep the read fallback as the default there.

### 4. int8 + SDOT/AVX2-VNNI kernels (v0.1) — the one real kernel project

Weights stored int8 with per-row `weight_scale` (already spec'd in
`model.json`); activations quantized at the matmul boundary; f32 accumulation.

- aarch64: `SDOT` (`uint8x16` × `int8x16` → `int32x4`)
- x86_64: AVX2-VNNI `vpdpbusd` / AVX-512-VNNI when present (runtime CPUID
  dispatch, two kernels max, no autodetection libraries)
- **Effort:** the largest item on this list; the only one that is a milestone
  rather than an afternoon.
- **Expected effect:** 2–4× on matmul-bound encode time (estimate); enables
  Pi-class viability.
- **Accuracy gate:** max abs diff vs F32 golden fixtures ≤ 5e-3 relative
  (artifact-spec gate); kNN-F1 within 1% of F32 on the 64-text fixture set.
- **Accept criteria:** gate met on M4 Pro + x86_64 CI runner; SDOT/VNNI path
  detected and used; F32 path remains selectable and bit-exact.
- **Reject criteria:** if int8 cannot hold the ≤5e-3/1% gates on the realism
  bench, ship F32 v0.1 instead and mark int8 as parked with the data that
  killed it. No silent precision trades.

### 5. `-march=native` profiles + blocked micro-tiles (v0)

16×16 micro-tiles, preallocated `float32_t` scratch, FMA where available;
`-march=native` for local builds, `-march=armv8.2-a` / `-mavx2` as portable
CI profiles. Never ship a binary that assumes ISA beyond its pin.

- **Effort:** small; tiling is already the spec'd design.
- **Expected effect:** 2–5× over a naive triple loop without SIMD (estimate).
- **Accept criteria:** baseline exists and is benchmarked before tiling lands;
  tile path is bit-identical to naive path (f32 reorder may differ — then
  gate is ≤1e-6 abs diff, documented).
- **Reject criteria:** correctness first; tiles that break the golden
  fixtures don't ship.

### 6. Model size is a throughput knob (ongoing, call it with data)

36M vs 49M vs 25M is a latency decision as much as an accuracy one. A 25M
model that passes Gate-2 beats a 49M that barely limps onto a Pi. The
retrain ladder exists precisely to make this measurable.

- **Decision rule:** ship the smallest architecture that passes the Gate-2
  realism thresholds; never default to larger because of sunk cost.
- **Accept criteria:** 25M/36M/49M bench table published in the model card
  with p50/p99 per platform.

## Deliberately not doing (and why)

| Idea | Why not |
|---|---|
| GPU backends (CUDA/Metal/Vulkan) | Defeats zero-dep and sovereignty-by-construction; that lane is oktin's |
| Thread pool / OpenMP | Complicates rlimit supervision and determinism; single-threaded is predictable under MolnOS's supervisor; revisit only with a measured need |
| KV cache / continuous batching | Encoder is bidirectional; no incremental decoding exists to optimize |
| Speculative decoding / distillation-at-runtime | Not applicable to embeddings |
| JIT / dynamic ISA dispatch beyond 2 kernels | Supply-chain and QA surface; static binaries are the brand |

## Measurement discipline (oktin receipts, borrowed honestly)

- `--bench --runs N --json` emits machine-readable p50/p99/max per embed
  batch size, platform, ISA path used, and cache hit rate.
- Hardware claims ship only with a receipt in the model card. Untested
  hardware is listed as "awaiting physical receipt" — never implied to work.
- CI gate: LOC ceiling, binary-size ceiling, zero non-libc includes, twin-diff
  vs MLX ≥ 0.999 on 64 golden fixtures — **throughput work never relaxes
  these gates.**
- Benchmark fixtures are ours (synthetic MIT incidents + Apache-licensed
  ops corpora); no customer or evroc production data is ever used.

## Realistic end state (estimate, unverified)

Combined: dedup cache (workload-dependent) × batch × mmap × int8 × tiling
≈ **3–8×** over a naive build for cold single-text encodes, and effectively
arbitrary wins on repetitive digest traffic via the cache. Still not a GPU
serving stack. The claim that survives scrutiny remains the narrow one:
"fast enough to embed the fleet's logs for a digest on CPU, with zero
third-party code anywhere." That is the claim worth having.
