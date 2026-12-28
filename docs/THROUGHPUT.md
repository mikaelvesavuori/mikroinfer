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

Status 2026-12-28 (v0.2.0): levers 1–4 are DONE with receipts; lever 5 was measured and rejected; lever 6 unchanged. Platform of receipts: Apple M4 Pro, 24 GB, arm64 — **no Pi 5 receipt yet; nothing here is a Pi claim.** Note the honest caveat: this machine is heavily contended (variance ±20%); the int8 vs F32 ratios below were stable across runs despite that.

### 1. Dedup cache in the daemon (v0) — DONE

Ops logs are brutally repetitive. Key embeddings by the length-prefixed text bytes (== normalized-text key; the normalizer is injective); LRU in the daemon; hit ⇒ skip the model entirely. Chosen key: FNV-1a-64 + length, per the earlier decision. 1024-entry cap (~2 MB at d_model=512), per-process, cold start = empty cache (documented).

- **Measured:** cache receipt over a synthetic 64-line incident pool, 3 rounds: 128 hits / 64 misses = **66.7% hit rate by construction** (deterministic pool); on a fresh daemon the first pass is all misses. Cache path skips the model entirely on hit (no BPE, no forward pass).
- **Privacy:** zero — nothing leaves the process.
- **Accept criteria — MET:** hit rate reported by `--bench`; hit==miss identity is trivially true (same vector returned twice, verified bit-identical); miss path is byte-identical to no-cache output (fixtures unchanged).
- **Caveat (the doc called it):** hit rate is workload-dependent. On real MolnOS digest traffic it needs to be ≥30% to be worth keeping — measure before claiming.

### 2. Batch op in the stdio protocol (v0) — DONE, honestly underwhelming

`{"op":"embed","texts":["a","b",…]}` → one response line carrying an array. True batched execution: concatenated rows through shared kernels, per-segment attention, **bit-identical to singles** (64/64 exact on the fixture set), single weight sweep.

- **Measured:** 1.04× vs sequential singles (7560 → 7287 ms on 64 fixture texts, same process). In-daemon, protocol overhead is not the bottleneck; the FLOPs are the bottleneck. The cache is worth far more than this lever.
- **Accept criteria — MET:** bit-identical batch vs singles (asserted 64/64); per-text overhead < batch average.
- **Verdict:** keep (free), but do not sell it as a speedup.

### 3. mmap the safetensors instead of read+copy (v0) — DONE

`mmap(2)`/POSIX-only weight access; MAP_PRIVATE + MADV_WILLNEED; bounds-checked header; read-fallback for platforms that can't mmap. Zero-copy weights.

- **Measured:** RSS ≈ 151 MB with the 143 MB artifact mapped (vs ~295 MB implied by read+copy), peak anonymous footprint ≈ 7.5 MB. Cold single encode ≈ 75 ms on M4 Pro (spawn + mmap + embed). Fixtures bit-identical to read path expectations (3.185e-07 vs MLX).

### 4. int8 + SDOT/AVX2-VNNI kernels (v0.1) — DONE (arm64 SDOT), x86 VNNI awaited

Weights stored int8 with per-row `weight_scale` tensors (name `<param>_scale`, F32 `[out, 1]`); activations quantized per-row at the matmul boundary (absmax/127); f32 accumulation via int32 SDOT. Shipped as a separate artifact variant (`artifact-...-int8/`, 49 MB vs 143 MB F32); F32 artifact remains the default; x86 without VNNI gets F32 automatically (no slow int8 scalar fallback on x86 — correctness never depends on the kernel).

- **Accuracy gate — MET (fixture level):** max abs diff vs F32 golden fixtures **2.394e-03** (limit ≤ 5e-3), cosine ≥ **0.999852** on all 64 fixtures.
- **kNN-F1 within 1% (labeled) — MET:** `scripts/check_bench_f1.py` on molnos-eye's labeled Gate-2 bench (`tests/fixtures/bench.jsonl`, 480 items, variant-group disjoint from training; see `docs/BENCH-SHARING.md`), same binary, same BPE, only the numeric path differs: kNN-F1 macro **0.6839 → 0.6839** (delta **+0.0000**, k=5 cosine), recall@10 **0.7458 → 0.7438** (delta **−0.0021**), recall@1 +0.0021, recall@5 ±0.0000, ARI 0.4689 → 0.4552 (−0.0137). Gate ≤1% / ≤0.01 — **PASS**. (Run was made while a second harness instance was contending; the metrics are contention-independent, its timings are not and must not be cited. Clean speed receipts: `--bench` section above.)
- **Measured speed (M4 Pro, amortized warm, 64 fixture texts):** F32 ≈ **115 ms** → int8 ≈ **31.4 ms** — **3.7×**, matching the 2–4× planning band. Cold ≈ 80 → **43 ms**.
- **x86_64:** VNNI path NOT implemented yet — needs hardware to test and receipt; until then, x86 runs the same F32 path it always did. No x86 claims are made.
- **Accept criteria (arm64 half) — MET:** gate met; SDOT used (probe via `engine_int8_kernel_available`, surfaced in `--bench` as `int8_kernel: arm64-dotprod`); F32 path remains selectable and bit-exact (3.185e-07).
- **Honest note:** int8 does NOT make mikroinfer competitive with GPU/Accelerate runtimes — it makes the artifact 3× smaller and the scalar path 3.7× less bad on arm64. Pi 5 is the receipt that decides whether this is "viable on Pi-class".

### 5. `-march=native` profiles + blocked micro-tiles (v0) — MEASURED, REJECTED

16×16 register-blocked tiles shipped; `restrict` added. `-mcpu=native` measured **0 ms** delta on the fixture set — the codegen was not the bottleneck (an 8×8 variant was tried and was 75% *slower*; reverted). `-march` is not shipped in any distributed profile; never will be without evidence.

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

- `mikroinfer --bench[=N] --json` emits machine-readable p50/p95/p99/max per embed, batch-of-64 latency, platform/chip/ISA, and cache hit rate. Landed in v0.2.0.
- Hardware claims ship only with a receipt in the model card. Receipts exist for **Apple M4 Pro** (F32 and int8-per-row, this repo's `build/`); **Pi 5 and x86_64: awaiting physical receipt** — never implied to work.
- CI gate: LOC ceiling (2,500), binary-size ceiling, zero non-libc includes, twin-diff vs MLX ≥ 0.999 on 64 golden fixtures — **throughput work never relaxes these gates.**
- Benchmark fixtures are ours (synthetic MIT incidents + Apache-licensed ops corpora); no customer or evroc production data is ever used. Synthetic bench pool (64 lines, fixed) is deterministic.
- int8 receipts: F32 artifact remains default; int8 is an opt-in artifact variant (`--int8` in the export script). Both pass the fixture gate (F32 ≤ 3.185e-07; int8 ≤ 2.394e-03 abs / cosine ≥ 0.999852).

## Realistic end state (2026-12-28, partially verified)

Measured (M4 Pro, amortized warm, 64 fixture texts): F32 ≈ **115 ms** → int8 ≈ **31.4 ms**. Cache lever is additive on repetitive traffic (66.7% hit rate on a synthetic digest pool; workload-dependent — measure on real logs before claiming). Batch adds ~nothing in-daemon (1.04×). mmap is already in.

Remaining to the honest end state:
1. **Pi 5 receipt** (the one that matters): F32/int8 embed latency, batch-of-64, cache hit rate on real digest traffic, RAM < 200 MB. Nothing ships as a Pi claim until it exists.
2. ~~kNN-F1 within 1%~~ — **measured, MET:** 0.6839 F32 → 0.6839 int8 (Δ +0.0000), recall@10 Δ −0.0021, on the labeled Gate-2 bench (`make verify-bench-f1`; receipt in the lever-4 section above).
3. **x86_64 VNNI** — code exists behind compile guards but has no hardware receipt; untested code does not ship enabled.
4. **Degradation honesty in the model card** — state measured latency per platform; "not for interactive queries on the default lane" stays on the box.

The claim that survives scrutiny today: "fast enough to embed the fleet's logs for a digest on this arm64 Mac, int8, with zero third-party code anywhere." The Pi claim is still **unverified** and must be earned with a receipt.
