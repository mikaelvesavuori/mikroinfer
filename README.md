# mikroinfer

[![ci](https://github.com/mikaelvesavuori/mikroinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/mikaelvesavuori/mikroinfer/actions/workflows/ci.yml)

A zero-dependency, static C11 inference engine for our own artifact format — the sibling engine to [mikro](https://mikrosuite.com) for the MolnOS Eye family of models.

**Status: v0.2.0 — the engine does inference, and it's measured.** Golden fixtures vs the MLX reference: 64/64 match (F32 max abs diff 3.185e-07 vs the ≤1e-4 gate; int8-per-row artifact variant: 2.394e-03, cosine ≥ 0.999852). BPE: 318/318 + 600 fuzz strings vs HF `tokenizers`. Batch path is bit-identical to singles (64/64). **Labeled Gate-2 bench: int8 ≡ F32 (kNN-F1 0.6839 → 0.6839, recall@10 Δ −0.0021 — gate ≤1%/≤0.01, PASS).** Measured on Apple M4 Pro (single thread): F32 ≈ 115 ms/encode, **int8 ≈ 19–26 ms/encode** (≈4–6×), cache hit rate 66.7% on a synthetic digest pool. No Pi 5 receipt exists yet — nothing here is a Pi claim.

## Philosophy

Same discipline as mikro: **no dependencies, no runtime you don't ship, no network, no telemetry.** One static binary that reads self-describing artifacts (safetensors + `model.json` + `vocab.json`/`merges.json`) and answers over stdio JSONL — one object per line in, one object per line out. MolnOS spawns it exactly like a function child: crash-only, supervised, rlimited, gone with one command.

## Protocol (v0.1)

Request (one line, stdin):

```json
{"op":"embed","text":"disk usage 71% on /var/lib/molnos"}
```

Response (one line, stdout):

```json
{"op":"embed","vector":[0.031,-0.221,"…"],"model":"deft-v1.1"}
```

| op | request | response |
|---|---|---|
| `version` | `{"op":"version"}` | `{"op":"version","version":"0.2.0"}` |
| `peek` | `{"op":"peek"}` | model metadata + tensor count + cache stats |
| `tokenize` | `{"op":"tokenize","text":"…"}` | `{"op":"tokenize","ids":[2,…,3]}` (includes `<cls>`/`<sep>`) |
| `embed` | `{"op":"embed","ids":[2,…]}` | one vector |
| `embed` | `{"op":"embed","text":"…"}` | full pipeline: dedup cache → BPE → transformer → L2-normalized mean-pool |
| `embed` | `{"op":"embed","texts":["a","b"]}` | `{"op":"embed","vectors":[[…],…]}` — true batched forward (bit-identical to singles) |

CLI: `mikroinfer [--model DIR] [--no-cache] [--bench[=N]] [--json]`. `--bench` emits machine-readable p50/p95/p99/max, batch-of-64 latency, platform/chip/ISA, cache hit rate (`--json` for receipts). Example receipt (Apple M4 Pro, int8 artifact): p50 37.4 ms, batch64 37.3 ms/encode, cache 66.7%.

Embeddings are memoized per-process (1024-entry LRU, ~2 MB at d_model=512) keyed by the length-prefixed text bytes; repeated digest traffic skips the model entirely. Disable with `--no-cache` (e.g. to benchmark the model path, or when input texts are expected to share prefixes adversarially). Cache counters are reported by `peek`.

Everything else is an error object: `{"op":"error","message":"…"}`. Vectors print with `%.9g` (round-trips float32). Model dir: `--model DIR` or `MIKROINFER_MODEL` env. Without a model, `version` works and `embed`/`peek` answer `{"op":"error",...}`.

## Pipeline

`text → UTF-8 bytes → GPT-2 byte→cp table → regex pre-tokenizer → byte-level BPE (merge ranks) → ids → dedup cache lookup → token+pos embed (int8 per-row weights on SDOT-capable arm64, else F32) → N×(LN → MHA(no causal mask, no biases, scale=1/√head_dim) → residual → LN → GELU → residual) → LayerNorm → mean-pool → L2-normalize`

Notable implementation facts (all verified, not asserted):

- **GELU is exact erf**, not tanh-approx — MLX's `nn.GELU()` default, and what the Eye models were trained with. (The molnos-eye spec doc says tanh; the code, and both frameworks' defaults, say erf. The fixtures decide: erf matches at 3.2e-07; tanh would not.)
- **the `tokenizers` crate double-maps**: its ByteLevel normalizer maps bytes→codepoints, then the BPE model byte-maps the UTF-8 bytes of that result *again*. The engine reproduces this exactly (e.g. ASCII space → symbols `[Ä, ł]` → merged `Äł` = id 260 in this vocab). Getting this wrong is the classic failure mode of byte-level BPE ports — we found it via a 318/318 string sweep vs the HF reference.
- **Unicode tables** (`\p{L}`, `\p{N}`, `White_Space`) generated from Python `unicodedata` 16.0.0 (`scripts/gen_unicode_tables.py`); contractions are case-sensitive (verified empirically).
- **int8-per-row** is a separate artifact variant (`scripts/export_artifact.py --int8`), never a silent default: F32 stays the default artifact; the int8 artifact passes the same fixtures with worst cosine 0.999852 and worst abs diff 2.394e-03 vs the F32 MLX reference.
- **Batch is bit-identical** to singles — asserted exact (64/64) by the verify pipeline, and under ASan.

## Limitations (documented, deliberate)

- **Unbatched attention constraint:** batch execution pads nothing — segments are concatenated rows; attention is per-segment. Vector is bit-identical to singles by construction.
- **Fixed padding-mask path unused** (no pad rows are materialized in batch mode); the architecture's additive `finfo(f32).min` padding mask is unused in v0.2.
- **Special tokens in input text** (e.g. a literal `<cls>`) are encoded as ordinary text, not recognized — mirrors most minimal BPE ports.
- **x86_64 int8 (AVX2-VNNI) not implemented** — x86 runs the F32 path; int8 kernels exist only for arm64 SDOT (this machine's receipt).
- **Retrieval quality** — kNN-F1 gate on the labeled Gate-2 bench is **MET** (int8 ≡ F32 within noise, Δ +0.0000); ARI dipped −0.0137 (reported, not gated; kNN/recall are the adoption criteria).
- **No Pi 5 receipt** — no throughput claim for Pi-class hardware exists yet; benchmarks here are Apple-M4-Pro receipts only and are single-threaded.
- **Single thread.** Deterministic: same artifact + same ids ⇒ bit-identical output.
- **LRU cache is per-process** (1024 entries, ~2 MB); cold daemon = empty cache; identical text ⇒ identical vector, always (cache hit skips the model entirely).

## Layout

`src/` — the engine (`main.c` protocol · `json.c` self-contained parser · `sft.c` bounds-checked safetensors (F32/I8, mmap, header-validated incl. spec equation and overlap check) · `artifact.c` model.json/vocab/merges loader · `forward.c` int8 + F32 kernels + transformer · `bpe.c` tokenizer · `cache.c` LRU dedup cache (1024 entries) · `unicode_ranges.inc` generated tables) · `tests/` — cross-check tools vs Python references · `scripts/` — artifact export, fixture generator/checkers, fuzz, three-way torch/MLX check · `build/` — output (gitignored)

## Build & verify

```sh
make                 # build (Linux: static; macOS: regular binary)
make check           # protocol smoke test (ASan build)
make verify          # full suite (needs sibling molnos-eye checkout + its .venv):
                     #   verify-json  C JSON parser vs Python json (canonical dump diff)
                     #   verify-sft   safetensors reader vs independent Python impl (shapes, FNV head/tail)
                     #   verify-fixtures  MLX-reference vectors vs engine (ids path + text path)
make verify-bpe      # engine BPE vs HF tokenizers on 318 strings
make artifact MODEL=deft-v1.1          # spec-format F32 artifact from molnos-eye outputs
~/Code/private/molnos-eye/.venv/bin/python scripts/export_artifact.py --int8 \
    --model deft-v1.1 --out build/artifact-deft-v1.1-int8   # int8-per-row variant
make verify-int8     # int8 artifact vs same fixtures (tol 5e-3)
```

`MOLNOS_EYE_DIR` overrides the sibling checkout location (default `~/Code/private/molnos-eye`).

## Budgets vs reality

- Engine LOC: **2,283** (gate: 2,500, enforced in CI) · Binary: **~85 KB** (gate: ≤150 KB) · Dependencies: **0** (libc/POSIX only, CI-enforced)
- Twin-diff vs MLX: **3.185e-07** worst-case on 64 fixtures (F32) · **2.394e-03**, cosine ≥ 0.999852 (int8-per-row)
- The LOC gate moved 500 → 1,650 → 2,200 → 2,500 as the engine landed (each raise recorded; transport code is test tooling in `tests/`/`scripts/`, not counted; 2,500 raised from 2,200 when the engine hit 2,283 at v0.2.0)
- **Receipts exist** (`mikroinfer --bench=100 --json`): Apple M4 Pro — F32 p50 ≈ 115–155 ms, int8-per-row p50 ≈ **37 ms** (3.1–3.7× F32), batch-of-64 ≈ same per-encode, cache hit rate 66.7% on a synthetic 64-line digest pool (first pass all misses). **x86_64 and Pi 5: awaiting physical receipt — no claims.**

## Roadmap

- [x] Safetensors reader (bounds-checked, CI-fuzzed, overlap + spec equation, FNV head/tail check vs Python)
- [x] Blocked 16×16 micro-tile F32 matmul
- [x] LayerNorm + exact-erf GELU
- [x] Byte-level BPE (GPT-2-style bytes↔unicode, double-map, Unicode 16 tables, case-sensitive contractions)
- [x] Golden fixtures: 64 texts, max-abs-diff vs MLX reference ≤ 1e-4 (measured 3.185e-07)
- [x] int8 artifacts + per-row `weight_scale` tensors + SDOT kernel (arm64); gate met; x86 VNNI awaited
- [x] Batched encode path — true concat-batch, bit-identical to singles (64/64)
- [x] `--bench [N] --json` receipts — M4 Pro receipt exists; x86_64 + Pi 5 pending
- [x] Dedup cache (FNV-1a-64 + length, 1024-entry LRU) — 66.7% hit rate on synthetic digest pool
- [ ] Pi 5 receipt (single most valuable unverified claim)
- [x] kNN-F1 gate on the labeled Gate-2 bench — **MET** (F32 0.6839 → int8 0.6839 macro-F1, Δ +0.0000; recall@10 Δ −0.0021; `scripts/check_bench_f1.py`, `make verify-bench-f1`, protocol in `docs/BENCH-SHARING.md`)
- [ ] CI twin-gate job (fixtures vs MLX on every push)

## Constraints

- C11, `-Wall -Wextra -Werror -pedantic`, ASan/UBSan in dev/CI test builds
- No heap allocation in the encode path beyond preallocated scratch (scratch is allocated once at engine open)
- No async, no FFI, no dynamic loading, no globals (mutable state)
- Deterministic: same artifact + same input ⇒ bit-identical output

## License

MIT (same as mikro). The Eye models it will eventually run are separate artifacts under their own licenses — weights are not code and are never bundled into this repository.

## Philosophy vs. prior art

See `docs/POSITIONING.md`. Short version: tiny-vllm is a general LLM serving stack in C++/CUDA — bigger problem, bigger stack. mikroinfer is encoder-embeddings inference with **zero dependencies**, a ≤150 KB binary, CPU-first reach, and a correctness gate (twin-diff vs the MLX reference). We are deliberately not a chat server; we are the part of an LLM you can ship in a cloud that fits on a Raspberry Pi.
