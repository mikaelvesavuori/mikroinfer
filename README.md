# MikroInfer

[![ci](https://github.com/mikaelvesavuori/mikroinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/mikaelvesavuori/mikroinfer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

**A zero-dependency, static C11 inference engine for transformer encoder artifacts — embeddings over a stdio JSONL protocol.**

---

- **Zero dependencies** — libc/POSIX only, CI-enforced. Static binary on Linux; a regular Mach-O on macOS (libSystem is the one dylib).
- **Self-describing artifacts** — safetensors + `model.json` + `vocab.json`/`merges.json`. No weights are in this repository or the binary.
- **Fixture-gated correctness** — 64 golden fixtures vs the MLX reference: 64/64 match; F32 max abs diff 3.185e-07 (gate ≤ 1e-4). The int8-per-row variant: 2.394e-03 abs, cosine ≥ 0.999852. Batch output is bit-identical to singles (64/64). BPE: 318/318 corpus strings + 600 fuzz strings vs HF `tokenizers`.
- **Fast on arm64** — int8-per-row weights with the SDOT kernel: ≈19–26 ms per encode (F32 ≈115 ms, ≈4–6×). Single-threaded; deterministic.
- **Small and killable** — one static binary, intended to run as a supervised child process like any function worker. No daemon machinery.
- **Measured on Apple M4 Pro (single thread).** Other hardware is unmeasured; claims stick to hardware with receipts.

MikroInfer does only the embedding step. Retrieval, indexing and storage live elsewhere. Sibling of [mikro](https://github.com/mikaelvesavuori/mikro) (the JS runtime) and [mikrolit](https://github.com/mikaelvesavuori/mikrolit) (syntax highlighting). The engine is not tied to any one model — any artifact in the format runs on the same code path. Project context: [mikrosuite.com](https://mikrosuite.com).

## Quick start

> The first public release (**v0.2.0**) ships when the first `v0.2.0` tag is cut. Until then, clone and build from source.

```sh
# download the release binary (v0.2.0+, once the tag is cut; uncomment your platform)
curl -sSL -o mikroinfer https://releases.mikrosuite.com/mikroinfer_latest_x86_64        # linux x86_64
# curl -sSL -o mikroinfer https://releases.mikrosuite.com/mikroinfer_latest_aarch64     # linux aarch64
# curl -sSL -o mikroinfer https://releases.mikrosuite.com/mikroinfer_latest_macos_arm64 # macOS arm64
chmod +x mikroinfer

# verify the download against the published sums (linux lane shown; macOS has its own
# mikroinfer_${V}_macos_SHA256SUMS.txt)
V=0.2.0   # the version you downloaded
curl -sSL -o mikroinfer_SHA256SUMS.txt https://releases.mikrosuite.com/mikroinfer_${V}_SHA256SUMS.txt
sha256sum -c --ignore-missing mikroinfer_SHA256SUMS.txt

# or build from source (cc; static on Linux, regular binary on macOS)
make

# point it at a mikroinfer artifact
export MIKROINFER_MODEL=build/artifact-deft-v1.1   # or: mikroinfer --model DIR

# one request per line in, one object per line out
printf '{"op":"version"}\n' | ./build/mikroinfer
printf '{"op":"embed","text":"the quick brown fox jumps over the lazy dog"}\n' | ./build/mikroinfer
```

Response:

```json
{"op":"embed","vector":[0.031,-0.221],"model":"deft-v1.1"}
```

Everything else is an error object: `{"op":"error","message":"…"}`.

## Protocol (v0.1)

One JSON object per line on stdin, one JSON object per line on stdout. Requests with no artifact loaded answer `version` normally and everything else with an error object.

| op | request | response |
|---|---|---|
| `version` | `{"op":"version"}` | `{"op":"version","version":"0.2.0"}` |
| `peek` | `{"op":"peek"}` | model metadata + tensor count + cache stats |
| `tokenize` | `{"op":"tokenize","text":"…"}` | `{"op":"tokenize","ids":[2,…,3]}` (includes `<cls>`/`<sep>`) |
| `embed` | `{"op":"embed","ids":[2,…]}` | one vector |
| `embed` | `{"op":"embed","text":"…"}` | full pipeline: dedup cache → BPE → transformer → L2-normalized mean-pool |
| `embed` | `{"op":"embed","texts":["a","b"]}` | `{"op":"embed","vectors":[[…],…]}` — batched forward, bit-identical to singles |
| `classify` | `{"op":"classify","text":"…"}` | `{"op":"classify","archetype":"…","confidence":0.98,…}` — only when the artifact ships a classify head (`classify` block in `model.json`) |

CLI: `mikroinfer [--model DIR] [--no-cache] [--bench[=N]] [--json]`. `--bench` emits machine-readable p50/p95/p99/max, batch-of-64 latency, platform/chip/ISA and cache hit rate (`--json` for machine-readable output). Vectors print with `%.9g` (round-trips float32). The dedup cache is a per-process 1024-entry LRU keyed on length-prefixed text bytes; disable with `--no-cache`.

## Build & verify

```sh
make                 # build (Linux: static; macOS: regular binary)
make check           # protocol smoke test (ASan/UBSan build)
make verify          # full suite (needs sibling molnos-eye checkout + its .venv):
                     #   verify-json  C JSON parser vs Python json
                     #   verify-sft   safetensors reader vs independent Python impl
                     #   verify-fixtures  MLX-reference vectors vs engine (ids + text paths)
make verify-bpe      # engine BPE vs HF tokenizers on 318 strings
make artifact MODEL=deft-v1.1          # spec-format F32 artifact from molnos-eye outputs
make verify-int8     # int8 artifact vs same fixtures (tol 5e-3)
make verify-bench-f1 # labeled Gate-2 bench, F32 vs int8
```

`MOLNOS_EYE_DIR` overrides the sibling checkout location (default `~/Code/private/molnos-eye`).

## Releasing

```sh
./release.sh v0.2.0            # bundle: build + stage release/ locally (no upload)
./release.sh v0.2.0 --cut      # tag + push: fires the release lane (gates on ci.yml)
./release.sh v0.2.0 --macos    # darwin arm64 lane built + uploaded from this Mac
```

`make release VER=v0.2.0`, `make release-bundle VER=v0.2.0` and `make release-macos VER=v0.2.0` do the same. The linux bytes that ship are the CI-built static artifacts; the darwin lane can ship from a Mac because hosted macOS slots are scarce. Release objects land on `releases.mikrosuite.com` (object keys are the file names); SHA256SUMS are per lane — Linux and macOS have separate sums files.

## What MikroInfer runs

- **Transformer encoder artifacts in the mikroinfer format** — the engine is parameterized by the artifact's `arch` fields (`d_model`, `n_layers`, `n_heads`, `max_len`, `vocab`, `family`), not hard-coded to specific model sizes, as long as they fit the format: pre-norm residual blocks, exact-erf GELU, bias-free MHA. Reference exports came from the MolnOS Eye deft/ladder encoders; the engine itself is not tied to any one model. F32 is the default artifact; int8-per-row is a separate opt-in variant (`--int8`).
- **The full embedding pipeline** — `text → UTF-8 bytes → GPT-2 byte→cp table → regex pre-tokenizer → byte-level BPE (merge ranks) → ids → dedup cache lookup → token+pos embed (int8 per-row weights on SDOT-capable arm64, else F32) → N×(LN → MHA(no causal mask, no biases, scale=1/√head_dim) → residual → LN → GELU → residual) → LayerNorm → mean-pool → L2-normalize`
- **Int8 on arm64** — per-row `weight_scale` tensors, SDOT kernel, validated against the same fixture gate as F32.
- **True batches** — concat-batch forward, per-segment attention, bit-identical to singles (asserted 64/64 by the verify pipeline, and under ASan/UBSan).
- **Optional classify head** — an artifact may ship a `classify` block in `model.json` (`labels`, 2–16 classes); the `classify` op then runs the shipping forward path (L2-normalized pooled output → linear head, argmax + softmax). No new dependencies; absent head, the op answers with an error object.
- **Determinism** — same artifact + same input ⇒ same bytes out, always.

## What MikroInfer doesn't run

- **Not generative. Not a chat server. Not an LLM serving stack.** No sampling, no KV cache, no multi-model routing, no continuous batching, no tokenizer-as-service.
- **No x86_64 int8 (AVX2-VNNI).** x86 runs the F32 path; int8 kernels exist only for arm64 SDOT.
- **No fully static macOS binary** — Apple forbids it; libSystem is the one dylib. Linux is fully static (glibc `-static`, x86_64 and aarch64 cross).
- **Not audited.** Treat it like mikro — readable code and gated CI, not third-party review.
- **Not a general-purpose ML runtime.** It runs mikroinfer-format encoder artifacts, nothing else — no arbitrary safetensors models, no GPU kernels, no training.

## Verification & budgets

CI (`.github/workflows/ci.yml`) gates every push on: `make` + ASan/UBSan `make check` on `ubuntu-26.04` and `macos-15`, a static Linux artifact lane (x86_64 + aarch64 cross, static, stripped, version-checked, uploaded as workflow artifacts), then the budgets job enforces:

- **Engine LOC ≤ 2,500** (measured 2,283) · **Binary ≤ 150 KB** (measured ~85 KB; gate runs on macOS — the Linux binary is intentionally glibc-static) · **0 third-party includes** · **no network/escape-hatch syscalls** in `src/`.
- **Twin-diff vs MLX reference** — 64/64 fixtures, worst abs diff 3.185e-07 (F32); int8-per-row cosine ≥ 0.999852. Batch == singles bit-exact.
- **BPE** — 318/318 corpus strings + 600 fuzz strings vs HF `tokenizers`.
- **Labeled Gate-2 bench** — kNN-F1 0.6839 → 0.6839 across F32→int8 (recall@10 Δ −0.0021), inside the ≤1%/≤0.01 adoption gate; ARI −0.0137 (reported, not gated). Protocol: `scripts/check_bench_f1.py`; fixture: `tests/fixtures/bench.jsonl` (synthetic).

## Benchmarks

Apple M4 Pro, single thread, synthetic 64-line digest pool (first pass all-misses).

| | F32 | int8-per-row |
|---|---|---|
| Per encode (amortized warm) | ≈115 ms | ≈**19–26 ms** (≈4–6×) |
| `--bench=100 --json` (p50) | ≈115–155 ms | ≈**37 ms** |
| Batch of 64 | ≈same per encode | ≈same per encode |
| Cache (synthetic digest pool) | 66.7% hit | 66.7% hit |

## Design notes

- **GELU is exact erf**, not tanh — matches the MLX default and the training setup; erf passes the fixture gate at 3.2e-07, tanh does not.
- **The `tokenizers` crate double-maps**: its ByteLevel normalizer maps bytes→codepoints, then the BPE model byte-maps the UTF-8 bytes of *that* result again. The engine reproduces this exactly (e.g. ASCII space → `[Ä, ł]` → merged `Äł` = id 260 in this vocab). Getting this wrong is the classic byte-level BPE port failure.
- **Unicode tables** (`\p{L}`, `\p{N}`, `White_Space`) are generated from Python `unicodedata` 16.0.0 (`scripts/gen_unicode_tables.py`); contractions are case-sensitive.
- **int8-per-row is opt-in** (`scripts/export_artifact.py --int8`); F32 stays the default artifact.
- **Batch pads nothing** — segments are concatenated rows; attention is per-segment. Bit-identical to singles by construction. The architecture's additive `finfo(f32).min` padding mask is unused in v0.2.
- **Special tokens in input text** (a literal `<cls>`) are encoded as ordinary text, not recognized — same as most minimal BPE ports.
- **The dedup cache is per-process** (1024 entries, ~2 MB at d_model=512); a cold process starts empty. Identical text ⇒ identical vector; a cache hit skips the model entirely.
- **Which tokenizer an artifact carries is baked at export time** (`--tokenizer`, default `<molnos-eye>/models/tokenizer.json`). Export prints the tokenizer it baked; if it doesn't match the model's training tokenizer, classification and embedding quality degrade silently.

## What MikroInfer is not

- **Not a replacement for a vector database.** It produces embeddings; storage and kNN live elsewhere.
- **Not independently audited.** Trust comes from readable code and gated CI.
- **Not frozen.** The protocol is v0.1; the artifact format may gain ops.

## Layout

`src/` — the engine (`main.c` protocol · `json.c` self-contained parser · `sft.c` bounds-checked safetensors · `artifact.c` model.json/vocab/merges loader · `forward.c` int8 + F32 kernels + transformer · `bpe.c` tokenizer · `cache.c` LRU dedup · `unicode_ranges.inc`) · `tests/` — cross-check tools vs Python references · `scripts/` — artifact export, fixture generation/checkers, fuzz, three-way torch/MLX check.

## License

MIT — see [LICENSE](LICENSE). The models MikroInfer runs are separate artifacts under their own licenses; weights are never bundled into this repository.
