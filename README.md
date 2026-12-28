# MikroInfer

[![ci](https://github.com/mikaelvesavuori/mikroinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/mikaelvesavuori/mikroinfer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

**A zero-dependency, static C11 inference engine for transformer encoder artifacts — embeddings over a stdio JSONL protocol.**

---

- **Zero dependencies** — libc/POSIX only (CI-enforced), no runtime code loads anything after exec. One static binary on Linux, a regular ~85 KB Mach-O on macOS (libSystem is the one dylib).
- **One self-describing artifact** — safetensors + `model.json` + `vocab.json`/`merges.json`. No weights are bundled into this repository or binary; the models ship under their own licenses.
- **Measured parity, not asserted** — 64 golden fixtures vs the MLX reference: 64/64 match, F32 max abs diff **3.185e-07** (gate ≤ 1e-4). The int8-per-row artifact variant: worst abs diff **2.394e-03**, cosine ≥ 0.999852. Batched encode is **bit-identical to singles (64/64)**. BPE: **318/318** corpus strings vs HF `tokenizers`, plus 600 fuzz strings.
- **Fast where it counts** — int8-per-row weights on SDOT-capable arm64: **≈19–26 ms per encode** vs ≈115 ms for F32 (≈4–6×). Single-threaded, deterministic: same artifact + same input ⇒ bit-identical output.
- **Crash-only, child-shaped** — built to be spawned like a serverless/function child: supervised, rlimited, crash-only, gone with one command. Nothing about it requires a daemon you can't kill.
- **Honest receipts only** — Apple M4 Pro receipts exist (`mikroinfer --bench=100 --json`); **Pi 5 and x86_64: awaiting physical receipt, no claims implied.**

Most deployed "LLM" work is retrieval, not generation. MikroInfer does the embedding half of that, in a binary small enough to audit in an afternoon, and refuses everything else on purpose — it is not a chat server, never will be. It is the piece of an LLM you can ship in a cloud that fits on a Raspberry Pi.

Sibling of [mikro](https://github.com/mikaelvesavuori/mikro) (the JS runtime) and [mikrolit](https://github.com/mikaelvesavuori/mikrolit) (syntax highlighting). Built for — and first proven on — the MolnOS Eye encoder family, but the artifact format, protocol, kernels and tokenizer are model-agnostic; the Eye models are documented at [mikrosuite.com](https://mikrosuite.com).

## Quick start

> The first public release (**v0.2.0**) is cut from the first `v0.2.0` tag. Until then, clone and build from source — it takes seconds.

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

# point it at a mikroinfer artifact (reference exports: the sibling molnos-eye checkout)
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
| `embed` | `{"op":"embed","texts":["a","b"]}` | `{"op":"embed","vectors":[[…],…]}` — true batched forward, bit-identical to singles |

CLI: `mikroinfer [--model DIR] [--no-cache] [--bench[=N]] [--json]`. `--bench` emits machine-readable p50/p95/p99/max, batch-of-64 latency, platform/chip/ISA and cache hit rate (`--json` for receipts). Vectors print with `%.9g` (round-trips float32). The dedup cache is a per-process 1024-entry LRU keyed on length-prefixed text bytes; disable with `--no-cache`.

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

## What MikroInfer runs

- **Transformer encoder artifacts in the mikroinfer format** — the engine is parameterized by the artifact's `arch` fields (`d_model`, `n_layers`, `n_heads`, `max_len`, `vocab`, `family`), not hard-coded to specific model sizes, as long as they fit the format: pre-norm residual blocks, exact-erf GELU, bias-free MHA. The MolnOS Eye deft/ladder encoders are the reference exports; the engine itself is not tied to any one model. F32 is the default artifact; int8-per-row is a separate opt-in variant (`--int8`), never a silent downgrade.
- **The full embedding pipeline** — `text → UTF-8 bytes → GPT-2 byte→cp table → regex pre-tokenizer → byte-level BPE (merge ranks) → ids → dedup cache lookup → token+pos embed (int8 per-row weights on SDOT-capable arm64, else F32) → N×(LN → MHA(no causal mask, no biases, scale=1/√head_dim) → residual → LN → GELU → residual) → LayerNorm → mean-pool → L2-normalize`
- **Int8 on arm64** — per-row `weight_scale` tensors, SDOT kernel, validated against the same fixture gate as F32.
- **True batches** — concat-batch forward, per-segment attention, bit-identical to singles (asserted 64/64 by the verify pipeline, and under ASan/UBSan).
- **Determinism** — same artifact + same input ⇒ same bytes out, always.

## What MikroInfer doesn't run

- **Not generative. Not a chat server. Not an LLM serving stack.** No sampling, no KV cache, no multi-model routing, no continuous batching, no tokenizer-as-service — that market is occupied and well-filled.
- **No x86_64 int8 (AVX2-VNNI).** x86 runs the F32 path; int8 kernels exist only for arm64 SDOT. An x86 int8 receipt is awaited, not claimed.
- **No Pi 5 receipt yet.** All benchmark receipts are Apple-M4-Pro, single-threaded. No Pi or ARM-SBC throughput claim exists until one is measured on the hardware.
- **No full static macOS binary** — Apple forbids it; libSystem is the one dylib. Linux is fully static (glibc `-static`, x86_64 and aarch64 cross).
- **Not a floating-point “close enough” engine.** Parity claims are fixture-gated; if a future artifact fails the gate, it doesn't ship.
- **Not audited.** MikroInfer is not independently audited; treat it like mikro — not verified for production secrets, regulated data, or hostile multitenancy until a named 1.0.

## Verification & budgets

CI (`.github/workflows/ci.yml`) gates every push on: `make` + ASan/UBSan `make check` on `ubuntu-26.04` and `macos-26`, then the budgets job enforces:

- **Engine LOC ≤ 2,500** (measured 2,283; gate raised 500 → 1,650 → 2,200 → 2,500, each raise recorded) · **Binary ≤ 150 KB** (measured ~85 KB; gate runs on macOS — the Linux binary is intentionally glibc-static) · **0 third-party includes** (libc/POSIX/Apple-SIMD + first-party only, CI-enforced) · **No network/escape-hatch syscalls** (`socket`/`connect`/`curl` patterns rejected in `src/`).
- **Twin-diff vs MLX reference:** 64/64 fixtures, worst abs diff 3.185e-07 (F32); int8-per-row cosine ≥ 0.999852 / 2.394e-03 abs. Batch == singles bit-exact (64/64).
- **BPE:** 318/318 corpus strings + 600 fuzz strings vs HF `tokenizers`.
- **Gate-2 bench (labeled, variant-group disjoint from training):** kNN-F1 0.6839 → 0.6839 across F32→int8 (Δ +0.0000), recall@10 Δ −0.0021 — gate ≤ 1%/≤ 0.01, **PASS**. ARI dipped −0.0137 (reported, not gated; kNN/recall are the adoption criteria). Protocol implemented in `scripts/check_bench_f1.py`; labeled fixture at `tests/fixtures/bench.jsonl` (synthetic).

## Benchmarks

Measured on Apple M4 Pro (single thread, synthetic 64-line digest pool, first pass all-misses).

| | F32 | int8-per-row |
|---|---|---|
| Per encode (amortized warm) | ≈115 ms | ≈**19–26 ms** (≈4–6×) |
| `--bench=100 --json` receipt (p50) | ≈115–155 ms | ≈**37 ms** |
| Batch of 64 | ≈same per encode | ≈same per encode |
| Cache (synthetic digest pool) | 66.7% hit | 66.7% hit |

Pi 5 and x86_64: **awaiting physical receipt, no claims.**

## Design notes

- **GELU is exact erf**, not tanh — MLX's `nn.GELU()` default, and what the Eye models were trained with. (The molnos-eye spec doc says tanh; the code and both frameworks' defaults say erf, and the fixtures decide: erf matches at 3.2e-07.)
- **The `tokenizers` crate double-maps**: its ByteLevel normalizer maps bytes→codepoints, then the BPE model byte-maps the UTF-8 bytes of *that* result again. The engine reproduces this exactly (e.g. ASCII space → symbols `[Ä, ł]` → merged `Äł` = id 260 in this vocab). Getting this wrong is the classic byte-level BPE failure mode; found via the 318-string sweep vs the HF reference.
- **Unicode tables** (`\p{L}`, `\p{N}`, `White_Space`) are generated from Python `unicodedata` 16.0.0 (`scripts/gen_unicode_tables.py`); contractions are case-sensitive (verified empirically).
- **int8-per-row is opt-in**, exported via `scripts/export_artifact.py --int8`; F32 stays the default artifact. x86 int8 (AVX2-VNNI) kernels are not implemented.
- **Batch pads nothing** — segments are concatenated rows; attention is per-segment. Vector is bit-identical to singles by construction. The architecture's additive `finfo(f32).min` padding mask is unused in v0.2.
- **Special tokens in input text** (a literal `<cls>`) are encoded as ordinary text, not recognized — mirrors most minimal BPE ports.
- **The dedup cache is per-process** (1024 entries, ~2 MB at d_model=512); a cold daemon starts empty. Identical text ⇒ identical vector, always — cache hits skip the model entirely.
- **Retrieval quality** — on the labeled Gate-2 bench, int8 ≡ F32 within noise; ARI dipped −0.0137 and is reported, not gated.

## Roadmap

- [x] Safetensors reader (bounds-checked, CI-fuzzed, overlap + spec equation checks, FNV head/tail vs Python)
- [x] Blocked 16×16 micro-tile F32 matmul
- [x] LayerNorm + exact-erf GELU
- [x] Byte-level BPE (double-map, Unicode 16 tables, case-sensitive contractions)
- [x] Golden fixtures: 64 texts, max abs diff vs MLX ≤ 1e-4 (measured 3.185e-07)
- [x] int8 artifacts + per-row `weight_scale` + SDOT kernel (arm64); gate met; x86 VNNI awaited
- [x] Batched encode — bit-identical to singles (64/64)
- [x] `--bench [N] --json` receipts (M4 Pro; x86_64 + Pi 5 pending)
- [x] Dedup cache (FNV-1a-64 + length, 1024-entry LRU; 66.7% hit on synthetic pool)
- [x] kNN-F1 gate on the labeled Gate-2 bench — **MET** (`scripts/check_bench_f1.py`)
- [ ] Pi 5 receipt (single most valuable unverified claim)
- [ ] CI twin-gate job (fixtures vs MLX on every push)

## What MikroInfer is not

- **Not a general-purpose ML runtime.** It runs mikroinfer-format encoder artifacts, nothing else — no arbitrary safetensors models, no GPU kernels, no training.
- **Not a replacement for a vector database.** It produces embeddings; storage, indexing and kNN live elsewhere (pikodb and friends).
- **Not independently audited.** Like mikro, it earns trust through readable code and an aggressively gated CI, not through attestations that don't exist yet.
- **Not verified on Pi-class hardware.** Until an M4-Pro-grade receipt exists for a Pi 5, treat any small-hardware promise as aspiration, not measurement.
- **Not frozen.** The protocol is v0.1; the artifact format is v0.2-era and may gain ops.

## Layout

`src/` — the engine (`main.c` protocol · `json.c` self-contained parser · `sft.c` bounds-checked safetensors (mmap, F32/I8, header-validated incl. spec equation + overlap check) · `artifact.c` model.json/vocab/merges loader · `forward.c` int8 + F32 kernels + transformer · `bpe.c` tokenizer · `cache.c` LRU dedup · `unicode_ranges.inc` generated tables) · `tests/` — cross-check tools vs Python references · `scripts/` — artifact export, fixture generation/checkers, fuzz, three-way torch/MLX check.

## License

MIT — see [LICENSE](LICENSE). The models MikroInfer runs are separate artifacts under their own licenses; weights are never bundled into this repository.
