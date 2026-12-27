# mikroinfer

A zero-dependency, static C11 inference engine for our own artifact format — the sibling engine to [mikro](https://mikrosuite.com) for the MolnOS Eye family of models.

**Status:** v0.0.0 scaffold. The engine does not do inference yet. What exists: build system, CI, and the stdio JSONL protocol skeleton. What is coming: safetensors reader, matmul/activation kernels, BPE, golden fixtures vs the MLX reference.

## Philosophy

Same discipline as mikro: **no dependencies, no runtime you don't ship, no network, no telemetry.** One static binary that reads self-describing artifacts (safetensors + `model.json` + `vocab.json`/`merges.json`) and answers over stdio JSONL — one object per line in, one object per line out. MolnOS spawns it exactly like a function child: crash-only, supervised, rlimited, gone with one command.

## Protocol (v0 sketch)

Request (one line, stdin):

```json
{"op": "embed", "text": "disk usage 71% on /var/lib/molnos"}
```

Response (one line, stdout):

```json
{"op": "embed", "vector": [0.031, -0.221, "…"], "model": "eye-deft-v1.1"}
```

Everything else is an error object: `{"op": "error", "message": "…"}`.

## Roadmap

- [ ] Safetensors reader (bounds-checked, CI-fuzzed)
- [ ] Blocked int8/F32 matmul (NEON/AVX2 SDOT paths behind `#ifdef`)
- [ ] LayerNorm + GELU (tanh approx, matches MLX constants)
- [ ] Byte-level BPE (GPT-2-style bytes↔unicode table)
- [ ] Golden fixtures: 64 texts, max-abs-diff vs MLX reference ≤ 1e-4
- [ ] int8 artifacts + `weight_scale` tensors
- [ ] Public benchmark on M-series + x86_64 + a Pi 5

## Constraints

- C11, `-Wall -Wextra -Werror`, ASan/UBSan in CI
- No heap allocation in the hot path beyond preallocated scratch
- No async, no FFI, no dynamic loading, no globals
- Deterministic: same artifact + same input ⇒ bit-identical output (and a twin-diff test to prove it)

## Layout

`src/` — the engine · `tests/` — fixtures and harness · `docs/` — design notes · `build/` — output (gitignored)

## License

MIT (same as mikro). The Eye models it will eventually run are separate artifacts under their own licenses — weights are not code and are never bundled into this repository.

## Philosophy vs. prior art

See `docs/POSITIONING.md`. Short version: tiny-vllm is a general LLM serving stack in C++/CUDA — bigger problem, bigger stack. mikroinfer is encoder-embeddings inference with **zero dependencies**, a ≤150 KB binary, CPU-first reach, and a correctness gate (twin-diff vs the MLX reference). We are deliberately not a chat server; we are the part of an LLM you can ship in a cloud that fits on a Raspberry Pi.
