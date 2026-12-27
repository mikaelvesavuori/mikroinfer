# Positioning: tiny-vllm, and what "better and smaller" actually means here

Status: honest comparison, 2026-12-27. otkin unverifiable (no public match found) — excluded until identified.

## What tiny-vllm is

C++/CUDA educational-but-real inference engine (jmaczan), Llama 3.2 1B, safetensors loader, full decoder forward pass, KV cache, static + continuous batching, online/flash softmax, cuBLAS + CUDA kernels, one dep (`nlohmann/json`), Apache-2.0, 1.2k ⭐, GPU-first. It is a serving stack for *generating text*.

## mikroinfer is not trying to beat it at that

mikroinfer is an **encoder embedding engine** (MolnOS Eye / Eye Deft) for in-box ops intelligence. The comparison is therefore scoped-asymmetric by design.

## Where we are genuinely better

| Axis | tiny-vllm | mikroinfer |
|---|---|---|
| Dependencies | CUDA + cuBLAS + nlohmann/json | **0** (C11, libc) |
| Stack size | GBs (CUDA toolkit) | ~50–150 KB static binary |
| CPU reach | CUDA (+ROCm port) | x86_64 / aarch64 / arm64, Pi-class |
| Supply chain | big tree, course-grade | 2-file SBOM, MIT, hash-pinned |
| Correctness posture | own suite | golden fixtures (≤1e-4) + twin-diff vs MLX + CI |

## Where tiny-vllm is better (and we say so)

- General LLM serving: any GQA/llama-class model, decoder/generation, KV cache, GQA, batching/throughput on GPU.
- Maturity: thousands of users, course-grade polish.
- Speed on NVIDIA hardware.

## Enforced budgets (CI gates, not aspirations)

- Engine LOC ≤ 1,500 (wc -l src/*.c, checked in CI)
- Binary size ≤ 150 KB (`stat -c%s` in CI; fail above)
- Dependency count: 0 (CI fails on any `#include` outside C11 + libc headers)
- Twin-diff vs MLX reference: cosine similarity ≥ 0.999 on 64 golden fixtures

## Deliberate non-goals

Decoder/generation, KV cache, attention serving, GPU kernels, multi-model support, continuous batching, tokenizer-as-service. Anything needing those goes to tiny-vllm or vLLM; mikroinfer is the "smallest cloud runs real ML" tier, not the chat server tier.
