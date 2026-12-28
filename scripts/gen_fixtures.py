#!/usr/bin/env python3
"""Generate golden fixtures for mikroinfer from the MLX reference model.

Writes build/fixtures.json: 64 texts, each with the exact token ids produced
by the HuggingFace tokenizers stack (the artifact tokenizer) and the
L2-normalized mean-pooled embedding produced by the MLX EyeDeft reference.

Determinism: corpus sample picks every k-th line — no RNG.
Uses molnos-eye's .venv (mlx + tokenizers). Never modifies molnos-eye.
"""

import argparse
import json
import os
import sys

EYE_DIR = os.environ.get("MOLNOS_EYE_DIR", os.path.expanduser("~/Code/private/molnos-eye"))

EDGE_CASES = [
    "disk usage 71% on /var/lib/molnos",
    "2026-12-27T07:33:12Z [ERROR] sites.web: connection refused host=webhooks.example.com retries=3",
    "café naïve façade — em-dash and ümläuts and ñ",
    "emoji probe 🚀🔥 and 中文字符 mixed with ascii",
    "multiple   spaces\tand\ttabs  inside",
    "'s contraction isn't it — 'll won't d've seen it",
    "price 19.99 + 1000000 = 1000019.99 math digits 1234567890",
    "trailing punctuation!!! slashes??? commas,,,, mixed... dots",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deft-v1.1")
    ap.add_argument("--out", default="build/fixtures.json")
    ap.add_argument("--n-corpus", type=int, default=56)
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(EYE_DIR, "src"))

    import mlx.core as mx
    from eye.model import EyeDeft
    from tokenizers import Tokenizer
    import numpy as np

    cfg_path = os.path.join(EYE_DIR, "models", args.model, "config.json")
    st_path = os.path.join(EYE_DIR, "models", args.model, "eye-deft.safetensors")
    with open(cfg_path) as f:
        cfg = json.load(f)

    model = EyeDeft(
        vocab_size=cfg["vocab_size"],
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        max_len=cfg["max_len"],
        dropout=0.0,
    )
    model.load_weights(st_path, strict=True)
    model.eval()

    tok = Tokenizer.from_file(os.path.join(EYE_DIR, "models", "tokenizer.json"))

    corpus_path = os.path.join(EYE_DIR, "data", "corpus.txt")
    with open(corpus_path, encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]

    k = max(1, len(lines) // args.n_corpus)
    texts = [lines[i * k] for i in range(args.n_corpus)] + EDGE_CASES
    assert len(texts) == 64, len(texts)

    fixtures = []
    for i, text in enumerate(texts):
        enc = tok.encode(text)
        ids = enc.ids
        assert len(ids) <= cfg["max_len"], f"fixture {i} too long: {len(ids)} ids"
        ids_mx = mx.array([ids], dtype=mx.int32)
        vec = model.encode(ids_mx)[0]
        vec = np.asarray(vec, dtype=np.float32)
        fixtures.append({
            "i": i,
            "text": text,
            "ids": ids,
            "vector": [float(x) for x in vec],
        })
        print(f"fixture {i:2d}: {len(ids):4d} ids  {text[:60]!r}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(fixtures, f, ensure_ascii=False)
    print(f"\nwrote {len(fixtures)} fixtures to {args.out}")


if __name__ == "__main__":
    main()
