#!/usr/bin/env python3
"""Seeded randomized BPE fuzz: engine vs HuggingFace tokenizers.

Samples N strings from an adversarial alphabet (ASCII, Latin-1 supplement
incl. NBSP, Latin Extended-A (Polish), general punctuation, CJK, a few emoji,
newlines/tabs/CRLF, runs of repeated chars) and requires identical ids.
Deterministic given --seed.
"""

import argparse
import json
import os
import random
import subprocess
import sys

EYE_DIR = os.environ.get("MOLNOS_EYE_DIR", os.path.expanduser("~/Code/private/molnos-eye"))

ALPHABET = (
    list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    + list(" \t\r\n")
    + list("!@#$%^&*()-_=+[]{}|;:'\",.<>/?`~\\")
    + [chr(c) for c in range(0xA0, 0x100)]        # NBSP..ÿ
    + [chr(c) for c in range(0x100, 0x180)]       # Latin Extended-A
    + list("—–…«»„“”øåæéñü")
    + list("中文字符日本語한국어")
    + list("🚀🔥👩🏽\u200d💻")
)
REPEAT_CHUNKS = ["aaaaaaaa", "          ", "------", "éééé", "000000", "ĄĄĄĄ"]


def ids_match(hf, c, model_max_len=256):
    """Prefix-deterministic comparison (engine truncates content to
    model_max_len - 2; HF tokenizer.json allows 512)."""
    if len(hf) == len(c):
        return hf == c
    budget = model_max_len - 2
    expected = [hf[0]] + hf[1:1 + budget] + [hf[-1]]
    return c == expected

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="build/mikroinfer")
    ap.add_argument("--model", default="build/artifact-deft-v1.1")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(EYE_DIR, "src"))
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(EYE_DIR, "models", "tokenizer.json"))

    rng = random.Random(args.seed)
    cases = []
    for _ in range(args.n):
        kind = rng.random()
        if kind < 0.25:            # mostly ASCII-ish log lines
            s = "".join(rng.choice(ALPHABET[:80]) for _ in range(rng.randrange(0, 80)))
        elif kind < 0.55:          # full alphabet free-for-all
            s = "".join(rng.choice(ALPHABET) for _ in range(rng.randrange(0, 60)))
        elif kind < 0.75:          # repeated chunks (BPE merge stress)
            s = "".join(rng.choice(REPEAT_CHUNKS) for _ in range(rng.randrange(1, 8)))
        else:                      # mixed with newlines/tabs
            s = "".join(rng.choice(ALPHABET) for _ in range(rng.randrange(5, 100)))
            s = s.replace(" ", rng.choice(["\n", "\t", "\r\n", "  "]), 1)
        cases.append(s)

    total = mism = 0
    for s in cases:
        total += 1
        a = tok.encode(s).ids
        req = json.dumps({"op": "tokenize", "text": s}, ensure_ascii=False) + "\n"
        out = subprocess.run([args.engine, "--model", args.model], input=req,
                             capture_output=True, text=True, timeout=30).stdout
        try:
            b = json.loads(out).get("ids")
        except json.JSONDecodeError:
            b = None
        if not ids_match(a, b):
            mism += 1
            print(f"MISMATCH {s[:70]!r}\n  hf: {a}\n  c : {b}")
            if mism >= 10:
                break
    print(f"\n{total - mism}/{total} fuzz cases match ({mism} mismatches), seed={args.seed}")
    sys.exit(1 if mism else 0)


if __name__ == "__main__":
    main()
