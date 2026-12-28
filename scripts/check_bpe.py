#!/usr/bin/env python3
"""Compare mikroinfer's `tokenize` op against the HuggingFace tokenizers stack
(models/tokenizer.json) on corpus lines and adversarial edge cases.

Exits 0 iff every compared string produces identical ids.
Uses molnos-eye's .venv python (has the tokenizers package).
"""

import argparse
import json
import os
import subprocess
import sys

EYE_DIR = os.environ.get("MOLNOS_EYE_DIR", os.path.expanduser("~/Code/private/molnos-eye"))

EDGE_CASES = [
    "",
    " ",
    "  ",
    "\t\n\r",
    "don't STOP 'Don't'",
    "I’m — em-dash… ellipsis",
    "tabs\tand\tnewlines\nand\r\nreturns",
    "naïve façade Ą Ł żółć",
    "emoji 🚀🔥👩🏽‍💻 and 中文字符 日本語 한국어",
    "mixed ASCII + ørred — 2026-12-27T07:33:12Z",
    "price 19.99 + 1000000 = 1e6? math 3.14159 digits 0123456789",
    "specials !@#$%^&*()_+-=[]{}|;:'\\\",.<>/?`~",
    "state machines: RUNNING → HALTED → DEGRADED",
    "100% CPU on /var/lib — retry 3/10 (attempt #4)",
    "   leading and trailing   spaces   ",
    "UPPERCASE LOWERCASE MixedCase camelCase snake_case kebab-case",
    "multiple—dashes–and—em—dashes",
    "quotes \"double\" and 'single' and `backticks`",
]


def ids_match(hf, c, model_max_len=256):
    """BPE is prefix-deterministic: the engine truncates content to
    model_max_len - 2 ids (the model cannot consume more), while the HF
    tokenizer.json truncation allows 512. Beyond-boundary ids are expected
    to differ; the shared prefix must be identical."""
    if len(hf) == len(c):
        return hf == c
    budget = model_max_len - 2
    expected = [hf[0]] + hf[1:1 + budget] + [hf[-1]]
    return c == expected

def hf_ids(tok, text):
    return tok.encode(text).ids


def engine_ids(engine, model, text):
    req = json.dumps({"op": "tokenize", "text": text}, ensure_ascii=False) + "\n"
    out = subprocess.run([engine, "--model", model], input=req,
                         capture_output=True, text=True, timeout=30).stdout
    return json.loads(out).get("ids")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="build/mikroinfer")
    ap.add_argument("--model", default="build/artifact-deft-v1.1")
    ap.add_argument("--n-corpus", type=int, default=300)
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(EYE_DIR, "src"))
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(EYE_DIR, "models", "tokenizer.json"))

    with open(os.path.join(EYE_DIR, "data", "corpus.txt"), encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    k = max(1, len(lines) // args.n_corpus)
    corpus = [lines[i * k] for i in range(args.n_corpus)]
    cases = corpus + EDGE_CASES

    total = 0
    mism = 0
    for s in cases:
        total += 1
        a = hf_ids(tok, s)
        b = engine_ids(args.engine, args.model, s)
        if not ids_match(a, b):
            mism += 1
            print(f"MISMATCH {s[:60]!r}\n  hf: {a}\n  c : {b}")
            if mism >= 10:
                break
    print(f"\n{total - mism}/{total} match ({mism} mismatches)")
    sys.exit(1 if mism else 0)


if __name__ == "__main__":
    main()
