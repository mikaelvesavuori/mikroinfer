#!/usr/bin/env python3
"""End-to-end check: fixture texts -> mikroinfer (text op) -> vectors,
compared against the MLX reference vectors in build/fixtures.json.
This validates the whole pipeline (BPE + transformer), not just the kernel.
Exit 0 iff every fixture is within tolerance.
"""

import argparse
import json
import math
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default="build/fixtures.json")
    ap.add_argument("--engine", default="build/mikroinfer")
    ap.add_argument("--model", default="build/artifact-deft-v1.1")
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()

    with open(args.fixtures, encoding="utf-8") as f:
        fixtures = json.load(f)

    requests = "".join(
        json.dumps({"op": "embed", "text": fx["text"]}, ensure_ascii=False, separators=(",", ":")) + "\n"
        for fx in fixtures
    )
    proc = subprocess.run([args.engine, "--model", args.model], input=requests,
                          capture_output=True, timeout=600, text=True)
    lines = [l for l in proc.stdout.splitlines() if l.strip()]
    if len(lines) != len(fixtures):
        print(f"expected {len(fixtures)} responses, got {len(lines)}", file=sys.stderr)
        print(proc.stdout[:2000], file=sys.stderr)
        sys.exit(2)

    worst = 0.0
    failures = []
    for fx, line in zip(fixtures, lines):
        resp = json.loads(line)
        if resp.get("op") != "embed":
            print(f"fixture {fx['i']}: engine error: {resp}", file=sys.stderr)
            failures.append(fx["i"])
            continue
        got, exp = resp["vector"], fx["vector"]
        max_abs = max(abs(g - e) for g, e in zip(got, exp))
        worst = max(worst, max_abs)
        flag = "" if max_abs <= args.tol else "  FAIL"
        print(f"fixture {fx['i']:2d}: max-abs-diff {max_abs:.3e}{flag}")
        if max_abs > args.tol:
            failures.append(fx["i"])

    print()
    print(f"worst max-abs-diff: {worst:.3e}")
    if failures:
        print(f"FAIL: {len(failures)} fixture(s): {failures}")
        sys.exit(1)
    print(f"PASS: all {len(fixtures)} fixtures within {args.tol:g} (text pipeline)")


if __name__ == "__main__":
    main()
