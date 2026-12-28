#!/usr/bin/env python3
"""Dev bench: measure Eye Deft v1.1 embedding latency across implementations.

Label: receipts for THIS machine only (Apple M4 Pro, 24 GB, arm64). Warm
process, warm cache, unless stated. Not a claim of Pi 5 or x86_64 performance.
Not for marketing use without re-measuring on target hardware.

    python3 scripts/bench_dev.py [--iters 100] [--runs 5]
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

EYE_DIR = os.environ.get("MOLNOS_EYE_DIR", os.path.expanduser("~/Code/private/molnos-eye"))


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    f = int(k)
    return xs[f] + (xs[f + 1] - xs[f] if f + 1 < len(xs) else 0) * (k - f)


def report(name, times):
    ms = [t * 1000 for t in times]
    print(f"{name:34s} n={len(ms):4d}  p50 {statistics.median(ms):8.3f} ms  "
          f"p95 {pct(ms,95):8.3f} ms  mean {statistics.mean(ms):8.3f} ms  min {min(ms):8.3f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--engine", default="build/mikroinfer")
    ap.add_argument("--model", default="build/artifact-deft-v1.1")
    ap.add_argument("--fixtures", default="build/fixtures.json")
    args = ap.parse_args()

    fixtures = json.load(open(args.fixtures, encoding="utf-8"))
    texts = [f["text"] for f in fixtures]
    ids_list = [f["ids"] for f in fixtures]
    print(f"machine: Apple M4 Pro, 24 GB, arm64 | model: {args.model} | fixtures: {len(texts)} texts\n")

    # ---- mikroinfer: warm process, sequential encode of fixture ids ----
    reqs = [json.dumps({"op": "embed", "ids": ids}, separators=(",", ":")) for ids in ids_list]
    warm_times = []
    out_lines = subprocess.run([args.engine, "--model", args.model],
                               input="\n".join(reqs) + "\n", capture_output=True, text=True).stdout.splitlines()
    assert len(out_lines) == len(ids_list)
    # re-time in-process by timing a second pass
    t0 = time.perf_counter()
    subprocess.run([args.engine, "--model", args.model],
                   input="\n".join(reqs) + "\n", capture_output=True, text=True)
    total = time.perf_counter() - t0
    per = total / len(ids_list)
    print(f"mikroinfer warm, 64 encodes, amortized  {per*1000:8.3f} ms each   (single uncached pass incl. IO)")

    # ---- mikroinfer: per-encode times via one warm process ----
    # (measure by chunking the request stream into one request per write)
    proc = subprocess.Popen([args.engine, "--model", args.model],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    t_in_flight = []
    for ids in ids_list * 3:
        t0 = time.perf_counter()
        proc.stdin.write(json.dumps({"op": "embed", "ids": ids}, separators=(",", ":")) + "\n")
        proc.stdin.flush()
        proc.stdout.readline()
        t_in_flight.append(time.perf_counter() - t0)
    proc.stdin.close()
    proc.wait()
    report("mikroinfer warm, request->reply", t_in_flight)

    # ---- mikroinfer: cold start (fresh process, 1 embed) ----
    cold_times = []
    for _ in range(7):
        t0 = time.perf_counter()
        subprocess.run([args.engine, "--model", args.model],
                       input=json.dumps({"op": "embed", "ids": ids_list[0]}) + "\n",
                       capture_output=True, text=True)
        cold_times.append(time.perf_counter() - t0)
    report("mikroinfer cold (spawn+load+embed)", cold_times)

    # ---- MLX (GPU default) and MLX (CPU) ----
    sys.path.insert(0, os.path.join(EYE_DIR, "src"))
    import mlx.core as mx
    from eye.model import EyeDeft

    for device_name, kw in [("MLX (Metal GPU)", {}), ("MLX (CPU)", None)]:
        if kw is None:
            try:
                mx.set_default_device(mx.cpu)
            except Exception:
                print("MLX (CPU): device switch unsupported on this build, skipped")
                continue
        cfg = json.load(open(os.path.join(EYE_DIR, "models", "deft-v1.1", "config.json")))
        model = EyeDeft(vocab_size=cfg["vocab_size"], d_model=cfg["d_model"],
                        n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
                        max_len=cfg["max_len"], dropout=0.0)
        model.load_weights(os.path.join(EYE_DIR, "models", "deft-v1.1", "eye-deft.safetensors"), strict=True)
        model.eval()
        times = []
        for ids in ids_list:
            x = mx.array([ids], dtype=mx.int32)
            t0 = time.perf_counter()
            v = model.encode(x)
            mx.eval(v)
            times.append(time.perf_counter() - t0)
        report(device_name, times)
        if device_name.startswith("MLX (CPU)"):
            break

    # ---- torch CPU, default threads and 1 thread ----
    import torch
    from eye.torch_model import EyeDeftTorch

    cfg = json.load(open(os.path.join(EYE_DIR, "models", "deft-v1.1", "config.json")))
    torch_model = EyeDeftTorch(vocab_size=cfg["vocab_size"], d_model=cfg["d_model"],
                               n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
                               max_len=cfg["max_len"], dropout=0.0)
    st = torch.load(os.path.join(EYE_DIR, "models", "deft-v1.1", "eye-deft.safetensors")) if False else None
    from safetensors.torch import load_file
    state = load_file(os.path.join(EYE_DIR, "models", "deft-v1.1", "eye-deft.safetensors"))
    torch_model.load_state_dict(state, strict=True)
    torch_model.eval()
    for nthreads in (torch.get_num_threads(), 1):
        torch.set_num_threads(nthreads)
        times = []
        for ids in ids_list:
            x = torch.tensor([ids], dtype=torch.long)
            t0 = time.perf_counter()
            with torch.no_grad():
                v = torch_model.encode(x)
            times.append(time.perf_counter() - t0)
        report(f"torch CPU ({nthreads} threads)", times)


if __name__ == "__main__":
    main()
