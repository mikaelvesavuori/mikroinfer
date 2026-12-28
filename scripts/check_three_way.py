#!/usr/bin/env python3
"""Three-way cross-check for mikroinfer: MLX reference (fixtures.json) vs
PyTorch port (torch_model.py, same safetensors bytes) vs the C engine.

This catches MLX-specific quirks (erf implementation, softmax details,
finfo masking) that a single-reference check could not. All three read the
same model.safetensors; no weights are converted.
"""

import argparse
import json
import math
import os
import subprocess
import sys

EYE_DIR = os.environ.get("MOLNOS_EYE_DIR", os.path.expanduser("~/Code/private/molnos-eye"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default="build/fixtures.json")
    ap.add_argument("--model", default="deft-v1.1", help="molnos-eye model dir name")
    ap.add_argument("--engine", default="build/mikroinfer")
    ap.add_argument("--engine-model", default="build/artifact-deft-v1.1")
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(EYE_DIR, "src"))
    import torch
    from eye.torch_model import EyeDeftTorch

    cfg = json.load(open(os.path.join(EYE_DIR, "models", args.model, "config.json")))
    torch_model = EyeDeftTorch.from_safetensors(
        os.path.join(EYE_DIR, "models", args.model, "eye-deft.safetensors"),
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
    )
    torch_model.eval()

    fixtures = json.load(open(args.fixtures, encoding="utf-8"))

    requests = "".join(
        json.dumps({"op": "embed", "ids": fx["ids"]}, separators=(",", ":")) + "\n"
        for fx in fixtures
    )
    proc = subprocess.run([args.engine, "--model", args.engine_model], input=requests,
                          capture_output=True, timeout=600, text=True)
    engine_lines = [l for l in proc.stdout.splitlines() if l.strip()]
    assert len(engine_lines) == len(fixtures)

    worst_torch_mlx = 0.0
    worst_torch_engine = 0.0
    worst_mlx_engine = 0.0
    for fx, line in zip(fixtures, engine_lines):
        ids = torch.tensor([fx["ids"]], dtype=torch.long)
        with torch.no_grad():
            vec = torch_model.encode(ids)[0].float().numpy()
        eng = json.loads(line)["vector"]
        mlx = fx["vector"]

        def maxabs(a, b):
            return max(abs(float(x) - float(y)) for x, y in zip(a, b))

        d_tm = maxabs(vec, mlx)
        d_te = maxabs(vec, eng)
        d_me = maxabs(mlx, eng)
        worst_torch_mlx = max(worst_torch_mlx, d_tm)
        worst_torch_engine = max(worst_torch_engine, d_te)
        worst_mlx_engine = max(worst_mlx_engine, d_me)

    print(f"torch vs MLX     worst max-abs-diff: {worst_torch_mlx:.3e}")
    print(f"torch vs engine  worst max-abs-diff: {worst_torch_engine:.3e}")
    print(f"MLX   vs engine  worst max-abs-diff: {worst_mlx_engine:.3e}")
    ok = max(worst_torch_mlx, worst_torch_engine, worst_mlx_engine) <= args.tol
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
