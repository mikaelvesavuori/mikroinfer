#!/usr/bin/env python3
"""Export a molnos-eye training output directory into the mikroinfer artifact
layout specified in molnos-eye/docs/ARTIFACT-FORMAT.md:

    <out>/model.json          (format mikroinfer, formatVersion 0)
    <out>/model.safetensors   (hardlinked when possible)
    <out>/vocab.json          (token -> id, flat object)
    <out>/merges.json         (list of [left, right] pairs, rank order)

Usage:
    export_artifact.py --model deft-v1.1 --out build/artifact-deft-v1.1 \
        [--version 1.1.0] [--safetensors PATH]

Reads:  <molnos-eye>/models/<model>/{config.json, metrics.json, eye-deft.safetensors}
        <molnos-eye>/models/tokenizer.json
Writes: <out>/{model.json, model.safetensors, vocab.json, merges.json}
Never modifies the source files.
"""

import argparse
import json
import os
import sys

EYE_DIR = os.environ.get("MOLNOS_EYE_DIR", os.path.expanduser("~/Code/private/molnos-eye"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deft-v1.1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default=None, help="artifact version (default: <model>)")
    ap.add_argument("--int8", action="store_true",
                    help="emit an int8-per-row quantized artifact (matmul weights only; "
                         "embeddings and norms stay F32; per-row weight_scale tensors)")
    ap.add_argument("--tokenizer", default=None,
                    help="path to tokenizer.json (default: <eye>/models/tokenizer.json)")
    ap.add_argument("--with-head", action="store_true",
                    help="append models/<model>/head.safetensors as classify.head.{weight,bias} "
                         "and declare classify.labels in model.json (from metrics.json). "
                         "Head tensors stay F32 in both exports.")
    args = ap.parse_args()

    src_dir = os.path.join(EYE_DIR, "models", args.model)
    cfg_path = os.path.join(src_dir, "config.json")
    st_path = os.path.join(src_dir, "eye-deft.safetensors")
    tok_path = args.tokenizer or os.path.join(EYE_DIR, "models", "tokenizer.json")
    if not args.tokenizer and args.model.startswith("sup"):
        sys.exit("sup-* models were trained with a dedicated tokenizer "
                 "(models/tokenizer-sup*.json), not models/tokenizer.json. "
                 "Pass --tokenizer explicitly — the artifact bakes its vocab/merges "
                 "and silently runs the wrong tokenizer otherwise.")
    for p in (cfg_path, st_path, tok_path):
        if not os.path.exists(p):
            sys.exit(f"missing source: {p}")

    with open(cfg_path) as f:
        cfg = json.load(f)
    with open(tok_path) as f:
        tok = json.load(f)

    d_model = int(cfg["d_model"])
    metrics_path = os.path.join(src_dir, "metrics.json")
    metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)

    os.makedirs(args.out, exist_ok=True)

    dst_st = os.path.join(args.out, "model.safetensors")
    if os.path.exists(dst_st):
        os.remove(dst_st)
    try:
        os.link(st_path, dst_st)
    except OSError:
        import shutil
        shutil.copy2(st_path, dst_st)

    head = None
    if args.with_head:
        head_src = os.path.join(src_dir, "head.safetensors")
        if not os.path.exists(head_src):
            sys.exit(f"--with-head set but missing {head_src}")
        from safetensors.numpy import load_file as np_load, save_file as np_save
        enc = np_load(dst_st)
        hd = np_load(head_src)
        if "weight" not in hd or "bias" not in hd:
            sys.exit("head.safetensors must contain weight and bias")
        enc["classify.head.weight"] = hd["weight"].astype("float32")
        enc["classify.head.bias"] = hd["bias"].astype("float32")
        np_save(enc, dst_st)
        head = {"labels_loaded": True}

    vocab = tok["model"]["vocab"]
    merges = tok["model"]["merges"]
    if merges and isinstance(merges[0], str):  # "a b" string form
        merges = [m.split(" ", 1) for m in merges]
    with open(os.path.join(args.out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(args.out, "merges.json"), "w", encoding="utf-8") as f:
        json.dump(merges, f, ensure_ascii=False, separators=(",", ":"))

    with open(st_path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))

    tensors = {
        k: {"shape": v["shape"], "dtype": v["dtype"]}
        for k, v in header.items()
        if k != "__metadata__"
    }

    quantization = None
    if args.int8:
        import numpy as np
        from safetensors.numpy import save_file

        file_bytes = open(st_path, "rb").read()
        data_base = 8 + header_len
        SCALE_SUFFIX = "_scale"
        MATMUL_2D = (
            ".attn.query_proj.weight", ".attn.key_proj.weight", ".attn.value_proj.weight",
            ".attn.out_proj.weight", ".ff.layers.0.weight", ".ff.layers.3.weight",
        )
        keep = {}
        for k, v in header.items():
            if k == "__metadata__":
                continue
            shape = v["shape"]
            begin, end = v["data_offsets"]
            f32 = np.frombuffer(file_bytes[data_base + begin : data_base + end], dtype=np.float32).reshape(shape)
            if any(k.endswith(s) for s in MATMUL_2D) and len(shape) == 2:
                scales = np.max(np.abs(f32), axis=1, keepdims=True) / 127.0
                scales[scales == 0] = 1.0
                q = np.round(f32 / scales).clip(-127, 127).astype(np.int8)
                keep[k] = q
                keep[k + SCALE_SUFFIX] = scales.astype(np.float32)
                tensors[k] = {"shape": shape, "dtype": "I8"}
                tensors[k + SCALE_SUFFIX] = {"shape": [shape[0], 1], "dtype": "F32"}
            else:
                keep[k] = f32
        if args.with_head:
            from safetensors.numpy import load_file as np_load
            head_src = os.path.join(src_dir, "head.safetensors")
            if not os.path.exists(head_src):
                sys.exit(f"--with-head set but missing {head_src}")
            hd = np_load(head_src)
            keep["classify.head.weight"] = hd["weight"].astype("float32")
            keep["classify.head.bias"] = hd["bias"].astype("float32")
        dst_st = os.path.join(args.out, "model.safetensors")
        if os.path.exists(dst_st):
            os.remove(dst_st)
        save_file(keep, dst_st)
        quantization = {"scheme": "int8-per-row", "scaleTensors": True}

    classify = None
    if args.with_head:
        labels = metrics.get("labels") if isinstance(metrics, dict) else None
        if not labels:
            sys.exit("--with-head requires metrics.json to carry a labels array")
        classify = {"labels": labels}
    model_json = {
        "format": "mikroinfer",
        "formatVersion": 0,
        "version": args.version or args.model,
        "arch": {
            "family": cfg.get("arch", "EyeDeft"),
            "d_model": d_model,
            "n_layers": int(cfg["n_layers"]),
            "n_heads": int(cfg["n_heads"]),
            "max_len": int(cfg["max_len"]),
            "vocab": int(cfg["vocab_size"]),
        },
        "license": "MIT",
        "bench": {
            "kNN_F1": metrics.get("knn_macro_f1"),
            "recall@10": (metrics.get("recall") or {}).get("10"),
        },
        "tensors": tensors,
    }
    if quantization:
        model_json["quantization"] = quantization
    if classify:
        model_json["classify"] = classify
    with open(os.path.join(args.out, "model.json"), "w", encoding="utf-8") as f:
        json.dump(model_json, f, ensure_ascii=False, indent=2)

    print(f"tokenizer: {tok_path} (baked into the artifact)")
    print(f"exported {args.model} -> {args.out}")
    print(f"  tensors: {len(tensors)}  vocab: {len(vocab)}  merges: {len(merges)}")


if __name__ == "__main__":
    import struct
    main()
