#!/usr/bin/env python3
"""Gate-2 int8-vs-F32 certification for Eye Deft artifacts.

Uses molnos-eye's own labeled bench (tests/fixtures/bench.jsonl — 480 items,
8 archetypes x 60, variant-group split, construction-disjoint from training)
and the exact evalutil.py protocol:

  * kNN reference: first 2000 train-split incidents rendered with
    view_seed=3, labels = archetype (same as train.py / torch_train.py)
  * kNN-F1 macro, k=5, cosine
  * Recall@1/5/10, cosine, diagonal of q@g^T is the positive
  * ARI (AgglomerativeClustering, n_clusters=8) on gallery embeddings

Both engine runs use the SAME mikroinfer binary and SAME BPE; only the
artifact differs (F32 vs int8-per-row). Vectors are exchanged over stdio
with %.9g float round-trip (exact for float32).

Gate (adopt int8): knn_macro_f1 within 1% of F32 AND recall@10 delta <= 0.01.
If it fails, F32 ships. Nothing else is a pass condition.

Needs the sibling molnos-eye checkout (MOLNOS_EYE_DIR, default
~/Code/private/molnos-eye) for train.jsonl and the split/render code.
Run with the molnos-eye venv python (numpy + sklearn).
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

EYE_DIR = os.environ.get("MOLNOS_EYE_DIR", os.path.expanduser("~/Code/private/molnos-eye"))
sys.path.insert(0, os.path.join(EYE_DIR, "src"))

from eye.dataset import load_incidents, split_incidents  # noqa: E402
from eye.generator import render_incident  # noqa: E402

BENCH = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures", "bench.jsonl")


def embed_all(engine: str, model: str, texts: list[str], label: str) -> np.ndarray:
    reqs = "".join(
        json.dumps({"op": "embed", "text": t}, separators=(",", ":")) + "\n" for t in texts
    )
    t0 = time.perf_counter()
    out = subprocess.run([engine, "--model", model], input=reqs,
                         capture_output=True, text=True, check=True).stdout
    dt = time.perf_counter() - t0
    vecs = [json.loads(line)["vector"] for line in out.splitlines() if line.strip()]
    assert len(vecs) == len(texts), f"{label}: expected {len(texts)} vectors, got {len(vecs)}"
    v = np.array(vecs, dtype=np.float32)
    print(f"  {label}: {v.shape[0]} embeddings in {dt:.1f}s ({dt/len(texts)*1000:.1f} ms/embed amortized)")
    return v


def metrics(ref_emb, ref_labels, q_emb, g_emb, g_labels):
    sim = (q_emb.astype(np.float64) @ g_emb.astype(np.float64).T)
    recall = {}
    order = np.argsort(-sim, axis=1)
    for k in (1, 5, 10):
        recall[k] = float(np.mean([i in order[i, :k] for i in range(sim.shape[0])]))

    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score, f1_score
    from sklearn.neighbors import KNeighborsClassifier

    clf = KNeighborsClassifier(n_neighbors=5, metric="cosine")
    clf.fit(ref_emb, ref_labels)
    pred = clf.predict(g_emb)
    f1 = float(f1_score(g_labels, pred, average="macro"))
    ari = float(adjusted_rand_score(g_labels, AgglomerativeClustering(n_clusters=8).fit_predict(g_emb)))
    return {"recall@1": recall[1], "recall@5": recall[5], "recall@10": recall[10],
            "knn_macro_f1": f1, "ari": ari}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="build/mikroinfer")
    ap.add_argument("--f32", default="build/artifact-deft-v1.1")
    ap.add_argument("--int8", default="build/artifact-deft-v1.1-int8")
    ap.add_argument("--train", default=os.path.join(EYE_DIR, "data", "train.jsonl"))
    ap.add_argument("--json", action="store_true", help="print machine-readable result line")
    args = ap.parse_args()

    incidents = load_incidents(args.train)
    train = split_incidents(incidents).train
    ref = train[:2000]
    ref_texts = [render_incident(inc, view_seed=3) for inc in ref]
    ref_labels = [inc.archetype for inc in ref]
    print(f"reference: {len(ref_texts)} train renders (view_seed=3), {len(set(ref_labels))} archetypes")

    items = [json.loads(l) for l in open(BENCH, encoding="utf-8") if l.strip()]
    q_texts = [i["query"] for i in items]
    g_texts = [i["gallery"] for i in items]
    g_labels = [i["incident"]["archetype"] for i in items]
    print(f"bench: {len(items)} items ({len(set(g_labels))} archetypes), variant-group disjoint from train\n")

    results = {}
    for tag, model in [("f32", args.f32), ("int8", args.int8)]:
        print(f"[{tag}] {model}")
        ref_emb = embed_all(args.engine, model, ref_texts, "reference")
        q_emb = embed_all(args.engine, model, q_texts, "query")
        g_emb = embed_all(args.engine, model, g_texts, "gallery")
        results[tag] = metrics(ref_emb, ref_labels, q_emb, g_emb, g_labels)
        print(f"  {results[tag]}\n")

    f, i = results["f32"], results["int8"]
    d_f1 = i["knn_macro_f1"] - f["knn_macro_f1"]
    d_r10 = i["recall@10"] - f["recall@10"]
    print("=== int8 vs F32 (same binary, same BPE, only numeric path differs) ===")
    for k in ("knn_macro_f1", "recall@1", "recall@5", "recall@10", "ari"):
        print(f"  {k:14s} f32={f[k]:.4f}  int8={i[k]:.4f}  delta={i[k]-f[k]:+.4f}")

    f1_ok = abs(d_f1) <= 0.01 or d_f1 >= 0
    r10_ok = abs(d_r10) <= 0.01 or d_r10 >= 0
    verdict = "PASS — int8 stays adoptable" if (f1_ok and r10_ok) else "FAIL — F32 ships"
    print(f"\nkNN-F1 delta {d_f1:+.4f} (gate 1%) · recall@10 delta {d_r10:+.4f} (gate 0.01)\n{verdict}")

    if args.json:
        print("{\"op\":\"bench-f1\",\"f32\":" + json.dumps(f) +
              ",\"int8\":" + json.dumps(i) +
              ",\"delta_knn_macro_f1\":" + f"{d_f1:.6f}" +
              ",\"delta_recall@10\":" + f"{d_r10:.6f}" +
              ",\"pass\":" + ("true" if (f1_ok and r10_ok) else "false") + "}")
    return 0 if (f1_ok and r10_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
