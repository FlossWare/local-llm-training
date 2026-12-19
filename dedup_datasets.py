"""Dedup train sets + purge eval leakage. Rewrites the *_scrubbed files in place.

- Drops exact and near-duplicate (token-Jaccard >= 0.9) train questions, keeping first.
- Removes eval questions that leak into the deduped train (>= 0.8).
"""
import json
import re
import sys
from collections import Counter

def norm(text: str) -> frozenset:
    return frozenset(re.findall(r"[a-z0-9]+", text.lower()))

def jaccard(a, b) -> float:
    return len(a & b) / max(1, len(a | b))

def dedup_train(train):
    seen_exact = set()
    kept = []
    for rec in train:
        q = norm(rec["messages"][1]["content"])
        if q in seen_exact or not q:
            continue
        seen_exact.add(q)
        kept.append((rec, q))
    # near-dup pass: compare only within same-size buckets, windowed
    final = []
    by_len = {}
    for rec, q in kept:
        bucket = by_len.setdefault(len(q), [])
        dup = False
        for other in bucket[-100:]:
            if jaccard(q, other) >= 0.9:
                dup = True
                break
        if not dup:
            final.append(rec)
            bucket.append(q)
    return final

def purge_leaks(evals, train_qs):
    kept = []
    by_len = {}
    for rec in train_qs:
        by_len.setdefault(len(rec), []).append(rec)
    for rec in evals:
        q = norm(rec["messages"][1]["content"])
        leak = any(jaccard(q, t) >= 0.8 for t in by_len.get(len(q), []))
        if not leak:
            kept.append(rec)
    return kept

for ds in ("kcs", "jira", "docs"):
    tpath = f"/home/sfloess/.FlossWare/scratch/{ds}_train_scrubbed.jsonl"
    epath = f"/home/sfloess/.FlossWare/scratch/{ds}_eval_scrubbed.jsonl"
    train = [json.loads(l) for l in open(tpath)]
    evals = [json.loads(l) for l in open(epath)]
    deduped = dedup_train(train)
    tqs = [norm(r["messages"][1]["content"]) for r in deduped]
    kept_eval = purge_leaks(evals, tqs)
    with open(tpath, "w") as fh:
        for r in deduped:
            fh.write(json.dumps(r) + "\n")
    with open(epath, "w") as fh:
        for r in kept_eval:
            fh.write(json.dumps(r) + "\n")
    print(f"{ds}: train {len(train)} -> {len(deduped)}, eval {len(evals)} -> {len(kept_eval)}")
sys.exit(0)
