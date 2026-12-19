"""Dedup + eval-leakage check across the (scrubbed) training datasets.

1. Exact + near-duplicate rate within each train set (token-set Jaccard >= 0.9).
2. Leakage: overlap between eval questions and train questions (Jaccard >= 0.8).
Outputs a report; does not modify data.
"""
import json
import re
import sys
from collections import Counter

def norm(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))

def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))

def check(ds: str) -> None:
    train = [json.loads(l) for l in open(f"/home/sfloess/.FlossWare/scratch/{ds}_train_scrubbed.jsonl")]
    evals = [json.loads(l) for l in open(f"/home/sfloess/.FlossWare/scratch/{ds}_eval_scrubbed.jsonl")]
    tq = [norm(r["messages"][1]["content"]) for r in train]
    eq = [norm(r["messages"][1]["content"]) for r in evals]

    # exact dup via frozen token-set
    exact = Counter(frozenset(t) for t in tq)
    exact_dups = sum(n - 1 for n in exact.values() if n > 1)

    # near-dup: bucket by size to limit comparisons
    by_len = {}
    for i, t in enumerate(tq):
        by_len.setdefault(len(t), []).append(i)
    near_dups = 0
    for ln, idxs in by_len.items():
        if len(idxs) < 2:
            continue
        for a in range(len(idxs)):
            for b in range(a + 1, min(a + 50, len(idxs))):
                if jaccard(tq[idxs[a]], tq[idxs[b]]) >= 0.9:
                    near_dups += 1
                    break

    # leakage: eval vs train (bucketed the same way)
    leaks = 0
    for e in eq:
        for i in by_len.get(len(e), []):
            if jaccard(e, tq[i]) >= 0.8:
                leaks += 1
                break

    print(f"{ds}: train {len(train)}, eval {len(evals)} | "
          f"exact dups {exact_dups}, near dups (>=0.9) {near_dups}, "
          f"eval leaks into train (>=0.8) {leaks}")

if __name__ == "__main__":
    for ds in ("kcs", "jira", "docs"):
        check(ds)
    sys.exit(0)
