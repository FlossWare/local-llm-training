"""Scrub PII from training JSONLs -> *_scrubbed.jsonl (originals untouched).

Redactions: emails, phone numbers, RH case numbers, secret-like values.
Kept (low risk, high false-positive cost): IPs (mostly version strings /
doc examples), UUIDs (internal doc IDs).
"""
import json
import re
import sys

DATASETS = ["kcs", "jira", "docs"]

RULES = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "|||EMAIL_ADDRESS|||"),
    ("phone", re.compile(r"(?:\+?1[-. ]?)?\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b"), "|||PHONE_NUMBER|||"),
    ("case_number", re.compile(r"\b0\d{7}\b"), "CASE_REF"),
    ("secret", re.compile(r"\b(bearer|token|api[_-]?key|password|passwd|secret)\b\s*([:=]\s*)([^\s,;'\"}<]{8,})",
                          re.I), r"\1\2|||SECRET|||"),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "|||REDACTED|||"),
]

def scrub(text: str, counts: dict) -> str:
    for name, pat, repl in RULES:
        text, n = pat.subn(repl, text)
        counts[name] = counts.get(name, 0) + n
    return text

def main() -> None:
    for ds in DATASETS:
        src = f"/home/sfloess/.FlossWare/scratch/{ds}_train.jsonl"
        dst = f"/home/sfloess/.FlossWare/scratch/{ds}_train_scrubbed.jsonl"
        counts = {}
        n = 0
        with open(src) as fin, open(dst, "w") as fout:
            for line in fin:
                rec = json.loads(line)
                for msg in rec["messages"]:
                    msg["content"] = scrub(msg["content"], counts)
                fout.write(json.dumps(rec) + "\n")
                n += 1
        # eval sets too
        src_e, dst_e = src.replace("_train", "_eval"), dst.replace("_train", "_eval")
        with open(src_e) as fin, open(dst_e, "w") as fout:
            for line in fin:
                rec = json.loads(line)
                for msg in rec["messages"]:
                    msg["content"] = scrub(msg["content"], counts)
                fout.write(json.dumps(rec) + "\n")
        print(f"{ds}: {n} pairs scrubbed | " +
              " ".join(f"{k}={v}" for k, v in sorted(counts.items())))

if __name__ == "__main__":
    sys.exit(main())
