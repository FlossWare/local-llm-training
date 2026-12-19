"""Scrape FlossWare org PRs (reviews + comments + capped diffs) for the reviewer model.

Public data -> corpus/public/github-prs/FlossWare/<repo>/<pr>.json
Resume-safe (skips existing). Uses gh CLI with token shadowing cleared by caller.
"""
import json
import os
import subprocess
import sys

OUT_DIR = os.path.expanduser("~/.FlossWare/corpus/public/github-prs/FlossWare")
ORG = "FlossWare"
DIFF_CAP = 60_000
REPOS_WITH_PRS = ["FlossWare", "diskwipe-java", "commons-java", "nexus-java", ".github",
                  "curses-tui", "standards", "loom-ai", "model-gateway", "rag", "evaluation",
                  "resilience", "research", "loom-setup", "retrieval", "storage", "chunking",
                  "scraping", "tui-schema", "kbase", "loom", "loom-python", "loom-ai-python",
                  "neural", "neural-ai", "memory", "messaging", "claude-ensemble", "ensemble",
                  "poc-claude-ensemble", "ledger", "thinkpad-p1-gen8", "ensemble-tools"]

def gh_api(path: str):
    """gh api call, returns parsed JSON or None."""
    try:
        out = subprocess.run(["gh", "api", path], capture_output=True, timeout=60,
                             env={k: v for k, v in os.environ.items()
                                  if k not in ("GITHUB_TOKEN", "GH_TOKEN")})
        if out.returncode == 0:
            return json.loads(out.stdout)
    except Exception:
        pass
    return None

def main() -> None:
    fetched = skipped = failed = 0
    for repo in REPOS_WITH_PRS:
        prs = gh_api(f"repos/{ORG}/{repo}/pulls?state=all&per_page=100")
        if not isinstance(prs, list):
            print(f"[skip] {repo}: no PR list", flush=True)
            continue
        for page_start in range(100, 1000, 100):
            more = gh_api(f"repos/{ORG}/{repo}/pulls?state=all&per_page=100&page={page_start//100 + 1}")
            if not more:
                break
            prs.extend(more)
        for pr in prs:
            num = pr["number"]
            out_path = os.path.join(OUT_DIR, repo, f"{num}.json")
            if os.path.exists(out_path):
                skipped += 1
                continue
            reviews = gh_api(f"repos/{ORG}/{repo}/pulls/{num}/reviews") or []
            comments = gh_api(f"repos/{ORG}/{repo}/pulls/{num}/comments?per_page=100") or []
            issue_comments = gh_api(f"repos/{ORG}/{repo}/issues/{num}/comments?per_page=100") or []
            files = gh_api(f"repos/{ORG}/{repo}/pulls/{num}/files?per_page=100") or []
            kept, cap = [], 0
            for f in files:
                p = f.get("patch") or ""
                if cap + len(p) <= DIFF_CAP:
                    kept.append({"filename": f.get("filename"), "status": f.get("status"),
                                 "additions": f.get("additions"), "deletions": f.get("deletions"),
                                 "patch": p})
                    cap += len(p)
            record = {
                "meta": {"repo": f"{ORG}/{repo}", "number": num, "title": pr.get("title"),
                         "state": pr.get("state"), "merged_at": pr.get("merged_at"),
                         "user": (pr.get("user") or {}).get("login"),
                         "body": (pr.get("body") or "")[:2000],
                         "created_at": pr.get("created_at")},
                "reviews": [{"user": (r.get("user") or {}).get("login"), "state": r.get("state"),
                             "body": r.get("body"), "submitted_at": r.get("submitted_at")}
                            for r in reviews],
                "review_comments": [{"user": (c.get("user") or {}).get("login"),
                                     "path": c.get("path"), "line": c.get("line"),
                                     "body": c.get("body"), "created_at": c.get("created_at")}
                                    for c in comments],
                "issue_comments": [{"user": (c.get("user") or {}).get("login"),
                                    "body": c.get("body"), "created_at": c.get("created_at")}
                                   for c in issue_comments],
                "files": kept,
            }
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            tmp = out_path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(record, fh)
            os.replace(tmp, out_path)
            fetched += 1
        print(f"[done] {repo}: cumulative fetched {fetched}", flush=True)
    print(f"DONE: fetched {fetched}, skipped-existing {skipped}")

if __name__ == "__main__":
    sys.exit(main())
