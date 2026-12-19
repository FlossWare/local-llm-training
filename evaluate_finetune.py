"""Evaluate support-model fine-tuning: holdout loss + reference metrics + blind LLM judging.

Usage: python3 -I evaluate_retraining.py [adapter_dir]
Compares base vs fine-tuned on the held-out eval set. Same model instance,
adapter toggled via PEFT context managers, identical greedy decoding.

Layers:
  1. Holdout loss (base vs tuned) - catches under/overfit
  2. Reference metrics - ROUGE-L, embedding similarity, format compliance
  3. Blind LLM judging - anonymized A/B rubric scoring via local Ollama judge
"""
import json
import os
import random
import re
import sys
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL = os.path.expanduser("~/.FlossWare/models/hf/OLMoE-1B-7B-0924-Instruct")
ADAPTER = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/.FlossWare/scratch/lora_adapter")
EVAL_SET = os.path.expanduser("~/.FlossWare/scratch/eval.jsonl")
EMBED_MODEL = os.path.expanduser("~/.FlossWare/models/hf/Qwen3-Embedding-4B")
JUDGE_MODEL = "qwen3:14b"
OLLAMA = "http://localhost:11434/api/chat"
MAX_NEW = 400
random.seed(7)
torch.manual_seed(7)

def as_ids(result):
    if isinstance(result, list):
        return result
    return result["input_ids"]

def rouge_l(a: str, b: str) -> float:
    """ROUGE-L F1 on token overlap."""
    ta, tb = a.split(), b.split()
    if not ta or not tb:
        return 0.0
    rows = [0] * (len(tb) + 1)
    for i in range(len(ta)):
        prev = 0
        for j in range(len(tb)):
            cur = rows[j]
            rows[j] = prev + 1 if ta[i] == tb[j] else max(rows[j], rows[j + 1])
            prev = cur
    lcs = rows[len(tb) - 1] if len(tb) else 0
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(ta), lcs / len(tb)
    return 2 * prec * rec / (prec + rec)

def format_compliant(text: str) -> bool:
    return bool(re.search(r"root cause", text, re.I)) and bool(re.search(r"resolution", text, re.I))

def embed_cosine(embed_tok, embed_model, device, texts_a, texts_b):
    """Mean-pooled embedding cosine similarity, batched on device."""
    def embed(texts):
        embs = []
        for t in texts:
            ids = embed_tok(t, return_tensors="pt", truncation=True, max_length=512).to(device)
            with torch.no_grad():
                out = embed_model(**ids).last_hidden_state
                mask = ids["attention_mask"].unsqueeze(-1).float()
                emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
                emb = torch.nn.functional.normalize(emb, dim=-1)
            embs.append(emb[0])
        return torch.stack(embs)
    a, b = embed(texts_a), embed(texts_b)
    return (a * b).sum(-1).tolist()

def ollama_judge(prompt: str) -> str:
    body = json.dumps({"model": JUDGE_MODEL, "messages": [{"role": "user", "content": prompt}],
                       "stream": False, "options": {"temperature": 0}}).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["message"]["content"]

JUDGE_PROMPT = """You are evaluating a support answer against the authoritative reference solution.

Question: {question}

Authoritative solution:
{reference}

Candidate answer (labeled {label}):
{candidate}

Score the candidate on each dimension 1-5 (1=terrible, 5=excellent):
- correctness: does the root cause match the reference?
- resolution: is the resolution applicable and complete?
- format: does it follow the expected structure (root cause + resolution)?
- hallucination: 5 = no invented facts, 1 = fabricated content

Respond ONLY with JSON: {{"correctness": n, "resolution": n, "format": n, "hallucination": n}}"""

# ---- load eval set ----
records = [json.loads(l) for l in open(EVAL_SET)]
print(f"eval set: {len(records)} holdout pairs", flush=True)

# ---- load model ----
print("loading base model + adapter...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                             attn_implementation="sdpa").to("xpu")
model.config.use_cache = True
peft_model = PeftModel.from_pretrained(model, ADAPTER)
peft_model.eval()

def generate(rec, enabled):
    ctx = peft_model.enable_adapter() if enabled else peft_model.disable_adapter()
    with ctx, torch.no_grad():
        ids = torch.tensor([as_ids(tok.apply_chat_template(
            rec["messages"][:-1], tokenize=True, add_generation_prompt=True))]).to("xpu")
        out = peft_model.generate(ids, max_new_tokens=MAX_NEW, do_sample=False)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

def holdout_loss(rec, enabled):
    ctx = peft_model.enable_adapter() if enabled else peft_model.disable_adapter()
    with ctx:
        prompt_ids = as_ids(tok.apply_chat_template(rec["messages"][:-1], tokenize=True,
                                                    add_generation_prompt=True))
        full = prompt_ids + tok(rec["messages"][-1]["content"] + tok.eos_token,
                                add_special_tokens=False)["input_ids"]
        ids = torch.tensor([full]).to("xpu")
        labels = ids.clone()
        labels[0, :len(prompt_ids)] = -100
        with torch.no_grad():
            return peft_model(input_ids=ids, labels=labels).loss.item()

# ---- pass 1: generate both answers + losses ----
results = []
t0 = time.time()
for i, rec in enumerate(records):
    q = rec["messages"][1]["content"]
    ref = rec["messages"][-1]["content"]
    base_ans = generate(rec, enabled=False)
    tuned_ans = generate(rec, enabled=True)
    results.append({
        "id": rec["id"], "question": q, "reference": ref,
        "base": base_ans, "tuned": tuned_ans,
        "base_loss": holdout_loss(rec, enabled=False),
        "tuned_loss": holdout_loss(rec, enabled=True),
    })
    if (i + 1) % 20 == 0:
        print(f"  {i+1}/{len(records)} pairs done ({(i+1)/(time.time()-t0):.1f}/s)", flush=True)

# ---- pass 2: reference metrics ----
print("computing reference metrics...", flush=True)
embed_tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
embed_model = AutoModelForCausalLM.from_pretrained(EMBED_MODEL, torch_dtype=torch.bfloat16).to("xpu")
refs = [r["reference"] for r in results]
for key in ("base", "tuned"):
    sims = embed_cosine(embed_tok, embed_model, "xpu", [r[key] for r in results], refs)
    for r, s in zip(results, r):
        r[f"{key}_emb_sim"] = s
        r[f"{key}_rouge_l"] = rouge_l(r[key], r["reference"])
        r[f"{key}_format"] = format_compliant(r[key])
del embed_model
torch.xpu.empty_cache()

def agg(key):
    n = len(results)
    return {m: sum(r[f"{key}_{m}"] for r in results) / n for m in ("emb_sim", "rouge_l", "format", "loss")}

# ---- pass 3: blind judging ----
print(f"blind judging via {JUDGE_MODEL}...", flush=True)
for i, r in enumerate(results):
    order = random.sample(["base", "tuned"], 2)
    scores = {}
    for pos, key in enumerate(order):
        raw = ollama_judge(JUDGE_PROMPT.format(
            question=r["question"], reference=r["reference"], candidate=r[key],
            label=f"Answer {'AB'[pos]}"))
        m = re.search(r"\{[^}]+\}", raw, re.S)
        try:
            scores[key] = json.loads(m.group(0))
        except Exception:
            scores[key] = None
    r["judge"] = scores
    if (i + 1) % 20 == 0:
        print(f"  judged {i+1}/{len(records)}", flush=True)

# ---- summary ----
def judge_agg(key, dim):
    vals = [r["judge"][key][dim] for r in results if r.get("judge", {}).get(key)]
    return sum(vals) / len(vals) if vals else float("nan")

out = os.path.expanduser("~/.FlossWare/scratch/eval_results.json")
with open(out, "w") as fh:
    json.dump(results, fh, indent=1)

print("\n=== RESULTS (200-pair holdout) ===")
print(f"{'metric':<16} {'base':>8} {'tuned':>8}")
for m, label in (("loss", "holdout loss"), ("emb_sim", "embedding sim"),
                 ("rouge_l", "ROUGE-L"), ("format", "format compliance")):
    print(f"{label:<16} {agg('base')[m]:>8.4f} {agg('tuned')[m]:>8.4f}")
for d in ("correctness", "resolution", "format", "hallucination"):
    print(f"judge:{d:<10} {judge_agg('base', d):>8.2f} {judge_agg('tuned', d):>8.2f}")
print(f"\nper-question detail: {out}")
