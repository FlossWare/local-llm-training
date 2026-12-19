"""LoRA fine-tune OLMoE-1B-7B (MoE) on support Q&A pairs over Intel Arc XPU.

Pilot run: 2000 pairs, 2 epochs, prompt-masked labels, loss logging,
adapter save + before/after eval generation.
"""
import json
import math
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

MODEL = os.path.expanduser("~/.FlossWare/models/hf/OLMoE-1B-7B-0924-Instruct")
TRAIN = os.path.expanduser("~/.FlossWare/scratch/train.jsonl")
ADAPTER_OUT = os.path.expanduser("~/.FlossWare/scratch/lora_adapter")
CKPT = os.path.expanduser("~/.FlossWare/scratch/olmoe_full_ckpt/state.pt")
CKPT_TMP = CKPT + ".tmp"
SAVE_EVERY = 500
N_PAIRS = 10**9
EPOCHS = 1
BATCH = 4
MAX_LEN = 768
LR = 1e-4
LOG_EVERY = 10
EVAL_PROMPT = ("Environment: RHEL-compatible Linux 6\n"
               "Issue: When I execute rescan-scsi-bus.sh --forcerescan on a system "
               "with SAN LUNs, all filesystems get remounted read-only.\n"
               "Question: Why does the `rescan-scsi-bus.sh --forcerescan` command remount all FS read-only?")

torch.manual_seed(7)
random.seed(7)

tok = AutoTokenizer.from_pretrained(MODEL)
print("loading model...", flush=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                             attn_implementation="sdpa")
model = model.to("xpu")
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate"]))
model.print_trainable_parameters()
model.gradient_checkpointing_enable()

def as_ids(result):
    """transformers 5.x apply_chat_template returns BatchEncoding; normalize to list."""
    if isinstance(result, list):
        return result
    return result["input_ids"]

def encode(rec):
    msgs = rec["messages"]
    prompt_ids = as_ids(tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True))
    full = prompt_ids + tok(msgs[-1]["content"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    full = full[:MAX_LEN]
    labels = [-100] * len(prompt_ids) + full[len(prompt_ids):]
    return full, labels

records = []
with open(TRAIN) as fh:
    for line in fh:
        records.append(json.loads(line))
records = records[:N_PAIRS]
encoded = [encode(r) for r in records]
print(f"encoded {len(encoded)} pairs, median len "
      f"{sorted(len(e[0]) for e in encoded)[len(encoded)//2]} tokens", flush=True)

def collate(batch):
    mx = max(len(x[0]) for x in batch)
    pad = tok.pad_token_id or tok.eos_token_id
    ids = torch.full((len(batch), mx), pad, dtype=torch.long)
    lab = torch.full((len(batch), mx), -100, dtype=torch.long)
    att = torch.zeros((len(batch), mx), dtype=torch.long)
    for i, (f, l) in enumerate(batch):
        ids[i, :len(f)] = torch.tensor(f); lab[i, :len(l)] = torch.tensor(l); att[i, :len(f)] = 1
    return ids, lab, att

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR,
                        weight_decay=0.01, betas=(0.9, 0.999))
steps_per_epoch = math.ceil(len(encoded) / BATCH)
total_steps = steps_per_epoch * EPOCHS
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=total_steps, pct_start=0.05)

def generate_answer():
    model.eval()
    ids = as_ids(tok.apply_chat_template(
        [{"role": "system", "content": "You are a support engineer."},
         {"role": "user", "content": EVAL_PROMPT}],
        tokenize=True, add_generation_prompt=True, return_tensors="pt")).to("xpu")
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=150, do_sample=False)
    model.train()
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

def save_ckpt(step):
    state = {
        "params": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
        "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
    }
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    torch.save(state, CKPT_TMP)
    os.replace(CKPT_TMP, CKPT)  # atomic
    print(f"[ckpt] saved at step {step}", flush=True)

def load_ckpt():
    if not os.path.exists(CKPT):
        return 0
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in ck["params"]:
                p.data.copy_(ck["params"][n].data.to(p.device))
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    print(f"[ckpt] resumed from step {ck['step']}", flush=True)
    return ck["step"]

start_step = load_ckpt()

if start_step == 0:
    print("=== BEFORE training ===")
    print(generate_answer()[:400], flush=True)

model.train()
t0 = time.time()
step = 0
tokens_done = 0
losses = []
for epoch in range(EPOCHS):
    order = list(range(len(encoded)))
    random.Random(7 + epoch).shuffle(order)  # deterministic across restarts
    for i in range(0, len(order), BATCH):
        global_step = epoch * steps_per_epoch + i // BATCH
        if global_step < start_step:
            continue
        batch = [encoded[j] for j in order[i:i + BATCH]]
        ids, lab, att = collate(batch)
        ids, lab, att = ids.to("xpu"), lab.to("xpu"), att.to("xpu")
        out = model(input_ids=ids, attention_mask=att, labels=lab)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        losses.append(out.loss.item())
        tokens_done += int(att.sum())
        step = global_step + 1
        if step % LOG_EVERY == 0:
            dt = time.time() - t0
            print(f"epoch {epoch+1} step {step}/{total_steps} "
                  f"loss {sum(losses[-LOG_EVERY:])/LOG_EVERY:.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} "
                  f"{tokens_done/dt:,.0f} tok/s", flush=True)
        if step % SAVE_EVERY == 0:
            save_ckpt(step)

print("=== AFTER training ===")
print(generate_answer()[:400], flush=True)
model.save_pretrained(ADAPTER_OUT)
os.remove(CKPT)  # run complete; prevent stale resume
print(f"adapter saved: {ADAPTER_OUT}")
print(f"final loss {sum(losses[-10:])/10:.4f}")
