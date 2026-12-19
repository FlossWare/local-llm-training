# local-llm-training

Fine-tune LLMs — including MoE models — on an Intel Arc iGPU laptop. No NVIDIA, no cloud.

Everything here runs on a ThinkPad P1 Gen 8 (Arrow Lake Arc Pro 140T iGPU, 62GB RAM)
under Fedora. The stack is proven end-to-end: MoE LoRA training, 4-bit QLoRA,
checkpointed resume, 3-layer evaluation, and cascade labeling with small encoders.

## The XPU install recipe (read this first)

PyTorch XPU support lives in a wheel most people never find:

```bash
python3.12 -m venv venv
pip install torch --index-url https://download.pytorch.org/whl/xpu
python -c "import torch; print(torch.xpu.is_available())"   # must be True
```

**Do not** install from PyPI's default index or `/whl/cpu` — those wheels have no
XPU kernels and `torch.xpu.is_available()` silently returns `False`. The `+xpu`
wheel from `download.pytorch.org/whl/xpu` is the only one that works.

Level-zero runtime is required (`oneapi-level-zero`, `oneapi-level-zero-devel`
on Fedora). The NPU **cannot** run backward passes — training is iGPU only.

## Gotchas learned the hard way

1. **`transformers` `caching_allocator_warmup` OOMs on XPU.** When loading with
   `device_map`, transformers pre-allocates a giant fp16 slab. Monkeypatch it:
   `transformers.modeling_utils.caching_allocator_warmup = lambda *a, **k: None`,
   or load on CPU and `.to("xpu")`.
2. **transformers 5.x `apply_chat_template` returns `BatchEncoding`** — a
   `UserDict`, not a `dict`, so `isinstance(x, dict)` checks fail. Normalize:
   `ids = r if isinstance(r, list) else r["input_ids"]`.
3. **PEFT router layers (`gate`) require `lora_dropout=0`** — the ParamWrapper
   raises otherwise.
4. **bitsandbytes 4-bit works on XPU** (triton needs `python3.12-devel` +
   `oneapi-level-zero-devel` for JIT), **but** `load_in_4bit` materializes full
   bf16 weights in host RAM first: silent kernel OOM-kill above ~13B total
   params, even with plenty of free memory. iGPUs share system RAM — the
   allocator's pinned buffers collide with the load peak.
5. **LoRA `lora_B` is zero-initialized**, so `lora_A` gradients are legitimately
   zero on step 1. Test for grads on step 2, or your smoke test lies to you.
6. **IPEX-LLM is a dead end for 2025-era architectures** — it pins
   `transformers==4.37`, which cannot load recent models. Check the pin before
   burning an afternoon on it.
7. **An iGPU shares RAM with the CPU** — "GPU memory" is system memory. Training
   and model serving must take turns; check `free -h`, not just VRAM tools.

## Measured numbers (Arc Pro 140T, bf16)

| Workload | Throughput |
|---|---|
| 1B dense LoRA training | 805 tok/s |
| OLMoE (1B active) MoE LoRA training | 370 tok/s solo, ~230 tok/s under serving contention |
| 8B nf4 QLoRA | trains, 5.4 GiB resident |

Extrapolation rule: training cost scales with **active** params — a 30B-A3B MoE
trains for roughly the cost of a 3B dense model.

## Scripts

| Script | What it does |
|---|---|
| `moe_xpu_smoke.py` | Synthetic tiny Qwen3MoE LoRA training in minutes — proves the MoE path on XPU |
| `qlora_xpu_smoke.py` | True 4-bit QLoRA smoke (3 steps, grad checks both LoRA matrices) |
| `lora_xpu_throughput.py` | Throughput + memory measurement on a real 1B model |
| `train_sft_checkpointed.py` | Checkpointed, resumable SFT LoRA trainer (deterministic shuffle, atomic saves) |
| `evaluate_finetune.py` | 3-layer eval: holdout loss, ROUGE-L + embedding similarity + format compliance, blind LLM judge via Ollama |
| `scrub_pii.py` | Regex PII scrubber for training JSONLs (emails, phones, case refs, secrets) |
| `check_leakage.py` | Dedup + eval-leakage detection (token-Jaccard, bucketed for speed) |
| `dedup_datasets.py` | Drops exact/near-dup train rows, purges leaked eval questions |
| `scrape_org_prs.py` | GitHub org PR scraper (reviews, comments, capped diffs; resume-safe, bot-filtered) |

## The cascade-labeling pattern

Train a small encoder (ModernBERT) on rule-generated labels, threshold its
softmax, and send only the uncertain tail to an LLM judge. In practice this
reclassified 8.5k records the rules couldn't, kept 8.5k genuinely ambiguous ones
for the judge, and made the labels reproducible after a data-loss incident —
regenerate labels from data anytime instead of restoring backups.

## License

MIT
