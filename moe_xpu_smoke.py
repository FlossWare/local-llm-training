"""Smoke test: Qwen3MoE forward+backward+LoRA training on Intel Arc XPU.

Synthesizes a tiny random-weight Qwen3MoE (same class as qwen3-coder:30b)
and runs real training steps. Proves the MoE training code path on iGPU.
"""
import time
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
from peft import LoraConfig, get_peft_model

torch.manual_seed(42)

cfg = Qwen3MoeConfig(
    hidden_size=512,
    intermediate_size=1408,
    num_hidden_layers=8,
    num_attention_heads=8,
    num_key_value_heads=4,
    num_experts=8,
    num_experts_per_tok=2,
    decoder_sparse_step=1,
    head_dim=64,
    vocab_size=151936,
    max_position_embeddings=512,
)
model = Qwen3MoeForCausalLM(cfg)
model = model.to("xpu").to(torch.bfloat16)
n_params = sum(p.numel() for p in model.parameters())
print(f"synthetic Qwen3MoE: {n_params/1e6:.1f}M params, {cfg.num_experts} experts, top-{cfg.num_experts_per_tok}")

lcfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj", "gate"],
                  lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
model = get_peft_model(model, lcfg)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"LoRA trainable params: {trainable/1e6:.2f}M")

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
tokens = torch.randint(0, cfg.vocab_size, (2, 256), device="xpu")

model.train()
t0 = time.time()
losses = []
for step in range(10):
    out = model(input_ids=tokens, labels=tokens)
    out.loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.xpu.synchronize()
    losses.append(out.loss.item())
    if step == 0:
        print(f"step 0 loss {out.loss.item():.4f} (random-init baseline ~{torch.log(torch.tensor(float(cfg.vocab_size))).item():.3f})")

dt = time.time() - t0
print(f"10 steps in {dt:.1f}s | loss {losses[0]:.4f} -> {losses[-1]:.4f} | decreasing: {losses[-1] < losses[0]}")
print("MoE LoRA training on XPU: PASS")
