"""Throughput: LoRA training on a real 1B model over the XPU device.

Uses the local Llama-3.2-1B GGUF (dequantized). Measures tokens/sec so we
can extrapolate to the 30B-A3B target (throughput ~ inverse of active params).
"""
import glob
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

gguf_dir = glob.glob("/home/sfloess/.FlossWare/models/gguf/Llama-3.2-1B-Instruct-GGUF/*.gguf")
gguf_file = sorted(gguf_dir)[0]
print("loading", gguf_file.split("/")[-1])

model = AutoModelForCausalLM.from_pretrained(
    gguf_dir[0].rsplit("/", 1)[0], gguf_file=gguf_file.split("/")[-1],
    torch_dtype=torch.bfloat16, device_map="xpu")
model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

B, L = 4, 512  # batch 4 x 512 tokens
tokens = torch.randint(32, 10000, (B, L), device="xpu")
model.train()

# warmup step (compile/kernel init)
out = model(input_ids=tokens, labels=tokens); out.loss.backward(); opt.step(); opt.zero_grad()
torch.xpu.synchronize()

t0 = time.time(); steps = 5
for _ in range(steps):
    out = model(input_ids=tokens, labels=tokens)
    out.loss.backward(); opt.step(); opt.zero_grad()
torch.xpu.synchronize()
dt = time.time() - t0

tok_s = B * L * steps / dt
print(f"1B dense LoRA: {tok_s:,.0f} tokens/s | loss {out.loss.item():.3f}")
print(f"mem allocated: {torch.xpu.memory_allocated()/2**30:.1f} GiB | reserved: {torch.xpu.memory_reserved()/2**30:.1f} GiB")
print(f"extrapolation: 30B-A3B (3B active) ~ {tok_s/3:,.0f} tokens/s train throughput")
