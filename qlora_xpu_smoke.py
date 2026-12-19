"""True QLoRA smoke test on XPU: bnb 4-bit + PEFT LoRA + training steps.

3 steps so lora_A grads appear (lora_B is zero-init, so lora_A's grad is
zero on step 1 by construction — step 2+ is the real signal).
"""
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import transformers.modeling_utils as _mu
_mu.caching_allocator_warmup = lambda *a, **k: None  # XPU: warmup slab OOMs
from peft import LoraConfig, get_peft_model

MODEL = sys.argv[1] if len(sys.argv) > 1 else "/home/sfloess/.FlossWare/models/hf/DeepSeek-Coder-V2-Lite-Instruct"
torch.manual_seed(7)

bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
print(f"loading {MODEL.split('/')[-1]} in nf4 on xpu...", flush=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb_cfg, device_map="xpu")
tok = AutoTokenizer.from_pretrained(MODEL)

model = get_peft_model(model, LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
model.print_trainable_parameters()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

ids = tok("The root cause of the rescan-scsi-bus.sh remount issue is", return_tensors="pt").to("xpu")
text = "The root cause of the rescan-scsi-bus.sh remount issue is that forcerescan acts on every SCSI host adapter"

losses, a_norms, b_norms = [], [], []
for step in range(3):
    out = model(input_ids=ids.input_ids, labels=ids.input_ids)
    out.loss.backward()
    a_norms.append(sum(p.grad.abs().sum().item() for n, p in model.named_parameters()
                       if p.requires_grad and "lora_A" in n))
    b_norms.append(sum(p.grad.abs().sum().item() for n, p in model.named_parameters()
                       if p.requires_grad and "lora_B" in n))
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.xpu.synchronize()
    losses.append(out.loss.item())
    print(f"step {step}: loss {out.loss.item():.3f} | lora_A grad-sum {a_norms[-1]:.4f} | lora_B grad-sum {b_norms[-1]:.4f}", flush=True)

assert b_norms[0] > 0, "lora_B grads zero on step 1 — backward broken"
assert a_norms[1] > 0, "lora_A grads zero on step 2 — LoRA path broken"
assert losses[-1] < losses[0] or losses[1] < losses[0], "loss not decreasing on memorization task"
print(f"QLoRA 4-bit training on XPU: PASS ({MODEL.split('/')[-1]})")
print(f"mem allocated: {torch.xpu.memory_allocated()/2**30:.1f} GiB")
