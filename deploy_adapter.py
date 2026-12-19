"""Deploy a PEFT LoRA adapter to the local Ollama serving stack.

Pipeline: PEFT merge_and_unload -> llama.cpp convert_hf_to_gguf (q8_0)
          -> Ollama modelfile create -> smoke test.

Usage: python3 -I deploy_adapter.py <base_hf_dir> <adapter_dir> <ollama_name>

Deliberate deviation from the repo's flat-script exemplars: the deploy
logic lives in main() with an `if __name__ == "__main__"` guard so the
pytest regression suite can import this module. Every subprocess step
fails closed: a nonzero returncode or a timeout aborts the deploy and
removes partially created artifacts ({name}.gguf / {name}.modelfile)
instead of publishing a broken model.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

CONVERTER = os.path.expanduser("~/Development/llama.cpp/convert_hf_to_gguf.py")
GGUF_DIR = os.path.expanduser("~/.FlossWare/scratch/deployed-ggufs")
CONVERT_TIMEOUT = 3600  # converting a full base model can take a long time
CREATE_TIMEOUT = 600    # ollama create copies/layers a large q8_0 GGUF
SMOKE_TIMEOUT = 120

# OLMoE chat markers. The generation prompt ends at the assistant marker
# with no trailing newline; each system/user turn is newline-terminated.
BOS_TOKEN = "<|endoftext|>"
EOS_TOKEN = "<|endoftext|>"
TEMPLATE = (
    'TEMPLATE """' + BOS_TOKEN
    + '{{ if .System }}<|system|>\n{{ .System }}\n{{ end }}'
    + '{{ if .Prompt }}<|user|>\n{{ .Prompt }}\n{{ end }}'
    + '<|assistant|>{{ .Response }}"""'
)


def cleanup(*paths):
    """Best-effort removal of partially deployed artifacts."""
    for path in paths:
        try:
            os.unlink(path)
        except OSError:
            pass


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit("usage: deploy_adapter.py <base_hf_dir> <adapter_dir> <ollama_name>")
    base_dir, adapter_dir, name = sys.argv[1], sys.argv[2], sys.argv[3]
    if not os.path.isdir(base_dir):
        sys.exit(f"base model dir not found: {base_dir}")
    if not os.path.isdir(adapter_dir):
        sys.exit(f"adapter dir not found: {adapter_dir}")
    if not os.path.isfile(CONVERTER):
        sys.exit(f"llama.cpp converter not found: {CONVERTER}")
    if not shutil.which("ollama"):
        sys.exit("ollama not found on PATH")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*(:[A-Za-z0-9._-]+)?", name):
        sys.exit(f"invalid ollama model name: {name!r}")

    print("[1/4] merging adapter into base (CPU)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter_dir)
    model = model.merge_and_unload()
    with tempfile.TemporaryDirectory(prefix="merged-") as merged_dir:
        model.save_pretrained(merged_dir)
        tok = AutoTokenizer.from_pretrained(base_dir)
        tok.save_pretrained(merged_dir)
        del model

        print("[2/4] converting to GGUF q8_0...", flush=True)
        os.makedirs(GGUF_DIR, exist_ok=True)
        gguf_path = os.path.join(GGUF_DIR, f"{name}.gguf")
        try:
            r = subprocess.run([sys.executable, CONVERTER, merged_dir,
                                "--outfile", gguf_path, "--outtype", "q8_0"],
                               capture_output=True, text=True, timeout=CONVERT_TIMEOUT)
        except subprocess.TimeoutExpired:
            cleanup(gguf_path)
            sys.exit(f"conversion timed out after {CONVERT_TIMEOUT}s")
        if r.returncode != 0:
            print(r.stdout[-2000:]); print(r.stderr[-2000:])
            cleanup(gguf_path)
            sys.exit("conversion failed")
        if not (os.path.isfile(gguf_path) and os.path.getsize(gguf_path) > 0):
            cleanup(gguf_path)
            sys.exit("conversion produced no GGUF (missing or empty)")

    print("[3/4] creating ollama model...", flush=True)
    modelfile_path = os.path.join(GGUF_DIR, f"{name}.modelfile")
    with open(modelfile_path, "w") as fh:
        fh.write(f"FROM {gguf_path}\nPARAMETER stop \"{EOS_TOKEN}\"\n{TEMPLATE}\n")
    try:
        r = subprocess.run(["ollama", "create", name, "-f", modelfile_path],
                           capture_output=True, text=True, timeout=CREATE_TIMEOUT)
    except subprocess.TimeoutExpired:
        cleanup(gguf_path, modelfile_path)
        sys.exit(f"ollama create timed out after {CREATE_TIMEOUT}s")
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        cleanup(gguf_path, modelfile_path)
        sys.exit("ollama create failed")

    print("[4/4] smoke test...", flush=True)
    try:
        r = subprocess.run(["ollama", "run", name,
                            "Answer in one sentence: what is 2+2?"],
                           capture_output=True, text=True, timeout=SMOKE_TIMEOUT)
    except subprocess.TimeoutExpired:
        cleanup(gguf_path, modelfile_path)
        sys.exit(f"smoke test timed out after {SMOKE_TIMEOUT}s")
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        cleanup(gguf_path, modelfile_path)
        sys.exit(f"smoke test failed with returncode {r.returncode}")
    print("smoke output:", r.stdout.strip()[:200])
    print(f"DEPLOYED: {name} -> {gguf_path}")


if __name__ == "__main__":
    main()
