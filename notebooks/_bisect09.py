import os
import subprocess
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO = "abhinand/tamil-llama-7b-instruct-v0.2"

code = r'''
import os, sys, time, traceback
os.environ.setdefault("HF_HUB_DISABLE_XET","1")
os.environ["HF_HUB_OFFLINE"]="1"
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
mode = sys.argv[1]
print(f"  mode = {mode}", flush=True)
kw = {}
if mode.endswith("nobu"):
    kw["low_cpu_mem_usage"] = False
else:
    kw["low_cpu_mem_usage"] = True
if "4bit" in mode:
    kw["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    kw["dtype"] = torch.bfloat16
if "cpu" in mode:
    kw["device_map"] = "cpu"
elif "cuda" in mode:
    kw["device_map"] = "cuda"
t0 = time.time()
print(f"  from_pretrained kwargs: {sorted(kw)}", flush=True)
m = AutoModelForCausalLM.from_pretrained("''' + REPO + r'''", **kw)
print(f"  LOADED in {time.time()-t0:.1f}s", flush=True)
print(f"  class={type(m).__name__} is_quantized={getattr(m,'is_quantized',None)}", flush=True)
if torch.cuda.is_available() and "cuda" in mode:
    print(f"  vram={torch.cuda.memory_allocated()/2**30:.3f} GiB", flush=True)
print("  SUCCESS", flush=True)
'''
tmp = os.path.join(os.environ.get("TEMP", "."), "_bisect09.py")
open(tmp, "w", encoding="utf-8").write(code)

attempts = [
    "4bit_cuda",              # exact replication -> expect crash
    "4bit_cpu",               # is it bnb+CUDA dispatch?
    "fp16_cuda",              # is it bnb at all?
    "fp16_cuda_nobu",         # is it low_cpu_mem_usage?
    "4bit_cuda_nobu",         # is it low_cpu_mem_usage in the 4bit path?
    "fp16_cpu",               # baseline: does plain load work?
]

print("=" * 74)
print("BISECT: which setting produces 0xC0000005?")
print("=" * 74)
for a in attempts:
    print(f"\n--- {a} ---", flush=True)
    try:
        r = subprocess.run([sys.executable, tmp, a], capture_output=True,
                           text=True, timeout=1500, encoding="utf-8",
                           errors="replace")
        out = r.stdout.strip()
        if out:
            print(out)
        if r.stderr.strip():
            keep = [l for l in r.stderr.splitlines()
                    if "triton" not in l.lower()]
            if keep:
                print("  stderr:", "\n".join(keep)[-700:])
        tag = ""
        if r.returncode == -1073741819:
            tag = "   <<< 0xC0000005 ACCESS_VIOLATION"
        elif r.returncode == 0:
            tag = "   <<< OK"
        print(f"  --> exit {r.returncode}{tag}", flush=True)
    except subprocess.TimeoutExpired:
        print("  --> TIMEOUT (1500s)", flush=True)