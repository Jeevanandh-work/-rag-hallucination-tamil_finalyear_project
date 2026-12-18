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
m = sys.argv[1]
print(f"  mode = {m}", flush=True)
f,t = torch.cuda.mem_get_info(0)
print(f"  vram free before = {f/2**30:.2f} GiB", flush=True)
kw = {}
if "f16comp" in m:
    dt = torch.float16
elif "bf16comp" in m:
    dt = torch.bfloat16
else:
    dt = torch.bfloat16
if "nobase" in m:
    pass
else:
    kw["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dt,
        bnb_4bit_use_double_quant=("double" in m))
    kw["dtype"] = dt
if "devauto" in m:
    kw["device_map"] = "auto"
    kw["max_memory"] = {0: "4500MiB", "cpu": "12GiB"}
    kw["offload_folder"] = os.path.join(os.environ.get("TEMP","."), "offload09")
elif "devflat" in m:
    kw["device_map"] = {"": 0}
else:
    kw["device_map"] = "cuda"
kw["low_cpu_mem_usage"] = True
t0=time.time()
print(f"  kwargs={sorted(kw)}", flush=True)
try:
    mdl = AutoModelForCausalLM.from_pretrained("''' + REPO + r'''", **kw)
except BaseException as e:
    print(f"  FAILED {type(e).__name__}: {e}", flush=True)
    traceback.print_exc(limit=5)
    sys.exit(9)
print(f"  LOADED in {time.time()-t0:.1f}s quant={getattr(mdl,'is_quantized',None)}", flush=True)
print(f"  vram alloc={torch.cuda.memory_allocated()/2**30:.3f} free={torch.cuda.mem_get_info(0)[0]/2**30:.3f}", flush=True)
print("  SUCCESS", flush=True)
'''
tmp = os.path.join(os.environ.get("TEMP", "."), "_matrix09.py")
open(tmp, "w", encoding="utf-8").write(code)

modes = [
    "double_bf16comp_devflat",     # nf4 + double quant + bf16, device_map {"":0}
    "nodouble_bf16comp_devflat",   # nf4 + NO double quant  -> isolates double-quant
    "double_f16comp_devflat",      # nf4 + fp16 compute      -> isolates bf16
    "devauto",                      # partial offload fallback
]
print("=" * 74)
print("LOAD CONFIG MATRIX (clean GPU, one attempt each)")
print("=" * 74)
for md in modes:
    print(f"\n--- {md} ---", flush=True)
    try:
        r = subprocess.run([sys.executable, tmp, md], capture_output=True,
                           text=True, timeout=1500, encoding="utf-8",
                           errors="replace")
        if r.stdout.strip():
            print(r.stdout.strip())
        keep = [l for l in (r.stderr or "").splitlines()
                if "triton" not in l.lower() and "it/s]" not in l]
        if keep:
            print("  stderr:", "\n".join(keep)[-800:])
        tag = ("   <<< 0xC0000005 ACCESS_VIOLATION"
               if r.returncode == -1073741819 else
               "   <<< OK" if r.returncode == 0 else "")
        print(f"  --> exit {r.returncode}{tag}", flush=True)
        if r.returncode == 0:
            print("\n  (deleting offload folder if created)")
            import shutil
            od = os.path.join(os.environ.get("TEMP", "."), "offload09")
            if os.path.isdir(od):
                shutil.rmtree(od, ignore_errors=True)
            break
    except subprocess.TimeoutExpired:
        print("  --> TIMEOUT (1500s)", flush=True)