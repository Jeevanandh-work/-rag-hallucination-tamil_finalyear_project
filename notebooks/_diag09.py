import glob
import os
import subprocess
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

REPO = "abhinand/tamil-llama-7b-instruct-v0.2"
from huggingface_hub import HfApi

api = HfApi()
info = api.model_info(REPO, files_metadata=True)
base = os.path.join(os.environ.get("HF_HOME", "D:/hf_cache"), "hub",
                    "models--abhinand--tamil-llama-7b-instruct-v0.2")

print("=== downloaded file integrity ===")
print(f"{'file':<44}{'expected GiB':<14}{'on disk GiB':<14}{'status'}")
total_ok = 0.0
for s in info.siblings:
    if s.size is None:
        print(f"{s.rfilename:<44}{'?':<14}{'-':<14}no metadata")
        continue
    exp = s.size / 1024 ** 3
    hits = glob.glob(os.path.join(base, "snapshots", "*", s.rfilename))
    if not hits:
        print(f"{s.rfilename:<44}{exp:<14.2f}{'MISSING':<14}DOWNLOAD NEEDED")
        continue
    real = hits[0]
    # symlinks unsupported on this box -> the "blob" is a real copy
    size = os.path.getsize(real if os.path.isfile(real) else os.path.realpath(real))
    got = size / 1024 ** 3
    ok = abs(got - exp) < 0.02
    total_ok += got
    print(f"{s.rfilename:<44}{exp:<14.2f}{got:<14.2f}{'OK' if ok else 'CORRUPT'}")
print(f"\ntotal weight bytes on disk: {total_ok:.2f} GiB")

print("\n=== incomplete / partial downloads? ===")
incomplete = glob.glob(os.path.join(base, "**", "*.incomplete"), recursive=True)
print(f"  .incomplete files: {len(incomplete)}")
for p in incomplete[:5]:
    print(f"    {p}  {os.path.getsize(p) / 1024 ** 3:.2f} GiB")

print("\n=== subprocess-isolated load attempts (segfault kills the process) ===")
attempts = [
    ("4bit cuda, default", "4bit"),
    ("4bit cuda, pretraining_tp=0", "4bit_notp"),
    ("4bit cuda, streaming shard-by-shard", "4bit_stream"),
]
code = r'''
import os, sys, time
os.environ.setdefault("HF_HUB_DISABLE_XET","1")
os.environ["HF_HUB_OFFLINE"]="1"          # never re-download; use cache only
import torch, psutil
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
mode = sys.argv[1]
print(f"  [pid {os.getpid()}] mode={mode}", flush=True)
p = psutil.Process(os.getpid())
def vm(tag):
    m = p.memory_info()
    print(f"  {tag:<34} RSS={m.rss/2**30:6.2f} GiB", flush=True)
vm("before import transformers")
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained("abhinand/tamil-llama-7b-instruct-v0.2")
print(f"  config ok: {type(cfg).__name__} vocab={cfg.vocab_size} "
      f"pretraining_tp={getattr(cfg,'pretraining_tp',None)}", flush=True)
if mode == "4bit_notp":
    cfg.pretraining_tp = 1
kw = dict(quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    device_map="cuda", dtype=torch.bfloat16, low_cpu_mem_usage=True,
    config=cfg)
if mode == "4bit_stream":
    kw["device_map"] = {"": 0}
    kw["offload_state_dict"] = False
t0=time.time()
print("  calling from_pretrained ...", flush=True)
m = AutoModelForCausalLM.from_pretrained("abhinand/tamil-llama-7b-instruct-v0.2", **kw)
print(f"  LOADED in {time.time()-t0:.1f}s class={type(m).__name__} "
      f"quant={m.is_quantized}", flush=True)
vm("after load")
print(f"  vram_alloc={torch.cuda.memory_allocated()/2**30:.3f} GiB", flush=True)
toks = m.generate(**AutoConfig.from_pretrained(
    "abhinand/tamil-llama-7b-instruct-v0.2").to_dict() and
    __import__("transformers").AutoTokenizer.from_pretrained(
    "abhinand/tamil-llama-7b-instruct-v0.2")(
    "கொடுக்கப்பட்ட பத்தியைப் பயன்படுத்தி கேள்விக்கு பதிலளிக்கவும்.\n\n"
    "### Instruction:\nபத்தி: மனித உரிமைகள் பற்றிய ஐக்கிய நாடுகள் பிரகடனம் "
    "எந்த ஆண்டில் ஏற்றுக்கொள்ளப்பட்டது?\n\n### Response:\n",
    return_tensors="pt").to("cuda"),
    max_new_tokens=40, do_sample=False)
print(f"  SMOKE TEST OK -> {toks.shape}", flush=True)
print(m.decode(toks[0], skip_special_tokens=True)[:300], flush=True)
'''
cp = os.path.join(os.environ.get("TEMP", "."), "_load_attempt.py")
open(cp, "w", encoding="utf-8").write(code)
for label, mode in attempts:
    print(f"\n--- attempt: {label} ---", flush=True)
    try:
        r = subprocess.run([sys.executable, cp, mode], capture_output=True,
                           text=True, timeout=1800, encoding="utf-8",
                           errors="replace")
        print(r.stdout.strip())
        if r.stderr.strip():
            print("  STDERR:", r.stderr.strip()[-1500:])
        print(f"  --> exit code {r.returncode}"
              + ("  (0xC0000005 = ACCESS_VIOLATION)"
                 if r.returncode == -1073741819 else ""))
    except subprocess.TimeoutExpired:
        print("  --> TIMEOUT (1800s)")

print("\n=== psutil available? ===")
try:
    import psutil
    print("  yes,", psutil.__version__)
except ImportError:
    print("  NO - psutil missing, RSS logging will fail")