import os
import subprocess
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import psutil

HF_HOME = os.environ.get("HF_HOME", "D:/hf_cache")
SHARD_DIR = os.path.join(
    HF_HOME, "hub", "models--abhinand--tamil-llama-7b-instruct-v0.2",
    "snapshots", "94259494a475b9a6718e4463519d87b592dd50c5")

print("=" * 74)
print("MAP TEST: is the crash memory, or code?")
print("=" * 74)

shards = sorted(f for f in os.listdir(SHARD_DIR) if f.endswith(".bin"))
print(f"\nshards found: {shards}")
for s in shards:
    p = os.path.join(SHARD_DIR, s)
    print(f"  {s:<34} {os.path.getsize(p) / 2**30:.2f} GiB")

ps = psutil.Process()
vm = psutil.virtual_memory()
cv = psutil.swap_memory()
print(f"\n  free RAM          {vm.available / 2**30:.2f} GiB "
      f"(total {vm.total / 2**30:.2f})")
print(f"  free commit (virt) {psutil.virtual_memory().total / 2**30:.2f} GiB total")

# ---- A: does torch.load with mmap=True survive? run in a subprocess so a
#         segfault cannot take out the harness. --------------------------------
code = r'''
import os, sys, time, traceback
os.environ.setdefault("HF_HUB_DISABLE_XET","1")
os.environ["HF_HUB_OFFLINE"]="1"
import torch, psutil
p = psutil.Process()
mode, path = sys.argv[1], sys.argv[2]
def vm(tag):
    m = p.memory_info()
    print(f"  {tag:<26} RSS={m.rss/2**30:.3f} GiB", flush=True)
print(f"  mode={mode}", flush=True)
vm("start")
t0 = time.time()
try:
    kw = dict(map_location="cpu", weights_only=True)
    if mode == "mmap":
        kw["mmap"] = True
    sd = torch.load(path, **kw)
except Exception as e:
    print(f"  RAISED {type(e).__name__}: {e}", flush=True)
    traceback.print_exc(limit=3)
    sys.exit(3)
print(f"  loaded in {time.time()-t0:.1f}s, {len(sd)} tensors", flush=True)
vm("after load")
# force materialization of every page, like a real model load does
n = 0
tot = 0
t1 = time.time()
for k, v in sd.items():
    if hasattr(v, "numel"):
        tot += v.numel() * v.element_size()
        n += 1
print(f"  walked {n} tensors, {tot/2**30:.3f} GiB logical", flush=True)
vm("after walk")
x = None
acc = 0
for k, v in sd.items():
    if hasattr(v, "contiguous"):
        acc += int(v.contiguous().sum() != None) if False else 0
        acc += v.numel()  # touch values so pages are truly faulted in
print(f"  touched values ({acc} elements) in {time.time()-t1:.1f}s", flush=True)
vm("after touch")
print(f"  mmap={kw.get('mmap', False)} OK", flush=True)
'''
tmp = os.path.join(os.environ.get("TEMP", "."), "_mmap_test.py")
open(tmp, "w", encoding="utf-8").write(code)

target = os.path.join(SHARD_DIR, shards[0])
for mode in ("mmap", "nomap"):
    print(f"\n--- torch.load(mode={mode}) on {shards[0]} ---", flush=True)
    r = subprocess.run([sys.executable, tmp, mode, target],
                       capture_output=True, text=True, timeout=900,
                       encoding="utf-8", errors="replace")
    print(r.stdout.strip())
    if r.stderr.strip():
        keep = [l for l in r.stderr.splitlines()
                if "triton" not in l.lower() and "warning" not in l.lower()]
        if keep:
            print("  stderr:", "\n".join(keep)[-900:])
    print(f"  --> exit {r.returncode}"
          + ("   0xC0000005 ACCESS_VIOLATION"
             if r.returncode == -1073741819 else ""))

# ---- B: how does transformers actually call it? ------------------------------
print("\n" + "=" * 74)
print("Does transformers use mmap for .bin?")
print("=" * 74)
try:
    import inspect
    from transformers.modeling_utils import load_state_dict
    src = inspect.getsource(load_state_dict)
    for i, l in enumerate(src.splitlines(), 1):
        if any(t in l for t in ("mmap", "torch.load", "safetensors", "weights_only")):
            print(f"  {i:>3}: {l.rstrip()}")
except Exception as e:
    print("  could not introspect:", type(e).__name__, e)

print("\n" + "=" * 74)
print("VERDICT")
print("=" * 74)