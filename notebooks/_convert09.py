"""Convert tamil-llama pytorch_model-*.bin -> .safetensors, shard by shard.

Reason: every CUDA load of the original .bin dies at tensor 1/291 with
0xC0000005, while fp16_cpu loads fine and Mistral (safetensors) loads fine on
the same GPU. The structural difference is torch.load(mmap=True) views being
moved to CUDA. Materializing each shard once with mmap=False and re-saving as
safetensors puts this model on the exact code path that already works.

Each shard runs in its OWN subprocess so a native crash cannot kill the harness.
"""
import json
import os
import shutil
import subprocess
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import psutil

REPO = "abhinand/tamil-llama-7b-instruct-v0.2"
HF_HOME = os.environ.get("HF_HOME", "D:/hf_cache")
SRC_SNAP = os.path.join(
    HF_HOME, "hub", "models--abhinand--tamil-llama-7b-instruct-v0.2",
    "snapshots", "94259494a475b9a6718e4463519d87b592dd50c5")
# C: (the project drive) has only ~4.3 GiB free; the output is ~12.8 GiB.
# D: holds the HF cache and has >200 GiB free, so build the model there.
DST = os.path.join(HF_HOME, "local_models",
                   "tamil-llama-7b-instruct-v0.2-safetensors")
os.makedirs(DST, exist_ok=True)

print("=" * 74)
print("CONVERT: .bin -> .safetensors (shard by shard, one subprocess each)")
print("=" * 74)
p = psutil.Process()
vm = psutil.virtual_memory()
print(f"\n  free RAM before : {vm.available / 2**30:.2f} GiB")
print(f"  free disk (C:)  : {shutil.disk_usage('C:/').free / 2**30:.1f} GiB")
print(f"  free disk (dest): {shutil.disk_usage(os.path.splitdrive(os.path.abspath(DST))[0] + os.sep).free / 2**30:.1f} GiB")
print(f"  source snapshot : {SRC_SNAP}")
print(f"  dest            : {DST}")

if not os.path.isdir(SRC_SNAP):
    print("  ERROR: source snapshot missing")
    sys.exit(1)

_src_size = sum(os.path.getsize(os.path.join(SRC_SNAP, f))
                for f in os.listdir(SRC_SNAP) if f.endswith(".bin"))
_free_dst = shutil.disk_usage(
    os.path.splitdrive(os.path.abspath(DST))[0] + os.sep).free
if _free_dst < _src_size * 1.05:
    print(f"\n  ABORT: dest drive has {_free_dst / 2**30:.1f} GiB free but needs "
          f"~{_src_size / 2**30:.1f} GiB")
    sys.exit(1)

# --- 1. copy the small non-weight files -------------------------------------
SMALL = ["config.json", "generation_config.json", "tokenizer.model",
         "tokenizer_config.json", "special_tokens_map.json",
         "added_tokens.json", "pytorch_model.bin.index.json"]
print("\n[1] copying small files")
for fn in SMALL:
    s = os.path.join(SRC_SNAP, fn)
    if not os.path.exists(s):
        print(f"    {fn:<32} absent in source (skipping)")
        continue
    shutil.copy2(s, os.path.join(DST, fn))
    print(f"    {fn:<32} copied ({os.path.getsize(s)} bytes)")

# --- 2. convert each shard in a subprocess ----------------------------------
code = r'''
import os, sys, time, traceback
os.environ.setdefault("HF_HUB_DISABLE_XET","1")
os.environ["HF_HUB_OFFLINE"]="1"
import torch, psutil
from safetensors.torch import save_file
src, dst = sys.argv[1], sys.argv[2]
p = psutil.Process()
t0 = time.time()
print(f"    mmap=False torch.load ...", flush=True)
sd = torch.load(src, map_location="cpu", weights_only=True, mmap=False)
print(f"    loaded {len(sd)} tensors in {time.time()-t0:.1f}s "
      f"RSS={p.memory_info().rss/2**30:.2f} GiB", flush=True)
# safetensors requires contiguous, non-shared tensors
fixed = {}
bad = []
for k, v in sd.items():
    if not hasattr(v, "dtype"):
        bad.append((k, type(v).__name__))
        continue
    t = v
    if not t.is_contiguous():
        t = t.contiguous()
    fixed[k] = t
if bad:
    print(f"    non-tensor entries: {bad}", flush=True)
t1 = time.time()
save_file(fixed, dst)
print(f"    save_file -> {os.path.getsize(dst)/2**30:.2f} GiB "
      f"in {time.time()-t1:.1f}s RSS={p.memory_info().rss/2**30:.2f} GiB",
      flush=True)
print(f"    dtypes={sorted({str(t.dtype) for t in fixed.values()})}", flush=True)
'''
conv_tmp = os.path.join(os.environ.get("TEMP", "."), "_conv09.py")
open(conv_tmp, "w", encoding="utf-8").write(code)

src_index = json.load(open(os.path.join(SRC_SNAP, "pytorch_model.bin.index.json"),
                           encoding="utf-8"))
old_map = src_index["weight_map"]
bin_files = sorted({v for v in old_map.values()})
total_size = src_index.get("metadata", {}).get("total_size", 0)

print(f"\n[2] converting {len(bin_files)} shards "
      f"(total {total_size / 2**30:.2f} GiB)")
new_map = {}
all_ok = True
for bf in bin_files:
    stem = bf.replace("pytorch_model-", "model-").replace(".bin", ".safetensors")
    out = os.path.join(DST, stem)
    print(f"\n  --- {bf} -> {stem} ---")
    if os.path.exists(out) and os.path.getsize(out) > 1024:
        print("    already converted, skipping")
        new_map.update({k: stem for k, v in old_map.items() if v == bf})
        continue
    r = subprocess.run([sys.executable, conv_tmp,
                        os.path.join(SRC_SNAP, bf), out],
                       capture_output=True, text=True, timeout=3600,
                       encoding="utf-8", errors="replace")
    print((r.stdout or "").strip())
    if (r.stderr or "").strip():
        keep = [l for l in r.stderr.splitlines() if "triton" not in l.lower()]
        if keep:
            print("    stderr:", "\n".join(keep)[-600:])
    if r.returncode != 0:
        all_ok = False
        print(f"    FAILED exit={r.returncode}"
              + ("  (0xC0000005 ACCESS_VIOLATION)"
                 if r.returncode == -1073741819 else ""))
        break
    new_map.update({k: stem for k, v in old_map.items() if v == bf})

if not all_ok:
    print("\nCONVERSION FAILED - stopping before index write")
    sys.exit(1)

# --- 3. write the safetensors index -----------------------------------------
new_size = sum(os.path.getsize(os.path.join(DST, s)) for s in set(new_map.values()))
print("\n[3] writing model.safetensors.index.json")
with open(os.path.join(DST, "model.safetensors.index.json"), "w",
          encoding="utf-8") as f:
    json.dump({"metadata": {"total_size": new_size}, "weight_map": new_map},
              f, indent=1)

print(f"\n  weight files : {len(set(new_map.values()))}")
print(f"  tensors      : {len(new_map)}  (index listed {len(old_map)})")
print(f"  on disk      : {new_size / 2**30:.2f} GiB")
print(f"  free RAM     : {psutil.virtual_memory().available / 2**30:.2f} GiB")
missing = set(old_map) - set(new_map)
extra = set(new_map) - set(old_map)
print(f"  tensors missing vs original: {len(missing)}")
if missing:
    print("   ", list(missing)[:5])
print(f"  tensors extra: {len(extra)}")
print("\nCONVERSION OK")
print(f"\nUse this local path in script 09: {DST}")
