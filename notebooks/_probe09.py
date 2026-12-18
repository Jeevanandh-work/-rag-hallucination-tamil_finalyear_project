import json
import os
import shutil
import traceback

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

from huggingface_hub import HfApi, hf_hub_download

REPO = "abhinand/tamil-llama-7b-instruct-v0.2"
api = HfApi()

print("=" * 78)
print("ACCESS PROBE:", REPO)
print("=" * 78)

print("\n--- [A] free disk space on HF_HOME ---")
home = os.environ.get("HF_HOME", "D:/hf_cache")
drive = os.path.splitdrive(os.path.abspath(home))[0] + "\\"
print(f"  HF_HOME      = {home}")
print(f"  resolved to  = {os.path.abspath(home)}")
free = shutil.disk_usage(os.path.abspath(home)).free / 1024 ** 3
total = shutil.disk_usage(os.path.abspath(home)).total / 1024 ** 3
print(f"  disk free    = {free:.1f} GiB of {total:.1f} GiB")
print(f"  need (fp16)  = ~13.5 GiB  -> {'OK' if free > 20 else 'INSUFFICIENT'}")

print("\n--- [B] repo metadata (is it gated / private / missing?) ---")
info = None
try:
    info = api.model_info(REPO)
    print(f"  model_info OK")
    print(f"  gated          = {info.gated}")
    print(f"  private        = {info.private}")
    print(f"  downloads      = {info.downloads}")
    print(f"  lastModified   = {info.lastModified}")
    print(f"  pipeline_tag   = {getattr(info, 'pipeline_tag', None)}")
    print(f"  library_name   = {getattr(info, 'library_name', None)}")
    sibs = [s.rfilename for s in info.siblings]
    print(f"  n_files        = {len(sibs)}")
    for f in sorted(sibs):
        print(f"      {f}")
except Exception as exc:
    print(f"  model_info FAILED: {type(exc).__name__}")
    print("  " + "\n  ".join(str(exc).splitlines()[:12]))

print("\n--- [C] can we read tokenizer_config.json without auth? ---")
try:
    p = hf_hub_download(REPO, "tokenizer_config.json")
    cfg = json.load(open(p, encoding="utf-8"))
    print("  tokenizer_config.json DOWNLOADED (public / already-granted)")
    ct = cfg.get("chat_template")
    print(f"  chat_template in config : {None if ct is None else type(ct).__name__}")
    if ct is not None:
        s = ct if isinstance(ct, str) else json.dumps(ct)
        print(f"  chat_template length    = {len(s)} chars")
        print(f"  chat_template head      : {s[:300]}")
    print(f"  bos_token               = {cfg.get('bos_token')}")
    print(f"  eos_token               = {cfg.get('eos_token')}")
    print(f"  model_max_length        = {cfg.get('model_max_length')}")
except Exception as exc:
    print(f"  FAILED: {type(exc).__name__}")
    print("  " + "\n  ".join(str(exc).splitlines()[:14]))
    print("\n  full traceback:")
    traceback.print_exc()

print("\n--- [D] config.json (architecture / quantization hints) ---")
try:
    p = hf_hub_download(REPO, "config.json")
    cfg = json.load(open(p, encoding="utf-8"))
    for k in ["model_type", "architectures", "hidden_size", "num_hidden_layers",
              "num_attention_heads", "torch_dtype", "max_position_embeddings",
              "vocab_size", "pretraining_tp"]:
        print(f"  {k:<24}= {cfg.get(k)}")
except Exception as exc:
    print(f"  FAILED: {type(exc).__name__}: {str(exc)[:200]}")

print("\n--- [E] tokenizer.model presence ---")
for fn in ["tokenizer.model", "tokenizer.json"]:
    try:
        hf_hub_download(REPO, fn)
        print(f"  {fn:<18} present")
    except Exception as exc:
        print(f"  {fn:<18} MISSING/INACCESSIBLE ({type(exc).__name__})")

print("\n" + "=" * 78)