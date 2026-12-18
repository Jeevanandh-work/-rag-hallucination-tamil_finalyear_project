"""Instrument transformers' Windows pread load path to find where commit dies.

Failure under test: OSError 1455 at modeling_utils.py:4470
    file_pointer = safe_open(file, framework="pt", device=device, backend=backend)
Standalone, that exact call succeeds with commit_free=4.7 GiB and uses no commit.
So something upstream (model construction) must be eating headroom first.
"""
import ctypes
import os
import sys
import time

from psutil import Process

P = Process()


class MS(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def commit_free_gib():
    m = MS()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPageFile / 1024 ** 3, m.ullTotalPageFile / 1024 ** 3


def rep(tag):
    cf, lim = commit_free_gib()
    priv = P.memory_info().private / 1024 ** 3
    print(f"{tag:<44} commit_free={cf:6.2f}  limit={lim:6.2f}  "
          f"priv={priv:6.2f} GiB", flush=True)
    return cf


rep("start")

import torch  # noqa: E402
rep("after torch import")

import transformers.modeling_utils as mu  # noqa: E402
from transformers import AutoModelForCausalLM, BitsAndBytesConfig  # noqa: E402

rep("after transformers import")

CALLS = {"n": 0}
_orig = mu.safe_open


def probe_safe_open(*a, **k):
    CALLS["n"] += 1
    cf, lim = commit_free_gib()
    name = os.path.basename(str(a[0])) if a else "?"
    print(f"    safe_open #{CALLS['n']}  limit={lim:5.2f} free={cf:5.2f} GiB  "
          f"priv={P.memory_info().private / 1024 ** 3:5.2f}  "
          f"implied_others={lim - cf - P.memory_info().private / 1024 ** 3:5.2f}  "
          f"backend={k.get('backend')}  {name}", flush=True)
    try:
        out = _orig(*a, **k)
    except Exception as exc:
        cf2, lim2 = commit_free_gib()
        print(f"      -> FAILED limit={lim2:5.2f} free={cf2:5.2f} "
              f"priv={P.memory_info().private / 1024 ** 3:5.2f}  "
              f"{type(exc).__name__}: {exc}", flush=True)
        raise
    cf2, lim2 = commit_free_gib()
    print(f"      -> ok, limit={lim2:5.2f} free now {cf2:5.2f} GiB", flush=True)
    return out


mu.safe_open = probe_safe_open


def prewarm(target_gib=10.0, chunk_mib=128):
    k = ctypes.windll.kernel32
    k.VirtualAlloc.restype = ctypes.c_void_p
    k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                               ctypes.c_uint32, ctypes.c_uint32]
    k.VirtualFree.restype = ctypes.c_int
    k.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                              ctypes.c_uint32]
    MC, MR, MREL = 0x1000, 0x2000, 0x8000
    chunk = chunk_mib * 1024 * 1024
    rep("prewarm start")
    blocks = []
    while len(blocks) * chunk / 1024 ** 3 < target_gib:
        ctypes.set_last_error(0)
        p = k.VirtualAlloc(None, chunk, MC | MR, 0x04)
        if not p:
            print(f"  stopped at {len(blocks)} blocks", flush=True)
            break
        blocks.append(p)
    rep(f"prewarm holding {len(blocks) * chunk / 1024 ** 3:.2f} GiB")
    for p in blocks:
        k.VirtualFree(p, 0, MREL)
    rep(f"prewarm released ({len(blocks)} blocks)")


prewarm(target_gib=16.0)
rep("after prewarm, before from_pretrained")

REPO = "meta-llama/Llama-3.1-8B-Instruct"
rep("before from_pretrained")
t0 = time.time()
try:
    m = AutoModelForCausalLM.from_pretrained(
        REPO,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ),
        device_map="cuda",
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
except Exception as exc:
    rep(f"FAILED after {time.time() - t0:.1f}s")
    print(f"  {type(exc).__name__}: {exc}", flush=True)
    print(f"  safe_open calls made: {CALLS['n']}", flush=True)
    sys.exit(6)

rep(f"SUCCESS after {time.time() - t0:.1f}s")
print(f"  VRAM alloc={torch.cuda.memory_allocated() / 1024 ** 3:.3f} GiB "
      f"peak={torch.cuda.max_memory_allocated() / 1024 ** 3:.3f} GiB",
      flush=True)
