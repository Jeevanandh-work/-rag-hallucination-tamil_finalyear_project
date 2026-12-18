import os
import sys
import time
import traceback

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
import psutil
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

REPO = "abhinand/tamil-llama-7b-instruct-v0.2"
p = psutil.Process()


def vm(tag):
    m = p.memory_info()
    print(f"  {tag:<30} RSS={m.rss / 2**30:6.2f} GiB", flush=True)


print("=" * 74)
print("CLEAN-GPU 4-bit load + smoke test")
print("=" * 74)
f, t = torch.cuda.mem_get_info(0)
print(f"\n  VRAM free={f / 2**30:.2f} GiB  total={t / 2**30:.2f} GiB", flush=True)
vm("start")

tok = AutoTokenizer.from_pretrained(REPO)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
print(f"  tokenizer OK: {type(tok).__name__}", flush=True)

t0 = time.time()
try:
    model = AutoModelForCausalLM.from_pretrained(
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
except BaseException as e:
    print(f"\n  FAILED: {type(e).__name__}: {e}", flush=True)
    traceback.print_exc(limit=6)
    print(f"\n  VRAM free now={torch.cuda.mem_get_info(0)[0] / 2**30:.2f} GiB")
    sys.exit(9)
model.eval()
print(f"  LOADED in {time.time() - t0:.1f}s", flush=True)
vm("after load")
print(f"  class={type(model).__name__} is_quantized={model.is_quantized}",
      flush=True)
print(f"  Linear4bit modules="
      f"{sum(1 for m in model.modules() if 'Linear4bit' in type(m).__name__)}",
      flush=True)
print(f"  VRAM alloc={torch.cuda.memory_allocated() / 2**30:.3f} GiB  "
      f"free={torch.cuda.mem_get_info(0)[0] / 2**30:.3f} GiB", flush=True)

SYS = ("கொடுக்கப்பட்ட பத்தியைப் பயன்படுத்தி கேள்விக்கு துல்லியமாகவும் "
       "சுருக்கமாகவும் பதிலளிக்கவும். பதில் பத்தியில் இல்லை எனில், "
       "'பதில் இல்லை.' என எழுதவும்.")
INSTR = ("பத்தி: பன்னாட்டு உலக பழங்குடிகள் நாள் ஆகத்து 9 அன்று "
         "கொண்டாடப்படுகிறது.\n\nகேள்வி: மனித உரிமைகள் பற்றிய ஐக்கிய நாடுகள் "
         "பிரகடனம் எந்த ஆண்டில் ஏற்றுக்கொள்ளப்பட்டது?")
prompt = f"{SYS}\n\n### Instruction:\n{INSTR}\n\n### Response:\n"
ins = tok(prompt, return_tensors="pt").to(model.device)
n = int(ins["input_ids"].shape[1])
print(f"\n  prompt tokens={n}", flush=True)

t1 = time.time()
with torch.inference_mode():
    out = model.generate(
        **ins, max_new_tokens=60, do_sample=False, num_beams=1,
        temperature=None, top_p=None, top_k=None, repetition_penalty=1.1,
        pad_token_id=tok.pad_token_id, tokenizer=tok,
        stop_strings=["(", "\n\n"])
torch.cuda.synchronize()
dt = time.time() - t1
new = out[0, n:]
txt = tok.decode(new, skip_special_tokens=True).strip()
print(f"  generation OK in {dt:.1f}s  tokens={int(new.shape[0])}", flush=True)
print(f"  VRAM peak={torch.cuda.max_memory_allocated() / 2**30:.3f} GiB",
      flush=True)
print(f"\n  ANSWER: {txt!r}")
print("\n  SUCCESS - model is usable")