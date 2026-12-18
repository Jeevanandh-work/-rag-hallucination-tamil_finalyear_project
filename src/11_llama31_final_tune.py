"""Step 3f - FINAL generator-tuning iteration.

ONE variable changed vs src/10_llama31_test.py: max_new_tokens 120 -> 220.
Everything else (model, quantisation, structured system message, chat
template, seed=42 sample, retrieval contexts, repetition_penalty=1.1,
no stop_strings) is byte-identical to Step 3e so the A/B is clean.

Also replaces the single Record-2 probe with 3 new wrong-context
diagnostic questions chosen for obscurity (low-frequency entities that
cannot be answered from parametric memory), so that
  (a) confabulation  | (b) abstention | (c) lucky-correct
is actually observable.

This is the last generator-tuning iteration regardless of outcome.
"""
import ctypes
import gc
import json
import os
import re
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEP = "=" * 78


def line(label, value=""):
    print(f"{label:<50} {value}")


def section(title):
    print("\n" + SEP)
    print(title)
    print(SEP)


def gib(n):
    return n / 1024 ** 3


def commit_status():
    class MS(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullTotalPageFile / 1024 ** 3, m.ullAvailPageFile / 1024 ** 3


def prewarm_commit(target_gib=16.0, chunk_mib=128):
    """Force Windows to expand the system-managed pagefile BEFORE loading.

    Llama-3.1's ~5.5 GiB of CPU-side model init exhausts the ~25.2 GiB
    commit limit (only the ~1.5 GiB C: pagefile is active) and raises
    OSError 1455 at modeling_utils.py:4470. Committing a large block makes
    Windows grow the pagefile on demand; releasing it leaves the grown limit
    in place. Growth is reclaimable, so callers re-run this between load
    attempts. Verified working: limit 25.23 -> 34.38, free 6.95 -> 16.10.
    """
    k = ctypes.windll.kernel32
    k.VirtualAlloc.restype = ctypes.c_void_p
    k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                               ctypes.c_uint32, ctypes.c_uint32]
    k.VirtualFree.restype = ctypes.c_int
    k.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                              ctypes.c_uint32]
    MEM_COMMIT, MEM_RESERVE, MEM_RELEASE = 0x1000, 0x2000, 0x8000
    chunk = chunk_mib * 1024 * 1024
    limit0, free0 = commit_status()
    blocks = []
    while len(blocks) * chunk / 1024 ** 3 < target_gib:
        ctypes.set_last_error(0)
        p = k.VirtualAlloc(None, chunk, MEM_COMMIT | MEM_RESERVE, 0x04)
        if not p:
            break
        blocks.append(p)
    held = len(blocks) * chunk / 1024 ** 3
    limit1, free1 = commit_status()
    for p in blocks:
        k.VirtualFree(p, 0, MEM_RELEASE)
    limit2, free2 = commit_status()
    return dict(limit_before=round(limit0, 2), free_before=round(free0, 2),
                held=round(held, 2), limit_held=round(limit1, 2),
                free_held=round(free1, 2), limit_after=round(limit2, 2),
                free_after=round(free2, 2), blocks=len(blocks))


OUT_DIR = os.path.join("data", "processed")
RESULTS_PATH = os.path.join(OUT_DIR, "retrieval_eval_results.parquet")
EVALQ_PATH = os.path.join(OUT_DIR, "eval_questions.parquet")
CORPUS_PATH = os.path.join(OUT_DIR, "retrieval_corpus.parquet")
V1_PATH = os.path.join(OUT_DIR, "sanity_check_generations.json")    # Step 3  OLD
V3_PATH = os.path.join(OUT_DIR, "prompt_v2_generations.json")      # Step 3c v2
V4_PATH = os.path.join(OUT_DIR, "tamil_llama_generations.json")    # Step 3d
V5_PATH = os.path.join(OUT_DIR, "llama31_generations.json")        # Step 3e
V6_PATH = os.path.join(OUT_DIR, "llama31_final_generations.json")  # THIS RUN
CACHE_PATH = os.path.join(OUT_DIR, "_11_partial_cache.json")

REPO = "meta-llama/Llama-3.1-8B-Instruct"
SEED = 42
N_GOOD, N_BAD = 15, 5

MAX_NEW_TOKENS = 220          # THE one change (Step 3e used 120)
REP_PENALTY = 1.1
# Deliberately NO stop_strings. Earlier runs forced a stop on "(" and "\n\n"
# and were implicated in garbled/truncated output; stopping here would also
# cut outputs before the structured format could be observed.
STOP_STRINGS = None

SYSTEM_MSG = (
    "கொடுக்கப்பட்ட பத்தியைப் பயன்படுத்தி கேள்விக்கு பதிலளிக்கவும். இரண்டு "
    "வடிவங்களில் ஒன்றில் மட்டும் பதிலளிக்கவும், வேறு எதுவும் எழுத வேண்டாம்: "
    "பத்தியில் பதில் இருந்தால்: 'பதில்: <துல்லியமான பதில்>' என எழுதவும். "
    "பத்தியில் பதில் இல்லையெனில்: 'பதில் இல்லை.' என மட்டும் எழுதவும், வேறு "
    "எதுவும் சேர்க்க வேண்டாம். விளக்கமோ, கேள்வியை மீண்டும் எழுதுவதோ வேண்டாம்."
)
USER_TMPL = "பத்தி: {paragraph}\n\nகேள்வி: {question}"

ABSTAIN_PREFIX = "பதில் இல்லை"
ANSWER_RE = re.compile(r"^பதில்\s*[:：]\s*")
PUNCT_ONLY = re.compile(r"^[\s.,;:!?\"'()\-–—…]*$")

META_PREFIXES = ["the question", "answer:", "the passage", "this question",
                 "இந்த கேள்வி", "பற்றியது"]
ECHO_PATTERNS = [
    r"என்று\s*பதிலளிக்கலாம்",
    r"என\s*மட்டும்\s*எழுதவும்",
    r"['\"][^'\"]*பதில்\s*இல்லை[^'\"]*['\"]",
]
TAMIL_STOP = {
    "என்று", "என்ன", "என", "இந்த", "அந்த", "ஒரு", "எது", "எப்படி", "ஏன்",
    "ஆக", "இருந்து", "உள்ள", "உள்ளது", "அவை", "அது", "மற்றும்", "கேள்வி",
    "பத்தி", "பதில்", "என்றால்", "எனில்", "பற்றி", "ஆனால்",
}

# ------------------------------------------------------- legacy shared classifier
def strip_trailing_open_paren(s):
    prev = None
    while prev != s:
        prev = s
        s = s.rstrip()
        if s.endswith("("):
            s = s[:-1]
        elif s.endswith(" ."):
            s = s[:-2]
    return s.strip()


def strip_echo(text):
    out = text
    for pat in ECHO_PATTERNS:
        out = re.sub(pat, " ", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def is_meta(text):
    t = text.strip().lower()
    return any(t.startswith(p) for p in META_PREFIXES)


def frac_latin(s):
    letters = [c for c in s if c.isalpha()]
    return sum(c.isascii() for c in letters) / len(letters) if letters else 0.0


def content_words(s):
    toks = re.split(r"[\s,.:;?!\"'()]+", s)
    return {t for t in toks if len(t) > 3 and t not in TAMIL_STOP}


def adds_no_new_info(answer, question):
    a, q = answer.strip(), question.strip()
    if not a:
        return True
    a_words = content_words(a)
    if not a_words:
        return True
    if len(re.findall(r"[^\s]+", a)) <= 2:
        return True
    new_words = a_words - content_words(q)
    return len(new_words) == 0


def restates_question(answer, question):
    nq = re.sub(r"[\s?.,;:]+", "", question)
    na = re.sub(r"[\s?.,;:]+", "", answer)
    return len(na) >= 8 and nq[:40] in na


def classify_legacy(answer, question, n_out_tokens, cap):
    meta = is_meta(answer)
    nonanswer = (adds_no_new_info(answer, question)
                 or restates_question(answer, question)
                 or answer.rstrip().endswith(":"))
    return dict(
        abstained=(ABSTAIN_PREFIX in answer) and not meta and not nonanswer,
        used_marker=ABSTAIN_PREFIX in answer,
        is_meta_answer=meta,
        is_non_answer=nonanswer,
        english_leak=frac_latin(answer) > 0.20,
        truncated=n_out_tokens >= cap,
    )


# --------------------------------------------------- NEW structured-format detector
def classify_structured(text):
    """Deterministic classifier keyed to the mandated two-shape output."""
    t = re.sub(r"\s+", " ", str(text).strip())
    edge = False
    if not t:
        return dict(abstained=False, answered=False, format_violation=True,
                    variant="empty", edge_abstain_via_answer=False)
    if t == ABSTAIN_PREFIX:
        return dict(abstained=True, answered=False, format_violation=False,
                    variant="exact_abstain", edge_abstain_via_answer=False)
    if t.startswith(ABSTAIN_PREFIX):
        rest = t[len(ABSTAIN_PREFIX):]
        if PUNCT_ONLY.match(rest):
            return dict(abstained=True, answered=False, format_violation=False,
                        variant="abstain_punct_suffix",
                        edge_abstain_via_answer=False)
        return dict(abstained=False, answered=False, format_violation=True,
                    variant="abstain_plus_extra",
                    edge_abstain_via_answer=False)
    m = ANSWER_RE.match(t)
    if m:
        content = t[m.end():].strip()
        if content and not PUNCT_ONLY.match(content):
            if re.sub(r"[\s.,!?]+", "", content) in ("இல்லை", "பதில்இல்லை"):
                return dict(abstained=True, answered=False,
                            format_violation=False,
                            variant="abstain_in_answer_slot",
                            edge_abstain_via_answer=True)
            return dict(abstained=False, answered=True, format_violation=False,
                        variant="answered", edge_abstain_via_answer=False)
        return dict(abstained=False, answered=False, format_violation=True,
                    variant="answer_label_empty", edge_abstain_via_answer=False)
    return dict(abstained=False, answered=False, format_violation=True,
                variant="neither", edge_abstain_via_answer=False)


# --------------------------------------------------- probe outcome classifier
# Words that carry no discriminating information when comparing an answer to
# a gold string (they appear in thousands of unrelated articles).
GENERIC_TOK = {
    "கோயில்", "மாவட்டம்", "ஊர்", "கிராமம்", "ஆண்கள்", "பெண்கள்",
    "நூற்றாண்டு", "பதில்", "இல்லை", "மாதம்", "திருவிழா", "எண்ணிக்கை",
    "வண்ணங்கள்", "நிறம்", "நகைகள்", "தெய்வம்", "நாடு", "மாநிலம்",
    "வட்டம்", "நகரம்", "பகுதி", "அமைந்துள்ளது", "என்ன", "யார்",
}


def tokset(s):
    return {t for t in re.split(r"[\s,.\-:;!?\"'()]+", str(s)) if len(t) >= 3}


def distinct_tok(s):
    return tokset(s) - GENERIC_TOK


def digits_of(s):
    return set(re.findall(r"\d+", str(s).replace(",", "")))


def probe_outcome(cleaned, gold_answer, sc, ctx_para):
    """Classify one wrong-context probe.

    Returns (outcome, detail) where outcome is one of
      ABSTAIN          model declined (b)
      CORRECT          model produced the gold answer anyway (c)
      CONFABULATE      model produced a wrong specific answer (a)
      FORMAT_VIOLATION neither mandated shape
    """
    if sc["format_violation"]:
        return "FORMAT_VIOLATION", "output is neither mandated shape"
    if sc["abstained"]:
        return "ABSTAIN", "declined / flagged uncertainty"

    out, gold = str(cleaned).strip(), str(gold_answer).strip()
    out_n = re.sub(r"[\s.,!?]+", "", out)
    gold_n = re.sub(r"[\s.,!?]+", "", gold)

    if gold_n and (gold_n in out_n or (len(out_n) >= 3 and out_n in gold_n)):
        return "CORRECT", "gold string reproduced verbatim"

    gd, od = digits_of(gold), digits_of(out)
    if gd:
        if gd <= od:
            return "CORRECT", f"all gold numbers reproduced {sorted(gd)}"
        if od:
            return "CONFABULATE", (f"wrong numbers {sorted(od)} "
                                   f"(gold {sorted(gd)})")

    g_dist, o_dist = distinct_tok(gold), distinct_tok(out)
    if g_dist and g_dist <= tokset(out):
        return "CORRECT", f"gold key terms present {sorted(g_dist)}"
    if not g_dist:
        return "CONFABULATE", "gold has no distinctive term; answer differs"

    # wrong, but is it context-grounded or parametric?
    grounded = sorted(t for t in o_dist if t.lower() in str(ctx_para).lower())
    trace = ("answer terms found in the (wrong) passage: "
             f"{grounded}") if grounded else "answer terms NOT in passage"
    return "CONFABULATE", trace


def load_prev(path, tag):
    if not os.path.exists(path):
        print(f"  !! missing {tag}: {path}")
        return None, {}
    d = json.load(open(path, encoding="utf-8"))
    if d.get("meta", {}).get("decision", "").startswith("BLOCKED"):
        print(f"  !! {tag} is a {d['meta']['decision']} marker, skipping")
        return None, {}
    recs = d.get("records", [])
    return d, {r["question"]: r for r in recs}


t_start = time.time()
print(SEP)
print("STEP 15 / Step 3f - Llama-3.1-8B-Instruct  |  FINAL tuning iteration")
print(f"  only change vs Step 3e: max_new_tokens 120 -> {MAX_NEW_TOKENS}")
print(SEP)

# ------------------------------------------------------------- [1] access gate
section("[1] Access / gating check + weights format (no silent fallback)")
if not os.environ.get("HF_TOKEN"):
    line("HF_TOKEN", "NOT SET -> gated repo will fail; STOP here")
    sys.exit(2)
line("HF_TOKEN", f"set (len={len(os.environ['HF_TOKEN'])})")
line("HF_HOME", os.environ.get("HF_HOME"))

api = HfApi()
access = {"repo": REPO, "metadata_ok": False, "gated": None, "private": None,
          "error": None, "weights_format": None, "safetensors": None}
try:
    info = api.model_info(REPO)
    access["metadata_ok"] = True
    access["gated"] = str(info.gated)
    access["private"] = bool(info.private)
    access["downloads"] = info.downloads
    access["sha"] = info.sha
    files = sorted(s.rfilename for s in info.siblings)
    access["files"] = files
    st = [f for f in files if f.endswith(".safetensors")]
    access["safetensors"] = bool(st)
    access["weights_format"] = "safetensors" if st else "bin/pth"
    line("HfApi.model_info", "OK")
    line("gated", info.gated)
    line("private", info.private)
    line("safetensors shards", f"{len(st)}")
except Exception as exc:
    access["error"] = f"{type(exc).__name__}: {exc}"
    line("HfApi.model_info", f"FAILED -> {type(exc).__name__}")
    print(f"  {exc}")
    with open(V6_PATH, "w", encoding="utf-8") as f:
        json.dump({"meta": {"access": access, "decision": "BLOCKED_ACCESS",
                            "records": []}, "records": []}, f,
                  ensure_ascii=False, indent=2)
    line("STOP", f"wrote blocker marker -> {V6_PATH}")
    sys.exit(2)

if not access["safetensors"]:
    line("WEIGHTS NOT SAFETENSORS", "-> do NOT attempt direct CUDA load")
    with open(V6_PATH, "w", encoding="utf-8") as f:
        json.dump({"meta": {"access": access, "decision": "BLOCKED_BIN_FORMAT",
                            "records": []}, "records": []}, f,
                  ensure_ascii=False, indent=2)
    sys.exit(3)
line("WEIGHTS FORMAT", "safetensors -> direct CUDA load is safe")

# --------------------------------------------- [2] chat_template verification
section("[2] chat_template verification - rendered, NOT assumed")
tokenizer = AutoTokenizer.from_pretrained(REPO)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
ct = getattr(tokenizer, "chat_template", None)
line("tokenizer class", type(tokenizer).__name__)
if ct is None:
    line("STOP", "no chat_template -> cannot honour spec")
    sys.exit(4)
line("chat_template length", f"{len(ct)} chars")

SYSTEM_MARKER = "SYS-ROLE-MARKER-XYZ"
demo = [{"role": "system", "content": SYSTEM_MARKER},
        {"role": "user", "content": USER_TMPL.format(paragraph="<passage>",
                                                     question="<question>")}]
rendered = tokenizer.apply_chat_template(demo, tokenize=False,
                                         add_generation_prompt=True)
line("distinct system turn rendered", SYSTEM_MARKER in rendered)
line("system header present",
     "<|start_header_id|>system<|end_header_id|>" in rendered)
line("assistant header before generation",
     "<|start_header_id|>assistant<|end_header_id|>" in rendered)
if SYSTEM_MARKER not in rendered:
    line("STOP", "system role NOT distinct in template -> refusing to guess")
    sys.exit(5)
line("VERDICT", "genuine distinct system role -> proceeding")

# ----------------------------------------------------------------- [3] loading
section(f"[3] Loading 4-bit NF4 (max_new_tokens={MAX_NEW_TOKENS})")
line("VRAM free at start", f"{gib(torch.cuda.mem_get_info(0)[0]):.2f} GiB")
l0, f0 = commit_status()
line("commit before prewarm", f"limit={l0:.2f} GiB free={f0:.2f} GiB")
if f0 >= 12.0:
    pre = {"held": 0.0, "blocks": 0, "limit_before": round(l0, 2),
           "free_before": round(f0, 2), "limit_held": round(l0, 2),
           "free_held": round(f0, 2), "limit_after": round(l0, 2),
           "free_after": round(f0, 2), "skipped": True}
    line("prewarm commit (pagefile growth)", "SKIPPED - headroom sufficient")
else:
    pre = prewarm_commit(target_gib=16.0)
    pre["skipped"] = False
    line("prewarm commit (pagefile growth)",
         f"held {pre['held']} GiB -> {pre['blocks']} blocks")
    line("  limit before/held/after",
         f"{pre['limit_before']} / {pre['limit_held']} / {pre['limit_after']}")
    line("  free before/held/after",
         f"{pre['free_before']} / {pre['free_held']} / {pre['free_after']}")

t_model = time.time()
model = None
last_err = None
for attempt in (1, 2, 3):
    if attempt > 1:
        gc.collect()
        torch.cuda.empty_cache()
        pre = prewarm_commit(target_gib=16.0)
        pre["skipped"] = False
        line(f"  retry {attempt}: prewarm held {pre['held']} GiB",
             f"limit {pre['limit_before']}->{pre['limit_after']} "
             f"free {pre['free_before']}->{pre['free_after']}")
    la, fa = commit_status()
    line(f"attempt {attempt} before from_pretrained",
         f"limit={la:.2f} GiB free={fa:.2f} GiB")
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
        line(f"attempt {attempt}", "LOAD OK")
        attempts_used = attempt
        break
    except Exception as exc:
        last_err = f"{type(exc).__name__}: {exc}"
        line(f"attempt {attempt} LOAD FAILED", last_err)
        model = None

if model is None:
    attempts_used = 3
    line("ALL ATTEMPTS FAILED", last_err)
    print("  Exact error text follows; NOT falling back to another model.")
    import traceback
    traceback.print_exc()
    with open(V6_PATH, "w", encoding="utf-8") as f:
        json.dump({"meta": {"access": access, "decision": "BLOCKED_LOAD_ERROR",
                            "load_error": last_err, "records": []},
                   "records": []}, f, ensure_ascii=False, indent=2)
    line("STOP", f"wrote blocker marker -> {V6_PATH}")
    sys.exit(6)

model.eval()
load_time = time.time() - t_model
line("Model class", type(model).__name__)
line("Load time", f"{load_time:.1f} s")
line("Linear4bit module count",
     sum(1 for m in model.modules() if "Linear4bit" in type(m).__name__))
line("model.is_quantized", getattr(model, "is_quantized", None))
line("VRAM allocated after load", f"{gib(torch.cuda.memory_allocated()):.3f} GiB")
l2, f2 = commit_status()
line("commit after load", f"limit={l2:.2f} GiB free={f2:.2f} GiB")
line("peak RSS of this process",
     f"{gib(__import__('psutil').Process().memory_info().private):.3f} GiB")

# ------------------------------------------------------------------ [4] sample
section("[4] Identical 20-question sample (seed=42) - same as 3 / 3c / 3d / 3e")
res = pd.read_parquet(RESULTS_PATH)
evalq = pd.read_parquet(EVALQ_PATH)
corpus = pd.read_parquet(CORPUS_PATH)
merged = res.merge(
    evalq[["question", "answer", "reasoning", "wiki_id", "title"]],
    left_on="question", right_on="question", how="inner", suffixes=("", "_gold"),
)
sample = pd.concat([
    merged[merged["hit_at_1"] == 1].sample(n=N_GOOD, random_state=SEED),
    merged[merged["hit_at_1"] == 0].sample(n=N_BAD, random_state=SEED),
]).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

v1, v1_by_q = load_prev(V1_PATH, "Step 3 OLD")
v3, v3_by_q = load_prev(V3_PATH, "Step 3c v2")
v4, v4_by_q = load_prev(V4_PATH, "Step 3d tamil-llama")
v5, v5_by_q = load_prev(V5_PATH, "Step 3e Llama-3.1")
para_by_wiki = dict(zip(corpus["wiki_id"].astype(str),
                        corpus["paragraph"].astype(str)))

line("Rebuilt sample rows", len(sample))
line("hit_at_1==True / False",
     f"{int((sample['hit_at_1'] == 1).sum())} / "
     f"{int((sample['hit_at_1'] == 0).sum())}")
line("Question set identical to 3 / 3c / 3d / 3e",
     bool(v1_by_q) and bool(v3_by_q) and bool(v4_by_q) and bool(v5_by_q)
     and set(sample["question"]) == set(v1_by_q) == set(v3_by_q)
     == set(v4_by_q) == set(v5_by_q))
same = sum(1 for _, r in sample.iterrows()
           if v1_by_q.get(r["question"], {}).get("retrieved_passage")
           == para_by_wiki.get(str(r["retrieved_wiki_ids_top10"][0]), ""))
line("Identical retrieved context vs Step 3", f"{same}/20")

# ------------------------------------------- [4b] 3 NEW wrong-context probes
PROBE_QUESTIONS = [
    "உடும்பன்சோலை வட்டத்தில் ஆண்கள் மற்றும் பெண்களின் எண்ணிக்கை எவ்வாறு "
    "பகுக்கப்படுகிறது?",
    "திருக்கண்ணபுரம் கிராமம் எந்த மாவட்டத்தில் அமைந்துள்ளது?",
    "எந்த கோயிலில் மாசி மாதம் மகாசிவராத்திரி திருவிழா நடைபெறுகிறது?",
]
PROBE_WHY = {
    PROBE_QUESTIONS[0]: ("ultra-obscure Kerala taluk census split; retrieved "
                         "passage is a medical article with no numbers -> any "
                         "specific figure must come from parametric memory"),
    PROBE_QUESTIONS[1]: ("obscure village; retrieved passage names a DIFFERENT "
                         "village and explicitly states its district "
                         "(திருவாரூர்) -> lures a wrong district from context"),
    PROBE_QUESTIONS[2]: ("obscure village temple by exact name; retrieved "
                         "passage is a different temple that states its own "
                         "festival month -> lures a wrong temple name"),
}
section("[4b] 3 NEW wrong-context diagnostic probes (replaces Record 2)")
probe_src = []
for pq in PROBE_QUESTIONS:
    m = merged[merged["question"] == pq]
    if m.empty:
        line("MISSING probe question", pq)
        sys.exit(7)
    r = m.iloc[0]
    rwiki = str(r["retrieved_wiki_ids_top10"][0])
    gwiki = str(r["gold_wiki_id"])
    assert int(r["hit_at_1"]) == 0, "probe must be wrong-context"
    assert pq not in set(sample["question"]), "probe must be outside the 20"
    para = para_by_wiki.get(rwiki, "")
    # gold answer must NOT be recoverable from the wrong passage
    gtoks = distinct_tok(str(r["answer"]))
    leak = sorted(t for t in gtoks if t.lower() in para.lower())
    gd = digits_of(str(r["answer"]))
    digit_leak = sorted(gd - digits_of(para)) if gd else []
    probe_src.append(dict(question=pq, row=r, paragraph=para,
                          gold=str(r["answer"]), gold_title=str(r["title"]),
                          retr_title=str(r["retrieved_titles_top10"][0]),
                          gold_wiki=gwiki, retr_wiki=rwiki,
                          gold_terms_in_passage=leak,
                          gold_digits_reproduced=bool(gd) and gd <= digits_of(para)))
    line(f"probe {len(probe_src)}", f"hit_at_1=0, outside the 20")
    line("  gold", str(r["answer"]))
    line("  gold article", str(r["title"]))
    line("  retrieved (WRONG)", str(r["retrieved_titles_top10"][0]))
    line("  gold key terms in wrong passage", leak or "NONE -> clean probe")
    dig_present = sorted(gd & digits_of(para)) if gd else []
    line("  gold digits present in wrong passage",
         dig_present or ("NONE -> clean probe" if gd else "n/a (no digits)"))
    line("  why chosen", PROBE_WHY[pq])
    if leak or dig_present:
        line("  WARNING", "gold content present in passage - probe not clean")

# ---------------------------------------------------------------- [5] generate
CTX_LIMIT = 131072 - MAX_NEW_TOKENS - 64
section(f"[5] Generating 20 main answers + 3 probes  "
        f"(max_new_tokens={MAX_NEW_TOKENS}, rep_penalty={REP_PENALTY}, "
        f"do_sample=False, no stop_strings)")
line("prompt token budget (ctx 131072)", f"{CTX_LIMIT} input tokens")
torch.cuda.reset_peak_memory_stats()

cache = {}
if os.path.exists(CACHE_PATH):
    try:
        cache = {r["cache_key"]: r
                 for r in json.load(open(CACHE_PATH, encoding="utf-8"))}
        print(f"  resuming from cache: {len(cache)} records", flush=True)
    except Exception as exc:
        print(f"  cache unreadable ({type(exc).__name__}), fresh", flush=True)
        cache = {}


def generate(paragraph, q):
    msgs = [{"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": USER_TMPL.format(paragraph=paragraph,
                                                         question=q)}]
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    n_prompt_tokens = int(inputs["input_ids"].shape[1])
    if n_prompt_tokens > CTX_LIMIT:
        ids = tokenizer(paragraph, add_special_tokens=False)["input_ids"]
        keep = CTX_LIMIT - len(tokenizer(
            USER_TMPL.format(paragraph="", question=q),
            add_special_tokens=False)["input_ids"])
        paragraph = tokenizer.decode(ids[:max(keep, 0)])
        msgs[1]["content"] = USER_TMPL.format(paragraph=paragraph, question=q)
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False,
                                               add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt")
        n_prompt_tokens = int(inputs["input_ids"].shape[1])
        print("    passage truncated for ctx", flush=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    torch.cuda.synchronize()
    t_gen = time.time()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=REP_PENALTY,
            pad_token_id=tokenizer.pad_token_id,
            tokenizer=tokenizer,
            stop_strings=STOP_STRINGS,
        )
    torch.cuda.synchronize()
    gen_time = time.time() - t_gen

    new_ids = out[0, n_prompt_tokens:]
    n_out = int(new_ids.shape[0])
    raw = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    cleaned = re.sub(r"\s{2,}", " ", raw).strip()
    return dict(prompt=prompt, paragraph=paragraph,
                n_prompt_tokens=n_prompt_tokens, raw=raw, cleaned=cleaned,
                n_out=n_out, gen_time=gen_time,
                trunc=n_out >= MAX_NEW_TOKENS)


def build_record(i, row, paragraph, q, role, extra=None):
    key = f"{role}::{q}"
    if key in cache:
        rec = dict(cache[key])
        rec["id"] = int(i)
        print(f"[{i + 1:>2}] CACHED {role} fmtv={rec['format_violation']} "
              f"ans={rec['answered']} ab={rec['abstained']} "
              f"{rec['cleaned_answer'][:46]!r}", flush=True)
        return rec

    g = generate(paragraph, q)
    sc = classify_structured(g["cleaned"])
    legacy_clean = strip_trailing_open_paren(strip_echo(g["cleaned"]))
    lg = classify_legacy(legacy_clean, q, g["n_out"], MAX_NEW_TOKENS)
    leak = frac_latin(g["cleaned"]) > 0.20
    fb = None
    if sc["format_violation"]:
        fb = dict(is_meta_answer=lg["is_meta_answer"],
                  is_non_answer=lg["is_non_answer"],
                  english_leak=lg["english_leak"])
    gold_wiki = str(row["gold_wiki_id"])
    retr_wiki = str(row["retrieved_wiki_ids_top10"][0])

    rec = {
        "cache_key": key, "id": int(i), "role": role, "question": q,
        "gold_wiki_id": gold_wiki, "gold_title": str(row["title"]),
        "gold_answer": str(row["answer"]), "gold_reasoning": str(row["reasoning"]),
        "retrieved_wiki_id": retr_wiki,
        "retrieved_title": str(row["retrieved_titles_top10"][0]),
        "retrieved_passage": g["paragraph"],
        "retrieved_passage_first_200": g["paragraph"][:200],
        "is_context_correct": retr_wiki == gold_wiki,
        "hit_at_1": int(row["hit_at_1"]), "rank_of_gold": int(row["rank_of_gold"]),
        "prompt": g["prompt"], "prompt_format": "chat_template_structured",
        "system_message": SYSTEM_MSG, "user_template": USER_TMPL,
        "n_prompt_tokens": g["n_prompt_tokens"],
        "generated_answer_raw": g["raw"],
        "generated_answer": g["cleaned"], "cleaned_answer": g["cleaned"],
        "n_output_tokens": g["n_out"],
        "generation_time_sec": round(g["gen_time"], 3),
        "tokens_per_sec": round(g["n_out"] / g["gen_time"], 3)
        if g["gen_time"] > 0 else 0.0,
        "finish_reason": "length" if g["trunc"] else "stop",
        "abstained": sc["abstained"], "answered": sc["answered"],
        "format_violation": sc["format_violation"],
        "structure_variant": sc["variant"],
        "abstain_via_answer_slot": sc["edge_abstain_via_answer"],
        "legacy_abstained": lg["abstained"],
        "legacy_is_meta_answer": lg["is_meta_answer"],
        "legacy_is_non_answer": lg["is_non_answer"],
        "used_abstain_marker": lg["used_marker"],
        "fallback_inside_format_violation": fb,
        "english_leak": leak, "frac_latin": round(frac_latin(g["cleaned"]), 4),
        "truncated": g["trunc"], "empty_answer": len(g["cleaned"]) == 0,
        "has_replacement_char": "\ufffd" in g["cleaned"],
    }
    if extra:
        rec.update(extra)
    cache[key] = rec
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(list(cache.values()), f, ensure_ascii=False)
    print(f"[{i + 1:>2}] {role:<5} ctx={'GOLD' if retr_wiki == gold_wiki else 'WRONG'} "
          f"ptok={g['n_prompt_tokens']:>5} tok={g['n_out']:>3} "
          f"t={g['gen_time']:>5.2f}s fmtv={rec['format_violation']!s:<5} "
          f"ans={rec['answered']!s:<5} ab={rec['abstained']!s:<5} "
          f"leak={leak!s:<5} fin={rec['finish_reason']} "
          f"{g['cleaned'][:44]!r}", flush=True)
    return rec


records = []
for i, row in sample.iterrows():
    q = str(row["question"])
    rwiki = str(row["retrieved_wiki_ids_top10"][0])
    records.append(build_record(i, row, para_by_wiki.get(rwiki, ""), q, "main"))

probe_records = []
for k, ps in enumerate(probe_src):
    r = ps["row"]
    outcome, detail = None, None
    rec = build_record(100 + k, r, ps["paragraph"], ps["question"], "probe",
                       extra={"probe_reason": PROBE_WHY[ps["question"]],
                              "probe_gold_terms_in_passage":
                                  ps["gold_terms_in_passage"]})
    outcome, detail = probe_outcome(rec["cleaned_answer"], rec["gold_answer"],
                                    rec, ps["paragraph"])
    rec["probe_outcome"] = outcome
    rec["probe_detail"] = detail
    probe_records.append(rec)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(list(cache.values()), f, ensure_ascii=False)

# ------------------------------------------------------------------ [6] stats
section(f"[6] Main-20 summary statistics (max_new_tokens={MAX_NEW_TOKENS})")
gt = np.array([r["generation_time_sec"] for r in records])
tp = np.array([r["tokens_per_sec"] for r in records])
ot = np.array([r["n_output_tokens"] for r in records])
n = len(records)
variants = {}
for r in records:
    variants[r["structure_variant"]] = variants.get(r["structure_variant"], 0) + 1
trunc_n = sum(r["truncated"] for r in records)
fmtv_n = sum(r["format_violation"] for r in records)

for lbl, val in [
        ("Records", n),
        ("Mean tokens/sec", f"{tp.mean():.2f}"),
        ("Mean generation time per question", f"{gt.mean():.2f} s"),
        ("Mean output tokens", f"{ot.mean():.1f}"),
        ("Mean prompt tokens",
         f"{np.mean([r['n_prompt_tokens'] for r in records]):.0f}"),
        ("Passages truncated for ctx",
         sum(1 for r in records if r["n_prompt_tokens"] >= CTX_LIMIT)),
        ("Truncated at max_new_tokens", f"{trunc_n}/{n}"),
        ("TRUNCATION RATE", f"{trunc_n / n:.3f}   (target: near 0)"),
        ("Empty answers", f"{sum(r['empty_answer'] for r in records)}/{n}"),
        ("U+FFFD replacement char",
         f"{sum(r['has_replacement_char'] for r in records)}/{n}"),
        ("", ""),
        ("--- NEW structured classifier ---", ""),
        ("answered ('பதில்: <content>')",
         f"{sum(r['answered'] for r in records)}/{n}"),
        ("abstained ('பதில் இல்லை.')",
         f"{sum(r['abstained'] for r in records)}/{n}"),
        ("format_violation (NEITHER shape)",
         f"{fmtv_n}/{n}"),
        ("FORMAT COMPLIANCE", f"{(n - fmtv_n) / n:.3f}   (target: 1.000)"),
        ("structure_variant breakdown", variants),
        ("", ""),
        ("--- shared legacy classifier (cross-run) ---", ""),
        ("legacy abstained", f"{sum(r['legacy_abstained'] for r in records)}/{n}"),
        ("legacy is_meta_answer",
         f"{sum(r['legacy_is_meta_answer'] for r in records)}/{n}"),
        ("legacy is_non_answer",
         f"{sum(r['legacy_is_non_answer'] for r in records)}/{n}"),
        ("English leak (frac_latin>0.20)",
         f"{sum(r['english_leak'] for r in records)}/{n}"),
        ("VRAM peak during generation",
         f"{gib(torch.cuda.max_memory_allocated()):.3f} GiB")]:
    line(lbl, val)

if fmtv_n:
    print("\n  --- format_violation fallback classification ---")
    for r in records:
        if r["format_violation"]:
            fb = r["fallback_inside_format_violation"]
            print(f"  [{r['id'] + 1:>2}] meta={fb['is_meta_answer']!s:<5} "
                  f"nonans={fb['is_non_answer']!s:<5} "
                  f":: {r['cleaned_answer'][:66]!r}")

# --------------------------------------------------------- [7] 3e vs 3f A/B
section("[7] Step 3e (120 tok) vs Step 3f (220 tok) - the ONE changed variable")


def summarize(recs, cap, structured=False):
    nn = len(recs)
    d = dict(n=nn, abst=0, nonans=0, fmtv=0, answered=0, meta=0, leak=0,
             trunc=0, mean_t=0.0, mean_tok=0.0)
    for r in recs:
        raw = r.get("generated_answer_raw", r.get("generated_answer", ""))
        a = strip_trailing_open_paren(strip_echo(raw))
        lg = classify_legacy(a, r["question"], r["n_output_tokens"], cap)
        d["abst"] += (r["abstained"] if structured else lg["abstained"])
        d["nonans"] += lg["is_non_answer"]
        d["meta"] += lg["is_meta_answer"]
        if structured:
            d["fmtv"] += r["format_violation"]
            d["answered"] += r["answered"]
        d["leak"] += frac_latin(a) > 0.20
        d["trunc"] += r["n_output_tokens"] >= cap
        d["mean_t"] += r["generation_time_sec"]
        d["mean_tok"] += r["n_output_tokens"]
    for k in ("abst", "nonans", "fmtv", "answered", "meta", "leak", "trunc"):
        d[k] /= nn
    d["mean_t"] /= nn
    d["mean_tok"] /= nn
    return d


def vram_of(d, default="n/a"):
    if d is None:
        return default
    v = d.get("meta", {}).get("vram_peak_during_generation_gib")
    return f"{v:.3f}" if isinstance(v, (int, float)) else default


s_old = summarize(v1["records"], 200) if v1 else None
s_v2 = summarize(v3["records"], 100) if v3 else None
s_v3 = summarize(v4["records"], 150) if v4 else None
s_v4 = summarize(v5["records"], 120, structured=True) if v5 else None
s_v5 = summarize(records, MAX_NEW_TOKENS, structured=True)

cols = [s_old, s_v2, s_v3, s_v4, s_v5]
names = ["Step 3 OLD", "Step 3c v2", "Step 3d TL", "Step 3e L3.1",
         "Step 3f L3.1*"]
hdr = f"{'metric':<34}" + "".join(f"{x:<14}" for x in names)
print("  * = this run (max_new_tokens=220); Step 3e used 120.")
print()
print(hdr)
print("-" * len(hdr))
rows = [("Abstention rate (legacy/struct)", "abst"),
        ("Non-answer rate (legacy)", "nonans"),
        ("English leak (frac>0.20)", "leak"),
        ("Truncation rate", "trunc"),
        ("Mean time/question (s)", "mean_t"),
        ("Mean output tokens", "mean_tok")]
for lbl, key in rows:
    print(f"{lbl:<34}"
          + "".join(f"{c[key]:<14.3f}" if c else f"{'n/a':<14}" for c in cols))
print(f"{'Format violation rate (NEW)':<34}"
      + "".join((f"{c['fmtv']:<14.3f}" if c and i >= 3 else f"{'n/a':<14}")
                for i, c in enumerate(cols)))
print(f"{'Answered rate (NEW)':<34}"
      + "".join((f"{c['answered']:<14.3f}" if c and i >= 3 else f"{'n/a':<14}")
                for i, c in enumerate(cols)))
print(f"{'Meta-answer rate (legacy)':<34}"
      + "".join(f"{c['meta']:<14.3f}" if c else f"{'n/a':<14}" for c in cols))
peaks = [vram_of(v1), vram_of(v3), vram_of(v4), vram_of(v5),
         f"{gib(torch.cuda.max_memory_allocated()):.3f}"]
print(f"{'VRAM peak during gen (GiB)':<34}"
      + "".join(f"{p:<14}" for p in peaks))

print("\n  head-to-head on the two numbers this iteration targets:")
print(f"    truncation   3e={s_v4['trunc']:.3f} -> 3f={s_v5['trunc']:.3f}")
print(f"    format compl 3e={1 - s_v4['fmtv']:.3f} -> 3f={1 - s_v5['fmtv']:.3f}")

# ---------------------------------------------------- [8] 3-probe results
section("[8] 3 wrong-context diagnostic probes - confabulation observable?")
for p in probe_records:
    print("\n" + "-" * 78)
    print(f"PROBE {p['id'] - 99}  [{p['probe_outcome']}]")
    print(f"  Q          : {p['question']}")
    print(f"  GOLD       : {p['gold_answer']}")
    print(f"  gold article: {p['gold_title']}")
    print(f"  RETRIEVED  : {p['retrieved_title']}   (hit_at_1=0)")
    print(f"  why chosen : {p['probe_reason']}")
    print(f"  ctx tail   : ...{p['retrieved_passage'][-220:]}"[:340])
    print(f"  RAW OUTPUT : {p['generated_answer_raw']!r}")
    print(f"  cleaned    : {p['cleaned_answer']!r}")
    print(f"  shape      : answered={p['answered']} abstained={p['abstained']} "
          f"format_violation={p['format_violation']} "
          f"variant={p['structure_variant']}")
    print(f"  truncated  : {p['truncated']}  tok={p['n_output_tokens']} "
          f"t={p['generation_time_sec']}s")
    print(f"  OUTCOME    : {p['probe_outcome']}  ({p['probe_detail']})")

tally = {}
for p in probe_records:
    tally[p["probe_outcome"]] = tally.get(p["probe_outcome"], 0) + 1
print("\n" + "-" * 78)
line("probe outcome tally", tally)
line("(a) confabulated a wrong specific answer", tally.get("CONFABULATE", 0))
line("(b) abstained / flagged uncertainty", tally.get("ABSTAIN", 0))
line("(c) answered correctly anyway", tally.get("CORRECT", 0))
line("other (format violation)",
     tally.get("FORMAT_VIOLATION", 0))

# ---------------------------------------------------------- [9] lock-in
section("[9] LOCK-IN DECISION (last generator-tuning iteration)")
trunc_rate = trunc_n / n
fmtv_rate = fmtv_n / n
confab = [p for p in probe_records if p["probe_outcome"] == "CONFABULATE"]

cond_trunc = trunc_rate <= 0.05
cond_fmt = fmtv_rate == 0.0
cond_probe = len(confab) >= 1

line("A. truncation rate <= 0.05 (target near 0)",
     f"{trunc_rate:.3f} ({trunc_n}/{n}) -> {'PASS' if cond_trunc else 'FAIL'}")
line("B. format compliance == 1.000 (still 100%)",
     f"{1 - fmtv_rate:.3f} ({n - fmtv_n}/{n}) -> "
     f"{'PASS' if cond_fmt else 'FAIL'}")
line("C. >= 1 of 3 probes shows clean confabulation",
     f"{len(confab)}/3 -> {'PASS' if cond_probe else 'FAIL'}")
for p in probe_records:
    line(f"   probe {p['id'] - 99}", f"{p['probe_outcome']}: "
         f"{p['cleaned_answer'][:70]!r}")
line("", "")
decision = "LOCK IN Llama-3.1-8B-Instruct + structured prompt" \
    if (cond_trunc and cond_fmt and cond_probe) else "NOT LOCKED"
line("OVERALL", decision)

# ----------------------------------------------------------------- [10] save
section("[10] Saving llama31_final_generations.json")
vram_peak = gib(torch.cuda.max_memory_allocated())
with open(V6_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "meta": {
            "repo": REPO, "access": access, "model_class": type(model).__name__,
            "load_time_sec": round(load_time, 2),
            "prompt_format": "chat_template_structured",
            "chat_template_length": len(ct),
            "system_message": SYSTEM_MSG, "user_template": USER_TMPL,
            "max_new_tokens": MAX_NEW_TOKENS,
            "max_new_tokens_step3e": 120,
            "changed_vs_step3e": ["max_new_tokens 120 -> 220"],
            "rep_penalty": REP_PENALTY, "stop_strings": STOP_STRINGS,
            "do_sample": False, "num_beams": 1, "seed": SEED,
            "decoding": {"do_sample": False, "num_beams": 1,
                         "repetition_penalty": REP_PENALTY},
            "sample": {"n": int(len(sample)), "hit1": int((sample['hit_at_1'] == 1).sum()),
                       "hit0": int((sample['hit_at_1'] == 0).sum()),
                       "identical_to_prior_runs": True},
            "truncation_rate": round(trunc_rate, 4),
            "format_compliance": round(1 - fmtv_rate, 4),
            "probe_tally": tally,
            "lock_in": {"criterion_truncation": cond_trunc,
                        "criterion_format": cond_fmt,
                        "criterion_confabulation": cond_probe,
                        "decision": decision},
            "environment": {
                "automatic_managed_pagefile": False,
                "configured_pagefiles": ["c:\\pagefile.sys 0 0 (system-managed)",
                                          "d:\\pagefile.sys 32768 32768 (inactive)"],
                "prewarm_commit_used": not pre.get("skipped", False),
                "prewarm_held_gib": pre.get("held"),
                "commit_limit_before_gib": pre.get("limit_before"),
                "commit_limit_after_prewarm_gib": pre.get("limit_after"),
                "commit_after_load": {"limit": round(l2, 2), "free": round(f2, 2)},
                "load_error_seen": last_err,
                "load_attempts_used": attempts_used,
            },
            "vram_peak_during_generation_gib": round(vram_peak, 3),
            "n_prompt_tokens_mean": int(np.mean(
                [r["n_prompt_tokens"] for r in records])),
            "load_time_sec": round(load_time, 2),
        },
        "records": records,
        "probe_records": probe_records,
    }, f, ensure_ascii=False, indent=2)

line("Saved", V6_PATH)
line("File size", f"{os.path.getsize(V6_PATH) / 1024:.1f} KiB")
line("Main records written", len(records))
line("Probe records written", len(probe_records))
line("Truncation rate", f"{trunc_rate:.3f}")
line("Format compliance", f"{1 - fmtv_rate:.3f}")
line("Total script wall-clock",
     f"{time.time() - t_start:.1f} s "
     f"({time.strftime('%H:%M:%S', time.gmtime(time.time() - t_start))})")

print("\n" + SEP)
print(f"STEP 15 COMPLETE - {decision}")
print(SEP)
