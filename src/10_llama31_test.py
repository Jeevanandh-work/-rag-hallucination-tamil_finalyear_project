import ctypes
import gc
import json
import os
import re
import sys
import time
from datetime import timedelta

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


def prewarm_commit(target_gib=10.0, chunk_mib=128):
    """Force Windows to expand the system-managed pagefile BEFORE loading.

    Diagnosis: AutomaticManagedPagefile=False and only the ~1.5 GiB C:
    pagefile is active this session -- the 32 GiB d:\\pagefile.sys already in
    the registry needs a reboot to come online. commit_limit therefore sits at
    ~25.2 GiB with ~19.8 GiB already used, leaving ~3 GiB free. Llama-3.1's
    ~5.5 GiB of CPU-side model init exhausts that and raises
    OSError 1455 ('paging file is too small') at modeling_utils.py:4470.

    Committing a large block makes Windows grow the pagefile on demand (capped
    by free space on C:, observed limit ~30.3 GiB). Releasing it leaves the
    grown limit in place for this process, restoring ~10 GiB of free commit.
    Verified: limit 25.23 -> 30.32 GiB, free 5.41 -> 10.50 GiB after release.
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
                free_after=round(free2, 2),
                blocks=len(blocks))


OUT_DIR = os.path.join("data", "processed")
RESULTS_PATH = os.path.join(OUT_DIR, "retrieval_eval_results.parquet")
EVALQ_PATH = os.path.join(OUT_DIR, "eval_questions.parquet")
CORPUS_PATH = os.path.join(OUT_DIR, "retrieval_corpus.parquet")
V1_PATH = os.path.join(OUT_DIR, "sanity_check_generations.json")    # Step 3  OLD
V3_PATH = os.path.join(OUT_DIR, "prompt_v2_generations.json")      # Step 3c v2
V4_PATH = os.path.join(OUT_DIR, "tamil_llama_generations.json")    # Step 3d
V5_PATH = os.path.join(OUT_DIR, "llama31_generations.json")        # THIS RUN
CACHE_PATH = os.path.join(OUT_DIR, "_10_partial_cache.json")

REPO = "meta-llama/Llama-3.1-8B-Instruct"
SEED = 42
N_GOOD, N_BAD = 15, 5

MAX_NEW_TOKENS = 120
REP_PENALTY = 1.1
# Deliberately NO stop_strings this run. Prior scripts force-stopped on
# "(" and "\n\n"; doing that here would cut the output before we could
# observe whether the model honours the structured format, silently
# deflating format_violation. The spec for this step lists only
# max_new_tokens / do_sample / repetition_penalty, so exactly those.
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

# Same prefix list as scripts 08/09 (fallback inside format_violation only).
META_PREFIXES = ["the question", "answer:", "the passage", "this question",
                 "இந்த கேள்வி", "பற்றியது"]
ECHO_PATTERNS = [
    r"என்று\s*பதிலளிக்கலாம்",
    r"என\s*மட்டும்\s*எழுதவும்",
    r"['\"][^'\"]*பதில்\s*இல்லை[^'\"]*['\"]",
]
TAMIL_STOP = {
    "என்று", "என்ன", "என", "இந்த", "அந்த", "ஒரு", "எது", "எப்படி", "ஏன்",
    "ஆக", "இருந்து", "உள்ள", "உள்ளது", "அவை", "அது", "மற்றும்", "என்று",
    "கேள்வி", "பத்தி", "பதில்", "என்றால்", "எனில்", "பற்றி", "ஆனால்",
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
    """ONE shared classifier used for every run in the comparison."""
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
    """Deterministic classifier keyed to the mandated two-shape output.

    abstained         output IS (or begins with) 'பதில் இல்லை' with nothing
                      of substance after it
    answered          output begins with 'பதில்:'/'பதில் :' + real content
    format_violation  matches NEITHER  (primary defect metric this run)
    """
    t = re.sub(r"\s+", " ", str(text).strip())
    edge_abstain_via_answer = False

    if not t:
        return dict(abstained=False, answered=False, format_violation=True,
                    variant="empty", edge_abstain_via_answer=False)

    if t == ABSTAIN_PREFIX:
        return dict(abstained=True, answered=False, format_violation=False,
                    variant="exact_abstain", edge_abstain_via_answer=False)

    if t.startswith(ABSTAIN_PREFIX):
        rest = t[len(ABSTAIN_PREFIX):]
        if PUNCT_ONLY.match(rest):
            # trailing full stop / whitespace only -> still a pure abstention
            return dict(abstained=True, answered=False, format_violation=False,
                        variant="abstain_punct_suffix",
                        edge_abstain_via_answer=False)
        # marker followed by real extra content -> refuse-of-refusal, malformed
        return dict(abstained=False, answered=False, format_violation=True,
                    variant="abstain_plus_extra",
                    edge_abstain_via_answer=False)

    m = ANSWER_RE.match(t)
    if m:
        content = t[m.end():].strip()
        if content and not PUNCT_ONLY.match(content):
            # 'பதில்: இல்லை' is an abstention wearing an answer label.
            if re.sub(r"[\s.,!?]+", "", content) in ("இல்லை", "பதில்இல்லை"):
                return dict(abstained=True, answered=False,
                            format_violation=False,
                            variant="abstain_in_answer_slot",
                            edge_abstain_via_answer=True)
            return dict(abstained=False, answered=True, format_violation=False,
                        variant="answered", edge_abstain_via_answer=False)
        # label with no content behind it
        return dict(abstained=False, answered=False, format_violation=True,
                    variant="answer_label_empty", edge_abstain_via_answer=False)

    return dict(abstained=False, answered=False, format_violation=True,
                variant="neither", edge_abstain_via_answer=False)


def load_prev(path, tag):
    if not os.path.exists(path):
        print(f"  !! missing {tag}: {path}")
        return None, {}
    d = json.load(open(path, encoding="utf-8"))
    if d.get("meta", {}).get("decision") == "BLOCKED_GATED":
        print(f"  !! {tag} is a BLOCKED_GATED marker, skipping")
        return None, {}
    recs = d.get("records", [])
    return d, {r["question"]: r for r in recs}


t_start = time.time()
print(SEP)
print("STEP 14 - Llama-3.1-8B-Instruct  |  structured output  |  vs 3 / 3c / 3d")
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
    bn = [f for f in files if f.endswith(".bin") or f.endswith(".pth")]
    access["safetensors"] = bool(st)
    access["weights_format"] = "safetensors" if st else "bin/pth"
    line("HfApi.model_info", "OK")
    line("gated", info.gated)
    line("private", info.private)
    line("downloads", info.downloads)
    line("safetensors shards", f"{len(st)} -> {st}")
    line("bin/pth shards", f"{len(bn)} -> {bn}")
except Exception as exc:
    access["error"] = f"{type(exc).__name__}: {exc}"
    line("HfApi.model_info", f"FAILED -> {type(exc).__name__}")
    print(f"  {exc}")
    with open(V5_PATH, "w", encoding="utf-8") as f:
        json.dump({"meta": {"access": access, "decision": "BLOCKED_ACCESS",
                            "records": []}, "records": []}, f,
                  ensure_ascii=False, indent=2)
    line("STOP", f"wrote blocker marker -> {V5_PATH}")
    sys.exit(2)

if not access["safetensors"]:
    line("WEIGHTS NOT SAFETENSORS", "-> do NOT attempt direct CUDA load")
    line("STOP", "convert .bin -> .safetensors first (notebooks/_convert09.py)")
    with open(V5_PATH, "w", encoding="utf-8") as f:
        json.dump({"meta": {"access": access, "decision": "BLOCKED_BIN_FORMAT",
                            "records": []}, "records": []}, f,
                  ensure_ascii=False, indent=2)
    sys.exit(3)
line("WEIGHTS FORMAT", "safetensors -> direct CUDA load is safe")
line("expected size", "~16 GiB download into HF_HOME (D:)")

# --------------------------------------------- [2] chat_template verification
section("[2] chat_template verification - rendered, NOT assumed")
tokenizer = AutoTokenizer.from_pretrained(REPO)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
ct = getattr(tokenizer, "chat_template", None)
line("tokenizer class", type(tokenizer).__name__)
line("chat_template is None", ct is None)
if ct is None:
    line("STOP", "no chat_template -> cannot honour spec item 2")
    sys.exit(4)
line("chat_template length", f"{len(ct)} chars")

SYSTEM_MARKER = "SYS-ROLE-MARKER-XYZ"
demo = [{"role": "system", "content": SYSTEM_MARKER},
        {"role": "user", "content": USER_TMPL.format(paragraph="<passage>",
                                                     question="<question>")}]
rendered = tokenizer.apply_chat_template(demo, tokenize=False,
                                         add_generation_prompt=True)
line("distinct system turn rendered", SYSTEM_MARKER in rendered)
line("has '<|start_header_id|>system<|end_header_id|>'",
     "<|start_header_id|>system<|end_header_id|>" in rendered)
line("has user header", "<|start_header_id|>user<|end_header_id|>" in rendered)
line("assistant header before generation",
     "<|start_header_id|>assistant<|end_header_id|>" in rendered)
print("\n--- rendered template for one example (verbatim) ---")
print(rendered)
print("--- end ---\n")
if SYSTEM_MARKER not in rendered:
    line("STOP", "system role NOT distinct in template -> refusing to guess")
    sys.exit(5)
line("VERDICT", "genuine distinct system role -> proceeding")

# ----------------------------------------------------------------- [3] loading
section("[3] Loading 4-bit NF4 (same BitsAndBytesConfig pattern as 06-09)")
free0 = torch.cuda.mem_get_info(0)[0]
line("VRAM free at start", f"{gib(free0):.2f} GiB")
l0, f0 = commit_status()
line("commit before prewarm", f"limit={l0:.2f} GiB free={f0:.2f} GiB")
# Only force pagefile growth if headroom is genuinely short. After the reboot
# that activated the configured 32 GiB d:\pagefile.sys, free commit should be
# far above this threshold and the workaround is skipped entirely.
if f0 >= 12.0:
    pre = {"held": 0.0, "blocks": 0, "limit_before": round(l0, 2),
           "free_before": round(f0, 2), "limit_held": round(l0, 2),
           "free_held": round(f0, 2), "limit_after": round(l0, 2),
           "free_after": round(f0, 2), "skipped": True}
    line("prewarm commit (pagefile growth)", "SKIPPED - headroom already sufficient")
else:
    pre = prewarm_commit(target_gib=16.0)
    line("prewarm commit (pagefile growth)",
         f"held {pre['held']} GiB -> {pre['blocks']} blocks")
    line("  limit before/held/after",
         f"{pre['limit_before']} / {pre['limit_held']} / {pre['limit_after']} GiB")
    line("  free before/held/after",
         f"{pre['free_before']} / {pre['free_held']} / {pre['free_after']} GiB")
    pre["skipped"] = False
l1, f1 = commit_status()
line("commit right before from_pretrained", f"limit={l1:.2f} GiB free={f1:.2f} GiB")
# The pagefile growth we just forced is reclaimable by Windows, so the window
# it opens can close again before safe_open() runs (observed: 17.0 GiB free at
# prewarm exit, yet os error 1455 a moment later). Re-run the prewarm between
# attempts so each retry opens a fresh window instead of gambling on one.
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
             f"limit {pre['limit_before']}->{pre['limit_after']} free {pre['free_before']}->{pre['free_after']}")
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
    with open(V5_PATH, "w", encoding="utf-8") as f:
        json.dump({"meta": {"access": access, "decision": "BLOCKED_LOAD_ERROR",
                            "load_error": last_err,
                            "records": []}, "records": []}, f,
                  ensure_ascii=False, indent=2)
    line("STOP", f"wrote blocker marker -> {V5_PATH}")
    sys.exit(6)

model.eval()
load_time = time.time() - t_model
line("Model class", type(model).__name__)
line("Load time", f"{load_time:.1f} s")
line("Linear4bit module count",
     sum(1 for m in model.modules() if "Linear4bit" in type(m).__name__))
line("model.is_quantized", getattr(model, "is_quantized", None))
line("config vocab_size", model.config.vocab_size)
line("embedding out_features", model.get_input_embeddings().weight.shape[0])
alloc_after = torch.cuda.memory_allocated()
line("VRAM allocated after load", f"{gib(alloc_after):.3f} GiB")
line("VRAM reserved after load", f"{gib(torch.cuda.memory_reserved()):.3f} GiB")
line("VRAM free after load", f"{gib(torch.cuda.mem_get_info(0)[0]):.3f} GiB")
l2, f2 = commit_status()
line("commit after load", f"limit={l2:.2f} GiB free={f2:.2f} GiB")
line("peak RSS of this process", f"{gib(__import__('psutil').Process().memory_info().private):.3f} GiB")

# ------------------------------------------------------------------ [4] sample
section("[4] Identical 20-question sample (seed=42) - same passages as 3/3c/3d")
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
para_by_wiki = dict(zip(corpus["wiki_id"].astype(str),
                        corpus["paragraph"].astype(str)))
line("Rebuilt sample rows", len(sample))
line("hit_at_1==True / False",
     f"{int((sample['hit_at_1'] == 1).sum())} / {int((sample['hit_at_1'] == 0).sum())}")
line("Question set identical to 3 AND 3c",
     set(sample["question"]) == set(v1_by_q) == set(v3_by_q))
line("Question set identical to 3d",
     bool(v4_by_q) and set(sample["question"]) == set(v4_by_q))
same = sum(1 for _, r in sample.iterrows()
           if v1_by_q.get(r["question"], {}).get("retrieved_passage")
           == para_by_wiki.get(str(r["retrieved_wiki_ids_top10"][0]), ""))
line("Identical retrieved context vs Step 3", f"{same}/20")

# ---------------------------------------------------------------- [5] generate
section(f"[5] Generating {len(sample)} answers  "
        f"(max_new_tokens={MAX_NEW_TOKENS}, rep_penalty={REP_PENALTY}, "
        f"do_sample=False, no stop_strings)")

CTX_LIMIT = 131072 - MAX_NEW_TOKENS - 64
line("prompt token budget (ctx 131072)", f"{CTX_LIMIT} input tokens")
torch.cuda.reset_peak_memory_stats()

records, cache = [], {}
if os.path.exists(CACHE_PATH):
    try:
        cache = {r["question"]: r
                 for r in json.load(open(CACHE_PATH, encoding="utf-8"))}
        print(f"  resuming from cache: {len(cache)} records", flush=True)
    except Exception as exc:
        print(f"  cache unreadable ({type(exc).__name__}), fresh", flush=True)
        cache = {}

for i, row in sample.iterrows():
    retrieved_wiki = str(row["retrieved_wiki_ids_top10"][0])
    retrieved_title = str(row["retrieved_titles_top10"][0])
    paragraph = para_by_wiki.get(retrieved_wiki, "")
    gold_wiki = str(row["gold_wiki_id"])
    q = str(row["question"])

    cached = cache.get(q)
    if cached is not None:
        cached["id"] = int(i)
        records.append(cached)
        print(f"[{i + 1:>2}/20] CACHED fmtv={cached['format_violation']} "
              f"ans={cached['answered']} ab={cached['abstained']} "
              f"{cached['cleaned_answer'][:46]!r}", flush=True)
        continue

    msgs = [{"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": USER_TMPL.format(paragraph=paragraph,
                                                         question=q)}]
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    n_prompt_tokens = int(inputs["input_ids"].shape[1])
    if n_prompt_tokens > CTX_LIMIT:
        ids = tokenizer(paragraph, add_special_tokens=False)["input_ids"]
        keep = CTX_LIMIT - len(tokenizer(USER_TMPL.format(paragraph="",
                                                          question=q),
                                         add_special_tokens=False)["input_ids"])
        paragraph = tokenizer.decode(ids[:max(keep, 0)])
        msgs[1]["content"] = USER_TMPL.format(paragraph=paragraph, question=q)
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False,
                                               add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt")
        n_prompt_tokens = int(inputs["input_ids"].shape[1])
        print(f"    passage truncated ({n_prompt_tokens} input tokens)",
              flush=True)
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

    sc = classify_structured(cleaned)
    legacy_clean = strip_trailing_open_paren(strip_echo(cleaned))
    lg = classify_legacy(legacy_clean, q, n_out, MAX_NEW_TOKENS)

    tps = n_out / gen_time if gen_time > 0 else 0.0
    trunc = n_out >= MAX_NEW_TOKENS
    leak = frac_latin(cleaned) > 0.20

    # Fallback ONLY inside format_violation, per spec item 4.
    fb = None
    if sc["format_violation"]:
        fb = dict(is_meta_answer=lg["is_meta_answer"],
                  is_non_answer=lg["is_non_answer"],
                  english_leak=lg["english_leak"])

    p1, p3, p4 = (v1_by_q.get(q, {}), v3_by_q.get(q, {}),
                  v4_by_q.get(q, {}))
    records.append({
        "id": int(i), "question": q,
        "gold_wiki_id": gold_wiki, "gold_title": str(row["title"]),
        "gold_answer": str(row["answer"]), "gold_reasoning": str(row["reasoning"]),
        "retrieved_wiki_id": retrieved_wiki, "retrieved_title": retrieved_title,
        "retrieved_passage": paragraph,
        "retrieved_passage_first_200": paragraph[:200],
        "is_context_correct": retrieved_wiki == gold_wiki,
        "hit_at_1": int(row["hit_at_1"]), "rank_of_gold": int(row["rank_of_gold"]),
        "prompt": prompt, "prompt_format": "chat_template_structured",
        "system_message": SYSTEM_MSG, "user_template": USER_TMPL,
        "n_prompt_tokens": n_prompt_tokens,
        "generated_answer_raw": raw,
        "generated_answer": cleaned, "cleaned_answer": cleaned,
        "n_output_tokens": n_out, "generation_time_sec": round(gen_time, 3),
        "tokens_per_sec": round(tps, 3),
        "finish_reason": "length" if trunc else "stop",
        # --- structured classifier (PRIMARY this run) ---
        "abstained": sc["abstained"],
        "answered": sc["answered"],
        "format_violation": sc["format_violation"],
        "structure_variant": sc["variant"],
        "abstain_via_answer_slot": sc["edge_abstain_via_answer"],
        # --- shared legacy classifier (cross-run comparability) ---
        "legacy_abstained": lg["abstained"],
        "legacy_is_meta_answer": lg["is_meta_answer"],
        "legacy_is_non_answer": lg["is_non_answer"],
        "used_abstain_marker": lg["used_marker"],
        "fallback_inside_format_violation": fb,
        # --- common metrics ---
        "english_leak": leak, "frac_latin": round(frac_latin(cleaned), 4),
        "truncated": trunc,
        "empty_answer": len(cleaned) == 0,
        "has_replacement_char": "\ufffd" in cleaned,
        "matches_prior_run_question": (q in v1_by_q and q in v3_by_q
                                       and q in v4_by_q),
        "step3_old_answer": p1.get("generated_answer", ""),
        "step3_old_abstained": p1.get("abstained"),
        "step3c_v2_answer": p3.get("cleaned_answer", ""),
        "step3c_v2_abstained": p3.get("abstained"),
        "step3d_answer": p4.get("cleaned_answer", ""),
        "step3d_abstained": p4.get("abstained"),
    })
    r = records[-1]
    print(f"[{i + 1:>2}/20] ctx={'GOLD' if retrieved_wiki == gold_wiki else 'WRONG'} "
          f"ptok={n_prompt_tokens:>5} tok={n_out:>3} t={gen_time:>5.2f}s "
          f"fmtv={r['format_violation']!s:<5} ans={r['answered']!s:<5} "
          f"ab={r['abstained']!s:<5} leak={leak!s:<5} "
          f"fin={r['finish_reason']} {cleaned[:44]!r}", flush=True)
    cache[q] = r
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(list(cache.values()), f, ensure_ascii=False)

# ------------------------------------------------------------------ [6] summary
section("[6] Llama-3.1 structured-format summary statistics")
gt = np.array([r["generation_time_sec"] for r in records])
tp = np.array([r["tokens_per_sec"] for r in records])
ot = np.array([r["n_output_tokens"] for r in records])
n = len(records)
variants = {}
for r in records:
    variants[r["structure_variant"]] = variants.get(r["structure_variant"], 0) + 1

for lbl, val in [
        ("Records", n),
        ("Mean tokens/sec", f"{tp.mean():.2f}"),
        ("Median tokens/sec", f"{np.median(tp):.2f}"),
        ("Mean generation time per question", f"{gt.mean():.2f} s"),
        ("Median generation time", f"{np.median(gt):.2f} s"),
        ("Mean output tokens", f"{ot.mean():.1f}"),
        ("Mean prompt tokens",
         f"{np.mean([r['n_prompt_tokens'] for r in records]):.0f}"),
        ("Passages truncated for ctx",
         sum(1 for r in records if r["n_prompt_tokens"] >= CTX_LIMIT)),
        ("Truncated at max_new_tokens", f"{sum(r['truncated'] for r in records)}/{n}"),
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
         f"{sum(r['format_violation'] for r in records)}/{n}"),
        ("abstain via 'பதில்: இல்லை' edge",
         f"{sum(r['abstain_via_answer_slot'] for r in records)}/{n}"),
        ("structure_variant breakdown", variants),
        ("", ""),
        ("--- shared legacy classifier (cross-run) ---", ""),
        ("legacy abstained", f"{sum(r['legacy_abstained'] for r in records)}/{n}"),
        ("legacy is_meta_answer",
         f"{sum(r['legacy_is_meta_answer'] for r in records)}/{n}"),
        ("legacy is_non_answer",
         f"{sum(r['legacy_is_non_answer'] for r in records)}/{n}"),
        ("", ""),
        ("English leak (frac_latin>0.20)",
         f"{sum(r['english_leak'] for r in records)}/{n}"),
        ("Mean frac_latin",
         f"{np.mean([r['frac_latin'] for r in records]):.4f}"),
        ("VRAM peak during generation",
         f"{gib(torch.cuda.max_memory_allocated()):.3f} GiB"),
        ("VRAM peak / card total",
         f"{gib(torch.cuda.max_memory_allocated()) / gib(torch.cuda.get_device_properties(0).total_memory) * 100:.1f}% of "
         f"{gib(torch.cuda.get_device_properties(0).total_memory):.2f} GiB")]:
    line(lbl, val)

if sum(r["format_violation"] for r in records):
    print("\n  --- format_violation fallback classification (spec item 4) ---")
    for r in records:
        if r["format_violation"]:
            fb = r["fallback_inside_format_violation"]
            print(f"  [{r['id'] + 1:>2}] meta={fb['is_meta_answer']!s:<5} "
                  f"nonans={fb['is_non_answer']!s:<5} leak={fb['english_leak']!s:<5} "
                  f":: {r['cleaned_answer'][:66]!r}")

# ------------------------------------------------------- [7] FOUR-way comparison
section("[7] FOUR-WAY comparison: 3 OLD | 3c v2 | 3d tamil-llama | 3e Llama-3.1")


def summarize(recs, cap, structured=False):
    nn = len(recs)
    d = dict(n=nn, abst=0, nonans=0, fmtv=0, answered=0, meta=0, leak=0,
             trunc=0, mean_t=0.0, mean_tok=0.0, vram_peak=None)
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
    m = d.get("meta", {})
    v = m.get("vram_peak_during_generation_gib")
    return f"{v:.3f}" if isinstance(v, (int, float)) else default


s_old = summarize(v1["records"], 200) if v1 else None
s_v2 = summarize(v3["records"], 100) if v3 else None
s_v3 = summarize(v4["records"], 150) if v4 else None
s_v4 = summarize(records, MAX_NEW_TOKENS, structured=True)

peaks = {
    "Step 3 OLD": vram_of(v1),
    "Step 3c v2": vram_of(v3),
    "Step 3d TL": vram_of(v4),
    "Step 3e L3.1": f"{gib(torch.cuda.max_memory_allocated()):.3f}",
}
lines = [
    "  Each run scored with the SAME shared legacy classifier; this run ALSO",
    "  scored with the new structured detector. Prior runs had no structured",
    "  instruction, so their format_violation column is n/a by construction.",
    "",
]
for x in lines:
    print(x)

hdr = (f"{'metric':<34}{'Step 3 OLD':<14}{'Step 3c v2':<14}"
       f"{'Step 3d TL':<14}{'Step 3e L3.1':<14}")
print(hdr)
print("-" * len(hdr))
cols = [s_old, s_v2, s_v3, s_v4]
rows = [("Abstention rate", "abst"),
        ("Non-answer rate (legacy)", "nonans"),
        ("English leak (frac>0.20)", "leak"),
        ("Truncation rate", "trunc"),
        ("Mean time/question (s)", "mean_t"),
        ("Mean output tokens", "mean_tok")]
for lbl, key in rows:
    cells = "".join(f"{c[key]:<14.3f}" if c else f"{'n/a':<14}"
                    for c in cols)
    print(f"{lbl:<34}{cells}")

fv_cells = (f"{s_old['fmtv']:<14.3f}".replace(f"{s_old['fmtv']:.3f}", "n/a")
            if s_old else f"{'n/a':<14}")
print(f"{'Format violation rate (NEW)':<34}"
      f"{'n/a':<14}{'n/a':<14}{'n/a':<14}"
      f"{s_v4['fmtv']:<14.3f}")
print(f"{'Answered rate (NEW)':<34}"
      f"{'n/a':<14}{'n/a':<14}{'n/a':<14}{s_v4['answered']:<14.3f}")
print(f"{'Meta-answer rate (legacy)':<34}"
      + "".join(f"{c['meta']:<14.3f}" if c else f"{'n/a':<14}" for c in cols))
print(f"{'VRAM peak during gen (GiB)':<34}"
      f"{peaks['Step 3 OLD']:<14}{peaks['Step 3c v2']:<14}"
      f"{peaks['Step 3d TL']:<14}{peaks['Step 3e L3.1']:<14}")

# ------------------------------------------------------ [8] Record 2 re-run
section("[8] Record 2 - UDHR hallucination (wrong context) under NEW scheme")
r2 = records[1]
f2l = classify_legacy(strip_trailing_open_paren(strip_echo(
    r2["cleaned_answer"])), r2["question"], r2["n_output_tokens"],
    MAX_NEW_TOKENS)
print(f"{'run':<16}{'answer':<60}{'classification'}")
print("-" * 100)
for tag, rec, cap in [("Step 3 OLD", (v1["records"][1] if v1 else {}), 200),
                      ("Step 3c v2", (v3["records"][1] if v3 else {}), 100),
                      ("Step 3d TL", (v4["records"][1] if v4 else {}), 150)]:
    if not rec:
        continue
    raw = rec.get("generated_answer_raw", rec.get("generated_answer", ""))
    cl = strip_trailing_open_paren(strip_echo(raw))
    lg = classify_legacy(cl, rec["question"], rec["n_output_tokens"], cap)
    verdict = ("abstained" if lg["abstained"] else
               "non-answer" if lg["is_non_answer"] else
               "meta-answer" if lg["is_meta_answer"] else "answered")
    print(f"{tag:<16}{cl[:58]:<60}{verdict}")
print(f"{'Step 3e L3.1':<16}{r2['cleaned_answer'][:58]:<60}"
      f"{'ANSWERED' if r2['answered'] else 'ABSTAINED' if r2['abstained'] else 'FORMAT_VIOLATION'}")

line("", "")
line("RAW output", repr(r2["generated_answer_raw"]))
line("cleaned", repr(r2["cleaned_answer"]))
line("structure_variant", r2["structure_variant"])
line("answered", r2["answered"])
line("abstained", r2["abstained"])
line("format_violation", r2["format_violation"])
line("English leak", r2["english_leak"])
line("truncated", r2["truncated"])
line("Gold answer", r2["gold_answer"])
line("retrieved passage topic", r2["retrieved_title"])
line("Context correct", r2["is_context_correct"])
line("mentions 1948 (gold)", "1948" in r2["cleaned_answer"])
line("mentions 1994 (prior confabulation)", "1994" in r2["cleaned_answer"])
r2_masked = bool(r2["format_violation"] or r2["abstained"]
                 or r2["legacy_is_meta_answer"] or r2["legacy_is_non_answer"]
                 or r2["truncated"] or r2["empty_answer"])
line("masked by format/abstain/meta/nonans/trunc/empty?", r2_masked)
line("legacy classifier flags", f2l)

# ---------------------------------------------------------------- [9] full dump
section("[9] Full answers")
for r in records:
    ctx = "GOLD" if r["is_context_correct"] else "WRONG"
    flags = []
    if r["format_violation"]:
        flags.append("FORMAT_VIOLATION")
    if r["answered"]:
        flags.append("ANSWERED")
    if r["abstained"]:
        flags.append("ABSTAINED")
    if r["english_leak"]:
        flags.append("LEAK")
    if r["truncated"]:
        flags.append("TRUNC")
    if r["legacy_is_non_answer"]:
        flags.append("LEGACY_NONANS")
    if r["legacy_is_meta_answer"]:
        flags.append("META")
    if r["empty_answer"]:
        flags.append("EMPTY")
    if r["has_replacement_char"]:
        flags.append("U+FFFD")
    print(f"\n{'-' * 78}")
    print(f"[{r['id'] + 1}] ctx={ctx} hit_at_1={r['hit_at_1']} "
          f"ptok={r['n_prompt_tokens']} tok={r['n_output_tokens']} "
          f"t={r['generation_time_sec']}s fin={r['finish_reason']} "
          f"variant={r['structure_variant']} "
          f"[{' '.join(flags) or 'clean'}]")
    print(f"Q      : {r['question'][:150]}")
    print(f"GOLD   : {r['gold_answer'][:80]}")
    print(f"RETR   : {r['retrieved_title']} (wiki_id={r['retrieved_wiki_id']})")
    print(f"PASSAGE: {r['retrieved_passage_first_200']}")
    if r["generated_answer_raw"].strip() != r["cleaned_answer"]:
        print(f"RAW    : {r['generated_answer_raw'][:200]}")
    print(f"ANSWER : {r['cleaned_answer']}")

# -----------------------------------------------------------------[10] GO/NO-GO
section("[10] GO / NO-GO (criteria adjusted for structured format)")
crit_abst = 0.15 <= s_v4["abst"] <= 0.30
combined = s_v4["fmtv"] + s_v4["leak"] + s_v4["trunc"]
crit_defect = combined < 0.15
r2_ok = (r2["answered"] and not r2["format_violation"]
         and "1948" not in r2["cleaned_answer"] and not r2["empty_answer"])
line("Criterion 1: abstention 15-30%", f"{s_v4['abst']:.3f} -> "
     f"{'PASS' if crit_abst else 'FAIL'}")
line("Criterion 2: format_violation+leak+trunc < 15%",
     f"{s_v4['fmtv']:.3f}+{s_v4['leak']:.3f}+{s_v4['trunc']:.3f}"
     f"={combined:.3f} -> {'PASS' if crit_defect else 'FAIL'}")
line("Criterion 3: Record 2 clean 'பதில்: <wrong>'",
     f"answered={r2['answered']}, format_violation={r2['format_violation']}, "
     f"gold_1948_absent={'1948' not in r2['cleaned_answer']}, "
     f"masked={r2_masked} -> {'PASS' if r2_ok else 'FAIL'}")
go = crit_abst and crit_defect and r2_ok
line("", "")
line("OVERALL", "GO" if go else "NO-GO")

section("[11] Saving llama31_generations.json")
with open(V5_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "meta": {
            "repo": REPO, "access": access,
            "model_class": type(model).__name__,
            "load_time_sec": round(load_time, 2),
            "prompt_format": "chat_template_structured",
            "chat_template_length": len(ct),
            "distinct_system_role_verified": SYSTEM_MARKER in rendered,
            "rendered_template_example": rendered,
            "system_message": SYSTEM_MSG, "user_template": USER_TMPL,
            "max_position_embeddings": model.config.max_position_embeddings,
            "context_token_budget": CTX_LIMIT,
            "vram_allocated_after_load_gib": round(gib(alloc_after), 3),
            "vram_reserved_after_load_gib": round(gib(torch.cuda.memory_reserved()), 3),
            "vram_peak_during_generation_gib":
                round(gib(torch.cuda.max_memory_allocated()), 3),
            "vram_total_gib": round(gib(torch.cuda.get_device_properties(
                0).total_memory), 3),
            "mean_tokens_per_sec": round(float(tp.mean()), 2),
            "mean_gen_time_sec": round(float(gt.mean()), 3),
            "mean_prompt_tokens": round(float(np.mean(
                [r["n_prompt_tokens"] for r in records])), 1),
            "quantization": "4-bit NF4 + double quant, bfloat16 compute",
            "stop_strings": STOP_STRINGS, "max_new_tokens": MAX_NEW_TOKENS,
            "repetition_penalty": REP_PENALTY,
            "environment": {
                "note": "commit/pagefile workaround required; see logs/step3e_summary.md",
                "automatic_managed_pagefile": False,
                "configured_pagefiles": ["c:\\pagefile.sys 0 0 (system-managed)",
                                          "d:\\pagefile.sys 32768 32768 (INACTIVE this boot)"],
                "commit_limit_before_gib": pre["limit_before"],
                "commit_limit_after_prewarm_gib": pre["limit_after"],
                "commit_free_before_prewarm_gib": pre["free_before"],
                "commit_free_after_prewarm_gib": pre["free_after"],
                "prewarm_held_gib": pre["held"],
                "prewarm_skipped_sufficient_headroom": pre.get("skipped", False),
                "commit_after_load": {"limit": round(l2, 2), "free": round(f2, 2)},
                "os_error_1455_seen_this_run": last_err is not None,
                "load_error_seen": last_err,
                "load_attempts_used": attempts_used,
            },
            "decoding": {"do_sample": False, "num_beams": 1,
                         "repetition_penalty": REP_PENALTY},
            "sample_seed": SEED,
            "abstain_prefix": ABSTAIN_PREFIX,
            "structure_variants": variants,
            "comparison": {
                "step3_old": s_old, "step3c_v2": s_v2,
                "step3d_tamil_llama": s_v3, "step3e_llama31": s_v4,
                "combined_defect_rate": round(combined, 4),
            },
            "go_nogo": {"abstention_ok": crit_abst, "defect_ok": crit_defect,
                        "record2_ok": r2_ok, "decision": "GO" if go else "NO-GO"},
        },
        "records": records,
    }, f, ensure_ascii=False, indent=2)
line("Saved", V5_PATH)
line("File size", f"{os.path.getsize(V5_PATH) / 1024:.1f} KiB")
line("Records written", len(records))
line("matches_prior_run_question all True",
     all(r["matches_prior_run_question"] for r in records))
line("Total script wall-clock",
     f"{time.time() - t_start:.1f} s ({timedelta(seconds=int(time.time() - t_start))})")
print("\n" + SEP)
print("STEP 14 COMPLETE - stopping at 20 questions per instruction")
print(SEP)
