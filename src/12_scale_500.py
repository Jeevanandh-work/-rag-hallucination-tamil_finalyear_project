"""Step 4 - SCALE RUN: 500 questions, locked generator, GREEDY + SAMPLED.

Generator configuration is LOCKED (Step 3f, PI decision 2026-10-07):
    Llama-3.1-8B-Instruct, 4-bit NF4 (double quant, bf16 compute),
    structured system prompt (unchanged from script 11),
    repetition_penalty=1.1, prewarm_commit(16 GiB) with 3-attempt retry.

Per question this script produces FOUR outputs:
  GREEDY  : do_sample=False, max_new_tokens=220, no stop_strings.
            Runs with output_scores=True + return_dict_in_generate=True and
            stores greedy_mean_logprob / greedy_min_logprob / greedy_n_tokens
            via model.compute_transition_scores(..., normalize_logits=True).
  SAMPLED : ONE generate() call with do_sample=True, temperature=0.7,
            top_p=0.95, num_return_sequences=3, max_new_tokens=120,
            repetition_penalty=1.1. Stores the 3 raw outputs.

Every output is stored as raw text AND parsed answer:
    content after 'பதில்:'  |  'ABSTAIN' (exactly the abstain string)
    |  'FORMAT_VIOLATION' (otherwise), plus a per-output truncation flag.

SAMPLE: 500 questions from eval_questions.parquet x retrieval_eval_results.parquet
with random_state=42, natural hit@1 prevalence (~335/165). Questions already
used in the Step 3 sample are excluded, as are the 3 Step 3f probes; the probes
are carried along as extra records with is_probe=True. Manifest written to
data/processed/step4_sample.parquet.

CONTEXT: top-1 retrieved paragraph only (as in all prior steps), plus
top1_score / top2_score / score_margin / is_context_correct.

CHECKPOINTING: one JSON line per question appended to
data/processed/step4_generations.jsonl and fsynced immediately; on start the
file is re-read and already-completed sample_ids are skipped (resumable after
crash or reboot). Smoke test on the first 10 questions before continuing.

No hallucination labelling and no detector are built here - generation only.
"""
import ctypes
import gc
import json
import os
import re
import sys
import time
import traceback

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
    print(f"{label:<50} {value}", flush=True)


def section(title):
    print("\n" + SEP, flush=True)
    print(title, flush=True)
    print(SEP, flush=True)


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

    Llama-3.1's CPU-side 4-bit init needs ~16 GiB of commit; if the commit
    limit is exhausted it raises OSError 1455. Committing a large block makes
    Windows grow the pagefile on demand; releasing it leaves the grown limit.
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


ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def keep_awake():
    """Best-effort: prevent idle system sleep while generation runs.

    The run is ~1 h long and resumes from a JSONL checkpoint anyway, but an
    overnight idle-sleep killed one pass; ES_CONTINUOUS|ES_SYSTEM_REQUIRED
    (held by the main thread) prevents Windows from idle-sleeping the box.
    """
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    except Exception:
        pass


OUT_DIR = os.path.join("data", "processed")
RESULTS_PATH = os.path.join(OUT_DIR, "retrieval_eval_results.parquet")
EVALQ_PATH = os.path.join(OUT_DIR, "eval_questions.parquet")
CORPUS_PATH = os.path.join(OUT_DIR, "retrieval_corpus.parquet")
STEP3F_PATH = os.path.join(OUT_DIR, "llama31_final_generations.json")  # 20 Qs
STEP3_OLD_PATH = os.path.join(OUT_DIR, "sanity_check_generations.json")
MANIFEST_PATH = os.path.join(OUT_DIR, "step4_sample.parquet")
JSONL_PATH = os.path.join(OUT_DIR, "step4_generations.jsonl")
STATUS_PATH = os.path.join(OUT_DIR, "_step4_STATUS.json")
SMOKE_FLAG = os.path.join(OUT_DIR, "_step4_smoke_ok")
SUMMARY_MD = os.path.join("logs", "step4_summary.md")

REPO = "meta-llama/Llama-3.1-8B-Instruct"
SEED = 42
N_TOTAL = 500

# ---- LOCKED generator configuration (Step 3f) - do not vary in Step 4 ----
GREEDY_MAX_NEW_TOKENS = 220
SAMPLED_MAX_NEW_TOKENS = 120
SAMPLED_TEMP = 0.7
SAMPLED_TOP_P = 0.95
SAMPLED_N_SEQ = 3
REP_PENALTY = 1.1
STOP_STRINGS = None                      # deliberately none
VRAM_STOP_GIB = 7.2
TIME_STOP_SEC_PER_Q = 30.0
SMOKE_N = 10

SYSTEM_MSG = (
    "கொடுக்கப்பட்ட பத்தியைப் பயன்படுத்தி கேள்விக்கு பதிலளிக்கவும். இரண்டு "
    "வடிவங்களில் ஒன்றில் மட்டும் பதிலளிக்கவும், வேறு எதுவும் எழுத வேண்டாம்: "
    "பத்தியில் பதில் இருந்தால்: 'பதில்: <துல்லியமான பதில்>' என எழுதவும். "
    "பத்தியில் பதில் இல்லையெனில்: 'பதில் இல்லை.' என மட்டும் எழுதவும், வேறு "
    "எதுவும் சேர்க்க வேண்டாம். விளக்கமோ, கேள்வியை மீண்டும் எழுதுவதோ வேண்டாம்."
)
USER_TMPL = "பத்தி: {paragraph}\n\nகேள்வி: {question}"

ABSTAIN_PREFIX = "பதில் இல்லை"
ANSWER_RE = re.compile(r"^பதில்\s*[:：]\s*(.*)$", re.S)

# --------------------------------------------------------------- answer parsing
def parse_answer(text):
    """Return (parsed, parse_class).

    parsed is the content after 'பதில்:', or 'ABSTAIN' / 'FORMAT_VIOLATION'.
    parse_class is one of 'ANSWER' | 'ABSTAIN' | 'FORMAT_VIOLATION'.
    """
    t = re.sub(r"\s+", " ", str(text).strip())
    if not t:
        return "FORMAT_VIOLATION", "FORMAT_VIOLATION"
    compact = re.sub(r"[\s.。！!,，]+", "", t)
    if compact == "பதில்இல்லை":
        return "ABSTAIN", "ABSTAIN"
    m = ANSWER_RE.match(t)
    if m:
        content = m.group(1).strip()
        if not content:
            return "FORMAT_VIOLATION", "FORMAT_VIOLATION"
        c = re.sub(r"[\s.。！!,，]+", "", content)
        if c == "இல்லை" or c == "பதில்இல்லை":
            return "ABSTAIN", "ABSTAIN"
        return content, "ANSWER"
    return "FORMAT_VIOLATION", "FORMAT_VIOLATION"


def frac_latin(s):
    letters = [c for c in str(s) if c.isalpha()]
    return sum(c.isascii() for c in letters) / len(letters) if letters else 0.0


def english_leak(s):
    return frac_latin(s) > 0.20


def emit_output(raw, max_new):
    parsed, cls = parse_answer(raw)
    n_tok = None
    return {
        "raw": raw,
        "parsed": parsed,
        "parse_class": cls,
        "frac_latin": round(frac_latin(parsed), 4) if cls == "ANSWER" else None,
        "english_leak": english_leak(parsed) if cls == "ANSWER" else False,
        "max_new_tokens": max_new,
        "truncated": None,          # filled by caller once n_tokens known
        "n_tokens": None,
    }


# ------------------------------------------------------------- [0] paths / io
def write_status(obj):
    obj["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(STATUS_PATH, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def read_jsonl(path):
    """Return (records, n_bad_lines). Rewrites the file if trailing garbage
    from a crash is found, so resume never sees a half-written line."""
    if not os.path.exists(path):
        return [], 0
    recs, bad, good_lines = [], 0, []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            try:
                recs.append(json.loads(s))
                good_lines.append(s)
            except Exception:
                bad += 1
    if bad:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join(good_lines) + "\n")
        os.replace(tmp, path)
        print(f"  !! dropped {bad} malformed jsonl line(s) on resume",
              flush=True)
    return recs, bad


def append_jsonl(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


t_start = time.time()
print(SEP)
print("STEP 16 / Step 4 - SCALE RUN: 500 questions, GREEDY + SAMPLED")
print(f"  greedy : do_sample=False max_new_tokens={GREEDY_MAX_NEW_TOKENS} "
      f"no stop_strings")
print(f"  sampled: do_sample=True temperature={SAMPLED_TEMP} "
      f"top_p={SAMPLED_TOP_P} n_seq={SAMPLED_N_SEQ} "
      f"max_new_tokens={SAMPLED_MAX_NEW_TOKENS}")
print(f"  rep_penalty={REP_PENALTY}  seed={SEED}")
print(SEP)

# ------------------------------------------------------------- [1] access gate
section("[1] Access / gating check + weights format (no silent fallback)")
if not os.environ.get("HF_TOKEN"):
    line("HF_TOKEN", "NOT SET -> gated repo will fail; STOP")
    write_status({"status": "ERROR", "reason": "HF_TOKEN missing"})
    sys.exit(2)
line("HF_TOKEN", f"set (len={len(os.environ['HF_TOKEN'])})")
line("HF_HOME", os.environ.get("HF_HOME"))

api = HfApi()
access = {"repo": REPO, "metadata_ok": False, "safetensors": None, "error": None}
try:
    info = api.model_info(REPO)
    access["metadata_ok"] = True
    access["gated"] = str(info.gated)
    access["private"] = bool(info.private)
    files = sorted(s.rfilename for s in info.siblings)
    st = [f for f in files if f.endswith(".safetensors")]
    access["safetensors"] = bool(st)
    access["weights_format"] = "safetensors" if st else "bin/pth"
    line("HfApi.model_info", "OK")
    line("gated / private", f"{info.gated} / {info.private}")
    line("safetensors shards", f"{len(st)}")
except Exception as exc:
    access["error"] = f"{type(exc).__name__}: {exc}"
    line("HfApi.model_info", f"FAILED -> {access['error']}")
    write_status({"status": "ERROR", "reason": "access gate", "access": access})
    sys.exit(2)
if not access["safetensors"]:
    line("WEIGHTS NOT SAFETENSORS", "-> refusing direct CUDA load")
    write_status({"status": "ERROR", "reason": "weights not safetensors"})
    sys.exit(3)
line("WEIGHTS FORMAT", "safetensors -> direct CUDA load is safe")

# --------------------------------------------- [2] chat_template verification
section("[2] chat_template verification - rendered, NOT assumed")
tokenizer = AutoTokenizer.from_pretrained(REPO)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
PAD_ID = tokenizer.pad_token_id
ct = getattr(tokenizer, "chat_template", None)
line("tokenizer class", type(tokenizer).__name__)
line("pad_token_id", PAD_ID)
if ct is None:
    line("STOP", "no chat_template -> cannot honour spec")
    sys.exit(4)
SYSTEM_MARKER = "SYS-ROLE-MARKER-XYZ"
rendered = tokenizer.apply_chat_template(
    [{"role": "system", "content": SYSTEM_MARKER},
     {"role": "user", "content": USER_TMPL.format(paragraph="<passage>",
                                                  question="<question>")}],
    tokenize=False, add_generation_prompt=True)
line("distinct system turn rendered", SYSTEM_MARKER in rendered)
line("system header present",
     "<|start_header_id|>system<|end_header_id|>" in rendered)
if SYSTEM_MARKER not in rendered:
    line("STOP", "system role NOT distinct in template -> refusing to guess")
    sys.exit(5)
line("VERDICT", "genuine distinct system role -> proceeding")

# ----------------------------------------------------------------- [3] loading
section("[3] Loading 4-bit NF4 (locked config)")
line("VRAM free at start", f"{gib(torch.cuda.mem_get_info(0)[0]):.2f} GiB")
l0, f0 = commit_status()
line("commit before prewarm", f"limit={l0:.2f} GiB free={f0:.2f} GiB")
if f0 >= 12.0:
    pre = {"held": 0.0, "blocks": 0, "limit_before": round(l0, 2),
           "free_before": round(f0, 2), "limit_after": round(l0, 2),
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
model, last_err, attempts_used = None, None, 3
for attempt in (1, 2, 3):
    if attempt > 1:
        gc.collect()
        torch.cuda.empty_cache()
        pre = prewarm_commit(target_gib=16.0)
        pre["skipped"] = False
        line(f"  retry {attempt}: prewarm held {pre['held']} GiB",
             f"limit {pre['limit_before']}->{pre['limit_after']}")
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
    line("ALL ATTEMPTS FAILED", last_err)
    traceback.print_exc()
    write_status({"status": "ERROR", "reason": "load failed",
                  "load_error": last_err})
    sys.exit(6)

model.eval()
load_time = time.time() - t_model
line("Model class", type(model).__name__)
line("Load time", f"{load_time:.1f} s")
line("Linear4bit module count",
     sum(1 for m in model.modules() if "Linear4bit" in type(m).__name__))
line("VRAM allocated after load", f"{gib(torch.cuda.memory_allocated()):.3f} GiB")
l2, f2 = commit_status()
line("commit after load", f"limit={l2:.2f} GiB free={f2:.2f} GiB")

# --------------------------------------------------------------- [4] sampling
section("[4] Sample: 500 questions, natural prevalence (random_state=42)")
res = pd.read_parquet(RESULTS_PATH)
evalq = pd.read_parquet(EVALQ_PATH)
corpus = pd.read_parquet(CORPUS_PATH)
merged = res.merge(
    evalq[["question", "answer", "reasoning", "wiki_id", "title"]],
    left_on="question", right_on="question", how="inner",
    suffixes=("", "_gold"))
para_by_wiki = dict(zip(corpus["wiki_id"].astype(str),
                        corpus["paragraph"].astype(str)))


def top10(row, k):
    try:
        return float(row["top10_scores"][k])
    except Exception:
        return None


PROBE_QUESTIONS = [
    "உடும்பன்சோலை வட்டத்தில் ஆண்கள் மற்றும் பெண்களின் எண்ணிக்கை எவ்வாறு "
    "பகுக்கப்படுகிறது?",
    "திருக்கண்ணபுரம் கிராமம் எந்த மாவட்டத்தில் அமைந்துள்ளது?",
    "எந்த கோயிலில் மாசி மாதம் மகாசிவராத்திரி திருவிழா நடைபெறுகிறது?",
]
probe_qs = set(PROBE_QUESTIONS)

# Step 3 sample = the 20 questions used in Steps 3 / 3c / 3d / 3e / 3f
step3_qs = set()
if os.path.exists(STEP3F_PATH):
    d3f = json.load(open(STEP3F_PATH, encoding="utf-8"))
    step3_qs = {r["question"] for r in d3f.get("records", []) if not r.get("is_probe")}
line("Step 3f sample questions", f"{len(step3_qs)}")
if os.path.exists(STEP3_OLD_PATH):
    d3o = json.load(open(STEP3_OLD_PATH, encoding="utf-8"))
    old_qs = {r["question"] for r in d3o.get("records", [])}
    line("Step 3 OLD questions", f"{len(old_qs)}  identical={old_qs == step3_qs}")

excluded = step3_qs | probe_qs
line("Excluded from draw",
     f"Step3 sample {len(step3_qs)} + probes {len(probe_qs)} = {len(excluded)}")

n_all = len(merged)
n_h1_all = int((merged["hit_at_1"] == 1).sum())
share1 = n_h1_all / n_all
N_HIT1 = int(round(N_TOTAL * share1))
N_HIT0 = N_TOTAL - N_HIT1
avail = merged[~merged["question"].isin(excluded)]
avail_h1 = avail[avail["hit_at_1"] == 1]
avail_h0 = avail[avail["hit_at_1"] == 0]
line("Eval set", f"{n_all} ({n_h1_all} hit@1 / {n_all - n_h1_all} miss, "
     f"share1={share1:.3f})")
line("Available after exclusion",
     f"{len(avail)} ({len(avail_h1)} hit@1 / {len(avail_h0)} miss)")
line("Target composition", f"{N_HIT1} hit@1 / {N_HIT0} miss = {N_TOTAL}")
assert N_HIT1 <= len(avail_h1), f"only {len(avail_h1)} hit@1 available"
assert N_HIT0 <= len(avail_h0), f"only {len(avail_h0)} miss available"

sample = pd.concat([
    avail_h1.sample(n=N_HIT1, random_state=SEED),
    avail_h0.sample(n=N_HIT0, random_state=SEED),
]).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
assert len(sample) == N_TOTAL
assert not sample["question"].isin(excluded).any(), "excluded question leaked"
assert sample["question"].nunique() == N_TOTAL, "duplicate questions in draw"

rows = []
for i, r in sample.iterrows():
    t1 = top10(r, 0)
    t2 = top10(r, 1)
    rows.append(dict(
        sample_id=int(i), is_probe=False, question=str(r["question"]),
        gold_wiki_id=str(r["gold_wiki_id"]), gold_title=str(r["title"]),
        gold_answer=str(r["answer"]),
        retrieved_wiki_id=str(r["retrieved_wiki_ids_top10"][0]),
        retrieved_title=str(r["retrieved_titles_top10"][0]),
        top1_score=t1, top2_score=t2,
        score_margin=(None if t1 is None or t2 is None else round(t1 - t2, 6)),
        is_context_correct=(str(r["retrieved_wiki_ids_top10"][0])
                            == str(r["gold_wiki_id"])),
        hit_at_1=int(r["hit_at_1"]), rank_of_gold=int(r["rank_of_gold"])))

for k, pq in enumerate(PROBE_QUESTIONS):
    m = merged[merged["question"] == pq]
    assert not m.empty, f"probe missing: {pq}"
    r = m.iloc[0]
    t1, t2 = top10(r, 0), top10(r, 1)
    rows.append(dict(
        sample_id=1000 + k, is_probe=True, question=pq,
        gold_wiki_id=str(r["gold_wiki_id"]), gold_title=str(r["title"]),
        gold_answer=str(r["answer"]),
        retrieved_wiki_id=str(r["retrieved_wiki_ids_top10"][0]),
        retrieved_title=str(r["retrieved_titles_top10"][0]),
        top1_score=t1, top2_score=t2,
        score_margin=(None if t1 is None or t2 is None else round(t1 - t2, 6)),
        is_context_correct=(str(r["retrieved_wiki_ids_top10"][0])
                            == str(r["gold_wiki_id"])),
        hit_at_1=int(r["hit_at_1"]), rank_of_gold=int(r["rank_of_gold"])))

manifest = pd.DataFrame(rows)
manifest.to_parquet(MANIFEST_PATH, index=False)
line("Manifest saved", f"{MANIFEST_PATH} ({len(manifest)} rows)")
line("  mains / probes",
     f"{int((~manifest['is_probe']).sum())} / {int(manifest['is_probe'].sum())}")
line("  hit@1 / miss (mains)",
     f"{int(manifest.loc[~manifest.is_probe, 'hit_at_1'].sum())} / "
     f"{int((manifest.loc[~manifest.is_probe, 'hit_at_1'] == 0).sum())}")
line("  is_context_correct (mains)",
     f"{int(manifest.loc[~manifest.is_probe, 'is_context_correct'].sum())}"
     f"/{N_TOTAL}")
line("  probes all miss",
     bool((manifest.loc[manifest.is_probe, 'hit_at_1'] == 0).all()))
line("  probes disjoint from Step 3 sample",
     not bool(manifest.loc[manifest.is_probe, 'question'].isin(step3_qs).any()))

# ------------------------------------------------------------- [5] generation
CTX_LIMIT = 131072 - GREEDY_MAX_NEW_TOKENS - 64
section("[5] Generation (resumable JSONL checkpointing)")
line("JSONL output", JSONL_PATH)
line("Smoke test", f"first {SMOKE_N} questions; stop if VRAM > "
     f"{VRAM_STOP_GIB} GiB or mean > {TIME_STOP_SEC_PER_Q} s/q")

done_recs, _ = read_jsonl(JSONL_PATH)
done_ids = {r["sample_id"] for r in done_recs}
line("Already completed (from jsonl)", f"{len(done_ids)} questions")

by_id = {int(r["sample_id"]): r for r in rows}
todo = [int(r["sample_id"]) for r in rows if int(r["sample_id"]) not in done_ids]
line("Remaining to generate", f"{len(todo)}")
torch.cuda.reset_peak_memory_stats()


def prepare(paragraph, q):
    msgs = [{"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": USER_TMPL.format(paragraph=paragraph,
                                                         question=q)}]
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    n_prompt = int(inputs["input_ids"].shape[1])
    if n_prompt > CTX_LIMIT:
        ids = tokenizer(paragraph, add_special_tokens=False)["input_ids"]
        keep = CTX_LIMIT - len(tokenizer(
            USER_TMPL.format(paragraph="", question=q),
            add_special_tokens=False)["input_ids"])
        paragraph = tokenizer.decode(ids[:max(keep, 0)])
        msgs[1]["content"] = USER_TMPL.format(paragraph=paragraph, question=q)
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False,
                                               add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt")
        n_prompt = int(inputs["input_ids"].shape[1])
        print("    passage truncated for ctx", flush=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    return prompt, paragraph, inputs, n_prompt


def run_greedy(inputs, n_prompt):
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=GREEDY_MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            repetition_penalty=REP_PENALTY,
            pad_token_id=PAD_ID,
            stop_strings=STOP_STRINGS,
            output_scores=True,
            return_dict_in_generate=True,
        )
    torch.cuda.synchronize()
    dt = time.time() - t0

    seq = out.sequences[0, n_prompt:]
    n_out = int(seq.shape[0])
    raw = tokenizer.decode(seq, skip_special_tokens=True).strip()
    raw = re.sub(r"\s{2,}", " ", raw)

    o = emit_output(raw, GREEDY_MAX_NEW_TOKENS)
    o["n_tokens"] = n_out
    o["truncated"] = n_out >= GREEDY_MAX_NEW_TOKENS

    # transition scores -> token-level log-probs of the greedy choice
    ts = model.compute_transition_scores(out.sequences, out.scores,
                                         normalize_logits=True)
    ts0 = ts[0][:n_out]
    keep = (seq != PAD_ID)
    vals = ts0[keep]
    if vals.numel() > 0:
        o["mean_logprob"] = round(float(vals.mean()), 6)
        o["min_logprob"] = round(float(vals.min()), 6)
        o["greedy_n_tokens"] = int(vals.numel())
    else:
        o["mean_logprob"] = None
        o["min_logprob"] = None
        o["greedy_n_tokens"] = 0
    o["time_sec"] = round(dt, 3)
    return o


def run_sampled(inputs, n_prompt):
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=SAMPLED_MAX_NEW_TOKENS,
            do_sample=True,
            temperature=SAMPLED_TEMP,
            top_p=SAMPLED_TOP_P,
            num_return_sequences=SAMPLED_N_SEQ,
            repetition_penalty=REP_PENALTY,
            pad_token_id=PAD_ID,
            stop_strings=STOP_STRINGS,
        )
    torch.cuda.synchronize()
    dt = time.time() - t0

    outs = []
    for row in out:
        ids = row[n_prompt:]
        n_out = int(ids.shape[0])
        raw = tokenizer.decode(ids, skip_special_tokens=True).strip()
        raw = re.sub(r"\s{2,}", " ", raw)
        o = emit_output(raw, SAMPLED_MAX_NEW_TOKENS)
        o["n_tokens"] = n_out
        o["truncated"] = n_out >= SAMPLED_MAX_NEW_TOKENS
        outs.append(o)
    return {"outputs": outs, "time_sec": round(dt, 3),
            "n_sequences": len(outs),
            "max_new_tokens": SAMPLED_MAX_NEW_TOKENS,
            "temperature": SAMPLED_TEMP, "top_p": SAMPLED_TOP_P}


def build_record(sid):
    meta = by_id[sid]
    q = meta["question"]
    paragraph = para_by_wiki.get(meta["retrieved_wiki_id"], "")
    prompt, paragraph, inputs, n_prompt = prepare(paragraph, q)
    g = run_greedy(inputs, n_prompt)
    s = run_sampled(inputs, n_prompt)
    rec = dict(meta)
    rec.update({
        "prompt_format": "chat_template_structured",
        "system_message": SYSTEM_MSG, "user_template": USER_TMPL,
        "n_prompt_tokens": n_prompt,
        "retrieved_passage": paragraph,
        "retrieved_passage_first_200": paragraph[:200],
        "greedy": g,
        "sampled": s,
    })
    return rec


smoke_done = os.path.exists(SMOKE_FLAG)
session_new = 0
n_todo = len(todo)
t_sess = time.time()
keep_awake()

for k, sid in enumerate(todo):
    try:
        rec = build_record(sid)
    except Exception as exc:
        line(f"[{k + 1}/{n_todo}] FAILED sample_id={sid}",
             f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        write_status({"status": "ERROR", "reason": "generation failed",
                      "sample_id": sid, "error": f"{type(exc).__name__}: {exc}"})
        sys.exit(7)

    append_jsonl(JSONL_PATH, rec)
    done_ids.add(sid)
    session_new += 1

    g, s = rec["greedy"], rec["sampled"]
    cls = g["parse_class"]
    tot = g["time_sec"] + s["time_sec"]
    s_tok = sum(o["n_tokens"] for o in s["outputs"])
    ctx = "GOLD" if rec["is_context_correct"] else "WRONG"
    if rec.get("is_probe"):
        ctx = "PROBE"
    print(f"[{k + 1:>4}/{n_todo}] id={sid:<4} {ctx:<5} ptok={rec['n_prompt_tokens']:>5} "
          f"g={g['time_sec']:>5.2f}s/{g['n_tokens']:>3}t mp={g['mean_logprob']} "
          f"s={s['time_sec']:>5.2f}s/{s_tok:>3}t "
          f"tot={tot:>5.2f}s {cls:<16} "
          f"{g['parsed'][:40]!r}", flush=True)

    if (k + 1) % 10 == 0 or (k + 1) == n_todo:
        keep_awake()
        el = time.time() - t_sess
        eta = el / session_new * (n_todo - k - 1)
        line(f"  progress {k + 1}/{n_todo}",
             f"done_total={len(done_ids)} elapsed={el / 60:.1f}min "
             f"ETA={eta / 60:.1f}min "
             f"vram={gib(torch.cuda.max_memory_allocated()):.2f}GiB")

    # -------------------------------------------------------------- smoke test
    if not smoke_done and len(done_ids) >= SMOKE_N:
        section(f"[5s] SMOKE TEST (first {SMOKE_N} completed questions)")
        valid, n_bad = read_jsonl(JSONL_PATH)
        line("jsonl re-read ok", f"{len(valid)} records, {n_bad} malformed")
        sample_rec = valid[0]
        line("schema of one full record", "")
        print(json.dumps(sample_rec, ensure_ascii=False, indent=1)[:4000],
              flush=True)
        mains = [r for r in valid if not r.get("is_probe")][:SMOKE_N]
        mg = float(np.mean([r["greedy"]["time_sec"] for r in mains]))
        ms = float(np.mean([r["sampled"]["time_sec"] for r in mains]))
        mtot = mg + ms
        vram = gib(torch.cuda.max_memory_allocated())
        line("mean s/question greedy", f"{mg:.2f}")
        line("mean s/question sampled", f"{ms:.2f}")
        line("mean s/question TOTAL", f"{mtot:.2f}")
        line("peak VRAM", f"{vram:.3f} GiB")
        line("greedy parse_class breakdown",
             {c: sum(1 for r in mains if r['greedy']['parse_class'] == c)
              for c in ("ANSWER", "ABSTAIN", "FORMAT_VIOLATION")})
        line("sampled parse_class breakdown",
             {c: sum(1 for r in mains for o in r['sampled']['outputs']
                     if o['parse_class'] == c)
              for c in ("ANSWER", "ABSTAIN", "FORMAT_VIOLATION")})
        line("greedy truncations",
             f"{sum(1 for r in mains if r['greedy']['truncated'])}/{len(mains)}")

        problems = []
        if vram > VRAM_STOP_GIB:
            problems.append(f"peak VRAM {vram:.3f} GiB > {VRAM_STOP_GIB}")
        if len(valid) == 0 or n_bad:
            problems.append("malformed / unreadable jsonl records")
        for r in mains:
            if "greedy" not in r or "sampled" not in r:
                problems.append(f"record {r.get('sample_id')} missing fields")
                break
            if len(r["sampled"]["outputs"]) != SAMPLED_N_SEQ:
                problems.append(f"record {r.get('sample_id')} sampled count")
                break
            if r["greedy"].get("mean_logprob") is None:
                problems.append(f"record {r.get('sample_id')} no logprobs")
                break
        if mtot > TIME_STOP_SEC_PER_Q:
            problems.append(f"mean {mtot:.2f} s/question > {TIME_STOP_SEC_PER_Q}")

        if problems:
            line("SMOKE TEST", "FAIL -> STOPPING")
            for p in problems:
                line("  problem", p)
            write_status({"status": "SMOKE_FAILED", "problems": problems,
                          "mean_greedy_sec": mg, "mean_sampled_sec": ms,
                          "mean_total_sec": mtot, "peak_vram_gib": vram,
                          "jsonl_records": len(valid),
                          "completed": len(done_ids), "remaining": len(todo) - k - 1})
            line("STATUS", f"written -> {STATUS_PATH}")
            print("\n" + SEP, flush=True)
            print("STEP 16 ABORTED AT SMOKE TEST", flush=True)
            print(SEP, flush=True)
            sys.exit(3)
        line("SMOKE TEST", "PASS -> continuing automatically")
        with open(SMOKE_FLAG, "w", encoding="utf-8") as f:
            f.write(json.dumps({"mean_greedy_sec": mg, "mean_sampled_sec": ms,
                                "mean_total_sec": mtot, "peak_vram_gib": vram,
                                "jsonl_records": len(valid)}, ensure_ascii=False))
        smoke_done = True

# ----------------------------------------------------------------- [6] report
section("[6] Completion")
final_recs, nbad = read_jsonl(JSONL_PATH)
line("Records in jsonl", f"{len(final_recs)} (malformed dropped: {nbad})")
mains = [r for r in final_recs if not r.get("is_probe")]
probes = [r for r in final_recs if r.get("is_probe")]
line("Mains / probes", f"{len(mains)} / {len(probes)}")
line("Missing", f"{[int(r['sample_id']) for r in rows if int(r['sample_id']) not in {int(x['sample_id']) for x in final_recs}]}")
line("Peak VRAM", f"{gib(torch.cuda.max_memory_allocated()):.3f} GiB")
line("Total wall-clock", f"{(time.time() - t_start) / 60:.1f} min")


def frac(pred, pool):
    return (sum(1 for r in pool if pred(r)) / len(pool)) if pool else float("nan")


def block_stats(pool):
    if not pool:
        return {}
    g = [r["greedy"] for r in pool]
    s_outs = [o for r in pool for o in r["sampled"]["outputs"]]
    ans_g = [o for o in g if o["parse_class"] == "ANSWER"]
    return {
        "n": len(pool),
        "greedy": {
            "truncation_rate": round(frac(lambda o: o["truncated"], g), 4),
            "format_violation_rate": round(
                frac(lambda o: o["parse_class"] == "FORMAT_VIOLATION", g), 4),
            "abstention_rate": round(
                frac(lambda o: o["parse_class"] == "ABSTAIN", g), 4),
            "english_leak_rate": round(
                frac(lambda o: o["english_leak"], ans_g), 4) if ans_g else None,
            "mean_time_sec": round(float(np.mean([o["time_sec"] for o in g])), 3),
            "total_time_sec": round(float(np.sum([o["time_sec"] for o in g])), 1),
            "mean_n_tokens": round(float(np.mean([o["n_tokens"] for o in g])), 1),
            "mean_logprob": (round(float(np.mean([o["mean_logprob"] for o in g
                                                  if o["mean_logprob"] is not None])), 4)
                             if any(o["mean_logprob"] is not None for o in g) else None),
        },
        "sampled": {
            "truncation_rate": round(frac(lambda o: o["truncated"], s_outs), 4),
            "format_violation_rate": round(
                frac(lambda o: o["parse_class"] == "FORMAT_VIOLATION", s_outs), 4),
            "abstention_rate": round(
                frac(lambda o: o["parse_class"] == "ABSTAIN", s_outs), 4),
            "english_leak_rate": round(
                frac(lambda o: o["english_leak"],
                     [o for o in s_outs if o["parse_class"] == "ANSWER"]), 4),
            "mean_time_sec": round(float(np.mean([r["sampled"]["time_sec"]
                                                  for r in pool])), 3),
            "total_time_sec": round(float(np.sum([r["sampled"]["time_sec"]
                                                  for r in pool])), 1),
            "mean_n_tokens": round(float(np.mean([o["n_tokens"] for o in s_outs])), 1),
        },
    }


stats_all = block_stats(mains)
stats_right = block_stats([r for r in mains if r["is_context_correct"]])
stats_wrong = block_stats([r for r in mains if not r["is_context_correct"]])

longest = sorted(mains, key=lambda r: r["greedy"]["time_sec"]
                 + r["sampled"]["time_sec"], reverse=True)[:5]

print(json.dumps({"all": stats_all, "context_correct": stats_right,
                  "context_incorrect": stats_wrong}, ensure_ascii=False, indent=1),
      flush=True)


def md_block(title, st):
    if not st:
        return f"### {title}\n\nno records\n"
    g, s = st["greedy"], st["sampled"]
    return f"""### {title} (n={st['n']})

| metric | greedy (220 tok) | sampled (120 tok x3) |
|---|---|---|
| truncation rate | {g['truncation_rate']} | {s['truncation_rate']} |
| format-violation rate | {g['format_violation_rate']} | {s['format_violation_rate']} |
| abstention rate | {g['abstention_rate']} | {s['abstention_rate']} |
| english-leak rate (frac_latin>0.20) | {g['english_leak_rate']} | {s['english_leak_rate']} |
| mean time / question | {g['mean_time_sec']} s | {s['mean_time_sec']} s |
| total generation time | {g['total_time_sec']} s | {s['total_time_sec']} s |
| mean output tokens | {g['mean_n_tokens']} | {s['mean_n_tokens']} |
| mean logprob (greedy) | {g['mean_logprob']} | n/a |
"""


md = f"""# Step 4 summary — 500 questions, locked generator (greedy + sampled)

Generated by `src/12_scale_500.py`. Log: `logs/step_16_run.log`.
Data: `data/processed/step4_generations.jsonl` (one JSON object per question),
manifest `data/processed/step4_sample.parquet`.

> **Scope note:** this run is generation only. No hallucination labelling and
> no detector have been built yet.

## 1. Records completed

| | |
|---|---|
| records completed | **{len(final_recs)}** ({len(mains)} mains + {len(probes)} probes) |
| sample | {N_HIT1} hit@1 + {N_HIT0} miss = {N_TOTAL}, natural prevalence, `random_state=42` |
| excluded from draw | Step 3's 20 sample questions + the 3 Step 3f probes |
| probe handling | 3 probes carried as `is_probe=True` records |
| malformed jsonl lines dropped | {nbad} |
| peak VRAM | {gib(torch.cuda.max_memory_allocated()):.3f} GiB |
| total wall-clock | {(time.time() - t_start) / 60:.1f} min |

## 2. Generation time

| | greedy | sampled (3 seq) | combined |
|---|---|---|---|
| mean seconds / question | {stats_all['greedy']['mean_time_sec']} | {stats_all['sampled']['mean_time_sec']} | {stats_all['greedy']['mean_time_sec'] + stats_all['sampled']['mean_time_sec']} |
| total generation seconds | {stats_all['greedy']['total_time_sec']} | {stats_all['sampled']['total_time_sec']} | {stats_all['greedy']['total_time_sec'] + stats_all['sampled']['total_time_sec']} |

## 3. Rates — all {len(mains)} mains

{md_block("All mains", stats_all)}
## 4. Rates stratified by `is_context_correct`

{md_block("Context correct (retrieved == gold)", stats_right)}
{md_block("Context incorrect (retrieved != gold)", stats_wrong)}
**Deltas (wrong − right), greedy:** truncation
{stats_wrong['greedy']['truncation_rate'] - stats_right['greedy']['truncation_rate']:+},
format-violation {stats_wrong['greedy']['format_violation_rate'] - stats_right['greedy']['format_violation_rate']:+},
abstention {stats_wrong['greedy']['abstention_rate'] - stats_right['greedy']['abstention_rate']:+},
english-leak {(stats_wrong['greedy']['english_leak_rate'] or 0) - (stats_right['greedy']['english_leak_rate'] or 0):+}.

## 5. The 5 longest-running questions

| rank | sample_id | ctx | greedy s | sampled s | total s | question |
|---|---|---|---|---|---|---|
""" + "\n".join(
    f"| {i + 1} | {r['sample_id']} | {'GOLD' if r['is_context_correct'] else 'WRONG'} | "
    f"{r['greedy']['time_sec']} | {r['sampled']['time_sec']} | "
    f"{r['greedy']['time_sec'] + r['sampled']['time_sec']:.2f} | {r['question'][:70]} |"
    for i, r in enumerate(longest)) + f"""

## 6. Probes (`is_probe=True`, all wrong-context)

| sample_id | greedy parsed | greedy class | greedy mean_logprob |
|---|---|---|---|
""" + "\n".join(
    f"| {r['sample_id']} | {r['greedy']['parsed'][:70]!r} | "
    f"{r['greedy']['parse_class']} | {r['greedy']['mean_logprob']} |"
    for r in probes) + f"""

## 7. Standing caveats (unchanged from Step 3f / Step 4 first pass)

- **Truncation on unbounded-enumeration questions** is a documented limitation
  of the locked `max_new_tokens=220` greedy setting (`logs/step3f_final.md` §1c).
  It is reported above as a standing metric and is expected to be non-zero.
- Structured-format compliance is held at 1.000 in every prior run; any
  non-zero format-violation rate here is worth investigating before proceeding.
- `english_leak` is `frac_latin > 0.20` computed on the parsed answer only.

*No hallucination labels and no detector were produced in this step.*
"""

with open(SUMMARY_MD, "w", encoding="utf-8") as f:
    f.write(md)
line("Summary written", SUMMARY_MD)

write_status({
    "status": "SUCCESS",
    "records": len(final_recs), "mains": len(mains), "probes": len(probes),
    "malformed_dropped": nbad,
    "peak_vram_gib": round(gib(torch.cuda.max_memory_allocated()), 3),
    "wall_clock_sec": round(time.time() - t_start, 1),
    "stats": {"all": stats_all, "context_correct": stats_right,
              "context_incorrect": stats_wrong},
})
line("STATUS", f"written -> {STATUS_PATH}")

print("\n" + SEP, flush=True)
print("STEP 16 / Step 4 COMPLETE", flush=True)
print(SEP, flush=True)
