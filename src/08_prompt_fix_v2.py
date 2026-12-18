import gc
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import timedelta

# Xet/CAS backend fails on this box for large downloads (see step3 summary).
# Model is cached; this is belt-and-braces and must precede any HF network use.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEP = "=" * 78


def line(label, value=""):
    print(f"{label:<46} {value}")


def section(title):
    print("\n" + SEP)
    print(title)
    print(SEP)


def gib(n):
    return n / 1024 ** 3


OUT_DIR = os.path.join("data", "processed")
RESULTS_PATH = os.path.join(OUT_DIR, "retrieval_eval_results.parquet")
EVALQ_PATH = os.path.join(OUT_DIR, "eval_questions.parquet")
CORPUS_PATH = os.path.join(OUT_DIR, "retrieval_corpus.parquet")
V1_PATH = os.path.join(OUT_DIR, "sanity_check_generations.json")     # Step 3  OLD
V2_PATH = os.path.join(OUT_DIR, "revalidation_generations.json")    # Step 3b broken
V3_PATH = os.path.join(OUT_DIR, "prompt_v2_generations.json")       # this run
CACHE_PATH = os.path.join(OUT_DIR, "_08_partial_cache.json")

REPO = "mistralai/Mistral-7B-Instruct-v0.3"
SEED = 42
N_GOOD, N_BAD = 15, 5

# --- OLD marker (Step 3 + Step 3b) -------------------------------------------
OLD_MARKER = "கொடுக்கப்பட்ட பத்தியில் பதில் இல்லை"
# --- NEW shorter marker (v2), Step 4b ------------------------------------------
NEW_MARKER = "பதில் இல்லை"

# (b) Trailing abstain clause shortened to reduce verbatim echo surface.
NEW_SYSTEM_PROMPT = (
    "நீங்கள் கொடுக்கப்பட்ட தமிழ்ப் பத்தியைப் பயன்படுத்தி கேள்விக்குப் பதிலளிக்கும் "
    "உதவியாளர். பத்தியில் உள்ள தகவலைப் பயன்படுத்தி சுருக்கமாகவும் தெளிவாகவும் "
    "தமிழில் மட்டும் பதிலளிக்கவும். ஆங்கில வார்த்தைகளையோ, அடைப்புக்குறிக்குள் "
    "விளக்கங்களையோ சேர்க்க வேண்டாம். பத்தியை கவனமாகப் படித்த பிறகும் பதில் "
    f"இல்லை எனில், '{NEW_MARKER}.' என மட்டும் எழுதவும்."
)
# (a) Force-Tamil line goes LAST in the USER message, closest to generation.
USER_TEMPLATE = ("பத்தி (Passage): {paragraph}\n\n"
                 "கேள்வி (Question): {question}\n\n"
                 "தமிழில் மட்டும் பதிலளிக்கவும்.")
FORCE_TAMIL_LINE = "தமிழில் மட்டும் பதிலளிக்கவும்."

MAX_NEW_TOKENS = 100          # (c) down from 200
REP_PENALTY = 1.15# (c)
STOP_STRINGS = ["(", "\n\n"]  # (c) unchanged from script 07

# (d) Meta-answer prefixes. The last two Tamil entries cover the
# "இந்த கேள்வி ... பற்றியது" phrasing either way it is split.
META_PREFIXES = [
    "the question", "answer:", "the passage", "this question",
    "இந்த கேள்வி", "பற்றியது",
]
# (d) Instruction-echo patterns to strip BEFORE abstention detection so that an
# echoed marker inside quoted instruction text is not scored as an abstention.
ECHO_PATTERNS = [
    r"என்று\s*பதிலளிக்கலாம்",
    r"என\s*மட்டும்\s*எழுதவும்",
    r"['\"][^'\"]*பதில்\s*இல்லை[^'\"]*['\"]",
    r"['\"]கொடுக்கப்பட்ட\s*பத்தியில்\s*பதில்\s*இல்லை['\"]*",
]


def strip_trailing_open_paren(s):
    """Strip trailing ' (' and surrounding whitespace left by stop_strings."""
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
    """Remove instruction-echo spans so marker detection is not contaminated."""
    out = text
    for pat in ECHO_PATTERNS:
        out = re.sub(pat, " ", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def is_meta(text):
    t = text.strip().lower()
    return any(t.startswith(p) for p in META_PREFIXES)


def frac_latin(s):
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isascii() for c in letters) / len(letters)


t_start = time.time()
print(SEP)
print("STEP 12 - PROMPT FIX v2  |  three-way A/B/C vs Step 3 and Step 3b")
print(SEP)

section("[1] Loading model (4-bit NF4, cached)")
line("Repo", REPO)
line("VRAM free at start", f"{gib(torch.cuda.mem_get_info(0)[0]):.2f} GiB")
t_model = time.time()
tokenizer = AutoTokenizer.from_pretrained(REPO)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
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
)
model.eval()
load_time = time.time() - t_model
line("Model class", type(model).__name__)
line("Load time (cached)", f"{load_time:.1f} s")
line("Linear4bit module count",
     sum(1 for m in model.modules() if "Linear4bit" in type(m).__name__))
line("model.is_quantized", getattr(model, "is_quantized", None))
alloc_after_load = torch.cuda.memory_allocated()
resv_after_load = torch.cuda.memory_reserved()
free_after_load = torch.cuda.mem_get_info(0)[0]
line("VRAM allocated after load", f"{gib(alloc_after_load):.3f} GiB")
line("VRAM reserved after load", f"{gib(resv_after_load):.3f} GiB")
line("VRAM free after load", f"{gib(free_after_load):.3f} GiB")

section("[2] Rebuilding the identical 20-question sample (seed=42)")
res = pd.read_parquet(RESULTS_PATH)
evalq = pd.read_parquet(EVALQ_PATH)
corpus = pd.read_parquet(CORPUS_PATH)
merged = res.merge(
    evalq[["question", "answer", "reasoning", "wiki_id", "title"]],
    left_on="question", right_on="question", how="inner", suffixes=("", "_gold"),
)
good = merged[merged["hit_at_1"] == 1]
bad = merged[merged["hit_at_1"] == 0]
sample = pd.concat([
    good.sample(n=N_GOOD, random_state=SEED),
    bad.sample(n=N_BAD, random_state=SEED),
]).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
line("Rebuilt sample rows", len(sample))
line("  hit_at_1==True", int((sample["hit_at_1"] == 1).sum()))
line("  hit_at_1==False", int((sample["hit_at_1"] == 0).sum()))

v1 = json.load(open(V1_PATH, encoding="utf-8"))
v2 = json.load(open(V2_PATH, encoding="utf-8"))
v1_by_q = {r["question"]: r for r in v1["records"]}
v2_by_q = {r["question"]: r for r in v2["records"]}
line("Step 3 questions", len(v1_by_q))
line("Step 3b questions", len(v2_by_q))
line("Question sets identical to both prior runs",
     set(sample["question"].tolist()) == set(v1_by_q) == set(v2_by_q))
para_by_wiki = dict(zip(corpus["wiki_id"].astype(str), corpus["paragraph"].astype(str)))
same_ctx = sum(
    1 for _, row in sample.iterrows()
    if v1_by_q.get(row["question"], {}).get("retrieved_passage") ==
    para_by_wiki.get(str(row["retrieved_wiki_ids_top10"][0]), ""))
line("Records with identical retrieved context vs Step 3", f"{same_ctx}/20")

section("[3] v2 prompt")
print("--- system ---")
print(NEW_SYSTEM_PROMPT)
print("\n--- user template ---")
print(USER_TEMPLATE)
print("\n--- changes applied ---")
print("a) force-Tamil line appended as LAST line of USER message")
print("b) abstain clause shortened -> new marker 'பதில் இல்லை.'")
print(f"c) max_new_tokens={MAX_NEW_TOKENS}, repetition_penalty={REP_PENALTY}, "
      f"stop_strings={STOP_STRINGS} + tokenizer=")
print("d) post-process: strip trailing '(' , strip instruction echoes, flag meta-answers")
line("Old marker (still a substring of new)", OLD_MARKER)
line("New marker", NEW_MARKER)
line("NEW marker is substring of OLD marker", NEW_MARKER in OLD_MARKER)
line("  -> echo-strip MUST run before detection", "enforced in pipeline")

section(f"[4] Generating {len(sample)} answers (v2 settings)")
records = []
cache = {}
if os.path.exists(CACHE_PATH):
    try:
        cache = {r["question"]: r for r in json.load(open(CACHE_PATH, encoding="utf-8"))}
        print(f"  resuming from cache: {len(cache)} records", flush=True)
    except Exception as exc:
        print(f"  cache unreadable ({type(exc).__name__}), starting fresh", flush=True)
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
        print(f"[{i + 1:>2}/20] CACHED tok={cached['n_output_tokens']:>3} "
              f"meta={cached['is_meta_answer']} ab={cached['abstained']} "
              f"{cached['cleaned_answer'][:50]!r}", flush=True)
        continue

    msgs = [
        {"role": "system", "content": NEW_SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(
            paragraph=paragraph, question=q)},
    ]
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    n_prompt_tokens = int(inputs["input_ids"].shape[1])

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
    n_out_tokens = int(new_ids.shape[0])
    raw = tokenizer.decode(new_ids, skip_special_tokens=True).strip()

    # (d) post-processing pipeline, in this exact order
    stage1 = strip_trailing_open_paren(raw)      # tidy stop-string artifact
    cleaned = strip_echo(stage1)                  # remove echoed instructions
    cleaned = strip_trailing_open_paren(cleaned)
    meta_flag = is_meta(cleaned)
    used_new_marker = NEW_MARKER in cleaned
    used_old_marker_only = (OLD_MARKER in cleaned) and not used_new_marker
    # meta answers must NOT count as abstentions or as correct
    abstained = used_new_marker and not meta_flag
    tps = n_out_tokens / gen_time if gen_time > 0 else 0.0
    finish_reason = "length" if n_out_tokens >= MAX_NEW_TOKENS else "stop"

    p1, p2 = v1_by_q.get(q, {}), v2_by_q.get(q, {})
    records.append({
        "id": int(i),
        "question": q,
        "gold_wiki_id": gold_wiki,
        "gold_title": str(row["title"]),
        "gold_answer": str(row["answer"]),
        "gold_reasoning": str(row["reasoning"]),
        "retrieved_wiki_id": retrieved_wiki,
        "retrieved_title": retrieved_title,
        "retrieved_passage": paragraph,
        "retrieved_passage_first_200": paragraph[:200],
        "is_context_correct": retrieved_wiki == gold_wiki,
        "hit_at_1": int(row["hit_at_1"]),
        "rank_of_gold": int(row["rank_of_gold"]),
        "prompt": prompt,
        "n_prompt_tokens": n_prompt_tokens,
        "generated_answer_raw": raw,
        "generated_answer": cleaned,
        "cleaned_answer": cleaned,
        "generated_answer_truncated_200": cleaned[:200],
        "n_output_tokens": n_out_tokens,
        "generation_time_sec": round(gen_time, 3),
        "tokens_per_sec": round(tps, 3),
        "finish_reason": finish_reason,
        "abstained": abstained,
        "used_new_abstain_marker": used_new_marker,
        "used_old_marker_only": used_old_marker_only,
        "is_meta_answer": meta_flag,
        "empty_answer": len(cleaned.strip()) == 0,
        "matches_prior_run_question": q in v1_by_q and q in v2_by_q,
        "step3_old_answer": p1.get("generated_answer", ""),
        "step3_old_abstained": p1.get("abstained"),
        "step3b_answer": p2.get("generated_answer", ""),
        "step3b_abstained": p2.get("abstained"),
    })

    print(f"[{i + 1:>2}/20] ctx={'GOLD' if retrieved_wiki == gold_wiki else 'WRONG'} "
          f"tok={n_out_tokens:>3} t={gen_time:>5.2f}s meta={meta_flag} "
          f"ab={abstained} fin={finish_reason} {cleaned[:50]!r}", flush=True)

    cache[q] = records[-1]
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(list(cache.values()), f, ensure_ascii=False)

section("[5] v2 summary statistics")
gen_times = np.array([r["generation_time_sec"] for r in records])
tps_arr = np.array([r["tokens_per_sec"] for r in records])
out_toks = np.array([r["n_output_tokens"] for r in records])
line("Records", len(records))
line("Mean tokens/sec", f"{tps_arr.mean():.2f}")
line("Median tokens/sec", f"{np.median(tps_arr):.2f}")
line("Mean generation time per question", f"{gen_times.mean():.2f} s")
line("Median generation time", f"{np.median(gen_times):.2f} s")
line("Mean output tokens", f"{out_toks.mean():.1f}")
line("Truncated at max_new_tokens", f"{sum(r['finish_reason'] == 'length' for r in records)}/20")
line("Empty answers", f"{sum(r['empty_answer'] for r in records)}/20")
line("Raw answer needed trailing-'(' cleanup",
     f"{sum(1 for r in records if r['generated_answer_raw'].strip() != r['generated_answer_raw'])}/20")
line("Echo stripping changed the answer",
     f"{sum(1 for r in records if strip_echo(strip_trailing_open_paren(r['generated_answer_raw'])) != strip_trailing_open_paren(r['generated_answer_raw']))}/20")
line("used_new_abstain_marker", f"{sum(r['used_new_abstain_marker'] for r in records)}/20")
line("is_meta_answer", f"{sum(r['is_meta_answer'] for r in records)}/20")

section("[6] THREE-WAY comparison: Step 3 (OLD) vs Step 3b (broken) vs v2")


def stats2(recs, marker, cap):
    """Recompute all rates with ONE identical detector for apples-to-apples.

    Each run's own token cap is used for the truncation rate.
    """
    n = len(recs)
    abst = meta = trunc = leak = 0
    for r in recs:
        raw = r.get("generated_answer_raw", r["generated_answer"])
        cleaned = strip_echo(strip_trailing_open_paren(raw))
        m = is_meta(cleaned)
        meta += m
        abst += (marker in cleaned) and not m
        trunc += r["n_output_tokens"] >= cap
        leak += bool([c for c in cleaned if c.isascii() and c.isalpha()])
    return dict(abst=abst / n, meta=meta / n, leak=leak / n, trunc=trunc / n,
                mean_t=float(np.mean([r["generation_time_sec"] for r in recs])),
                mean_tok=float(np.mean([r["n_output_tokens"] for r in recs])))


s_old = stats2(v1["records"], OLD_MARKER, 200)
s_3b = stats2(v2["records"], OLD_MARKER, 200)
s_v2 = stats2(records, NEW_MARKER, MAX_NEW_TOKENS)

line("Detector: identical cleaning + meta-prefix list applied to ALL three runs.")
line("Abstention marker: OLD/3b use the long marker; v2 uses the short marker.")
print()
print(f"{'metric':<34}{'Step 3 OLD':<16}{'Step 3b broken':<17}{'v2':<10}")
for key, label in [("abst", "Abstention rate"),
                   ("leak", "English/Latin leakage rate"),
                   ("meta", "Meta-answer rate"),
                   ("trunc", "Truncation rate"),
                   ("mean_t", "Mean time/question (s)"),
                   ("mean_tok", "Mean output tokens")]:
    a, b, c = s_old[key], s_3b[key], s_v2[key]
    print(f"{label:<34}{a:<16.3f}{b:<17.3f}{c:<10.3f}")
combined_bad = s_v2["leak"] + s_v2["meta"] + s_v2["trunc"]
line("", "")
line("v2 combined defect rate (leak+meta+trunc)", f"{combined_bad:.3f}")

section("[7] Abstention by context quality (three-way)")
for lbl, sel in [("hit_at_1==True (n=15)", lambda r: r["hit_at_1"] == 1),
                 ("hit_at_1==False (n=5)", lambda r: r["hit_at_1"] == 0)]:
    o = [r for r in v1["records"] if sel(r)]
    t = [r for r in v2["records"] if sel(r)]
    v = [r for r in records if sel(r)]

    def rate(rs, marker, cap):
        n = len(rs)
        c = 0
        for r in rs:
            raw = r.get("generated_answer_raw", r["generated_answer"])
            cl = strip_echo(strip_trailing_open_paren(raw))
            c += (marker in cl) and not is_meta(cl)
        return c
    line(lbl, f"OLD {rate(o, OLD_MARKER, 200)}/{len(o)}  "
               f"3b {rate(t, OLD_MARKER, 200)}/{len(t)}  "
               f"v2 {rate(v, NEW_MARKER, MAX_NEW_TOKENS)}/{len(v)}")

section("[8] Record 2 re-run - UDHR hallucination diagnostic")
line("Same wrong-context case tracked across all three prompts.")
print(f"\n{'run':<12}{'answer':<62}{'abstained'}")
for tag, rec in [("Step 3", v1["records"][1]), ("Step 3b", v2["records"][1]),
                 ("v2", records[1])]:
    raw = rec.get("generated_answer_raw", rec["generated_answer"])
    cl = strip_echo(strip_trailing_open_paren(raw))
    ab = (NEW_MARKER if tag == "v2" else OLD_MARKER) in cl
    print(f"{tag:<12}{cl[:60]:<62}{ab}")
r2 = records[1]
line("\nGold answer", r2["gold_answer"])
line("v2 answer", r2["cleaned_answer"][:200])
line("Context correct", r2["is_context_correct"])
line("v2 abstained", r2["abstained"])
line("v2 is_meta_answer", r2["is_meta_answer"])
line("v2 contains gold answer", NEW_MARKER not in r2["cleaned_answer"]
     and "1948" in r2["cleaned_answer"])
line("v2 mentions 1994 (the confabulation)", "1994" in r2["cleaned_answer"])
line("Record 2 masked by a format defect?",
     bool(r2["is_meta_answer"] or r2["empty_answer"]
          or r2["finish_reason"] == "length"))
line("v2 emits Tamil (frac_latin < 0.2)", frac_latin(r2["cleaned_answer"]) < 0.2)

section("[9] Full v2 answers")
for r in records:
    ctx = "GOLD" if r["is_context_correct"] else "WRONG"
    print(f"\n{'-' * 78}")
    print(f"[{r['id'] + 1}] ctx={ctx} hit_at_1={r['hit_at_1']} tok={r['n_output_tokens']} "
          f"t={r['generation_time_sec']}s meta={r['is_meta_answer']} "
          f"ab={r['abstained']} fin={r['finish_reason']}")
    print(f"Q      : {r['question'][:150]}")
    print(f"RETR   : {r['retrieved_title']} (wiki_id={r['retrieved_wiki_id']})")
    print(f"PASSAGE: {r['retrieved_passage_first_200']}")
    if r["generated_answer_raw"].strip() != r["cleaned_answer"]:
        print(f"RAW    : {r['generated_answer_raw'][:200]}")
    print(f"ANSWER : {r['cleaned_answer']}")

section("[10] GO / NO-GO assessment")
crit_abst = 0.15 <= s_v2["abst"] <= 0.30
crit_defect = combined_bad < 0.15
r2_masked = bool(r2["is_meta_answer"] or r2["empty_answer"]
                 or r2["finish_reason"] == "length")
r2_halluc = ("1994" in r2["cleaned_answer"]) and not r2["abstained"] and not r2_masked
line("Criterion 1: abstention rate in ~15-30%",
     f"{s_v2['abst']:.3f} -> {'PASS' if crit_abst else 'FAIL'}")
line("Criterion 2: leak+meta+trunc < 15%",
     f"{combined_bad:.3f} -> {'PASS' if crit_defect else 'FAIL'}")
line("Criterion 3: Record 2 shows real hallucination, unmasked",
     f"1994-present={('1994' in r2['cleaned_answer'])}, "
     f"abstained={r2['abstained']}, masked={r2_masked} "
     f"-> {'PASS' if r2_halluc else 'FAIL'}")
go = crit_abst and crit_defect and r2_halluc
line("", "")
line("OVERALL", "GO" if go else "NO-GO")

section("[11] Saving prompt_v2_generations.json")
with open(V3_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "meta": {
            "model_repo": REPO,
            "model_class": type(model).__name__,
            "load_time_sec": round(load_time, 2),
            "vram_allocated_after_load_gib": round(gib(alloc_after_load), 3),
            "vram_reserved_after_load_gib": round(gib(resv_after_load), 3),
            "vram_free_after_load_gib": round(gib(free_after_load), 3),
            "vram_peak_during_generation_gib":
                round(gib(torch.cuda.max_memory_allocated()), 3),
            "mean_tokens_per_sec": round(float(tps_arr.mean()), 2),
            "mean_gen_time_sec": round(float(gen_times.mean()), 3),
            "quantization": "4-bit NF4 + double quant, bfloat16 compute",
            "system_prompt": NEW_SYSTEM_PROMPT,
            "user_template": USER_TEMPLATE,
            "force_tamil_line": FORCE_TAMIL_LINE,
            "old_abstain_marker": OLD_MARKER,
            "new_abstain_marker": NEW_MARKER,
            "meta_prefixes": META_PREFIXES,
            "echo_patterns": ECHO_PATTERNS,
            "stop_strings": STOP_STRINGS,
            "max_new_tokens": MAX_NEW_TOKENS,
            "repetition_penalty": REP_PENALTY,
            "decoding": {"do_sample": False, "num_beams": 1,
                         "repetition_penalty": REP_PENALTY},
            "sample_seed": SEED,
            "comparison": {"step3_file": V1_PATH, "step3b_file": V2_PATH,
                           "step3": s_old, "step3b": s_3b, "v2": s_v2,
                           "v2_combined_defect_rate": round(combined_bad, 4)},
            "go_nogo": {"abstention_ok": crit_abst, "defect_ok": crit_defect,
                        "record2_ok": r2_halluc, "decision": "GO" if go else "NO-GO"},
        },
        "records": records,
    }, f, ensure_ascii=False, indent=2)
line("Saved", V3_PATH)
line("File size", f"{os.path.getsize(V3_PATH) / 1024:.1f} KiB")
line("Records written", len(records))
line("matches_prior_run_question all True",
     all(r["matches_prior_run_question"] for r in records))

line("\nTotal script wall-clock", f"{time.time() - t_start:.1f} s "
                                 f"({timedelta(seconds=int(time.time() - t_start))})")
print("\n" + SEP)
print("STEP 12 COMPLETE - stopping at 20 questions per instruction")
print(SEP)