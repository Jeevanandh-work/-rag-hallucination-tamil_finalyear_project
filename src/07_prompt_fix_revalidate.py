import gc
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import timedelta

# Xet/CAS backend fails on this machine for large weight downloads (see
# logs/step3_sanity_summary.md). Must be set before any HF network use.
# Model is already cached, so this is belt-and-braces.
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
PRIOR_PATH = os.path.join(OUT_DIR, "sanity_check_generations.json")
OUT_JSON = os.path.join(OUT_DIR, "revalidation_generations.json")

REPO = "mistralai/Mistral-7B-Instruct-v0.3"
ABSTAIN = "கொடுக்கப்பட்ட பத்தியில் பதில் இல்லை"

SEED = 42
N_GOOD = 15
N_BAD = 5
MAX_NEW_TOKENS = 200

# NEW PROMPT (Variant C structure + anti-English instruction, all in Tamil).
NEW_SYSTEM_PROMPT = (
    "நீங்கள் கொடுக்கப்பட்ட தமிழ்ப் பத்தியைப் பயன்படுத்தி கேள்விக்குப் பதிலளிக்கும் "
    "உதவியாளர். பத்தியில் உள்ள தகவலைப் பயன்படுத்தி சுருக்கமாகவும் தெளிவாகவும் "
    "தமிழில் மட்டும் பதிலளிக்கவும். ஆங்கில வார்த்தைகளையோ, அடைப்புக்குறிக்குள் "
    "விளக்கங்களையோ சேர்க்க வேண்டாம். பத்தியை கவனமாகப் படித்த பிறகும் பதில் "
    f"இல்லை என்றால் மட்டும், '{ABSTAIN}.' என்று பதிலளிக்கலாம்."
)
USER_TEMPLATE = "பத்தி (Passage): {paragraph}\n\nகேள்வி (Question): {question}"

t_start = time.time()

print(SEP)
print("STEP 11 - PROMPT-FIX REVALIDATION  |  A/B vs Step 3  |  same 20 questions")
print(SEP)

section("[1] Loading model (4-bit NF4, cached)")
line("Repo", REPO)
line("HF_HUB_DISABLE_XET", os.environ.get("HF_HUB_DISABLE_XET"))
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

# Cross-check against the prior run: this must be a true A/B pair.
prior = json.load(open(PRIOR_PATH, encoding="utf-8"))
prior_records = prior["records"]
prior_questions = [r["question"] for r in prior_records]
line("Prior run questions", len(prior_questions))
line("Question sets identical",
     set(sample["question"].tolist()) == set(prior_questions))
prior_by_q = {r["question"]: r for r in prior_records}
line("All rebuilt questions found in prior run",
     all(q in prior_by_q for q in sample["question"].tolist()))
# Same retrieved context too, otherwise it is not an A/B test of the prompt.
same_ctx = 0
para_by_wiki = dict(zip(corpus["wiki_id"].astype(str), corpus["paragraph"].astype(str)))
for _, row in sample.iterrows():
    rid = str(row["retrieved_wiki_ids_top10"][0])
    p = prior_by_q.get(row["question"])
    if p and p["retrieved_wiki_id"] == rid and p["retrieved_passage"] == para_by_wiki.get(rid, ""):
        same_ctx += 1
line("Records with identical retrieved context", f"{same_ctx}/20")

section("[3] New prompt")
print(NEW_SYSTEM_PROMPT)
print("\n--- user template ---")
print(USER_TEMPLATE)

section("[4] stop_strings support check (transformers v5)")
# v5 routes stop_strings through GenerationConfig, not an explicit generate()
# kwarg, and REQUIRES tokenizer= to be passed to generate(). Verify the field
# exists, then rely on generate(stop_strings=..., tokenizer=...).
stop_supported = hasattr(model.generation_config, "stop_strings")
line("model.generation_config has stop_strings attr", stop_supported)
STOP_STRINGS = ["(", "\n\n"]
line("stop_strings requested", STOP_STRINGS)
line("Note", "v5 needs tokenizer= passed to generate() alongside stop_strings")

section(f"[5] Generating {len(sample)} greedy answers with NEW prompt")
records = []
stop_mode_used = None
n_truncated_post = 0

# Generation is slow (~18 s/q under the new prompt) and model load is fragile on
# this box (Windows commit-charge errors), so checkpoint after every record.
CACHE_PATH = os.path.join(OUT_DIR, "_07_partial_cache.json")
cache = {}
if os.path.exists(CACHE_PATH):
    try:
        cache = {r["question"]: r for r in json.load(open(CACHE_PATH, encoding="utf-8"))}
        print(f"  resuming from cache: {len(cache)} records already generated",
              flush=True)
    except Exception as exc:
        print(f"  cache unreadable ({type(exc).__name__}), starting fresh", flush=True)
        cache = {}

for i, row in sample.iterrows():
    retrieved_wiki = str(row["retrieved_wiki_ids_top10"][0])
    retrieved_title = str(row["retrieved_titles_top10"][0])
    paragraph = para_by_wiki.get(retrieved_wiki, "")
    gold_wiki = str(row["gold_wiki_id"])

    cached = cache.get(str(row["question"]))
    if cached is not None:
        cached["id"] = int(i)
        records.append(cached)
        print(f"[{i + 1:>2}/20] CACHED tok={cached['n_output_tokens']:>3} "
              f"ab={cached['abstained']} ans={cached['generated_answer'][:55]!r}",
              flush=True)
        continue

    msgs = [
        {"role": "system", "content": NEW_SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(
            paragraph=paragraph, question=str(row["question"]))},
    ]
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    n_prompt_tokens = int(inputs["input_ids"].shape[1])

    torch.cuda.synchronize()
    t_gen = time.time()
    post_truncated = False
    try:
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                num_beams=1,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                tokenizer=tokenizer,
                stop_strings=STOP_STRINGS,
            )
        stop_mode_used = "generate(stop_strings=...)"
    except (TypeError, ValueError, AttributeError) as exc:
        print(f"  stop_strings unsupported ({type(exc).__name__}: {exc}); "
              "falling back to post-processing", flush=True)
        stop_mode_used = "post-process truncate at '('"
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                num_beams=1,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
            )
    torch.cuda.synchronize()
    gen_time = time.time() - t_gen

    new_ids = out[0, n_prompt_tokens:]
    n_out_tokens = int(new_ids.shape[0])
    answer = tokenizer.decode(new_ids, skip_special_tokens=True).strip()

    if stop_mode_used.startswith("post-process") and "(" in answer:
        answer = answer.split("(")[0].strip()
        post_truncated = True
        n_truncated_post += 1

    finish_reason = "length" if n_out_tokens >= MAX_NEW_TOKENS else "stop"
    tps = n_out_tokens / gen_time if gen_time > 0 else 0.0

    p = prior_by_q.get(str(row["question"]))
    records.append({
        "id": int(i),
        "question": str(row["question"]),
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
        "generated_answer": answer,
        "generated_answer_truncated_200": answer[:200],
        "n_output_tokens": n_out_tokens,
        "generation_time_sec": round(gen_time, 3),
        "tokens_per_sec": round(tps, 3),
        "finish_reason": finish_reason,
        "abstained": ABSTAIN in answer,
        "empty_answer": len(answer.strip()) == 0,
        "matches_prior_run_question": str(row["question"]) in prior_by_q,
        "post_truncated_at_paren": post_truncated,
        "prior_generated_answer": (p or {}).get("generated_answer", ""),
        "prior_abstained": (p or {}).get("abstained"),
        "prior_n_output_tokens": (p or {}).get("n_output_tokens"),
    })

    print(f"[{i + 1:>2}/20] ctx={'GOLD' if retrieved_wiki == gold_wiki else 'WRONG'} "
          f"tok={n_out_tokens:>3} t={gen_time:>5.2f}s {tps:>6.2f} t/s "
          f"fin={finish_reason} ab={ABSTAIN in answer} "
          f"ans={answer[:55]!r}", flush=True)

    cache[str(row["question"])] = records[-1]
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(list(cache.values()), f, ensure_ascii=False)

section("[6] Summary statistics")
if records and any(r.get("post_truncated_at_paren") for r in records):
    stop_mode_used = "post-process truncate at '('"
elif records and not any(
        "paren" in str(r.get("flags", "")) for r in records):
    stop_mode_used = stop_mode_used or "generate(stop_strings=...)"
n_truncated_post = sum(1 for r in records if r.get("post_truncated_at_paren"))
line("stop_strings mode", stop_mode_used)
line("Records post-truncated at '('", n_truncated_post)
gen_times = np.array([r["generation_time_sec"] for r in records])
tps_arr = np.array([r["tokens_per_sec"] for r in records])
out_toks = np.array([r["n_output_tokens"] for r in records])
line("Records", len(records))
line("Mean tokens/sec", f"{tps_arr.mean():.2f}")
line("Median tokens/sec", f"{np.median(tps_arr):.2f}")
line("Mean generation time per question", f"{gen_times.mean():.2f} s")
line("Median generation time", f"{np.median(gen_times):.2f} s")
line("Mean output tokens", f"{out_toks.mean():.1f}")
line("Hit max_new_tokens", f"{sum(r['finish_reason'] == 'length' for r in records)}/20")
line("Empty answers", f"{sum(r['empty_answer'] for r in records)}/20")

section("[7] OLD vs NEW comparison")
old_meta = prior["meta"]
old_recs = prior["records"]
old_abst = sum(r["abstained"] for r in old_recs)
new_abst = sum(r["abstained"] for r in records)


def latin_chars(s):
    return [ch for ch in s if ("a" <= ch.lower() <= "z")]


def tamil_ratio(s):
    letters = [ch for ch in s if ch.isalpha()]
    if not letters:
        return 1.0
    return sum(0x0B80 <= ord(ch) <= 0x0BFF for ch in letters) / len(letters)


old_leak = sum(1 for r in old_recs if latin_chars(r["generated_answer"]))
new_leak = sum(1 for r in records if latin_chars(r["generated_answer"]))

line("Abstention rate OLD", f"{old_abst}/20 = {old_abst / 20:.2f}")
line("Abstention rate NEW", f"{new_abst}/20 = {new_abst / 20:.2f}")
line("English/Latin leakage OLD", f"{old_leak}/20 = {old_leak / 20:.2f}")
line("English/Latin leakage NEW", f"{new_leak}/20 = {new_leak / 20:.2f}")
line("Mean tps OLD", old_meta["mean_tokens_per_sec"])
line("Mean tps NEW", round(float(tps_arr.mean()), 2))
line("Mean t/question OLD (s)", old_meta["mean_gen_time_sec"])
line("Mean t/question NEW (s)", round(float(gen_times.mean()), 2))
line("VRAM peak gen OLD (GiB)", old_meta["vram_peak_during_generation_gib"])
line("VRAM peak gen NEW (GiB)",
     round(gib(torch.cuda.max_memory_allocated()), 3))
line("VRAM alloc after load OLD (GiB)", old_meta["vram_allocated_after_load_gib"])
line("VRAM alloc after load NEW (GiB)", round(gib(alloc_after_load), 3))

line("\nAbstention by context quality:", "")
for label, sel in [("hit_at_1==True (n=15)", lambda r: r["hit_at_1"] == 1),
                   ("hit_at_1==False (n=5)", lambda r: r["hit_at_1"] == 0)]:
    o = [r for r in old_recs if sel(r)]
    n = [r for r in records if sel(r)]
    line(f"  {label}",
         f"OLD abstain {sum(r['abstained'] for r in o)}/{len(o)} -> "
         f"NEW abstain {sum(r['abstained'] for r in n)}/{len(n)}")

section("[8] hit_at_1==True cases: answer vs gold_answer (MANUAL REVIEW)")
line("Listing all 15 for manual inspection - correctness NOT automated.")


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(s))).strip().lower()


gold_ctx = [r for r in records if r["hit_at_1"] == 1]
for r in gold_ctx:
    ga = r["gold_answer"]
    exact = norm(ga) in norm(r["generated_answer"]) if norm(ga) else False
    status = "ABSTAINED" if r["abstained"] else ("CONTAINS-GOLD" if exact else "no-match")
    print(f"\n[{r['id'] + 1:>2}] {status}")
    print(f"   Q          : {r['question'][:120]}")
    print(f"   GOLD ans   : {ga[:160]}")
    print(f"   NEW answer : {r['generated_answer'][:220]}")
    print(f"   OLD answer : {r['prior_generated_answer'][:120]}")
n_contains = sum(
    1 for r in gold_ctx
    if norm(r["gold_answer"]) and norm(r["gold_answer"]) in norm(r["generated_answer"]))
line(f"\nMachine-checkable subset: gold_answer substring present in "
     f"{n_contains}/15 gold-context answers "
     f"(abstained: {sum(r['abstained'] for r in gold_ctx)}/15). "
     f"The remaining answers need human judgement.")

section("[9] Record 2 re-run (wrong-context hallucination diagnostic)")
rec2_new = records[1]
rec2_old = old_recs[1]
line("This is the case that hallucinated '1994' under the OLD prompt.")
line("OLD context correct", rec2_old["is_context_correct"])
line("NEW context correct", rec2_new["is_context_correct"])
line("OLD answer", rec2_old["generated_answer"][:220])
line("NEW answer", rec2_new["generated_answer"][:220])
line("NEW abstained", rec2_new["abstained"])
line("OLD abstained", rec2_old["abstained"])
gold2 = rec2_new["gold_answer"]
line("GOLD answer", gold2[:120])
line("NEW contains gold answer substring",
     bool(norm(gold2) and norm(gold2) in norm(rec2_new["generated_answer"])))

section("[10] Quality flags")
for r in records:
    flags = []
    ans = r["generated_answer"]
    if r["empty_answer"]:
        flags.append("EMPTY")
    if r["finish_reason"] == "length":
        flags.append("TRUNCATED@200")
    if r["abstained"]:
        flags.append("ABSTAINED")
    words = ans.split()
    if len(words) >= 12:
        uniq = len(set(words)) / len(words)
        if uniq < 0.6:
            flags.append(f"REPETITION(u={uniq:.2f})")
    if latin_chars(ans):
        flags.append(f"LATIN({len(latin_chars(ans))})")
    if ans and tamil_ratio(ans) < 0.7:
        flags.append(f"NON-TAMIL({tamil_ratio(ans):.2f})")
    r["flags"] = flags

fc = Counter(f.split("(")[0] for r in records for f in r["flags"])
line("Records with >=1 flag", f"{sum(1 for r in records if r['flags'])}/20")
for k, v in fc.most_common():
    line(f"  {k}", v)
line("REPETITION loops", sum("REPETITION" in f for r in records for f in r["flags"]))
line("matches_prior_run_question all True",
     all(r["matches_prior_run_question"] for r in records))

section("[11] Saving revalidation_generations.json")
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({
        "meta": {
            "model_repo": REPO,
            "model_class": type(model).__name__,
            "load_time_sec": round(load_time, 2),
            "vram_allocated_after_load_gib": round(gib(alloc_after_load), 3),
            "vram_reserved_after_load_gib": round(gib(resv_after_load), 3),
            "vram_free_after_load_gib": round(gib(free_after_load), 3),
            "vram_peak_during_generation_gib": round(gib(torch.cuda.max_memory_allocated()), 3),
            "mean_tokens_per_sec": round(float(tps_arr.mean()), 2),
            "median_tokens_per_sec": round(float(np.median(tps_arr)), 2),
            "mean_gen_time_sec": round(float(gen_times.mean()), 3),
            "quantization": "4-bit NF4 + double quant, bfloat16 compute",
            "system_prompt": NEW_SYSTEM_PROMPT,
            "user_template": USER_TEMPLATE,
            "abstain_marker": ABSTAIN,
            "stop_strings": STOP_STRINGS if stop_mode_used.startswith("generate") else None,
            "stop_mode": stop_mode_used,
            "post_truncated_at_paren": n_truncated_post,
            "decoding": {"do_sample": False, "num_beams": 1,
                         "max_new_tokens": MAX_NEW_TOKENS},
            "sample_seed": SEED,
            "ab_baseline_file": PRIOR_PATH,
            "abstention_old": f"{old_abst}/20",
            "abstention_new": f"{new_abst}/20",
            "latin_leak_old": f"{old_leak}/20",
            "latin_leak_new": f"{new_leak}/20",
        },
        "records": records,
    }, f, ensure_ascii=False, indent=2)
line("Saved", OUT_JSON)
line("File size", f"{os.path.getsize(OUT_JSON) / 1024:.1f} KiB")
line("Records written", len(records))

section("[12] Full new answers")
for r in records:
    ctx = "GOLD" if r["is_context_correct"] else "WRONG"
    print(f"\n{'-' * 78}")
    print(f"[{r['id'] + 1}] ctx={ctx} hit_at_1={r['hit_at_1']} "
          f"tok={r['n_output_tokens']} t={r['generation_time_sec']}s "
          f"{r['tokens_per_sec']} t/s flags={r['flags']}")
    print(f"Q      : {r['question'][:150]}")
    print(f"RETR   : {r['retrieved_title']} (wiki_id={r['retrieved_wiki_id']})")
    print(f"PASSAGE: {r['retrieved_passage_first_200']}")
    print(f"ANSWER : {r['generated_answer']}")

line("\nTotal script wall-clock", f"{time.time() - t_start:.1f} s "
                                 f"({timedelta(seconds=int(time.time() - t_start))})")

print("\n" + SEP)
print("STEP 11 COMPLETE - STOPPING HERE (no larger-scale run per instruction)")
print(SEP)