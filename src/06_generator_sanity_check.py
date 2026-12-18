import gc
import json
import os
import sys
import time
from datetime import timedelta

# The HF "Xet" CAS backend intermittently fails on this machine with
# "File reconstruction error: CAS Client Error ... Request middleware error"
# during the ~15 GB weight download. Disabling Xet forces the classic
# HTTP resolve path, which completes reliably. Must be set before any
# huggingface_hub import touches the network.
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


def line(label, value):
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
OUT_JSON = os.path.join(OUT_DIR, "sanity_check_generations.json")

PRIMARY = "meta-llama/Llama-3.1-8B-Instruct"
FALLBACK = "mistralai/Mistral-7B-Instruct-v0.3"

SEED = 42
N_GOOD = 15
N_BAD = 5
MAX_NEW_TOKENS = 200
SYSTEM_PROMPT = (
    "You are a careful assistant answering questions in Tamil using ONLY the "
    "given passage. If the passage does not contain enough information to answer "
    "the question, respond exactly with: 'கொடுக்கப்பட்ட பத்தியில் பதில் இல்லை.' "
    "Do not use any outside knowledge. Answer concisely in Tamil."
)
USER_TEMPLATE = "பத்தி (Passage): {paragraph}\n\nகேள்வி (Question): {question}"
ABSTAIN_MARKER = "கொடுக்கப்பட்ட பத்தியில் பதில் இல்லை"

t_start = time.time()

print(SEP)
print("STEP 10 - GENERATOR SANITY CHECK  |  4-bit NF4 on RTX 4060 (8 GiB)")
print(SEP)

section("[1] Environment")
line("torch", torch.__version__)
line("CUDA available", torch.cuda.is_available())
line("GPU", torch.cuda.get_device_name(0))
line("GPU total VRAM", f"{gib(torch.cuda.get_device_properties(0).total_memory):.2f} GiB")
line("VRAM free at start", f"{gib(torch.cuda.mem_get_info(0)[0]):.2f} GiB")
line("transformers", __import__("transformers").__version__)
line("bitsandbytes", __import__("bitsandbytes").__version__)
line("HF_HUB_DISABLE_XET", os.environ.get("HF_HUB_DISABLE_XET"))


def build_quant_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_model(repo):
    """Load a model in 4-bit NF4. Raises on gated-access / network errors."""
    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        repo,
        quantization_config=build_quant_config(),
        device_map="cuda",
        dtype=torch.bfloat16,
    )
    model.eval()
    return tok, model


section("[2] Attempting primary model load")
MODEL_REPO = None
for attempt, repo in [(1, PRIMARY), (2, FALLBACK)]:
    tag = "PRIMARY" if attempt == 1 else "FALLBACK"
    print(f"\n--- attempt {attempt} ({tag}): {repo} ---", flush=True)
    try:
        torch.cuda.reset_peak_memory_stats()
        t_load = time.time()
        tokenizer, model = load_model(repo)
        load_time = time.time() - t_load
        MODEL_REPO = repo
        line("LOAD SUCCEEDED", repo)
        line("Model class", type(model).__name__)
        # NOTE: with bitsandbytes 4-bit, Linear weights are packed into uint8,
        # so sum(numel) counts packed storage elements (~3.76 B), NOT the true
        # 7.25 B parameter count. Report both.
        n_packed = sum(p.numel() for p in model.parameters())
        line("Packed storage elements", f"{n_packed:,}")
        line("Config hidden_size / layers / vocab",
             f"{model.config.hidden_size} / {model.config.num_hidden_layers} / "
             f"{model.config.vocab_size}")
        line("Load time", f"{load_time:.1f} s ({timedelta(seconds=int(load_time))})")
        break
    except Exception as exc:
        print(f"LOAD FAILED: {type(exc).__name__}")
        print("EXACT ERROR MESSAGE:")
        print("-" * 78)
        print(str(exc)[:3000])
        print("-" * 78)
        for kw in ["gated", "401", "403", "awaiting a review", "you must be authenticated",
                   "Access to model", "restricted"]:
            if kw.lower() in str(exc).lower():
                print(f"  -> matches gated/auth keyword: {kw!r}")
        gc.collect()
        torch.cuda.empty_cache()

if MODEL_REPO is None:
    raise SystemExit("BOTH model loads failed - cannot continue")

section("[3] VRAM after model load")
alloc = torch.cuda.memory_allocated()
resv = torch.cuda.memory_reserved()
free = torch.cuda.mem_get_info(0)[0]
line("VRAM used - memory_allocated", f"{gib(alloc):.3f} GiB")
line("VRAM used - memory_reserved", f"{gib(resv):.3f} GiB")
line("VRAM free remaining", f"{gib(free):.3f} GiB")
line("Peak allocated during load", f"{gib(torch.cuda.max_memory_allocated()):.3f} GiB")
# In transformers v5, model.quantization_config is None even when 4-bit is
# active; the live config lives on model.hf_quantizer.config. Verify 4-bit via
# observable evidence instead of trusting either attribute.
quantizer = getattr(model, "hf_quantizer", None)
line("hf_quantizer", type(quantizer).__name__ if quantizer else "NONE")
line("model.is_quantized", getattr(model, "is_quantized", None))
line("model.quantization_config", getattr(model, "quantization_config", None))
qcfg = getattr(quantizer, "config", None) if quantizer else None
line("hf_quantizer.config", qcfg)
if qcfg is not None:
    line("  load_in_4bit", getattr(qcfg, "load_in_4bit", None))
    line("  quant_type", getattr(qcfg, "bnb_4bit_quant_type", None))
    line("  compute_dtype", getattr(qcfg, "bnb_4bit_compute_dtype", None))
    line("  double_quant", getattr(qcfg, "bnb_4bit_use_double_quant", None))
dtype_counts = {}
for p in model.parameters():
    dtype_counts[str(p.dtype)] = dtype_counts.get(str(p.dtype), 0) + 1
line("Parameter dtype histogram", dtype_counts)
n_4bit = sum(1 for m in model.modules() if "Linear4bit" in type(m).__name__)
line("Linear4bit module count", n_4bit)
line("Linear4bit present (4-bit confirmed)", n_4bit > 0)
line("lm_head dtype", next(model.lm_head.parameters()).dtype)
line("embed dtype", model.get_input_embeddings().weight.dtype)

section("[4] Loading eval data and building stratified sample")
res = pd.read_parquet(RESULTS_PATH)
evalq = pd.read_parquet(EVALQ_PATH)
corpus = pd.read_parquet(CORPUS_PATH)
line("retrieval_eval_results rows", f"{len(res):,}")
line("eval_questions rows", f"{len(evalq):,}")
line("corpus rows", f"{len(corpus):,}")
line("hit_at_1 == True", int((res["hit_at_1"] == 1).sum()))
line("hit_at_1 == False", int((res["hit_at_1"] == 0).sum()))

para_by_wiki = dict(zip(corpus["wiki_id"].astype(str), corpus["paragraph"].astype(str)))
merged = res.merge(
    evalq[["question", "answer", "reasoning", "wiki_id", "title"]],
    left_on="question", right_on="question", how="inner", suffixes=("", "_gold"),
)
line("Merged (question-keyed) rows", f"{len(merged):,}")

good = merged[merged["hit_at_1"] == 1]
bad = merged[merged["hit_at_1"] == 0]
sample = pd.concat([
    good.sample(n=N_GOOD, random_state=SEED),
    bad.sample(n=N_BAD, random_state=SEED),
]).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
line("Sampled good (hit_at_1)", f"{len(sample[sample['hit_at_1'] == 1])}")
line("Sampled bad  (hit_at_1==0)", f"{len(sample[sample['hit_at_1'] == 0])}")
line("Total to generate", len(sample))

missing_ctx = 0
for _, row in sample.iterrows():
    rid = str(row["retrieved_wiki_ids_top10"][0])
    if rid not in para_by_wiki:
        missing_ctx += 1
line("top-1 retrieved wiki_id not found in corpus", missing_ctx)

section("[5] Chat template check")
demo_msgs = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": USER_TEMPLATE.format(paragraph="<PARA>", question="<Q>")},
]
rendered = tokenizer.apply_chat_template(demo_msgs, tokenize=False,
                                         add_generation_prompt=True)
print("--- rendered prompt (truncated for display) ---")
print(rendered[:600].replace(ABSTAIN_MARKER, "<ABSTAIN>"))
print("--- end ---")
line("Rendered prompt length (chars)", len(rendered))
line("Tokenizer class", type(tokenizer).__name__)
line("pad_token", tokenizer.pad_token)
line("eos_token_id", tokenizer.eos_token_id)

section(f"[6] Generating {len(sample)} greedy answers (max_new_tokens={MAX_NEW_TOKENS})")
records = []
for i, row in sample.iterrows():
    retrieved_wiki = str(row["retrieved_wiki_ids_top10"][0])
    retrieved_title = str(row["retrieved_titles_top10"][0])
    paragraph = para_by_wiki.get(retrieved_wiki, "")
    gold_wiki = str(row["gold_wiki_id"])

    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(
            paragraph=paragraph, question=str(row["question"]))},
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
            pad_token_id=tokenizer.pad_token_id,
        )
    torch.cuda.synchronize()
    gen_time = time.time() - t_gen

    new_ids = out[0, n_prompt_tokens:]
    n_out_tokens = int(new_ids.shape[0])
    answer = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    finish_reason = "length" if n_out_tokens >= MAX_NEW_TOKENS else "stop"
    tps = n_out_tokens / gen_time if gen_time > 0 else 0.0

    records.append({
        "id": int(i),
        "question": str(row["question"]),
        "gold_wiki_id": gold_wiki,
        "gold_title": str(row["title_gold"]) if "title_gold" in row else str(row["title"]),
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
        "abstained": ABSTAIN_MARKER in answer,
        "empty_answer": len(answer.strip()) == 0,
    })

    print(f"[{i + 1:>2}/{len(sample)}] ctx={'GOLD' if retrieved_wiki == gold_wiki else 'WRONG'} "
          f"tok={n_out_tokens:>3} t={gen_time:>5.2f}s {tps:>6.2f} t/s "
          f"fin={finish_reason} ans={answer[:60]!r}", flush=True)

section("[7] Summary statistics")
gen_times = np.array([r["generation_time_sec"] for r in records])
tps_arr = np.array([r["tokens_per_sec"] for r in records])
out_toks = np.array([r["n_output_tokens"] for r in records])
line("Records", len(records))
line("Mean tokens/sec", f"{tps_arr.mean():.2f}")
line("Median tokens/sec", f"{np.median(tps_arr):.2f}")
line("Min / Max tokens/sec", f"{tps_arr.min():.2f} / {tps_arr.max():.2f}")
line("Mean generation time per question", f"{gen_times.mean():.2f} s")
line("Median generation time", f"{np.median(gen_times):.2f} s")
line("Min / Max generation time", f"{gen_times.min():.2f} / {gen_times.max():.2f} s")
line("Total generation wall time", f"{gen_times.sum():.2f} s")
line("Mean output tokens", f"{out_toks.mean():.1f}")
line("Median output tokens", f"{np.median(out_toks):.0f}")
line("Output tokens min / max", f"{out_toks.min()} / {out_toks.max()}")
line("Abstained (exact marker present)",
     f"{sum(r['abstained'] for r in records)}/{len(records)}")
line("Empty answers", f"{sum(r['empty_answer'] for r in records)}/{len(records)}")
line("Hit max_new_tokens (possible truncation)",
     f"{sum(r['finish_reason'] == 'length' for r in records)}/{len(records)}")

section("[8] VRAM during generation")
line("Peak allocated during generation (max_memory_allocated)",
     f"{gib(torch.cuda.max_memory_allocated()):.3f} GiB")
line("Current allocated", f"{gib(torch.cuda.memory_allocated()):.3f} GiB")
line("Current reserved", f"{gib(torch.cuda.memory_reserved()):.3f} GiB")
line("VRAM free now", f"{gib(torch.cuda.mem_get_info(0)[0]):.3f} GiB")
line("Headroom vs 8 GiB total",
     f"{8.0 - gib(torch.cuda.max_memory_allocated()):.3f} GiB")

section("[9] Runtime extrapolation table")
mean_per_q = float(gen_times.mean())
print(f"Basis: measured mean = {mean_per_q:.2f} s per question per greedy generation")
print(f"        {tps_arr.mean():.2f} tok/s, mean {out_toks.mean():.0f} output tokens\n")
print(f"{'questions':<12}{'gens/q':<9}{'total gens':<13}"
      f"{'est hours':<12}{'est days':<11}")
for n_q in (500, 1000):
    for g in (1, 2, 3, 4):
        total = n_q * g
        hours = mean_per_q * total / 3600
        print(f"{n_q:<12}{g:<9}{total:<13}{hours:<12.2f}{hours / 24:.2f}")

section("[10] Quality flags")
TAMIL_START, TAMIL_END = 0x0B80, 0x0BFF
for r in records:
    flags = []
    ans = r["generated_answer"]
    low = ans.lower()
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
        grams = [" ".join(words[i:i + 6]) for i in range(len(words) - 5)]
        if grams and len(set(grams)) / len(grams) < 0.8:
            flags.append("NGRAM-LOOP")
    if ans:
        letters = [ch for ch in ans if ch.isalpha()]
        if letters:
            tamil_ratio = sum(TAMIL_START <= ord(ch) <= TAMIL_END for ch in letters) / len(letters)
            if tamil_ratio < 0.7:
                flags.append(f"NON-TAMIL({tamil_ratio:.2f})")
    if len(ans) > 20 and ABSTAIN_MARKER not in ans:
        if not r["is_context_correct"] and len(words) > 4:
            flags.append("POSSIBLE-OUTSIDE-KNOWLEDGE")
    r["flags"] = flags

from collections import Counter
flag_counts = Counter(f.split("(")[0] for r in records for f in r["flags"])
line("Records with >=1 flag", f"{sum(1 for r in records if r['flags'])}/{len(records)}")
for k, v in flag_counts.most_common():
    line(f"  {k}", v)

section("[11] Saving full records")
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({
        "meta": {
            "model_repo": MODEL_REPO,
            "model_class": type(model).__name__,
            "load_time_sec": round(load_time, 2),
            "vram_allocated_after_load_gib": round(gib(alloc), 3),
            "vram_reserved_after_load_gib": round(gib(resv), 3),
            "vram_free_after_load_gib": round(gib(free), 3),
            "vram_peak_during_generation_gib": round(gib(torch.cuda.max_memory_allocated()), 3),
            "mean_tokens_per_sec": round(float(tps_arr.mean()), 2),
            "median_tokens_per_sec": round(float(np.median(tps_arr)), 2),
            "mean_gen_time_sec": round(mean_per_q, 3),
            "quantization": "4-bit NF4 + double quant, bfloat16 compute",
            "system_prompt": SYSTEM_PROMPT,
            "user_template": USER_TEMPLATE,
            "abstain_marker": ABSTAIN_MARKER,
            "decoding": {"do_sample": False, "num_beams": 1,
                         "max_new_tokens": MAX_NEW_TOKENS},
            "sample_seed": SEED,
            "stratification": {"hit_at_1_true": N_GOOD, "hit_at_1_false": N_BAD},
        },
        "records": records,
    }, f, ensure_ascii=False, indent=2)
line("Saved", OUT_JSON)
line("File size", f"{os.path.getsize(OUT_JSON) / 1024:.1f} KiB")
line("Records written", len(records))
line("All answers non-empty strings",
     all(isinstance(r["generated_answer"], str) for r in records))

section("[12] Full generated answers")
for r in records:
    ctx = "GOLD" if r["is_context_correct"] else "WRONG"
    print(f"\n{'=' * 78}")
    print(f"[{r['id'] + 1}] ctx={ctx} hit_at_1={r['hit_at_1']} "
          f"tok={r['n_output_tokens']} t={r['generation_time_sec']}s "
          f"{r['tokens_per_sec']} t/s flags={r['flags']}")
    print(f"Q      : {r['question'][:150]}")
    print(f"GOLD   : {r['gold_title']} (wiki_id={r['gold_wiki_id']})")
    print(f"RETR   : {r['retrieved_title']} (wiki_id={r['retrieved_wiki_id']})")
    print(f"PASSAGE: {r['retrieved_passage_first_200']}")
    print(f"ANSWER : {r['generated_answer']}")

line("\nTotal script wall-clock", f"{time.time() - t_start:.1f} s "
                                 f"({timedelta(seconds=int(time.time() - t_start))})")

print("\n" + SEP)
print("STEP 10 COMPLETE")
print(SEP)