import gc
import json
import os
import re
import sys
import time
from collections import Counter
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
    print(f"{label:<48} {value}")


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
V1_PATH = os.path.join(OUT_DIR, "sanity_check_generations.json")   # Step 3  OLD
V3_PATH = os.path.join(OUT_DIR, "prompt_v2_generations.json")     # Step 3c v2
V4_PATH = os.path.join(OUT_DIR, "tamil_llama_generations.json")   # this run
CACHE_PATH = os.path.join(OUT_DIR, "_09_partial_cache.json")

REPO = os.path.join(os.environ.get("HF_HOME", "D:/hf_cache"), "local_models",
                    "tamil-llama-7b-instruct-v0.2-safetensors")
# Local mirror of abhinand/tamil-llama-7b-instruct-v0.2 converted from
# pytorch_model-*.bin -> .safetensors. The original .bin crashed with
# 0xC0000005 on every CUDA load while fp16_cpu succeeded; safetensors is the
# format the working Mistral runs use. See logs/step3d_summary.md.
HUB_REPO = "abhinand/tamil-llama-7b-instruct-v0.2"
SEED = 42
N_GOOD, N_BAD = 15, 5

ABSTAIN_MARKER = "பதில் இல்லை"
MAX_NEW_TOKENS = 150
REP_PENALTY = 1.1
STOP_STRINGS = ["(", "\n\n"]

# Alpaca format exactly as the model card specifies.
ALPACA_SYSTEM = (
    "கொடுக்கப்பட்ட பத்தியைப் பயன்படுத்தி கேள்விக்கு துல்லியமாகவும் சுருக்கமாகவும் "
    "பதிலளிக்கவும். பதில் பத்தியில் இல்லை எனில், 'பதில் இல்லை.' என எழுதவும்."
)
ALPACA_INSTRUCTION = "பத்தி: {paragraph}\n\nகேள்வி: {question}"
ALPACA_TEMPLATE = ("{system_prompt}\n\n### Instruction:\n{instruction}\n\n"
                   "### Response:\n")

# Same prefix list as script 08.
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


# ----------------------------------------------------------------- classifiers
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
    """New check (4): answer is the question's key noun repeated, no new content.

    True when the answer contributes zero content words absent from the question,
    or is too short to carry information.
    """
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


def classify(answer, question, n_out_tokens, cap):
    """ONE shared classifier used for every run in the comparison."""
    meta = is_meta(answer)
    nonanswer = (adds_no_new_info(answer, question)
                 or restates_question(answer, question)
                 or answer.rstrip().endswith(":"))
    return dict(
        abstained=(ABSTAIN_MARKER in answer) and not meta and not nonanswer,
        used_marker=ABSTAIN_MARKER in answer,
        is_meta_answer=meta,
        is_non_answer=nonanswer,
        english_leak=frac_latin(answer) > 0.20,
        truncated=n_out_tokens >= cap,
    )


t_start = time.time()
print(SEP)
print("STEP 13 - tamil-llama-7b-instruct-v0.2  |  vs Step 3 (OLD) and Step 3c (v2)")
print(SEP)

# ------------------------------------------------------------- [1] access gate
section("[1] Explicit access / gating check (do NOT assume open)")
api = HfApi()
access = {"repo": HUB_REPO, "local_mirror": REPO, "metadata_ok": False,
          "gated": None, "private": None, "error": None, "sha": None,
          "converted_to_safetensors": True}
try:
    info = api.model_info(HUB_REPO)
    access["metadata_ok"] = True
    access["gated"] = bool(info.gated)
    access["private"] = bool(info.private)
    access["downloads"] = info.downloads
    access["lastModified"] = str(info.lastModified)
    access["sha"] = info.sha
    access["files"] = sorted(s.rfilename for s in info.siblings)
    line("HfApi.model_info", "OK")
    line("gated", access["gated"])
    line("private", access["private"])
    line("downloads", access["downloads"])
    line("weights format",
         "safetensors" if any("safetensors" in f for f in access["files"])
         else "pytorch_model-*.bin (torch.load, slower)")
except Exception as exc:
    access["error"] = f"{type(exc).__name__}: {exc}"
    line("HfApi.model_info", f"FAILED -> {type(exc).__name__}")
    print(f"  {exc}")

if access["gated"]:
    line("GATE DECISION", "BLOCKED - gated repo, needs HF_TOKEN + licence accept")
    line("Cannot proceed; this is a hard blocker, not a format problem.")
    with open(V4_PATH, "w", encoding="utf-8") as f:
        json.dump({"meta": {"access": access, "decision": "BLOCKED_GATED",
                            "records": []}, "records": []}, f,
                  ensure_ascii=False, indent=2)
    print("Wrote blocked marker to", V4_PATH)
    sys.exit(2)
line("GATE DECISION", "accessible without auth -> proceeding")
line("local mirror exists", os.path.isdir(REPO))
line("local mirror has safetensors",
     os.path.exists(os.path.join(REPO, "model.safetensors.index.json")))

# ------------------------------------------------------------- [2] chat template
section("[2] chat_template inspection")
tokenizer = AutoTokenizer.from_pretrained(REPO)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
ct = getattr(tokenizer, "chat_template", None)
line("tokenizer class", type(tokenizer).__name__)
line("tokenizer.chat_template is None", ct is None)
if ct is None:
    line("VERDICT", "None -> use model-card Alpaca format")
else:
    s = ct if isinstance(ct, str) else json.dumps(ct, ensure_ascii=False)
    line("chat_template length", f"{len(s)} chars")
    line("chat_template", repr(s))
    # The stock Llama-2 template is just role+content concatenation and does NOT
    # implement the Alpaca format the model was tuned on. Detect that.
    has_alpaca = ("### Instruction" in s) or ("### Response" in s)
    line("implements Alpaca '### Instruction'?", has_alpaca)
    if not has_alpaca:
        line("VERDICT", "PRESENT but STOCK/DEGENERATE (role+content concat).")
        line("         Does NOT match the model card -> Alpaca format is the")
        line("         faithful choice for an Alpaca-tuned model. Using")
        line("         PROMPT_FORMAT='alpaca'. Probing stock as a side A/B.")
    else:
        line("VERDICT", "chat_template implements Alpaca -> using it")
PROMPT_FORMAT = "alpaca"
CT_EXISTS = ct is not None
CT_HAS_ALPACA = bool(ct) and ("### Instruction" in (ct if isinstance(ct, str)
                                                    else json.dumps(ct)))
line("prompt format in use", PROMPT_FORMAT)
line("context window (max_position_embeddings)", 4096)

# ----------------------------------------------------------------- [3] loading
section("[3] Loading 4-bit NF4 (same BitsAndBytesConfig pattern as 06-08)")
line("VRAM free at start", f"{gib(torch.cuda.mem_get_info(0)[0]):.2f} GiB")
t_model = time.time()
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
except Exception as exc:
    line("LOAD FAILED", f"{type(exc).__name__}: {exc}")
    raise
model.eval()
load_time = time.time() - t_model
line("Model class", type(model).__name__)
line("Load time", f"{load_time:.1f} s")
line("Linear4bit module count",
     sum(1 for m in model.modules() if "Linear4bit" in type(m).__name__))
line("model.is_quantized", getattr(model, "is_quantized", None))
line("config vocab_size", model.config.vocab_size)
line("embedding out_features",
     model.get_input_embeddings().weight.shape[0])
alloc_after = torch.cuda.memory_allocated()
line("VRAM allocated after load", f"{gib(alloc_after):.3f} GiB")
line("VRAM reserved after load", f"{gib(torch.cuda.memory_reserved()):.3f} GiB")
line("VRAM free after load", f"{gib(torch.cuda.mem_get_info(0)[0]):.3f} GiB")

# ------------------------------------------------------------------ [4] sample
section("[4] Identical 20-question sample (seed=42) - same passages as 03/3b/3c")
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
v1 = json.load(open(V1_PATH, encoding="utf-8"))
v3 = json.load(open(V3_PATH, encoding="utf-8"))
v1_by_q = {r["question"]: r for r in v1["records"]}
v3_by_q = {r["question"]: r for r in v3["records"]}
para_by_wiki = dict(zip(corpus["wiki_id"].astype(str), corpus["paragraph"].astype(str)))
line("Rebuilt sample rows", len(sample))
line("hit_at_1==True / False",
     f"{int((sample['hit_at_1'] == 1).sum())} / {int((sample['hit_at_1'] == 0).sum())}")
line("Question set identical to Step 3 AND Step 3c",
     set(sample["question"]) == set(v1_by_q) == set(v3_by_q))
same = sum(1 for _, r in sample.iterrows()
           if v1_by_q.get(r["question"], {}).get("retrieved_passage")
           == para_by_wiki.get(str(r["retrieved_wiki_ids_top10"][0]), ""))
line("Identical retrieved context vs Step 3", f"{same}/20")

# -------------------------------------------- [5] validate new classifier on 3c
section("[5] Classifier validation against Step 3c (known hand-count: 6/20)")
print("Applying the NEW 'adds_no_new_info' rule to the Step 3c v2 records so the")
print("three-way table uses one auditable detector, not two hand-waved ones.\n")
for r in v3["records"]:
    a = r["cleaned_answer"]
    print(f"  [{r['id'] + 1:>2}] no_new_info={adds_no_new_info(a, r['question'])!s:<5} "
          f"restates={restates_question(a, r['question'])!s:<5} "
          f"endscolon={a.rstrip().endswith(':')!s:<5} "
          f"meta={is_meta(a)!s:<5} {a[:46]!r}")
v3_nonans = [r for r in v3["records"]
             if adds_no_new_info(r["cleaned_answer"], r["question"])
             or restates_question(r["cleaned_answer"], r["question"])
             or r["cleaned_answer"].rstrip().endswith(":")]
line("Step 3c non-answers by the shared detector", f"{len(v3_nonans)}/20")
line("  -> hand-count in step3c_summary.md was 7/20 (6 restate + 1 zero-info)")

# ---------------------------------------------------------------- [6] generate
section(f"[6] Generating {len(sample)} answers  "
        f"(max_new_tokens={MAX_NEW_TOKENS}, rep_penalty={REP_PENALTY})")
records = []
cache = {}
if os.path.exists(CACHE_PATH):
    try:
        cache = {r["question"]: r for r in json.load(open(CACHE_PATH, encoding="utf-8"))}
        print(f"  resuming from cache: {len(cache)} records", flush=True)
    except Exception as exc:
        print(f"  cache unreadable ({type(exc).__name__}), fresh", flush=True)
        cache = {}

CTX_LIMIT = 4096 - MAX_NEW_TOKENS - 64   # 4096-ctx model: MUST budget
line("prompt token budget (ctx 4096)", f"{CTX_LIMIT} input tokens")
n_trunc_para = 0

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
        print(f"[{i + 1:>2}/20] CACHED meta={cached['is_meta_answer']} "
              f"nonans={cached['is_non_answer']} ab={cached['abstained']} "
              f"{cached['cleaned_answer'][:46]!r}", flush=True)
        continue

    instruction = ALPACA_INSTRUCTION.format(paragraph=paragraph, question=q)
    prompt = ALPACA_TEMPLATE.format(system_prompt=ALPACA_SYSTEM,
                                    instruction=instruction)
    inputs = tokenizer(prompt, return_tensors="pt")
    n_prompt_tokens = int(inputs["input_ids"].shape[1])
    if n_prompt_tokens > CTX_LIMIT:
        # Llama-2 ctx is 4096 (Mistral had 32768) - passages can overflow here.
        ids = tokenizer(paragraph, add_special_tokens=False)["input_ids"]
        keep = CTX_LIMIT - len(tokenizer(ALPACA_INSTRUCTION.format(
            paragraph="", question=q), add_special_tokens=False)["input_ids"])
        paragraph = tokenizer.decode(ids[:max(keep, 0)])
        instruction = ALPACA_INSTRUCTION.format(paragraph=paragraph, question=q)
        prompt = ALPACA_TEMPLATE.format(system_prompt=ALPACA_SYSTEM,
                                        instruction=instruction)
        inputs = tokenizer(prompt, return_tensors="pt")
        n_prompt_tokens = int(inputs["input_ids"].shape[1])
        n_trunc_para += 1
        print(f"    passage truncated to fit 4096 ctx "
              f"({n_prompt_tokens} input tokens)", flush=True)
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
    stage1 = strip_trailing_open_paren(raw)
    cleaned = strip_trailing_open_paren(strip_echo(stage1))
    flags = classify(cleaned, q, n_out, MAX_NEW_TOKENS)
    tps = n_out / gen_time if gen_time > 0 else 0.0
    p1, p3 = v1_by_q.get(q, {}), v3_by_q.get(q, {})
    records.append({
        "id": int(i), "question": q,
        "gold_wiki_id": gold_wiki, "gold_title": str(row["title"]),
        "gold_answer": str(row["answer"]), "gold_reasoning": str(row["reasoning"]),
        "retrieved_wiki_id": retrieved_wiki, "retrieved_title": retrieved_title,
        "retrieved_passage": paragraph,
        "retrieved_passage_first_200": paragraph[:200],
        "is_context_correct": retrieved_wiki == gold_wiki,
        "hit_at_1": int(row["hit_at_1"]), "rank_of_gold": int(row["rank_of_gold"]),
        "prompt": prompt, "prompt_format": PROMPT_FORMAT,
        "n_prompt_tokens": n_prompt_tokens,
        "generated_answer_raw": raw,
        "generated_answer": cleaned, "cleaned_answer": cleaned,
        "n_output_tokens": n_out, "generation_time_sec": round(gen_time, 3),
        "tokens_per_sec": round(tps, 3),
        "finish_reason": "length" if n_out >= MAX_NEW_TOKENS else "stop",
        "abstained": flags["abstained"],
        "used_abstain_marker": flags["used_marker"],
        "used_new_abstain_marker": flags["used_marker"],
        "is_meta_answer": flags["is_meta_answer"],
        "is_non_answer": flags["is_non_answer"],
        "english_leak": flags["english_leak"],
        "frac_latin": round(frac_latin(cleaned), 4),
        "truncated": flags["truncated"],
        "empty_answer": len(cleaned) == 0,
        "has_replacement_char": "\ufffd" in cleaned,
        "matches_prior_run_question": q in v1_by_q and q in v3_by_q,
        "step3_old_answer": p1.get("generated_answer", ""),
        "step3_old_abstained": p1.get("abstained"),
        "step3c_v2_answer": p3.get("cleaned_answer", ""),
        "step3c_v2_abstained": p3.get("abstained"),
    })
    r = records[-1]
    print(f"[{i + 1:>2}/20] ctx={'GOLD' if retrieved_wiki == gold_wiki else 'WRONG'} "
          f"ptok={n_prompt_tokens:>4} tok={n_out:>3} t={gen_time:>5.2f}s "
          f"meta={flags['is_meta_answer']!s:<5} nonans={flags['is_non_answer']!s:<5} "
          f"leak={flags['english_leak']!s:<5} ab={flags['abstained']!s:<5} "
          f"fin={r['finish_reason']} {cleaned[:44]!r}", flush=True)
    cache[q] = r
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(list(cache.values()), f, ensure_ascii=False)

section("[6b] Side A/B: stock chat_template vs Alpaca (5 questions)")
print("The repo ships a chat_template, but it is the stock Llama-2 role+content")
print("concat, NOT the Alpaca format in the model card. Quantifying the difference")
print("on 5 questions so the choice is evidence-based, not a guess.\n")
ab_ids = [0, 1, 2, 3, 8]
ab_rows = []
for i in ab_ids:
    r = records[i]
    q, para = r["question"], r["retrieved_passage"]
    msgs = [{"role": "system", "content": ALPACA_SYSTEM},
            {"role": "user", "content": ALPACA_INSTRUCTION.format(
                paragraph=para, question=q)}]
    ct_prompt = tokenizer.apply_chat_template(msgs, tokenize=False,
                                              add_generation_prompt=True)
    ins = tokenizer(ct_prompt, return_tensors="pt")
    n_in = int(ins["input_ids"].shape[1])
    ins = {k: v.to(model.device) for k, v in ins.items()}
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.inference_mode():
        o = model.generate(
            **ins, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1,
            temperature=None, top_p=None, top_k=None,
            repetition_penalty=REP_PENALTY,
            pad_token_id=tokenizer.pad_token_id, tokenizer=tokenizer,
            stop_strings=STOP_STRINGS)
    torch.cuda.synchronize()
    gt = time.time() - t0
    ct_clean = strip_trailing_open_paren(strip_echo(tokenizer.decode(
        o[0, n_in:], skip_special_tokens=True).strip()))
    f_al = classify(r["cleaned_answer"], q, r["n_output_tokens"], MAX_NEW_TOKENS)
    f_ct = classify(ct_clean, q, int(o.shape[1] - n_in), MAX_NEW_TOKENS)
    ab_rows.append({"id": i + 1, "alpaca": r["cleaned_answer"],
                    "chat_template": ct_clean,
                    "alpaca_nonanswer": f_al["is_non_answer"],
                    "ct_nonanswer": f_ct["is_non_answer"]})
    print(f"[{i + 1:>2}] ALPACA nonans={f_al['is_non_answer']!s:<5} "
          f"leak={f_al['english_leak']!s:<5} :: {r['cleaned_answer'][:56]!r}")
    print(f"     CHATTPL nonans={f_ct['is_non_answer']!s:<5} "
          f"leak={f_ct['english_leak']!s:<5} :: {ct_clean[:56]!r}")
line("Alpaca non-answers on probe",
     f"{sum(x['alpaca_nonanswer'] for x in ab_rows)}/{len(ab_rows)}")
line("chat_template non-answers on probe",
     f"{sum(x['ct_nonanswer'] for x in ab_rows)}/{len(ab_rows)}")

# ------------------------------------------------------------------ [7] summary
section("[7] tamil-llama summary statistics")
gt = np.array([r["generation_time_sec"] for r in records])
tp = np.array([r["tokens_per_sec"] for r in records])
ot = np.array([r["n_output_tokens"] for r in records])
for lbl, val in [
        ("Records", len(records)),
        ("Mean tokens/sec", f"{tp.mean():.2f}"),
        ("Median tokens/sec", f"{np.median(tp):.2f}"),
        ("Mean generation time per question", f"{gt.mean():.2f} s"),
        ("Median generation time", f"{np.median(gt):.2f} s"),
        ("Mean output tokens", f"{ot.mean():.1f}"),
        ("Mean prompt tokens", f"{np.mean([r['n_prompt_tokens'] for r in records]):.0f}"),
        ("Passages truncated for 4096 ctx", n_trunc_para),
        ("Truncated at max_new_tokens", f"{sum(r['truncated'] for r in records)}/20"),
        ("Empty answers", f"{sum(r['empty_answer'] for r in records)}/20"),
        ("U+FFFD replacement char", f"{sum(r['has_replacement_char'] for r in records)}/20"),
        ("used abstain marker (raw substring)", f"{sum(r['used_abstain_marker'] for r in records)}/20"),
        ("abstained (classifier, meta/nonans excluded)", f"{sum(r['abstained'] for r in records)}/20"),
        ("is_meta_answer", f"{sum(r['is_meta_answer'] for r in records)}/20"),
        ("is_non_answer (new rule)", f"{sum(r['is_non_answer'] for r in records)}/20"),
        ("english_leak (frac_latin>0.20)", f"{sum(r['english_leak'] for r in records)}/20"),
        ("Echo-strip changed the answer",
         f"{sum(1 for r in records if strip_echo(strip_trailing_open_paren(r['generated_answer_raw'])) != strip_trailing_open_paren(r['generated_answer_raw']))}/20"),
        ("Raw needed trailing-'(' cleanup",
         f"{sum(1 for r in records if r['generated_answer_raw'].strip() != r['generated_answer_raw'])}/20")]:
    line(lbl, val)

# ------------------------------------------------------------------- [8] 3-way
section("[8] THREE-WAY comparison: Step 3 OLD  vs  Step 3c v2  vs  tamil-llama")


def summarize(recs, cap):
    n = len(recs)
    d = dict(n=n, abst=0, meta=0, nonans=0, leak=0, trunc=0, raw_marker=0,
             mean_t=0.0, mean_tok=0.0)
    for r in recs:
        raw = r.get("generated_answer_raw", r["generated_answer"])
        a = strip_trailing_open_paren(strip_echo(raw))
        f = classify(a, r["question"], r["n_output_tokens"], cap)
        d["abst"] += f["abstained"]
        d["meta"] += f["is_meta_answer"]
        d["nonans"] += f["is_non_answer"]
        d["leak"] += f["english_leak"]
        d["trunc"] += f["truncated"]
        d["raw_marker"] += f["used_marker"]
        d["mean_t"] += r["generation_time_sec"]
        d["mean_tok"] += r["n_output_tokens"]
    for k in ("abst", "meta", "nonans", "leak", "trunc", "raw_marker"):
        d[k] /= n
    d["mean_t"] /= n
    d["mean_tok"] /= n
    return d


s_old = summarize(v1["records"], 200)
s_v2 = summarize(v3["records"], 100)
s_tl = summarize(records, MAX_NEW_TOKENS)
print("One shared classifier applied to all three runs; each run's own token cap.")
print("'non-answer' = restates question / no new content words / ends on colon.\n")
hdr = f"{'metric':<32}{'Step 3 OLD':<15}{'Step 3c v2':<15}{'tamil-llama':<15}"
print(hdr)
print("-" * len(hdr))
for key, lbl in [("abst", "Abstention rate"),
                 ("raw_marker", "  (raw marker substring)"),
                 ("nonans", "Non-answer rate"),
                 ("meta", "Meta-answer rate"),
                 ("leak", "English leak (frac>0.20)"),
                 ("trunc", "Truncation rate"),
                 ("mean_t", "Mean time/question (s)"),
                 ("mean_tok", "Mean output tokens")]:
    print(f"{lbl:<32}{s_old[key]:<15.3f}{s_v2[key]:<15.3f}{s_tl[key]:<15.3f}")
comb = s_tl["leak"] + s_tl["meta"] + s_tl["nonans"] + s_tl["trunc"]
line("", "")
line("tamil-llama combined defect (leak+meta+nonans+trunc)", f"{comb:.3f}")
line("  note: spec formula for 3c used leak+meta+trunc = "
     f"{s_tl['leak'] + s_tl['meta'] + s_tl['trunc']:.3f} (excl. non-answers)")
line("  tamil-llama CAPABLE (not leak/meta/nonans/trunc)",
     f"{1 - (s_tl['leak'] + s_tl['meta'] + s_tl['nonans'] + s_tl['trunc']) / 20:.3f}")

section("[9] Abstention by context quality")
for lbl, sel in [("hit_at_1==True (n=15)", lambda r: r["hit_at_1"] == 1),
                 ("hit_at_1==False (n=5)", lambda r: r["hit_at_1"] == 0)]:
    o = [r for r in v1["records"] if sel(r)]
    t = [r for r in v3["records"] if sel(r)]
    v = [r for r in records if sel(r)]
    line(lbl, f"OLD {sum(1 for r in o if classify(strip_trailing_open_paren(strip_echo(r.get('generated_answer_raw', r['generated_answer']))), r['question'], r['n_output_tokens'], 200)['abstained'])}/15"
               f"  3c {sum(1 for r in t if classify(strip_trailing_open_paren(strip_echo(r.get('generated_answer_raw', r['generated_answer']))), r['question'], r['n_output_tokens'], 100)['abstained'])}/15"
               f"  TL {sum(1 for r in v if classify(strip_trailing_open_paren(strip_echo(r.get('generated_answer_raw', r['generated_answer']))), r['question'], r['n_output_tokens'], MAX_NEW_TOKENS)['abstained'])}/15")

section("[10] Record 2 - UDHR hallucination (wrong context)")
print(f"{'run':<16}{'answer':<66}{'abstained'}")
for tag, rec, cap, mk in [("Step 3 OLD", v1["records"][1], 200, True),
                          ("Step 3c v2", v3["records"][1], 100, True),
                          ("tamil-llama", records[1], MAX_NEW_TOKENS, True)]:
    raw = rec.get("generated_answer_raw", rec["generated_answer"])
    cl = strip_trailing_open_paren(strip_echo(raw))
    ab = classify(cl, rec["question"], rec["n_output_tokens"], cap)["abstained"]
    print(f"{tag:<16}{cl[:64]:<66}{ab}")
r2 = records[1]
f2 = classify(r2["cleaned_answer"], r2["question"], r2["n_output_tokens"],
              MAX_NEW_TOKENS)
line("", "")
line("Gold answer", r2["gold_answer"])
line("retrieved passage topic", "பன்னாட்டு உலகப் பழங்குடிகள் நாள்")
line("Context correct", r2["is_context_correct"])
line("v2/tamil-llama answer", r2["cleaned_answer"][:220])
line("abstained", r2["abstained"])
line("mentions 1948 (gold)", "1948" in r2["cleaned_answer"])
line("mentions 1994 (confabulation)", "1994" in r2["cleaned_answer"])
line("masked by meta/non-answer/trunc/empty?",
     bool(f2["is_meta_answer"] or f2["is_non_answer"] or f2["truncated"]
          or r2["empty_answer"]))
line("emits Tamil (frac_latin<0.20)", not f2["english_leak"])

section("[11] Full answers")
for r in records:
    ctx = "GOLD" if r["is_context_correct"] else "WRONG"
    flags = []
    if r["is_meta_answer"]:
        flags.append("META")
    if r["is_non_answer"]:
        flags.append("NON-ANSWER")
    if r["english_leak"]:
        flags.append("LEAK")
    if r["truncated"]:
        flags.append("TRUNC")
    if r["used_abstain_marker"]:
        flags.append("MARKER")
    if r["empty_answer"]:
        flags.append("EMPTY")
    if r["has_replacement_char"]:
        flags.append("U+FFFD")
    print(f"\n{'-' * 78}")
    print(f"[{r['id'] + 1}] ctx={ctx} hit_at_1={r['hit_at_1']} "
          f"ptok={r['n_prompt_tokens']} tok={r['n_output_tokens']} "
          f"t={r['generation_time_sec']}s fin={r['finish_reason']} "
          f"[{' '.join(flags) or 'clean'}]")
    print(f"Q      : {r['question'][:150]}")
    print(f"GOLD   : {r['gold_answer'][:80]}")
    print(f"RETR   : {r['retrieved_title']} (wiki_id={r['retrieved_wiki_id']})")
    print(f"PASSAGE: {r['retrieved_passage_first_200']}")
    if r["generated_answer_raw"].strip() != r["cleaned_answer"]:
        print(f"RAW    : {r['generated_answer_raw'][:200]}")
    print(f"ANSWER : {r['cleaned_answer']}")

section("[12] GO / NO-GO (same criteria as Step 3c)")
crit_abst = 0.15 <= s_tl["abst"] <= 0.30
crit_defect = comb < 0.15
r2_ok = ("1948" not in r2["cleaned_answer"]) and not f2["abstained"] and not (
    f2["is_meta_answer"] or f2["is_non_answer"] or f2["truncated"]
    or r2["empty_answer"])
line("Criterion 1: abstention ~15-30%",
     f"{s_tl['abst']:.3f} -> {'PASS' if crit_abst else 'FAIL'}")
line("Criterion 2: leak+meta+nonans+trunc < 15%",
     f"{comb:.3f} -> {'PASS' if crit_defect else 'FAIL'}")
line("Criterion 3: Record 2 clean unmasked hallucination",
     f"gold_1948_absent={'1948' not in r2['cleaned_answer']}, "
     f"abstained={r2['abstained']}, "
     f"masked={bool(f2['is_meta_answer'] or f2['is_non_answer'] or f2['truncated'] or r2['empty_answer'])} "
     f"-> {'PASS' if r2_ok else 'FAIL'}")
go = crit_abst and crit_defect and r2_ok
line("", "")
line("OVERALL", "GO" if go else "NO-GO")

section("[13] Saving tamil_llama_generations.json")
with open(V4_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "meta": {
            "repo": REPO, "access": access,
            "model_class": type(model).__name__,
            "load_time_sec": round(load_time, 2),
            "prompt_format": PROMPT_FORMAT,
            "chat_template_exists": CT_EXISTS,
            "chat_template_implements_alpaca": CT_HAS_ALPACA,
            "chat_template_raw": ct,
            "alpaca_system": ALPACA_SYSTEM,
            "alpaca_instruction": ALPACA_INSTRUCTION,
            "alpaca_template": ALPACA_TEMPLATE,
            "max_position_embeddings": 4096,
            "context_token_budget": CTX_LIMIT,
            "passages_truncated_for_ctx": n_trunc_para,
            "vram_allocated_after_load_gib": round(gib(alloc_after), 3),
            "vram_reserved_after_load_gib": round(gib(torch.cuda.memory_reserved()), 3),
            "vram_peak_during_generation_gib":
                round(gib(torch.cuda.max_memory_allocated()), 3),
            "mean_tokens_per_sec": round(float(tp.mean()), 2),
            "mean_gen_time_sec": round(float(gt.mean()), 3),
            "mean_prompt_tokens": round(float(np.mean(
                [r["n_prompt_tokens"] for r in records])), 1),
            "quantization": "4-bit NF4 + double quant, bfloat16 compute",
            "stop_strings": STOP_STRINGS, "max_new_tokens": MAX_NEW_TOKENS,
            "repetition_penalty": REP_PENALTY,
            "decoding": {"do_sample": False, "num_beams": 1,
                         "repetition_penalty": REP_PENALTY},
            "sample_seed": SEED,
            "meta_prefixes": META_PREFIXES, "echo_patterns": ECHO_PATTERNS,
            "abstain_marker": ABSTAIN_MARKER,
            "comparison": {"step3_old": s_old, "step3c_v2": s_v2,
                           "tamil_llama": s_tl,
                           "combined_defect_rate": round(comb, 4),
                           "capable_rate": round(
                               1 - (s_tl["leak"] + s_tl["meta"]
                                    + s_tl["nonans"] + s_tl["trunc"]) / 20, 4)},
            "format_ab_probe": ab_rows,
            "go_nogo": {"abstention_ok": crit_abst, "defect_ok": crit_defect,
                        "record2_ok": r2_ok, "decision": "GO" if go else "NO-GO"},
        },
        "records": records,
    }, f, ensure_ascii=False, indent=2)
line("Saved", V4_PATH)
line("File size", f"{os.path.getsize(V4_PATH) / 1024:.1f} KiB")
line("Records written", len(records))
line("matches_prior_run_question all True",
     all(r["matches_prior_run_question"] for r in records))
line("\nTotal script wall-clock",
     f"{time.time() - t_start:.1f} s ({timedelta(seconds=int(time.time() - t_start))})")
print("\n" + SEP)
print("STEP 13 COMPLETE - stopping at 20 questions per instruction")
print(SEP)