"""Generate English answers from stored retrieval results (GPU; locked model)."""
import ctypes
import gc
import json
import os
import re
import string
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

OUT_DIR = os.path.join("data", "processed_en")
EVAL_PATH = os.path.join(OUT_DIR, "eval_questions.parquet")
RESULTS_PATH = os.path.join(OUT_DIR, "retrieval_eval_results.parquet")
CORPUS_PATH = os.path.join(OUT_DIR, "retrieval_corpus.parquet")
MAP_PATH = os.path.join(OUT_DIR, "corpus_id_map.parquet")
JSONL_PATH = os.path.join(OUT_DIR, "english_generations.jsonl")

GENERATOR_NAME = "meta-llama/Llama-3.1-8B-Instruct"
GREEDY_MAX_NEW_TOKENS = 220
SAMPLED_MAX_NEW_TOKENS = 120
SAMPLED_TEMP = 0.7
SAMPLED_TOP_P = 0.95
SAMPLED_N_SEQ = 3
REP_PENALTY = 1.1
STOP_STRINGS = None
SYSTEM_MSG = (
    "Answer the question using the given passage. Respond in exactly one "
    "of two formats and write nothing else: if the passage contains the "
    "answer, write 'Answer: <precise answer>'. If the passage does not "
    "contain the answer, write only 'No answer.' Do not add explanations "
    "and do not restate the question."
)
USER_TMPL = "Passage: {paragraph}\n\nQuestion: {question}"
PAD_ID = None
CTX_LIMIT = 3500
N_SAMPLE = 150
SEED = 42
ENGLISH_STOPWORDS = frozenset(
    "the a an of and or in on at to for is are was were be been by with "
    "from as it its this that these those which who whom what when where "
    "he she they his her their has have had not no but if than then so such "
    "also into over after before about between during".split())


def parse_answer(text):
    stripped = str(text).strip()
    if re.fullmatch(r"No answer\.?", stripped, flags=re.I):
        return "ABSTAIN", "ABSTAIN"
    match = re.match(r"^Answer:", stripped, flags=re.I)
    if not match:
        return "FORMAT_VIOLATION", "FORMAT_VIOLATION"
    content = stripped[match.end():].strip()
    if not content:
        return "FORMAT_VIOLATION", "FORMAT_VIOLATION"
    if re.fullmatch(r"No answer\.?", content, flags=re.I):
        return "ABSTAIN", "ABSTAIN"
    return content, "ANSWER"


def emit_output(raw, max_new_tokens):
    parsed, parse_class = parse_answer(raw)
    return {
        "raw": raw,
        "parsed": parsed,
        "parse_class": parse_class,
        "max_new_tokens": max_new_tokens,
        "n_tokens": None,
        "truncated": None,
    }


def commit_status():
    class MemoryStatus(ctypes.Structure):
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

    memory = MemoryStatus()
    memory.dwLength = ctypes.sizeof(memory)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
    return (memory.ullTotalPageFile / 1024 ** 3,
            memory.ullAvailPageFile / 1024 ** 3)


def prewarm_commit(target_gib=16.0, chunk_mib=128):
    kernel = ctypes.windll.kernel32
    kernel.VirtualAlloc.restype = ctypes.c_void_p
    kernel.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                    ctypes.c_uint32, ctypes.c_uint32]
    kernel.VirtualFree.restype = ctypes.c_int
    kernel.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                   ctypes.c_uint32]
    mem_commit, mem_reserve, mem_release = 0x1000, 0x2000, 0x8000
    chunk = chunk_mib * 1024 * 1024
    blocks = []
    while len(blocks) * chunk / 1024 ** 3 < target_gib:
        ctypes.set_last_error(0)
        address = kernel.VirtualAlloc(
            None, chunk, mem_commit | mem_reserve, 0x04)
        if not address:
            break
        blocks.append(address)
    held = len(blocks) * chunk / 1024 ** 3
    for address in blocks:
        kernel.VirtualFree(address, 0, mem_release)
    return round(held, 2)


def required_columns(frame, required, label):
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")


def read_checkpoint(path):
    if not os.path.exists(path):
        print("checkpoint JSONL columns: [] (file does not exist)", flush=True)
        return []
    records = []
    good_lines = []
    malformed = 0
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError:
                malformed += 1
                continue
            records.append(record)
            good_lines.append(text)
    if records:
        print("checkpoint JSONL columns:", sorted(records[0].keys()),
              flush=True)
    else:
        print("checkpoint JSONL columns: []", flush=True)
    if malformed:
        temporary = path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as file:
            file.write("\n".join(good_lines) + "\n")
        os.replace(temporary, path)
        print(f"discarded malformed checkpoint lines: {malformed}",
              flush=True)
    return records


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def prepare(paragraph, question, tokenizer, model):
    passage_truncated = False
    messages = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": USER_TMPL.format(
            paragraph=paragraph, question=question)},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(inputs["input_ids"].shape[1])
    if prompt_tokens > CTX_LIMIT:
        paragraph_ids = tokenizer(
            paragraph, add_special_tokens=False)["input_ids"]
        empty_passage_user = USER_TMPL.format(paragraph="", question=question)
        keep = CTX_LIMIT - len(tokenizer(
            empty_passage_user, add_special_tokens=False)["input_ids"])
        paragraph = tokenizer.decode(paragraph_ids[:max(keep, 0)])
        messages[1]["content"] = USER_TMPL.format(
            paragraph=paragraph, question=question)
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt")
        prompt_tokens = int(inputs["input_ids"].shape[1])
        print("passage truncated to fit context", flush=True)
        passage_truncated = True
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    return paragraph, inputs, prompt_tokens, passage_truncated


def run_greedy(inputs, prompt_tokens, model, tokenizer):
    with torch.inference_mode():
        output = model.generate(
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
    sequence = output.sequences[0, prompt_tokens:]
    valid_tokens = sequence != PAD_ID
    n_tokens = int(valid_tokens.sum())
    raw = tokenizer.decode(sequence, skip_special_tokens=True).strip()
    raw = re.sub(r"\s{2,}", " ", raw)
    result = emit_output(raw, GREEDY_MAX_NEW_TOKENS)
    result["n_tokens"] = n_tokens
    result["truncated"] = n_tokens >= GREEDY_MAX_NEW_TOKENS

    transition_scores = model.compute_transition_scores(
        output.sequences, output.scores, normalize_logits=True)
    token_scores = transition_scores[0][:sequence.shape[0]]
    values = token_scores[valid_tokens]
    if values.numel():
        result["mean_logprob"] = round(float(values.mean()), 6)
        result["min_logprob"] = round(float(values.min()), 6)
        result["greedy_n_tokens"] = int(values.numel())
    else:
        result["mean_logprob"] = None
        result["min_logprob"] = None
        result["greedy_n_tokens"] = 0
    return result


def run_sampled(inputs, prompt_tokens, model, tokenizer):
    with torch.inference_mode():
        output = model.generate(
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
    generated = []
    for sequence in output:
        tokens = sequence[prompt_tokens:]
        valid_tokens = tokens != PAD_ID
        raw = tokenizer.decode(tokens[valid_tokens],
                               skip_special_tokens=True).strip()
        raw = re.sub(r"\s{2,}", " ", raw)
        item = emit_output(raw, SAMPLED_MAX_NEW_TOKENS)
        item["n_tokens"] = int(valid_tokens.sum())
        item["truncated"] = item["n_tokens"] >= SAMPLED_MAX_NEW_TOKENS
        generated.append(item)
    return {
        "outputs": generated,
        "n_sequences": len(generated),
        "max_new_tokens": SAMPLED_MAX_NEW_TOKENS,
        "temperature": SAMPLED_TEMP,
        "top_p": SAMPLED_TOP_P,
    }


def detector_features(record):
    answer = " ".join(record["greedy"]["parsed"].split())
    strip_chars = string.punctuation

    def words(text):
        return [word.strip(strip_chars).lower() for word in text.split()
                if word.strip(strip_chars)]

    passage_words = words(record["retrieved_passage"])
    answer_words = words(answer)
    passage_prefixes = {
        word[:4] for word in passage_words if len(word) >= 3}
    passage_whole = {word for word in passage_words if len(word) >= 3}
    candidates = [word for word in answer_words if len(word) >= 3]
    overlap = (float(np.mean([
        word[:4] in passage_prefixes for word in candidates
    ])) if candidates else 0.0)
    whole_overlap = (float(np.mean([
        word in passage_whole for word in candidates
    ])) if candidates else 0.0)
    passage_nonstop = {
        word for word in passage_words
        if len(word) >= 3 and word not in ENGLISH_STOPWORDS}
    answer_nonstop = [
        word for word in answer_words
        if len(word) >= 3 and word not in ENGLISH_STOPWORDS]
    overlap_nostop = (float(np.mean([
        word in passage_nonstop for word in answer_nonstop
    ])) if answer_nonstop else 0.0)
    return {
        "top1_score": float(record["top1_score"]),
        "score_margin": float(record["score_margin"]),
        "greedy_mean_logprob": record["greedy"]["mean_logprob"],
        "greedy_min_logprob": record["greedy"]["min_logprob"],
        "greedy_n_tokens": int(record["greedy"]["greedy_n_tokens"]),
        "truncated": int(bool(record["greedy"]["truncated"])),
        "ovl_frac": overlap,
        "ans_n_words": len(answer_words),
        "ovl_frac_whole": whole_overlap,
        "ovl_frac_nostop": overlap_nostop,
    }


def load_tokenizer():
    global PAD_ID

    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN is required for the gated generator")
    tokenizer = AutoTokenizer.from_pretrained(GENERATOR_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    PAD_ID = tokenizer.pad_token_id
    return tokenizer


def print_token_diagnostics(items, tokenizer):
    passage_lengths = []
    exceeding_prompts = 0
    for item in items:
        passage_lengths.append(len(tokenizer(
            item["retrieved_passage"], add_special_tokens=False)["input_ids"]))
        messages = [
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": USER_TMPL.format(
                paragraph=item["retrieved_passage"],
                question=item["question"])},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        prompt_tokens = tokenizer(prompt, return_tensors="pt")
        if int(prompt_tokens["input_ids"].shape[1]) > CTX_LIMIT:
            exceeding_prompts += 1
    print(
        f"tokenizer diagnostics for {len(items)} sampled items: "
        f"passage tokens mean={np.mean(passage_lengths):.2f}, "
        f"p95={np.percentile(passage_lengths, 95):.2f}, "
        f"max={max(passage_lengths)}; "
        f"prompts exceeding CTX_LIMIT={exceeding_prompts}",
        flush=True)


def load_generator(tokenizer):
    try:
        _, free_commit = commit_status()
    except Exception as exc:
        raise RuntimeError(
            f"Unable to inspect Windows commit status: {exc}") from exc
    if free_commit < 12.0:
        print(f"prewarm commit held {prewarm_commit()} GiB", flush=True)
    else:
        print("prewarm commit skipped: sufficient headroom", flush=True)

    model = None
    last_error = None
    for attempt in (1, 2, 3):
        if attempt > 1:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"retrying model load ({attempt}/3)", flush=True)
            prewarm_commit()
        try:
            model = AutoModelForCausalLM.from_pretrained(
                GENERATOR_NAME,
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
            break
        except Exception as exc:
            last_error = exc
    if model is None:
        raise RuntimeError(
            f"Unable to load locked generator after three attempts: "
            f"{type(last_error).__name__}: {last_error}") from last_error
    model.eval()
    return model, tokenizer


def check_first_ten_format(records, selected_ids):
    first_ids = selected_ids[:10]
    by_id = {int(record["id"]): record for record in records}
    if not all(item_id in by_id for item_id in first_ids):
        return False
    first_ten = [by_id[item_id] for item_id in first_ids]
    format_share = sum(
        record["greedy"]["parse_class"] == "FORMAT_VIOLATION"
        for record in first_ten) / 10
    abstain_share = sum(
        record["greedy"]["parse_class"] == "ABSTAIN"
        for record in first_ten) / 10
    print(
        f"first 10 format check: FORMAT_VIOLATION={format_share:.1%}; "
        f"ABSTAIN={abstain_share:.1%}",
        flush=True)
    if format_share > 0.20:
        raise RuntimeError(
            "Stopping generation: FORMAT_VIOLATION exceeds 20% among the "
            "first 10 items.")
    return True


def main():
    eval_q = pd.read_parquet(EVAL_PATH)
    print("eval_questions.parquet columns:", list(eval_q.columns), flush=True)
    results = pd.read_parquet(RESULTS_PATH)
    print("retrieval_eval_results.parquet columns:",
          list(results.columns), flush=True)
    corpus = pd.read_parquet(CORPUS_PATH)
    print("retrieval_corpus.parquet columns:",
          list(corpus.columns), flush=True)
    id_map = pd.read_parquet(MAP_PATH)
    print("corpus_id_map.parquet columns:", list(id_map.columns), flush=True)

    required_columns(eval_q, ["question", "answer", "wiki_id"],
                     "eval_questions.parquet")
    required_columns(results, [
        "question", "gold_wiki_id", "retrieved_wiki_ids_top10",
        "top10_scores", "rank_of_gold",
    ], "retrieval_eval_results.parquet")
    required_columns(corpus, ["wiki_id", "paragraph"],
                     "retrieval_corpus.parquet")
    required_columns(id_map, ["row_idx", "wiki_id"],
                     "corpus_id_map.parquet")
    if eval_q[["question", "answer", "wiki_id"]].isna().any().any():
        raise ValueError("Evaluation questions contain missing required values")
    if results[["question", "gold_wiki_id", "rank_of_gold"]].isna().any().any():
        raise ValueError("Retrieval results contain missing required values")
    if corpus[["wiki_id", "paragraph"]].isna().any().any():
        raise ValueError("Retrieval corpus contains missing required values")
    if len(eval_q) != 1000 or len(results) != len(eval_q):
        raise ValueError(
            f"Expected 1,000 aligned questions and retrieval rows; "
            f"found {len(eval_q)} and {len(results)}")
    if not eval_q["question"].astype(str).equals(
            results["question"].astype(str)):
        raise ValueError("Question order differs between evaluation and results")
    if not eval_q["wiki_id"].astype(str).equals(
            results["gold_wiki_id"].astype(str)):
        raise ValueError("Gold wiki_id order differs from retrieval results")
    if corpus["wiki_id"].duplicated().any():
        raise ValueError("retrieval_corpus.parquet has duplicate wiki_id values")
    if not np.array_equal(
            id_map["row_idx"].to_numpy(),
            np.arange(len(id_map), dtype=id_map["row_idx"].dtype)):
        raise ValueError("corpus_id_map row_idx is not contiguous")
    corpus_ids = corpus["wiki_id"].astype(str).to_numpy()
    if not np.array_equal(id_map["wiki_id"].astype(str).to_numpy(),
                          corpus_ids):
        raise ValueError("corpus_id_map order does not match retrieval corpus")
    passage_by_wiki = dict(zip(
        corpus["wiki_id"].astype(str), corpus["paragraph"].astype(str)))

    eval_q = eval_q.reset_index(drop=True).copy()
    eval_q["id"] = np.arange(len(eval_q), dtype=int)
    sample = eval_q.sample(n=N_SAMPLE, random_state=SEED).copy()
    sample = sample.reset_index(drop=True)
    sample_ids = sample["id"].astype(int).tolist()
    work = []
    for _, row in sample.iterrows():
        rid = int(row["id"])
        retrieval = results.iloc[rid]
        retrieved_ids = retrieval["retrieved_wiki_ids_top10"]
        top_scores = retrieval["top10_scores"]
        if not isinstance(retrieved_ids, (list, tuple, np.ndarray)):
            raise ValueError(f"Invalid top-10 wiki ids for eval id {rid}")
        if not isinstance(top_scores, (list, tuple, np.ndarray)):
            raise ValueError(f"Invalid top-10 scores for eval id {rid}")
        if len(retrieved_ids) < 2 or len(top_scores) < 2:
            raise ValueError(f"Fewer than two stored retrieval results for {rid}")
        retrieved_wiki_id = str(retrieved_ids[0])
        if retrieved_wiki_id not in passage_by_wiki:
            raise ValueError(
                f"Retrieved wiki_id absent from corpus for eval id {rid}")
        work.append({
            "id": rid,
            "question": str(row["question"]),
            "retrieved_passage": passage_by_wiki[retrieved_wiki_id],
            "gold_answer": str(row["answer"]),
            "is_context_correct":
                retrieved_wiki_id == str(row["wiki_id"]),
            "hit_at_1": int(int(retrieval["rank_of_gold"]) == 1),
            "top1_score": float(top_scores[0]),
            "score_margin": float(top_scores[0]) - float(top_scores[1]),
        })

    prior = read_checkpoint(JSONL_PATH)
    required_record = {
        "id", "question", "retrieved_passage", "gold_answer",
        "greedy", "samples", "is_context_correct", "hit_at_1",
        "top1_score", "score_margin", "features", "passage_truncated",
    }
    for index, record in enumerate(prior, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Checkpoint record {index} must be an object")
        missing = sorted(required_record - set(record))
        if missing:
            raise ValueError(
                f"Checkpoint record {index} missing fields: {missing}")
        if not isinstance(record["greedy"], dict) or "parse_class" not in record["greedy"]:
            raise ValueError(
                f"Checkpoint record {index} has an invalid greedy result")
        if not isinstance(record["passage_truncated"], bool):
            raise ValueError(
                f"Checkpoint record {index} passage_truncated must be a bool")
        if (not isinstance(record["features"], dict)
                or "ovl_frac_nostop" not in record["features"]):
            raise ValueError(
                f"Checkpoint record {index} features lack ovl_frac_nostop")
    prior_ids = [int(record["id"]) for record in prior]
    if len(prior_ids) != len(set(prior_ids)):
        raise ValueError("Generation checkpoint contains duplicate ids")
    if not set(prior_ids).issubset(set(sample_ids)):
        raise ValueError("Generation checkpoint contains ids outside the sample")
    done = set(prior_ids)
    format_checked = False
    if len(done) >= 10:
        format_checked = check_first_ten_format(prior, sample_ids)
    pending = [item for item in work if item["id"] not in done]
    print(
        f"sampled questions: {len(work)}; already complete: {len(done)}; "
        f"remaining: {len(pending)}",
        flush=True)
    tokenizer = load_tokenizer()
    print_token_diagnostics(work, tokenizer)
    if not pending:
        return

    model, tokenizer = load_generator(tokenizer)
    started = time.time()
    session_done = 0
    for position, item in enumerate(pending, start=1):
        passage, inputs, prompt_tokens, passage_truncated = prepare(
            item["retrieved_passage"], item["question"], tokenizer, model)
        item["retrieved_passage"] = passage
        greedy = run_greedy(inputs, prompt_tokens, model, tokenizer)
        sampled = run_sampled(inputs, prompt_tokens, model, tokenizer)
        record = dict(item)
        record["greedy"] = greedy
        record["samples"] = sampled["outputs"]
        record["features"] = detector_features(record)
        record["passage_truncated"] = passage_truncated
        append_jsonl(JSONL_PATH, record)
        prior.append(record)
        done.add(item["id"])
        session_done += 1

        if position % 10 == 0 or position == len(pending):
            elapsed = time.time() - started
            per_item = elapsed / session_done
            eta = per_item * (len(pending) - position)
            print(
                f"progress {position}/{len(pending)}; "
                f"elapsed={elapsed / 60:.1f} min; ETA={eta / 60:.1f} min",
                flush=True)
        if not format_checked and all(
                eval_id in done for eval_id in sample_ids[:10]):
            check_first_ten_format(prior, sample_ids)
            format_checked = True


if __name__ == "__main__":
    main()
