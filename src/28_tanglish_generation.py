"""Generate greedy and sampled answers for the validated Tanglish variants."""
import ctypes
import gc
import json
import os
import re
import sys
import time

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

OUT_DIR = os.path.join("data", "processed")
CSV_PATH = os.path.join(OUT_DIR, "tanglish_set.csv")
SOURCE_PATH = os.path.join(OUT_DIR, "tanglish_source_full.parquet")
INDEX_PATH = os.path.join(OUT_DIR, "faiss_index.bin")
MAP_PATH = os.path.join(OUT_DIR, "corpus_id_map.parquet")
CORPUS_PATH = os.path.join(OUT_DIR, "retrieval_corpus.parquet")
JSONL_PATH = os.path.join(OUT_DIR, "tanglish_generations.jsonl")

E5_NAME = "intfloat/multilingual-e5-base"
GENERATOR_NAME = "meta-llama/Llama-3.1-8B-Instruct"
VALID_STATUSES = ("OK", "FIXED", "colloquial_only")
VARIANTS = ("mixed", "roman")
QUERY_PREFIX = "query: "
MAX_SEQ_LEN = 512
GREEDY_MAX_NEW_TOKENS = 220
SAMPLED_MAX_NEW_TOKENS = 120
SAMPLED_TEMP = 0.7
SAMPLED_TOP_P = 0.95
SAMPLED_N_SEQ = 3
REP_PENALTY = 1.1
STOP_STRINGS = None
SYSTEM_MSG = (
    "கொடுக்கப்பட்ட பத்தியைப் பயன்படுத்தி கேள்விக்கு பதிலளிக்கவும். இரண்டு "
    "வடிவங்களில் ஒன்றில் மட்டும் பதிலளிக்கவும், வேறு எதுவும் எழுத வேண்டாம்: "
    "பத்தியில் பதில் இருந்தால்: 'பதில்: <துல்லியமான பதில்>' என எழுதவும். "
    "பத்தியில் பதில் இல்லையெனில்: 'பதில் இல்லை.' என மட்டும் எழுதவும், வேறு "
    "எதுவும் சேர்க்க வேண்டாம். விளக்கமோ, கேள்வியை மீண்டும் எழுதுவதோ வேண்டாம்."
)
USER_TMPL = "பத்தி: {paragraph}\n\nகேள்வி: {question}"
ANSWER_RE = re.compile(r"^பதில்\s*[:：]\s*(.*)$", re.S)
PAD_ID = None
CTX_LIMIT = 131072 - GREEDY_MAX_NEW_TOKENS - 64


def parse_answer(text):
    text = re.sub(r"\s+", " ", str(text).strip())
    if not text:
        return "FORMAT_VIOLATION", "FORMAT_VIOLATION"
    compact = re.sub(r"[\s.。！!,，]+", "", text)
    if compact == "பதில்இல்லை":
        return "ABSTAIN", "ABSTAIN"
    match = ANSWER_RE.match(text)
    if not match:
        return "FORMAT_VIOLATION", "FORMAT_VIOLATION"
    content = match.group(1).strip()
    if not content:
        return "FORMAT_VIOLATION", "FORMAT_VIOLATION"
    compact = re.sub(r"[\s.。！!,，]+", "", content)
    if compact in ("இல்லை", "பதில்இல்லை"):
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
        print("checkpoint columns: [] (file does not exist)", flush=True)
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
        print("checkpoint columns:", sorted(records[0].keys()), flush=True)
    else:
        print("checkpoint columns: []", flush=True)
    if malformed:
        temporary = path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as file:
            file.write("\n".join(good_lines) + "\n")
        os.replace(temporary, path)
        print(f"discarded malformed checkpoint lines: {malformed}", flush=True)
    return records


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def prepare(paragraph, question, tokenizer, model):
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
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    return paragraph, inputs, prompt_tokens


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
    n_tokens = int(sequence.shape[0])
    raw = tokenizer.decode(sequence, skip_special_tokens=True).strip()
    raw = re.sub(r"\s{2,}", " ", raw)
    result = emit_output(raw, GREEDY_MAX_NEW_TOKENS)
    result["n_tokens"] = n_tokens
    result["truncated"] = n_tokens >= GREEDY_MAX_NEW_TOKENS

    transition_scores = model.compute_transition_scores(
        output.sequences, output.scores, normalize_logits=True)
    token_scores = transition_scores[0][:n_tokens]
    valid_tokens = sequence != PAD_ID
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
        raw = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        raw = re.sub(r"\s{2,}", " ", raw)
        item = emit_output(raw, SAMPLED_MAX_NEW_TOKENS)
        item["n_tokens"] = int(tokens.shape[0])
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
    passage_words = record["retrieved_passage"].split()
    answer_words = answer.split()
    passage_prefixes = {word[:4] for word in passage_words if len(word) >= 3}
    candidates = [word for word in answer_words if len(word) >= 3]
    overlap = (float(np.mean([
        word[:4] in passage_prefixes for word in candidates
    ])) if candidates else 0.0)
    return {
        "top1_score": float(record["top1_score"]),
        "score_margin": float(record["score_margin"]),
        "greedy_mean_logprob": record["greedy"]["mean_logprob"],
        "greedy_min_logprob": record["greedy"]["min_logprob"],
        "greedy_n_tokens": int(record["greedy"]["greedy_n_tokens"]),
        "truncated": int(bool(record["greedy"]["truncated"])),
        "ovl_frac": overlap,
        "ans_n_words": len(answer_words),
    }


def load_generator():
    global PAD_ID

    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN is required for the gated generator")
    tokenizer = AutoTokenizer.from_pretrained(GENERATOR_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    PAD_ID = tokenizer.pad_token_id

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


def main():
    print("Tanglish generation; answer content is not logged.", flush=True)
    csv_df = pd.read_csv(CSV_PATH)
    print("tanglish_set.csv columns:", list(csv_df.columns), flush=True)
    required_columns(csv_df, [
        "id", "question_mixed", "question_roman", "status",
    ], "tanglish_set.csv")
    usable = csv_df[csv_df["status"].isin(VALID_STATUSES)].copy()
    if len(usable) != 94:
        raise ValueError(f"Expected 94 usable rows, found {len(usable)}")

    source = pd.read_parquet(SOURCE_PATH)
    print("tanglish_source_full.parquet columns:",
          list(source.columns), flush=True)
    required_columns(source, [
        "id", "gold_answer", "gold_wiki_id", "hit_at_1",
    ], "tanglish_source_full.parquet")
    source = source[["id", "gold_answer", "gold_wiki_id", "hit_at_1"]]
    joined = usable.merge(
        source, on="id", how="left", validate="one_to_one")
    if joined[["gold_answer", "gold_wiki_id", "hit_at_1"]].isna().any().any():
        raise ValueError("The Tanglish source join contains missing gold fields")

    id_map = pd.read_parquet(MAP_PATH)
    print("corpus_id_map.parquet columns:", list(id_map.columns), flush=True)
    required_columns(id_map, ["row_idx", "wiki_id"], "corpus_id_map.parquet")
    if not np.array_equal(
            id_map["row_idx"].to_numpy(),
            np.arange(len(id_map), dtype=id_map["row_idx"].dtype)):
        raise ValueError("Corpus row_idx is not contiguous and index-aligned")

    corpus = pd.read_parquet(CORPUS_PATH)
    print("retrieval_corpus.parquet columns:",
          list(corpus.columns), flush=True)
    required_columns(corpus, ["wiki_id", "paragraph"],
                     "retrieval_corpus.parquet")
    if corpus["wiki_id"].duplicated().any():
        raise ValueError("retrieval_corpus.parquet has duplicate wiki_id values")
    passage_by_wiki = dict(zip(
        corpus["wiki_id"].astype(str),
        corpus["paragraph"].astype(str)))
    row_to_wiki = id_map["wiki_id"].astype(str).to_numpy()
    index = faiss.read_index(INDEX_PATH)
    if index.ntotal != len(id_map):
        raise ValueError("FAISS index size does not match the corpus id map")
    print(f"FAISS index loaded: {index.ntotal} vectors", flush=True)

    work = []
    for variant in VARIANTS:
        question_column = f"question_{variant}"
        required_columns(joined, [question_column], "joined Tanglish data")
        for _, row in joined.iterrows():
            question = row[question_column]
            if pd.isna(question):
                raise ValueError(
                    f"Missing {question_column} for id {row['id']}")
            work.append({
                "id": int(row["id"]),
                "variant": variant,
                "question": str(question),
                "gold_answer": str(row["gold_answer"]),
                "gold_wiki_id": str(row["gold_wiki_id"]),
                "hit_at_1": int(row["hit_at_1"]),
            })

    retrieval_model = SentenceTransformer(E5_NAME, device="cpu")
    retrieval_model.max_seq_length = MAX_SEQ_LEN
    query_texts = [QUERY_PREFIX + item["question"] for item in work]
    embeddings = retrieval_model.encode(
        query_texts, batch_size=32, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=False,
    ).astype("float32")
    del retrieval_model
    gc.collect()
    if embeddings.shape[1] != index.d:
        raise ValueError(
            f"Embedding dimension {embeddings.shape[1]} != FAISS {index.d}")
    scores, row_ids = index.search(embeddings, 2)
    del embeddings

    for item, item_scores, item_rows in zip(work, scores, row_ids):
        top_row = int(item_rows[0])
        if top_row < 0:
            raise ValueError(f"No retrieved passage for id {item['id']}")
        wiki_id = str(row_to_wiki[top_row])
        if wiki_id not in passage_by_wiki:
            raise ValueError(f"Retrieved wiki_id absent from corpus: {wiki_id}")
        item.update({
            "top1_score": float(item_scores[0]),
            "score_margin": float(item_scores[0] - item_scores[1]),
            "retrieved_wiki_id": wiki_id,
            "retrieved_passage": passage_by_wiki[wiki_id],
            "is_context_correct": wiki_id == item["gold_wiki_id"],
        })

    prior = read_checkpoint(JSONL_PATH)
    done = {(int(record["id"]), record["variant"]) for record in prior}
    pending = [
        item for item in work
        if (item["id"], item["variant"]) not in done
    ]
    print(f"pairs already complete: {len(done)}; remaining: {len(pending)}",
          flush=True)
    if not pending:
        return

    model, tokenizer = load_generator()
    started = time.time()
    session_done = 0
    for position, item in enumerate(pending, start=1):
        passage, inputs, prompt_tokens = prepare(
            item["retrieved_passage"], item["question"], tokenizer, model)
        item["retrieved_passage"] = passage
        greedy = run_greedy(inputs, prompt_tokens, model, tokenizer)
        sampled = run_sampled(inputs, prompt_tokens, model, tokenizer)
        record = dict(item)
        record.update({
            "prompt_format": "chat_template_structured",
            "system_message": SYSTEM_MSG,
            "user_template": USER_TMPL,
            "n_prompt_tokens": prompt_tokens,
            "greedy": greedy,
            "sampled": sampled,
        })
        record.update(detector_features(record))
        append_jsonl(JSONL_PATH, record)
        done.add((item["id"], item["variant"]))
        session_done += 1

        if position % 10 == 0 or position == len(pending):
            elapsed = time.time() - started
            per_item = elapsed / session_done
            eta = per_item * (len(pending) - position)
            print(
                f"progress {position}/{len(pending)}; "
                f"elapsed={elapsed / 60:.1f} min; ETA={eta / 60:.1f} min",
                flush=True)


if __name__ == "__main__":
    main()
