"""Generate ten sampled answers per selected Step 4 item for semantic entropy."""

import ctypes
import gc
import json
import os
import re
import sys
import time

import pandas as pd
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

LABELS_PATH = os.path.join("data", "processed", "labels_judge1.parquet")
GENERATIONS_PATH = os.path.join(
    "data", "processed", "step4_generations.jsonl")
SAMPLE_PATH = os.path.join("data", "processed", "step4_sample.parquet")
JSONL_PATH = os.path.join("data", "processed", "se_samples.jsonl")
GENERATOR_NAME = "meta-llama/Llama-3.1-8B-Instruct"
SEED = 42
N_ITEMS = 150
SAMPLES_PER_ITEM = 10
SAMPLED_MAX_NEW_TOKENS = 120
SAMPLED_TEMP = 1.0
SAMPLED_TOP_P = 0.95
SAMPLED_N_SEQ = 5
REP_PENALTY = 1.1
STOP_STRINGS = None
GREEDY_MAX_NEW_TOKENS = 220
PAD_ID = None
CTX_LIMIT = 131072 - GREEDY_MAX_NEW_TOKENS - 64
SYSTEM_MSG = (
    "கொடுக்கப்பட்ட பத்தியைப் பயன்படுத்தி கேள்விக்கு பதிலளிக்கவும். இரண்டு "
    "வடிவங்களில் ஒன்றில் மட்டும் பதிலளிக்கவும், வேறு எதுவும் எழுத வேண்டாம்: "
    "பத்தியில் பதில் இருந்தால்: 'பதில்: <துல்லியமான பதில்>' என எழுதவும். "
    "பத்தியில் பதில் இல்லையெனில்: 'பதில் இல்லை.' என மட்டும் எழுதவும், வேறு "
    "எதுவும் சேர்க்க வேண்டாம். விளக்கமோ, கேள்வியை மீண்டும் எழுதுவதோ வேண்டாம்."
)
USER_TMPL = "பத்தி: {paragraph}\n\nகேள்வி: {question}"
ANSWER_RE = re.compile(r"^பதில்\s*[:：]\s*(.*)$", re.S)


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


def read_checkpoint(path):
    if not os.path.exists(path):
        print("se_samples.jsonl columns: [] (file does not exist)", flush=True)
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
        print("se_samples.jsonl columns:",
              sorted(records[0].keys()), flush=True)
    else:
        print("se_samples.jsonl columns: []", flush=True)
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


def required_columns(frame, required, label):
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")


def read_generation_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}") from exc
            records.append(record)
    if records:
        print("step4_generations.jsonl columns:",
              sorted(records[0].keys()), flush=True)
    else:
        print("step4_generations.jsonl columns: []", flush=True)
    return records


def generate_call(inputs, prompt_tokens, model, tokenizer):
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
    raw_outputs = []
    parsed_answers = []
    parse_classes = []
    token_counts = []
    for sequence in output:
        generated = sequence[prompt_tokens:]
        valid = generated != PAD_ID
        token_ids = generated[valid]
        raw = tokenizer.decode(
            token_ids, skip_special_tokens=True).strip()
        raw = re.sub(r"\s{2,}", " ", raw)
        parsed, parse_class = parse_answer(raw)
        raw_outputs.append(raw)
        parsed_answers.append(parsed)
        parse_classes.append(parse_class)
        token_counts.append(int(valid.sum().item()))
    return raw_outputs, parsed_answers, parse_classes, token_counts


def main():
    labels = pd.read_parquet(LABELS_PATH)
    print("labels_judge1.parquet columns:",
          list(labels.columns), flush=True)
    required_columns(labels, ["id", "abstained"], "labels_judge1.parquet")
    if labels["id"].duplicated().any():
        raise ValueError("labels_judge1.parquet has duplicate ids")
    answered = labels[~labels["abstained"]].copy()
    if len(answered) != 287:
        raise ValueError(f"Expected 287 answered labels, found {len(answered)}")
    selected = answered.sample(n=N_ITEMS, random_state=SEED).copy()
    selected["id"] = selected["id"].astype(int)

    sample = pd.read_parquet(SAMPLE_PATH)
    print("step4_sample.parquet columns:",
          list(sample.columns), flush=True)
    required_columns(sample, ["sample_id"], "step4_sample.parquet")
    if sample["sample_id"].duplicated().any():
        raise ValueError("step4_sample.parquet has duplicate sample_id values")
    selected = selected.merge(
        sample[["sample_id"]],
        left_on="id",
        right_on="sample_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if (selected["_merge"] != "both").any():
        raise ValueError("Selected labels are missing from step4_sample.parquet")
    selected = selected.drop(columns=["_merge"])

    generations = read_generation_jsonl(GENERATIONS_PATH)
    required_gen = {
        "sample_id", "question", "retrieved_passage", "is_probe",
    }
    if generations:
        missing = sorted(required_gen - set(generations[0]))
        if missing:
            raise ValueError(
                f"step4_generations.jsonl missing fields: {missing}")
    generation_frame = pd.DataFrame([
        {
            "sample_id": int(record["sample_id"]),
            "question": str(record["question"]),
            "retrieved_passage": str(record["retrieved_passage"]),
            "is_probe": bool(record["is_probe"]),
        }
        for record in generations
    ])
    if generation_frame["sample_id"].duplicated().any():
        raise ValueError("step4_generations.jsonl has duplicate sample_id values")
    selected = selected.merge(
        generation_frame,
        on="sample_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if (selected["_merge"] != "both").any():
        raise ValueError(
            "Selected labels are missing from step4_generations.jsonl")
    selected = selected.drop(columns=["_merge"])
    if selected["is_probe"].any():
        raise ValueError("A selected label points to a probe generation")
    if len(selected) != N_ITEMS:
        raise ValueError(f"Expected 150 joined items, found {len(selected)}")

    prior = read_checkpoint(JSONL_PATH)
    done = {int(record["sample_id"]) for record in prior}
    pending = [
        row for row in selected.to_dict("records")
        if int(row["sample_id"]) not in done
    ]
    print(
        f"selected={len(selected)}; completed={len(done)}; "
        f"remaining={len(pending)}",
        flush=True,
    )
    if not pending:
        return

    model, tokenizer = load_generator()
    started = time.perf_counter()
    for position, row in enumerate(pending, start=1):
        sample_id = int(row["sample_id"])
        _, inputs, prompt_tokens = prepare(
            str(row["retrieved_passage"]),
            str(row["question"]),
            tokenizer,
            model,
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        call_seconds = []
        all_raw = []
        all_parsed = []
        all_classes = []
        all_token_counts = []
        for _ in range(2):
            call_started = time.perf_counter()
            raw, parsed, classes, counts = generate_call(
                inputs, prompt_tokens, model, tokenizer)
            call_seconds.append(time.perf_counter() - call_started)
            all_raw.extend(raw)
            all_parsed.extend(parsed)
            all_classes.extend(classes)
            all_token_counts.extend(counts)
        if len(all_raw) != SAMPLES_PER_ITEM:
            raise ValueError(
                f"Expected ten outputs for sample_id {sample_id}")
        sampling_seconds = float(sum(call_seconds))
        peak_memory = (
            int(torch.cuda.max_memory_allocated())
            if torch.cuda.is_available()
            else 0
        )
        append_jsonl(JSONL_PATH, {
            "sample_id": sample_id,
            "question": str(row["question"]),
            "raw_outputs": all_raw,
            "parsed_answers": all_parsed,
            "parse_classes": all_classes,
            "token_counts": all_token_counts,
            "call_seconds": call_seconds,
            "sampling_seconds": sampling_seconds,
            "peak_gpu_memory_bytes": peak_memory,
        })

        if position % 10 == 0 or position == len(pending):
            elapsed = time.perf_counter() - started
            rate = elapsed / position
            eta = rate * (len(pending) - position)
            print(
                f"progress {position}/{len(pending)}; "
                f"elapsed={elapsed / 60:.1f} min; ETA={eta / 60:.1f} min",
                flush=True,
            )


if __name__ == "__main__":
    main()
