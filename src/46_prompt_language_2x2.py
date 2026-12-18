"""Run a greedy instruction-language x content-language 2x2 experiment."""
import ctypes
import gc
import json
import math
import os
import random
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter

import pandas as pd
import torch
from scipy.stats import binomtest, fisher_exact
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

GENERATOR_NAME = "meta-llama/Llama-3.1-8B-Instruct"
GREEDY_MAX_NEW_TOKENS = 220
REP_PENALTY = 1.1
STOP_STRINGS = None
CTX_LIMIT = 131072 - GREEDY_MAX_NEW_TOKENS - 64
PAD_ID = None

TAMIL_SYSTEM_MSG = (
    "கொடுக்கப்பட்ட பத்தியைப் பயன்படுத்தி கேள்விக்கு பதிலளிக்கவும். இரண்டு "
    "வடிவங்களில் ஒன்றில் மட்டும் பதிலளிக்கவும், வேறு எதுவும் எழுத வேண்டாம்: "
    "பத்தியில் பதில் இருந்தால்: 'பதில்: <துல்லியமான பதில்>' என எழுதவும். "
    "பத்தியில் பதில் இல்லையெனில்: 'பதில் இல்லை.' என மட்டும் எழுதவும், வேறு "
    "எதுவும் சேர்க்க வேண்டாம். விளக்கமோ, கேள்வியை மீண்டும் எழுதுவதோ வேண்டாம்."
)
TAMIL_USER_TMPL = "பத்தி: {paragraph}\n\nகேள்வி: {question}"
ENGLISH_SYSTEM_MSG = (
    "Answer the question using the given passage. Respond in exactly one "
    "of two formats and write nothing else: if the passage contains the "
    "answer, write 'Answer: <precise answer>'. If the passage does not "
    "contain the answer, write only 'No answer.' Do not add explanations "
    "and do not restate the question."
)
ENGLISH_USER_TMPL = "Passage: {paragraph}\n\nQuestion: {question}"
SYSTEM_MSG = TAMIL_SYSTEM_MSG
USER_TMPL = TAMIL_USER_TMPL
PARSE_CLASSES = ("ABSTAIN", "ANSWER", "FORMAT_VIOLATION")

TAMIL_LABELS_PATH = os.path.join("data", "processed", "labels_judge1.parquet")
TAMIL_GENERATIONS_PATH = os.path.join(
    "data", "processed", "step4_generations.jsonl")
ENGLISH_GENERATIONS_PATH = os.path.join(
    "data", "processed_en", "english_generations.jsonl")
ENGLISH_LABELS_PATH = os.path.join(
    "data", "processed_en", "labels_english_judge1.parquet")
OUTPUT_PATH = os.path.join("data", "processed", "prompt_2x2.jsonl")
SUMMARY_PATH = os.path.join("logs", "step15_prompt_2x2.md")
N_TAMIL_ITEMS = 150
SEED = 42


def parse_answer(text):
    text = " ".join(str(text).strip().split())
    if text.casefold() == "no answer." or text == "பதில் இல்லை.":
        return "ABSTAIN", "ABSTAIN"

    match = re.match(r"^(Answer:|பதில்:)(.*)$", text, flags=re.I)
    if not match:
        return "FORMAT_VIOLATION", "FORMAT_VIOLATION"

    answer = match.group(2).strip()
    if answer.casefold() in ("no answer", "no answer.") or answer in (
            "பதில் இல்லை", "பதில் இல்லை."):
        return "ABSTAIN", "ABSTAIN"
    if not answer:
        return "FORMAT_VIOLATION", "FORMAT_VIOLATION"
    return answer, "ANSWER"


def script_share(text):
    tamil_letters = 0
    latin_letters = 0
    for char in str(text):
        if not unicodedata.category(char).startswith("L"):
            continue
        if "\u0b80" <= char <= "\u0bff":
            tamil_letters += 1
        elif unicodedata.name(char, "").startswith("LATIN "):
            latin_letters += 1
    total = tamil_letters + latin_letters
    return None if total == 0 else tamil_letters / total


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


def read_jsonl(path, label):
    records = []
    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {label} at line {line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{label} line {line_number} is not an object")
            records.append(record)

    columns = sorted({key for record in records for key in record})
    print(f"{label} columns: {columns}", flush=True)
    greedy_columns = sorted({
        key for record in records
        if isinstance(record.get("greedy"), dict)
        for key in record["greedy"]
    })
    if greedy_columns:
        print(f"{label} greedy columns: {greedy_columns}", flush=True)
    return records


def read_checkpoint(path):
    if not os.path.exists(path):
        print("prompt_2x2.jsonl columns: [] (file does not exist)", flush=True)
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
            if not isinstance(record, dict):
                malformed += 1
                continue
            records.append(record)
            good_lines.append(text)

    columns = sorted({key for record in records for key in record})
    print(f"prompt_2x2.jsonl columns: {columns}", flush=True)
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
    return inputs, prompt_tokens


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
    parsed, parse_class = parse_answer(raw)
    result = {
        "raw": raw,
        "parsed": parsed,
        "parse_class": parse_class,
        "n_tokens": n_tokens,
        "truncated": n_tokens >= GREEDY_MAX_NEW_TOKENS,
        "output_script_share": script_share(raw),
    }

    transition_scores = model.compute_transition_scores(
        output.sequences, output.scores, normalize_logits=True)
    token_scores = transition_scores[0][:sequence.shape[0]]
    values = token_scores[valid_tokens]
    if values.numel():
        result["mean_logprob"] = round(float(values.mean()), 6)
        result["min_logprob"] = round(float(values.min()), 6)
    else:
        result["mean_logprob"] = None
        result["min_logprob"] = None
    return result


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


def read_parquet(path, label, required):
    frame = pd.read_parquet(path)
    print(f"{label} columns: {list(frame.columns)}", flush=True)
    required_columns(frame, required, label)
    return frame


def read_generation_map(path, label, id_column, required):
    records = read_jsonl(path, label)
    if not records:
        raise ValueError(f"{label} is empty")
    required_columns(pd.DataFrame(columns=records[0].keys()), required, label)
    by_id = {}
    for row in records:
        required_columns(pd.DataFrame(columns=row.keys()), required, label)
        item_id = int(row[id_column])
        if item_id in by_id:
            raise ValueError(f"{label} has duplicate {id_column}={item_id}")
        greedy = row.get("greedy")
        if not isinstance(greedy, dict):
            raise ValueError(f"{label} has an invalid greedy result")
        required_columns(
            pd.DataFrame(columns=greedy.keys()),
            ["raw", "parse_class", "n_tokens"], f"{label} greedy")
        by_id[item_id] = row
    return records, by_id


def make_item(item_id, row, labels):
    if row.get("question") is None or row.get("retrieved_passage") is None:
        raise ValueError(f"Missing prompt content for item {item_id}")
    if item_id not in labels:
        raise ValueError(f"Missing judge label for item {item_id}")
    return {
        "item_id": int(item_id),
        "question": str(row["question"]),
        "retrieved_passage": str(row["retrieved_passage"]),
        "passage_answers_question": labels[item_id],
    }


def wilson_interval(successes, total, z=1.959963984540054):
    if total == 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = (z * math.sqrt(
        p * (1 - p) / total + z * z / (4 * total * total)
    )) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def rate_with_interval(successes, total):
    if total == 0:
        return "N/A"
    low, high = wilson_interval(successes, total)
    return (
        f"{successes}/{total} ({successes / total:.1%}; "
        f"95% Wilson {low:.1%}-{high:.1%})")


def percentile(values, proportion):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * proportion
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    return (ordered[lower]
            + (ordered[upper] - ordered[lower]) * (position - lower))


def paired_bootstrap_interval(differences, rng, resamples=2000):
    if not differences:
        return None
    size = len(differences)
    estimates = [
        sum(differences[rng.randrange(size)] for _ in range(size)) / size
        for _ in range(resamples)
    ]
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


def normalize_existing(cell, item_id, generation):
    greedy = generation.get("greedy")
    if not isinstance(greedy, dict):
        raise ValueError(f"Existing cell {cell} item {item_id} lacks greedy data")
    parse_class = greedy.get("parse_class")
    if parse_class not in PARSE_CLASSES:
        raise ValueError(
            f"Existing cell {cell} item {item_id} has invalid parse_class")
    raw = greedy.get("raw")
    n_tokens = greedy.get("n_tokens")
    if not isinstance(raw, str) or not isinstance(n_tokens, (int, float)):
        raise ValueError(
            f"Existing cell {cell} item {item_id} lacks raw text or token count")
    return {
        "cell": cell,
        "item_id": int(item_id),
        "parse_class": parse_class,
        "n_tokens": int(n_tokens),
        "output_script_share": script_share(raw),
    }


def summarize(generated_records, tamil_items, english_items,
              tamil_label_map, english_label_map):
    expected = {
        "A": {item["item_id"] for item in tamil_items},
        "B": {item["item_id"] for item in english_items},
    }
    generated_by_key = {}
    for record in generated_records:
        cell = record.get("cell")
        item_id = int(record.get("item_id", -1))
        key = (cell, item_id)
        if cell not in expected or item_id not in expected[cell]:
            raise ValueError("Checkpoint contains an out-of-scope item")
        if key in generated_by_key:
            raise ValueError("Checkpoint contains duplicate cell/item records")
        if record.get("parse_class") not in PARSE_CLASSES:
            raise ValueError("Checkpoint contains an invalid parse class")
        if not isinstance(record.get("n_tokens"), (int, float)):
            raise ValueError("Checkpoint record lacks n_tokens")
        generated_by_key[key] = record

    for cell, ids in expected.items():
        present = {item_id for saved_cell, item_id in generated_by_key
                   if saved_cell == cell}
        if present != ids:
            raise ValueError(
                f"Cell {cell} is incomplete: {len(present)}/{len(ids)} items")

    cells = {
        "A": (
            "Tamil content / English instruction",
            [generated_by_key[("A", item_id)] for item_id in sorted(expected["A"])],
            tamil_label_map,
        ),
        "B": (
            "English content / Tamil instruction",
            [generated_by_key[("B", item_id)] for item_id in sorted(expected["B"])],
            english_label_map,
        ),
        "C": (
            "Tamil content / Tamil instruction (existing)",
            [normalize_existing("C", item["item_id"],
                                item["source_generation"])
             for item in tamil_items],
            tamil_label_map,
        ),
        "D": (
            "English content / English instruction (existing)",
            [normalize_existing("D", item["item_id"],
                                item["source_generation"])
             for item in english_items],
            english_label_map,
        ),
    }

    lines = [
        "# Step 15: Prompt language 2x2",
        "",
        "Shares are shown with 95% Wilson intervals. Tamil-script output means "
        "Tamil letters exceed Latin letters in the output; `output_script_share` "
        "is Tamil letters divided by Tamil plus Latin letters.",
        "",
        "| Cell | n | ABSTAIN | ANSWER | FORMAT_VIOLATION | Mean tokens | Tamil-script outputs | Abstain if passage YES | Abstain if passage NO |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell, (description, records, label_map) in cells.items():
        n = len(records)
        classes = Counter(record["parse_class"] for record in records)
        tokens = [int(record["n_tokens"]) for record in records]
        tamil_outputs = sum(
            record.get("output_script_share") is not None
            and record["output_script_share"] > 0.5
            for record in records)
        split_counts = {}
        for answer in ("YES", "NO"):
            group = [
                record for record in records
                if label_map.get(int(record["item_id"])) == answer
            ]
            split_counts[answer] = (
                sum(record["parse_class"] == "ABSTAIN" for record in group),
                len(group))
        lines.append(
            f"| {cell}: {description} | {n} | "
            f"{rate_with_interval(classes['ABSTAIN'], n)} | "
            f"{rate_with_interval(classes['ANSWER'], n)} | "
            f"{rate_with_interval(classes['FORMAT_VIOLATION'], n)} | "
            f"{statistics.fmean(tokens):.2f} | "
            f"{rate_with_interval(tamil_outputs, n)} | "
            f"{rate_with_interval(*split_counts['YES'])} | "
            f"{rate_with_interval(*split_counts['NO'])} |")
    lines.extend([
        "",
        "Cell A is the seed-42 Tamil-content sample under the English prompt; "
        "Cell B is the English-content set under the Tamil prompt. Cells C and "
        "D use the stored greedy outputs on those same respective item sets.",
        "",
    ])

    instruction_pairs = (
        ("A-C (Tamil items)", cells["A"][1], cells["C"][1],
         tamil_label_map),
        ("B-D (English items)", cells["B"][1], cells["D"][1],
         english_label_map),
    )
    rng = random.Random(42)
    lines.extend([
        "## Instruction-language effect (paired on identical items)",
        "",
        "Differences are first instruction minus second instruction: A-C and "
        "B-D. The 2x2 counts are first/second abstention states; the paired "
        "bootstrap uses 2,000 resamples with seed 42.",
        "",
        "| Pair / passage label | n | Both abstain | First only abstains | Second only abstains | Neither abstains | Concordant | Discordant | First rate | Second rate | Difference (95% paired bootstrap CI) | Exact McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for pair_name, first_records, second_records, label_map in instruction_pairs:
        first_by_id = {int(row["item_id"]): row for row in first_records}
        second_by_id = {int(row["item_id"]): row for row in second_records}
        if set(first_by_id) != set(second_by_id):
            raise ValueError(f"{pair_name} does not contain paired item IDs")
        for passage_label in ("ALL", "NO", "YES"):
            paired = []
            for item_id in first_by_id:
                context_label = label_map.get(item_id)
                if passage_label != "ALL" and context_label != passage_label:
                    continue
                paired.append((
                    first_by_id[item_id]["parse_class"] == "ABSTAIN",
                    second_by_id[item_id]["parse_class"] == "ABSTAIN",
                ))
            n = len(paired)
            both = sum(first and second for first, second in paired)
            first_only = sum(first and not second for first, second in paired)
            second_only = sum(not first and second for first, second in paired)
            neither = sum(not first and not second for first, second in paired)
            concordant = both + neither
            discordant = first_only + second_only
            first_rate = sum(first for first, _ in paired) / n if n else 0.0
            second_rate = sum(second for _, second in paired) / n if n else 0.0
            differences = [
                float(first) - float(second) for first, second in paired
            ]
            interval = paired_bootstrap_interval(differences, rng)
            first_rate_text = f"{first_rate:.1%}" if n else "N/A"
            second_rate_text = f"{second_rate:.1%}" if n else "N/A"
            if interval is None:
                difference_text = "N/A"
            else:
                difference_text = (
                    f"{first_rate - second_rate:+.1%} "
                    f"[{interval[0]:+.1%}, {interval[1]:+.1%}]")
            mcnemar_p = (
                float(binomtest(first_only, n=discordant, p=0.5).pvalue)
                if discordant else 1.0
            )
            lines.append(
                f"| {pair_name} / {passage_label} | {n} | {both} | "
                f"{first_only} | {second_only} | {neither} | {concordant} | "
                f"{discordant} | {first_rate_text} | {second_rate_text} | "
                f"{difference_text} | {mcnemar_p:.6g} |")
    lines.append("")

    lines.extend([
        "## Content-language effect (own-language instruction)",
        "",
        "Cell C uses Tamil content with Tamil instruction; Cell D uses English "
        "content with English instruction. These item sets differ.",
        "",
        "| passage_answers_question | C Tamil n | C abstention rate (95% Wilson) | D English n | D abstention rate (95% Wilson) | Difference C-D | Fisher exact p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    c_records = cells["C"][1]
    d_records = cells["D"][1]
    for passage_label in ("NO", "YES"):
        c_group = [
            row for row in c_records
            if tamil_label_map.get(int(row["item_id"])) == passage_label
        ]
        d_group = [
            row for row in d_records
            if english_label_map.get(int(row["item_id"])) == passage_label
        ]
        c_abstain = sum(row["parse_class"] == "ABSTAIN" for row in c_group)
        d_abstain = sum(row["parse_class"] == "ABSTAIN" for row in d_group)
        c_rate = c_abstain / len(c_group) if c_group else None
        d_rate = d_abstain / len(d_group) if d_group else None
        difference = (
            f"{100 * (c_rate - d_rate):+.2f} pp"
            if c_rate is not None and d_rate is not None else "N/A"
        )
        fisher_p = (
            float(fisher_exact([
                [c_abstain, len(c_group) - c_abstain],
                [d_abstain, len(d_group) - d_abstain],
            ], alternative="two-sided").pvalue)
            if c_group and d_group else None
        )
        fisher_text = f"{fisher_p:.6g}" if fisher_p is not None else "N/A"
        lines.append(
            f"| {passage_label} | {len(c_group)} | "
            f"{rate_with_interval(c_abstain, len(c_group))} | "
            f"{len(d_group)} | "
            f"{rate_with_interval(d_abstain, len(d_group))} | "
            f"{difference} | {fisher_text} |")
    lines.append("")

    lines.extend([
        "## Additional output checks (Cells A and B)",
        "",
        "Script shares use all outputs as the denominator. Tamil-script means "
        "Tamil letters exceed Latin letters; Latin-only means at least one "
        "Latin letter and no Tamil letters. The final column gives only counts "
        "of non-empty raw strings among FORMAT_VIOLATION outputs.",
        "",
        "| Cell | Tamil-script outputs | Latin-only outputs | Non-empty FORMAT_VIOLATION raw count / total FORMAT_VIOLATION |",
        "|---|---:|---:|---:|",
    ])
    for cell in ("A", "B"):
        records = cells[cell][1]
        n = len(records)
        tamil_only = sum(
            row.get("output_script_share") is not None
            and row["output_script_share"] > 0.5
            for row in records)
        latin_only = sum(
            row.get("output_script_share") == 0.0 for row in records)
        format_rows = [
            row for row in records
            if row["parse_class"] == "FORMAT_VIOLATION"
        ]
        nonempty_format = sum(bool(str(row.get("raw", "")).strip())
                              for row in format_rows)
        format_count = (
            f"{nonempty_format}/{len(format_rows)}"
            if format_rows else "0/0")
        lines.append(
            f"| {cell} | {tamil_only}/{n} ({tamil_only / n:.1%}) | "
            f"{latin_only}/{n} ({latin_only / n:.1%}) | {format_count} |")
    lines.append("")

    report = "\n".join(lines)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        file.write(report)
    print(report, flush=True)


def main():
    global SYSTEM_MSG, USER_TMPL

    print("Reads:", flush=True)
    for path in (
            TAMIL_LABELS_PATH, TAMIL_GENERATIONS_PATH,
            ENGLISH_GENERATIONS_PATH, ENGLISH_LABELS_PATH, OUTPUT_PATH):
        print(f"  {path}", flush=True)
    print("Writes:", OUTPUT_PATH, "and", SUMMARY_PATH, flush=True)

    tamil_labels_frame = read_parquet(
        TAMIL_LABELS_PATH, "labels_judge1.parquet",
        ["id", "passage_answers_question"])
    english_labels_frame = read_parquet(
        ENGLISH_LABELS_PATH, "labels_english_judge1.parquet",
        ["id", "passage_answers_question"])
    if len(tamil_labels_frame) != 500:
        raise ValueError(
            f"Expected 500 Tamil judge rows; found {len(tamil_labels_frame)}")
    if tamil_labels_frame["id"].duplicated().any():
        raise ValueError("Tamil judge labels contain duplicate ids")
    if english_labels_frame["id"].duplicated().any():
        raise ValueError("English judge labels contain duplicate ids")

    tamil_labels = tamil_labels_frame.sample(
        n=N_TAMIL_ITEMS, random_state=SEED).copy()
    tamil_label_map = {
        int(row.id): str(row.passage_answers_question)
        for row in tamil_labels.itertuples(index=False)
    }
    english_label_map = {
        int(row.id): str(row.passage_answers_question)
        for row in english_labels_frame.itertuples(index=False)
    }
    for label_map, label in (
            (tamil_label_map, "Tamil"), (english_label_map, "English")):
        invalid = sorted(set(label_map.values()) - {"YES", "NO"})
        if invalid:
            raise ValueError(f"{label} labels have invalid passage values")

    _, tamil_generation_map = read_generation_map(
        TAMIL_GENERATIONS_PATH, "step4_generations.jsonl", "sample_id",
        ["sample_id", "question", "retrieved_passage", "greedy", "is_probe"])
    _, english_generation_map = read_generation_map(
        ENGLISH_GENERATIONS_PATH, "english_generations.jsonl", "id",
        ["id", "question", "retrieved_passage", "greedy"])

    tamil_items = []
    for item_id in tamil_labels["id"].astype(int).tolist():
        generation = tamil_generation_map.get(item_id)
        if generation is None or generation.get("is_probe") is not False:
            raise ValueError(
                f"Selected Tamil label id {item_id} has no main Step 4 row")
        item = make_item(item_id, generation, tamil_label_map)
        item["source_generation"] = generation
        tamil_items.append(item)
    if len(tamil_items) != N_TAMIL_ITEMS:
        raise ValueError(f"Expected {N_TAMIL_ITEMS} joined Tamil items")

    english_items = []
    for item_id, generation in english_generation_map.items():
        if item_id not in english_label_map:
            raise ValueError(
                f"English generation id {item_id} has no judge label")
        item = make_item(item_id, generation, english_label_map)
        item["source_generation"] = generation
        english_items.append(item)
    if len(english_items) != len(english_label_map):
        raise ValueError(
            "English generations and judge labels do not have matching row counts")
    if len(english_items) != 150:
        raise ValueError(f"Expected 150 English items; found {len(english_items)}")
    prior = read_checkpoint(OUTPUT_PATH)
    required_output = {
        "cell", "item_id", "raw", "parsed", "parse_class", "n_tokens",
        "truncated", "output_script_share",
    }
    seen = set()
    for record in prior:
        required_columns(pd.DataFrame(columns=record.keys()),
                         required_output, "prompt_2x2.jsonl")
        key = (record["cell"], int(record["item_id"]))
        if key in seen:
            raise ValueError("prompt_2x2.jsonl has duplicate cell/item rows")
        seen.add(key)

    expected_ids = {
        "A": {item["item_id"] for item in tamil_items},
        "B": {item["item_id"] for item in english_items},
    }
    for cell, item_id in seen:
        if cell not in expected_ids or item_id not in expected_ids[cell]:
            raise ValueError("prompt_2x2.jsonl contains an out-of-scope item")

    pending = {
        "A": [item for item in tamil_items
              if ("A", item["item_id"]) not in seen],
        "B": [item for item in english_items
              if ("B", item["item_id"]) not in seen],
    }
    pending_count = sum(len(items) for items in pending.values())
    print(
        f"selected: Cell A={len(tamil_items)}, Cell B={len(english_items)}; "
        f"already complete={len(seen)}; remaining={pending_count}",
        flush=True)

    if pending_count:
        model, tokenizer = load_generator()
        started = time.time()
        completed = 0
        for cell, system_msg, user_tmpl in (
                ("A", ENGLISH_SYSTEM_MSG, ENGLISH_USER_TMPL),
                ("B", TAMIL_SYSTEM_MSG, TAMIL_USER_TMPL)):
            SYSTEM_MSG = system_msg
            USER_TMPL = user_tmpl
            cell_items = pending[cell]
            for position, item in enumerate(cell_items, start=1):
                inputs, prompt_tokens = prepare(
                    item["retrieved_passage"], item["question"],
                    tokenizer, model)
                greedy = run_greedy(inputs, prompt_tokens, model, tokenizer)
                record = {
                    "cell": cell,
                    "item_id": item["item_id"],
                    "raw": greedy["raw"],
                    "parsed": greedy["parsed"],
                    "parse_class": greedy["parse_class"],
                    "n_tokens": greedy["n_tokens"],
                    "truncated": greedy["truncated"],
                    "output_script_share": greedy["output_script_share"],
                }
                append_jsonl(OUTPUT_PATH, record)
                prior.append(record)
                seen.add((cell, item["item_id"]))
                completed += 1
                if position % 10 == 0 or position == len(cell_items):
                    elapsed = time.time() - started
                    print(
                        f"Cell {cell} progress {position}/{len(cell_items)}; "
                        f"overall {completed}/{pending_count}; "
                        f"elapsed={elapsed / 60:.1f} min",
                        flush=True)
        del model
        gc.collect()

    summarize(
        prior, tamil_items, english_items, tamil_label_map, english_label_map)


if __name__ == "__main__":
    main()
