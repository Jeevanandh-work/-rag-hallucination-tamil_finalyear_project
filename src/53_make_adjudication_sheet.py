"""Create a blind adjudication sheet for annotator disagreements."""
import os
import re
from collections import Counter

import numpy as np
import pandas as pd


HEAD_RE = re.compile(r"^=== AUDIT (\d+) \(id=(\d+)\) ===$", re.M)
LABEL_RE = re.compile(r"^LABEL:\s*(.*)$", re.I)
PAIR_RE = re.compile(r"([A-Za-z_]+)\s*=\s*([A-Za-z]*)")
FIELDS = ("QUESTION", "PASSAGE", "GOLD", "ANSWER")
SUPPORTED = ("FULL", "PARTIAL", "NONE", "NA")
CORRECT = ("YES", "PARTIAL", "NO", "NA")
EXPECTED_TOTAL = 46

DATASETS = (
    {
        "name": "Tamil",
        "count": 60,
        "annotator1_sheet": os.path.join(
            "data", "labeling", "audit", "audit_sheet.txt"),
        "annotator1_scored": os.path.join(
            "data", "labeling", "audit", "audit_scored.parquet"),
        "annotator2_sheet": os.path.join(
            "data", "labeling", "audit_annotator2", "tamil_filled.txt"),
    },
    {
        "name": "Tanglish",
        "count": 40,
        "annotator1_sheet": os.path.join(
            "data", "labeling_tanglish", "audit", "audit_sheet.txt"),
        "annotator2_sheet": os.path.join(
            "data", "labeling", "audit_annotator2", "tanglish_filled.txt"),
    },
)
OUT_PATH = os.path.join(
    "data", "labeling", "adjudication", "adjudication_sheet.txt")


def parse_blocks(path, expected_count):
    with open(path, "r", encoding="utf-8") as file:
        text = file.read()
    matches = list(HEAD_RE.finditer(text))
    blocks = []
    for index, match in enumerate(matches):
        end = (matches[index + 1].start()
               if index + 1 < len(matches) else len(text))
        lines = text[match.end():end].splitlines()
        fields = {}
        field_counts = Counter()
        for line in lines:
            for name in FIELDS:
                prefix = f"{name}: "
                if line.startswith(prefix):
                    field_counts[name] += 1
                    fields[name.lower()] = line[len(prefix):]
        if any(field_counts[name] != 1 for name in FIELDS):
            raise ValueError(
                f"{path}: audit_no {match.group(1)} must contain one of "
                "each required text field")
        blocks.append({
            "audit_no": int(match.group(1)),
            "id": int(match.group(2)),
            "fields": fields,
            "lines": lines,
        })
    if len(blocks) != expected_count:
        raise ValueError(
            f"{path}: expected {expected_count} audit blocks, found "
            f"{len(blocks)}")
    return blocks


def parse_label_line(lines):
    label_line = next(
        (line.strip() for line in lines
         if line.strip().upper().startswith("LABEL:")),
        None,
    )
    if label_line is None:
        raise ValueError("missing LABEL line")
    match = LABEL_RE.fullmatch(label_line)
    if not match:
        raise ValueError("malformed LABEL line")
    found_pairs = [
        (key.lower(), value.upper())
        for key, value in PAIR_RE.findall(match.group(1))
    ]
    pairs = dict(found_pairs)
    if len(pairs) != len(found_pairs):
        raise ValueError("duplicate label key")
    if set(pairs) != {"supported", "correct", "abstained"}:
        raise ValueError(
            "LABEL line must contain only supported, correct, abstained")
    if any(not pairs[key] for key in ("supported", "correct", "abstained")):
        raise ValueError("missing label value")

    supported = pairs["supported"]
    correct = pairs["correct"]
    abstained = pairs["abstained"]
    if supported not in SUPPORTED:
        raise ValueError("illegal supported value")
    if correct not in CORRECT:
        raise ValueError("illegal correct value")
    if abstained not in ("YES", "NO"):
        raise ValueError("abstained must be YES or NO")
    if abstained == "YES" and (supported != "NA" or correct != "NA"):
        raise ValueError(
            "abstained=YES requires supported=NA and correct=NA")
    if abstained == "NO" and (supported == "NA" or correct == "NA"):
        raise ValueError("abstained=NO cannot have NA labels")
    return {
        "supported": supported,
        "correct": correct,
        "abstained": abstained,
    }


def validate_blocks(blocks, path):
    seen = set()
    for block in blocks:
        audit_no = block["audit_no"]
        if audit_no in seen:
            raise ValueError(f"{path}: duplicate audit_no {audit_no}")
        seen.add(audit_no)
        if not 1 <= audit_no <= len(blocks):
            raise ValueError(f"{path}: audit_no {audit_no} is out of range")
    if seen != set(range(1, len(blocks) + 1)):
        raise ValueError(f"{path}: audit numbers must be a complete sequence")


def label_records_from_sheet(blocks, path):
    records = []
    for block in blocks:
        try:
            labels = parse_label_line(block["lines"])
        except ValueError as error:
            raise ValueError(
                f"{path}: audit_no {block['audit_no']}: {error}") from error
        records.append({"id": block["id"], **labels})
    return records


def label_records_from_parquet(path, expected_count):
    frame = pd.read_parquet(path)
    required = {
        "id", "human_supported", "human_correct", "human_abstained",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if len(frame) != expected_count or frame["id"].isna().any():
        raise ValueError(f"{path}: expected {expected_count} rows with IDs")

    records = []
    for _, row in frame.iterrows():
        abstained = row["human_abstained"]
        if not isinstance(abstained, (bool, np.bool_)):
            raise ValueError(f"{path}: human_abstained must be boolean")
        supported = str(row["human_supported"])
        correct = str(row["human_correct"])
        abstained_label = "YES" if bool(abstained) else "NO"
        if supported not in SUPPORTED or correct not in CORRECT:
            raise ValueError(f"{path}: invalid human label")
        if (abstained_label == "YES"
                and (supported != "NA" or correct != "NA")):
            raise ValueError(f"{path}: inconsistent human abstention labels")
        if (abstained_label == "NO"
                and (supported == "NA" or correct == "NA")):
            raise ValueError(f"{path}: inconsistent human abstention labels")
        records.append({
            "id": int(row["id"]),
            "supported": supported,
            "correct": correct,
            "abstained": abstained_label,
        })
    return records


def group_by_id(records):
    grouped = {}
    for record in records:
        grouped.setdefault(int(record["id"]), []).append(record)
    return grouped


def labels_sort_key(record):
    return (
        record["supported"], record["correct"],
        record["abstained"] == "YES",
    )


def text_sort_key(block):
    return tuple(block["fields"][name.lower()] for name in FIELDS)


def validate_texts_and_ids(config, a1_blocks, a2_blocks, a1, a2):
    a1_text = group_by_id(a1_blocks)
    a2_text = group_by_id(a2_blocks)
    a1_labels = group_by_id(a1)
    a2_labels = group_by_id(a2)
    if (set(a1_text) != set(a2_text)
            or set(a1_labels) != set(a2_labels)
            or set(a1_text) != set(a1_labels)):
        raise ValueError(f"{config['name']}: item IDs do not match")

    for item_id in a1_text:
        a1_rows = a1_text[item_id]
        a2_rows = a2_text[item_id]
        if (len(a1_rows) != len(a2_rows)
                or len(a1_rows) != len(a1_labels[item_id])
                or len(a2_rows) != len(a2_labels[item_id])):
            raise ValueError(
                f"{config['name']}: item ID {item_id} has mismatched counts")
        if Counter(map(text_sort_key, a1_rows)) != Counter(
                map(text_sort_key, a2_rows)):
            raise ValueError(
                f"{config['name']}: displayed text differs for item ID "
                f"{item_id}")
    return a2_text, a1_labels, a2_labels


def build_dataset_disagreements(config):
    a1_blocks = parse_blocks(
        config["annotator1_sheet"], config["count"])
    a2_blocks = parse_blocks(
        config["annotator2_sheet"], config["count"])
    validate_blocks(a1_blocks, config["annotator1_sheet"])
    validate_blocks(a2_blocks, config["annotator2_sheet"])

    if "annotator1_scored" in config:
        a1 = label_records_from_parquet(
            config["annotator1_scored"], config["count"])
    else:
        a1 = label_records_from_sheet(
            a1_blocks, config["annotator1_sheet"])
    a2 = label_records_from_sheet(a2_blocks, config["annotator2_sheet"])
    text_by_id, a1_by_id, a2_by_id = validate_texts_and_ids(
        config, a1_blocks, a2_blocks, a1, a2)

    disagreements = []
    for item_id in sorted(text_by_id):
        text_rows = sorted(text_by_id[item_id], key=text_sort_key)
        a1_rows = sorted(a1_by_id[item_id], key=labels_sort_key)
        a2_rows = sorted(a2_by_id[item_id], key=labels_sort_key)
        for text, labels1, labels2 in zip(text_rows, a1_rows, a2_rows):
            if any(labels1[key] != labels2[key]
                   for key in ("abstained", "supported", "correct")):
                disagreements.append({
                    "dataset": config["name"],
                    "id": item_id,
                    "fields": text["fields"],
                    "a1": labels1,
                    "a2": labels2,
                })
    return disagreements


def format_item(index, item):
    fields = item["fields"]
    a1 = item["a1"]
    a2 = item["a2"]
    return "\n".join((
        f"=== ADJ {index} ({item['dataset']} id={item['id']}) ===",
        f"QUESTION: {fields['question']}",
        f"PASSAGE: {fields['passage']}",
        f"GOLD: {fields['gold']}",
        f"ANSWER: {fields['answer']}",
        (f"A1: supported={a1['supported']} correct={a1['correct']} "
         f"abstained={a1['abstained']}"),
        (f"A2: supported={a2['supported']} correct={a2['correct']} "
         f"abstained={a2['abstained']}"),
        "FINAL: supported= correct= abstained=",
    ))


def main():
    if os.path.exists(OUT_PATH):
        raise FileExistsError(f"Refusing to overwrite {OUT_PATH}")

    disagreements = []
    counts = {}
    for config in DATASETS:
        dataset_items = build_dataset_disagreements(config)
        counts[config["name"]] = len(dataset_items)
        disagreements.extend(dataset_items)
    if len(disagreements) != EXPECTED_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL} total disagreements, found "
            f"{len(disagreements)}")

    output = "\n\n".join(
        format_item(index, item)
        for index, item in enumerate(disagreements, start=1)
    ) + "\n"
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "x", encoding="utf-8", newline="\n") as file:
        file.write(output)

    for config in DATASETS:
        print(f"{config['name']}: {counts[config['name']]}")
    print(f"Total: {len(disagreements)}")


if __name__ == "__main__":
    main()
