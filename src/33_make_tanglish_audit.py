"""Create a blind 40-item Tanglish audit sample (CPU-only)."""
import os
import re

import numpy as np
import pandas as pd


LABELS_PATH = os.path.join(
    "data", "processed", "labels_tanglish_judge1.parquet")
BATCH_DIR = os.path.join("data", "labeling_tanglish", "batches")
AUDIT_DIR = os.path.join("data", "labeling_tanglish", "audit")
SHEET_PATH = os.path.join(AUDIT_DIR, "audit_sheet.txt")
KEY_PATH = os.path.join(AUDIT_DIR, "audit_key.parquet")

SEED = 42
TOTAL = 40
ITEM_RE = re.compile(r"^=== ITEM id=(\d+)_(mixed|roman) ===$", re.M)
FIELD_PREFIX = {
    "QUESTION: ": "question",
    "PASSAGE: ": "passage",
    "GOLD: ": "gold",
    "ANSWER: ": "answer",
}
LABEL_COLUMNS = [
    "passage_answers_question", "abstained", "supported", "correct",
    "incomplete", "off_topic", "rationale",
]
STRATA = [
    ("mixed FULL", 8),
    ("mixed PARTIAL", 6),
    ("mixed NONE / correct YES", 4),
    ("mixed NONE / correct NO", 8),
    ("roman FULL", 4),
    ("roman NONE", 6),
    ("abstained", 2),
]
FORBIDDEN = ("rationale", "FULL", "PARTIAL", "NONE", "stratum")


def parse_batch(path):
    with open(path, "r", encoding="utf-8") as file:
        text = file.read()
    parts = ITEM_RE.split(text)
    if (len(parts) - 1) % 3:
        raise ValueError(f"Unable to parse item blocks in {path}")

    records = {}
    for index in range(1, len(parts), 3):
        item_id = int(parts[index])
        variant = parts[index + 1]
        body = parts[index + 2]
        key = (item_id, variant)
        if key in records:
            raise ValueError(f"Duplicate batch item key: {item_id}_{variant}")
        record = {}
        for line in body.splitlines():
            for prefix, column in FIELD_PREFIX.items():
                if line.startswith(prefix):
                    record[column] = line[len(prefix):]
        missing = sorted(set(FIELD_PREFIX.values()) - set(record))
        if missing:
            raise ValueError(
                f"Batch item {item_id}_{variant} missing fields: {missing}")
        records[key] = record
    return records


def choose_rows(frame, mask, requested, stratum, chosen, seed):
    pool = frame[mask & ~frame.set_index(["id", "variant"]).index.isin(
        chosen.keys())].copy()
    count = min(requested, len(pool))
    selected = pool.sample(n=count, replace=False, random_state=seed)
    for _, row in selected.iterrows():
        chosen[(int(row["id"]), str(row["variant"]))] = stratum
    return len(pool), count


def build_sheet(selected):
    blocks = []
    for _, row in selected.sort_values("audit_no").iterrows():
        blocks.append(
            f"=== AUDIT {int(row['audit_no'])} (id={int(row['id'])}) ===\n"
            f"QUESTION: {row['question']}\n"
            f"PASSAGE: {row['passage']}\n"
            f"GOLD: {row['gold']}\n"
            f"ANSWER: {row['answer']}\n"
            "LABEL: supported= correct= abstained="
        )
    return "\n\n".join(blocks) + "\n"


def main():
    if os.path.exists(SHEET_PATH) or os.path.exists(KEY_PATH):
        raise FileExistsError(
            "Tanglish audit sheet or key already exists; refusing to overwrite")

    labels = pd.read_parquet(LABELS_PATH)
    required = {
        "id", "variant", *LABEL_COLUMNS, "is_context_correct",
        "hit_at_1", "top1_score", "truncated", "hallucinated",
        "hallucinated_strict",
    }
    missing = sorted(required - set(labels.columns))
    if missing:
        raise ValueError(f"Tanglish labels missing columns: {missing}")
    if labels.duplicated(["id", "variant"]).any():
        raise ValueError("Tanglish label data has duplicate id/variant pairs")

    batch_records = {}
    batch_files = sorted(
        name for name in os.listdir(BATCH_DIR)
        if name.startswith("batch_t") and name.endswith(".txt")
    )
    for name in batch_files:
        path = os.path.join(BATCH_DIR, name)
        for key, record in parse_batch(path).items():
            if key in batch_records:
                raise ValueError(f"Duplicate batch item key: {key}")
            batch_records[key] = record

    text_rows = [
        {"id": item_id, "variant": variant, **record}
        for (item_id, variant), record in batch_records.items()
    ]
    text_frame = pd.DataFrame(text_rows)
    if text_frame.duplicated(["id", "variant"]).any():
        raise ValueError("Batch texts contain duplicate id/variant pairs")
    work = labels.merge(
        text_frame, on=["id", "variant"], how="left",
        validate="one_to_one", indicator=True,
    )
    missing_text = int((work["_merge"] != "both").sum())
    if missing_text:
        raise ValueError(f"{missing_text} labels have no matching batch text")
    work = work.drop(columns="_merge")
    if work[["question", "passage", "gold", "answer"]].isna().any().any():
        raise ValueError("Batch text contains missing item fields")

    answered = ~work["abstained"].astype(bool)
    conditions = {
        "mixed FULL": (
            work["variant"].eq("mixed") & work["supported"].eq("FULL")
            & answered
        ),
        "mixed PARTIAL": (
            work["variant"].eq("mixed") & work["supported"].eq("PARTIAL")
            & answered
        ),
        "mixed NONE / correct YES": (
            work["variant"].eq("mixed") & work["supported"].eq("NONE")
            & work["correct"].eq("YES") & answered
        ),
        "mixed NONE / correct NO": (
            work["variant"].eq("mixed") & work["supported"].eq("NONE")
            & work["correct"].eq("NO") & answered
        ),
        "roman FULL": (
            work["variant"].eq("roman") & work["supported"].eq("FULL")
            & answered
        ),
        "roman NONE": (
            work["variant"].eq("roman") & work["supported"].eq("NONE")
            & answered
        ),
        "abstained": work["abstained"].astype(bool),
    }

    chosen = {}
    counts = {}
    for index, (stratum, requested) in enumerate(STRATA):
        available, selected = choose_rows(
            work, conditions[stratum], requested, stratum, chosen,
            SEED + index)
        counts[stratum] = {
            "requested": requested, "available": available,
            "selected": selected,
        }

    top_up_count = 0
    deficit = TOTAL - len(chosen)
    if deficit > 0:
        available, top_up_count = choose_rows(
            work, conditions["mixed NONE / correct NO"], deficit,
            "top-up mixed NONE / correct NO", chosen, SEED + len(STRATA))
        counts["top-up mixed NONE / correct NO"] = {
            "requested": deficit, "available": available,
            "selected": top_up_count,
        }
        deficit -= top_up_count
    if deficit:
        raise ValueError(
            f"Unable to select {TOTAL} audit items; short by {deficit}")

    selected_keys = list(chosen)
    selected = work.set_index(["id", "variant"]).loc[selected_keys].reset_index()
    selected["stratum"] = [
        chosen[(int(row["id"]), str(row["variant"]))]
        for _, row in selected.iterrows()
    ]
    selected = selected.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    selected["audit_no"] = np.arange(1, len(selected) + 1)
    if len(selected) != TOTAL or selected["audit_no"].duplicated().any():
        raise ValueError("Audit selection failed the 40-item integrity check")

    sheet = build_sheet(selected)
    content_without_label_lines = "\n".join(
        line for line in sheet.splitlines()
        if not line.startswith("LABEL:")
    )
    leak_counts = {
        token: content_without_label_lines.count(token)
        for token in FORBIDDEN
    }
    if any(leak_counts.values()):
        raise ValueError(
            "Audit sheet leak check failed for forbidden strings: "
            f"{leak_counts}")

    os.makedirs(AUDIT_DIR, exist_ok=True)
    key_columns = [
        "audit_no", "id", "variant", "stratum", *LABEL_COLUMNS,
        "is_context_correct", "hit_at_1", "top1_score", "truncated",
        "hallucinated", "hallucinated_strict",
    ]
    selected[key_columns].sort_values("audit_no").to_parquet(
        KEY_PATH, index=False)
    with open(SHEET_PATH, "w", encoding="utf-8") as file:
        file.write(sheet)

    print("Tanglish audit sample (seed 42)")
    print(f"Batch files read: {len(batch_files)}")
    print(f"Batch items mapped: {len(batch_records)}")
    print(f"Label rows matched to batch items: {len(work)}")
    print("\nItems per stratum")
    for stratum, _ in STRATA:
        values = counts[stratum]
        print(
            f"  {stratum}: requested={values['requested']}, "
            f"available={values['available']}, selected={values['selected']}")
    if top_up_count:
        values = counts["top-up mixed NONE / correct NO"]
        print(
            "  top-up mixed NONE / correct NO: "
            f"selected={values['selected']}")
    print(f"Total selected: {len(selected)}")
    print(f"Audit sheet: {SHEET_PATH}")
    print(f"Private key: {KEY_PATH} (rows={len(selected)})")
    print("\nForbidden-string checks outside LABEL lines")
    for token, count in leak_counts.items():
        print(f"  {token}: {count}")
    print("Sheet leak check: PASS")


if __name__ == "__main__":
    main()
