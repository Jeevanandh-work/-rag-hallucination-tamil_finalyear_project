"""Validate and merge Tanglish judge labels (CPU-only; no model)."""
import json
import os
import re
import sys
from collections import Counter

import pandas as pd


JUDGE_DIR = os.path.join("data", "labeling_tanglish", "judge_outputs")
BATCH_DIR = os.path.join("data", "labeling_tanglish", "batches")
KEY_PATH = os.path.join("data", "labeling_tanglish", "item_key.parquet")
OUT_PATH = os.path.join(
    "data", "processed", "labels_tanglish_judge1.parquet")

ITEM_RE = re.compile(r"^=== ITEM id=(.*?) ===$", re.M)
ITEM_ID_RE = re.compile(r"^(\d+)_(mixed|roman)$")
FILE_STEM_RE = re.compile(r"^batch_t\d{3}$")
FENCE_START_RE = re.compile(r"\A```(?:json)?[ \t]*\r?\n", re.I)
REQUIRED = (
    "id", "passage_answers_question", "abstained", "supported", "correct",
    "incomplete", "off_topic", "rationale",
)
ENUMS = {
    "passage_answers_question": {"YES", "NO"},
    "supported": {"FULL", "PARTIAL", "NONE", "NA"},
    "correct": {"YES", "PARTIAL", "NO", "NA"},
}
BOOL_FIELDS = ("abstained", "incomplete", "off_topic")
SUPPORTED = ("FULL", "PARTIAL", "NONE")
CORRECT = ("YES", "PARTIAL", "NO")


def strip_fences(raw):
    text = raw.strip()
    text = FENCE_START_RE.sub("", text, count=1)
    if text.endswith("```"):
        text = text[:-3].rstrip()
    return text


def read_expected_ids(stem):
    path = os.path.join(BATCH_DIR, stem + ".txt")
    with open(path, "r", encoding="utf-8") as file:
        return ITEM_RE.findall(file.read())


def validate_file(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    errors = []
    records = []
    expected = None

    if not FILE_STEM_RE.fullmatch(stem):
        errors.append("filename must match batch_tXXX.json")
    try:
        expected = read_expected_ids(stem)
    except OSError as exc:
        errors.append(
            f"unable to read matching batch text ({type(exc).__name__})")
    except UnicodeError:
        errors.append("matching batch text is not valid UTF-8")

    try:
        with open(path, "r", encoding="utf-8-sig") as file:
            raw = file.read()
        items = json.loads(strip_fences(raw))
    except json.JSONDecodeError as exc:
        errors.append(
            f"invalid JSON at line {exc.lineno}, column {exc.colno}")
        return stem, errors, records
    except UnicodeError:
        errors.append("judge file is not valid UTF-8")
        return stem, errors, records
    except OSError as exc:
        errors.append(f"unable to read judge file ({type(exc).__name__})")
        return stem, errors, records

    if not isinstance(items, list):
        errors.append("top-level JSON value must be an array")
        return stem, errors, records

    if expected is not None:
        if len(expected) != len(set(expected)):
            errors.append("matching batch text contains duplicate item ids")
        if len(items) != len(expected):
            errors.append(
                f"item count mismatch: found {len(items)}, "
                f"expected {len(expected)}")

    got_ids = []
    valid_items = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(f"item[{index}] must be a JSON object")
            continue

        missing = [field for field in REQUIRED if field not in item]
        if missing:
            errors.append(f"item[{index}] missing fields: {missing}")

        item_id = item.get("id")
        if not isinstance(item_id, str):
            errors.append(f"item[{index}] id must be a string")
        else:
            got_ids.append(item_id)
            id_match = ITEM_ID_RE.fullmatch(item_id)
            if not id_match:
                errors.append(f"item[{index}] id has an invalid format")

        for field, allowed in ENUMS.items():
            if (field in item
                    and (not isinstance(item[field], str)
                         or item[field] not in allowed)):
                errors.append(f"item[{index}] has invalid {field}")
        for field in BOOL_FIELDS:
            if field in item and not isinstance(item[field], bool):
                errors.append(f"item[{index}] {field} must be a bool")
        if "rationale" in item and not isinstance(item["rationale"], str):
            errors.append(f"item[{index}] rationale must be a string")

        abstained = item.get("abstained")
        supported = item.get("supported")
        correct = item.get("correct")
        if abstained is True:
            if supported != "NA":
                errors.append(
                    f"item[{index}] abstained=true requires supported=NA")
            if correct != "NA":
                errors.append(
                    f"item[{index}] abstained=true requires correct=NA")
        elif abstained is False:
            if supported == "NA":
                errors.append(
                    f"item[{index}] abstained=false cannot have supported=NA")
            if correct == "NA":
                errors.append(
                    f"item[{index}] abstained=false cannot have correct=NA")

        valid_items.append(item)

    duplicate_count = sum(count - 1 for count in Counter(got_ids).values()
                          if count > 1)
    if duplicate_count:
        errors.append(f"duplicate item ids: {duplicate_count}")

    if expected is not None:
        expected_set = set(expected)
        got_set = set(got_ids)
        missing_count = len(expected_set - got_set)
        extra_count = len(got_set - expected_set)
        if missing_count or extra_count:
            errors.append(
                f"item ids do not match batch: missing={missing_count}, "
                f"extra={extra_count}")

    if not errors:
        records = valid_items
    return stem, errors, records


def print_tables(merged):
    for variant in ("mixed", "roman"):
        answered = merged[
            (merged["variant"] == variant) & ~merged["abstained"]]
        table = pd.crosstab(
            answered["supported"], answered["correct"])
        table = table.reindex(
            index=SUPPORTED, columns=CORRECT, fill_value=0)

        answered_count = len(answered)
        assert int(table.to_numpy().sum()) == answered_count, (
            f"{variant} supported/correct total does not match answered rows")
        support_counts = answered["supported"].value_counts()
        correct_counts = answered["correct"].value_counts()
        for label in SUPPORTED:
            assert int(table.loc[label].sum()) == int(
                support_counts.get(label, 0)), (
                    f"{variant} supported row total mismatch for {label}")
        for label in CORRECT:
            assert int(table[label].sum()) == int(
                correct_counts.get(label, 0)), (
                    f"{variant} correct column total mismatch for {label}")

        print(f"\nSupported x correct ({variant}; answered rows n={answered_count})")
        print("              " + "".join(f"{label:>10}" for label in CORRECT)
              + f"{'total':>10}")
        for support in SUPPORTED:
            values = [int(table.loc[support, label]) for label in CORRECT]
            print(f"{support:<14}" + "".join(f"{value:>10}" for value in values)
                  + f"{sum(values):>10}")
        totals = [int(table[label].sum()) for label in CORRECT]
        print(f"{'total':<14}" + "".join(f"{value:>10}" for value in totals)
              + f"{sum(totals):>10}")
        print("  totals asserted")


def print_summary(merged):
    print("\nLabel counts by variant")
    for variant in ("mixed", "roman"):
        rows = merged[merged["variant"] == variant]
        print(
            f"  {variant}: n={len(rows)}, "
            f"supported={rows['supported'].value_counts(dropna=False).to_dict()}, "
            f"correct={rows['correct'].value_counts(dropna=False).to_dict()}, "
            f"abstained={rows['abstained'].value_counts().to_dict()}, "
            f"passage_answers_question="
            f"{rows['passage_answers_question'].value_counts().to_dict()}, "
            f"incomplete={rows['incomplete'].value_counts().to_dict()}, "
            f"off_topic={rows['off_topic'].value_counts().to_dict()}")

    print("\nHallucination rate (abstentions excluded)")
    for variant, rows in merged.groupby("variant", sort=True):
        answered = rows[rows["hallucinated"].notna()]
        rate = (float(answered["hallucinated"].mean())
                if len(answered) else float("nan"))
        print(f"  variant={variant}: n={len(answered)}, rate={rate:.4f}")
    for context, rows in merged.groupby("is_context_correct", sort=True):
        answered = rows[rows["hallucinated"].notna()]
        rate = (float(answered["hallucinated"].mean())
                if len(answered) else float("nan"))
        print(
            f"  is_context_correct={context}: n={len(answered)}, "
            f"rate={rate:.4f}")

    print("\nAbstention rate by variant")
    for variant, rows in merged.groupby("variant", sort=True):
        print(
            f"  {variant}: {rows['abstained'].mean():.4f} "
            f"({int(rows['abstained'].sum())}/{len(rows)})")


def main():
    files = sorted(
        os.path.join(JUDGE_DIR, name)
        for name in os.listdir(JUDGE_DIR)
        if name.startswith("batch_t") and name.endswith(".json")
    )
    print("Tanglish label validation and merge (CPU-only)")
    print(f"judge files found: {len(files)}")

    valid_records = []
    valid_files = []
    failed_files = []
    for path in files:
        stem, errors, records = validate_file(path)
        if errors:
            failed_files.append(stem)
            print(f"\n{stem}: FAIL ({len(errors)} problem(s))")
            for error in errors:
                print(f"  - {error}")
        else:
            valid_files.append(stem)
            valid_records.extend(records)
            print(f"\n{stem}: OK ({len(records)} items)")

    print(f"\nFiles ok: {len(valid_files)} {valid_files}")
    print(f"Files failed: {len(failed_files)} {failed_files}")

    if not valid_records:
        print("Rows merged: 0; no valid judge records to merge.")
        return

    labels = pd.DataFrame(valid_records)
    labels["item_id"] = labels["id"]
    parsed_ids = labels["item_id"].map(
        lambda value: ITEM_ID_RE.fullmatch(value))
    if parsed_ids.isna().any():
        raise ValueError("A validated item id could not be parsed")
    labels["id"] = parsed_ids.map(lambda match: int(match.group(1)))
    labels["variant"] = parsed_ids.map(lambda match: match.group(2))
    labels = labels.drop(columns=["item_id"])

    key = pd.read_parquet(KEY_PATH)
    required_key = {
        "id", "variant", "is_context_correct", "hit_at_1", "top1_score",
        "truncated",
    }
    missing_key = sorted(required_key - set(key.columns))
    if missing_key:
        raise ValueError(f"Tanglish item key missing columns: {missing_key}")
    if key.duplicated(["id", "variant"]).any():
        raise ValueError("Tanglish item key has duplicate id/variant pairs")

    merged = labels.merge(
        key, on=["id", "variant"], how="left", validate="one_to_one",
        indicator=True)
    if (merged["_merge"] != "both").any():
        missing = int((merged["_merge"] != "both").sum())
        raise ValueError(f"{missing} validated label rows did not join to item key")
    merged = merged.drop(columns=["_merge"])

    abstained = merged["abstained"].astype(bool)
    merged["hallucinated"] = pd.array(
        [None if abstain else supported in ("PARTIAL", "NONE")
         for abstain, supported in zip(abstained, merged["supported"])],
        dtype="boolean")
    merged["hallucinated_strict"] = pd.array(
        [None if abstain else supported == "NONE"
         for abstain, supported in zip(abstained, merged["supported"])],
        dtype="boolean")

    output_columns = [
        "id", "variant", "passage_answers_question", "abstained",
        "supported", "correct", "incomplete", "off_topic", "rationale",
        "is_context_correct", "hit_at_1", "top1_score", "truncated",
        "hallucinated", "hallucinated_strict",
    ]
    merged = merged[output_columns].sort_values(
        ["id", "variant"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    merged.to_parquet(OUT_PATH, index=False)

    print(f"Rows merged: {len(merged)}")
    print(f"Saved: {OUT_PATH}")
    print_summary(merged)
    print_tables(merged)


if __name__ == "__main__":
    main()
