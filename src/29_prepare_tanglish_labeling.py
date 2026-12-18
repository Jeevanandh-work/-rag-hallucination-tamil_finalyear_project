"""Prepare blinded human-labeling batches for Tanglish generations (CPU-only)."""
import json
import os

import numpy as np
import pandas as pd

GEN_PATH = os.path.join("data", "processed", "tanglish_generations.jsonl")
LABEL_DIR = os.path.join("data", "labeling_tanglish", "batches")
KEY_PATH = os.path.join("data", "labeling_tanglish", "item_key.parquet")
BATCH_SIZE = 12
SEED = 42


def clean_text(value):
    return str(value).replace("\r", " ").replace("\n", " ").strip()


def item_text(item_id, question, passage, gold, answer):
    return (
        f"=== ITEM id={item_id} ===\n"
        f"QUESTION: {question}\n"
        f"PASSAGE: {passage}\n"
        f"GOLD: {gold}\n"
        f"ANSWER: {answer}"
    )


def write_batch(path, rows):
    blocks = []
    for _, row in rows.iterrows():
        item_id = f"{int(row['id'])}_{row['variant']}"
        blocks.append(item_text(
            item_id,
            row["question"],
            row["retrieved_passage"],
            row["gold_answer"],
            row["greedy_parsed"],
        ))
    text = "\n\n".join(blocks) + "\n"
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)
    return text


def main():
    with open(GEN_PATH, "r", encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    if not records:
        raise ValueError(f"No Tanglish generation records found in {GEN_PATH}")
    print("generation JSONL columns:", sorted(records[0].keys()), flush=True)
    generations = pd.DataFrame(records)
    required = {
        "id", "variant", "question", "retrieved_passage", "gold_answer",
        "greedy", "is_context_correct", "hit_at_1", "top1_score",
    }
    missing = sorted(required - set(generations.columns))
    if missing:
        raise ValueError(f"Generation records missing fields: {missing}")
    if generations.duplicated(["id", "variant"]).any():
        raise ValueError("Generation JSONL contains duplicate id/variant pairs")

    generations["greedy_parsed"] = [
        clean_text(record["parsed"]) for record in generations["greedy"]]
    generations["truncated"] = [
        bool(record["truncated"]) for record in generations["greedy"]]
    for column in ("question", "retrieved_passage", "gold_answer"):
        generations[column] = generations[column].map(clean_text)

    if set(generations["variant"]) != {"mixed", "roman"}:
        raise ValueError("Expected both mixed and roman generation variants")
    variant_counts = generations["variant"].value_counts()
    if variant_counts["mixed"] != variant_counts["roman"]:
        raise ValueError("Mixed and roman variant counts must be equal")
    if generations.groupby("id")["variant"].nunique().ne(2).any():
        raise ValueError("Every Tanglish id must have mixed and roman records")

    key = generations[[
        "id", "variant", "is_context_correct", "hit_at_1", "top1_score",
        "truncated",
    ]].copy()
    os.makedirs(LABEL_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(KEY_PATH), exist_ok=True)
    key.to_parquet(KEY_PATH, index=False)

    rng = np.random.default_rng(SEED)
    by_variant = {}
    for variant in ("mixed", "roman"):
        subset = generations[generations["variant"] == variant]
        order = rng.permutation(len(subset))
        by_variant[variant] = subset.iloc[order].reset_index(drop=True)

    n_items = len(generations)
    if n_items % 2:
        raise ValueError("Expected an even number of items to mix both variants")
    batches = []
    variant_offset = 0
    while variant_offset < len(by_variant["mixed"]):
        remaining = min(BATCH_SIZE, n_items - 2 * variant_offset)
        n_each = remaining // 2
        mixed = by_variant["mixed"].iloc[
            variant_offset:variant_offset + n_each]
        roman = by_variant["roman"].iloc[
            variant_offset:variant_offset + n_each]
        batch = pd.concat([mixed, roman], ignore_index=True)
        if len(batch) != remaining or batch["variant"].nunique() != 2:
            raise ValueError("Unable to form a batch containing both variants")
        batch = batch.sample(
            frac=1.0, random_state=SEED + len(batches)).reset_index(drop=True)
        batches.append(batch)
        variant_offset += n_each

    for batch_index, batch in enumerate(batches):
        path = os.path.join(LABEL_DIR, f"batch_t{batch_index:03d}.txt")
        write_batch(path, batch)
        print(f"{os.path.basename(path)}: {len(batch)} items", flush=True)

    print(f"labeling batches: {len(batches)}; item key: {KEY_PATH}",
          flush=True)


if __name__ == "__main__":
    main()
