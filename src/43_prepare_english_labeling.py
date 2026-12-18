"""Prepare blinded English labeling batches (CPU-only)."""
import json
import os

import pandas as pd

GEN_PATH = os.path.join(
    "data", "processed_en", "english_generations.jsonl")
LABEL_DIR = os.path.join("data", "labeling_en", "batches")
KEY_PATH = os.path.join("data", "labeling_en", "item_key.parquet")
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
        item_id = f"en{int(row['id'])}"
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
        raise ValueError(f"No English generation records found in {GEN_PATH}")
    print("generation JSONL columns:", sorted(records[0].keys()), flush=True)
    generations = pd.DataFrame(records)
    required = {
        "id", "question", "retrieved_passage", "gold_answer", "greedy",
        "is_context_correct", "hit_at_1", "top1_score",
    }
    missing = sorted(required - set(generations.columns))
    if missing:
        raise ValueError(f"Generation records missing fields: {missing}")
    if generations["id"].duplicated().any():
        raise ValueError("Generation JSONL contains duplicate ids")

    generations["greedy_parsed"] = [
        clean_text(
            record["raw"] if record["parse_class"] == "FORMAT_VIOLATION"
            else record["parsed"])
        for record in generations["greedy"]]
    generations["truncated"] = [
        bool(record["truncated"]) for record in generations["greedy"]]
    for column in ("question", "retrieved_passage", "gold_answer"):
        generations[column] = generations[column].map(clean_text)
    if generations[["question", "retrieved_passage", "gold_answer"]].isna().any().any():
        raise ValueError("Generation records contain missing labeling text")

    key = generations[[
        "id", "is_context_correct", "hit_at_1", "top1_score", "truncated",
    ]].copy()
    os.makedirs(LABEL_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(KEY_PATH), exist_ok=True)
    key.to_parquet(KEY_PATH, index=False)

    shuffled = generations.sample(frac=1.0, random_state=SEED).reset_index(
        drop=True)
    for batch_index, start in enumerate(range(0, len(shuffled), BATCH_SIZE)):
        batch = shuffled.iloc[start:start + BATCH_SIZE]
        path = os.path.join(LABEL_DIR, f"batch_e{batch_index:03d}.txt")
        write_batch(path, batch)
        print(f"{os.path.basename(path)}: {len(batch)} items", flush=True)
    print(f"labeling batches: {(len(shuffled) + BATCH_SIZE - 1) // BATCH_SIZE}; "
          f"item key: {KEY_PATH}", flush=True)


if __name__ == "__main__":
    main()
