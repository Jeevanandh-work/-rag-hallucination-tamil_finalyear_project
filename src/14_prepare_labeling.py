"""Step 14 - Prepare labeling batches for human judging of greedy Step 4
answers (CPU-only, no model).

- Joins step4_generations.jsonl (greedy parsed answer) + step4_sample.parquet.
- batch_000 = PILOT: 12 items stratified 4 wrong-context / 8 right-context
  (random_state=42).
- Remaining 488 items shuffled (random_state=42) and chunked into batches of
  12. Probes are written separately to batch_probe.txt.
- Outputs a PRIVATE key parquet (never give to a judge).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEP = "=" * 78
OUT_DIR = os.path.join("data", "processed")
LABEL_DIR = os.path.join("data", "labeling", "batches")
JSONL_PATH = os.path.join(OUT_DIR, "step4_generations.jsonl")
SAMPLE_PATH = os.path.join(OUT_DIR, "step4_sample.parquet")
KEY_PATH = os.path.join("data", "labeling", "item_key.parquet")

BATCH_SIZE = 12
PILOT_SIZE = 12
PILOT_WRONG = 4
SEED = 42

os.makedirs(LABEL_DIR, exist_ok=True)


def clean_text(v):
    return str(v).replace("\r", " ").replace("\n", " ").strip()


def item_text(qid, question, passage, gold, answer):
    return (
        f"=== ITEM id={qid} ===\n"
        f"QUESTION: {question}\n"
        f"PASSAGE: {passage}\n"
        f"GOLD: {gold}\n"
        f"ANSWER: {answer}"
    )


def write_batch(path, rows):
    blocks = []
    for _, r in rows.iterrows():
        blocks.append(item_text(
            int(r["sample_id"]),
            r["question"],
            r["retrieved_passage"],
            r["gold_answer"],
            r["greedy_parsed"],
        ))
    text = "\n\n".join(blocks) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text


print(SEP)
print("STEP 14 - PREPARE LABELING BATCHES  (CPU-only)")
print(SEP)

section1 = "[1] Load + join (JSONL greedy parsed x sample parquet)"
print(section1)
recs = [json.loads(l) for l in open(JSONL_PATH, encoding="utf-8")]
gens = pd.DataFrame(recs)
gens["greedy_parsed"] = [g["parsed"] for g in gens["greedy"]]
gens["truncated_greedy"] = [int(g["truncated"]) for g in gens["greedy"]]
keep = ["sample_id", "is_probe", "question", "retrieved_passage",
        "greedy_parsed", "truncated_greedy"]
gens = gens[keep].copy()
sample = pd.read_parquet(SAMPLE_PATH)
sample = sample[["sample_id", "gold_answer", "is_context_correct",
                 "hit_at_1", "top1_score"]]
df = gens.merge(sample, on="sample_id", how="left", validate="one_to_one")
assert df["gold_answer"].notna().all(), "join left missing gold_answer"

for c in ("question", "retrieved_passage", "gold_answer", "greedy_parsed"):
    df[c] = df[c].map(clean_text)
n_nl = int((df[["question", "retrieved_passage", "gold_answer",
                "greedy_parsed"]].map(lambda v: "\n" in v)).any(axis=1).sum())
print(f"  joined rows: {len(df)}  (mains {int((~df['is_probe']).sum())}, "
      f"probes {int(df['is_probe'].sum())})")
print(f"  rows that contained embedded newlines (normalized to space): {n_nl}")

mains = df[~df["is_probe"]].copy()
probes = df[df["is_probe"]].copy().sort_values("sample_id")
print(f"  mains: right-context {int((mains['is_context_correct']).sum())}, "
      f"wrong-context {int((~mains['is_context_correct']).sum())}")
assert len(mains) == 500 and len(probes) == 3

print("\n[2] PILOT batch_000 (stratified 4 wrong / 8 right, seed 42)")
wrong = mains[~mains["is_context_correct"]].sample(
    n=PILOT_WRONG, replace=False, random_state=SEED)
right = mains[mains["is_context_correct"]].sample(
    n=PILOT_SIZE - PILOT_WRONG, replace=False, random_state=SEED)
pilot = pd.concat([wrong, right]).sample(
    frac=1.0, random_state=SEED).reset_index(drop=True)
assert len(pilot) == PILOT_SIZE
assert int((~pilot["is_context_correct"]).sum()) == PILOT_WRONG
assert int(pilot["is_context_correct"].sum()) == PILOT_SIZE - PILOT_WRONG
pilot_ids = set(pilot["sample_id"])
print(f"  pilot ids: {sorted(int(x) for x in pilot_ids)}")
print(f"  pilot wrong {int((~pilot['is_context_correct']).sum())} / "
      f"right {int(pilot['is_context_correct'].sum())}")

print("\n[3] Shuffle remaining 488 + chunk into batches of 12")
rest = mains[~mains["sample_id"].isin(pilot_ids)].sample(
    frac=1.0, random_state=SEED).reset_index(drop=True)
print(f"  remaining items: {len(rest)}")
batches = [pilot]
n_rest_batches = (len(rest) + BATCH_SIZE - 1) // BATCH_SIZE
for i in range(n_rest_batches):
    batches.append(rest.iloc[i * BATCH_SIZE:(i + 1) * BATCH_SIZE])

print("\n[4] Write batch files")
sizes = []
paths = []
for bi, bdf in enumerate(batches):
    name = f"batch_{bi:03d}.txt"
    path = os.path.join(LABEL_DIR, name)
    text = write_batch(path, bdf)
    paths.append(path)
    sizes.append(len(text))
    tags = "-".join(str(x) for x in
                    sorted({int(c) for c in bdf["is_context_correct"]}))
    print(f"  {name:<14} items={len(bdf):>3} chars={len(text):>6} "
          f"hit/miss={tags}")

probe_path = os.path.join(LABEL_DIR, "batch_probe.txt")
probe_text = write_batch(probe_path, probes.reset_index(drop=True))
print(f"  {'batch_probe.txt':<14} items={len(probes):>3} "
      f"chars={len(probe_text):>6} (probes {sorted(probes['sample_id'].tolist())})")

print("\n[5] PRIVATE key parquet (main items only - do NOT send to a judge)")
key = pd.DataFrame({
    "id": (int(x) for x in mains["sample_id"]),
    "is_context_correct": mains["is_context_correct"].astype(bool),
    "truncated_greedy": mains["truncated_greedy"].astype(bool),
    "hit_at_1": mains["hit_at_1"].astype(int),
    "top1_score": mains["top1_score"].astype(float),
})
key = key.sort_values("id").reset_index(drop=True)
key.to_parquet(KEY_PATH, index=False)
print(f"  saved {KEY_PATH}  (rows={len(key)}, probs excluded)")

print("\n[6] Summary")
main_batches = len(batches)
print(f"  number of main batches: {main_batches} "
      f"({main_batches - 1} full + 1 pilot; last batch tail "
      f"items={len(batches[-1])})")
largest = int(np.argmax(sizes))
print(f"  characters in largest batch: {max(sizes)} "
      f"(batch_{largest:03d})")
plen = mains["retrieved_passage"].map(len)
print(f"  passage length chars - mean: {plen.mean():.1f}  "
      f"max: {plen.max()}")
print(f"  probe file: {probe_path} ({len(probes)} items)")
print("\n  NOTE: item_key.parquet is PRIVATE and must never be included")
print("  in anything sent to a human judge.\n")

print(SEP)
print("STEP 14 COMPLETE")
print(SEP)