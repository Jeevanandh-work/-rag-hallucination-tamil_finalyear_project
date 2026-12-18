import os
import sys
import time

import numpy as np
import pandas as pd
from datasets import load_dataset

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEP = "=" * 78


def line(label, value):
    print(f"{label:<40} {value}")


def section(title):
    print("\n" + SEP)
    print(title)
    print(SEP)


OUT_DIR = os.path.join("data", "processed")
os.makedirs(OUT_DIR, exist_ok=True)
CORPUS_PATH = os.path.join(OUT_DIR, "retrieval_corpus.parquet")
EVAL_PATH = os.path.join(OUT_DIR, "eval_questions.parquet")

REPO_ID = "ai4bharat/Indic-Rag-Suite"
CONFIG = "ta"
SEED = 42
CORPUS_SIZE = 50_000
EVAL_SIZE = 1_000

CORPUS_COLS = ["wiki_id", "title", "paragraph", "url"]
EVAL_COLS = ["question", "answer", "reasoning", "wiki_id", "title"]

t_start = time.time()

print(SEP)
print("STEP 7 - PREPROCESS & SPLIT  |  Indic-Rag-Suite ta  |  seed=42")
print(SEP)

section("[1] Loading dataset (memory-mapped arrow)")
ds = load_dataset(REPO_ID, CONFIG, split="train")
line("Repo / config", f"{REPO_ID} / {CONFIG}")
line("Total rows (non-deduplicated)", f"{len(ds):,}")
line("Columns", list(ds.column_names))

section("[2] Deduplicating by wiki_id (first occurrence kept)")
wiki_ids = pd.Series(
    ds.data.column("wiki_id").combine_chunks().to_pylist(), dtype=object
)
line("wiki_id nulls", int(wiki_ids.isna().sum()))
line("wiki_id empty strings", int((wiki_ids == "").sum()))

first_mask = ~wiki_ids.duplicated()
first_rows = np.flatnonzero(first_mask.to_numpy())
line("Total rows", f"{len(ds):,}")
line("UNIQUE wiki_id (dedup pool size)", f"{wiki_ids.nunique():,}")
line("First-occurrence rows selected", f"{len(first_rows):,}")

pool = ds.select(first_rows.tolist()).to_pandas()[CORPUS_COLS]
line("Dedup pool rows", f"{len(pool):,}")
line("Dedup pool UNIQUE wiki_id", f"{pool['wiki_id'].nunique():,}")
line("Dedup pool UNIQUE paragraph", f"{pool['paragraph'].nunique():,}")
line("Dedup pool UNIQUE title", f"{pool['title'].nunique():,}")
line("Dedup pool UNIQUE url", f"{pool['url'].nunique():,}")

para_dupes = len(pool) - pool["paragraph"].nunique()
line("wiki_ids sharing duplicate paragraph", f"{para_dupes:,}")
if para_dupes:
    dup_mask = pool.duplicated(subset=["paragraph"], keep=False)
    line("  -> rows involved", f"{int(dup_mask.sum()):,}")

section("[3] Paragraph sanity checks on dedup pool")
line("paragraph nulls", int(pool["paragraph"].isna().sum()))
line("paragraph empty", int((pool["paragraph"].fillna("") == "").sum()))
line("title nulls", int(pool["title"].isna().sum()))
line("url nulls", int(pool["url"].isna().sum()))
line("paragraph char len: min / mean / median / max",
     f"{pool['paragraph'].str.len().min()} / "
     f"{pool['paragraph'].str.len().mean():.1f} / "
     f"{pool['paragraph'].str.len().median():.0f} / "
     f"{pool['paragraph'].str.len().max()}")

section(f"[4] Sampling {CORPUS_SIZE:,} unique passages (seed={SEED})")
line("Dedup pool available", f"{len(pool):,}")
line("Requested corpus size", f"{CORPUS_SIZE:,}")
line("Enough unique passages available", len(pool) >= CORPUS_SIZE)

corpus = pool.sample(n=CORPUS_SIZE, random_state=SEED)[CORPUS_COLS].reset_index(drop=True)
line("Sampled corpus rows", f"{len(corpus):,}")
line("Corpus UNIQUE wiki_id", f"{corpus['wiki_id'].nunique():,}")
line("Corpus UNIQUE paragraph", f"{corpus['paragraph'].nunique():,}")
line("Corpus UNIQUE url", f"{corpus['url'].nunique():,}")
line("Corpus duplicate wiki_id rows", f"{int(corpus.duplicated(subset=['wiki_id']).sum()):,}")

section("[5] Sampling eval questions from FULL (non-deduplicated) rows")
corpus_wiki_set = set(corpus["wiki_id"].tolist())
in_corpus_mask = wiki_ids.isin(corpus_wiki_set).to_numpy()
candidate_rows = np.flatnonzero(in_corpus_mask)
line("Full rows", f"{len(ds):,}")
line("Rows whose wiki_id is in corpus", f"{len(candidate_rows):,}")
line("Distinct wiki_ids among them", f"{len(corpus_wiki_set):,}")
line("Requested eval size", f"{EVAL_SIZE:,}")
line("Enough candidates available", len(candidate_rows) >= EVAL_SIZE)

eval_positions = pd.Series(candidate_rows).sample(
    n=EVAL_SIZE, random_state=SEED
).sort_values().to_numpy()
eval_rows = ds.select(eval_positions.tolist()).to_pandas()[EVAL_COLS].reset_index(drop=True)

section("[6] Eval question sanity checks")
line("Eval rows", f"{len(eval_rows):,}")
line("Eval UNIQUE questions", f"{eval_rows['question'].nunique():,}")
line("Eval duplicate question rows", f"{int(eval_rows.duplicated(subset=['question']).sum()):,}")
line("Eval fully-duplicated rows", f"{int(eval_rows.duplicated().sum()):,}")
line("Eval UNIQUE wiki_id", f"{eval_rows['wiki_id'].nunique():,}")
line("Eval question nulls", int(eval_rows["question"].isna().sum()))
line("Eval question empty", int((eval_rows["question"].fillna("") == "").sum()))
line("Eval answer nulls", int(eval_rows["answer"].isna().sum()))
line("Eval reasoning nulls", int(eval_rows["reasoning"].isna().sum()))

eval_wiki = set(eval_rows["wiki_id"].tolist())
line("All eval wiki_id present in corpus", eval_wiki.issubset(corpus_wiki_set))
line("Eval wiki_id missing from corpus", len(eval_wiki - corpus_wiki_set))

section("[7] Writing parquet files")
corpus.to_parquet(CORPUS_PATH, index=False)
line("Saved", CORPUS_PATH)
line("File size", f"{os.path.getsize(CORPUS_PATH) / 1024 ** 2:.2f} MiB")
line("Columns", list(corpus.columns))
line("Rows", f"{len(corpus):,}")

eval_rows.to_parquet(EVAL_PATH, index=False)
line("Saved", EVAL_PATH)
line("File size", f"{os.path.getsize(EVAL_PATH) / 1024 ** 2:.2f} MiB")
line("Columns", list(eval_rows.columns))
line("Rows", f"{len(eval_rows):,}")

section("[8] Verification (re-read from disk)")
corpus_disk = pd.read_parquet(CORPUS_PATH)
eval_disk = pd.read_parquet(EVAL_PATH)
line("Corpus rows on disk", f"{len(corpus_disk):,}")
line("Corpus cols on disk", list(corpus_disk.columns))
line("Corpus UNIQUE wiki_id on disk", f"{corpus_disk['wiki_id'].nunique():,}")
line("Eval rows on disk", f"{len(eval_disk):,}")
line("Eval cols on disk", list(eval_disk.columns))
line("Eval UNIQUE questions on disk", f"{eval_disk['question'].nunique():,}")
line("EVAL: no duplicate questions",
     bool(not eval_disk.duplicated(subset=["question"]).any()))
line("CORPUS wiki_id superset of eval wiki_id",
     bool(set(eval_disk["wiki_id"]).issubset(set(corpus_disk["wiki_id"]))))
line("Corpus null cells (any column)", int(corpus_disk.isna().sum().sum()))
line("Eval null cells (any column)", int(eval_disk.isna().sum().sum()))

line("\nTotal wall-clock time", f"{time.time() - t_start:.1f} s")

print("\n" + SEP)
print("STEP 7 COMPLETE")
print(SEP)