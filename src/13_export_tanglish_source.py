"""Step 4b - export the Tanglish source set (CPU only, no model / no GPU).

Reads the Step 4 sample manifest and produces:
  data/processed/tanglish_source_100.csv   -> id, question only (UTF-8 BOM),
                                              safe to share with ChatGPT.
  data/processed/tanglish_source_full.parquet -> the same 100 rows with ALL
                                              columns (gold answer, wiki_id,
                                              hit_at_1, ...) for local grading;
                                              NOT shared with ChatGPT.

Filtering (on the 500 mains, probes excluded):
  - drop questions containing Latin letters
  - drop questions longer than 200 characters
Selection: 100 rows, random_state=7, preserving the sample's hit@1/miss ratio.
"""
import os
import re
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SAMPLE_PATH = os.path.join("data", "processed", "step4_sample.parquet")
CSV_PATH = os.path.join("data", "processed", "tanglish_source_100.csv")
FULL_PATH = os.path.join("data", "processed", "tanglish_source_full.parquet")

SEED = 7
N_SELECT = 100
MAX_Q_LEN = 200
LATIN_RE = re.compile(r"[A-Za-z]")


def main():
    df = pd.read_parquet(SAMPLE_PATH)
    print(f"loaded {SAMPLE_PATH}: {len(df)} rows, "
          f"{int(df['is_probe'].sum())} probes")

    mains = df[~df["is_probe"]].copy()
    print(f"mains (probes excluded): {len(mains)}")

    has_latin = mains["question"].str.contains(LATIN_RE, regex=True)
    too_long = mains["question"].str.len() > MAX_Q_LEN
    dropped = has_latin | too_long
    pool = mains[~dropped].copy()
    print(f"dropped: {int(has_latin.sum())} contain Latin, "
          f"{int(too_long.sum())} longer than {MAX_Q_LEN} chars "
          f"(overlap {int((has_latin & too_long).sum())})")
    print(f"pool after filtering: {len(pool)}")

    n_pool_hit1 = int((pool["hit_at_1"] == 1).sum())
    n_pool_hit0 = int((pool["hit_at_1"] == 0).sum())
    print(f"pool hit@1 / miss: {n_pool_hit1} / {n_pool_hit0}")

    ratio = float(mains["hit_at_1"].mean())
    n_hit1 = int(round(N_SELECT * ratio))
    n_hit0 = N_SELECT - n_hit1
    print(f"target ratio from sample hit@1 share {ratio:.3f} -> "
          f"{n_hit1} hit@1 + {n_hit0} miss = {N_SELECT}")

    avail_hit1 = pool[pool["hit_at_1"] == 1]
    avail_hit0 = pool[pool["hit_at_1"] == 0]
    assert n_hit1 <= len(avail_hit1), f"only {len(avail_hit1)} hit@1 available"
    assert n_hit0 <= len(avail_hit0), f"only {len(avail_hit0)} miss available"

    selected = pd.concat([
        avail_hit1.sample(n=n_hit1, random_state=SEED),
        avail_hit0.sample(n=n_hit0, random_state=SEED),
    ]).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    assert len(selected) == N_SELECT
    assert selected["question"].nunique() == N_SELECT
    assert not selected["question"].str.contains(LATIN_RE, regex=True).any()
    assert (selected["question"].str.len() <= MAX_Q_LEN).all()

    slim = selected[["sample_id", "question"]].rename(
        columns={"sample_id": "id"})
    slim.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    print(f"saved {CSV_PATH}: {len(slim)} rows, columns {list(slim.columns)}")

    full = selected.copy()
    full.insert(0, "id", full["sample_id"])
    full.to_parquet(FULL_PATH, index=False)
    print(f"saved {FULL_PATH}: {len(full)} rows, columns {list(full.columns)}")

    print(f"\nselected hit@1 / miss: {n_hit1} / {n_hit0}")
    print("\nfirst 5 rows (id, question, hit_at_1):")
    for _, r in selected.head(5).iterrows():
        print(f"  {int(r['sample_id']):>4}  hit@1={int(r['hit_at_1'])}  "
              f"{r['question'][:90]}")


if __name__ == "__main__":
    main()
