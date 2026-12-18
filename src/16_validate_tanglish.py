"""Step 16 - validate the Tanglish set against the Step 4 source sample.

CPU only (no model, no GPU). Reads:
  data/processed/tanglish_set.csv              (v3: id, question_ta,
                                                question_mixed, question_roman,
                                                status, confidence, ...)
  data/processed/tanglish_source_full.parquet  (id, question + gold metadata)

Validations:
[1] Integrity   - question_ta must EQUAL the parquet question exactly.
[2] Flag rows (status OK / FIXED / colloquial_only):
      - digits differ between question_ta and question_mixed/question_roman
      - question_roman contains any Tamil-script character
      - missing '?' (present in question_ta but absent from a variant)
      - length ratio of mixed/roman vs original outside [0.6, 1.6]
[3] Token retention - every Tamil token of 4+ chars in question_ta must
      appear (or its first 4 chars appear) in question_mixed; dropped tokens
      are listed per row.
[4] Counts per status; hit@1 vs miss split of usable rows; rows with flags.
"""
import os
import re
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SET_PATH = os.path.join("data", "processed", "tanglish_set.csv")
SRC_PATH = os.path.join("data", "processed", "tanglish_source_full.parquet")

VALID_STATUSES = ("OK", "FIXED", "colloquial_only")
TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
TAMIL_TOKEN_RE = re.compile(r"[\u0B80-\u0BFF]+")
DIGIT_RE = re.compile(r"\d+")
RATIO_LO, RATIO_HI = 0.6, 1.6


def digits(s):
    if pd.isna(s):
        return []
    return sorted(DIGIT_RE.findall(str(s)))


def tamil_word_count(s):
    if pd.isna(s):
        return 0
    return len(TAMIL_RE.findall(str(s)))


def load_parquet_questions():
    src = pd.read_parquet(SRC_PATH)
    return {int(r["id"]): str(r["question"]) for _, r in src.iterrows()}


def main():
    df = pd.read_csv(SET_PATH)
    parquet_q = load_parquet_questions()

    # ------------------------------------------------------------- [1] join
    print("=" * 78)
    print("[1] Integrity: question_ta vs parquet question (exact)")
    print("=" * 78)
    n_miss = 0
    for _, r in df.iterrows():
        i = int(r["id"])
        if i not in parquet_q:
            print(f"  id {i}: NOT in parquet -> no integrity check")
            n_miss += 1
            continue
        ta = str(r["question_ta"])
        pq = parquet_q[i]
        if ta != pq:
            n_miss += 1
            print(f"  MISMATCH id {i} (len {len(ta)} vs {len(pq)})")
            print(f"    csv     : {ta!r}")
            print(f"    parquet : {pq!r}")
    if n_miss == 0:
        print("  question_ta == parquet question for all joined rows: OK")
    else:
        print(f"  ** {n_miss} row(s) with integrity mismatch **")
    print(f"  rows: {len(df)} (csv) ; ids joined to parquet: "
          f"{sum(int(r['id']) in parquet_q for _, r in df.iterrows())}")

    # ------------------------------------------ [2] flags on usable statuses
    print()
    print("=" * 78)
    print("[2] Flags (status in OK / FIXED / colloquial_only)")
    print("=" * 78)
    usable_mask = df["status"].isin(VALID_STATUSES)
    usable = df[usable_mask].copy()
    skipped = df[~usable_mask]
    print(f"  usable rows: {len(usable)} ; skipped "
          f"({[s for s in skipped['status'].unique()]}): {len(skipped)}")

    flags = {}
    for _, r in usable.iterrows():
        i = int(r["id"])
        ta = str(r["question_ta"]) if pd.notna(r["question_ta"]) else ""
        mx = str(r["question_mixed"]) if pd.notna(r["question_mixed"]) else ""
        rm = str(r["question_roman"]) if pd.notna(r["question_roman"]) else ""
        row_flags = {}

        # digits
        d_ta = digits(ta)
        d_mx = digits(mx)
        d_rm = digits(rm)
        if d_ta != d_mx:
            row_flags["digits_mixed"] = (d_ta, d_mx)
        if d_ta != d_rm:
            row_flags["digits_roman"] = (d_ta, d_rm)

        # roman contains Tamil script
        if TAMIL_RE.search(rm):
            row_flags["roman_has_tamil"] = True

        # missing '?'
        if "?" in ta:
            if "?" not in mx:
                row_flags["q_missing_mixed"] = True
            if "?" not in rm:
                row_flags["q_missing_roman"] = True

        # length ratio
        if ta:
            r_mx = len(mx) / len(ta) if mx else 0.0
            r_rm = len(rm) / len(ta) if rm else 0.0
            if not (RATIO_LO <= r_mx <= RATIO_HI):
                row_flags["ratio_mixed"] = round(r_mx, 3)
            if not (RATIO_LO <= r_rm <= RATIO_HI):
                row_flags["ratio_roman"] = round(r_rm, 3)

        if row_flags:
            flags[i] = row_flags

    print(f"  rows with any flag: {len(flags)} / {len(usable)}")
    by_flag = {}
    for i, f in flags.items():
        for k in f:
            by_flag.setdefault(k, []).append(i)
    for k, ids in sorted(by_flag.items()):
        print(f"    {k:<16} x{len(ids):<3} {ids}")

    # -------------------------------------------------- [3] token retention
    print()
    print("=" * 78)
    print("[3] Token retention (Tamil tokens >= 4 chars in question_ta "
          "missing from question_mixed)")
    print("=" * 78)
    total_tokens = 0
    missing_tokens = 0
    for _, r in usable.iterrows():
        i = int(r["id"])
        ta = str(r["question_ta"]) if pd.notna(r["question_ta"]) else ""
        mx = str(r["question_mixed"]) if pd.notna(r["question_mixed"]) else ""
        toks = [t for t in TAMIL_TOKEN_RE.findall(ta) if len(t) >= 4]
        dropped = [t for t in toks if t not in mx and t[:4] not in mx]
        total_tokens += len(toks)
        missing_tokens += len(dropped)
        if dropped:
            print(f"  id {i:<4} ({len(toks)} toks, {len(dropped)} dropped): "
                  f"{', '.join(dropped)}")
    if missing_tokens == 0:
        print("  no dropped tokens")
    print(f"  tokens checked: {total_tokens} ; dropped: {missing_tokens}")

    # ------------------------------------------------- [4] counts / summary
    print()
    print("=" * 78)
    print("[4] Counts and splits")
    print("=" * 78)
    print("  counts per status (all rows):")
    vc = df["status"].value_counts(dropna=False)
    for s, c in vc.items():
        print(f"    {str(s):<16} {c}")

    src = pd.read_parquet(SRC_PATH)
    hit = src.set_index("id")["hit_at_1"].to_dict()
    val = usable.assign(hit=[hit.get(int(i), -1) for i in usable["id"]])
    n_h1 = int((val["hit"] == 1).sum())
    n_h0 = int((val["hit"] == 0).sum())
    n_na = int((val["hit"] == -1).sum())
    print(f"  usable rows (OK/FIXED/colloquial_only): {len(usable)}")
    print(f"    hit@1 (context correct): {n_h1}")
    print(f"    miss  (context wrong) : {n_h0}")
    if n_na:
        print(f"    no hit_at_1 info      : {n_na}")
    n_fh = int(((val["hit"] == 1) & val["id"].isin(flags)).sum())
    n_f0 = int(((val["hit"] == 0) & val["id"].isin(flags)).sum())
    print(f"  usable rows with any flag: {len(flags)} "
          f"({n_fh} hit@1 / {n_f0} miss)")


if __name__ == "__main__":
    main()