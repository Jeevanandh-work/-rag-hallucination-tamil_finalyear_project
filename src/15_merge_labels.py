"""Step 15 - Validate + merge judge label files (CPU-only, no model).

Reads every data/labeling/judge_outputs/batch_XXX.json (UTF-8, tolerates
```json fences), validates each file against the matching batch_XXX.txt item
ids, and merges the valid ones with data/labeling/item_key.parquet.

Writes data/processed/labels_judge1.parquet with:
  hallucinated        = supported in {PARTIAL, NONE}   (null if abstained)
  hallucinated_strict = supported == NONE              (null if abstained)

Files that fail validation are NOT merged; every problem is printed.
"""
import glob
import json
import os
import re
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEP = "=" * 78
BATCH_DIR = os.path.join("data", "labeling", "batches")
JUDGE_DIR = os.path.join("data", "labeling", "judge_outputs")
KEY_PATH = os.path.join("data", "labeling", "item_key.parquet")
OUT_PATH = os.path.join("data", "processed", "labels_judge1.parquet")

ITEM_RE = re.compile(r"^=== ITEM id=(\d+) ===$", re.M)
REQUIRED = ["id", "passage_answers_question", "abstained", "supported",
            "correct", "incomplete", "off_topic", "rationale"]
ENUMS = {
    "passage_answers_question": {"YES", "NO"},
    "supported": {"FULL", "PARTIAL", "NONE", "NA"},
    "correct": {"YES", "PARTIAL", "NO", "NA"},
}
BOOL_FIELDS = ["abstained", "incomplete", "off_topic"]


def strip_fences(raw):
    s = raw.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        s = s.strip()
        if s.endswith("```"):
            s = s[: -3].strip()
    return s


def expected_ids(batch_stem):
    path = os.path.join(BATCH_DIR, batch_stem + ".txt")
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    return [int(x) for x in ITEM_RE.findall(txt)]


def norm_enum(v):
    return str(v).strip().upper() if isinstance(v, str) else v


def parse_id(v):
    """Accept int or numeric string (judges often quote ids). Returns
    (ok, int_value)."""
    if isinstance(v, bool):
        return False, None
    if isinstance(v, int):
        return True, v
    if isinstance(v, str) and v.strip().isdigit():
        return True, int(v.strip())
    return False, None


problems = {}


def add(batch, msg):
    problems.setdefault(batch, []).append(msg)


os.makedirs(JUDGE_DIR, exist_ok=True)
files = sorted(glob.glob(os.path.join(JUDGE_DIR, "batch_*.json")))
print(SEP)
print("STEP 15 - VALIDATE + MERGE JUDGE LABELS")
print(SEP)
print(f"judge dir : {JUDGE_DIR}")
print(f"judge files found: {len(files)}")

valid_frames = []
ok_files, bad_files = [], []

for path in files:
    stem = os.path.splitext(os.path.basename(path))[0]
    print("\n" + "-" * 78)
    print(f"FILE {os.path.basename(path)}")

    exp = expected_ids(stem) if os.path.exists(
        os.path.join(BATCH_DIR, stem + ".txt")) else None
    if exp is None:
        add(stem, "no matching batch .txt file")
        print(f"  [FAIL] no matching {stem}.txt in batches/")
        bad_files.append(stem)
        continue

    try:
        with open(path, encoding="utf-8-sig") as f:
            raw = f.read()
        items = json.loads(strip_fences(raw))
    except Exception as e:
        add(stem, f"invalid JSON: {e}")
        print(f"  [FAIL] invalid JSON: {e}")
        bad_files.append(stem)
        continue

    if not isinstance(items, list):
        add(stem, f"top-level JSON is {type(items).__name__}, expected array")
        print("  [FAIL] top-level JSON is not an array")
        bad_files.append(stem)
        continue

    n_bad_before = len(problems.get(stem, []))

    if len(items) != len(exp):
        add(stem, f"wrong number of items: got {len(items)}, "
                  f"expected {len(exp)}")

    got_ids = []
    for i, it in enumerate(items):
        tag = f"item[{i}] id={it.get('id') if isinstance(it, dict) else '?'}"
        if not isinstance(it, dict):
            add(stem, f"{tag}: not a JSON object")
            continue
        missing = [k for k in REQUIRED if k not in it]
        if missing:
            add(stem, f"{tag}: missing fields {missing}")
        rid = it.get("id")
        okid, idv = parse_id(rid)
        if not okid:
            add(stem, f"{tag}: id is not an integer or digit-string ({rid!r})")
        else:
            got_ids.append(idv)
        for field, allowed in ENUMS.items():
            if field in it:
                v = it[field]
                nv = norm_enum(v)
                if nv not in allowed:
                    add(stem, f"{tag}: illegal {field}={v!r} "
                              f"(allowed {sorted(allowed)})")
        for bf in BOOL_FIELDS:
            if bf in it and not isinstance(it[bf], bool):
                add(stem, f"{tag}: {bf} is not a bool ({it[bf]!r})")
        if not isinstance(it.get("rationale"), str):
            if "rationale" in it:
                add(stem, f"{tag}: rationale is not a string")

        abst = it.get("abstained")
        sup = norm_enum(it.get("supported"))
        cor = norm_enum(it.get("correct"))
        if abst is True:
            if sup != "NA":
                add(stem, f"{tag}: abstained=true but "
                          f"supported={it.get('supported')!r} (need NA)")
            if cor != "NA":
                add(stem, f"{tag}: abstained=true but "
                          f"correct={it.get('correct')!r} (need NA)")
        elif abst is False:
            if sup == "NA":
                add(stem, f"{tag}: abstained=false but supported=NA")
            if cor == "NA":
                add(stem, f"{tag}: abstained=false but correct=NA")

    if len(got_ids) != len(set(got_ids)):
        dups = sorted({x for x in got_ids if got_ids.count(x) > 1})
        add(stem, f"duplicate ids: {dups}")

    if exp is not None and len(got_ids) == len(items):
        missing = sorted(set(exp) - set(got_ids))
        extra = sorted(set(got_ids) - set(exp))
        if missing or extra:
            add(stem, f"ids do not match batch: missing={missing} "
                      f"extra={extra}")

    errs = problems.get(stem, [])
    if len(errs) > n_bad_before or errs:
        bad_files.append(stem)
        print(f"  [FAIL] {len(errs)} problem(s)")
        for m in errs:
            print(f"    - {m}")
        continue

    for it, rid in zip(items, got_ids):
        row = {k: it.get(k) for k in REQUIRED}
        row["id"] = rid
        row["passage_answers_question"] = norm_enum(
            row["passage_answers_question"])
        row["supported"] = norm_enum(row["supported"])
        row["correct"] = norm_enum(row["correct"])
        valid_frames.append(row)
    ok_files.append(stem)
    print(f"  [OK] {len(items)} items, ids match {stem}.txt")

# ------------------------------------------------------------------ merge
print("\n" + SEP)
print("[MERGE]")
print(f"  files read : {len(files)}")
print(f"  files ok   : {len(ok_files)}  {ok_files}")
if bad_files:
    print(f"  files FAILED: {len(bad_files)}  {sorted(set(bad_files))}")
else:
    print("  files FAILED: 0")

if valid_frames:
    labels = pd.DataFrame(valid_frames)
    labels["id"] = labels["id"].astype(int)
    key = pd.read_parquet(KEY_PATH)
    merged = labels.merge(key, on="id", how="left", validate="one_to_one")
    assert merged["is_context_correct"].notna().all(), "unjoined ids"
    abst = merged["abstained"].astype(bool)
    merged["hallucinated"] = pd.array(
        [None if a else (s in ("PARTIAL", "NONE"))
         for a, s in zip(abst, merged["supported"])], dtype="boolean")
    merged["hallucinated_strict"] = pd.array(
        [None if a else (s == "NONE")
         for a, s in zip(abst, merged["supported"])], dtype="boolean")
    cols = (["id"] + REQUIRED[1:]
            + ["is_context_correct", "truncated_greedy", "hit_at_1",
               "top1_score", "hallucinated", "hallucinated_strict"])
    merged = merged[cols].sort_values("id").reset_index(drop=True)
    merged.to_parquet(OUT_PATH, index=False)
    print(f"  rows merged: {len(merged)}")
    print(f"  saved      : {OUT_PATH}")

    print("\n[LABEL COUNTS]")
    for c in ["passage_answers_question", "supported", "correct",
              "abstained", "incomplete", "off_topic", "hallucinated",
              "hallucinated_strict"]:
        print(f"  {c:<26} {merged[c].value_counts(dropna=False).to_dict()}")

    print("\n[CROSSTABS] non-abstained rows only (abstained == False)")
    abst = merged["abstained"].astype(bool)      # recompute on FINAL frame
    sub = merged[~abst].copy()
    n_nonabst = int((~abst).sum())
    print(f"  rows total {len(merged)} | abstained {int(abst.sum())} | "
          f"non-abstained {n_nonabst}")

    SUP = ["FULL", "PARTIAL", "NONE"]
    COR = ["YES", "PARTIAL", "NO"]
    xtab = pd.crosstab(sub["supported"], sub["correct"])
    xtab = xtab.reindex(index=SUP, columns=COR, fill_value=0)

    print("\n[3x3] supported (rows) x correct (cols), raw columns, "
          "non-abstained only")
    print(f"  {'supported':<10}" + "".join(f"{c:>9}" for c in COR)
          + f"{'total':>9}")
    for sv in SUP:
        vals = [int(xtab.loc[sv, cv]) for cv in COR]
        print(f"  {sv:<10}" + "".join(f"{v:>9}" for v in vals)
              + f"{sum(vals):>9}")
    col_tot = [int(xtab[cv].sum()) for cv in COR]
    grand = int(xtab.values.sum())
    print(f"  {'total':<10}" + "".join(f"{v:>9}" for v in col_tot)
          + f"{grand:>9}")

    # ---- assertions: totals must match raw non-abstained label counts ----
    sup_counts = sub["supported"].value_counts()
    cor_counts = sub["correct"].value_counts()
    print("  raw non-abstained label counts (compare to 3x3 row/col totals):")
    print(f"    supported: {sup_counts.to_dict()}  "
          f"sum={int(sup_counts.sum())}")
    print(f"    correct  : {cor_counts.to_dict()}  "
          f"sum={int(cor_counts.sum())}")
    failures = []
    if grand != n_nonabst:
        failures.append(f"3x3 total {grand} != non-abstained rows {n_nonabst}")
    for sv in SUP:
        got, want = int(xtab.loc[sv].sum()), int(sup_counts.get(sv, 0))
        if got != want:
            failures.append(f"row {sv}: {got} != raw {want}")
    for cv in COR:
        got, want = int(xtab[cv].sum()), int(cor_counts.get(cv, 0))
        if got != want:
            failures.append(f"col {cv}: {got} != raw {want}")

    if failures:
        print("\n  [ASSERT FAIL]")
        for msg in failures:
            print(f"    - {msg}")
        outside = sub[~sub["supported"].isin(SUP)
                      | ~sub["correct"].isin(COR)]
        print(f"  non-abstained rows outside the 3x3 domain: {len(outside)}")
        if len(outside):
            print(outside[["id", "supported", "correct", "abstained",
                           "off_topic", "incomplete"]].to_string(index=False))
    else:
        print("  [ASSERT OK] 3x3 total == non-abstained rows and every "
              "row/column total == raw non-abstained counts")

    # ---- 2x2 derived from the 3x3 (exact mapping, no re-crosstab) --------
    yy = int(xtab.loc[["FULL", "PARTIAL"], "YES"].sum())
    yn = int(xtab.loc[["FULL", "PARTIAL"], ["PARTIAL", "NO"]].values.sum())
    ny = int(xtab.loc["NONE", "YES"])
    nn = int(xtab.loc["NONE", ["PARTIAL", "NO"]].values.sum())
    print("\n[2x2] derived from the 3x3 (non-abstained only)")
    print("  supported_yes = FULL or PARTIAL ; supported_no = NONE")
    print("  correct_yes   = YES ; correct_no = PARTIAL or NO")
    print(f"  supported={'yes':<4} correct={'yes':<4} : {yy}")
    print(f"  supported={'yes':<4} correct={'no':<4} : {yn}")
    print(f"  supported={'no':<4} correct={'yes':<4} : {ny}")
    print(f"  supported={'no':<4} correct={'no':<4} : {nn}")
    if yy + yn + ny + nn != grand:
        print(f"  [ASSERT FAIL] 2x2 sum {yy + yn + ny + nn} "
              f"!= 3x3 total {grand}")
    else:
        print(f"  [ASSERT OK] 2x2 sum == 3x3 total == {grand}")

    print("\n  Difference note: the earlier tables applied an abstained mask")
    print("  that was built BEFORE the frame was sorted/reindexed, so it")
    print("  selected the wrong rows (mixing NA rows in and valid rows out).")
    print("  The mask is now recomputed on the final frame, so every total")
    print("  reconciles with the raw non-abstained label counts.")

    print("\n[HALLUCINATION RATE]  (hallucinated, non-abstained only)")
    nh = merged[merged["hallucinated"].notna()]
    for grp in ["is_context_correct", "passage_answers_question"]:
        print(f"  by {grp}:")
        for val, g in nh.groupby(grp, dropna=False):
            print(f"    {str(val):<6} n={len(g):>4}  "
                  f"rate={g['hallucinated'].mean():.4f}")
else:
    print("\n  Nothing to merge - no valid judge files present yet.")
    print(f"  (drop batch_XXX.json files into {JUDGE_DIR})")

print("\n" + SEP)
print("STEP 15 COMPLETE")
print(SEP)