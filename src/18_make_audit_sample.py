"""Step 18 - Build a blind 60-item audit sample from judge labels (CPU-only).

Loads data/processed/labels_judge1.parquet + the batch texts, drops the 12
pilot ids (batch_000), samples the requested strata (seed 42), shuffles, and
writes:
  data/labeling/audit/audit_sheet.txt   - blind sheet (no labels/rationale)
  data/labeling/audit/audit_key.parquet - PRIVATE key with all judge labels
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEP = "=" * 78
LABELS_PATH = os.path.join("data", "processed", "labels_judge1.parquet")
BATCH_DIR = os.path.join("data", "labeling", "batches")
AUDIT_DIR = os.path.join("data", "labeling", "audit")
SHEET_PATH = os.path.join(AUDIT_DIR, "audit_sheet.txt")
KEY_PATH = os.path.join(AUDIT_DIR, "audit_key.parquet")
SEED = 42
TOTAL = 60

ITEM_RE = re.compile(r"^=== ITEM id=(\d+) ===$", re.M)
FIELD_PREFIX = {"QUESTION: ": "question", "PASSAGE: ": "passage",
                "GOLD: ": "gold", "ANSWER: ": "answer"}


def parse_batch(path):
    txt = open(path, encoding="utf-8").read()
    parts = ITEM_RE.split(txt)
    out = {}
    for i in range(1, len(parts), 2):
        qid = int(parts[i])
        rec = {}
        for line in parts[i + 1].splitlines():
            for pref, col in FIELD_PREFIX.items():
                if line.startswith(pref):
                    rec[col] = line[len(pref):]
        out[qid] = rec
    return out


def stratum_mask(d, name):
    na = d["abstained"] == False  # noqa: E712
    if name == "S6":
        return d["abstained"] == True  # noqa: E712
    conds = {
        "S1": (d["supported"] == "FULL") & (d["correct"] == "NO"),
        "S2": (d["supported"] == "NONE") & (d["correct"] == "YES"),
        "S3": (d["supported"] == "FULL") & (d["correct"] == "YES"),
        "S4": (d["supported"] == "PARTIAL"),
        "S5": (d["supported"] == "NONE") & (d["correct"] == "NO"),
        "S7": (d["supported"] == "FULL") & (d["correct"] == "PARTIAL"),
        "S8": (d["supported"] == "NONE") & (d["correct"] == "PARTIAL"),
    }
    return conds[name] & na


REQUESTED = {"S1": 10, "S2": 8, "S3": 10, "S4": 10,
             "S5": 12, "S6": 4, "S7": 3, "S8": 3}
ORDER = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]

print(SEP)
print("STEP 18 - BUILD BLIND AUDIT SAMPLE (seed 42)")
print(SEP)

# ------------------------------------------------------------------ inputs
labels = pd.read_parquet(LABELS_PATH)
batch_files = sorted(glob.glob(os.path.join(BATCH_DIR, "batch_0*.txt")))
texts = {}
for f in batch_files:
    texts.update(parse_batch(f))
print(f"  labels rows           : {len(labels)}")
print(f"  batch files parsed    : {len(batch_files)} ({len(texts)} items)")

pilot_ids = set(parse_batch(os.path.join(BATCH_DIR, "batch_000.txt")))
print(f"  pilot ids (batch_000) : {len(pilot_ids)}  -> excluded")

text_df = pd.DataFrame([{"id": k, **v} for k, v in texts.items()])
work = labels.merge(text_df, on="id", how="inner")
work = work[~work["id"].isin(pilot_ids)].copy()
print(f"  labeled items in texts: {len(work)} after pilot exclusion")
assert work[["question", "passage", "gold", "answer"]].notna().all().all()

# ------------------------------------------------------------------ sample
print("\n[1] Stratified sample")
chosen = {}          # id -> stratum
per = {}
for name in ORDER:
    m = stratum_mask(work, name)
    pool = work[m & ~work["id"].isin(chosen)]
    available = int(m.sum())
    n = min(REQUESTED[name], len(pool))
    pick = pool.sample(n=n, random_state=SEED)
    for qid in pick["id"]:
        chosen[int(qid)] = name
    per[name] = {"requested": REQUESTED[name], "available": available,
                 "selected": n}

deficit = TOTAL - len(chosen)
topup = 0
if deficit > 0:
    pool = work[stratum_mask(work, "S5") & ~work["id"].isin(chosen)]
    n = min(deficit, len(pool))
    pick = pool.sample(n=n, random_state=SEED)
    for qid in pick["id"]:
        chosen[int(qid)] = "S5"
    topup = n
    deficit -= n

for name in ORDER:
    p = per[name]
    flag = "" if p["selected"] == p["requested"] else "  <-- short"
    print(f"  {name}: requested {p['requested']:>2} | available "
          f"{p['available']:>3} | selected {p['selected']:>2}{flag}")
if topup:
    print(f"  top-up from S5 (NONE & NO): +{topup}")
print(f"  TOTAL selected: {len(chosen)}")

# ------------------------------------------------------------------ order
sel = work[work["id"].isin(chosen)].copy()
sel["stratum"] = sel["id"].map(lambda x: chosen[int(x)])
sel = sel.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
sel["audit_no"] = np.arange(1, len(sel) + 1)
assert len(sel) == TOTAL, f"expected {TOTAL} items, got {len(sel)}"
assert sel["id"].is_unique

# ------------------------------------------------------------------ sheet
os.makedirs(AUDIT_DIR, exist_ok=True)
blocks = []
for _, r in sel.sort_values("audit_no").iterrows():
    blocks.append(
        f"=== AUDIT {int(r['audit_no'])} (id={int(r['id'])}) ===\n"
        f"QUESTION: {r['question']}\n"
        f"PASSAGE: {r['passage']}\n"
        f"GOLD: {r['gold']}\n"
        f"ANSWER: {r['answer']}\n"
        "LABEL: supported= correct= abstained="
    )
sheet = "\n\n".join(blocks) + "\n"
with open(SHEET_PATH, "w", encoding="utf-8") as f:
    f.write(sheet)
print(f"\n[2] Wrote blind sheet: {SHEET_PATH}")

key_cols = ["audit_no", "id", "stratum", "passage_answers_question",
            "abstained", "supported", "correct", "incomplete", "off_topic",
            "rationale", "is_context_correct", "truncated_greedy",
            "hit_at_1", "top1_score", "hallucinated", "hallucinated_strict"]
sel[key_cols].sort_values("audit_no").to_parquet(KEY_PATH, index=False)
print(f"    Wrote PRIVATE key  : {KEY_PATH}  (rows={len(sel)})")

# ------------------------------------------------------------------ checks
print("\n[3] Leak check on audit_sheet.txt")
no_label = "\n".join(
    ln for ln in sheet.splitlines() if not ln.startswith("LABEL:"))
checks = {
    "rationale": (sheet.count("rationale"), sheet),
    "FULL": (sheet.count("FULL"), sheet),
    "PARTIAL (outside LABEL lines)": (no_label.count("PARTIAL"), no_label),
    "stratum": (sheet.count("stratum"), sheet),
}
all_clean = True
for tok, (cnt, blob) in checks.items():
    print(f"  '{tok}': {cnt} occurrence(s)")
    if cnt:
        all_clean = False
        lines = [i + 1 for i, ln in enumerate(blob.splitlines())
                 if tok.split(" ")[0] in ln]
        print(f"    found on sheet line(s): {lines[:10]}")
print(f"  RESULT: {'PASS - no forbidden strings' if all_clean else 'FAIL'}")

print(f"\n  sheet blocks: {len(blocks)} | key rows: {len(sel)}")
print(f"  pilot ids present in sheet: "
      f"{bool(sel['id'].isin(pilot_ids).any())}")
print("\n" + SEP)
print("STEP 18 COMPLETE")
print(SEP)