"""Step 17 - Tanglish retrieval experiment (Tamil vs mixed vs romanized).

Reads the validated Tanglish set (status OK / FIXED / colloquial_only), joins
to the Step 4 sample parquet for gold wiki_id / title / hit_at_1, runs an
ENTITY CHECK against the gold title (no model), then re-ranks the corpus with
multilingual-e5-base for three query variants (question_ta, question_mixed,
question_roman) using the existing faiss index.

Outputs:
  logs/step7a_entity_flags.csv  - entity-token drops (UTF-8 BOM)
  logs/step7a_summary.md        - all metrics tables
  data/processed/tanglish_retrieval_results.parquet - per-question results
"""
import os
import re
import sys
import time

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEP = "=" * 78

OUT_DIR = os.path.join("data", "processed")
LOG_DIR = os.path.join("logs")
CSV_PATH = os.path.join(OUT_DIR, "tanglish_set.csv")
SRC_PATH = os.path.join(OUT_DIR, "tanglish_source_full.parquet")
INDEX_PATH = os.path.join(OUT_DIR, "faiss_index.bin")
MAP_PATH = os.path.join(OUT_DIR, "corpus_id_map.parquet")
FLAG_CSV = os.path.join(LOG_DIR, "step7a_entity_flags.csv")
SUMMARY_MD = os.path.join(LOG_DIR, "step7a_summary.md")
RESULTS_PQ = os.path.join(OUT_DIR, "tanglish_retrieval_results.parquet")

MODEL_NAME = "intfloat/multilingual-e5-base"
DEVICE = "cuda"
MAX_SEQ_LEN = 512
BATCH_SIZE = 32
TOP_K = 10
QUERY_PREFIX = "query: "
VALID_STATUSES = ("OK", "FIXED", "colloquial_only")
TAMIL_TOKEN_RE = re.compile(r"[\u0B80-\u0BFF]+")
SEED = 42
N_BOOT = 2000
STATUSES = ("ta", "mixed", "roman")

t_start = time.time()


def line(label, value="", w=44):
    print(f"{label:<{w}} {value}", flush=True)


def section(title):
    print("\n" + SEP, flush=True)
    print(title, flush=True)
    print(SEP, flush=True)


def tamil_tokens(s):
    return [t for t in TAMIL_TOKEN_RE.findall(str(s))]


def metrics(ranks, scores_top1):
    """ranks: array 0..TOP_K (0 = gold not in top-k)."""
    r = np.asarray(ranks, dtype="int64")
    n = len(r)
    found = r > 0
    r1 = float((r == 1).mean())
    r3 = float((found & (r <= 3)).mean())
    r10 = float(found.mean())
    mrr = float(np.where(found, 1.0 / np.maximum(r, 1), 0.0).mean())
    ts = float(np.asarray(scores_top1).mean())
    return {"n": int(n), "recall@1": round(r1, 4), "recall@3": round(r3, 4),
            "recall@10": round(r10, 4), "mrr@10": round(mrr, 4),
            "mean_top1_score": round(ts, 4)}


def boot_ci(diff, lo_q=2.5, hi_q=97.5):
    rng = np.random.default_rng(SEED)
    draws = np.empty(N_BOOT)
    n = len(diff)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        draws[b] = diff[idx].mean()
    return float(np.percentile(draws, lo_q)), float(np.percentile(draws, hi_q))


def mcnemar(ha, hb):
    both = int(((ha == 1) & (hb == 1)).sum())
    only_a = int(((ha == 1) & (hb == 0)).sum())
    only_b = int(((ha == 0) & (hb == 1)).sum())
    both_miss = int(((ha == 0) & (hb == 0)).sum())
    return both, only_a, only_b, both_miss


# ------------------------------------------------------------------ load
section("[0] Load + join (status OK/FIXED/colloquial_only)")
csv_df = pd.read_csv(CSV_PATH)
usable = csv_df[csv_df["status"].isin(VALID_STATUSES)].copy()
print(f"  csv rows: {len(csv_df)} ; usable statuses: {len(usable)}",
      flush=True)
src = pd.read_parquet(SRC_PATH)
m = usable.merge(src[["id", "gold_wiki_id", "gold_title", "hit_at_1"]],
                 on="id", how="left")
assert m["gold_wiki_id"].notna().all(), "some usable rows lack gold info"
print(f"  joined rows with gold: {len(m)}", flush=True)
print(f"  hit_at_1 split: {int((m['hit_at_1'] == 1).sum())} hit / "
      f"{int((m['hit_at_1'] == 0).sum())} miss", flush=True)
print(f"  status split: {dict(m['status'].value_counts())}", flush=True)

id_map = pd.read_parquet(MAP_PATH)
index = faiss.read_index(INDEX_PATH)
row_to_wiki = id_map["wiki_id"].to_numpy()
assert index.ntotal == len(id_map)
assert (id_map["row_idx"].to_numpy() == np.arange(len(id_map))).all()
print(f"  index {type(index).__name__} ntotal={index.ntotal} dim={index.d}",
      flush=True)

# ------------------------------------------------------------- entity check
section("[1] ENTITY CHECK - Tamil tokens (4+ chars) whose first 4 chars "
        "occur in the gold title, missing from question_mixed")
flag_rows = []
for _, r in m.iterrows():
    ta = str(r["question_ta"])
    mx = str(r["question_mixed"])
    title = str(r["gold_title"])
    title_toks = [t for t in tamil_tokens(ta)
                  if len(t) >= 4 and t[:4] in title]
    dropped = [t for t in title_toks
               if t not in mx and t[:4] not in mx]
    if dropped:
        flag_rows.append({
            "id": int(r["id"]), "status": r["status"],
            "hit_at_1": int(r["hit_at_1"]),
            "gold_title": title,
            "dropped_title_tokens": "; ".join(dropped),
            "question_ta": ta, "question_mixed": mx,
        })
print(f"  rows with dropped title-token: {len(flag_rows)}", flush=True)
for f in flag_rows:
    print(f"  id {f['id']:<4} status={f['status']:<6} "
          f"dropped={f['dropped_title_tokens']}")
    print(f"      ta   : {f['question_ta']}")
    print(f"      mixed: {f['question_mixed']}")
flags_df = pd.DataFrame(flag_rows)
if len(flags_df):
    flags_df.to_csv(FLAG_CSV, index=False, encoding="utf-8-sig")
else:
    pd.DataFrame(columns=["id", "status", "hit_at_1", "gold_title",
                          "dropped_title_tokens", "question_ta",
                          "question_mixed"]).to_csv(
        FLAG_CSV, index=False, encoding="utf-8-sig")
print(f"  saved {FLAG_CSV}", flush=True)

# ----------------------------------------------------------------- model
section(f"[2] Load {MODEL_NAME} on {DEVICE}")
assert torch.cuda.is_available(), "cuda requested but unavailable"
model = SentenceTransformer(MODEL_NAME, device=DEVICE)
model.max_seq_length = MAX_SEQ_LEN
line("Embedding dim", model.get_embedding_dimension())
line("Device (auto_model)", str(next(model[0].auto_model.parameters()).device))

# --------------------------------------------------------------- retrieval
section("[3] Embed + search top-10 for the three query variants")
ids_list, questions_list, cond_list = [], [], []
for _, r in m.iterrows():
    for c in STATUSES:
        col = {"ta": "question_ta", "mixed": "question_mixed",
               "roman": "question_roman"}[c]
        ids_list.append(int(r["id"]))
        cond_list.append(c)
        questions_list.append(QUERY_PREFIX + str(r[col]))

t_emb = time.time()
q_emb = model.encode(
    questions_list, batch_size=BATCH_SIZE, convert_to_numpy=True,
    normalize_embeddings=True, show_progress_bar=False).astype("float32")
line("Embed time", f"{time.time() - t_emb:.1f} s")
line("Query embeddings shape", tuple(q_emb.shape))
line("Any NaN/Inf", bool(np.isnan(q_emb).any() or np.isinf(q_emb).any()))
assert q_emb.shape[1] == index.d

t_sea = time.time()
scores, ids_idx = index.search(q_emb, TOP_K)
line("Search time", f"{time.time() - t_sea:.2f} s")
line("scores / ids shape", tuple(scores.shape))

ids_array = np.array(ids_list)
cond_array = np.array(cond_list)
gold_wiki = m.set_index("id")["gold_wiki_id"].to_dict()

per = {}
for c in STATUSES:
    sel = cond_array == c
    srow = scores[sel]
    irow = ids_idx[sel]
    ids_c = ids_array[sel]
    ranks, top1 = [], []
    for gi, k2019, kg in zip(ids_c, irow, srow):
        g = gold_wiki[gi]
        rank = 0
        for pos, wid in enumerate(row_to_wiki[k2019], start=1):
            if wid == g:
                rank = pos
                break
        ranks.append(rank)
        top1.append(float(kg[0]))
    ranks = np.array(ranks)
    top1 = np.array(top1)
    per[c] = {"id": ids_c, "rank": ranks, "top1": top1}
    met = metrics(ranks, top1)
    print(f"  condition={c:<5} R@1={met['recall@1']:.4f} "
          f"R@3={met['recall@3']:.4f} R@10={met['recall@10']:.4f} "
          f"MRR={met['mrr@10']:.4f} top1={met['mean_top1_score']:.4f} "
          f"(n={met['n']})", flush=True)
    assert (met["recall@1"] <= met["recall@3"] <= met["recall@10"]), \
        f"monotonicity violated for {c}"

print("  monotonicity R@1 <= R@3 <= R@10: PASS for all conditions",
      flush=True)

# ------------------------------------------------- merged metrics object
m_metrics = {c: metrics(per[c]["rank"], per[c]["top1"]) for c in STATUSES}


# ----------------------------------------------------- paired statistics
section("[4] PAIRED STATISTICS - Recall@1 differences + McNemar (hit@1)")
h1 = {}
for c in STATUSES:
    h1[c] = (per[c]["rank"] == 1).astype(int)

for var in ("mixed", "roman"):
    diff = (h1["ta"] - h1[var]).astype(float)
    lo, hi = boot_ci(diff)
    b, oa, ob, bm = mcnemar(h1["ta"], h1[var])
    obs = float(diff.mean())
    print(f"  ta - {var:<5}: obs R@1 diff = {obs:+.4f}  "
          f"95% CI [{lo:+.4f}, {hi:+.4f}] "
          f"(bootstrap {N_BOOT}, seed {SEED})", flush=True)
    print(f"      McNemar: both_hit={b} only_ta={oa} only_{var}={ob} "
          f"both_miss={bm}", flush=True)

# --------------------------------------------------------- breakdowns
section("[5] BREAKDOWNS")
print("  (a) by original hit_at_1 (Step 2 retrieval of the Tamil question)"
      " - all conditions", flush=True)
by_hit = {}
for hv in (1, 0):
    sel = m["hit_at_1"].to_numpy() == hv
    row_ids = m["id"].to_numpy()[sel]
    idset = set(int(x) for x in row_ids)
    by_hit[hv] = {}
    for c in STATUSES:
        keep = np.array([int(x) in idset for x in per[c]["id"]])
        by_hit[hv][c] = metrics(per[c]["rank"][keep], per[c]["top1"][keep])
    print(f"    hit_at_1={'yes' if hv else 'no ':} "
          f"(n={len(row_ids)}): "
          + ", ".join(f"{c}: R@1={by_hit[hv][c]['recall@1']:.4f} "
                      f"R@10={by_hit[hv][c]['recall@10']:.4f} "
                      f"MRR={by_hit[hv][c]['mrr@10']:.4f}"
                      for c in STATUSES), flush=True)

print("  (b) mixed condition: status == colloquial_only vs rest", flush=True)
by_status = {}
for label, selm in (("colloquial_only",
                     m["status"] == "colloquial_only"),
                    ("rest", m["status"] != "colloquial_only")):
    row_ids = set(int(x) for x in m["id"].to_numpy()[selm.to_numpy()])
    keep = np.array([int(x) in row_ids for x in per["mixed"]["id"]])
    by_status[label] = metrics(per["mixed"]["rank"][keep],
                               per["mixed"]["top1"][keep])
    met = by_status[label]
    print(f"    mixed / {label:<14} (n={met['n']}): R@1={met['recall@1']:.4f} "
          f"R@3={met['recall@3']:.4f} R@10={met['recall@10']:.4f} "
          f"MRR={met['mrr@10']:.4f} top1={met['mean_top1_score']:.4f}",
          flush=True)

# --------------------------------------------------------------- outputs
section("[6] Save per-question results + summary")
out = pd.DataFrame({"id": ids_array[cond_array == "ta"]})
for c in STATUSES:
    sel = cond_array == c
    out[f"{c}_rank"] = per[c]["rank"]
    out[f"{c}_top1_score"] = np.round(per[c]["top1"], 6)
out = out.sort_values("id").reset_index(drop=True)
out.to_parquet(RESULTS_PQ, index=False)
line("Saved per-question", RESULTS_PQ)
line("Columns", list(out.columns))


def md_metrics_table(title, metmap, note=""):
    rows = "| condition | Recall@1 | Recall@3 | Recall@10 | MRR@10 | mean top-1 score |\n|---|---|---|---|---|---|\n"
    for c in STATUSES:
        met = metmap[c]
        rows += (f"| {c} | {met['recall@1']} | {met['recall@3']} | "
                 f"{met['recall@10']} | {met['mrr@10']} | "
                 f"{met['mean_top1_score']} |\n")
    return f"### {title}\n\n{note}{rows}\n"


md = f"""# Step 7a - Tanglish retrieval study (Tamil vs mixed-script vs romanized)

Run by `src/17_tanglish_retrieval.py` (`{MODEL_NAME}`, faiss top-{TOP_K}).
Per-question results: `data/processed/tanglish_retrieval_results.parquet`;
entity flags: `logs/step7a_entity_flags.csv`.

Rows: {len(m)} (status OK/FIXED/colloquial_only; NEEDS_DECISION excluded).
Gold = `gold_wiki_id` from the Step 4 sample; rank 0 = gold not in top-{TOP_K};
Recall@1 = rank == 1 (corrected convention). Asserted R@1 <= R@3 <= R@10.

## 1. Entity check (gold-title token retention in mixed script)

Rows with >= 1 title-token (4+ chars in `question_ta` sharing a 4-char prefix
with the gold title) missing from `question_mixed`: **{len(flag_rows)}** of {len(m)}.

| id | status | hit_at_1 | dropped title-tokens |
|---|---|---|---|
""" + "\n".join(
    f"| {f['id']} | {f['status']} | {f['hit_at_1']} | {f['dropped_title_tokens']} |"
    for f in flag_rows) + f"""

## 2. Retrieval metrics (all {len(m)} rows)

{md_metrics_table("All rows", m_metrics)}\
## 3. Paired statistics (Recall@1, hit at rank exactly 1)

| pair | obs diff | 95% CI (bootstrap {N_BOOT}, seed {SEED}) | both hit | only Tamil | only variant | both miss |
|---|---|---|---|---|---|---|
""" + "\n".join(
    f"| Tamil - {var} | "
    f"{(h1['ta'] - h1[var]).astype(float).mean():+.4f} | "
    f"[{boot_ci((h1['ta'] - h1[var]).astype(float))[0]:+.4f}, "
    f"{boot_ci((h1['ta'] - h1[var]).astype(float))[1]:+.4f}] | "
    f"{mcnemar(h1['ta'], h1[var])[0]} | {mcnemar(h1['ta'], h1[var])[1]} | "
    f"{mcnemar(h1['ta'], h1[var])[2]} | {mcnemar(h1['ta'], h1[var])[3]} |"
    for var in ("mixed", "roman")) + f"""

## 4. Breakdown (a) by original hit_at_1 (Step 2 retrieval of the Tamil question)

{md_metrics_table(f"Original hit_at_1 = yes (context retrieved at rank 1, n={by_hit[1]['ta']['n']})", by_hit[1])}\
{md_metrics_table(f"Original hit_at_1 = no (n={by_hit[0]['ta']['n']})", by_hit[0])}\
## 5. Breakdown (b) mixed condition by status

| group | n | Recall@1 | Recall@3 | Recall@10 | MRR@10 | mean top-1 |
|---|---|---|---|---|---|---|
""" + "\n".join(
    f"| {label} | {by_status[label]['n']} | {by_status[label]['recall@1']} | "
    f"{by_status[label]['recall@3']} | {by_status[label]['recall@10']} | "
    f"{by_status[label]['mrr@10']} | {by_status[label]['mean_top1_score']} |"
    for label in ("colloquial_only", "rest")) + f"""

## 6. Status counts

| status | count |
|---|---|
""" + "\n".join(f"| {s} | {int((m['status'] == s).sum())} |"
                for s in ("OK", "FIXED", "colloquial_only")) + f"""

*Rank convention: gold rank 0 = not in top-{TOP_K}; R@1 requires rank == 1
(Step 2's `rank <= 1` bug is not used).*
"""

with open(SUMMARY_MD, "w", encoding="utf-8") as f:
    f.write(md)
line("Saved summary", SUMMARY_MD)

print("\n" + SEP, flush=True)
print(f"STEP 17 COMPLETE  (total {time.time() - t_start:.1f} s)",
      flush=True)
print(SEP, flush=True)