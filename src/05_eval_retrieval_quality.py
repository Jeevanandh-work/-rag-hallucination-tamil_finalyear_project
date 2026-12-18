import os
import sys
import time

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEP = "=" * 78


def line(label, value):
    print(f"{label:<44} {value}")


def section(title):
    print("\n" + SEP)
    print(title)
    print(SEP)


OUT_DIR = os.path.join("data", "processed")
CORPUS_PATH = os.path.join(OUT_DIR, "retrieval_corpus.parquet")
EVAL_PATH = os.path.join(OUT_DIR, "eval_questions.parquet")
INDEX_PATH = os.path.join(OUT_DIR, "faiss_index.bin")
MAP_PATH = os.path.join(OUT_DIR, "corpus_id_map.parquet")
RESULTS_PATH = os.path.join(OUT_DIR, "retrieval_eval_results.parquet")

MODEL_NAME = "intfloat/multilingual-e5-base"
DEVICE = "cuda"
MAX_SEQ_LEN = 512
BATCH_SIZE = 128
TOP_K = 10
QUERY_PREFIX = "query: "

t_start = time.time()

print(SEP)
print("STEP 9 - EVALUATE RETRIEVAL QUALITY  |  multilingual-e5-base")
print(SEP)

section("[1] Loading artifacts")
corpus = pd.read_parquet(CORPUS_PATH)
eval_q = pd.read_parquet(EVAL_PATH)
id_map = pd.read_parquet(MAP_PATH)
index = faiss.read_index(INDEX_PATH)
line("Corpus rows", f"{len(corpus):,}")
line("Eval questions", f"{len(eval_q):,}")
line("id_map rows", f"{len(id_map):,}")
line("Index ntotal", f"{index.ntotal:,}")
line("Index class", type(index).__name__)
line("Index dimension", index.d)

section("[2] Alignment / integrity checks")
line("index.ntotal == corpus rows", index.ntotal == len(corpus))
line("id_map rows == corpus rows", len(id_map) == len(corpus))
line("id_map['row_idx'] == 0..N-1",
     bool((id_map["row_idx"].to_numpy() == np.arange(len(id_map))).all()))
line("id_map wiki_id aligned with corpus",
     bool((id_map["wiki_id"].to_numpy() == corpus["wiki_id"].astype(str).to_numpy()).all()))
row_to_wiki = id_map["wiki_id"].to_numpy()
line("id_map UNIQUE wiki_id", f"{id_map['wiki_id'].nunique():,}")

corpus_wiki = set(corpus["wiki_id"].astype(str))
eval_wiki = set(eval_q["wiki_id"].astype(str))
line("Eval wiki_ids missing from corpus", len(eval_wiki - corpus_wiki))

dup_wiki = id_map["wiki_id"].duplicated().sum()
line("Corpus wiki_ids appearing >1 time (ambiguous gold)", int(dup_wiki))

section("[3] Loading model for query encoding")
model = SentenceTransformer(MODEL_NAME, device=DEVICE)
model.max_seq_length = MAX_SEQ_LEN
line("Model", MODEL_NAME)
line("Device (first module)", str(next(model[0].auto_model.parameters()).device))
line("Embedding dim", model.get_embedding_dimension())
line("Query prefix (e5 convention)", repr(QUERY_PREFIX))

section("[4] Embedding eval questions")
questions = ["query: " + q for q in eval_q["question"].tolist()]
line("Example prefixed query", questions[0][:140])
t_embed = time.time()
q_emb = model.encode(
    questions,
    batch_size=BATCH_SIZE,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=False,
).astype("float32")
embed_time = time.time() - t_embed
line("Query embedding shape", tuple(q_emb.shape))
line("Query embedding time", f"{embed_time:.1f} s")
line("Query L2 norm min / max",
     f"{np.linalg.norm(q_emb, axis=1).min():.6f} / "
     f"{np.linalg.norm(q_emb, axis=1).max():.6f}")
line("Any NaN/Inf in query embeddings",
     bool(np.isnan(q_emb).any() or np.isinf(q_emb).any()))
line("Query dim matches index dim", q_emb.shape[1] == index.d)

section("[5] Retrieving top-10 for every question")
t_search = time.time()
scores, ids = index.search(q_emb, TOP_K)
search_time = time.time() - t_search
line("scores shape", tuple(scores.shape))
line("ids shape", tuple(ids.shape))
line("Search time", f"{search_time:.2f} s")
line("Any -1 (missing) id returned", bool((ids == -1).any()))
line("Any NaN score returned", bool(np.isnan(scores).any()))
retrieved_wiki = [[row_to_wiki[i] for i in row] for row in ids]

section("[6] Computing Recall@k and MRR@10")
gold = eval_q["wiki_id"].astype(str).to_numpy()
ranks = []
for gi, rw in zip(gold, retrieved_wiki):
    rank = 0
    for pos, wid in enumerate(rw, start=1):
        if wid == gi:
            rank = pos
            break
    ranks.append(rank)
ranks = np.array(ranks, dtype="int64")

n = len(gold)
found = ranks >= 1
hit1 = ranks == 1
hit3 = found & (ranks <= 3)
hit10 = found & (ranks <= TOP_K)
r1 = float(hit1.mean())
r3 = float(hit3.mean())
r10 = float(hit10.mean())
rr = np.where(hit10, 1.0 / np.maximum(ranks, 1), 0.0)
mrr = float(rr.mean())

line("Questions evaluated", f"{n:,}")
line("Recall@1", f"{r1:.4f}  ({int(hit1.sum()):,}/{n:,})")
line("Recall@3", f"{r3:.4f}  ({int(hit3.sum()):,}/{n:,})")
line(f"Recall@{TOP_K}", f"{r10:.4f}  ({int(hit10.sum()):,}/{n:,})")
line(f"MRR@{TOP_K}", f"{mrr:.4f}")

section("[7] Rank distribution / diagnostics")
line("Questions with zero valid retrieval", int((ranks == 0).sum()))
line("  -> share of eval set", f"{(ranks == 0).mean():.4f}")
line("Mean gold score (top-10 max)",
     f"{np.mean([s.max() for s in scores]):.4f}")
line("Mean top-1 score", f"{scores[:, 0].mean():.4f}")
line("Mean top-1 score when gold@1",
     f"{scores[hit1, 0].mean():.4f}" if hit1.any() else "n/a")
line("Mean top-1 score when NOT gold@1",
     f"{scores[~hit1, 0].mean():.4f}" if (~hit1).any() else "n/a")
for lo, hi in [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10)]:
    c = int(((ranks >= lo) & (ranks <= hi)).sum())
    label = f"{lo}-{hi}" if lo != hi else f"{lo}"
    line(f"  rank {label}", f"{c:,} ({c / n:.4f})")
c = int((ranks > TOP_K).sum())
line(f"  rank >{TOP_K} (in index but below top-k)", f"{c:,} ({c / n:.4f})")
c = int((ranks == 0).sum())
line(f"  rank 0 (gold NOT retrieved)", f"{c:,} ({c / n:.4f})")
line("Histogram sums to n", int(sum([
    int(((ranks >= lo) & (ranks <= hi)).sum()) for lo, hi in
    [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10)]
]) + int((ranks > TOP_K).sum()) + int((ranks == 0).sum())) == n)

section("[8] Saving per-question results")
results = pd.DataFrame({
    "question": eval_q["question"].tolist(),
    "gold_wiki_id": gold.tolist(),
    "retrieved_wiki_ids_top10": [list(r) for r in retrieved_wiki],
    "rank_of_gold": ranks.tolist(),
    "top10_scores": [list(map(float, row)) for row in scores],
    "retrieved_titles_top10": [
        [str(id_map["title"].iloc[i]) for i in row] for row in ids
    ],
    "hit_at_1": hit1.astype(int).tolist(),
    "hit_at_3": hit3.astype(int).tolist(),
    "hit_at_10": hit10.astype(int).tolist(),
    "reciprocal_rank_at_10": rr.tolist(),
})
results.to_parquet(RESULTS_PATH, index=False)
line("Saved", RESULTS_PATH)
line("File size", f"{os.path.getsize(RESULTS_PATH) / 1024 ** 2:.2f} MiB")
line("Rows", f"{len(results):,}")
line("Columns", list(results.columns))

section("[9] Verification (re-read from disk)")
chk = pd.read_parquet(RESULTS_PATH)
line("Rows on disk", f"{len(chk):,}")
line("Columns on disk", list(chk.columns))
line("Every row has 10 retrieved ids",
     bool(chk["retrieved_wiki_ids_top10"].map(len).eq(10).all()))
line("rank_of_gold in [0, 10]", bool(chk["rank_of_gold"].between(0, TOP_K).all()))
ind_h1 = np.array([r == 1 for r in chk["rank_of_gold"]])
ind_h3 = np.array([1 <= r <= 3 for r in chk["rank_of_gold"]])
ind_h10 = np.array([1 <= r <= TOP_K for r in chk["rank_of_gold"]])
ind_rr = np.array([(1.0 / r if 1 <= r <= TOP_K else 0.0) for r in chk["rank_of_gold"]])
line("INDEPENDENT Recall@1 matches", abs(ind_h1.mean() - r1) < 1e-9)
line("INDEPENDENT Recall@3 matches", abs(ind_h3.mean() - r3) < 1e-9)
line("INDEPENDENT Recall@10 matches", abs(ind_h10.mean() - r10) < 1e-9)
line("INDEPENDENT MRR@10 matches", abs(ind_rr.mean() - mrr) < 1e-9)
line("Recall@1 <= Recall@3 <= Recall@10", r1 <= r3 <= r10)
line("MRR@10 <= Recall@1", mrr <= r1)
line("gold_wiki_id all in corpus", bool(set(chk["gold_wiki_id"]).issubset(corpus_wiki)))

section("[10] Sample retrieval results")
print(f"{'rank':<6}{'hit':<6}{'score':<9}gold_wiki_id / retrieved_wiki_id")
for i in [0, 1, 2, 3, 4]:
    row = results.iloc[i]
    r = int(row["rank_of_gold"])
    print(f"\nQ{i + 1}: {row['question'][:90]}")
    print(f"  gold={row['gold_wiki_id']}  rank_of_gold={r if r else 'NOT IN TOP-10'}")
    for pos in range(TOP_K):
        wid = row["retrieved_wiki_ids_top10"][pos]
        mark = "<= GOLD" if wid == row["gold_wiki_id"] else ""
        print(f"    {pos + 1:>2}. score={row['top10_scores'][pos]:.4f} "
              f"wiki_id={wid} {mark}")

line("\nTotal wall-clock time", f"{time.time() - t_start:.1f} s")

print("\n" + SEP)
print("STEP 9 COMPLETE")
print(SEP)