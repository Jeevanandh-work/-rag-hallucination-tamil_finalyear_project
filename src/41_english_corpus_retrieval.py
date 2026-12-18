"""Build and evaluate the English Indic-Rag-Suite retrieval corpus."""
import os
import re
import shutil
import sys
import time

os.environ["HF_HOME"] = r"D:\hf_cache"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import faiss
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEP = "=" * 78
REPO_ID = "ai4bharat/Indic-Rag-Suite"
CONFIG = "en"
SEED = 42
CORPUS_SIZE = 50_000
EVAL_SIZE = 1_000
MODEL_NAME = "intfloat/multilingual-e5-base"
DEVICE = "cuda"
MAX_SEQ_LEN = 512
BATCH_SIZE = 128
CHUNK = 5000
TOP_K = 10
PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "
OUT_DIR = os.path.join("data", "processed_en")
CORPUS_PATH = os.path.join(OUT_DIR, "retrieval_corpus.parquet")
EVAL_PATH = os.path.join(OUT_DIR, "eval_questions.parquet")
EMB_PATH = os.path.join(OUT_DIR, "passage_embeddings.npy")
INDEX_PATH = os.path.join(OUT_DIR, "faiss_index.bin")
MAP_PATH = os.path.join(OUT_DIR, "corpus_id_map.parquet")
RESULTS_PATH = os.path.join(OUT_DIR, "retrieval_eval_results.parquet")
OUT_MD = os.path.join("logs", "step12_english_retrieval.md")
STEP2_PATH = os.path.join("logs", "step2_summary.md")
CORPUS_COLS = ["wiki_id", "title", "paragraph", "url"]
EVAL_COLS = ["question", "answer", "reasoning", "wiki_id", "title"]


def line(label, value):
    print(f"{label:<44} {value}", flush=True)


def section(title):
    print("\n" + SEP)
    print(title)
    print(SEP, flush=True)


def print_frame_schema(label, frame):
    print(f"{label} columns and dtypes:")
    for column, dtype in frame.dtypes.items():
        print(f"  {column}: {dtype}")


def preflight():
    section("[0] Hugging Face size and cache-space preflight")
    api = HfApi()
    files = []
    for item in api.list_repo_tree(
            REPO_ID, path_in_repo="data", repo_type="dataset"):
        path = getattr(item, "path", "")
        size = getattr(item, "size", None)
        if path.endswith("en_data.parquet"):
            files.append((path, size))

    if not files or any(size is None for _, size in files):
        info = api.dataset_info(REPO_ID, files_metadata=True)
        files = [
            (item.rfilename, getattr(item, "size", None))
            for item in info.siblings
            if item.rfilename.endswith("en_data.parquet")
        ]
    if len(files) != 1 or files[0][1] is None:
        raise RuntimeError(
            f"Expected one sized en_data.parquet in {REPO_ID}, found {files}")

    file_path, file_size = files[0]
    hf_home = os.environ.get("HF_HOME", ".")
    free_bytes = shutil.disk_usage(hf_home).free
    print(file_path, round(file_size / 1024**3, 2), "GiB")
    print("HF_HOME:", hf_home, "| free GiB:",
          round(free_bytes / 1024**3, 1))
    if file_size > 15 * 1024**3:
        report = [
            "# Step 12 - English retrieval",
            "",
            f"- Preflight stopped before download: `{file_path}` is "
            f"{file_size / 1024**3:.2f} GiB, above the 15 GiB limit.",
            f"- HF_HOME free space: {free_bytes / 1024**3:.1f} GiB.",
        ]
        os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
        with open(OUT_MD, "w", encoding="utf-8") as file:
            file.write("\n".join(report) + "\n")
        print("\n".join(report), flush=True)
        return None
    return {
        "path": file_path,
        "size_bytes": int(file_size),
        "free_bytes": int(free_bytes),
    }


def build_corpus_and_eval():
    section("[1] Loading English config and sampling corpus/evaluation rows")
    ds = load_dataset(REPO_ID, CONFIG, split="train")
    line("Repo / config", f"{REPO_ID} / {CONFIG}")
    line("Total rows (non-deduplicated)", f"{len(ds):,}")
    print("English source columns and dtypes:")
    for column in ds.column_names:
        print(f"  {column}: {ds.features[column]}")
    required = set(CORPUS_COLS + EVAL_COLS)
    missing = sorted(required - set(ds.column_names))
    if missing:
        raise ValueError(f"English dataset missing required columns: {missing}")

    wiki_ids = pd.Series(
        ds.data.column("wiki_id").combine_chunks().to_pylist(), dtype=object)
    line("wiki_id nulls", int(wiki_ids.isna().sum()))
    line("wiki_id empty strings", int((wiki_ids == "").sum()))
    unique_wiki_count = int(wiki_ids.nunique())
    line("UNIQUE wiki_id (dedup pool size)", f"{unique_wiki_count:,}")

    first_mask = ~wiki_ids.duplicated()
    first_rows = np.flatnonzero(first_mask.to_numpy())
    pool = ds.select(first_rows.tolist()).to_pandas()[CORPUS_COLS]
    print_frame_schema("English deduplicated corpus pool", pool)
    if len(pool) < CORPUS_SIZE:
        raise ValueError(
            f"Need {CORPUS_SIZE} unique wiki_id; found {len(pool)}")
    corpus = pool.sample(
        n=CORPUS_SIZE, random_state=SEED)[CORPUS_COLS].reset_index(drop=True)
    line("Sampled corpus rows", f"{len(corpus):,}")
    line("Corpus UNIQUE wiki_id", f"{corpus['wiki_id'].nunique():,}")
    print_frame_schema("English sampled corpus", corpus)

    corpus_wiki_set = set(corpus["wiki_id"].tolist())
    in_corpus_mask = wiki_ids.isin(corpus_wiki_set).to_numpy()
    candidate_rows = np.flatnonzero(in_corpus_mask)
    line("Rows whose wiki_id is in corpus", f"{len(candidate_rows):,}")
    if len(candidate_rows) < EVAL_SIZE:
        raise ValueError(
            f"Need {EVAL_SIZE} eval candidates; found {len(candidate_rows)}")
    eval_positions = pd.Series(candidate_rows).sample(
        n=EVAL_SIZE, random_state=SEED).sort_values().to_numpy()
    eval_q = ds.select(eval_positions.tolist()).to_pandas()[
        EVAL_COLS].reset_index(drop=True)
    print_frame_schema("English sampled evaluation questions", eval_q)
    if not set(eval_q["wiki_id"]).issubset(corpus_wiki_set):
        raise ValueError("An evaluation wiki_id is missing from the corpus")
    if len(eval_q) != EVAL_SIZE:
        raise ValueError(f"Expected {EVAL_SIZE} eval questions")

    os.makedirs(OUT_DIR, exist_ok=True)
    corpus.to_parquet(CORPUS_PATH, index=False)
    eval_q.to_parquet(EVAL_PATH, index=False)
    line("Saved corpus", CORPUS_PATH)
    line("Saved evaluation questions", EVAL_PATH)
    line("Source rows", f"{len(ds):,}")
    line("Unique source wiki_id", f"{unique_wiki_count:,}")
    return len(ds), unique_wiki_count


def build_index():
    section("[2] Embedding corpus and building FAISS index")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the requested GPU embeddings")
    corpus = pd.read_parquet(CORPUS_PATH)
    print_frame_schema("retrieval_corpus.parquet", corpus)
    if len(corpus) != CORPUS_SIZE:
        raise ValueError(f"Expected {CORPUS_SIZE} corpus rows")
    line("UNIQUE wiki_id", f"{corpus['wiki_id'].nunique():,}")
    line("GPU name", torch.cuda.get_device_name(0))

    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    model.max_seq_length = MAX_SEQ_LEN
    line("Model", MODEL_NAME)
    line("Embedding dim", model.get_embedding_dimension())
    line("max_seq_length", model.max_seq_length)
    passages = [PASSAGE_PREFIX + passage
                for passage in corpus["paragraph"].tolist()]
    n_chunks = (len(passages) + CHUNK - 1) // CHUNK
    chunks = []
    resume_from = 0
    if os.path.exists(EMB_PATH):
        cached = np.load(EMB_PATH)
        if cached.shape == (
                len(passages), model.get_embedding_dimension()):
            n_done = cached.shape[0] // CHUNK
            chunks = [
                cached[i * CHUNK:min((i + 1) * CHUNK, len(passages))]
                .astype("float32")
                for i in range(n_done)
            ]
            resume_from = len(cached)
            print(f"Resuming embedding checkpoint at {resume_from:,} rows")
        else:
            print("Embedding checkpoint shape mismatch; recomputing")

    embed_time = 0.0
    for chunk_index in range(resume_from // CHUNK, n_chunks):
        lo = chunk_index * CHUNK
        hi = min((chunk_index + 1) * CHUNK, len(passages))
        started = time.time()
        vectors = model.encode(
            passages[lo:hi],
            batch_size=BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        chunks.append(vectors.astype("float32"))
        embed_time += time.time() - started
        np.save(EMB_PATH, np.vstack(chunks))
        print(
            f"Embedded chunk {chunk_index + 1}/{n_chunks}: "
            f"rows {lo:,}-{hi:,}; elapsed {embed_time:.1f}s",
            flush=True)

    embeddings = np.vstack(chunks)
    if embeddings.shape != (CORPUS_SIZE, model.get_embedding_dimension()):
        raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite corpus embedding found")
    norms = np.linalg.norm(embeddings, axis=1)
    if np.any(norms == 0):
        raise ValueError("All-zero corpus embedding found")
    line("Embedding shape", tuple(embeddings.shape))
    line("Embedding dtype", embeddings.dtype)
    line("Embedding norm min / mean / max",
         f"{norms.min():.6f} / {norms.mean():.6f} / {norms.max():.6f}")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, INDEX_PATH)
    id_map = pd.DataFrame({
        "row_idx": np.arange(len(corpus), dtype="int64"),
        "wiki_id": corpus["wiki_id"].astype(str).to_numpy(),
        "title": corpus["title"].astype(str).to_numpy(),
    })
    id_map.to_parquet(MAP_PATH, index=False)
    line("Index class", type(index).__name__)
    line("Index vectors", f"{index.ntotal:,}")
    line("Saved index", INDEX_PATH)
    line("Saved id map", MAP_PATH)
    del model, embeddings, chunks, passages
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def read_tamil_metrics():
    with open(STEP2_PATH, "r", encoding="utf-8") as file:
        text = file.read()
    metrics = {}
    patterns = {
        "Recall@1": r"\|\s*\*\*Recall@1\*\*\s*\|\s*\*\*([0-9.]+)\*\*",
        "Recall@10": r"\|\s*\*\*Recall@10\*\*\s*\|\s*\*\*([0-9.]+)\*\*",
        "MRR@10": r"\|\s*\*\*MRR@10\*\*\s*\|\s*\*\*([0-9.]+)\*\*",
        "Miss rate": (
            r"\|\s*Gold never retrieved \(rank 0\)\s*\|\s*([0-9.]+)"),
    }
    for name, pattern in patterns.items():
        match = re.search(pattern, text)
        if match is None:
            raise ValueError(f"Unable to read {name} from step2_summary.md")
        metrics[name] = float(match.group(1))
    return metrics


def evaluate_retrieval():
    section("[3] Evaluating top-10 retrieval")
    corpus = pd.read_parquet(CORPUS_PATH)
    eval_q = pd.read_parquet(EVAL_PATH)
    id_map = pd.read_parquet(MAP_PATH)
    print_frame_schema("retrieval_corpus.parquet", corpus)
    print_frame_schema("eval_questions.parquet", eval_q)
    print_frame_schema("corpus_id_map.parquet", id_map)
    index = faiss.read_index(INDEX_PATH)
    if index.ntotal != len(corpus) or len(id_map) != len(corpus):
        raise ValueError("FAISS index, id map and corpus are misaligned")
    if not np.array_equal(id_map["row_idx"].to_numpy(),
                          np.arange(len(corpus))):
        raise ValueError("id_map row_idx is not contiguous")
    row_to_wiki = id_map["wiki_id"].astype(str).to_numpy()
    if not np.array_equal(
            row_to_wiki, corpus["wiki_id"].astype(str).to_numpy()):
        raise ValueError("id_map wiki_id order does not match corpus")
    corpus_wiki = set(row_to_wiki)
    eval_wiki = set(eval_q["wiki_id"].astype(str))
    if not eval_wiki.issubset(corpus_wiki):
        raise ValueError("Evaluation gold wiki_id is outside corpus")
    line("Index ntotal", f"{index.ntotal:,}")
    line("Index dimension", index.d)

    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    model.max_seq_length = MAX_SEQ_LEN
    questions = [QUERY_PREFIX + question
                 for question in eval_q["question"].tolist()]
    query_embeddings = model.encode(
        questions,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")
    if query_embeddings.shape[1] != index.d:
        raise ValueError("Query and index embedding dimensions differ")
    scores, retrieved_ids = index.search(query_embeddings, TOP_K)
    if np.any(retrieved_ids < 0):
        raise ValueError("FAISS returned a missing row id")
    retrieved_wiki = [[row_to_wiki[i] for i in row]
                      for row in retrieved_ids]

    gold = eval_q["wiki_id"].astype(str).to_numpy()
    ranks = []
    for gold_id, retrieved in zip(gold, retrieved_wiki):
        rank = 0
        for position, wiki_id in enumerate(retrieved, start=1):
            if wiki_id == gold_id:
                rank = position
                break
        ranks.append(rank)
    ranks = np.asarray(ranks, dtype="int64")
    if len(ranks) != EVAL_SIZE:
        raise ValueError(f"Expected {EVAL_SIZE} retrieval results")
    hit1 = ranks == 1
    hit3 = (ranks >= 1) & (ranks <= 3)
    hit10 = (ranks >= 1) & (ranks <= TOP_K)
    reciprocal_rank = np.where(
        hit10, 1.0 / np.maximum(ranks, 1), 0.0)
    metrics = {
        "Recall@1": float(hit1.mean()),
        "Recall@3": float(hit3.mean()),
        "Recall@10": float(hit10.mean()),
        "MRR@10": float(reciprocal_rank.mean()),
        "Miss rate": float((ranks == 0).mean()),
    }
    line("Questions evaluated", f"{len(gold):,}")
    for name, value in metrics.items():
        line(name, f"{value:.4f}")
    line("Gold never retrieved", f"{int((ranks == 0).sum()):,}")

    top1_scores = scores[:, 0]
    top1_hit_mean = float(top1_scores[hit1].mean()) if hit1.any() else np.nan
    top1_miss_mean = float(top1_scores[~hit1].mean()) if (~hit1).any() else np.nan
    line("Mean top-1 similarity for hits", f"{top1_hit_mean:.4f}")
    line("Mean top-1 similarity for misses", f"{top1_miss_mean:.4f}")

    gold_paragraphs = corpus.assign(
        _wiki_id=corpus["wiki_id"].astype(str)
    ).set_index("_wiki_id")["paragraph"]
    gold_lengths = np.asarray([
        len(str(gold_paragraphs.loc[wiki_id])) for wiki_id in gold
    ], dtype=int)
    bins = [
        ("0-40", 0, 40),
        ("41-80", 41, 80),
        ("81-150", 81, 150),
        ("151-300", 151, 300),
        ("301+", 301, np.iinfo(np.int64).max),
    ]
    length_rows = []
    for label, lower, upper in bins:
        selected = (gold_lengths >= lower) & (gold_lengths <= upper)
        count = int(selected.sum())
        miss_rate = float((ranks[selected] == 0).mean()) if count else np.nan
        length_rows.append((label, count, miss_rate))
    results = pd.DataFrame({
        "question": eval_q["question"].tolist(),
        "gold_wiki_id": gold.tolist(),
        "retrieved_wiki_ids_top10": [list(row) for row in retrieved_wiki],
        "rank_of_gold": ranks.tolist(),
        "top10_scores": [list(map(float, row)) for row in scores],
        "retrieved_titles_top10": [
            [str(id_map["title"].iloc[i]) for i in row]
            for row in retrieved_ids
        ],
        "hit_at_1": hit1.astype(int).tolist(),
        "hit_at_3": hit3.astype(int).tolist(),
        "hit_at_10": hit10.astype(int).tolist(),
        "reciprocal_rank_at_10": reciprocal_rank.tolist(),
    })
    results.to_parquet(RESULTS_PATH, index=False)
    line("Saved per-question results", RESULTS_PATH)
    checked = pd.read_parquet(RESULTS_PATH)
    print_frame_schema("retrieval_eval_results.parquet", checked)
    if len(checked) != EVAL_SIZE:
        raise ValueError("Saved retrieval results row count mismatch")
    return metrics, length_rows, top1_hit_mean, top1_miss_mean


def make_report(preflight_result, source_rows, unique_wiki_ids,
                metrics, length_rows, top1_hit_mean, top1_miss_mean):
    tamil = read_tamil_metrics()
    comparisons = [
        ("Recall@1", metrics["Recall@1"], tamil["Recall@1"]),
        ("Recall@10", metrics["Recall@10"], tamil["Recall@10"]),
        ("MRR@10", metrics["MRR@10"], tamil["MRR@10"]),
        ("Miss rate", metrics["Miss rate"], tamil["Miss rate"]),
    ]
    report = [
        "# Step 12 - English corpus and retrieval",
        "",
        f"- Source: `{REPO_ID}`, config `{CONFIG}`, split `train`.",
        f"- Preflight file: `{preflight_result['path']}`, "
        f"{preflight_result['size_bytes'] / 1024**3:.2f} GiB; "
        f"HF_HOME free space: {preflight_result['free_bytes'] / 1024**3:.1f} GiB.",
        f"- Source rows: {source_rows:,}; unique `wiki_id`: "
        f"{unique_wiki_ids:,}.",
        f"- Corpus: {CORPUS_SIZE:,} unique articles; evaluation questions: "
        f"{EVAL_SIZE:,}; sampling seed: {SEED}.",
        f"- Embedding: `{MODEL_NAME}`, CUDA, passage/query prefixes, "
        f"max sequence length {MAX_SEQ_LEN}, batch size {BATCH_SIZE}, "
        "L2-normalized embeddings, chunk size 5,000.",
        "",
        "## Retrieval metrics",
        "",
        "| Metric | English | Tamil (step 2) | English - Tamil |",
        "|---|---:|---:|---:|",
    ]
    for name, english, tamil_value in comparisons:
        report.append(
            f"| {name} | {english:.4f} | {tamil_value:.4f} | "
            f"{english - tamil_value:+.4f} |")
    report += [
        "",
        f"- Recall@3: {metrics['Recall@3']:.4f}.",
        f"- Gold not in top 10 (rank 0): {metrics['Miss rate']:.4f} "
        f"({int(metrics['Miss rate'] * EVAL_SIZE)}/{EVAL_SIZE}).",
        f"- Mean top-1 similarity, gold at rank 1: {top1_hit_mean:.4f}.",
        f"- Mean top-1 similarity, gold not at rank 1: {top1_miss_mean:.4f}.",
        "",
        "## Miss rate by gold-passage length",
        "",
        "| Gold passage length (characters) | n | Miss rate |",
        "|---|---:|---:|",
    ]
    for label, count, miss_rate in length_rows:
        rendered = "n/a" if np.isnan(miss_rate) else f"{miss_rate:.4f}"
        report.append(f"| {label} | {count} | {rendered} |")
    report += [
        "",
        "Hit/miss similarity groups use Recall@1 (`rank_of_gold == 1`) as hit; "
        "miss rate is gold not present in the top 10 (`rank_of_gold == 0`).",
        "",
        "## Saved artifacts",
        "",
        "- `data/processed_en/retrieval_corpus.parquet`",
        "- `data/processed_en/eval_questions.parquet`",
        "- `data/processed_en/faiss_index.bin`",
        "- `data/processed_en/corpus_id_map.parquet`",
        "- `data/processed_en/retrieval_eval_results.parquet`",
        "- `data/processed_en/passage_embeddings.npy` (chunked embedding checkpoint)",
        "",
    ]
    return report


def main():
    started = time.time()
    preflight_result = preflight()
    if preflight_result is None:
        return
    source_rows, unique_wiki_ids = build_corpus_and_eval()
    build_index()
    metrics, length_rows, top1_hit_mean, top1_miss_mean = evaluate_retrieval()
    report = make_report(
        preflight_result, source_rows, unique_wiki_ids, metrics, length_rows,
        top1_hit_mean, top1_miss_mean)
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as file:
        file.write("\n".join(report))
    print("\n".join(report), flush=True)
    print(f"\nTotal wall-clock time: {time.time() - started:.1f} s")
    print(f"Wrote {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
