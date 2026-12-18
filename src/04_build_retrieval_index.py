import os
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


def line(label, value):
    print(f"{label:<40} {value}")


def section(title):
    print("\n" + SEP)
    print(title)
    print(SEP)


OUT_DIR = os.path.join("data", "processed")
os.makedirs(OUT_DIR, exist_ok=True)
CORPUS_PATH = os.path.join(OUT_DIR, "retrieval_corpus.parquet")
INDEX_PATH = os.path.join(OUT_DIR, "faiss_index.bin")
MAP_PATH = os.path.join(OUT_DIR, "corpus_id_map.parquet")
EMB_PATH = os.path.join(OUT_DIR, "passage_embeddings.npy")

MODEL_NAME = "intfloat/multilingual-e5-base"
DEVICE = "cuda"
MAX_SEQ_LEN = 512
BATCH_SIZE = 128
PASSAGE_PREFIX = "passage: "

t_start = time.time()

print(SEP)
print("STEP 8 - BUILD RETRIEVAL INDEX  |  multilingual-e5-base  |  DEVICE=cuda")
print(SEP)

section("[1] Environment")
line("Device requested", DEVICE)
gpu_name = ""
if DEVICE.startswith("cuda"):
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        line("GPU name", gpu_name)
        line("GPU total VRAM", f"{torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.2f} GiB")
        line("GPU free at start", f"{torch.cuda.mem_get_info(0)[0] / 1024 ** 3:.2f} GiB")
    else:
        raise RuntimeError("DEVICE='cuda' requested but torch.cuda.is_available() is False")
line("torch", torch.__version__)
line("torch.get_num_threads()", torch.get_num_threads())
line("torch.get_num_interop_threads()", torch.get_num_interop_threads())
line("faiss version", faiss.__version__)
line("faiss num threads", faiss.omp_get_max_threads())

section("[2] Loading corpus")
corpus = pd.read_parquet(CORPUS_PATH)
line("Corpus file", CORPUS_PATH)
line("Rows", f"{len(corpus):,}")
line("Columns", list(corpus.columns))
line("UNIQUE wiki_id", f"{corpus['wiki_id'].nunique():,}")
line("UNIQUE paragraph", f"{corpus['paragraph'].nunique():,}")

section(f"[3] Loading model on {DEVICE.upper()}")
t_model = time.time()
model = SentenceTransformer(MODEL_NAME, device=DEVICE)
model.max_seq_length = MAX_SEQ_LEN
line("Model", MODEL_NAME)
line("SentenceTransformer version", __import__("sentence_transformers").__version__)
line("Underlying transformer class", type(model[0].auto_model).__name__)
line("Device (first module)", str(next(model[0].auto_model.parameters()).device))
line("Embedding dim", model.get_embedding_dimension())
line("max_seq_length", model.max_seq_length)
line("Load time", f"{time.time() - t_model:.1f} s")

section("[4] Token-length profile of passages (no prefix)")
tok = model.tokenizer
sample_texts = corpus["paragraph"].tolist()[:2000]
enc = tok(sample_texts, add_special_tokens=True, truncation=False)
tok_lens = [len(x) for x in enc["input_ids"]]
line("Sampled passages", f"{len(tok_lens):,}")
line("Token len: min / mean / median / p95 / max",
     f"{min(tok_lens)} / {np.mean(tok_lens):.1f} / {np.median(tok_lens):.0f} / "
     f"{np.percentile(tok_lens, 95):.0f} / {max(tok_lens)}")
line("Estimated passages hitting 512 cap",
     f"{int((np.array(tok_lens) >= MAX_SEQ_LEN).sum()):,} of {len(tok_lens):,} (sampled)")

section("[5] Embedding passages with e5 prefix convention")
print("Model card rule: each input text must start with 'query: ' or 'passage: '.")
print("Passages are prepended with 'passage: '; embeddings are L2-normalized so")
print("that inner product == cosine similarity.")
line("Prefix", repr(PASSAGE_PREFIX))
print(f"Embedding {len(corpus):,} passages on {DEVICE.upper()} "
      f"(batch_size={BATCH_SIZE}, max_seq_len={MAX_SEQ_LEN}) ...")

passages = [PASSAGE_PREFIX + p for p in corpus["paragraph"].tolist()]
line("Example prefixed passage", passages[0][:160])

CHUNK = 5000
n_chunks = (len(passages) + CHUNK - 1) // CHUNK
embed_start = time.time()
embed_time = 0.0
chunks = []
resume_from = 0
if os.path.exists(EMB_PATH):
    cached = np.load(EMB_PATH)
    if cached.shape == (len(passages), model.get_embedding_dimension()):
        n_done = cached.shape[0] // CHUNK
        chunks = [cached[i * CHUNK:min((i + 1) * CHUNK, len(passages))].astype("float32")
                  for i in range(n_done)]
        resume_from = len(cached)
        print(f"  resuming from checkpoint: {resume_from:,} passages already embedded",
              flush=True)
    else:
        print("  checkpoint shape mismatch - recomputing from scratch", flush=True)

for ci in range(resume_from // CHUNK, n_chunks):
    lo, hi = ci * CHUNK, min((ci + 1) * CHUNK, len(passages))
    t_chunk = time.time()
    vec = model.encode(
        passages[lo:hi],
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    chunks.append(vec.astype("float32"))
    embed_time += time.time() - t_chunk
    np.save(EMB_PATH, np.vstack(chunks))
    done = hi
    rate = (done - resume_from) / max(embed_time, 1e-9)
    eta = (len(passages) - done) / max(rate, 1e-9)
    print(f"  chunk {ci + 1}/{n_chunks}  rows {lo:,}-{hi:,}  "
          f"elapsed {embed_time:.0f}s  {rate:.1f} p/s  ETA {eta / 60:.1f} min",
          flush=True)

embeddings = np.vstack(chunks)
del chunks
line("Embedding shape", tuple(embeddings.shape))
line("Embedding dtype", str(embeddings.dtype))
line("Embedding time", f"{embed_time:.1f} s ({embed_time / 60:.2f} min)")
line("Throughput", f"{len(passages) / embed_time:.1f} passages/s")
norms = np.linalg.norm(embeddings, axis=1)
line("L2 norm: min / mean / max",
     f"{norms.min():.6f} / {norms.mean():.6f} / {norms.max():.6f}")
line("Any NaN / Inf in embeddings",
     bool(np.isnan(embeddings).any() or np.isinf(embeddings).any()))
line("Any all-zero embedding row", bool((norms == 0).any()))

section("[6] Building FAISS index (cosine similarity -> IndexFlatIP)")
dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
t_index = time.time()
index.add(embeddings)
index_time = time.time() - t_index
line("Index class", type(index).__name__)
line("Metric", "Inner product on L2-normalized vectors == cosine similarity")
line("Dimension", dim)
line("Vectors added", f"{index.ntotal:,}")
line("Index add time", f"{index_time:.2f} s")
line("Index size on disk (estimate)",
     f"{index.ntotal * dim * 4 / 1024 ** 2:.2f} MiB")

section("[7] Saving index and row -> wiki_id map")
faiss.write_index(index, INDEX_PATH)
line("Saved index", INDEX_PATH)
line("Index file size", f"{os.path.getsize(INDEX_PATH) / 1024 ** 2:.2f} MiB")

id_map = pd.DataFrame({
    "row_idx": np.arange(len(corpus), dtype="int64"),
    "wiki_id": corpus["wiki_id"].astype(str).to_numpy(),
    "title": corpus["title"].astype(str).to_numpy(),
})
id_map.to_parquet(MAP_PATH, index=False)
line("Saved id map", MAP_PATH)
line("Map file size", f"{os.path.getsize(MAP_PATH) / 1024 ** 2:.2f} MiB")
line("Map rows", f"{len(id_map):,}")
line("Map UNIQUE wiki_id", f"{id_map['wiki_id'].nunique():,}")
line("row_idx is 0..N-1 contiguous",
     bool((id_map["row_idx"].to_numpy() == np.arange(len(id_map))).all()))

section("[8] Verification (re-read from disk)")
reloaded = faiss.read_index(INDEX_PATH)
line("Reloaded index class", type(reloaded).__name__)
line("Reloaded ntotal", f"{reloaded.ntotal:,}")
line("Reloaded dimension", reloaded.d)
line("ntotal matches corpus rows", reloaded.ntotal == len(corpus))
line("corpus_id_map aligns with corpus",
     bool((id_map['wiki_id'].to_numpy() == corpus['wiki_id'].astype(str).to_numpy()).all()))

probe = passages[:5]
probe_emb = model.encode(probe, batch_size=5, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=False)
scores, ids = reloaded.search(probe_emb.astype("float32"), 3)
line("Probe search works", bool(scores.shape == (5, 3)))
line("Probe top-1 scores (cosine)", [round(float(s), 4) for s in scores[:, 0]])
line("Probe top-1 row idx", ids[:, 0].tolist())
line("Probe top-1 wiki_id",
     [id_map['wiki_id'].iloc[int(i)] for i in ids[:, 0]])

total = time.time() - t_start
section("TIMING SUMMARY")
line("Model load", f"{embed_start - t_model:.1f} s")
line("Embedding 50,000 passages", f"{embed_time:.1f} s ({embed_time / 60:.2f} min)")
line("FAISS index build", f"{index_time:.2f} s")
line("TOTAL (load + embed + index + save)",
     f"{total:.1f} s ({total / 60:.2f} min)")
line("GPU used", f"YES - device={DEVICE} ({gpu_name})")

print("\n" + SEP)
print("STEP 8 COMPLETE")
print(SEP)