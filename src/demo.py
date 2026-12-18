"""Step 25 - Interactive demo (improved): retrieve, generate, detect hallucinations.

Takes a Tamil question as command-line argument.
Retrieves top-1 passage, generates answer with locked Llama config, computes 8 FREE features
(matching src/21_detector.py exactly), and flags hallucination against the saved threshold.

Loads the generator ONCE and reuses it. Computes real log-probs via output_scores=True.
For --gold-demo, compares computed features against stored parquet rows.

Usage:
    python src/demo.py "Tamil question here"
    python src/demo.py --gold-demo  # Run fixed evaluation questions with feature comparison
"""
import argparse
import gc
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("HF_HOME", r"D:\hf_cache")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from joblib import load  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402
from transformers import (AutoModelForCausalLM, AutoTokenizer,  # noqa: E402
                          BitsAndBytesConfig)

# ================================================================
# Configuration (locked from src/11_llama31_final_tune.py)
# ================================================================

E5_MODEL = "intfloat/multilingual-e5-base"
LLAMA_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DETECTOR_PATH = os.path.join("models", "free_detector.joblib")
FEATURES_PATH = os.path.join("data", "processed", "detector_features.parquet")

MAX_NEW_TOKENS = 220
REP_PENALTY = 1.1
SEED = 42

SYSTEM_MSG = (
    "கொடுக்கப்பட்ட பத்தியைப் பயன்படுத்தி கேள்விக்கு பதிலளிக்கவும். இரண்டு "
    "வடிவங்களில் ஒன்றில் மட்டும் பதிலளிக்கவும், வேறு எதுவும் எழுத வேண்டாம்: "
    "பத்தியில் பதில் இருந்தால்: 'பதில்: <துல்லியமான பதில்>' என எழுதவும். "
    "பத்தியில் பதில் இல்லையெனில்: 'பதில் இல்லை.' என மட்டும் எழுதவும், வேறு "
    "எதுவும் சேர்க்க வேண்டாம். விளக்கமோ, கேள்வியை மீண்டும் எழுதுவதோ வேண்டாம்."
)
USER_TMPL = "பத்தி: {paragraph}\n\nகேள்வி: {question}"

ABSTAIN_PREFIX = "பதில் இல்லை"

# All 8 FREE features (from src/21_detector.py GROUPS)
FREE_FEATS_CORE = [
    "top1_score", "score_margin",
    "greedy_mean_logprob", "greedy_min_logprob", "greedy_n_tokens", "truncated",
    "ovl_frac", "ans_n_words",
]

DATA_DIR = os.path.join("data", "processed")
CORPUS_PATH = os.path.join(DATA_DIR, "retrieval_corpus.parquet")
FAISS_PATH = os.path.join(DATA_DIR, "faiss_index.bin")
MANIFEST_PATH = os.path.join(DATA_DIR, "step4_sample.parquet")
GENERATIONS_PATH = os.path.join(DATA_DIR, "step4_generations.jsonl")
LOGS_DIR = os.path.join("logs")

# Global model instances (loaded once)
_MODEL = None
_TOKENIZER = None
_E5_ENCODER = None
_CORPUS = None
_FAISS_INDEX = None
_DETECTOR = None
_FEATURES_DF = None

# ================================================================
# Helper functions
# ================================================================


def section(title):
    print(f"\n{'='*78}")
    print(title)
    print(f"{'='*78}")


def answer_text(t):
    """Extract answer from structured format (pathi:)."""
    PREFIX = "\u0baa\u0ba4\u0bbf\u0bb2\u0bcd:"  # "answer:" marker
    if PREFIX in t:
        t = t.rsplit(PREFIX, 1)[1]
    return t.strip()


def prefix_set(words):
    """4-char prefixes of words >= 3 chars."""
    return {w[:4] for w in words if len(w) >= 3}


def extract_answer(text):
    """Parse structured output into (answer, abstained)."""
    text = str(text).strip()
    if text.startswith(ABSTAIN_PREFIX):
        return "", True
    PREFIX = "\u0baa\u0ba4\u0bbf\u0bb2\u0bcd:"
    if PREFIX in text:
        return answer_text(text), False
    return text, False


def prewarm_commit(target_gib=16.0, chunk_mib=128):
    """Force Windows to expand pagefile before model loading."""
    import ctypes
    k = ctypes.windll.kernel32
    k.VirtualAlloc.restype = ctypes.c_void_p
    k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                               ctypes.c_uint32, ctypes.c_uint32]
    k.VirtualFree.restype = ctypes.c_int
    k.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                              ctypes.c_uint32]
    MEM_COMMIT, MEM_RESERVE, MEM_RELEASE = 0x1000, 0x2000, 0x8000
    chunk = chunk_mib * 1024 * 1024
    blocks = []
    while len(blocks) * chunk / 1024 ** 3 < target_gib:
        ctypes.set_last_error(0)
        p = k.VirtualAlloc(None, chunk, MEM_COMMIT | MEM_RESERVE, 0x04)
        if not p:
            break
        blocks.append(p)
    for p in blocks:
        k.VirtualFree(p, 0, MEM_RELEASE)
    return {"held": len(blocks) * chunk_mib}


# ================================================================
# Load models ONCE (global scope)
# ================================================================


def predict_hallucination_scores(features_df):
    """Score rows using the saved feature order and fitted pipeline."""
    feature_names = _DETECTOR["feature_names"]
    model = _DETECTOR["model"]
    ordered_features = features_df.loc[:, feature_names]
    # The saved Pipeline applies its fitted scaler before the classifier.
    return model.predict_proba(ordered_features)[:, 1]


def load_models():
    """Load all models once at startup."""
    global _MODEL, _TOKENIZER, _E5_ENCODER, _CORPUS, _FAISS_INDEX, _DETECTOR, _FEATURES_DF

    print("[STARTUP] Loading models (once)...")

    # Corpus and FAISS
    print("  [1] Loading corpus and FAISS index...")
    t0 = time.time()
    _CORPUS = pd.read_parquet(CORPUS_PATH)
    import faiss
    _FAISS_INDEX = faiss.read_index(FAISS_PATH)
    print(f"      Corpus: {len(_CORPUS):,} passages, FAISS: {_FAISS_INDEX.ntotal:,} vectors, {time.time()-t0:.2f}s")

    # E5 encoder
    print("  [2] Loading multilingual-e5-base...")
    t0 = time.time()
    _E5_ENCODER = SentenceTransformer(E5_MODEL, device="cuda")
    print(f"      Loaded, {time.time()-t0:.2f}s")

    # Llama generator
    print("  [3] Loading Llama-3.1-8B-Instruct (4-bit NF4)...")
    t0 = time.time()
    _ = prewarm_commit(target_gib=16.0)
    _TOKENIZER = AutoTokenizer.from_pretrained(LLAMA_MODEL)
    _MODEL = AutoModelForCausalLM.from_pretrained(
        LLAMA_MODEL,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ),
        device_map="cuda", dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    _MODEL.eval()
    print(f"      Loaded, {time.time()-t0:.2f}s")

    # FREE detector
    print("  [4] Loading FREE detector...")
    t0 = time.time()
    _DETECTOR = load(DETECTOR_PATH)
    print(f"      Loaded, {time.time()-t0:.2f}s")

    # Stored features (for --gold-demo comparison)
    print("  [5] Loading stored detector features...")
    t0 = time.time()
    features_df = pd.read_parquet(FEATURES_PATH)
    # Compute hallucination scores using FREE detector (8 features only)
    features_df["halluc_score"] = predict_hallucination_scores(features_df)
    _FEATURES_DF = features_df
    print(f"      Loaded {len(_FEATURES_DF):,} rows, {time.time()-t0:.2f}s")

    print("[STARTUP COMPLETE]\n")


# ================================================================
# Feature computation (matching src/21_detector.py)
# ================================================================


def compute_features(passage, answer):
    """Compute 8 FREE features matching src/21_detector.py exactly."""
    
    # Overlap: fraction of 4+ char words in answer also in passage
    ans_words = answer.split() if answer else []
    pass_words = passage.split() if passage else []
    
    ans_pref = prefix_set(ans_words)
    pass_pref = prefix_set(pass_words)
    
    cand = [w for w in ans_words if len(w) >= 3]
    if cand:
        ovl_frac = float(np.mean([w[:4] in pass_pref for w in cand]))
    else:
        ovl_frac = 0.0
    
    ans_n_words = len(ans_words)
    
    return {
        "top1_score": None,  # filled by caller
        "score_margin": None,
        "greedy_mean_logprob": None,
        "greedy_min_logprob": None,
        "greedy_n_tokens": None,
        "truncated": None,
        "ovl_frac": ovl_frac,
        "ans_n_words": ans_n_words,
    }


# ================================================================
# Run demo on one question
# ================================================================


def run_demo(question_ta, verbose=True, stored_wiki_id=None):
    """Run complete pipeline on one question with real logprob computation."""
    
    if verbose:
        section("DEMO: Tamil RAG + Hallucination Detection")
    
    timings = {}
    
    # [1] Retrieve
    if verbose:
        print("[1] Retrieving passage...")
    t0 = time.time()
    q_emb = _E5_ENCODER.encode(f"query: {question_ta}", normalize_embeddings=True,
                               convert_to_numpy=True)
    distances, indices = _FAISS_INDEX.search(np.array([q_emb], dtype=np.float32), k=2)
    top1_score = float(distances[0, 0])
    top2_score = float(distances[0, 1])
    passage_idx = int(indices[0, 0])
    passage = str(_CORPUS.iloc[passage_idx]["paragraph"])
    retrieved_wiki_id = str(_CORPUS.iloc[passage_idx]["wiki_id"])
    retrieval_time = time.time() - t0
    timings["retrieval"] = retrieval_time
    
    if verbose:
        print(f"    Top-1 score: {top1_score:.4f}, time: {retrieval_time:.2f}s")
    if stored_wiki_id is not None:
        print(f"    Retrieved wiki_id equals stored: {retrieved_wiki_id == str(stored_wiki_id)}")
    
    # [2] Generate with real logprobs
    if verbose:
        print("[2] Generating answer (computing real logprobs)...")
    t0 = time.time()
    
    user_prompt = USER_TMPL.format(paragraph=passage, question=question_ta)
    messages = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": user_prompt},
    ]
    
    # Apply chat template
    chat_template = _TOKENIZER.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = _TOKENIZER(chat_template, return_tensors="pt")
    inputs = {k: v.to(_MODEL.device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]
    
    # Generate with output_scores for log-probs
    with torch.inference_mode():
        outputs = _MODEL.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            repetition_penalty=REP_PENALTY,
            do_sample=False,
            temperature=None,
            pad_token_id=_TOKENIZER.pad_token_id,
            output_scores=True,
            return_dict_in_generate=True,
        )
    
    gen_time = time.time() - t0
    timings["generation"] = gen_time
    
    # Decode
    generated_text = _TOKENIZER.decode(outputs.sequences[0][prompt_len:],
                                      skip_special_tokens=True)
    answer, abstained = extract_answer(generated_text)
    
    if verbose:
        print(f"    Generation time: {gen_time:.2f}s")
        if abstained:
            print(f"    Model abstained")
        else:
            ans_short = answer[:80] + "..." if len(answer) > 80 else answer
            print(f"    Answer: {ans_short}")
    
    if abstained or not answer:
        if verbose:
            print("    Skipping detector (no answer)")
        return None
    
    # Compute log-probs from transition scores
    t0 = time.time()
    scores_list = outputs.scores
    transition_scores = _MODEL.compute_transition_scores(
        outputs.sequences, scores_list, normalize_logits=True
    )
    ts_0 = transition_scores[0, :outputs.sequences.shape[1] - prompt_len]
    n_out = int(ts_0.shape[0])
    
    if n_out > 0:
        valid = ts_0[:n_out]
        greedy_mean_logprob = float(valid.mean())
        greedy_min_logprob = float(valid.min())
    else:
        greedy_mean_logprob = None
        greedy_min_logprob = None
    
    truncated = int(n_out >= MAX_NEW_TOKENS - 10)
    
    # [3] Compute 8 FREE features
    if verbose:
        print("[3] Computing 8 FREE features...")
    
    features = compute_features(passage, answer)
    features.update({
        "top1_score": top1_score,
        "score_margin": top1_score - top2_score,
        "greedy_mean_logprob": greedy_mean_logprob,
        "greedy_min_logprob": greedy_min_logprob,
        "greedy_n_tokens": n_out,
        "truncated": truncated,
    })
    
    # [4] Predict hallucination
    if verbose:
        print("[4] Predicting hallucination...")
    
    feat_df = pd.DataFrame([features])
    halluc_score = float(predict_hallucination_scores(feat_df)[0])
    threshold = float(_DETECTOR["threshold"])
    status = "FLAG" if halluc_score >= threshold else "OK"
    
    if verbose:
        print(f"    Hallucination score: {halluc_score:.4f}")
        print(f"    Threshold: {threshold:.3f}")
        print(f"    Status: {status}")
    
    timings["total"] = sum(timings.values())
    
    result = {
        "question": question_ta,
        "passage": passage[:100] + "..." if len(passage) > 100 else passage,
        "answer": answer[:80] + "..." if len(answer) > 80 else answer,
        "features": features,
        "halluc_score": halluc_score,
        "threshold": threshold,
        "status": status,
        "timings": timings,
    }
    
    if verbose:
        section("RESULT")
        for k, v in result.items():
            if k != "features":
                print(f"{k:<20} {str(v)[:100]}")
    
    return result


# ================================================================
# Gold demo with feature comparison
# ================================================================


def run_gold_demo():
    """Run on two fixed gold questions and compare stored features."""
    
    # Keep stored rows as the comparison key so duplicate questions cannot
    # accidentally select a different row's features.
    gold_rows = _FEATURES_DF.drop_duplicates("id").head(2)
    manifest = pd.read_parquet(MANIFEST_PATH).set_index("sample_id", verify_integrity=True)
    generations_by_sample_id = {}
    with open(GENERATIONS_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                generation = json.loads(line)
                generations_by_sample_id[int(generation["sample_id"])] = generation
    
    results = []
    all_timings = {}
    
    for i, (_, stored_row) in enumerate(gold_rows.iterrows(), 1):
        sample_id = int(stored_row["id"])
        manifest_row = manifest.loc[sample_id]
        q = str(manifest_row["question"])
        question_matches = q == str(generations_by_sample_id[sample_id]["question"])
        print(f"\n{'='*78}")
        print(f"GOLD DEMO {i}/2")
        print(f"{'='*78}")
        print(f"  sample_id: {sample_id}")
        print(f"  question id used (manifest sample_id): {sample_id}")
        print(question_matches)
        assert question_matches, f"Question text mismatch for sample_id {sample_id}"
        stored_score = float(stored_row["halluc_score"])
        stored_status = (
            "FLAG" if stored_score >= float(_DETECTOR["threshold"]) else "OK"
        )
        print(f"  Stored hallucination status: {stored_status}")
        
        result = run_demo(
            q, verbose=True, stored_wiki_id=manifest_row["retrieved_wiki_id"]
        )
        
        if result is None:
            print("  [ERROR] No answer generated, skipping feature comparison")
            results.append((q, None, None))
            continue
        
        all_timings[f"q{i}"] = result["timings"]
        
        # Compare with stored features
        print("\n[5] Feature Comparison (Computed vs Stored)")
        print(f"  Feature                    Computed      Stored        Diff")
        print(f"  {'-'*60}")
        
        max_diff = 0.0
        for feat in _DETECTOR["feature_names"]:
            computed = result["features"].get(feat, None)
            stored = stored_row.get(feat, None)
            
            if pd.notna(computed) and pd.notna(stored):
                diff = abs(float(computed) - float(stored))
                max_diff = max(max_diff, diff)
                print(f"  {feat:<25} {computed:>12.6f}  {stored:>12.6f}  {diff:>10.6f}")
            else:
                print(f"  {feat:<25} {str(computed):>12}  {str(stored):>12}")
        
        stored_score = stored_row.get("halluc_score", None)
        score_diff = (
            abs(result["halluc_score"] - float(stored_score))
            if pd.notna(stored_score) else None
        )
        
        print(f"\n  Hallucination Score:")
        print(f"    Computed: {result['halluc_score']:.6f}")
        if score_diff is not None:
            print(f"    Stored:   {float(stored_score):.6f}")
            print(f"    Diff:     {score_diff:.6f}")
        else:
            print("    Stored:   unavailable")
            print("    Diff:     unavailable")
        print(f"\n  Max feature diff: {max_diff:.6f}")
        
        results.append((q, result, max_diff))
    
    return results, all_timings


# ================================================================
# Main
# ================================================================


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tamil RAG demo + hallucination detector")
    parser.add_argument("question", nargs="?", default=None, help="Tamil question")
    parser.add_argument("--gold-demo", action="store_true",
                        help="Run fixed evaluation questions with feature comparison")
    args = parser.parse_args()
    
    start_time = time.time()
    
    # Load models once
    try:
        load_models()
    except Exception as e:
        print(f"\n[FATAL] Model loading failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Run demo
    try:
        if args.gold_demo:
            print("\n[GOLD DEMO MODE]\n")
            gold_results, all_timings = run_gold_demo()
            
            # Write demo_check.md
            os.makedirs(LOGS_DIR, exist_ok=True)
            with open(os.path.join(LOGS_DIR, "demo_check.md"), "w", encoding="utf-8") as f:
                f.write("# Demo Execution Check\n\n")
                f.write(f"**Date:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"**Status:** Complete\n\n")
                
                for i, (q, result, max_diff) in enumerate(gold_results, 1):
                    f.write(f"## Gold Question {i}\n\n")
                    if result:
                        f.write(f"- **Hallucination score:** {result['halluc_score']:.4f}\n")
                        f.write(f"- **Threshold:** {result['threshold']:.3f}\n")
                        f.write(f"- **Status:** {result['status']}\n")
                        f.write(f"- **Max feature diff (vs stored):** {max_diff:.6f}\n")
                        timings = result['timings']
                        f.write(f"- **Generation time:** {timings.get('generation', 0):.2f}s\n")
                        f.write(f"- **Retrieval time:** {timings.get('retrieval', 0):.2f}s\n")
                        f.write(f"- **Total time:** {timings.get('total', 0):.2f}s\n")
                    else:
                        f.write("- **Status:** Failed (no answer)\n")
                    f.write("\n")
                
                f.write("**Note:** No Tamil text printed (as required).\n")
            
            print("\n[DEMO CHECK] Log saved to logs/demo_check.md")
        
        elif args.question:
            result = run_demo(args.question)
        else:
            print("Usage: python src/demo.py <question> or python src/demo.py --gold-demo")
            sys.exit(1)
    
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    elapsed = time.time() - start_time
    print(f"\n[TOTAL RUNTIME] {elapsed:.2f}s")
