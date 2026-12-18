# RAG Hallucination Detection in Tamil - Project Setup and Execution Guide

## 1. Project Overview

This project studies hallucination detection in Retrieval-Augmented Generation (RAG) systems for Tamil. It builds a complete pipeline to quantify and analyze when language models generate factually unsupported responses despite having relevant context available. The project establishes a labeled dataset (500 generated answers, 300 labeled, 287 answered, i.e. not abstained) and develops machine learning methods to detect hallucinations.

## 2. Hardware and Environment

- **Python:** 3.14.6 (Windows)
- **GPU:** NVIDIA GeForce RTX 4060 Laptop (8 GB VRAM)
- **CUDA:** torch 2.14.1+cu126 (NVIDIA CUDA Toolkit 12.6)
- **Quantization:** 4-bit NF4 (essential for 8GB VRAM)
- **Storage:** Models (~5 GB) + FAISS index (~200 MB) + corpus embeddings cache
- **Virtual environment:** `.venv/` (Python venv)

## 3. Folder Structure

```
rag-hallucination-tamil/
├── src/                           # Python scripts (24 main + demo + figures)
│   ├── 00_check_environment.py    # Environment verification
│   ├── 01-23_*.py                 # Data processing, retrieval, generation, labeling
│   ├── 24_train_free_detector.py  # Train lightweight FREE detector
│   ├── demo.py                    # Interactive demo (retrieve, generate, detect)
│   └── 26_regenerate_figures.py   # Publication-quality figures
│
├── data/
│   ├── raw/                       # Original datasets (Indic-RAGSuite, IndicQuest)
│   └── processed/                 # Parquet files, FAISS index, generations
│       ├── faiss_index.bin        # 50K passage embeddings (FAISS IndexFlatIP)
│       ├── retrieval_corpus.parquet
│       ├── eval_questions.parquet
│       ├── detector_features.parquet
│       ├── labels_judge1.parquet
│       └── step4_generations.jsonl
│
├── logs/                          # Execution logs and results
│   ├── step2_summary.md           # Retrieval quality metrics
│   ├── step3_audit_summary.md     # Human-annotator agreement
│   ├── step6_detector_results.md  # Detector cross-validation
│   ├── step7a_summary.md          # Script robustness (Tanglish)
│   └── demo_check.md              # Demo execution log (created by demo.py)
│
├── results/
│   ├── summary_tables.md          # Consolidated metrics table
│   └── figures/                   # PNG figures (300 dpi, white bg)
│       ├── fig_retrieval_codemix.png
│       ├── fig_ablation_T1.png
│       ├── fig_cost_vs_auroc.png
│       └── *.csv                  # Source data for figures
│
├── models/
│   ├── free_detector.joblib       # Serialized FREE detector (1.3 KB)
│   └── tamil-llama-7b-instruct-v0.2-safetensors/ # Alternative generator (reference)
│
├── notebooks/                     # Jupyter notebooks (if any)
├── docs_extra/                    # Additional documentation
│   ├── COMPLETION_REPORT.md
│   ├── PRODUCTION_SETUP_SUMMARY.md
│   └── QUICK_REFERENCE.txt
│
├── requirements.txt               # Pinned dependencies (13 packages)
├── README_project.md              # This file
└── .venv/                         # Python virtual environment
```

## 4. Script Summary and Execution Order

| # | Script | Purpose | Input | Output |
|---|--------|---------|-------|--------|
| 0 | 00_check_environment.py | Verify GPU, CUDA, 4-bit quantization | – | stdout |
| 1 | 01_load_indic_ragsuite.py | Load and inspect Tamil split of Indic-RAGSuite (946,544 rows) | HF Hub | parquet, JSON |
| 2 | 02_load_indicquest.py | Load IndicQuest-v2 (3,471 closed-book rows; inspected only) | HF Hub | parquet |
| 3 | 03_preprocess_split.py | Dedup by wiki_id, create 50K corpus + 1K eval | parquet | corpus, eval_q |
| 4 | 04_build_retrieval_index.py | Embed 50K passages (multilingual-e5-base), build FAISS | corpus | FAISS index |
| 5 | 05_eval_retrieval_quality.py | Measure Recall@1/3/10, MRR on 1K questions | eval_q, index | retrieval_eval_results |
| 6 | 06_generator_sanity_check.py | Mistral-7B-Instruct test (Llama-3.1 first; access blocked) | eval_q, corpus | sanity_check_generations |
| 7 | 07_prompt_fix_revalidate.py | Mistral-7B-Instruct prompt test (v1) | eval_q, corpus | prompt_v2_generations |
| 8 | 08_prompt_fix_v2.py | Mistral-7B-Instruct test; max_new_tokens lowered to 100 | eval_q, corpus | further tuned generations |
| 9 | 09_tamil_llama_test.py | Tamil-LLaMA-7B test | eval_q, corpus | tamil_llama_generations |
| 10 | 10_llama31_test.py | Llama-3.1-8B with structured prompt, 120 tokens | eval_q, corpus | llama31_generations |
| 11 | 11_llama31_final_tune.py | **LOCKED**: Llama-3.1-8B, max_new_tokens=220, rep_penalty=1.1 | eval_q, corpus | llama31_final_generations |
| 12 | 12_scale_500.py | Generate 500 answers (335 hit + 165 miss context) | eval_q, corpus | step4_generations.jsonl |
| 13 | 13_export_tanglish_source.py | Export 100 source questions; code-mixed variants produced with ChatGPT and verified by hand | eval_q | tanglish_set*.csv |
| 14 | 14_prepare_labeling.py | Write batch text files for judging | step4_generations | labeling text files |
| 15 | 15_merge_labels.py | Validate and merge judge JSON files (judging done in ChatGPT, not scripted) | judge JSON files | labels_judge1.parquet |
| 16 | 16_validate_tanglish.py | Validate Tanglish (mixed-script) quality | tanglish_set | validation report |
| 17 | 17_tanglish_retrieval.py | Measure retrieval on Tamil/Mixed/Romanized | eval_q, Tanglish, index | tanglish_retrieval_results |
| 18 | 18_make_audit_sample.py | Select 60 blind-audit samples | labels | audit samples |
| 19 | 19_score_audit.py | Manual scoring of audit samples (human labels) | audit samples | audit_scored.parquet |
| 20 | 20_label_target_reliability.py | Estimate population-weighted annotation agreement | labels, audit | stratified agreement |
| 21 | 21_detector.py | Train full detector (5 feature groups, 12 features) | detector_features, labels | cross-validation results, baselines, ablation |
| 22 | 22_efficiency.py | Efficiency analysis (FREE vs full fusion, paired AUROC differences, calibration) | generations | cost analysis |
| 23 | 23_figures_errors.py | Generate error case figures | generations, labels | error analysis plots |
| – | 24_train_free_detector.py | Train lightweight FREE detector (8 features) | detector_features, labels | models/free_detector.joblib, AUROC 0.9483 |
| – | demo.py | Interactive demo: retrieve → generate → detect | question (CLI arg) | stdout, logs/demo_check.md |
| – | 26_regenerate_figures.py | Regenerate 3 publication-quality PNG figures | CSV files | 300 dpi PNG (fig_*.png) |
| – | 27_figures_A.py | Generate extra figures (A) | processed data | results/figures/extra/ |
| – | 27_figures_B.py | Generate extra figures (B) | processed data | results/figures/extra/ |
| – | 27_figures_C.py | Generate extra figures (C) | processed data | results/figures/extra/ |
| 28 | 28_tanglish_generation.py | Generate answers for mixed-script and Romanized questions | Tanglish question set, retrieval context | Tanglish generations |
| 29 | 29_prepare_tanglish_labeling.py | Prepare blinded Tanglish labeling batches | Tanglish generations | Labeling batch files |
| 30 | 30_merge_tanglish_labels.py | Validate and merge Tanglish judge labels | Judge label files | Merged Tanglish labels |
| 31 | 31_tanglish_detector_eval.py | Evaluate the Tamil-trained FREE detector on Tanglish judge labels | Tanglish features and judge labels | `logs/step8_tanglish_detector.md` |
| 32 | 32_tanglish_leakage_free.py | Re-evaluate after removing shared Tanglish questions from training | Tamil labels, detector features, Tanglish IDs | `logs/step8b_tanglish_leakage_free.md` |
| 33 | 33_make_tanglish_audit.py | Create a blinded Tanglish human-audit sample | Tanglish generations and labels | Audit sample |
| 34 | 34_score_tanglish_audit.py | Compare human audit labels with judge labels | Scored audit | `logs/step9_tanglish_audit.md` |
| 35 | 35_tanglish_human_eval.py | Evaluate detector scores against human labels | Audit labels and detector scores | `logs/step9b_tanglish_human_eval.md` |
| 36 | 36_se_generate.py | Generate ten sampled answers per selected item for semantic entropy | Selected Step 4 items | Semantic-entropy samples |
| 37 | 37_se_cluster_eval.py | Cluster sampled answers and evaluate semantic entropy | Samples, labels, detector features | `logs/step10_semantic_entropy.md` |
| 38 | 38_final_figures.py | Generate final Tanglish and semantic-entropy figures | Logged evaluation results | `results/figures/extra/` |

**Execution sequence for reproduction:**
```
0 → 1 → 2 → 3 → 4 → 5 → (6-10 exploratory, not required)
11 (locked generator config) → 12 → 13 → 14 → 15 → 16 → 17 → 18 → 19 → 20 → 21 → 22 → 23
[Optional: 24, demo.py, 26_regenerate_figures.py]
```

## 5. Data Sources and Corpus Construction

### Source Datasets
- **Indic-RAGSuite (ai4bharat/Indic-Rag-Suite):** Tamil split (946,544 rows)
  - Passages: Random sample (seed 42) of 50,000 passages from 59,617 unique articles
  - Unique texts: 59,228 (419 rows share identical text with different wiki_ids)
  - Questions: 1,000 evaluation questions from Indic-RAGSuite, each paired with 1 gold wiki_id
  - Fields: wiki_id (string, unique per passage), title, paragraph, url

- **l3cube-pune/IndicQuest-v2:** 3,471 closed-book rows
  - **Status:** Inspected only; not used in this project
  - Reason: Evaluation set sourced from Indic-RAGSuite instead

### Corpus Statistics
| Metric | Value |
|--------|-------|
| Retrieval corpus size | 50,000 passages |
| Eval question set size | 1,000 questions (from Indic-RAGSuite) |
| Generation sample | 500 questions (335 correct / 165 incorrect top-1; natural retrieval prevalence, not balanced) |
| Labeled answers | 300 labeled; 287 answered (not abstained) |
| Audit subset (blind cross-val) | 60 items with human labels |

### Preprocessing & Splits
- Deduplication key: `wiki_id` (canonical identifier)
- Corpus: random sample (seed 42) of 50,000 passages from 59,617 unique articles in the 946,544-row Tamil split
- Embedding: 50,000 passages with `multilingual-e5-base` (768-dim, L2-normalized)
- FAISS index: `IndexFlatIP` (cosine similarity via inner product)
- Evaluation questions: 1,000 from Indic-RAGSuite
- Generation questions: 500 with natural top-1 retrieval prevalence (335 correct / 165 incorrect); not a balanced split

## 6. Locked Generator Configuration

**Model:** Meta-Llama/Llama-3.1-8B-Instruct (safetensors format)
**Quantization:** 4-bit NF4 (bfloat16 compute dtype)
**Generation settings:**
- `max_new_tokens`: 220 (sufficient for ~50-word Tamil answers)
- `repetition_penalty`: 1.1 (mild penalty to prevent loops)
- Sampler: Greedy (deterministic, `temperature=None`)
- Stop strings: None (earlier iterations had formatting issues)
- Seed: 42 (reproducibility)
- Three sampled answers are also generated per question: temperature 0.7, top-p 0.95, max_new_tokens 120, repetition_penalty 1.1
- 10.8% of greedy answers hit the 220-token cap

**Prompt structure:**
```
System message (Tamil): Structured instructions to produce one of two formats:
  1. "பதில்: <answer>" (Answer: ...)
  2. "பதில் இல்லை." (No answer.)

User input: "பத்தி: {passage}\n\nகேள்வி: {question}"
```

**Windows-specific workaround:**
- `prewarm_commit()`: Force pagefile expansion (16 GiB, 128 MiB chunks) before model load
  - Prevents OSError 1455 when Llama-3.1 exhausts 5.5 GiB CPU-side memory
  - Applied in `src/11_llama31_final_tune.py` and `src/demo.py`

## 7. Key Results from Logs

### Retrieval Quality (Step 2: 1,000 eval questions, top-10)
| Metric | Value |
|--------|-------|
| Recall@1 | 0.670 |
| Recall@3 | 0.738 |
| Recall@10 | 0.786 |
| MRR@10 | 0.710 |
| Miss rate (gold never in top-10) | 0.214 |

**Length stratification (miss rate by gold passage length):**
- 0–40 chars: 83.3% (stubs, unanswerable)
- 41–80 chars: 34.5%
- 81–150 chars: 8.0% (best performance)
- 151–300 chars: 21.0%
- 301+ chars: 22.6%

### Hallucination Detector (Step 6: 287 non-abstained labeled samples, 5×5 CV)

**Single-signal baselines (AUROC):**
- Overlap (1 - ovl_frac): 0.8694
- Log-prob (-mean_logprob): 0.8465
- SelfCheck-style (1 - cons_mean_cos): 0.8306
- RAGAS-style proxy (1 - entail): 0.8280
- Retrieval (1 - top1_score): 0.8048

**Fusion models (5×5 repeated stratified k-fold CV, pooled held-out predictions):**
| Model | T1 AUROC | T1 AUPRC | T1 Balanced Acc | T1 F1 |
|-------|----------|----------|-----------------|-------|
| Logistic (full, 12 features) | 0.9389 | 0.9587 | 0.8785 | 0.9002 |
| HistGradientBoosting (full) | 0.9254 | 0.9402 | 0.8512 | 0.8738 |
| FREE (8 features, cross-val) | 0.9347 | – | – | – |

**Note:** The logistic fusion AUROC 0.9389 and FREE AUROC 0.9347 are cross-validated estimates. In-sample AUROC on all 287 rows (not a performance estimate): 0.9483 for FREE detector. *T1 target: T1 = 1 if supported in {PARTIAL, NONE} (hallucinated)*

**Feature ablation (logistic, T1, AUROC change from full model 0.9389):**
- Drop Retrieval: −0.0214 (largest drop, retrieval most important)
- Drop Overlap: −0.0143
- Drop NLI: −0.0032
- Drop Consistency: −0.0025
- Drop Log-prob: +0.0004 (actually improved; removed redundant signal)

### Human Audit Agreement (Step 3: 60 blind-audit items)
| Label | Raw Agreement | Cohen's Kappa | 95% CI (kappa) |
|-------|---------------|---------------|----------------|
| Hallucinated | 78.18% | +0.5461 | [+0.3087, +0.7692] |
| Hallucinated (strict) | 74.55% | +0.4697 | [+0.2288, +0.7047] |

**Population-weighted estimate:** When stratified across 8 strata (n=277 with audit data), the weighted hallucination agreement is **88.14%** — higher than the raw 78.18% because audit samples are distributed non-uniformly. **Note:** This weighted estimate is unreliable due to dominance of one stratum; use raw agreement 78.2% and kappa 0.55 as primary estimates.

### Script Robustness: Tanglish Analysis (Step 7a: 94 questions)
| Condition | Recall@1 | Recall@3 | Recall@10 | MRR@10 | Notes |
|-----------|----------|----------|-----------|--------|-------|
| Tamil (baseline) | 0.6702 | 0.7234 | 0.7872 | 0.7059 | – |
| Mixed-script (Tamil script with English words) | 0.6809 | 0.7234 | 0.7872 | 0.7075 | No detectable change |
| Romanized (pure Latin) | 0.0957 | 0.1064 | 0.1383 | 0.1069 | **−57.4 percentage points (0.670 → 0.096)** |

**Interpretation:** "Mixed-script" means Tamil script with English words. Romanized script is unsuitable for production (needs transliteration). Mixed-script shows no detectable change: Recall@1 difference -0.011, 95% CI -0.064 to +0.032, n = 94.

## Tanglish detection and semantic entropy results

- **Tanglish generation:** 94 questions x 2 variants (mixed-script, Romanized), 188 answers. Context correct: 68.1% (mixed) and 9.6% (Romanized). Judge hallucination rate: 74.7% (mixed, n=91 answered) and 92.4% (Romanized, n=92).
- **Tamil-trained FREE detector on Tanglish judge labels:** Mixed-script AUROC 0.888 [0.799, 0.956], balanced accuracy 0.818 at threshold 0.611. Leakage-free retraining (49 shared questions removed) AUROC 0.883 [0.792, 0.954]. Romanized AUROC 0.909 [0.830, 0.968], balanced accuracy 0.619, with only 7 grounded answers.
- **Romanized passages:** 51% are Latin/digit-majority or start with `http`; 0% for Tamil and mixed-script.
- **Tanglish human audit:** 40 items, 38 answered; hallucinated agreement 78.9%, kappa 0.587 [0.368, 0.804]; correct weighted kappa 0.806; supported weighted kappa 0.484. The judge is stricter than the human (8 vs 0 disagreements in one direction). Detector on the 38 human labels: AUROC 0.756 [0.578, 0.914].
- **Semantic entropy (10 samples, 150 items):** AUROC 0.860 [0.800, 0.913]; FREE 0.900 [0.839, 0.952]; FULL 0.913 [0.855, 0.960]; FREE minus SE +0.040 [-0.026, +0.107]; FREE+SE minus FREE +0.0085 [-0.012, +0.030]; Spearman 0.627. Measured cost is 26.25 s per item (25.79 sampling + 0.46 clustering) and 10 extra generations, against 0 for the FREE detector.

### Limitations

- The semantic-entropy NLI calculation uses a pretrained multilingual NLI model zero-shot on Tamil.
- The 150-item semantic-entropy subset is smaller and harder than the full set, limiting generalizability.
- Tanglish questions are synthetic and may not represent natural user queries.
- The detector is evaluated against judge-produced labels, which are not human ground truth.

## Demo status

`src/demo.py` runs end to end (model load about 35 s, then about 4 to 9 s per question; needs about 16 GB of free virtual memory on Windows). On the two gold-demo questions (sample ids 0 and 2) it reproduces the stored run: the retrieved passage, top-1 score and prompt match exactly; 15 of 16 features are identical (answer length 92 vs 91 tokens for sample 0, from 4-bit generation); the hallucination scores are 1.0000 vs 1.0000 and 0.9873 vs 0.9873; both are flagged at threshold 0.611. An earlier mismatch came from a question-lookup bug (feature ids were used as positions in the 1,000-question file instead of in the 500-question sample manifest), which was fixed. Both demo questions are hallucination cases, so the demo shows flagging only.

## 8. Known Issues and Workarounds

| Issue | Cause | Workaround | Status |
|-------|-------|-----------|--------|
| OSError 1455 paging-file errors | Windows commit limit | Needs ~16 GB free virtual memory and about 20 GB free on C:; close other apps; `prewarm_commit()` helps | Applied in src/11, src/demo |
| Tamil printed as `?` (Windows cp1252) | Default console encoding | `sys.stdout.reconfigure(encoding="utf-8")` | Applied in all scripts |
| Model cache overflows C: drive | HF_HOME default = C: | Set `HF_HOME=D:\` before run | see docs_extra/QUICK_REFERENCE.txt |
| Romanized (Tanglish) retrieval fails | multilingual-e5-base has seen little Romanized Tamil | Transliterate to Tamil script before retrieval | Use Tamil script only |
| Text overlap in figures | Automatic matplotlib layout | Automated overlap checker in regenerate_figures.py | All checks pass ("no overlaps") |

## 9. Limitations

1. **Retrieval dataset artifacts:** 21.4% of eval questions have unanswerable gold passages (stubs, off-topic). These are kept as natural negatives for hallucination detection but inflate reported miss rates.

2. **In-sample performance:** FREE detector AUROC 0.9483 is in-sample (trained and evaluated on same 287 samples). Cross-validated AUROC estimate: 0.9347.

3. **Script limitation:** Romanized (Tanglish) unsuitable for production (9.57% Recall@1, requires transliteration). All results use Tamil Unicode script only.

4. **Single generator:** Evaluation uses only Llama-3.1-8B-Instruct with locked config. Generalization to other LLMs (Claude, GPT, etc.) not tested.

5. **Judging and audit:** Labels were judged by ChatGPT and audited blind by a human on 60 items (55 paired, kappa 0.55); the remaining items were not human-checked.

6. **Limited evaluation scope:** Synthetic Tanglish evaluation covers retrieval only; there is no Tanglish answer detection or English run. The generator uses 4-bit quantization.

7. **Data volume:** Labeled set is 287 non-abstained rows. Applicability to other domains (news, medical) unverified.

8. **GPU constraint:** 4-bit quantization essential; 8GB VRAM is tight. Larger models or batch processing not feasible without re-quantization or different hardware.

## 10. Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify environment
python src/00_check_environment.py

# 3. Train FREE detector (optional—already done)
python src/24_train_free_detector.py

# 4. Run demo
python src/demo.py --gold-demo

# 5. View results
Get-Content results/summary_tables.md
Get-Content logs/demo_check.md
```

**Access:** Llama-3.1-8B-Instruct is gated; set `HF_TOKEN` and accept the model license before running model-dependent steps.

**Manual work:** Scripts 18-20 and the labeling steps require manual work, including the human audit and ChatGPT judging.

---

**Generated:** 2026-11-14  
**Project:** rag-hallucination-tamil  
**Status:** experiments complete; demo is illustrative
