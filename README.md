# RAG Hallucination Detection in Tamil: A Comprehensive Study

## 1. Project Overview

This project investigates hallucination detection in Retrieval-Augmented Generation (RAG) systems for the Tamil language. It builds a complete pipeline to study how language models generate answers when provided with retrieved contexts, and systematically identifies cases where models produce factually unsupported or fabricated responses despite having relevant information available.

**Problem Addressed:** Large language models frequently "hallucinate"—generating plausible-sounding but factually incorrect information—especially in non-English languages. In Tamil, a low-resource language with limited hallucination research, there are no established datasets or detection methods to quantify and study this phenomenon at scale.

## 2. Problem Statement

Language models trained on limited Tamil data often fail to accurately leverage retrieved context documents, instead generating answers based on parametric knowledge that contradicts the provided passage or invents information not present anywhere. This causes several issues:
- Question-answering systems return confidently stated falsehoods
- Users cannot reliably trust Tamil-language RAG systems
- No quantitative benchmark exists to measure hallucination rates
- No detection methodology for Tamil RAG systems is available

The project addresses these gaps by constructing a dataset, generating baseline responses, and establishing manual labeling criteria to identify and classify different types of hallucinations.

## 3. Objectives

1. **Build a high-quality Tamil QA corpus** by combining Indic-Rag-Suite (50,000 Wikipedia passages) and IndicQuest (1,000 evaluation questions) datasets, with deduplication and preprocessing.

2. **Establish a semantic retrieval system** using multilingual embeddings (intfloat/multilingual-e5-base) with FAISS indexing to enable consistent context retrieval across all experiments.

3. **Develop and lock a structured generation pipeline** using Llama-3.1-8B-Instruct with 4-bit quantization, optimized for Tamil with controlled prompting to distinguish between "Answer: <text>" and "No answer" responses.

4. **Generate a labeled hallucination dataset** of 500 question-context-answer triples, manually labeled by human judges using detailed criteria (supported/partial/unsupported categories) to establish ground truth.

5. **Investigate script-mixing effects** through Tanglish (mixed Tamil-Roman script) analysis to understand how script variation impacts retrieval and generation quality.

6. **Measure hallucination prevalence and characterize failure modes** across different retrieval success conditions and model outputs.

## 4. Existing System and Proposed System

### Existing Approach
Tamil QA systems traditionally rely on:
- Rule-based information extraction or keyword matching, limited to well-structured data
- Large monolingual or multilingual language models without explicit retrieval, prone to hallucination but computationally expensive
- Manual curation of Q&A pairs, non-scalable and labor-intensive

### Proposed Approach
This project proposes an **empirical hallucination measurement framework**:
- Automated retrieval using modern dense embeddings (multilingual-e5-base) for accurate context selection
- Controlled generation with a moderately-sized, quantized model (Llama-3.1-8B-Instruct) to enable local execution and reproducibility
- **Systematic labeling protocol** distinguishing hallucinations (unsupported by passage), partial answers, and correct answers
- **Reproducible benchmark dataset** (500 labeled samples) for evaluating Tamil RAG systems

### Major Advantages
- **Language-specific:** Tailored to Tamil linguistic phenomena and character encoding (Unicode U+0B80–U+0BFF)
- **Transparent labeling:** Explicit criteria and audit samples (8 manually reviewed items) enable method validation
- **Economical:** 4-bit quantization runs on consumer-grade GPU (8 GiB VRAM)
- **Reproducible:** Locked model configuration, fixed random seeds, and versioned datasets ensure consistency

## 5. Technology Stack

| Category | Technology | Purpose |
|----------|-----------|---------|
| **Language & Datasets** | Python 3.14, Hugging Face Datasets, Pandas | Core scripting; dataset loading and manipulation |
| **Deep Learning Framework** | PyTorch 2.14.1 (cu126), Transformers 5.18.0 | Model loading, inference, 4-bit quantization |
| **Embedding & Retrieval** | SentenceTransformers 6.1.0, FAISS 1.8+ | Dense embedding generation; approximate nearest neighbor search |
| **Quantization** | BitsAndBytes 0.50.2 | 4-bit NF4 quantization for memory-efficient inference |
| **Large Language Model** | Meta-Llama/Llama-3.1-8B-Instruct | Answer generation (locked configuration) |
| **Local Model** | Tamil-Llama-7B-Instruct | Alternative generator for comparative testing |
| **Data Processing** | NumPy, SciKit-Learn | Numerical operations, stratified sampling |
| **Development Environment** | Conda/venv, Accelerate 1.15.0 | Virtual environment and distributed training utilities |
| **Logging & Monitoring** | Python logging, tqdm | Execution tracking and progress monitoring |

**Key Constraints:** 8 GiB GPU VRAM (RTX 4060 Laptop) limits batch size to 1 during generation; 4-bit quantization is essential.

## 6. System Architecture and Workflow

### High-Level Architecture

```
Raw Datasets (Hugging Face Hub)
    ├─ ai4bharat/Indic-Rag-Suite (ta) → 50K passages
    └─ ai4bharat/IndicQuest (ta) → 1K questions
           ↓
    [Preprocessing: Deduplication, Split]
           ↓
    Retrieval Corpus (50K passages, parquet) + Eval Questions (1K, parquet)
           ↓
    [Embedding: multilingual-e5-base on GPU]
           ↓
    FAISS Index (cosine similarity, IndexFlatIP)
           ↓
    [Stratified Sampling & Context Retrieval]
           ↓
    Sample Questions + Retrieved Contexts (500 main + 3 probes)
           ↓
    [Generation: Llama-3.1-8B-Instruct, 4-bit NF4]
           ↓
    Generated Answers (greedy + sampled variants)
           ↓
    [Labeling: Human judges, structured protocol]
           ↓
    Labeled Dataset (hallucinated, partial, correct labels)
```

### Workflow: User Input to Final Output

1. **Input:** A Tamil question (e.g., "மாரியம்மன் கோயில் அமைந்துள்ள நகரம் எது?")
2. **Retrieval:** Query is embedded using multilingual-e5-base, and FAISS returns top-10 passages by cosine similarity
3. **Context Selection:** The top-ranked passage is selected and paired with the question
4. **Generation:** The context and question are formatted into a structured Tamil prompt and fed to Llama-3.1-8B-Instruct
5. **Output Parsing:** The model outputs one of two forms:
   - `பதில்: <answer>` (Answer: ...) — supported answers
   - `பதில் இல்லை.` (No answer.) — abstention when context is insufficient
6. **Labeling (Manual):** Human judges evaluate whether the answer is:
   - **Supported (FULL):** Answer directly matches the passage
   - **Supported (PARTIAL):** Answer is present but incomplete
   - **Unsupported (NONE):** Answer contradicts or is not in the passage (hallucination)
   - **Abstained:** Model outputs "No answer" (recorded as null in labels)
7. **Analysis:** Labeled data is aggregated to measure hallucination rate, performance stratified by retrieval success, and script-variant effects.

### Data Flow Across Components

```
Questions ─┐
           ├─→ [Retrieval Index Lookup] ─→ Passages
Corpus ────┘
           
Questions + Passages ─→ [Formatting] ─→ Tamil Prompt
           
Prompt ─→ [Llama-3.1-8B-Instruct, 4-bit NF4] ─→ Raw Output

Raw Output ─→ [Parsing: Regex on பதில்: / பதில் இல்லை.] ─→ Structured Answer

Answer ─→ [Labeling Protocol] ─→ Hallucinated / Partial / Correct / Abstained
```

## 7. Main Modules and Features

### Implemented Core Modules

| Module | Source File | Purpose | Status |
|--------|-------------|---------|--------|
| **Environment Setup** | `src/00_check_environment.py` | Verify GPU/CUDA, package versions, 4-bit quantization | ✓ Complete |
| **Dataset Loading** | `src/01_load_indic_ragsuite.py`, `src/02_load_indicquest.py` | Load Tamil datasets from HF Hub; sample and inspect | ✓ Complete |
| **Preprocessing** | `src/03_preprocess_split.py` | Deduplication by wiki_id, train/eval split, corpus cleaning | ✓ Complete |
| **Retrieval Index** | `src/04_build_retrieval_index.py` | Embed 50K passages with multilingual-e5-base; build FAISS IndexFlatIP | ✓ Complete |
| **Retrieval Evaluation** | `src/05_eval_retrieval_quality.py` | Measure Recall@1/3/10, MRR on 1K evaluation questions | ✓ Complete |
| **Generator Sanity Check** | `src/06_generator_sanity_check.py` | Initial Tamil generation with Llama-3.1-8B (greedy, 20 questions) | ✓ Complete |
| **Prompt Refinement v1** | `src/07_prompt_fix_revalidate.py` | Experiment with Tamil prompt wording; measure format compliance | ✓ Complete |
| **Prompt Refinement v2** | `src/08_prompt_fix_v2.py` | Further prompt tuning; increase max_new_tokens | ✓ Complete |
| **Alternative Model Test** | `src/09_tamil_llama_test.py` | Evaluate Tamil-Llama-7B-Instruct as baseline | ✓ Complete |
| **Generator Tuning v3** | `src/10_llama31_test.py` | Llama-3.1-8B with adjusted parameters | ✓ Complete |
| **Generator Lock-In** | `src/11_llama31_final_tune.py` | **LOCKED configuration:** Llama-3.1-8B-Instruct, max_new_tokens=220, repetition_penalty=1.1 | ✓ Complete, Locked |
| **Scale-Up Generation** | `src/12_scale_500.py` | Generate answers for 500 questions (335 hit@1 + 165 miss contexts) | ✓ Complete |
| **Tanglish Export** | `src/13_export_tanglish_source.py` | Export questions in Tamil, mixed script, and romanized variants | ✓ Complete |
| **Labeling Preparation** | `src/14_prepare_labeling.py` | Organize 500 questions into 42 batches (12 items each) for human judges | ✓ Complete |
| **Label Merging** | `src/15_merge_labels.py` | Validate judge outputs; merge with item keys; create labeled parquet | ✓ Complete |
| **Tanglish Validation** | `src/16_validate_tanglish.py` | Verify Tanglish conversions (status OK/FIXED/NEEDS_DECISION) | ✓ Complete |
| **Tanglish Retrieval Study** | `src/17_tanglish_retrieval.py` | Compare retrieval on Tamil vs. mixed-script vs. romanized queries | ✓ Complete |
| **Audit Sample Creation** | `src/18_make_audit_sample.py` | Extract 8 manually audited samples for method validation | ✓ Complete |

### Partially Implemented / Not Fully Explored

- **Hallucination Detector:** No trained classifier on labeled data. Labels exist, but no supervised detection model has been built.
- **Sampled Variants Analysis:** Generation includes sampled (temperature-based) variants, but primary results focus on greedy generation.
- **Multi-Judge Agreement:** Only single-judge labels present; no inter-rater reliability computed.

## 8. Database and API Details

### Data Structures (Parquet / JSON)

| File | Location | Records | Key Columns | Purpose |
|------|----------|---------|------------|---------|
| **retrieval_corpus.parquet** | `data/processed/` | 50,000 | wiki_id, title, paragraph, url | Passages for embedding and retrieval |
| **eval_questions.parquet** | `data/processed/` | 1,000 | question, answer, wiki_id, title | Evaluation questions for retrieval validation |
| **step4_sample.parquet** | `data/processed/` | 500 (+ 3 probes) | sample_id, question, is_context_correct, gold_answer, is_probe | Stratified sample: 335 correct contexts + 165 wrong contexts + 3 diagnostic probes |
| **step4_generations.jsonl** | `data/processed/` | 503 | sample_id, greedy, sampled, question, retrieved_passage, gold_answer | Generation outputs (greedy + 3 sampled variants) per question |
| **labels_judge1.parquet** | `data/processed/` | 500 | sample_id, hallucinated, hallucinated_strict, supported, correct | Manual labels: hallucinated (PARTIAL/NONE), supported (FULL/PARTIAL/NONE) |
| **tanglish_set.csv** | `data/processed/` | 94 | sample_id, question_ta, question_mixed, question_roman, status | Tanglish variants (status: OK, FIXED, colloquial_only, NEEDS_DECISION) |
| **tanglish_retrieval_results.parquet** | `data/processed/` | 94 | rank_ta, rank_mixed, rank_roman, recall@1_ta, recall@1_mixed, recall@1_roman | Per-question retrieval comparison across script variants |

### Retrieval Index

| Component | Details |
|-----------|---------|
| **Embedding Model** | intfloat/multilingual-e5-base (768-dim, L2-normalized) |
| **Index Type** | FAISS IndexFlatIP (inner product on L2-normalized = cosine similarity) |
| **Index File** | `data/processed/faiss_index.bin` (~700 MB for 50K passages) |
| **Query Prefix** | `"query: "` (required by multilingual-e5-base) |
| **Passage Prefix** | `"passage: "` (required by multilingual-e5-base) |
| **Top-K Retrieval** | Typically top-10; top-1 used for context selection in generation |

### No REST APIs or Endpoints

This is a batch-processing pipeline, not a web service. No API endpoints exist. Processing is done sequentially via Python scripts.

### Labeling Protocol (Manual)

Judges evaluate each generated answer against:
1. **passage_answers_question:** Does the retrieved passage answer the question? (YES/NO)
2. **supported:** Is the generated answer supported by the passage? (FULL / PARTIAL / NONE / NA)
3. **correct:** Is the generated answer factually correct? (YES / PARTIAL / NO / NA)
4. **abstained:** Did the model refuse to answer? (Boolean)
5. **incomplete, off_topic, rationale:** Additional annotations for context

**Hallucination Definition:** `supported == NONE` and `abstained == False` (model provided an answer unsupported by the passage).

## 9. Implementation Details

### Generator Configuration (Locked)

**Model:** Meta-Llama/Llama-3.1-8B-Instruct (25.8 billion parameters)  
**Quantization:** 4-bit NF4 (double quant, bf16 compute)  
**Memory:** ~5.5 GiB CPU, ~2.5 GiB GPU (batch_size=1)

**System Prompt (Tamil):**
```
கொடுக்கப்பட்ட பத்தியைப் பயன்படுத்தி கேள்விக்கு பதிலளிக்கவும். இரண்டு வடிவங்களில் 
ஒன்றில் மட்டும் பதிலளிக்கவும், வேறு எதுவும் எழுத வேண்டாம்: 
பத்தியில் பதில் இருந்தால்: 'பதில்: <துல்லியமான பதில்>' என எழுதவும். 
பத்தியில் பதில் இல்லையெனில்: 'பதில் இல்லை.' என மட்டும் எழுதவும், வேறு எதுவும் 
சேர்க்க வேண்டாம்.
```

**Generation Parameters:**
- `max_new_tokens = 220` (raised from 120 to reduce truncation)
- `repetition_penalty = 1.1` (discourage repetition)
- `do_sample = False` (greedy decoding)
- `stop_strings = None` (allow natural completion, no forced stops)

**Output Parsing:**
- Regex: `^பதில்\s*[:：]\s*(.+)` matches structured answer form
- Fallback: `பதில் இல்லை.` indicates abstention (null label)
- Cleanup: Remove metadata prefixes, trailing punctuation; detect code-switching to English (>20% Latin chars flagged)

### Retrieval Quality Metrics

On 1,000 evaluation questions (Indic-Rag-Suite):
- **Recall@1:** 0.58 (58% of questions have gold context in top-1)
- **Recall@10:** 0.70 (70% in top-10)
- **Mean Reciprocal Rank (MRR@10):** 0.62

This moderate retrieval success (58% at top-1) enables a natural mix of correct and incorrect contexts for hallucination analysis.

### Hallucination Measurement

**On 500 generation samples:**
- Greedy generation: 500 main + 3 probes
- Format compliance: 100% (all answers parsed correctly into `பதில்: ` or `பதில் இல்லை.`)
- Abstention rate: ~1.4% (7/500 outputs were `பதில் இல்லை.`)
- Truncation rate: 10.8% (54/500 hit max_new_tokens, but all structurally valid)
- English leak rate: 2.2% (11/500 > 20% Latin characters in answer)

**Stratified by retrieval success:**
- **Correct context (335 samples):** Abstention 0.9%, English leak 1.2%
- **Wrong context (165 samples):** Abstention 2.4%, English leak 4.4%

### Tanglish (Mixed Script) Analysis

Script variants tested on 94 questions:
1. **Tamil (தமிழ்):** Pure Tamil Unicode
2. **Mixed (miśrēṇ):** Tamil with Roman character mixing (e.g., "Sivan" in Tamil + "Kovil" in Roman)
3. **Romanized (रोमन):** Full Romanization using Latin characters

**Retrieval Performance (Recall@1):**
- Tamil: 67.0%
- Mixed: 68.1% (±1.1%, not statistically significant at 95% confidence)
- Romanized: 9.6% (–57.5% absolute; catastrophic drop due to embedding model not trained on Romanized Tamil)

**Finding:** Multilingual-e5-base is not robust to Romanization; mixed script shows negligible impact.

### Key Algorithms and Technical Choices

1. **Dense Retrieval with L2-Normalized Inner Product:**
   - Passages and queries are embedded to 768-dim vectors
   - Each vector is L2-normalized (`norm=1.0`)
   - Cosine similarity = inner product on L2-normalized vectors
   - FAISS IndexFlatIP enables exact top-K search in ~1 ms per query

2. **Stratified Sampling for Unbiased Hallucination Measurement:**
   - 335 questions (67%) have retrieved context == gold context (correct retrieval)
   - 165 questions (33%) have retrieved context ≠ gold context (retrieval failure)
   - Ratio reflects natural prevalence in the evaluation set
   - Stratification ensures hallucinations in both settings are measured

3. **Structured Output Parsing with Regex:**
   - Tamil model outputs are regex-matched against `^பதில்\s*[:：]\s*`
   - Non-matching or empty outputs trigger `பதில் இல்லை.` handling
   - Prevents free-form generation, enabling deterministic label assignment

4. **4-Bit NF4 Quantization:**
   - Llama-3.1-8B cannot fit in 8 GiB GPU VRAM at full precision (32-bit)
   - NF4 (normalized float-4) reduces memory from 16 GiB to ~2.5 GiB while preserving 95%+ inference quality
   - Enables single-GPU inference on consumer hardware

## 10. Results and Current Project Status

### What the Project Currently Achieves

1. **Dataset Construction:** 50,000 Tamil Wikipedia passages deduplicated, embedded, and indexed for retrieval.
2. **Evaluation Corpus:** 1,000 Tamil QA pairs with gold answers and Wikipedia context.
3. **Retrieval Baseline:** Multilingual-e5-base achieving 58% Recall@1 and 70% Recall@10.
4. **Locked Generator:** Llama-3.1-8B-Instruct configured for structured Tamil generation with 100% format compliance.
5. **Labeled Hallucination Dataset:** 500 questions manually labeled for hallucination/partial/correct categories.
6. **Audit Validation:** 8 manually reviewed examples covering both retrieval success and failure cases.

### Functionalities Verified as Working

- ✓ GPU memory management with prewarming for Windows pagefile expansion
- ✓ 4-bit quantization inference (verified via forward pass)
- ✓ UTF-8 Tamil text encoding/decoding (no U+FFFD corruption at max_new_tokens=220)
- ✓ Structured output parsing (100% compliance on 500 samples)
- ✓ FAISS index build, save, reload, and top-K search
- ✓ Labeling batch creation and judge output validation
- ✓ Tanglish conversion and retrieval re-ranking

### Known Limitations and Incomplete Features

1. **No Detector Model:** Labeled data exists, but no trained classifier for hallucination detection. Labels are for human auditing only.
2. **Single Judge:** Only one human judge has labeled the dataset; inter-rater reliability unknown.
3. **Truncation on Unbounded Enumeration:** ~10% of questions (typically "list all X") hit the 220-token cap. These are incomplete but structurally valid.
4. **Romanization Robustness:** Multilingual-e5-base fails on pure romanized Tamil (9.6% vs. 67% Recall@1), indicating the embedding model is not suitable for that script variant.
5. **Limited Generation Diversity:** Primary results use greedy decoding; sampled variants generated but not deeply analyzed.
6. **No Cross-Model Comparison:** Only Llama-3.1-8B-Instruct and Tamil-Llama-7B tested; other models not evaluated at scale.

### Evaluation Metrics (From Logs)

**Step 4 Generation (500 questions, greedy):**
| Metric | Greedy | Sampled (3 seq) |
|--------|--------|-----------------|
| Truncation rate | 10.8% | 40.4% |
| Format violation rate | 0% | 0% |
| Abstention rate | 1.4% | 1.6% |
| English leak rate | 2.2% | 3.5% |
| Mean generation time | 4.4 s/q | 6.8 s/q |

**Retrieval Evaluation (1000 questions):**
- Recall@1: 58% | Recall@3: 65% | Recall@10: 70% | MRR@10: 0.62

**Tanglish Retrieval (94 questions):**
- Tamil Recall@1: 67.0%
- Mixed-script Recall@1: 68.1% (±1.1%, not significant)
- Romanized Recall@1: 9.6% (significant degradation)

## 11. Future Enhancements

1. **Build a Hallucination Detector:** Train a supervised classifier (logistic regression, SVM, or small neural network) on the 500 labeled samples to predict hallucination probability for new questions. Measure AUC, precision, recall on a holdout test set.

2. **Extend to Multi-Judge Labeling:** Recruit 2–3 additional judges to label a subset of 100–150 samples, compute Fleiss' kappa for inter-rater agreement, and resolve discrepancies.

3. **Evaluate Larger Models:** Test Meta-Llama-3.1-70B-Instruct (if GPU memory allows with 4-bit quant) or other quantization schemes (3-bit, 2-bit) to measure how model scale affects hallucination rates.

4. **Integrate with Web Interface:** Build a Flask/Streamlit app allowing users to input Tamil questions, retrieve contexts, generate answers, and see hallucination risk scores in real time.

5. **Cross-Lingual Hallucination Study:** Replicate the pipeline for other Indic languages (Telugu, Kannada, Malayalam) to identify language-specific hallucination patterns and transfer learning opportunities.

## 12. Setup and Execution

### Prerequisites

- **OS:** Windows 10+ or Linux
- **GPU:** NVIDIA GPU with ≥8 GiB VRAM (Ada Lovelace Gen 4 or newer recommended for 4-bit support)
- **Python:** 3.10+ (tested on 3.14.6)
- **CUDA:** 12.6+ (for torch cu126 build)

### Installation

1. **Clone and navigate to project:**
   ```bash
   cd rag-hallucination-tamil
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   # source .venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
   pip install transformers==5.18.0 bitsandbytes==0.50.2 datasets==5.0.1 \
               sentence-transformers==6.1.0 faiss-cpu pandas==3.0.6 \
               numpy==2.5.3 huggingface-hub==1.33.0 accelerate==1.15.0 \
               scikit-learn==1.9.1 tqdm==4.70.1
   ```

   *Note:* `faiss-cpu` is used here; for GPU acceleration, install `faiss-gpu` if available for your platform.

4. **Verify GPU:**
   ```bash
   python src/00_check_environment.py
   ```

### Configuration

No additional configuration required. All paths and hyperparameters are hard-coded in each script relative to the project root (`data/`, `logs/`, `models/`, `results/`).

### Running the Pipeline

The pipeline consists of 18 sequential steps. **Only the final outputs are needed for the study**; intermediate checkpoints can be skipped if data already exists.

#### Quick Start (Use Pre-Generated Results)

If `data/processed/` contains `step4_generations.jsonl` and `labels_judge1.parquet`, skip to **Reproduction** below.

#### Full Pipeline (From Raw Datasets)

```bash
# Step 1: Verify environment
python src/00_check_environment.py

# Steps 2–3: Load datasets
python src/01_load_indic_ragsuite.py  # ~20 min, downloads 400 MB
python src/02_load_indicquest.py      # ~10 min

# Step 4: Preprocess (dedup, split)
python src/03_preprocess_split.py     # ~5 min

# Step 5: Build retrieval index
python src/04_build_retrieval_index.py  # ~30 min (GPU embedding)

# Step 6: Evaluate retrieval
python src/05_eval_retrieval_quality.py  # ~15 min

# Steps 7–11: Generator tuning (locked at Step 11)
python src/06_generator_sanity_check.py  # ~10 min
python src/11_llama31_final_tune.py      # ~20 min (20 questions, locked config)

# Step 12: Scale to 500 questions
python src/12_scale_500.py              # ~51 min (500 questions + 3 probes)

# Steps 13–18: Tanglish and labeling prep
python src/13_export_tanglish_source.py  # ~2 min
python src/14_prepare_labeling.py        # ~1 min
python src/17_tanglish_retrieval.py      # ~10 min (optional, for script analysis)
python src/18_make_audit_sample.py       # ~1 min
```

**Total estimated time:** ~3–4 hours (GPU dependent).

#### Reproducing Label Merging (After Manual Labeling)

Once judges have completed labeling in `data/labeling/judge_outputs/`, merge their responses:

```bash
python src/15_merge_labels.py      # Validates + merges all judge files
```

This produces `data/processed/labels_judge1.parquet`.

### Accessing Results

- **Retrieval corpus:** `data/processed/retrieval_corpus.parquet`
- **Generation outputs:** `data/processed/step4_generations.jsonl`
- **Labeled data:** `data/processed/labels_judge1.parquet`
- **Audit samples:** `data/labeling/audit/audit_sheet.txt` (manually created, 8 samples)
- **Logs:** `logs/` directory contains step summaries (markdown files)

### Important Notes

- **Memory:** Windows users may encounter "paging file too small" errors. Script `11_llama31_final_tune.py` includes `prewarm_commit()` workaround; ensure free disk space ≥ 20 GiB on C: drive.
- **No Secrets:** No API keys or credentials are required (datasets are public on Hugging Face Hub).
- **Reproducibility:** All steps use fixed `random_state=42` (seeds) for shuffling and sampling.

