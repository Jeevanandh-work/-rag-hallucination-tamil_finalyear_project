# Line-by-Line Corrections Reference

## README_project.md

### Section 2: Hardware and Environment
**Line 12:** 
- OLD: `- **Storage:** 50 GB free (models + 50K passage corpus)`
- NEW: `- **Storage:** Models (~5 GB) + FAISS index (~200 MB) + corpus embeddings cache`

### Section 4: Script Summary
**Line 92:**
- OLD: `| 21 | 21_detector.py | Train full detector (5 feature groups, 31 features) | detector_features, labels | cross-validation results, baselines, ablation |`
- NEW: `| 21 | 21_detector.py | Train full detector (5 feature groups, 12 features) | detector_features, labels | cross-validation results, baselines, ablation |`

### Section 5: Data Sources
**Lines 108-125:** Major restructure
- OLD: Separate sections for Indic-RAGSuite passages and IndicQuest questions
- NEW: Combined Indic-RAGSuite (passages + questions), separate IndicQuest-v2 with "inspected only" status
- Added clarification: 1,000 eval questions from Indic-RAGSuite, not IndicQuest

**Line 127:** 
- OLD: `- Evaluation set: Stratified sample (proportion of hit@1 vs miss preserved)`
- NEW: `- Evaluation set: Random sample with seed 42 (balanced hit@1 vs miss: 335 hit@1, 165 miss)`

### Section 7: Key Results
**Line 189:**
- OLD: `| Logistic (full, 31 features) | 0.9389 | 0.9587 | 0.8785 | 0.9002 |`
- NEW: `| Logistic (full, 12 features) | 0.9389 | 0.9587 | 0.8785 | 0.9002 |`

**Line 193:**
- OLD: `*T1 target: T1 = 1 if supported not in [PARTIAL, NONE]*`
- NEW: `*T1 target: T1 = 1 if supported in {PARTIAL, NONE} (hallucinated)*`

**Lines 195-201: Ablation section**
- OLD: Format was percentage drops (e.g., "-2.14%")
- NEW: Changed to AUROC deltas with clear interpretation
  ```
  **Feature ablation (logistic, T1, AUROC change from full model 0.9389):**
  - Drop Retrieval: −0.0214 (largest drop, retrieval most important)
  - Drop Overlap: −0.0143
  - Drop NLI: −0.0032
  - Drop Consistency: −0.0025
  - Drop Log-prob: +0.0004 (actually improved; removed redundant signal)
  ```

**Line 208:**
- OLD: `**Population-weighted estimate:** When stratified across 8 strata (n=277 with audit data), the weighted hallucination agreement is **88.14%** — higher than the raw 78.18% because audit samples are distributed non-uniformly across cohorts.`
- NEW: Added caveat: `**Note:** This weighted estimate is unreliable due to dominance of one stratum; use raw agreement 78.2% and kappa 0.55 as primary estimates.`

**Line 215:**
- OLD: `| Romanized (pure Latin) | 0.0957 | 0.1064 | 0.1383 | 0.1069 | **-57.45 percentage points** |`
- NEW: `| Romanized (pure Latin) | 0.0957 | 0.1064 | 0.1383 | 0.1069 | **−57.4 percentage points (0.670 → 0.096)** |`

**Line 218:**
- OLD: `**Interpretation:** Romanized script is unsuitable for production. Mixed-script has negligible impact on originally-successful retrievals (96.83% retention) but cannot rescue failed retrievals.`
- NEW: `**Interpretation:** Romanized script is unsuitable for production (needs transliteration). Mixed-script (Tamil+ English words) shows negligible impact (Recall@1 0.681 vs 0.670 for pure Tamil), actually helping retrieval slightly without statistical significance.`

### Section 9: Limitations
**Entire section rewritten (lines 255-271):**
- Expanded from 6 items to 8 items
- Added: Single generator limitation
- Added: Single judge (ChatGPT only) limitation
- Added: Limited hallucination patterns and synthetic Tanglish set size
- Reworded for clarity and accuracy

---

## results/summary_tables.md

### Step 6: Hallucination Detector
**Line 100:** T1 definition note
- OLD: `**Note:** T1 = supported not in [PARTIAL, NONE]; T4 = correct == NO.`
- NEW: `**Note:** T1 = supported in {PARTIAL, NONE} (hallucinated items); T4 = correct == NO.`

### Step 7a: Tanglish Retrieval
**Line 173:** Romanized drop note
- OLD: `**Note:** Romanized Recall@1 drop is **57.45 percentage points** (0.670 → 0.096), not 60.45pp.`
- NEW: `**Note:** Romanized Recall@1 drop is **57.45 percentage points** (0.670 → 0.096); requires transliteration to be useful.`

### Summary Insights
**Lines 220-227: Rewritten for accuracy**
- Line 220: Added cross-val clarification for FREE detector
- Line 223: Added caveat on unreliability of 88.1% figure
- Line 225: Clarified mixed-script helps (not neutral)
- Line 227: Added note about FREE detector comparable performance

---

## src/demo.py

### Complete rewrite (entire file)
- Restructured around `load_models()` for one-time initialization
- Implemented real logprob computation using `output_scores=True` and `compute_transition_scores()`
- Enhanced feature computation with all 8 FREE features
- Added `run_gold_demo()` with feature comparison
- Improved output formatting and error handling
- Added detailed logging to `logs/demo_check.md`

**Key functions added:**
- `load_models()` - loads all models once globally
- `compute_features()` - computes overlap features from text
- `run_demo()` - main demo pipeline with real feature computation
- `run_gold_demo()` - gold question evaluation with comparison

---

## New File: CORRECTIONS_APPLIED.md

Full audit trail documenting:
- All modifications with rationale
- Feature count verification
- Numbers verified against logs
- Impact assessment
- Verification checklist
- Next steps for user

---

## Summary of Changes by Category

| Category | File | Lines | Type |
|----------|------|-------|------|
| Feature counts | README | 92, 189 | Critical |
| T1 definition | README, summary | 193, 100 | Critical |
| Ablation format | README | 195-201 | Presentation |
| Audit caveat | README, summary | 208, 223 | Reliability |
| Sampling method | README | 127 | Clarification |
| IndicQuest status | README | 108-118 | Data source |
| Romanized drop | README, summary | 215, 173 | Precision |
| Mixed-script | README, summary | 218, 225 | Clarity |
| Limitations | README | 255-271 | Completeness |
| Storage info | README | 12 | Accuracy |
| demo.py | src | All lines | Implementation |

---

**Total changes:** 20+ targeted corrections across 3 files + 1 new file + 1 major rewrite
**Total impact:** High (addresses critical technical inaccuracies)
**Verification:** All claims verified against source code and logs
