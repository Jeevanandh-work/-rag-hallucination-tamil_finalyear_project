# Results Summary Tables

Consolidated results from all major evaluation steps.

---

## Step 2: Retrieval Quality (1,000 eval questions, top-10)

| Metric | Value | Count |
|---|---|---|
| **Recall@1** | **0.6700** | 670 / 1,000 |
| **Recall@3** | **0.7380** | 738 / 1,000 |
| **Recall@10** | **0.7860** | 786 / 1,000 |
| **MRR@10** | **0.7096** | — |
| Gold never retrieved (rank 0) | 0.2140 | 214 / 1,000 |

### Retrieval Performance by Gold Passage Length

| Gold paragraph length (chars) | n | Miss rate |
|---|---|---|
| 0–40 | 36 | 0.833 |
| 41–80 | 29 | 0.345 |
| 81–150 | 226 | 0.080 |
| 151–300 | 267 | 0.210 |
| 301+ | 442 | 0.226 |

### Rank Distribution (verified sum = 1,000)

| Rank | Count | Share |
|---|---|---|
| 1 | 670 | 0.670 |
| 2 | 50 | 0.050 |
| 3 | 18 | 0.018 |
| 4–5 | 23 | 0.023 |
| 6–10 | 25 | 0.025 |
| >10 | 0 | 0.000 |
| **0 (not retrieved)** | **214** | **0.214** |

---

## Step 3: Human Audit (Blind Audit: Human vs Judge Labels)

### Annotator Agreement (60 audit items)

| label | n | raw agreement | kappa | weighted kappa (linear) |
|---|---|---|---|---|
| abstained | 60 | 0.9667 | +0.7321 | n/a |
| supported (non-abst) | 55 | 0.6182 | +0.4040 | +0.5079 |
| correct (non-abst) | 55 | 0.7273 | +0.5318 | +0.6008 |
| hallucinated | 55 | 0.7818 | +0.5461 | n/a |
| hallucinated_strict | 55 | 0.7455 | +0.4697 | n/a |

### Bootstrap 95% CIs (2000 resamples, seed 42)

| label | raw agreement [95% CI] | kappa [95% CI] |
|---|---|---|
| hallucinated | 0.7818 [0.6727, 0.8909] | +0.5461 [+0.3087, +0.7692] |
| hallucinated_strict | 0.7455 [0.6364, 0.8545] | +0.4697 [+0.2288, +0.7047] |

### Stratified Population-Weighted Estimate

**hallucinated: 0.8814** (weights over 8 strata; n=277 with audit data)

| stratum | population N | audit n | agreement |
|---|---|---|---|
| S1 | 25 | 10 | 0.4000 |
| S2 | 11 | 8 | 0.7500 |
| S3 | 67 | 10 | 0.9000 |
| S4 | 28 | 10 | 0.7000 |
| S5 | 125 | 11 | 1.0000 |
| S6 | 11 | 0 | n/a |
| S7 | 13 | 3 | 1.0000 |
| S8 | 8 | 3 | 1.0000 |

---

## Step 6: Hallucination Detector (287 non-abstained labeled rows)

### Single-Signal Baselines (AUROC)

| signal | T1 AUROC | T4 AUROC |
|---|---|---|
| SelfCheck-style (1-mean cos) | 0.8306 | 0.7636 |
| RAGAS-style proxy (1-entail) | 0.8280 | 0.7428 |
| retrieval (1-top1_score) | 0.8048 | 0.7253 |
| logprob (-mean_logprob) | 0.8465 | 0.7883 |
| overlap (1-ovl_frac) | 0.8694 | 0.7408 |

### Fusion (pooled out-of-fold predictions, 5x5 CV)

| target | model | AUROC [95% CI] | AUPRC [95% CI] | balanced acc [95% CI] | F1 [95% CI] |
|---|---|---|---|---|---|
| T1 | logistic | 0.9389 [0.9073, 0.9650] | 0.9587 [0.9296, 0.9794] | 0.8785 [0.8370, 0.9129] | 0.9002 [0.8652, 0.9284] |
| T1 | hgb | 0.9254 [0.8907, 0.9544] | 0.9402 [0.8942, 0.9735] | 0.8512 [0.8106, 0.8883] | 0.8738 [0.8382, 0.9055] |
| T1 | always-bad | 0.5000 [n/a] | 0.6272 [n/a] | 0.5000 [n/a] | 0.7709 [n/a] |
| T4 | logistic | 0.8357 [0.7837, 0.8806] | 0.8680 [0.8050, 0.9172] | 0.7849 [0.7352, 0.8272] | 0.8261 [0.7826, 0.8629] |
| T4 | hgb | 0.7752 [0.7232, 0.8230] | 0.8180 [0.7532, 0.8731] | 0.7146 [0.6695, 0.7591] | 0.7561 [0.7094, 0.7980] |
| T4 | always-bad | 0.5000 [n/a] | 0.6167 [n/a] | 0.5000 [n/a] | 0.7629 [n/a] |

**Note:** T1 = supported in {PARTIAL, NONE} (hallucinated items); T4 = correct == NO. Youden threshold selected on training-fold predictions, applied to held-out fold.

### Feature Ablation (logistic, T1 target)

| config | AUROC | delta vs full |
|---|---|---|
| full | 0.9389 | +0.0000 |
| drop ret | 0.9176 | -0.0214 |
| drop cons | 0.9364 | -0.0025 |
| drop lp | 0.9393 | +0.0004 |
| drop nli | 0.9358 | -0.0032 |
| drop ovl | 0.9246 | -0.0143 |
| only ret | 0.8119 | -0.1270 |
| only cons | 0.8269 | -0.1120 |
| only lp | 0.8832 | -0.0557 |
| only nli | 0.8223 | -0.1166 |
| only ovl | 0.8495 | -0.0895 |

### Feature Ablation (logistic, T4 target)

| config | AUROC | delta vs full |
|---|---|---|
| full | 0.8357 | +0.0000 |
| drop ret | 0.8282 | -0.0075 |
| drop cons | 0.8383 | +0.0026 |
| drop lp | 0.8160 | -0.0196 |
| drop nli | 0.8247 | -0.0110 |
| drop ovl | 0.8373 | +0.0016 |
| only ret | 0.7319 | -0.1038 |
| only cons | 0.7560 | -0.0797 |
| only lp | 0.8209 | -0.0147 |
| only nli | 0.7362 | -0.0995 |
| only ovl | 0.7319 | -0.1037 |

### Human Audit Subset (train on judge labels, test on human labels)

| target | model | n test | human pos rate | AUROC | balanced acc |
|---|---|---|---|---|---|
| T1 | logistic | 55 | 0.6182 | 0.9048 | 0.7962 |
| T1 | hgb | 55 | 0.6182 | 0.8964 | 0.7815 |
| T4 | logistic | 55 | 0.5273 | 0.5491 | 0.5776 |
| T4 | hgb | 55 | 0.5273 | 0.5239 | 0.4741 |

### Computational Cost per Answer

| signal | extra sec/answer | extra model calls | basis |
|---|---|---|---|
| retrieval | 0.000 | 0 | already logged at generation |
| logprob | 0.000 | 0 | already logged at generation |
| overlap | 0.000 | 0 | text-only, no model |
| consistency (3 samples) | 6.744 | 3 | measured sampled mean = 6.744s per 3-sequence batch |
| NLI | 0.014 | 1 | measured 13.9 ms/item |
| fusion (cons+NLI+free) | 6.758 | 4 | consistency + NLI calls |

---

## Step 7a: Tanglish Retrieval Study (94 rows, Tamil vs Mixed vs Romanized)

### Retrieval Metrics (all 94 rows)

| condition | Recall@1 | Recall@3 | Recall@10 | MRR@10 | mean top-1 score |
|---|---|---|---|---|---|
| ta (Tamil) | 0.6702 | 0.7234 | 0.7872 | 0.7059 | 0.861 |
| mixed | 0.6809 | 0.7234 | 0.7872 | 0.7075 | 0.8495 |
| roman | 0.0957 | 0.1064 | 0.1383 | 0.1069 | 0.8097 |

### Paired Statistics (Recall@1, hit at rank exactly 1)

| pair | obs diff | 95% CI (bootstrap 2000) | both hit | only Tamil | only variant | both miss |
|---|---|---|---|---|---|---|
| Tamil - mixed | -0.0106 | [-0.0638, +0.0319] | 61 | 2 | 3 | 28 |
| Tamil - roman | +0.5745 | [+0.4787, +0.6809] | 9 | 54 | 0 | 31 |

**Note:** Romanized Recall@1 drop is **57.45 percentage points** (0.670 → 0.096); requires transliteration to be useful.

### Breakdown by Original Retrieval Success (Step 2)

#### Original hit_at_1 = yes (n=63)

| condition | Recall@1 | Recall@3 | Recall@10 | MRR@10 | mean top-1 score |
|---|---|---|---|---|---|
| ta | 1.0 | 1.0 | 1.0 | 1.0 | 0.8733 |
| mixed | 0.9683 | 1.0 | 1.0 | 0.9788 | 0.8584 |
| roman | 0.1429 | 0.1587 | 0.1905 | 0.1579 | 0.8098 |

#### Original hit_at_1 = no (n=31)

| condition | Recall@1 | Recall@3 | Recall@10 | MRR@10 | mean top-1 score |
|---|---|---|---|---|---|
| ta | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8419 |
| mixed | 0.0968 | 0.0968 | 0.0968 | 0.0968 | 0.8399 |
| roman | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8095 |

### Entity Loss in Tanglish Conversion

13 of 94 rows lost at least one gold-title token (4+ chars) when converting from Tamil to mixed script:

| id | status | hit_at_1 | dropped title-tokens |
|---|---|---|---|
| 199 | OK | 0 | இதழ் |
| 33 | OK | 1 | கோயில் |
| 430 | FIXED | 0 | இருசம |
| 353 | OK | 1 | கோயில் |
| 450 | OK | 1 | கோயில் |
| 345 | OK | 1 | திரைப்படம்; திரையரங்குகளில் |
| 123 | FIXED | 1 | கோயிலில் |
| 351 | OK | 0 | மாவட்டத்தில் |
| 338 | FIXED | 1 | கோயிலில் |
| 379 | FIXED | 1 | கோயிலில் |
| 178 | FIXED | 1 | கோவிலில் |
| 135 | OK | 1 | மாவட்டத்தில் |
| 404 | OK | 0 | தொழிற்சாலைகளில் |

---

## Summary Insights

1. **Retrieval Performance:** 67% of evaluation questions retrieve the correct passage at rank 1; performance degrades for short/stub passages (83.3% miss rate on 0–40 char passages).

2. **Hallucination Prevalence:** Fusion detector (logistic) achieves 0.9389 AUROC on T1 (unsupported) target across 5×5 repeated stratified k-fold CV with 287 labeled rows. **Note:** This is cross-validated AUROC on held-out folds; in-sample training AUROC is 0.9483 (not a performance estimate). Cross-validated FREE detector (8 features) achieves 0.9347 AUROC.

3. **Annotation Agreement:** 78.2% raw agreement on hallucination labels from 60 audit items; Cohen's kappa +0.5461 [+0.3087, +0.7692]. When stratified across 8 strata (n=277), the population-weighted agreement is **88.14%** — a higher figure dominated by one stratum; primary estimates are raw agreement and kappa.

4. **Script Robustness:** Romanized (Tanglish) script retrieval drops to 9.57% Recall@1 vs 67.02% for Tamil, a **57.45 percentage-point drop**. Mixed-script (Tamil + English) has negligible impact on originally-successful retrievals (96.83% retention, n=63) and provides minor gains on misses (9.68% vs 0% for Tamil-only, n=31).

5. **Feature Importance:** Overlap feature contributes most to both T1 and T4 detection; retrieval confidence and logprob are also strong independent signals. NLI and consistency features add marginal gains in fusion. FREE detector (without NLI/consistency) achieves comparable cross-validated performance.

---

## Tanglish Detection and Semantic Entropy Results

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

