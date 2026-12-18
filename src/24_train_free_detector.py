"""Step 24 - Train FREE hallucination detector on all labeled data.

FREE detector: retrieval + log-prob + overlap (no consistency or NLI).
Trains logistic regression on hallucinated target (287 non-abstained rows).
Saves fitted scaler, model, feature order, and Youden threshold (0.611 from CV).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from joblib import dump  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

SEP = "=" * 78
GEN_PATH = os.path.join("data", "processed", "step4_generations.jsonl")
LABELS_PATH = os.path.join("data", "processed", "labels_judge1.parquet")
FEAT_PATH = os.path.join("data", "processed", "detector_features.parquet")
DETECTOR_OUT = os.path.join("models", "free_detector.joblib")
SEED = 42

# FREE feature groups: retrieval, log-prob, overlap (NO consistency/NLI)
FREE_FEATS = [
    "top1_score", "score_margin",              # retrieval
    "greedy_mean_logprob", "greedy_min_logprob", "greedy_n_tokens", "truncated",  # logprob
    "ovl_frac", "ans_n_words",                 # overlap
]
YOUDEN_THRESHOLD = 0.611  # From cross-validation results


def section(t):
    print("\n" + SEP)
    print(t)
    print(SEP, flush=True)


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


# ================================================================
section("[0] Load features and labels")

# Load features
feat = pd.read_parquet(FEAT_PATH)
print(f"  detector_features.parquet: shape={feat.shape}")
print(f"  columns: {sorted(feat.columns)}")

# Load and filter labels
labels = pd.read_parquet(LABELS_PATH)
print(f"  labels_judge1.parquet: shape={labels.shape}")

# Filter to non-abstained
labels = labels[~labels["abstained"]].copy().reset_index(drop=True)
labels["T1"] = labels["supported"].isin(["PARTIAL", "NONE"]).astype(int)
labels["T4"] = (labels["correct"] == "NO").astype(int)

print(f"  non-abstained labeled rows: {len(labels)}")
print(f"  T1 (unsupported) rate: {labels['T1'].mean():.4f}")
print(f"  T4 (incorrect) rate: {labels['T4'].mean():.4f}")

# Verify alignment
assert set(labels["id"]).issubset(set(feat["id"])), "missing feature for a label"
print(f"  ✓ all labeled samples have features")

# ================================================================
section("[1] Prepare training data (hallucinated target)")

# Build aligned training matrix
X_rows = []
y_train = []
ids_train = []

for _, lab in labels.iterrows():
    rid = int(lab["id"])
    if rid not in feat["id"].values:
        continue
    feat_row = feat[feat["id"] == rid].iloc[0]
    X_rows.append({col: feat_row[col] for col in FREE_FEATS})
    y_train.append(int(lab["T1"]))  # T1 = unsupported (hallucinated)
    ids_train.append(rid)

X = pd.DataFrame(X_rows)
y = np.array(y_train)
ids = np.array(ids_train)

print(f"  Training matrix shape: {X.shape}")
print(f"  Positive (hallucinated) rate: {y.mean():.4f}")
print(f"  Features: {FREE_FEATS}")

# ================================================================
section("[2] Train FREE detector (logistic regression)")

# Create pipeline with scaler + logistic regression
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("lr", LogisticRegression(max_iter=2000, random_state=SEED))
])

# Fit on all data
pipe.fit(X, y)
print(f"  ✓ Model fitted")

# Get predictions for threshold calculation
y_proba = pipe.predict_proba(X)[:, 1]
auroc = roc_auc_score(y, y_proba)
print(f"  Training AUROC: {auroc:.4f}")
print(f"  Positive class: hallucinated (T1)")

# Compute Youden threshold (from CV, but kept fixed)
youden_val = youden(y, y_proba)
print(f"  Youden threshold (from CV data): {YOUDEN_THRESHOLD:.3f}")
print(f"  Threshold used for this model: {YOUDEN_THRESHOLD:.3f}")

# ================================================================
section("[3] Extract and save model artifacts")

# Get feature order from pipeline
scaler = pipe.named_steps["scaler"]
lr_model = pipe.named_steps["lr"]

print(f"  Scaler fitted: mean={scaler.mean_}, var={scaler.var_}")
print(f"  Logistic coefficients shape: {lr_model.coef_.shape}")
print(f"  Logistic intercept: {lr_model.intercept_}")

# Prepare artifacts for saving
artifacts = {
    "model": pipe,                    # Full pipeline (scaler + LR)
    "feature_names": FREE_FEATS,      # Feature order
    "threshold": YOUDEN_THRESHOLD,    # Decision threshold
    "seed": SEED,
    "n_samples": len(y),
    "auroc": auroc,
    "target": "hallucinated (T1)",
}

# Save
os.makedirs(os.path.dirname(DETECTOR_OUT), exist_ok=True)
dump(artifacts, DETECTOR_OUT, compress=3)
print(f"  ✓ Saved to {DETECTOR_OUT}")

# ================================================================
section("[4] Summary")

print(f"  Detector: FREE (retrieval + log-prob + overlap)")
print(f"  Model: Logistic Regression (StandardScaler + LR)")
print(f"  Training samples: {len(y)}")
print(f"  Training AUROC: {auroc:.4f}")
print(f"  Threshold: {YOUDEN_THRESHOLD:.3f}")
print(f"  Features ({len(FREE_FEATS)}): {', '.join(FREE_FEATS)}")
print(f"  Output: {DETECTOR_OUT}")

print("\n" + SEP)
print("FREE detector training complete.")
print(SEP)
