"""Evaluate a leakage-free FREE detector on Tanglish labels (CPU-only)."""
import json
import os

import numpy as np
import pandas as pd
from joblib import load
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                            brier_score_loss, confusion_matrix, roc_auc_score,
                            roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


GEN_PATH = os.path.join("data", "processed", "tanglish_generations.jsonl")
TAN_LABELS_PATH = os.path.join(
    "data", "processed", "labels_tanglish_judge1.parquet")
TAMIL_LABELS_PATH = os.path.join(
    "data", "processed", "labels_judge1.parquet")
FEATURES_PATH = os.path.join(
    "data", "processed", "detector_features.parquet")
OUT_PATH = os.path.join("logs", "step8b_tanglish_leakage_free.md")
DETECTOR_PATH = os.path.join("models", "free_detector.joblib")

FREE_FEATS = [
    "top1_score", "score_margin",
    "greedy_mean_logprob", "greedy_min_logprob", "greedy_n_tokens",
    "truncated", "ovl_frac", "ans_n_words",
]
SEED = 42
OLD_THRESHOLD_287_ROWS = 0.611
N_SPLITS = 5
N_REPEATS = 5
N_BOOT = 2000
MIN_CLASS_COUNT = 5


def make_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, random_state=SEED)),
    ])


def youden_threshold(y_true, scores):
    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        y_true, scores)
    return float(thresholds[
        int(np.argmax(true_positive_rate - false_positive_rate))])


def read_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}, "
                    f"column {exc.colno}") from exc
    return records


def validate_pair_keys(frame, label):
    missing = sorted({"id", "variant"} - set(frame.columns))
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")
    if frame.duplicated(["id", "variant"]).any():
        raise ValueError(f"{label} has duplicate (id, variant) pairs")


def load_tanglish_features():
    records = read_jsonl(GEN_PATH)
    if not records:
        raise ValueError(f"No records found in {GEN_PATH}")

    feature_rows = []
    for line_number, record in enumerate(records, start=1):
        required = ("id", "variant", *FREE_FEATS)
        missing = [field for field in required if field not in record]
        if missing:
            raise ValueError(
                f"Tanglish generation record {line_number} "
                f"missing fields: {missing}")
        row = {"id": int(record["id"]), "variant": str(record["variant"])}
        row.update({name: record[name] for name in FREE_FEATS})
        feature_rows.append(row)

    features = pd.DataFrame(feature_rows)
    validate_pair_keys(features, "Tanglish generation features")
    if set(features["variant"]) != {"mixed", "roman"}:
        raise ValueError("Tanglish generation variants must be mixed and roman")
    for name in FREE_FEATS:
        features[name] = pd.to_numeric(features[name], errors="coerce")
    if not np.isfinite(features[FREE_FEATS].to_numpy(dtype=float)).all():
        raise ValueError("Tanglish generation features contain invalid values")
    return features


def load_tamil_training(tanglish_ids):
    labels = pd.read_parquet(TAMIL_LABELS_PATH)
    features = pd.read_parquet(FEATURES_PATH)
    required_labels = {"id", "abstained", "supported"}
    missing = sorted(required_labels - set(labels.columns))
    if missing:
        raise ValueError(f"Tamil labels missing columns: {missing}")
    missing_features = sorted(
        ({"id"} | set(FREE_FEATS)) - set(features.columns))
    if missing_features:
        raise ValueError(
            f"Tamil detector features missing columns: {missing_features}")
    if labels["id"].duplicated().any() or features["id"].duplicated().any():
        raise ValueError("Tamil labels or features contain duplicate ids")

    answered = labels[~labels["abstained"]].copy()
    covered_ids = set(answered["id"].astype(int)) & tanglish_ids
    training = answered.merge(
        features[["id", *FREE_FEATS]],
        on="id", how="left", validate="one_to_one", indicator=True,
        suffixes=("_label", ""),
    )
    missing_rows = int((training["_merge"] != "both").sum())
    if missing_rows:
        raise ValueError(
            f"{missing_rows} answered Tamil labels have no detector features")
    training = training.drop(columns="_merge")
    training["target"] = training["supported"].isin(
        ("PARTIAL", "NONE")).astype(int)
    training = training[~training["id"].astype(int).isin(tanglish_ids)].copy()
    if training.empty:
        raise ValueError("No Tamil training rows remain after excluding Tanglish ids")
    if not np.isfinite(training[FREE_FEATS].to_numpy(dtype=float)).all():
        raise ValueError("Tamil training features contain invalid values")
    class_counts = training["target"].value_counts()
    if len(class_counts) != 2 or int(class_counts.min()) < N_SPLITS:
        raise ValueError(
            "Reduced training data needs at least 5 rows in each T1 class")
    return training.reset_index(drop=True), len(covered_ids)


def cross_validated_predictions(features, target):
    x = features.to_numpy(dtype=float)
    y = np.asarray(target, dtype=int)
    splitter = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    oof_labels = []
    oof_scores = []
    for train_indices, test_indices in splitter.split(x, y):
        estimator = make_pipeline()
        estimator.fit(x[train_indices], y[train_indices])
        scores = estimator.predict_proba(x[test_indices])[:, 1]
        oof_labels.append(y[test_indices])
        oof_scores.append(scores)
    return np.concatenate(oof_labels), np.concatenate(oof_scores)


def bootstrap_auc_ci(y_true, scores, seed=SEED):
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    negative_indices = np.flatnonzero(y_true == 0)
    positive_indices = np.flatnonzero(y_true == 1)
    if min(len(negative_indices), len(positive_indices)) < MIN_CLASS_COUNT:
        return None

    rng = np.random.default_rng(seed)
    aucs = np.empty(N_BOOT, dtype=float)
    for index in range(N_BOOT):
        sample_indices = np.concatenate([
            rng.choice(negative_indices, size=len(negative_indices),
                       replace=True),
            rng.choice(positive_indices, size=len(positive_indices),
                       replace=True),
        ])
        aucs[index] = roc_auc_score(
            y_true[sample_indices], scores[sample_indices])
    lower, upper = np.percentile(aucs, [2.5, 97.5])
    return float(lower), float(upper)


def evaluate_at_threshold(group, frame, scores, threshold_name, threshold):
    y_true = frame["target"].to_numpy(dtype=int)
    scores = np.asarray(scores, dtype=float)
    n = len(y_true)
    positives = int(y_true.sum())
    negatives = n - positives
    rate = float(y_true.mean()) if n else float("nan")

    if min(positives, negatives) < MIN_CLASS_COUNT:
        auc = f"not computed (<{MIN_CLASS_COUNT} examples in a class)"
    else:
        value = roc_auc_score(y_true, scores)
        ci = bootstrap_auc_ci(y_true, scores)
        auc = f"{value:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"
    if positives:
        auprc = f"{average_precision_score(y_true, scores):.4f}"
    else:
        auprc = "not computed (no positive examples)"

    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]).ravel()
    old_predictions = (scores >= OLD_THRESHOLD_287_ROWS).astype(int)
    old_tn, old_fp, old_fn, old_tp = confusion_matrix(
        y_true, old_predictions, labels=[0, 1]).ravel()
    if n and positives and negatives:
        balanced_accuracy = (
            f"{balanced_accuracy_score(y_true, predictions):.4f}")
    else:
        balanced_accuracy = "not computed (one class absent)"
    brier = f"{brier_score_loss(y_true, scores):.4f}" if n else "n/a"
    return {
        "group": group,
        "n": n,
        "positives": positives,
        "hallucination_rate": rate,
        "threshold_name": threshold_name,
        "threshold": threshold,
        "auroc_ci": auc,
        "auprc": auprc,
        "balanced_accuracy": balanced_accuracy,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "old_confusion_matrix": (
            f"TN={old_tn}, FP={old_fp}, FN={old_fn}, TP={old_tp}"),
        "brier": brier,
    }


def evaluation_table(rows):
    columns = [
        ("group", "Group"),
        ("n", "n"),
        ("positives", "Positives"),
        ("hallucination_rate", "Hallucination rate"),
        ("threshold_name", "Threshold"),
        ("threshold", "Threshold value"),
        ("auroc_ci", "AUROC [95% bootstrap CI]"),
        ("auprc", "AUPRC"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("tn", "TN"),
        ("fp", "FP"),
        ("fn", "FN"),
        ("tp", "TP"),
        ("old_confusion_matrix",
         "Old threshold (287 rows; 0.611) confusion matrix"),
        ("brier", "Brier"),
    ]
    output = [
        "| " + " | ".join(title for _, title in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values = []
        for key, _ in columns:
            value = row[key]
            if key == "hallucination_rate":
                value = f"{value:.4f}"
            elif key == "threshold":
                value = f"{value:.4f}"
            values.append(str(value))
        output.append("| " + " | ".join(values) + " |")
    return "\n".join(output)


def make_report(feature_names, tanglish_id_count, overlap_count,
                training, cv_auc, cv_balanced_accuracy, detector_threshold,
                cv_threshold, rows):
    target_rate = float(training["target"].mean())
    report = [
        "# Leakage-free FREE detector evaluation",
        "",
        "CPU-only logistic regression trained on answered Tamil rows, "
        "excluding every Tanglish generation id.",
        "",
        "## Feature order and estimator",
        "",
        f"FREE features from `src/24_train_free_detector.py`: "
        f"`{', '.join(feature_names)}`.",
        "Estimator: `Pipeline(StandardScaler, "
        "LogisticRegression(max_iter=2000, random_state=42))`.",
        "",
        "## Training set and cross-validation",
        "",
        f"- Distinct Tanglish generation ids: {tanglish_id_count}.",
        f"- Tanglish ids with an answered Tamil label: {overlap_count}.",
        f"- Reduced Tamil training rows after exclusion: {len(training)}.",
        f"- T1 positive rate in reduced training data: {target_rate:.4f}.",
        f"- CV: {N_SPLITS}-fold repeated {N_REPEATS} times, seed {SEED}.",
        f"- Primary Tanglish evaluation threshold from the saved detector: "
        f"{detector_threshold:.6f}.",
        f"- CV AUROC on pooled out-of-fold predictions: {cv_auc:.4f}.",
        f"- CV balanced accuracy at pooled OOF Youden threshold: "
        f"{cv_balanced_accuracy:.4f}.",
        f"- Threshold selected from pooled OOF predictions by Youden's J: "
        f"{cv_threshold:.6f}.",
        "- OOF rows occur once per repeat; the Youden threshold is selected "
        "on all pooled OOF predictions.",
        "",
        "## Tanglish evaluation",
        "",
        "Target T1 is `supported` in {PARTIAL, NONE}; abstentions excluded. "
        "Each score comes from the final pipeline fitted on the reduced Tamil "
        "training set. AUROC confidence intervals use stratified bootstrap "
        f"({N_BOOT} resamples, seed {SEED}); AUROC is not computed when a "
        f"class has fewer than {MIN_CLASS_COUNT} examples.",
        "",
        evaluation_table(rows),
        "",
    ]
    return "\n".join(report)


def main():
    print("FREE feature names and order:", FREE_FEATS, flush=True)
    print(
        "Estimator: StandardScaler + LogisticRegression("
        "max_iter=2000, random_state=42)",
        flush=True,
    )

    bundle = load(DETECTOR_PATH)
    if not isinstance(bundle, dict) or "threshold" not in bundle:
        raise ValueError(
            "Saved detector artifact must be a dictionary with a threshold")
    detector_threshold = float(bundle["threshold"])
    if not np.isfinite(detector_threshold) or not 0 <= detector_threshold <= 1:
        raise ValueError(
            f"Saved detector threshold must be between 0 and 1, got "
            f"{detector_threshold!r}")

    generation_features = load_tanglish_features()
    tanglish_ids = set(generation_features["id"].astype(int))
    if len(tanglish_ids) != 94:
        raise ValueError(
            f"Expected 94 distinct Tanglish ids, found {len(tanglish_ids)}")
    training, overlap_count = load_tamil_training(tanglish_ids)
    y_train = training["target"].to_numpy(dtype=int)

    cv_y, cv_scores = cross_validated_predictions(
        training[FREE_FEATS], y_train)
    cv_threshold = youden_threshold(cv_y, cv_scores)
    cv_auc = float(roc_auc_score(cv_y, cv_scores))
    cv_predictions = (cv_scores >= cv_threshold).astype(int)
    cv_balanced_accuracy = float(
        balanced_accuracy_score(cv_y, cv_predictions))

    estimator = make_pipeline()
    estimator.fit(training[FREE_FEATS], y_train)

    labels = pd.read_parquet(TAN_LABELS_PATH)
    required_labels = {
        "id", "variant", "abstained", "supported", "is_context_correct",
    }
    missing = sorted(required_labels - set(labels.columns))
    if missing:
        raise ValueError(f"Tanglish labels missing columns: {missing}")
    validate_pair_keys(labels, "Tanglish labels")
    evaluation = labels[list(required_labels)].merge(
        generation_features,
        on=["id", "variant"], how="left", validate="one_to_one",
        indicator=True,
    )
    missing_rows = int((evaluation["_merge"] != "both").sum())
    if missing_rows:
        raise ValueError(
            f"{missing_rows} Tanglish labels have no generation features")
    evaluation = evaluation.drop(columns="_merge")
    evaluation = evaluation[~evaluation["abstained"]].copy()
    evaluation["target"] = evaluation["supported"].isin(
        ("PARTIAL", "NONE")).astype(int)
    evaluation["score"] = estimator.predict_proba(
        evaluation[FREE_FEATS])[:, 1]

    groups = [
        ("mixed", evaluation[evaluation["variant"] == "mixed"]),
        ("roman", evaluation[evaluation["variant"] == "roman"]),
        (
            "mixed / context_correct=True",
            evaluation[
                (evaluation["variant"] == "mixed")
                & evaluation["is_context_correct"].eq(True)
            ],
        ),
    ]
    result_rows = []
    thresholds = (
        ("Saved detector", detector_threshold),
        ("CV Youden", cv_threshold),
    )
    for group_name, group_frame in groups:
        scores = group_frame["score"].to_numpy(dtype=float)
        for threshold_name, threshold_value in thresholds:
            result_rows.append(evaluate_at_threshold(
                group_name, group_frame, scores,
                threshold_name, threshold_value))

    report = make_report(
        FREE_FEATS, len(tanglish_ids), overlap_count, training,
        cv_auc, cv_balanced_accuracy, detector_threshold, cv_threshold,
        result_rows)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as file:
        file.write(report)

    print(f"\nAnswered Tamil labels among Tanglish ids: {overlap_count}/94")
    print(f"Reduced Tamil training rows: {len(training)}")
    print(f"CV Youden threshold: {cv_threshold:.6f}")
    print(f"Tamil CV AUROC: {cv_auc:.4f}")
    print(f"Tamil CV balanced accuracy: {cv_balanced_accuracy:.4f}")
    print(f"\nSaved report: {OUT_PATH}")
    print(report, end="")


if __name__ == "__main__":
    main()
