"""Evaluate Tamil and English FREE detectors across language groups."""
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

EN_GEN_PATH = os.path.join(
    "data", "processed_en", "english_generations.jsonl")
EN_LABELS_PATH = os.path.join(
    "data", "processed_en", "labels_english_judge1.parquet")
TAMIL_LABELS_PATH = os.path.join(
    "data", "processed", "labels_judge1.parquet")
TAMIL_FEATURES_PATH = os.path.join(
    "data", "processed", "detector_features.parquet")
DETECTOR_PATH = os.path.join("models", "free_detector.joblib")
OUT_PATH = os.path.join("logs", "step13_english_detector.md")

FREE_FEATURES = [
    "top1_score", "score_margin",
    "greedy_mean_logprob", "greedy_min_logprob", "greedy_n_tokens",
    "truncated", "ovl_frac", "ans_n_words",
]
ENGLISH_FEATURES = [*FREE_FEATURES, "ovl_frac_whole"]
SEED = 42
N_BOOT = 2000
MIN_CLASS_COUNT = 5
OLD_THRESHOLD_287_ROWS = 0.611
N_SPLITS = 5
N_REPEATS = 5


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
    if not records:
        raise ValueError(f"No records found in {path}")
    print(f"{os.path.basename(path)} columns:",
          sorted(records[0].keys()), flush=True)
    return records


def unique_id_frame(frame, label):
    missing = sorted({"id"} - set(frame.columns))
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")
    if frame["id"].duplicated().any():
        raise ValueError(f"{label} has duplicate ids")


def bootstrap_auc_ci(y, scores, n_boot=N_BOOT, seed=SEED):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    if min(len(positive), len(negative)) < MIN_CLASS_COUNT:
        return None
    rng = np.random.default_rng(seed)
    aucs = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = np.concatenate([
            rng.choice(negative, size=len(negative), replace=True),
            rng.choice(positive, size=len(positive), replace=True),
        ])
        aucs[index] = roc_auc_score(y[sample], scores[sample])
    lower, upper = np.percentile(aucs, [2.5, 97.5])
    return float(lower), float(upper)


def auc_text(y, scores):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if min(int((y == 0).sum()), int((y == 1).sum())) < MIN_CLASS_COUNT:
        return "not computed (<5 examples in a class)"
    auc = float(roc_auc_score(y, scores))
    ci = bootstrap_auc_ci(y, scores)
    return f"{auc:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"


def metric_row(name, frame, scores, threshold):
    y = frame["target"].to_numpy(dtype=int)
    scores = np.asarray(scores, dtype=float)
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]).ravel()
    old_predictions = (scores >= OLD_THRESHOLD_287_ROWS).astype(int)
    old_tn, old_fp, old_fn, old_tp = confusion_matrix(
        y, old_predictions, labels=[0, 1]).ravel()
    positives = int(y.sum())
    balanced = (
        f"{balanced_accuracy_score(y, predictions):.4f}"
        if positives and positives < len(y)
        else "not computed (one class absent)")
    auprc = (
        f"{average_precision_score(y, scores):.4f}"
        if positives else "not computed (no positive examples)")
    return {
        "group": name,
        "n": len(y),
        "positives": positives,
        "auroc_ci": auc_text(y, scores),
        "auprc": auprc,
        "balanced_accuracy": balanced,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "old_confusion_matrix": (
            f"TN={old_tn}, FP={old_fp}, FN={old_fn}, TP={old_tp}"),
        "brier": (f"{brier_score_loss(y, scores):.4f}"
                  if len(y) else "not computed (no rows)"),
    }


def metrics_table(rows):
    columns = [
        ("group", "Group"),
        ("n", "n"),
        ("positives", "Positives"),
        ("auroc_ci", "AUROC [95% bootstrap CI]"),
        ("auprc", "AUPRC"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("tn", "TN (saved threshold)"),
        ("fp", "FP (saved threshold)"),
        ("fn", "FN (saved threshold)"),
        ("tp", "TP (saved threshold)"),
        ("old_confusion_matrix",
         "Old threshold (287 rows; 0.611) confusion matrix"),
        ("brier", "Brier"),
    ]
    lines = [
        "| " + " | ".join(title for _, title in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append(
            "| " + " | ".join(str(row[key]) for key, _ in columns) + " |")
    return "\n".join(lines)


def load_english_data():
    records = read_jsonl(EN_GEN_PATH)
    rows = []
    for line_number, record in enumerate(records, start=1):
        nested = record.get("features")
        if not isinstance(nested, dict):
            raise ValueError(
                f"English generation record {line_number} has no features object")
        missing = [name for name in ("id", *ENGLISH_FEATURES)
                   if name not in record and name not in nested]
        if missing:
            raise ValueError(
                f"English generation record {line_number} missing fields: "
                f"{missing}")
        row = {"id": int(record["id"])}
        row.update({name: nested[name] for name in ENGLISH_FEATURES})
        rows.append(row)
    features = pd.DataFrame(rows)
    unique_id_frame(features, "English generation features")
    for name in ENGLISH_FEATURES:
        features[name] = pd.to_numeric(features[name], errors="coerce")
    if not np.isfinite(features[ENGLISH_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("English generation features contain invalid values")

    labels = pd.read_parquet(EN_LABELS_PATH)
    print("labels_english_judge1.parquet columns:",
          list(labels.columns), flush=True)
    required = {
        "id", "abstained", "supported", "is_context_correct",
        "passage_answers_question",
    }
    missing = sorted(required - set(labels.columns))
    if missing:
        raise ValueError(f"English labels missing columns: {missing}")
    unique_id_frame(labels, "English labels")
    if labels[list(required)].isna().any().any():
        raise ValueError("English labels contain missing required values")
    merged = labels.merge(
        features, on="id", how="left", validate="one_to_one",
        indicator=True, suffixes=("_label", ""))
    missing_rows = int((merged["_merge"] != "both").sum())
    if missing_rows:
        raise ValueError(
            f"{missing_rows} English labels have no generation features")
    merged = merged.drop(columns="_merge")
    merged["target"] = merged["supported"].isin(
        ("PARTIAL", "NONE")).astype(int)
    return merged, features


def load_tamil_data():
    labels = pd.read_parquet(TAMIL_LABELS_PATH)
    print("labels_judge1.parquet columns:", list(labels.columns), flush=True)
    features = pd.read_parquet(TAMIL_FEATURES_PATH)
    print("detector_features.parquet columns:",
          list(features.columns), flush=True)
    required_labels = {
        "id", "abstained", "supported", "passage_answers_question",
    }
    missing = sorted(required_labels - set(labels.columns))
    if missing:
        raise ValueError(f"Tamil labels missing columns: {missing}")
    missing_features = sorted(
        ({"id"} | set(FREE_FEATURES)) - set(features.columns))
    if missing_features:
        raise ValueError(
            f"Tamil detector features missing columns: {missing_features}")
    unique_id_frame(labels, "Tamil labels")
    unique_id_frame(features, "Tamil detector features")
    if labels[list(required_labels)].isna().any().any():
        raise ValueError("Tamil labels contain missing required values")
    answered_labels = labels.loc[~labels["abstained"]].copy(
        ).reset_index(drop=True)
    answered_merged = answered_labels.merge(
        features[["id", *FREE_FEATURES]],
        on="id", how="left", validate="one_to_one",
        indicator=True, suffixes=("_label", ""))
    missing_rows = int((answered_merged["_merge"] != "both").sum())
    rows_with_features = int((answered_merged["_merge"] == "both").sum())
    if missing_rows:
        raise ValueError(
            f"{missing_rows} answered Tamil labels have no detector features")
    merged = labels.merge(
        features[["id", *FREE_FEATURES]],
        on="id", how="left", validate="one_to_one", suffixes=("_label", ""))
    merged["target"] = merged["supported"].isin(
        ("PARTIAL", "NONE")).astype(int)
    for name in FREE_FEATURES:
        merged[name] = pd.to_numeric(merged[name], errors="coerce")
    answered = merged[~merged["abstained"]].copy().reset_index(drop=True)
    if not np.isfinite(answered[FREE_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Tamil detector features contain invalid values")
    print(f"Answered Tamil rows: {len(answered)}", flush=True)
    print(f"Tamil rows with features: {rows_with_features}", flush=True)
    return merged, answered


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


def cross_validated_predictions(features, target):
    x = features.to_numpy(dtype=float)
    y = np.asarray(target, dtype=int)
    counts = np.bincount(y, minlength=2)
    if int(counts.min()) < N_SPLITS:
        raise ValueError("English CV requires at least five rows per class")
    splitter = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    true_values = []
    scores = []
    predictions = []
    for train_indices, test_indices in splitter.split(x, y):
        estimator = make_pipeline()
        estimator.fit(x[train_indices], y[train_indices])
        train_scores = estimator.predict_proba(x[train_indices])[:, 1]
        threshold = youden_threshold(y[train_indices], train_scores)
        test_scores = estimator.predict_proba(x[test_indices])[:, 1]
        true_values.append(y[test_indices])
        scores.append(test_scores)
        predictions.append((test_scores >= threshold).astype(int))
    return (np.concatenate(true_values), np.concatenate(scores),
            np.concatenate(predictions))


def paired_overlap_bootstrap(y, prefix_scores, whole_scores):
    y = np.asarray(y, dtype=int)
    prefix_scores = np.asarray(prefix_scores, dtype=float)
    whole_scores = np.asarray(whole_scores, dtype=float)
    positives = np.flatnonzero(y == 1)
    negatives = np.flatnonzero(y == 0)
    if min(len(positives), len(negatives)) < MIN_CLASS_COUNT:
        return None, None
    prefix_auc = float(roc_auc_score(y, prefix_scores))
    whole_auc = float(roc_auc_score(y, whole_scores))
    rng = np.random.default_rng(SEED)
    differences = np.empty(N_BOOT, dtype=float)
    for index in range(N_BOOT):
        sample = np.concatenate([
            rng.choice(negatives, size=len(negatives), replace=True),
            rng.choice(positives, size=len(positives), replace=True),
        ])
        differences[index] = (
            roc_auc_score(y[sample], prefix_scores[sample])
            - roc_auc_score(y[sample], whole_scores[sample]))
    lower, upper = np.percentile(differences, [2.5, 97.5])
    return (prefix_auc, whole_auc), (float(lower), float(upper))


def descriptive_table(tamil, english):
    rows = []
    for name, frame in (("Tamil", tamil), ("English", english)):
        answered = frame[~frame["abstained"]]
        rows.append({
            "language": name,
            "n": len(frame),
            "hallucination_rate_answered": (
                f"{answered['target'].mean():.4f}" if len(answered) else "n/a"),
            "abstention_rate": f"{frame['abstained'].mean():.4f}",
            "passage_yes_share_answered": (
                f"{(answered['passage_answers_question'] == 'YES').mean():.4f}"
                if len(answered) else "n/a"),
            "mean_top1_score": f"{frame['top1_score'].mean():.4f}",
        })
    columns = [
        ("language", "Language"), ("n", "Labeled n"),
        ("hallucination_rate_answered", "Hallucination rate (answered)"),
        ("abstention_rate", "Abstention rate"),
        ("passage_yes_share_answered", "Passage YES share (answered)"),
        ("mean_top1_score", "Mean top1_score"),
    ]
    lines = [
        "| " + " | ".join(title for _, title in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(row[key] for key, _ in columns) + " |"
        for row in rows)
    return "\n".join(lines)


def main():
    english, _ = load_english_data()
    tamil_all, tamil_answered = load_tamil_data()
    english_answered = english[~english["abstained"]].copy().reset_index(
        drop=True)
    if english_answered.empty:
        raise ValueError("No answered English label rows remain")
    if english_answered[ENGLISH_FEATURES].isna().any().any():
        raise ValueError("Answered English rows contain missing features")

    bundle = load(DETECTOR_PATH)
    if not isinstance(bundle, dict):
        raise ValueError("Saved detector artifact must be a dictionary")
    required_bundle_keys = {"model", "feature_names", "threshold"}
    missing = sorted(required_bundle_keys - set(bundle))
    if missing:
        raise ValueError(f"Saved detector artifact missing keys: {missing}")
    tamil_pipeline = bundle["model"]
    if not isinstance(tamil_pipeline, Pipeline) or not hasattr(
            tamil_pipeline, "predict_proba"):
        raise TypeError("Saved Tamil detector must be a predict_proba Pipeline")
    if list(bundle["feature_names"]) != FREE_FEATURES:
        raise ValueError("Saved Tamil detector feature order is unexpected")
    threshold = float(bundle["threshold"])
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(
            f"Saved detector threshold must be between 0 and 1, got "
            f"{threshold!r}")

    english_scores = tamil_pipeline.predict_proba(
        english_answered.loc[:, FREE_FEATURES])[:, 1]
    english_answered["tamil_detector_score"] = english_scores
    tamil_rows = []
    for context_value in (True, False):
        group = english_answered[
            english_answered["is_context_correct"] == context_value]
        tamil_rows.append(metric_row(
            f"English / is_context_correct={context_value}",
            group, group["tamil_detector_score"].to_numpy(), threshold))
    tamil_rows.insert(0, metric_row(
        "English overall", english_answered, english_scores, threshold))

    cv_y, cv_scores, cv_predictions = cross_validated_predictions(
        english_answered.loc[:, FREE_FEATURES],
        english_answered["target"].to_numpy(dtype=int))
    cv_auroc = (
        f"{roc_auc_score(cv_y, cv_scores):.4f}"
        if len(np.unique(cv_y)) == 2 else "not computed (one class absent)")
    cv_balanced = (
        f"{balanced_accuracy_score(cv_y, cv_predictions):.4f}"
        if len(np.unique(cv_y)) == 2 else "not computed (one class absent)")

    english_pipeline = make_pipeline()
    english_pipeline.fit(
        english_answered.loc[:, FREE_FEATURES],
        english_answered["target"].to_numpy(dtype=int))
    tamil_scores = english_pipeline.predict_proba(
        tamil_answered.loc[:, FREE_FEATURES])[:, 1]
    tamil_transfer_auc = auc_text(
        tamil_answered["target"].to_numpy(dtype=int), tamil_scores)

    overlap_values, overlap_ci = paired_overlap_bootstrap(
        english_answered["target"].to_numpy(dtype=int),
        -english_answered["ovl_frac"].to_numpy(dtype=float),
        -english_answered["ovl_frac_whole"].to_numpy(dtype=float))
    if overlap_values is None:
        overlap_text = "not computed (<5 examples in a class)"
        difference_text = "not computed (<5 examples in a class)"
    else:
        prefix_auc, whole_auc = overlap_values
        difference = prefix_auc - whole_auc
        overlap_text = (
            f"prefix_4={prefix_auc:.4f}; whole-word={whole_auc:.4f}")
        difference_text = (
            f"{difference:.4f} [{overlap_ci[0]:.4f}, {overlap_ci[1]:.4f}]")

    descriptive = descriptive_table(tamil_all, english)
    report = "\n".join([
        "# Step 13 - English detector evaluation",
        "",
        "CPU-only evaluation; the saved Tamil FREE pipeline is the only "
        "loaded model.",
        "",
        "## Tamil-trained FREE detector on English",
        "",
        f"Saved detector threshold: {threshold:.3f}; the table also "
        "includes the old threshold (287 rows; 0.611) confusion matrix. "
        f"AUROC confidence intervals use "
        f"stratified bootstrap ({N_BOOT} resamples, seed {SEED}); AUROC is "
        f"not computed when either class has fewer than {MIN_CLASS_COUNT} "
        "examples. Metrics use answered English labels only.",
        "",
        metrics_table(tamil_rows),
        "",
        "## English-trained FREE detector",
        "",
        f"Estimator: StandardScaler + LogisticRegression(max_iter=2000, "
        f"random_state={SEED}); {N_SPLITS}-fold x {N_REPEATS}-repeat "
        "stratified CV. Each fold's Youden threshold is selected from that "
        "fold's training predictions.",
        f"- Repeated-CV AUROC: {cv_auroc}.",
        f"- Repeated-CV balanced accuracy at fold-specific Youden "
        f"thresholds: {cv_balanced}.",
        f"- English-trained model on the {len(tamil_answered)} answered "
        f"Tamil rows: AUROC [95% stratified bootstrap CI] = "
        f"{tamil_transfer_auc}.",
        "",
        "## English overlap-only signals",
        "",
        "AUROC uses the negative overlap fraction as the hallucination "
        "score. Difference is prefix_4 minus whole-word; intervals use a "
        f"paired stratified bootstrap ({N_BOOT} resamples, seed {SEED}).",
        f"- AUROC: {overlap_text}.",
        f"- Paired AUROC difference [95% CI]: {difference_text}.",
        "",
        "## Descriptive language comparison",
        "",
        "Hallucination and passage-YES shares use answered rows; abstention "
        "rate uses all labeled rows. Mean top1_score uses all labeled rows.",
        "",
        descriptive,
        "",
    ])
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as file:
        file.write(report)
    print(report, end="", flush=True)
    print(f"Saved report: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
