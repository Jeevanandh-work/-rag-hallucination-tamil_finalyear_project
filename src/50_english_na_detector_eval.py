"""Evaluate FREE detectors and overlap signals on no-abstention English."""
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
    "data", "processed_en", "english_noabstain_generations.jsonl")
EN_LABELS_PATH = os.path.join(
    "data", "processed_en", "labels_english_na_judge1.parquet")
TAMIL_LABELS_PATH = os.path.join(
    "data", "processed", "labels_judge1.parquet")
TAMIL_FEATURES_PATH = os.path.join(
    "data", "processed", "detector_features.parquet")
DETECTOR_PATH = os.path.join("models", "free_detector.joblib")
OUT_PATH = os.path.join("logs", "step16_english_control.md")

FREE_FEATURES = [
    "top1_score", "score_margin",
    "greedy_mean_logprob", "greedy_min_logprob", "greedy_n_tokens",
    "truncated", "ovl_frac", "ans_n_words",
]
OVERLAP_FEATURES = ("ovl_frac", "ovl_frac_whole", "ovl_frac_nostop")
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


def class_counts_ok(y):
    y = np.asarray(y, dtype=int)
    return min(int((y == 0).sum()), int((y == 1).sum())) >= MIN_CLASS_COUNT


def bootstrap_auc_ci(y, scores, n_boot=N_BOOT, seed=SEED):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    negative = np.flatnonzero(y == 0)
    positive = np.flatnonzero(y == 1)
    if min(len(negative), len(positive)) < MIN_CLASS_COUNT:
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


def auc_text(y, scores, seed=SEED):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if not class_counts_ok(y):
        return "not computed (<5 examples in a class)"
    auc = float(roc_auc_score(y, scores))
    ci = bootstrap_auc_ci(y, scores, seed=seed)
    return f"{auc:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"


def metric_row(name, frame, scores, threshold):
    y = frame["target"].to_numpy(dtype=int)
    scores = np.asarray(scores, dtype=float)
    if class_counts_ok(y):
        predictions = (scores >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y, predictions, labels=[0, 1]).ravel()
        matrix = f"TN={tn}, FP={fp}, FN={fn}, TP={tp}"
        old_predictions = (scores >= OLD_THRESHOLD_287_ROWS).astype(int)
        old_tn, old_fp, old_fn, old_tp = confusion_matrix(
            y, old_predictions, labels=[0, 1]).ravel()
        old_matrix = (
            f"TN={old_tn}, FP={old_fp}, FN={old_fn}, TP={old_tp}")
        balanced = f"{balanced_accuracy_score(y, predictions):.4f}"
        auprc = f"{average_precision_score(y, scores):.4f}"
        brier = f"{brier_score_loss(y, scores):.4f}"
    else:
        matrix = old_matrix = balanced = auprc = brier = (
            "not computed (<5 examples in a class)")
    return {
        "group": name,
        "n": len(y),
        "positives": int(y.sum()),
        "auroc_ci": auc_text(y, scores),
        "auprc": auprc,
        "balanced_accuracy": balanced,
        "confusion_matrix": matrix,
        "old_confusion_matrix": old_matrix,
        "brier": brier,
    }


def metrics_table(rows):
    columns = [
        ("group", "Group"), ("n", "n"), ("positives", "Positives"),
        ("auroc_ci", "AUROC [95% bootstrap CI]"), ("auprc", "AUPRC"),
        ("balanced_accuracy", "Balanced accuracy at saved threshold"),
        ("confusion_matrix", "Confusion matrix at saved threshold"),
        ("old_confusion_matrix",
         "Old threshold (287 rows; 0.611) confusion matrix"),
        ("brier", "Brier"),
    ]
    lines = [
        "| " + " | ".join(title for _, title in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(row[key]) for key, _ in columns) + " |"
        for row in rows)
    return "\n".join(lines)


def load_english_data():
    records = read_jsonl(EN_GEN_PATH)
    rows = []
    for line_number, record in enumerate(records, start=1):
        nested = record.get("features")
        if not isinstance(nested, dict):
            raise ValueError(
                f"English generation record {line_number} has no features object")
        required_features = ("id", *FREE_FEATURES, *OVERLAP_FEATURES)
        missing = [name for name in required_features
                   if name not in record and name not in nested]
        if missing:
            raise ValueError(
                f"English generation record {line_number} missing fields: "
                f"{missing}")
        row = {"id": int(record["id"])}
        row.update({name: nested[name] for name in (*FREE_FEATURES,
                                                    *OVERLAP_FEATURES)})
        rows.append(row)
    features = pd.DataFrame(rows)
    unique_id_frame(features, "English generation features")
    for name in (*FREE_FEATURES, *OVERLAP_FEATURES):
        features[name] = pd.to_numeric(features[name], errors="coerce")
    if not np.isfinite(
            features[[*FREE_FEATURES, *OVERLAP_FEATURES]].to_numpy(
                dtype=float)).all():
        raise ValueError("English generation features contain invalid values")

    labels = pd.read_parquet(EN_LABELS_PATH)
    print("labels_english_na_judge1.parquet columns:",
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
        return None, None
    splitter = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    score_sums = np.zeros(len(y), dtype=float)
    prediction_counts = np.zeros(len(y), dtype=int)
    for train_indices, test_indices in splitter.split(x, y):
        estimator = make_pipeline()
        estimator.fit(x[train_indices], y[train_indices])
        score_sums[test_indices] += estimator.predict_proba(
            x[test_indices])[:, 1]
        prediction_counts[test_indices] += 1
    if not np.all(prediction_counts == N_REPEATS):
        raise RuntimeError("Repeated CV did not produce one OOF score per repeat")
    return y, score_sums / prediction_counts


def paired_overlap_bootstrap(y, signals):
    y = np.asarray(y, dtype=int)
    scores = {
        name: -np.asarray(values, dtype=float)
        for name, values in signals.items()
    }
    if not class_counts_ok(y):
        return None, None
    aucs = {name: float(roc_auc_score(y, value))
            for name, value in scores.items()}
    negative = np.flatnonzero(y == 0)
    positive = np.flatnonzero(y == 1)
    rng = np.random.default_rng(SEED)
    pairs = (("ovl_frac", "ovl_frac_whole"),
             ("ovl_frac", "ovl_frac_nostop"),
             ("ovl_frac_whole", "ovl_frac_nostop"))
    differences = {pair: np.empty(N_BOOT, dtype=float) for pair in pairs}
    for index in range(N_BOOT):
        sample = np.concatenate([
            rng.choice(negative, size=len(negative), replace=True),
            rng.choice(positive, size=len(positive), replace=True),
        ])
        for first, second in pairs:
            differences[(first, second)][index] = (
                roc_auc_score(y[sample], scores[first][sample])
                - roc_auc_score(y[sample], scores[second][sample]))
    intervals = {}
    for pair, values in differences.items():
        lower, upper = np.percentile(values, [2.5, 97.5])
        intervals[pair] = (float(lower), float(upper))
    return aucs, intervals


def overlap_table(y, signals):
    aucs, intervals = paired_overlap_bootstrap(y, signals)
    if aucs is None:
        unavailable = "not computed (<5 examples in a class)"
        return unavailable, unavailable
    rows = [
        ("ovl_frac (prefix_4)", "ovl_frac"),
        ("ovl_frac_whole", "ovl_frac_whole"),
        ("ovl_frac_nostop", "ovl_frac_nostop"),
    ]
    auc_lines = [
        "| Signal | AUROC [95% bootstrap CI] |",
        "| --- | --- |",
    ]
    for label, key in rows:
        auc_lines.append(
            f"| {label} | {auc_text(y, -np.asarray(signals[key]))} |")
    diff_lines = [
        "| Paired difference (first minus second) | Difference [95% CI] |",
        "| --- | --- |",
    ]
    for first, second in (
            ("ovl_frac", "ovl_frac_whole"),
            ("ovl_frac", "ovl_frac_nostop"),
            ("ovl_frac_whole", "ovl_frac_nostop")):
        lower, upper = intervals[(first, second)]
        difference = aucs[first] - aucs[second]
        diff_lines.append(
            f"| {first} - {second} | "
            f"{difference:.4f} [{lower:.4f}, {upper:.4f}] |")
    return "\n".join(auc_lines), "\n".join(diff_lines)


def descriptive_table(tamil, english):
    rows = []
    for name, frame in (("Tamil", tamil), ("English", english)):
        answered = frame[~frame["abstained"]]
        rows.append({
            "language": name,
            "n": len(frame),
            "hallucination_rate": (
                f"{answered['target'].mean():.4f}" if len(answered)
                else "not computed"),
            "abstention_rate": (
                f"{frame['abstained'].mean():.4f}" if len(frame)
                else "not computed"),
            "passage_yes_share": (
                f"{(answered['passage_answers_question'] == 'YES').mean():.4f}"
                if len(answered) else "not computed"),
            "mean_top1_score": (
                f"{frame['top1_score'].mean():.4f}" if len(frame)
                else "not computed"),
        })
    columns = [
        ("language", "Language"), ("n", "Labeled n"),
        ("hallucination_rate", "Hallucination rate (answered)"),
        ("abstention_rate", "Abstention rate"),
        ("passage_yes_share", "Passage YES share (answered)"),
        ("mean_top1_score", "Mean top1_score"),
    ]
    lines = [
        "| " + " | ".join(title for _, title in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(row[key]) for key, _ in columns) + " |"
        for row in rows)
    return "\n".join(lines)


def main():
    english, _ = load_english_data()
    tamil_all, tamil_answered = load_tamil_data()
    english_answered = english[~english["abstained"]].copy().reset_index(
        drop=True)
    if english_answered.empty:
        raise ValueError("No answered English label rows remain")
    required_numeric = [*FREE_FEATURES, *OVERLAP_FEATURES]
    if english_answered[required_numeric].isna().any().any():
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

    tamil_model_scores = tamil_pipeline.predict_proba(
        english_answered.loc[:, FREE_FEATURES])[:, 1]
    english_answered = english_answered.copy()
    english_answered["tamil_detector_score"] = tamil_model_scores
    detector_rows = [metric_row(
        "English overall", english_answered, tamil_model_scores, threshold)]
    for context_value in (True, False):
        group = english_answered[
            english_answered["is_context_correct"] == context_value]
        detector_rows.append(metric_row(
            f"English / is_context_correct={context_value}",
            group, group["tamil_detector_score"].to_numpy(), threshold))

    english_target = english_answered["target"].to_numpy(dtype=int)
    cv_y, cv_scores = cross_validated_predictions(
        english_answered.loc[:, FREE_FEATURES], english_target)
    if cv_y is None:
        cv_auc = "not computed (<5 examples in a class)"
        cv_balanced = "not computed (<5 examples in a class)"
        cv_threshold = "not computed (<5 examples in a class)"
    else:
        cv_auc = auc_text(cv_y, cv_scores)
        cv_threshold_value = youden_threshold(cv_y, cv_scores)
        cv_threshold = f"{cv_threshold_value:.4f}"
        cv_predictions = (cv_scores >= cv_threshold_value).astype(int)
        cv_balanced = f"{balanced_accuracy_score(cv_y, cv_predictions):.4f}"

    english_pipeline = make_pipeline()
    english_pipeline.fit(
        english_answered.loc[:, FREE_FEATURES], english_target)
    tamil_scores = english_pipeline.predict_proba(
        tamil_answered.loc[:, FREE_FEATURES])[:, 1]
    tamil_transfer_auc = auc_text(
        tamil_answered["target"].to_numpy(dtype=int), tamil_scores)

    overlap_signals = {
        name: english_answered[name].to_numpy(dtype=float)
        for name in OVERLAP_FEATURES
    }
    overlap_aucs, overlap_differences = overlap_table(
        english_target, overlap_signals)
    descriptive = descriptive_table(tamil_all, english)
    report = "\n".join([
        "# Step 16 - English no-abstention control",
        "",
        "The English analyses use answered judge-labeled rows. Stratified "
        f"bootstrap intervals use {N_BOOT} resamples with seed {SEED}; "
        f"metrics requiring both classes are not computed when either has "
        f"fewer than {MIN_CLASS_COUNT} examples.",
        "",
        "## Tamil-trained FREE detector on English",
        "",
        f"Saved detector threshold: {threshold:.3f}. Brier score is computed "
        "from detector probabilities; balanced accuracy and confusion matrix "
        "use the saved threshold. The table also includes the old threshold "
        "(287 rows; 0.611) confusion matrix.",
        "",
        metrics_table(detector_rows),
        "",
        "## English-trained FREE detector",
        "",
        f"Estimator: StandardScaler + LogisticRegression(max_iter=2000, "
        f"random_state={SEED}); {N_SPLITS}-fold x {N_REPEATS}-repeat "
        "stratified CV over the eight FREE features from src/24. Repeated "
        "out-of-fold scores are averaged per example before computing "
        "metrics.",
        f"- Pooled out-of-fold AUROC [95% stratified bootstrap CI]: {cv_auc}.",
        f"- Pooled Youden threshold: {cv_threshold}.",
        f"- Balanced accuracy at pooled Youden threshold: {cv_balanced}.",
        f"- English-trained model on {len(tamil_answered)} answered Tamil "
        f"rows; AUROC [95% stratified bootstrap CI]: {tamil_transfer_auc}.",
        "",
        "## English overlap-only signals",
        "",
        "AUROC uses negative overlap fraction as the hallucination score. "
        "Paired bootstrap differences are first minus second.",
        "",
        overlap_aucs,
        "",
        overlap_differences,
        "",
        "## Descriptive Tamil vs English comparison",
        "",
        "Hallucination rate and passage-YES share use answered labeled rows; "
        "abstention rate and mean top1_score use all labeled rows.",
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
