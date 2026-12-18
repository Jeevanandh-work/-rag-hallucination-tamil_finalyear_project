"""Compare human and judge Tanglish hallucination targets using the FREE detector."""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)


GEN_PATH = os.path.join("data", "processed", "tanglish_generations.jsonl")
DETECTOR_PATH = os.path.join("models", "free_detector.joblib")
SCRIPT_34_PATH = os.path.join("src", "34_score_tanglish_audit.py")
OUT_PATH = os.path.join("logs", "step9b_tanglish_human_eval.md")

FEATURE_NAMES = [
    "top1_score",
    "score_margin",
    "greedy_mean_logprob",
    "greedy_min_logprob",
    "greedy_n_tokens",
    "truncated",
    "ovl_frac",
    "ans_n_words",
]
OLD_THRESHOLD_287_ROWS = 0.611
N_BOOT = 2000
SEED = 42
MIN_CLASS_COUNT = 5


def load_scored_audit():
    spec = importlib.util.spec_from_file_location("step34", SCRIPT_34_PATH)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load {SCRIPT_34_PATH}")
    step34 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step34)
    scored = step34.validate_and_join()
    answered = scored[
        ~scored["human_abstained"] & ~scored["judge_abstained"]
    ].copy()
    if len(answered) != 38:
        raise ValueError(
            f"Expected 38 rows answered by both human and judge, found "
            f"{len(answered)}"
        )
    answered["T1_human"] = answered["human_supported"].isin(
        ("PARTIAL", "NONE")
    ).astype(int)
    answered["T1_judge"] = answered["judge_supported"].isin(
        ("PARTIAL", "NONE")
    ).astype(int)
    return answered


def read_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: "
                    f"{exc.msg}"
                ) from exc
            records.append(record)
    return records


def load_generation_features():
    rows = []
    for record in read_jsonl(GEN_PATH):
        missing = [
            field
            for field in ("id", "variant", *FEATURE_NAMES)
            if field not in record
        ]
        if missing:
            raise ValueError(
                f"Generation row missing fields: {missing}"
            )
        row = {
            "id": int(record["id"]),
            "variant": str(record["variant"]),
        }
        row.update({name: record[name] for name in FEATURE_NAMES})
        rows.append(row)
    features = pd.DataFrame(rows)
    if features.duplicated(["id", "variant"]).any():
        raise ValueError("Tanglish generations contain duplicate (id, variant)")
    for name in FEATURE_NAMES:
        features[name] = pd.to_numeric(features[name], errors="coerce")
    invalid = [
        name
        for name in FEATURE_NAMES
        if not np.isfinite(features[name].to_numpy(dtype=float)).all()
    ]
    if invalid:
        raise ValueError(f"Non-finite or missing features: {invalid}")
    return features


def stratified_bootstrap_auc_ci(y, scores, n_boot=N_BOOT, seed=SEED):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    if min(len(positive), len(negative)) < MIN_CLASS_COUNT:
        return None

    rng = np.random.default_rng(seed)
    values = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = np.concatenate([
            rng.choice(negative, size=len(negative), replace=True),
            rng.choice(positive, size=len(positive), replace=True),
        ])
        values[index] = roc_auc_score(y[sample], scores[sample])
    lower, upper = np.percentile(values, [2.5, 97.5])
    return float(lower), float(upper)


def paired_auroc_difference_ci(
    human_y,
    judge_y,
    scores,
    n_boot=N_BOOT,
    seed=SEED,
):
    human_y = np.asarray(human_y, dtype=int)
    judge_y = np.asarray(judge_y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if min(
        np.sum(human_y == 1),
        np.sum(human_y == 0),
        np.sum(judge_y == 1),
        np.sum(judge_y == 0),
    ) < MIN_CLASS_COUNT:
        return None

    rng = np.random.default_rng(seed)
    differences = []
    n = len(human_y)
    for _ in range(n_boot):
        indices = rng.integers(0, n, size=n)
        human_sample = human_y[indices]
        judge_sample = judge_y[indices]
        score_sample = scores[indices]
        if (
            len(np.unique(human_sample)) < 2
            or len(np.unique(judge_sample)) < 2
        ):
            continue
        differences.append(
            roc_auc_score(human_sample, score_sample)
            - roc_auc_score(judge_sample, score_sample)
        )
    if not differences:
        return None
    lower, upper = np.percentile(differences, [2.5, 97.5])
    return float(lower), float(upper)


def format_not_computed(y):
    y = np.asarray(y, dtype=int)
    positives = int(np.sum(y == 1))
    negatives = len(y) - positives
    if min(positives, negatives) < MIN_CLASS_COUNT:
        return "not computed"
    return None


def metric_row(name, frame, target_column, scores, threshold):
    y = frame[target_column].to_numpy(dtype=int)
    scores = np.asarray(scores, dtype=float)
    not_computed = format_not_computed(y)
    positives = int(np.sum(y == 1))
    negatives = len(y) - positives

    if not_computed:
        auroc = "not computed"
    else:
        auc = float(roc_auc_score(y, scores))
        ci = stratified_bootstrap_auc_ci(y, scores)
        auroc = f"{auc:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"

    if positives:
        auprc = f"{average_precision_score(y, scores):.4f}"
    else:
        auprc = "not computed"

    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()
    old_predictions = (scores >= OLD_THRESHOLD_287_ROWS).astype(int)
    old_tn, old_fp, old_fn, old_tp = confusion_matrix(
        y, old_predictions, labels=[0, 1]
    ).ravel()
    if positives and negatives:
        balanced = f"{balanced_accuracy_score(y, predictions):.4f}"
    else:
        balanced = "not computed"

    positive_scores = scores[y == 1]
    negative_scores = scores[y == 0]
    mean_positive = (
        f"{positive_scores.mean():.4f}"
        if len(positive_scores)
        else "not computed"
    )
    mean_negative = (
        f"{negative_scores.mean():.4f}"
        if len(negative_scores)
        else "not computed"
    )

    return {
        "target": target_column,
        "group": name,
        "n": len(y),
        "positives": positives,
        "auroc": auroc,
        "auprc": auprc,
        "balanced_accuracy": balanced,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "old_confusion_matrix": (
            f"TN={old_tn}, FP={old_fp}, FN={old_fn}, TP={old_tp}"
        ),
        "mean_positive": mean_positive,
        "mean_negative": mean_negative,
    }


def metric_table(rows):
    columns = [
        ("target", "Target"),
        ("group", "Group"),
        ("n", "n"),
        ("positives", "Positives"),
        ("auroc", "AUROC [95% CI]"),
        ("auprc", "AUPRC"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("tn", "TN (saved threshold)"),
        ("fp", "FP (saved threshold)"),
        ("fn", "FN (saved threshold)"),
        ("tp", "TP (saved threshold)"),
        ("old_confusion_matrix",
         "Old threshold (287 rows; 0.611) confusion matrix"),
        ("mean_positive", "Mean score: positive"),
        ("mean_negative", "Mean score: negative"),
    ]
    lines = [
        "| " + " | ".join(title for _, title in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values = [str(row[key]) for key, _ in columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def paired_difference_table(frame, scores):
    human = frame["T1_human"].to_numpy(dtype=int)
    judge = frame["T1_judge"].to_numpy(dtype=int)
    rows = []
    for name, subset in (
        ("all", frame),
        ("mixed", frame[frame["variant"] == "mixed"]),
        ("roman", frame[frame["variant"] == "roman"]),
    ):
        human_y = subset["T1_human"].to_numpy(dtype=int)
        judge_y = subset["T1_judge"].to_numpy(dtype=int)
        subset_scores = scores[subset.index.to_numpy()]
        if min(
            np.sum(human_y == 1),
            np.sum(human_y == 0),
            np.sum(judge_y == 1),
            np.sum(judge_y == 0),
        ) < MIN_CLASS_COUNT:
            difference = "not computed"
            ci = "not computed"
        else:
            human_auc = roc_auc_score(human_y, subset_scores)
            judge_auc = roc_auc_score(judge_y, subset_scores)
            difference_value = float(human_auc - judge_auc)
            ci_value = paired_auroc_difference_ci(
                human_y,
                judge_y,
                subset_scores,
            )
            difference = f"{difference_value:+.4f}"
            ci = (
                f"[{ci_value[0]:+.4f}, {ci_value[1]:+.4f}]"
                if ci_value is not None
                else "not computed"
            )
        rows.append({
            "group": name,
            "n": len(subset),
            "difference": difference,
            "ci": ci,
        })
    lines = [
        "| Group | n | Human - judge AUROC | 95% paired bootstrap CI |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['group']} | {row['n']} | {row['difference']} | "
            f"{row['ci']} |"
        )
    return "\n".join(lines)


def main():
    scored = load_scored_audit()
    features = load_generation_features()
    frame = scored.merge(
        features,
        on=["id", "variant"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    missing = int((frame["_merge"] != "both").sum())
    if missing:
        raise ValueError(
            f"{missing} answered audit rows have no generation features"
        )
    frame = frame.drop(columns=["_merge"])
    if len(frame) != 38:
        raise ValueError(
            f"Expected 38 merged rows, found {len(frame)}"
        )

    bundle = load(DETECTOR_PATH)
    if not isinstance(bundle, dict):
        raise ValueError("Saved detector artifact must be a dictionary")
    missing_keys = {"model", "feature_names", "threshold"} - set(bundle)
    if missing_keys:
        raise ValueError(
            f"Saved detector artifact missing keys: {sorted(missing_keys)}"
        )
    saved_features = list(bundle["feature_names"])
    if saved_features != FEATURE_NAMES:
        raise ValueError(
            f"Saved feature order differs from src/24: {saved_features}"
        )
    saved_threshold = float(bundle["threshold"])
    if not np.isfinite(saved_threshold) or not 0 <= saved_threshold <= 1:
        raise ValueError(
            f"Saved detector threshold must be between 0 and 1, got "
            f"{saved_threshold!r}"
        )

    print("Feature order:", ", ".join(FEATURE_NAMES))

    frame = frame.reset_index(drop=True)
    X = frame[FEATURE_NAMES].copy()
    for name in FEATURE_NAMES:
        X[name] = pd.to_numeric(X[name], errors="raise")
    scores = np.asarray(
        bundle["model"].predict_proba(X)[:, 1],
        dtype=float,
    )

    rows = []
    for name, subset in (
        ("all", frame),
        ("mixed", frame[frame["variant"] == "mixed"]),
        ("roman", frame[frame["variant"] == "roman"]),
    ):
        subset_scores = scores[subset.index.to_numpy()]
        rows.append(metric_row(
            name, subset, "T1_human", subset_scores, saved_threshold
        ))
        rows.append(metric_row(
            name, subset, "T1_judge", subset_scores, saved_threshold
        ))

    report = [
        "# Tanglish human-evaluation detector metrics",
        "",
        "CPU-only evaluation of the saved FREE detector.",
        "Feature order: " + ", ".join(FEATURE_NAMES) + ".",
        f"Saved detector threshold: {saved_threshold:.3f}. "
        "The table also shows the old threshold (287 rows; 0.611) "
        "confusion matrix for comparison.",
        f"Stratified AUROC bootstrap: {N_BOOT} resamples, seed {SEED}.",
        "AUROC and paired AUROC difference are not computed for a class "
        f"with fewer than {MIN_CLASS_COUNT} examples.",
        "",
        "## Targets",
        "",
        "- T1_human: human supported is PARTIAL or NONE.",
        "- T1_judge: judge supported is PARTIAL or NONE.",
        "",
        metric_table(rows),
        "",
        "## Paired AUROC difference",
        "",
        "Bootstrap uses the same row indices for human and judge targets.",
        "",
        paired_difference_table(frame, scores),
        "",
    ]
    report_text = "\n".join(report)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as file:
        file.write(report_text)
    print(report_text)
    print(f"\nSaved report: {OUT_PATH}")


if __name__ == "__main__":
    main()
