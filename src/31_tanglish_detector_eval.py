"""Evaluate the saved FREE detector on Tanglish labels (CPU-only)."""
import json
import os
import re

import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, roc_auc_score)
from sklearn.pipeline import Pipeline


GEN_PATH = os.path.join("data", "processed", "tanglish_generations.jsonl")
LABELS_PATH = os.path.join(
    "data", "processed", "labels_tanglish_judge1.parquet")
STEP4_GEN_PATH = os.path.join(
    "data", "processed", "step4_generations.jsonl")
DETECTOR_PATH = os.path.join("models", "free_detector.joblib")
REFERENCE_PATH = os.path.join("logs", "step6_detector_results.md")
OUT_PATH = os.path.join("logs", "step8_tanglish_detector.md")

EXPECTED_FEATURES = [
    "top1_score", "score_margin",
    "greedy_mean_logprob", "greedy_min_logprob", "greedy_n_tokens",
    "truncated", "ovl_frac", "ans_n_words",
]
OLD_THRESHOLD_287_ROWS = 0.611
N_BOOT = 2000
SEED = 42
MIN_CLASS_COUNT = 5
TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
ASCII_LATIN_DIGIT_RE = re.compile(r"[A-Za-z0-9]")
HTTP_START_RE = re.compile(r"^\s*http", re.I)
FREE_REFERENCE_RE = re.compile(
    r"^\|\s*T1\s*\|\s*FREE \(ret\+lp\+ovl\)\s*\|\s*8\s*\|\s*"
    r"([0-9.]+)\s*\[[^]]+\]\s*\|\s*([0-9.]+)\s*\|",
    re.M,
)
FULL_REFERENCE_RE = re.compile(
    r"^\|\s*T1\s*\|\s*full \(all\)\s*\|\s*12\s*\|\s*"
    r"([0-9.]+)\s*\[[^]]+\]\s*\|\s*([0-9.]+)\s*\|",
    re.M,
)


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


def unique_pair_frame(frame, label):
    required = {"id", "variant"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")
    if frame.duplicated(["id", "variant"]).any():
        raise ValueError(f"{label} has duplicate (id, variant) pairs")


def load_generation_features(feature_names):
    records = read_jsonl(GEN_PATH)
    if not records:
        raise ValueError(f"No generation records found in {GEN_PATH}")

    rows = []
    for line_number, record in enumerate(records, start=1):
        missing = [field for field in ("id", "variant", *feature_names)
                   if field not in record]
        if missing:
            raise ValueError(
                f"Generation record {line_number} missing fields: {missing}")
        row = {
            "id": int(record["id"]),
            "variant": str(record["variant"]),
        }
        row.update({name: record[name] for name in feature_names})
        rows.append(row)

    features = pd.DataFrame(rows)
    unique_pair_frame(features, "Tanglish generation features")
    for name in feature_names:
        features[name] = pd.to_numeric(features[name], errors="coerce")
    invalid = [name for name in feature_names
               if not np.isfinite(features[name].to_numpy(dtype=float)).all()]
    if invalid:
        raise ValueError(f"Non-finite or missing feature values: {invalid}")
    return features


def load_tanglish_labels():
    labels = pd.read_parquet(LABELS_PATH)
    required = {
        "id", "variant", "abstained", "supported", "is_context_correct",
    }
    missing = sorted(required - set(labels.columns))
    if missing:
        raise ValueError(f"Tanglish labels missing columns: {missing}")
    unique_pair_frame(labels, "Tanglish labels")
    if labels[list(required)].isna().any().any():
        raise ValueError("Tanglish labels contain missing required values")
    if not labels["abstained"].map(
            lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError("Tanglish abstained values must be boolean")
    return labels


def join_labels_and_features(labels, features, feature_names):
    merged = labels.merge(
        features, on=["id", "variant"], how="left", validate="one_to_one",
        indicator=True, suffixes=("_label", ""),
    )
    missing = int((merged["_merge"] != "both").sum())
    if missing:
        raise ValueError(
            f"{missing} Tanglish label rows have no generation features")
    merged = merged.drop(columns=["_merge"])
    merged = merged[~merged["abstained"]].copy()
    merged["target"] = merged["supported"].isin(
        ("PARTIAL", "NONE")).astype(int)
    if merged.empty:
        raise ValueError("No answered Tanglish labels remain")
    if merged[feature_names].isna().any().any():
        raise ValueError("Answered Tanglish rows contain missing features")
    return merged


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


def metric_row(name, frame, scores, threshold):
    y = frame["target"].to_numpy(dtype=int)
    scores = np.asarray(scores, dtype=float)
    positives = int(y.sum())
    negatives = len(y) - positives
    rate = float(y.mean()) if len(y) else float("nan")

    if min(positives, negatives) < MIN_CLASS_COUNT:
        auc_text = f"not computed (<{MIN_CLASS_COUNT} examples in a class)"
    else:
        auc = float(roc_auc_score(y, scores))
        ci = bootstrap_auc_ci(y, scores)
        auc_text = f"{auc:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"

    if positives:
        auprc_text = f"{average_precision_score(y, scores):.4f}"
    else:
        auprc_text = "not computed (no positive examples)"

    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]).ravel()
    old_predictions = (scores >= OLD_THRESHOLD_287_ROWS).astype(int)
    old_tn, old_fp, old_fn, old_tp = confusion_matrix(
        y, old_predictions, labels=[0, 1]).ravel()
    if positives and negatives:
        balanced_text = f"{balanced_accuracy_score(y, predictions):.4f}"
    else:
        balanced_text = "not computed (one class absent)"

    positive_scores = scores[y == 1]
    negative_scores = scores[y == 0]
    mean_positive = (f"{positive_scores.mean():.4f}"
                     if len(positive_scores) else "n/a")
    mean_negative = (f"{negative_scores.mean():.4f}"
                     if len(negative_scores) else "n/a")

    return {
        "group": name,
        "n": len(y),
        "hallucination_rate": rate,
        "auroc_ci": auc_text,
        "auprc": auprc_text,
        "balanced_accuracy": balanced_text,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "old_confusion_matrix": (
            f"TN={old_tn}, FP={old_fp}, FN={old_fn}, TP={old_tp}"),
        "mean_hallucinated_score": mean_positive,
        "mean_grounded_score": mean_negative,
        "brier": (f"{brier_score_loss(y, scores):.4f}"
                  if len(y) else "not computed (no rows)"),
    }


def metrics_table(rows):
    columns = [
        ("group", "Group"),
        ("n", "n"),
        ("hallucination_rate", "Hallucination rate"),
        ("auroc_ci", "AUROC [95% bootstrap CI]"),
        ("auprc", "AUPRC"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("tn", "TN (saved threshold)"),
        ("fp", "FP (saved threshold)"),
        ("fn", "FN (saved threshold)"),
        ("tp", "TP (saved threshold)"),
        ("old_confusion_matrix",
         "Old threshold (287 rows; 0.611) confusion matrix"),
        ("mean_hallucinated_score", "Mean score: hallucinated"),
        ("mean_grounded_score", "Mean score: grounded"),
        ("brier", "Brier"),
    ]
    lines = [
        "| " + " | ".join(title for _, title in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values = []
        for key, _ in columns:
            value = row[key]
            if key == "hallucination_rate":
                value = f"{value:.4f}"
            values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def passage_profile(passage):
    text = str(passage)
    tamil_count = len(TAMIL_RE.findall(text))
    alphanumeric_count = sum(character.isalnum() for character in text)
    latin_digit_count = len(ASCII_LATIN_DIGIT_RE.findall(text))
    latin_or_url = bool(HTTP_START_RE.match(text)) or (
        alphanumeric_count > 0
        and latin_digit_count / alphanumeric_count >= 0.5
    )
    return tamil_count < 20, latin_or_url


def passage_rows(records, source, variant_name=None, exclude_probes=False):
    rows = []
    for record in records:
        if exclude_probes and record.get("is_probe", False):
            continue
        if "retrieved_passage" not in record:
            raise ValueError(f"{source} record missing retrieved_passage")
        variant = (str(record.get("variant", ""))
                   if variant_name is None else variant_name)
        short, latin_or_url = passage_profile(record["retrieved_passage"])
        rows.append({
            "source": source,
            "variant": variant,
            "short_tamil": int(short),
            "latin_or_url": int(latin_or_url),
        })
    return rows


def passage_table(rows):
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No passages available for passage profile")
    grouped = frame.groupby(["source", "variant"], sort=True)
    lines = [
        "| Source | Variant | Passages | Tamil chars <20 | Share | "
        "Latin/digit-majority or http-start | Share |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (source, variant), group in grouped:
        n = len(group)
        short_count = int(group["short_tamil"].sum())
        latin_count = int(group["latin_or_url"].sum())
        lines.append(
            f"| {source} | {variant} | {n} | {short_count} | "
            f"{short_count / n:.4f} | {latin_count} | "
            f"{latin_count / n:.4f} |"
        )
    return "\n".join(lines)


def read_reference_values():
    with open(REFERENCE_PATH, "r", encoding="utf-8") as file:
        text = file.read()
    section_match = re.search(
        r"^### Fusion configurations\s*$([\s\S]*?)(?=^### |\Z)",
        text, re.M)
    if not section_match:
        raise ValueError(
            f"Could not locate Fusion configurations table in "
            f"{REFERENCE_PATH}")
    section = section_match.group(1)
    free_match = FREE_REFERENCE_RE.search(section)
    full_match = FULL_REFERENCE_RE.search(section)
    if not free_match or not full_match:
        raise ValueError(
            "Could not locate FREE and full T1 reference rows in "
            f"{REFERENCE_PATH}")
    return {
        "free_auroc": float(free_match.group(1)),
        "free_balanced_accuracy": float(free_match.group(2)),
        "full_auroc": float(full_match.group(1)),
        "full_balanced_accuracy": float(full_match.group(2)),
    }


def make_report(rows, passage_data, references, threshold):
    report = [
        "# Tanglish FREE detector evaluation",
        "",
        "CPU-only evaluation of the saved detector; no model training.",
        f"Target T1: supported is PARTIAL or NONE. "
        f"Answered rows only; threshold={threshold:.3f}.",
        f"AUROC CI: stratified bootstrap, {N_BOOT} resamples, seed {SEED}; "
        f"AUROC is not computed when either class has fewer than "
        f"{MIN_CLASS_COUNT} examples.",
        "",
        "## Metrics",
        "",
        metrics_table(rows),
        "",
        "## Tamil Step 4 comparison",
        "",
        f"Source: `{REFERENCE_PATH}` (values read from the T1 rows in its "
        "Fusion configurations table; not recomputed).",
        f"- FREE cross-validated AUROC: "
        f"{references['free_auroc']:.4f}.",
        f"- FREE balanced accuracy: "
        f"{references['free_balanced_accuracy']:.4f}.",
        f"- Full-model balanced accuracy: "
        f"{references['full_balanced_accuracy']:.4f} "
        f"(rounds to {references['full_balanced_accuracy']:.3f}).",
        "- FREE AUROC is the cross-validated value from the new "
        "Fusion configurations table.",
        "",
        "## Passage profile",
        "",
        "A passage is Latin/digit-majority when ASCII Latin letters and "
        "digits make up at least half of its alphanumeric characters; "
        "passages starting with `http` are also counted. Shares use all "
        "passages in the corresponding group.",
        "",
        passage_table(passage_data),
        "",
    ]
    return "\n".join(report)


def main():
    bundle = load(DETECTOR_PATH)
    if not isinstance(bundle, dict):
        raise ValueError("Saved detector artifact must be a dictionary")
    print("Detector artifact keys:", sorted(bundle.keys()), flush=True)

    required_bundle_keys = {"model", "feature_names", "threshold"}
    missing_bundle_keys = sorted(required_bundle_keys - set(bundle))
    if missing_bundle_keys:
        raise ValueError(
            f"Detector artifact missing keys: {missing_bundle_keys}")
    pipeline = bundle["model"]
    feature_names = list(bundle["feature_names"])
    threshold = float(bundle["threshold"])
    if not isinstance(pipeline, Pipeline) or not hasattr(
            pipeline, "predict_proba"):
        raise TypeError("Saved detector model must be a predict_proba Pipeline")
    if feature_names != EXPECTED_FEATURES:
        raise ValueError(
            "Saved feature_names do not match the FREE feature order in "
            "src/21_detector.py and src/demo.py")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(
            f"Saved detector threshold must be between 0 and 1, got "
            f"{threshold!r}")

    labels = load_tanglish_labels()
    features = load_generation_features(feature_names)
    evaluation = join_labels_and_features(labels, features, feature_names)
    scores_all = pipeline.predict_proba(
        evaluation.loc[:, feature_names])[:, 1]
    evaluation["score"] = scores_all

    metric_groups = []
    for variant in ("mixed", "roman"):
        group = evaluation[evaluation["variant"] == variant]
        metric_groups.append(metric_row(
            variant, group, group["score"].to_numpy(), threshold))
    metric_groups.append(metric_row(
        "pooled", evaluation, evaluation["score"].to_numpy(), threshold))
    mixed = evaluation[evaluation["variant"] == "mixed"]
    for context_value in (True, False):
        group = mixed[mixed["is_context_correct"] == context_value]
        metric_groups.append(metric_row(
            f"mixed / context_correct={context_value}",
            group, group["score"].to_numpy(), threshold))

    tanglish_generations = read_jsonl(GEN_PATH)
    step4_generations = read_jsonl(STEP4_GEN_PATH)
    passage_data = passage_rows(
        tanglish_generations, "Tanglish", exclude_probes=False)
    passage_data.extend(passage_rows(
        step4_generations, "Tamil Step 4", variant_name="all",
        exclude_probes=True))

    references = read_reference_values()
    report = make_report(metric_groups, passage_data, references, threshold)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as file:
        file.write(report)

    print(f"\nDetector threshold: {threshold:.3f}")
    print(report, end="")
    print(f"Saved report: {OUT_PATH}")


if __name__ == "__main__":
    main()
