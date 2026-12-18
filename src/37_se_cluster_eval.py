"""Cluster sampled answers with mDeBERTa and evaluate semantic entropy."""
import json
import gc
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score,
                             balanced_accuracy_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SAMPLES_PATH = os.path.join("data", "processed", "se_samples.jsonl")
LABELS_PATH = os.path.join("data", "processed", "labels_judge1.parquet")
FEATURES_PATH = os.path.join("data", "processed", "detector_features.parquet")
OUT_PATH = os.path.join("logs", "step10_semantic_entropy.md")
NLI_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
SEED = 42
N_BOOT = 2000
N_REPEATS = 5
N_SPLITS = 5
N_ITEMS = 150
MIN_CLASS_COUNT = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GROUPS = {
    "ret": ["top1_score", "score_margin"],
    "cons": ["cons_mean_cos", "cons_exact_frac"],
    "lp": ["greedy_mean_logprob", "greedy_min_logprob",
           "greedy_n_tokens", "truncated"],
    "nli": ["nli_entail", "nli_contrad"],
    "ovl": ["ovl_frac", "ans_n_words"],
}
ALL_FEATS = [column for group in GROUPS.values() for column in group]
FREE_FEATS = GROUPS["ret"] + GROUPS["lp"] + GROUPS["ovl"]


def required_columns(frame, required, label):
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")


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
                    f"Invalid JSON in {path} at line {line_number}") from exc
            records.append(record)
    if records:
        print("se_samples.jsonl columns:",
              sorted(records[0].keys()), flush=True)
    else:
        print("se_samples.jsonl columns: []", flush=True)
    return records


def youden(y, probabilities):
    fpr, tpr, thresholds = roc_curve(y, probabilities)
    return float(thresholds[int(np.argmax(tpr - fpr))])


def make_lr():
    return Pipeline([
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, random_state=SEED)),
    ])


def load_nli():
    tokenizer = AutoTokenizer.from_pretrained(NLI_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        NLI_NAME).to(DEVICE)
    model.eval()
    id2label = {int(key): value for key, value in model.config.id2label.items()}
    entailment_index = next(
        index for index, label in id2label.items()
        if "entail" in label.lower()
    )
    print(f"NLI model: {NLI_NAME}", flush=True)
    print("NLI label order:",
          [id2label[index] for index in sorted(id2label)], flush=True)
    return tokenizer, model, entailment_index


def predict_entailment_directions(pairs, tokenizer, model, entailment_index):
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(pairs), 8):
            batch = pairs[start:start + 8]
            premises = [pair[0] for pair in batch]
            hypotheses = [pair[1] for pair in batch]
            encoded = tokenizer(
                premises,
                hypotheses,
                truncation="only_first",
                max_length=512,
                padding=True,
                return_tensors="pt",
            ).to(DEVICE)
            probabilities = torch.softmax(
                model(**encoded).logits, dim=-1).cpu().numpy()
            predicted_labels = np.argmax(probabilities, axis=1)
            predictions.extend(
                (int(label) == entailment_index)
                for label in predicted_labels
            )
    return predictions


def cluster_answers(question, answers, tokenizer, model, entailment_index):
    clusters = []
    for answer in answers:
        target = str(answer)
        assigned = False
        for cluster in clusters:
            representative = cluster[0]
            if target == representative:
                cluster.append(target)
                assigned = True
                break
            if target == "ABSTAIN" or representative == "ABSTAIN":
                continue
            premise_target = f"{question} {target}"
            premise_representative = f"{question} {representative}"
            directions = predict_entailment_directions(
                [
                    (premise_target, premise_representative),
                    (premise_representative, premise_target),
                ],
                tokenizer,
                model,
                entailment_index,
            )
            if directions[0] and directions[1]:
                cluster.append(target)
                assigned = True
                break
        if not assigned:
            clusters.append([target])
    counts = np.asarray([len(cluster) for cluster in clusters], dtype=float)
    proportions = counts / len(answers)
    entropy = float(-np.sum(proportions * np.log(proportions)))
    return len(clusters), entropy


def cv_oof_probabilities(features, labels, ids, columns):
    X = features[columns].to_numpy(dtype=float)
    y = np.asarray(labels, dtype=int)
    ids = np.asarray(ids, dtype=int)
    splitter = RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=SEED,
    )
    probability_sums = np.zeros(len(y), dtype=float)
    prediction_counts = np.zeros(len(y), dtype=int)
    for train_index, test_index in splitter.split(X, y):
        model = make_lr()
        model.fit(X[train_index], y[train_index])
        train_probabilities = model.predict_proba(X[train_index])[:, 1]
        threshold = youden(y[train_index], train_probabilities)
        test_probabilities = model.predict_proba(X[test_index])[:, 1]
        probability_sums[test_index] += test_probabilities
        prediction_counts[test_index] += 1
        _ = (test_probabilities >= threshold).astype(int)
    if not np.all(prediction_counts == N_REPEATS):
        raise ValueError("Expected five OOF probabilities per labeled row")
    result = pd.DataFrame({
        "id": ids,
        "probability": probability_sums / prediction_counts,
    })
    if result["id"].duplicated().any():
        raise ValueError("OOF probability ids are not unique")
    return result


def stratified_auc_ci(y, scores, n_boot=N_BOOT, seed=SEED):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    positives = np.flatnonzero(y == 1)
    negatives = np.flatnonzero(y == 0)
    if min(len(positives), len(negatives)) < MIN_CLASS_COUNT:
        return None
    rng = np.random.default_rng(seed)
    aucs = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = np.concatenate([
            rng.choice(negatives, size=len(negatives), replace=True),
            rng.choice(positives, size=len(positives), replace=True),
        ])
        aucs[index] = roc_auc_score(y[sample], scores[sample])
    lower, upper = np.percentile(aucs, [2.5, 97.5])
    return float(lower), float(upper)


def paired_auc_difference_ci(y, score_a, score_b, n_boot=N_BOOT, seed=SEED):
    y = np.asarray(y, dtype=int)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    positives = np.flatnonzero(y == 1)
    negatives = np.flatnonzero(y == 0)
    if min(len(positives), len(negatives)) < MIN_CLASS_COUNT:
        return None
    rng = np.random.default_rng(seed)
    differences = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = np.concatenate([
            rng.choice(negatives, size=len(negatives), replace=True),
            rng.choice(positives, size=len(positives), replace=True),
        ])
        differences[index] = (
            roc_auc_score(y[sample], score_a[sample])
            - roc_auc_score(y[sample], score_b[sample])
        )
    lower, upper = np.percentile(differences, [2.5, 97.5])
    return float(lower), float(upper)


def cv_balanced_accuracy(y, scores):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    splitter = RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=SEED,
    )
    accuracies = []
    for train_index, test_index in splitter.split(scores.reshape(-1, 1), y):
        threshold = youden(y[train_index], scores[train_index])
        predicted = (scores[test_index] >= threshold).astype(int)
        accuracies.append(
            balanced_accuracy_score(y[test_index], predicted))
    return float(np.mean(accuracies))


def metric_row(name, y, scores):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(y)) < 2:
        return {
            "method": name,
            "n": len(y),
            "positives": int(y.sum()),
            "auroc": "not computed",
            "auprc": "not computed",
            "balanced_accuracy": "not computed",
        }
    ci = stratified_auc_ci(y, scores)
    auc_text = (
        f"{roc_auc_score(y, scores):.4f} "
        f"[{ci[0]:.4f}, {ci[1]:.4f}]"
        if ci is not None
        else "not computed"
    )
    return {
        "method": name,
        "n": len(y),
        "positives": int(y.sum()),
        "auroc": auc_text,
        "auprc": f"{average_precision_score(y, scores):.4f}",
        "balanced_accuracy": f"{cv_balanced_accuracy(y, scores):.4f}",
    }


def markdown_table(rows, columns):
    header = "| " + " | ".join(title for _, title in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, separator]
    for row in rows:
        lines.append(
            "| " + " | ".join(str(row[key]) for key, _ in columns) + " |")
    return "\n".join(lines)


def main():
    labels = pd.read_parquet(LABELS_PATH)
    print("labels_judge1.parquet columns:",
          list(labels.columns), flush=True)
    required_columns(
        labels, ["id", "abstained", "supported"], "labels_judge1.parquet")
    answered_count = int((~labels["abstained"]).sum())
    labels = labels[~labels["abstained"]].copy()
    labels["id"] = labels["id"].astype(int)
    labels["T1"] = labels["supported"].isin(
        ["PARTIAL", "NONE"]).astype(int)
    if len(labels) != answered_count:
        raise ValueError(
            f"Answered label count mismatch: {len(labels)} rows, "
            f"{answered_count} answered labels")
    if labels["id"].duplicated().any():
        raise ValueError("Answered labels contain duplicate ids")

    sample_records = read_jsonl(SAMPLES_PATH)
    sample_frame = pd.DataFrame(sample_records)
    required_columns(
        sample_frame,
        [
            "sample_id", "question", "parsed_answers", "sampling_seconds",
        ],
        "se_samples.jsonl",
    )
    if sample_frame["sample_id"].duplicated().any():
        raise ValueError("se_samples.jsonl has duplicate sample_id values")
    if len(sample_frame) != N_ITEMS:
        raise ValueError(f"Expected 150 sampled items, found {len(sample_frame)}")
    if not sample_frame["parsed_answers"].map(
            lambda answers: isinstance(answers, list) and len(answers) == 10
    ).all():
        raise ValueError("Every sampled item must contain ten parsed answers")

    sample_frame["sample_id"] = sample_frame["sample_id"].astype(int)
    samples = sample_frame.merge(
        labels[["id", "T1"]],
        left_on="sample_id",
        right_on="id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if (samples["_merge"] != "both").any():
        raise ValueError("A sampled item has no answered target label")
    samples = samples.drop(columns=["_merge"])
    samples = samples.sort_values("sample_id").reset_index(drop=True)

    tokenizer, nli_model, entailment_index = load_nli()
    cluster_counts = []
    entropies = []
    cluster_seconds = []
    for row in samples.itertuples(index=False):
        started = time.perf_counter()
        count, entropy = cluster_answers(
            str(row.question),
            row.parsed_answers,
            tokenizer,
            nli_model,
            entailment_index,
        )
        cluster_seconds.append(time.perf_counter() - started)
        cluster_counts.append(count)
        entropies.append(entropy)
    del nli_model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    samples["n_clusters"] = cluster_counts
    samples["semantic_entropy"] = entropies
    samples["clustering_seconds"] = cluster_seconds

    features = pd.read_parquet(FEATURES_PATH)
    print("detector_features.parquet columns:",
          list(features.columns), flush=True)
    required_columns(features, ["id", *ALL_FEATS], "detector_features.parquet")
    features["id"] = features["id"].astype(int)
    if features["id"].duplicated().any():
        raise ValueError("detector_features.parquet has duplicate ids")
    features = features[["id", *ALL_FEATS]].copy()
    training = labels[["id", "T1"]].merge(
        features,
        on="id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if (training["_merge"] != "both").any():
        raise ValueError("Answered labels are missing detector features")
    training = training.drop(columns=["_merge"])
    if len(training) != len(labels):
        raise ValueError(
            f"Answered label and feature row counts differ: {len(labels)} "
            f"labels, {len(training)} feature rows")

    sampled_training = samples[
        ["sample_id", "T1", "semantic_entropy", "n_clusters"]
    ].rename(columns={"sample_id": "id"}).merge(
        features,
        on="id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if (sampled_training["_merge"] != "both").any():
        raise ValueError("A sampled item is missing detector features")
    sampled_training = sampled_training.drop(columns=["_merge"])

    free_oof = cv_oof_probabilities(
        training, training["T1"], training["id"], FREE_FEATS)
    full_oof = cv_oof_probabilities(
        training, training["T1"], training["id"], ALL_FEATS)
    sampled_specs = [
        ("FREE features only", FREE_FEATS),
        ("FREE + semantic_entropy + n_clusters",
         FREE_FEATS + ["semantic_entropy", "n_clusters"]),
        ("semantic_entropy + n_clusters only",
         ["semantic_entropy", "n_clusters"]),
    ]
    sampled_scores = {}
    for name, columns in sampled_specs:
        oof = cv_oof_probabilities(
            sampled_training,
            sampled_training["T1"],
            sampled_training["id"],
            columns,
        )
        if not np.array_equal(
                oof["id"].to_numpy(), sampled_training["id"].to_numpy()):
            raise ValueError(f"Unexpected OOF id order for {name}")
        sampled_scores[name] = oof["probability"].to_numpy(dtype=float)

    samples = samples.merge(
        free_oof.rename(columns={"probability": "free_oof"}),
        left_on="sample_id",
        right_on="id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_free"),
    )
    samples = samples.drop(columns=["id_free"])
    samples = samples.merge(
        full_oof.rename(columns={"probability": "full_oof"}),
        left_on="sample_id",
        right_on="id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_full"),
    )
    samples = samples.drop(columns=["id_full"])
    if samples[["free_oof", "full_oof"]].isna().any().any():
        raise ValueError("Missing OOF probabilities for sampled items")

    y = samples["T1"].to_numpy(dtype=int)
    entropy = samples["semantic_entropy"].to_numpy(dtype=float)
    cluster_score = samples["n_clusters"].to_numpy(dtype=float)
    free_score = samples["free_oof"].to_numpy(dtype=float)
    full_score = samples["full_oof"].to_numpy(dtype=float)
    rows = [
        metric_row("Semantic entropy", y, entropy),
        metric_row("Number of clusters", y, cluster_score),
        metric_row("FREE OOF probability", y, free_score),
        metric_row("FULL OOF probability", y, full_score),
    ]

    sampled_y = sampled_training["T1"].to_numpy(dtype=int)
    sampled_metric_rows = []
    for name, _ in sampled_specs:
        scores = sampled_scores[name]
        ci = stratified_auc_ci(sampled_y, scores)
        sampled_metric_rows.append({
            "method": name,
            "auroc": (
                f"{roc_auc_score(sampled_y, scores):.4f} "
                f"[{ci[0]:.4f}, {ci[1]:.4f}]"
                if ci is not None
                else "not computed"
            ),
            "balanced_accuracy": (
                f"{cv_balanced_accuracy(sampled_y, scores):.4f}"
            ),
        })

    sampled_difference_specs = [
        (
            "FREE + semantic_entropy + n_clusters minus FREE",
            "FREE + semantic_entropy + n_clusters",
            "FREE features only",
        ),
        (
            "FREE minus semantic_entropy + n_clusters only",
            "FREE features only",
            "semantic_entropy + n_clusters only",
        ),
    ]
    sampled_difference_rows = []
    for name, first_name, second_name in sampled_difference_specs:
        first_score = sampled_scores[first_name]
        second_score = sampled_scores[second_name]
        ci = paired_auc_difference_ci(
            sampled_y, first_score, second_score)
        difference = (
            roc_auc_score(sampled_y, first_score)
            - roc_auc_score(sampled_y, second_score)
        )
        sampled_difference_rows.append({
            "comparison": name,
            "difference": f"{difference:+.4f}",
            "ci": (
                f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"
                if ci is not None
                else "not computed"
            ),
        })

    difference_rows = []
    for name, score in (
        ("FREE minus semantic entropy", free_score),
        ("FULL minus semantic entropy", full_score),
    ):
        ci = paired_auc_difference_ci(y, score, entropy)
        difference_rows.append({
            "comparison": name,
            "difference": f"{roc_auc_score(y, score) - roc_auc_score(y, entropy):+.4f}",
            "ci": (
                f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"
                if ci is not None
                else "not computed"
            ),
        })

    correlation, correlation_p = spearmanr(entropy, free_score)
    mean_sampling = float(samples["sampling_seconds"].mean())
    mean_clustering = float(samples["clustering_seconds"].mean())
    report = [
        "# Semantic entropy evaluation",
        "",
        f"- Evaluated answered items: {len(samples)}; positives: {int(y.sum())}.",
        f"- NLI: `{NLI_NAME}`; device: `{DEVICE}`.",
        f"- OOF detector probabilities: 5x5 repeated stratified CV, seed {SEED}, "
        f"on all {answered_count} answered rows, then restricted to these items.",
        f"- AUROC CI: stratified bootstrap, {N_BOOT} resamples, seed {SEED}.",
        "- Balanced accuracy: mean held-out balanced accuracy over 5x5 "
        "repeated stratified folds, selecting Youden's threshold on each "
        "training fold.",
        "",
        "## Evaluation metrics",
        "",
        markdown_table(rows, [
            ("method", "Method"),
            ("n", "n"),
            ("positives", "Positives"),
            ("auroc", "AUROC [95% CI]"),
            ("auprc", "AUPRC"),
            ("balanced_accuracy", "Balanced accuracy"),
        ]),
        "",
        "## Paired AUROC differences",
        "",
        "Positive values indicate the first method has higher AUROC. "
        "CIs use paired, stratified bootstrap resamples.",
        "",
        markdown_table(difference_rows, [
            ("comparison", "Comparison"),
            ("difference", "AUROC difference"),
            ("ci", "95% bootstrap CI"),
        ]),
        "",
        "## Association and cost",
        "",
        f"- Spearman correlation, semantic entropy vs FREE score: "
        f"{correlation:.4f} (p={correlation_p:.4g}).",
        "",
        "| Method | Sampling seconds/item | Clustering seconds/item | "
        "Total seconds/item | Extra generations/item |",
        "|---|---:|---:|---:|---:|",
        f"| Semantic entropy | {mean_sampling:.4f} | {mean_clustering:.4f} | "
        f"{mean_sampling + mean_clustering:.4f} | 10 |",
        "| FREE detector | 0.0000 | 0.0000 | 0.0000 | 0 |",
        "",
        "## Does semantic entropy add information beyond the free signals?",
        "",
        "- Like-for-like models use only the 150 sampled items, with 5x5 "
        "repeated stratified CV (seed 42) and averaged out-of-fold "
        "probabilities.",
        "- AUROC intervals use stratified bootstrap; balanced accuracy uses "
        "the existing repeated-CV threshold procedure.",
        "",
        markdown_table(sampled_metric_rows, [
            ("method", "Features"),
            ("auroc", "AUROC [95% CI]"),
            ("balanced_accuracy", "Balanced accuracy"),
        ]),
        "",
        "Positive differences favor the first model; intervals use paired, "
        "stratified bootstrap resamples.",
        "",
        markdown_table(sampled_difference_rows, [
            ("comparison", "Comparison"),
            ("difference", "AUROC difference"),
            ("ci", "95% bootstrap CI"),
        ]),
        "",
    ]
    report_text = "\n".join(report)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as file:
        file.write(report_text)
    print(report_text)
    print(f"Saved report: {OUT_PATH}")


if __name__ == "__main__":
    main()
