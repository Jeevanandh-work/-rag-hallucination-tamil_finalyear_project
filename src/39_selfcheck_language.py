"""Step 11 - SelfCheck-NLI baseline and language-specific analyses."""
import gc
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, roc_auc_score,
                            roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

GEN_PATH = os.path.join("data", "processed", "step4_generations.jsonl")
LABELS_PATH = os.path.join("data", "processed", "labels_judge1.parquet")
FEATURES_PATH = os.path.join("data", "processed", "detector_features.parquet")
STEP6_PATH = os.path.join("logs", "step6_detector_results.md")
OUT_PATH = os.path.join("logs", "step11_selfcheck_language.md")
NLI_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
LLAMA_TOKENIZER_NAME = "meta-llama/Llama-3.1-8B-Instruct"
SEED = 42
N_BOOT = 2000
N_REPEATS = 5
N_SPLITS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FREE_FEATS = [
    "top1_score", "score_margin",
    "greedy_mean_logprob", "greedy_min_logprob", "greedy_n_tokens",
    "truncated", "ovl_frac", "ans_n_words",
]
PREFIX = "\u0baa\u0ba4\u0bbf\u0bb2\u0bcd:"
ABSTAIN = "ABSTAIN"
INVALID_CLASSES = {"ABSTAIN", "FORMAT_VIOLATION"}
QUESTION_TERMS = {
    "how many": ("\u0b8e\u0ba4\u0bcd\u0ba4\u0ba9\u0bc8",
                 "\u0b8e\u0bb5\u0bcd\u0bb5\u0bb3\u0bb5\u0bc1"),
    "who": ("\u0baf\u0bbe\u0bb0\u0bcd",),
    "which": ("\u0b8e\u0ba4\u0bc1", "\u0b8e\u0ba8\u0bcd\u0ba4",
              "\u0b8e\u0ba4\u0bcd\u0ba4\u0b95\u0bc8"),
    "when": ("\u0b8e\u0baa\u0bcd\u0baa\u0bcb\u0ba4\u0bc1",
             "\u0b8e\u0baa\u0bcd\u0baa\u0bca\u0bb4\u0bc1\u0ba4\u0bc1"),
    "where": ("\u0b8e\u0b99\u0bcd\u0b95\u0bc7", "\u0b8e\u0b99\u0bcd\u0b95\u0bc1"),
    "what": ("\u0b8e\u0ba9\u0bcd\u0ba9",),
}


def section(title):
    print(f"\n== {title} ==", flush=True)


def answer_text(text):
    text = str(text)
    if PREFIX in text:
        text = text.rsplit(PREFIX, 1)[1]
    return text.strip()


def safe_auc(y, scores):
    y = np.asarray(y, dtype=int)
    return float(roc_auc_score(y, scores)) if len(np.unique(y)) > 1 else np.nan


def stratified_auc_ci(y, scores, n_boot=N_BOOT, seed=SEED):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    positives = np.flatnonzero(y == 1)
    negatives = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    aucs = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = np.concatenate([
            rng.choice(negatives, len(negatives), replace=True),
            rng.choice(positives, len(positives), replace=True),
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
    rng = np.random.default_rng(seed)
    differences = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = np.concatenate([
            rng.choice(negatives, len(negatives), replace=True),
            rng.choice(positives, len(positives), replace=True),
        ])
        differences[index] = (
            roc_auc_score(y[sample], score_a[sample])
            - roc_auc_score(y[sample], score_b[sample])
        )
    lower, upper = np.percentile(differences, [2.5, 97.5])
    return float(lower), float(upper)


def youden(y, probabilities):
    false_positive, true_positive, thresholds = roc_curve(y, probabilities)
    return float(thresholds[int(np.argmax(true_positive - false_positive))])


def make_lr():
    return Pipeline([
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, random_state=SEED)),
    ])


def cv_oof_probabilities(features, labels):
    X = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=int)
    splitter = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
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
        raise ValueError("Expected five out-of-fold probabilities per row")
    return probability_sums / prediction_counts


def word_overlap(answer, passage, mode):
    answer_words = answer.split()
    passage_words = passage.split()
    candidates = [word for word in answer_words if len(word) >= 3]
    if not candidates:
        return 0.0
    if mode == "whole":
        passage_words = set(passage_words)
        return float(np.mean([word in passage_words for word in candidates]))
    passage_prefixes = {word[:mode] for word in passage_words}
    return float(np.mean([
        word[:mode] in passage_prefixes for word in candidates
    ]))


def classify_question(question):
    normalized = str(question).lower()
    for category in ("how many", "who", "which", "when", "where", "what"):
        if any(term in normalized for term in QUESTION_TERMS[category]):
            return category
    return "other"


def read_generations():
    records = {}
    with open(GEN_PATH, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {GEN_PATH} at line {line_number}") from exc
            if not record["is_probe"]:
                records[int(record["sample_id"])] = record
    if not records:
        raise ValueError("No non-probe records found in generations")
    first = next(iter(records.values()))
    print("step4_generations.jsonl columns:", sorted(first.keys()))
    print("generation greedy columns:", sorted(first["greedy"].keys()))
    print("generation sampled columns:", sorted(first["sampled"].keys()))
    print("generation sampled-output columns:",
          sorted(first["sampled"]["outputs"][0].keys()))
    return records


def nli_sample_scores(sample_pairs):
    tokenizer = AutoTokenizer.from_pretrained(NLI_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        NLI_NAME).to(DEVICE)
    model.eval()
    id2label = {int(key): value for key, value in model.config.id2label.items()}
    entailment_index = next(
        index for index, label in id2label.items()
        if "entail" in label.lower())
    contradiction_index = next(
        index for index, label in id2label.items()
        if "contrad" in label.lower())
    print("NLI labels:", sorted(id2label.items()))
    print(f"NLI device: {DEVICE}")

    scores = []
    with torch.inference_mode():
        for start in range(0, len(sample_pairs), 8):
            batch = sample_pairs[start:start + 8]
            premises = [pair[0] for pair in batch]
            hypotheses = [pair[1] for pair in batch]
            encoded = tokenizer(
                premises, hypotheses, truncation="only_first", max_length=512,
                padding=True, return_tensors="pt").to(DEVICE)
            probabilities = torch.softmax(
                model(**encoded).logits, dim=-1).cpu().numpy()
            denominator = (probabilities[:, entailment_index]
                           + probabilities[:, contradiction_index])
            if np.any(denominator <= 0):
                raise ValueError("NLI entailment/contradiction denominator is zero")
            scores.extend(
                (probabilities[:, contradiction_index] / denominator).tolist())
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.asarray(scores, dtype=float)


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return lines


def main():
    section("Input schemas")
    generations = read_generations()
    labels = pd.read_parquet(LABELS_PATH)
    features = pd.read_parquet(FEATURES_PATH)
    print("labels_judge1.parquet columns:", sorted(labels.columns))
    print("detector_features.parquet columns:", sorted(features.columns))

    required_labels = {"id", "abstained", "supported"}
    required_features = {"id", *FREE_FEATS, "T1"}
    if not required_labels.issubset(labels.columns):
        raise ValueError(
            f"Label columns missing: {sorted(required_labels - set(labels.columns))}")
    if not required_features.issubset(features.columns):
        raise ValueError(
            f"Feature columns missing: "
            f"{sorted(required_features - set(features.columns))}")
    if labels["id"].duplicated().any() or features["id"].duplicated().any():
        raise ValueError("Duplicate ids found in labels or detector features")

    labels = labels.copy()
    labels["T1"] = labels["supported"].isin(["PARTIAL", "NONE"]).astype(int)
    answered = labels.loc[~labels["abstained"]].copy().reset_index(drop=True)
    answered_count = int((~labels["abstained"]).sum())
    if len(answered) != answered_count:
        raise ValueError(
            f"Answered label count mismatch: {len(answered)} rows, "
            f"{answered_count} answered labels")
    feature_index = features.set_index("id")
    if not set(answered["id"]).issubset(feature_index.index):
        raise ValueError("An answered label has no detector feature row")
    if not set(labels["id"]).issubset(generations):
        raise ValueError("A labeled id has no generation record")
    ordered_features = feature_index.loc[answered["id"]].reset_index()
    if not np.array_equal(
            ordered_features["T1"].to_numpy(dtype=int),
            answered["T1"].to_numpy(dtype=int)):
        raise ValueError("Detector feature target disagrees with labels")
    y = answered["T1"].to_numpy(dtype=int)
    ids = answered["id"].to_numpy(dtype=int)
    free_X = ordered_features[FREE_FEATS].to_numpy(dtype=float)

    section("SelfCheck-NLI baseline")
    sample_pairs = []
    sample_owners = []
    sample_counts = []
    answers_by_id = {}
    for row in answered.itertuples(index=False):
        record = generations[int(row.id)]
        question = str(record["question"])
        greedy = answer_text(record["greedy"]["parsed"])
        greedy_class = str(record["greedy"].get("parse_class", "")).upper()
        greedy_is_abstain = (
            greedy_class == ABSTAIN or greedy.strip().upper() == ABSTAIN)
        hypothesis = question + " " + greedy
        valid_count = 0
        outputs = record["sampled"]["outputs"]
        if len(outputs) != 3:
            raise ValueError(f"Expected three samples for id {int(row.id)}")
        for output in outputs:
            output_class = str(output.get("parse_class", "")).upper()
            sampled = answer_text(output["parsed"])
            sample_is_invalid = (
                output_class in INVALID_CLASSES
                or sampled.strip().upper() in INVALID_CLASSES)
            if sample_is_invalid and not greedy_is_abstain:
                continue
            sample_pairs.append((question + " " + sampled, hypothesis))
            sample_owners.append(int(row.id))
            valid_count += 1
        sample_counts.append(valid_count)
        answers_by_id[int(row.id)] = (greedy, str(record["retrieved_passage"]))
    if not sample_pairs:
        raise ValueError("No usable SelfCheck sample pairs")
    pair_scores = nli_sample_scores(sample_pairs)
    score_frame = pd.DataFrame({
        "id": sample_owners,
        "sample_score": pair_scores,
    })
    selfcheck = score_frame.groupby("id", sort=False)["sample_score"].mean()
    selfcheck_scores = np.asarray(
        [selfcheck.get(int(item_id), np.nan) for item_id in ids], dtype=float)
    if not np.isfinite(selfcheck_scores).all():
        raise ValueError("At least one answered item has no valid sample score")
    nli_auc = safe_auc(y, selfcheck_scores)
    nli_ci = stratified_auc_ci(y, selfcheck_scores)

    free_oof = cv_oof_probabilities(free_X, y)
    free_plus_selfcheck_oof = cv_oof_probabilities(
        np.column_stack([free_X, selfcheck_scores]), y)
    free_auc = safe_auc(y, free_oof)
    free_plus_auc = safe_auc(y, free_plus_selfcheck_oof)
    paired_ci = paired_auc_difference_ci(
        y, free_plus_selfcheck_oof, free_oof)

    with open(STEP6_PATH, "r", encoding="utf-8") as file:
        step6_text = file.read()
    consistency_match = re.search(
        r"\|\s*SelfCheck-style \(1-mean cos\)\s*\|\s*"
        r"([0-9.]+)\s*\|",
        step6_text)
    if consistency_match is None:
        raise ValueError("Existing SelfCheck consistency AUROC not found in step6 log")
    existing_consistency_auc = float(consistency_match.group(1))

    section("Overlap prefix sensitivity")
    overlap_rows = []
    overlap_features = {}
    for mode, name in ((3, "prefix_3"), (4, "prefix_4"),
                       (5, "prefix_5"), (6, "prefix_6"),
                       ("whole", "whole_word")):
        values = []
        for item_id in ids:
            answer, passage = answers_by_id[int(item_id)]
            values.append(word_overlap(answer, passage, mode))
        overlap_features[name] = np.asarray(values, dtype=float)
        one_signal_auc = safe_auc(y, 1.0 - overlap_features[name])
        variant_X = free_X.copy()
        overlap_column = FREE_FEATS.index("ovl_frac")
        variant_X[:, overlap_column] = overlap_features[name]
        variant_oof = cv_oof_probabilities(variant_X, y)
        overlap_rows.append((
            name, f"{one_signal_auc:.4f}",
            f"{safe_auc(y, variant_oof):.4f}",
        ))

    section("Tokenizer analysis")
    llama_tokenizer = AutoTokenizer.from_pretrained(LLAMA_TOKENIZER_NAME)
    print("Llama-3.1 tokenizer loaded; no generator model loaded.")
    answer_tpw = []
    passage_tpw = []
    for item_id in ids:
        answer, passage = answers_by_id[int(item_id)]
        answer_words = answer.split()
        passage_words = passage.split()
        answer_token_count = len(llama_tokenizer.encode(
            answer, add_special_tokens=False))
        passage_token_count = len(llama_tokenizer.encode(
            passage, add_special_tokens=False))
        answer_tpw.append(answer_token_count / max(len(answer_words), 1))
        passage_tpw.append(passage_token_count / max(len(passage_words), 1))
    del llama_tokenizer
    answer_tpw = np.asarray(answer_tpw, dtype=float)
    passage_tpw = np.asarray(passage_tpw, dtype=float)

    def correlation(values):
        if np.std(values) == 0 or np.std(y) == 0:
            return np.nan
        return float(np.corrcoef(values, y)[0, 1])

    token_rows = [
        ("greedy_answer", f"{correlation(answer_tpw):.4f}",
         f"{safe_auc(y, answer_tpw):.4f}"),
        ("retrieved_passage", f"{correlation(passage_tpw):.4f}",
         f"{safe_auc(y, passage_tpw):.4f}"),
    ]

    section("Question type analysis")
    question_categories = {
        int(item_id): classify_question(generations[int(item_id)]["question"])
        for item_id in labels["id"]
    }
    all_labels = labels.copy()
    all_labels["category"] = all_labels["id"].map(question_categories)
    answered_categories = answered[["id", "T1"]].copy()
    answered_categories["category"] = answered_categories["id"].map(
        question_categories)
    answered_categories["free_oof"] = free_oof
    question_rows = []
    for category in (
            "what", "who", "which", "when", "how many", "where", "other"):
        group_all = all_labels.loc[all_labels["category"] == category]
        group_answered = answered_categories.loc[
            answered_categories["category"] == category]
        if group_answered.empty:
            hallucination_rate = np.nan
            category_balanced_accuracy = np.nan
        else:
            hallucination_rate = float(group_answered["T1"].mean())
            category_balanced_accuracy = (
                float(balanced_accuracy_score(
                    group_answered["T1"],
                    group_answered["free_oof"] >= 0.611))
                if group_answered["T1"].nunique() == 2 else np.nan)
        abstention_rate = (
            float(group_all["abstained"].mean()) if len(group_all) else np.nan)
        question_rows.append((
            category,
            f"{len(group_answered)}/{len(group_all)}",
            f"{hallucination_rate:.4f}",
            f"{abstention_rate:.4f}",
            ("n/a" if np.isnan(category_balanced_accuracy)
             else f"{category_balanced_accuracy:.4f}"),
        ))

    section("Script mix")
    latin_flags = np.asarray([
        bool(re.search(r"[A-Za-z]", answers_by_id[int(item_id)][0]))
        for item_id in ids
    ], dtype=bool)
    script_rows = []
    for flag, name in ((False, "no_latin"), (True, "contains_latin")):
        selected = latin_flags == flag
        script_rows.append((
            name, int(selected.sum()),
            f"{float(selected.mean()):.4f}",
            f"{float(y[selected].mean()):.4f}" if selected.any() else "n/a",
        ))

    report = [
        "# Step 11 - SelfCheck-NLI and language analyses",
        "",
        f"- Answered labeled rows: {len(answered)} of {len(labels)}; "
        f"T1 positive rate: {y.mean():.4f}.",
        f"- NLI: `{NLI_NAME}`; device: `{DEVICE}`. Llama-3.1 tokenizer "
        "only; no Llama generator or embedding model loaded.",
        f"- NLI scoring: contradiction / (entailment + contradiction); "
        f"{len(sample_pairs)} valid sampled pairs, "
        f"{int(np.sum(np.asarray(sample_counts) < 3))} items had one or more "
        "samples skipped.",
        "- Skip sampled outputs parsed as ABSTAIN or FORMAT_VIOLATION unless "
        "the greedy parse is ABSTAIN; in that case retain all three samples.",
        "- OOF detector probabilities use 5x5 repeated stratified CV, seed 42; "
        "bootstrap CIs use 2000 stratified resamples, seed 42.",
        "",
        "## SelfCheck-NLI baseline and FREE comparison",
        "",
    ]
    report += markdown_table(
        ["Signal/model", "AUROC", "95% CI"],
        [
            ("SelfCheck-NLI", f"{nli_auc:.4f}",
             f"[{nli_ci[0]:.4f}, {nli_ci[1]:.4f}]"),
            ("FREE OOF logistic", f"{free_auc:.4f}", "n/a"),
            ("FREE + SelfCheck-NLI OOF logistic", f"{free_plus_auc:.4f}",
             "n/a"),
            ("Existing consistency signal (step 6 log)",
             f"{existing_consistency_auc:.4f}", "not recomputed"),
        ],
    )
    report += [
        "",
        f"- Paired AUROC difference (FREE + SelfCheck-NLI minus FREE): "
        f"{free_plus_auc - free_auc:+.4f} "
        f"[{paired_ci[0]:+.4f}, {paired_ci[1]:+.4f}].",
        "- Existing consistency score is the logged single-signal "
        "SelfCheck-style (1 - mean cosine) AUROC, read from "
        "`logs/step6_detector_results.md`.",
        "",
        "## Overlap prefix sensitivity",
        "",
    ]
    report += markdown_table(
        ["Overlap variant", "Single-signal AUROC (1 - overlap)",
         "FREE logistic AUROC"],
        overlap_rows,
    )
    report += [
        "",
        "Each FREE variant replaces only `ovl_frac`; remaining FREE features "
        "and CV splits are unchanged.",
        "",
        "## Llama-3.1 tokenizer tokens per word",
        "",
    ]
    report += markdown_table(
        ["Text", "Pearson correlation with T1", "Single-signal AUROC"],
        token_rows,
    )
    report += [
        "",
        "Tokens per word = tokenizer token count without special tokens divided "
        "by whitespace-delimited word count.",
        "",
        "## Tamil question-type categories",
        "",
        "Counts are answered / all labeled questions; hallucination rate uses "
        "answered rows, abstention rate uses all labeled rows. Balanced "
        "accuracy uses answered-row FREE OOF probabilities thresholded at 0.611.",
        "",
    ]
    report += markdown_table(
        ["Category", "n (answered / all)", "Hallucination rate",
         "Abstention rate", "FREE balanced accuracy"],
        question_rows,
    )
    report += ["", "## Latin-script mix", ""]
    report += markdown_table(
        ["Answer flag", "n", "Share of answered", "Hallucination rate"],
        script_rows,
    )
    report.append("")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(report))
    print("\n".join(report), flush=True)
    print(f"\nWrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
