"""Step 11b - Compare SelfCheck-NLI sample counts and CV AUROC definitions."""
import importlib.util
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
sys.dont_write_bytecode = True

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_PATH = os.path.join(ROOT, "data", "processed", "step4_generations.jsonl")
SE_SAMPLES_PATH = os.path.join(ROOT, "data", "processed", "se_samples.jsonl")
LABELS_PATH = os.path.join(ROOT, "data", "processed", "labels_judge1.parquet")
FEATURES_PATH = os.path.join(ROOT, "data", "processed",
                             "detector_features.parquet")
STEP10_PATH = os.path.join(ROOT, "logs", "step10_semantic_entropy.md")
OUT_PATH = os.path.join(ROOT, "logs", "step11b_selfcheck10.md")
SEED = 42
N_BOOT = 2000
N_SPLITS = 5
N_REPEATS = 5
ABSTAIN = "ABSTAIN"
INVALID_CLASSES = {"ABSTAIN", "FORMAT_VIOLATION"}


def load_helper(filename, name):
    helper_path = os.path.join(os.path.dirname(__file__), filename)
    spec = importlib.util.spec_from_file_location(name, helper_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load helper module: {filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


STEP39 = load_helper("39_selfcheck_language.py", "step39_selfcheck_helpers")
STEP37 = load_helper("37_se_cluster_eval.py", "step37_eval_helpers")


def read_jsonl(path, label):
    records = []
    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {label} at line {line_number}") from exc
    if not records:
        raise ValueError(f"No records found in {label}")
    return records


def print_jsonl_columns(label, records):
    record = records[0]
    print(f"{label} columns:", sorted(record.keys()))
    for key, value in record.items():
        if isinstance(value, dict):
            print(f"{label} {key} columns:", sorted(value.keys()))
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            print(f"{label} {key} element columns:",
                  sorted(value[0].keys()))


def read_logged_metric(text, name):
    pattern = (
        r"^\|\s*" + re.escape(name) +
        r"\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*"
        r"([0-9.]+)\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]\s*\|"
    )
    match = re.search(pattern, text, re.MULTILINE)
    if match is None:
        raise ValueError(f"Metric row not found in step10 log: {name}")
    n, positives = int(match.group(1)), int(match.group(2))
    return n, positives, float(match.group(3)), (
        float(match.group(4)), float(match.group(5)))


def paired_stratified_bootstrap_ci(y, score_a, score_b, n_boot=N_BOOT,
                                   seed=SEED):
    return STEP39.paired_auc_difference_ci(
        y, score_a, score_b, n_boot=n_boot, seed=seed)


def stratified_item_draws(y, n_boot=N_BOOT, seed=SEED):
    y = np.asarray(y, dtype=int)
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.concatenate([
            rng.choice(negative, size=len(negative), replace=True),
            rng.choice(positive, size=len(positive), replace=True),
        ])


def assert_cv_alignment(features, labels, ids, expected_length):
    labels = np.asarray(labels, dtype=int)
    ids = np.asarray(ids, dtype=int)
    assert len(features) == expected_length
    assert len(labels) == expected_length
    assert len(ids) == expected_length
    if "id" in features.columns:
        assert np.array_equal(features["id"].to_numpy(dtype=int), ids)
    if "T1" in features.columns:
        assert np.array_equal(features["T1"].to_numpy(dtype=int), labels)


def verified_oof_probabilities(features, labels, ids, columns):
    assert_cv_alignment(features, labels, ids, len(labels))
    return STEP37.cv_oof_probabilities(features, labels, ids, columns)


def cv_predictions(features, labels, ids, columns):
    X = features[columns].to_numpy(dtype=float)
    y = np.asarray(labels, dtype=int)
    ids = np.asarray(ids, dtype=int)
    N = len(y)
    assert_cv_alignment(features, y, ids, N)
    splitter = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    folds = []
    counts = np.zeros(len(y), dtype=int)
    probability_sums = np.zeros(len(y), dtype=float)
    for fold_number, (train_index, test_index) in enumerate(
            splitter.split(X, y)):
        model = STEP37.make_lr()
        model.fit(X[train_index], y[train_index])
        train_probabilities = model.predict_proba(X[train_index])[:, 1]
        STEP37.youden(y[train_index], train_probabilities)
        probabilities = model.predict_proba(X[test_index])[:, 1]
        folds.append({
            "number": fold_number,
            "indices": test_index,
            "y": y[test_index],
            "p": probabilities,
        })
        probability_sums[test_index] += probabilities
        counts[test_index] += 1
    if not np.all(counts == N_REPEATS):
        raise ValueError("Expected five held-out predictions per item")
    return folds, probability_sums / counts


def bootstrap_cv_definitions(y, ids, folds, average_scores, n_boot=N_BOOT,
                             seed=SEED, diagnostics=False):
    y = np.asarray(y, dtype=int)
    ids = np.asarray(ids, dtype=int)
    pooled_y = np.concatenate([fold["y"] for fold in folds])
    pooled_p = np.concatenate([fold["p"] for fold in folds])
    pooled_positions = np.concatenate([
        fold["indices"] for fold in folds
    ])
    assert pooled_positions.min() >= 0
    assert pooled_positions.max() < len(y)
    legacy_pooled_ids = np.concatenate([
        ids[fold["indices"]] for fold in folds
    ])
    if diagnostics:
        first_sample = next(stratified_item_draws(y, n_boot=1, seed=seed))
        legacy_multiplicities = np.bincount(first_sample, minlength=len(y))
        print("diagnostic_legacy_multiplicities_len:",
              len(legacy_multiplicities))
        print("diagnostic_legacy_multiplicities_dtype:",
              str(legacy_multiplicities.dtype))
        print("diagnostic_legacy_pooled_ids_min:",
              int(legacy_pooled_ids.min()))
        print("diagnostic_legacy_pooled_ids_max:",
              int(legacy_pooled_ids.max()))
        print("diagnostic_legacy_pooled_ids_from_splitter_positions:", 0)
        print("diagnostic_legacy_pooled_ids_from_id_column:", 1)
        print("diagnostic_fixed_pooled_positions_min:",
              int(pooled_positions.min()))
        print("diagnostic_fixed_pooled_positions_max:",
              int(pooled_positions.max()))
    fold_auc_values = np.asarray([
        roc_auc_score(fold["y"], fold["p"]) for fold in folds
    ])
    point = {
        "pooled": float(roc_auc_score(pooled_y, pooled_p)),
        "repeat_averaged": float(roc_auc_score(y, average_scores)),
        "fold_mean": float(fold_auc_values.mean()),
        "fold_sd": float(fold_auc_values.std(ddof=1)),
    }

    bootstrap_values = {
        "pooled": np.empty(n_boot, dtype=float),
        "repeat_averaged": np.empty(n_boot, dtype=float),
        "fold_mean": np.empty(n_boot, dtype=float),
    }
    for bootstrap_index, sampled_indices in enumerate(
            stratified_item_draws(y, n_boot=n_boot, seed=seed)):
        multiplicities = np.bincount(sampled_indices, minlength=len(y))
        assert pooled_positions.min() >= 0
        assert pooled_positions.max() < len(multiplicities)
        bootstrap_values["repeat_averaged"][bootstrap_index] = roc_auc_score(
            y[sampled_indices], average_scores[sampled_indices])
        pooled_weights = multiplicities[pooled_positions]
        bootstrap_values["pooled"][bootstrap_index] = roc_auc_score(
            pooled_y, pooled_p, sample_weight=pooled_weights)
        per_fold_auc = []
        for fold in folds:
            fold_weights = multiplicities[fold["indices"]]
            per_fold_auc.append(roc_auc_score(
                fold["y"], fold["p"], sample_weight=fold_weights))
        bootstrap_values["fold_mean"][bootstrap_index] = np.mean(per_fold_auc)
    confidence_intervals = {
        name: tuple(np.percentile(values, [2.5, 97.5]))
        for name, values in bootstrap_values.items()
    }
    return point, confidence_intervals


def fmt_ci(value):
    return f"[{value[0]:.4f}, {value[1]:.4f}]"


def table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return lines


def main():
    section = print
    section("Reading schemas and aligning data")
    generation_rows = read_jsonl(GEN_PATH, "step4_generations.jsonl")
    se_sample_rows = read_jsonl(SE_SAMPLES_PATH, "se_samples.jsonl")
    print_jsonl_columns("step4_generations.jsonl", generation_rows)
    first_generation = next(
        row for row in generation_rows if not row["is_probe"])
    print("step4 greedy columns:", sorted(first_generation["greedy"].keys()))
    print("step4 sampled columns:", sorted(first_generation["sampled"].keys()))
    print("step4 sampled-output columns:",
          sorted(first_generation["sampled"]["outputs"][0].keys()))
    print_jsonl_columns("se_samples.jsonl", se_sample_rows)

    labels = pd.read_parquet(LABELS_PATH)
    features = pd.read_parquet(FEATURES_PATH)
    print("labels_judge1.parquet columns:", sorted(labels.columns))
    print("detector_features.parquet columns:", sorted(features.columns))
    labels["T1"] = labels["supported"].isin(["PARTIAL", "NONE"]).astype(int)
    answered = labels.loc[~labels["abstained"]].copy().reset_index(drop=True)
    N = len(answered)
    if answered["id"].duplicated().any() or features["id"].duplicated().any():
        raise ValueError("Duplicate ids found in labels or detector features")
    feature_index = features.set_index("id")
    if not set(answered["id"]).issubset(feature_index.index):
        raise ValueError("An answered label has no detector feature row")
    generations = {
        int(row["sample_id"]): row for row in generation_rows
        if not row["is_probe"]
    }
    se_samples = {int(row["sample_id"]): row for row in se_sample_rows}
    if len(se_samples) != len(se_sample_rows):
        raise ValueError("Duplicate sample ids in se_samples.jsonl")
    if len(se_samples) != 150:
        raise ValueError(f"Expected 150 sampled items, found {len(se_samples)}")
    sample_ids = np.asarray(list(se_samples), dtype=int)
    if not set(sample_ids).issubset(set(answered["id"])):
        raise ValueError("A semantic-entropy sample id is not answered")
    if not set(answered["id"]).issubset(generations):
        raise ValueError("An answered label has no generation record")
    if not np.array_equal(
            labels.set_index("id").loc[feature_index.index, "T1"]
            .reindex(feature_index.index).to_numpy(dtype=int),
            feature_index["T1"].to_numpy(dtype=int)):
        raise ValueError("Detector feature target disagrees with labels")

    answered_by_id = answered.set_index("id")
    sample_y = np.asarray(
        [int(answered_by_id.loc[item_id, "T1"]) for item_id in sample_ids],
        dtype=int)
    full_ids = answered["id"].to_numpy(dtype=int)
    full_y = answered["T1"].to_numpy(dtype=int)
    full_features = feature_index.loc[full_ids].reset_index()
    if not np.array_equal(full_features["T1"].to_numpy(dtype=int), full_y):
        raise ValueError("Feature alignment changed the target order")
    assert len(answered) == N
    assert len(full_features) == N
    assert len(full_y) == N
    assert len(full_ids) == N
    assert np.array_equal(answered["id"].to_numpy(dtype=int), full_ids)
    assert np.array_equal(full_features["id"].to_numpy(dtype=int), full_ids)
    assert np.array_equal(answered["T1"].to_numpy(dtype=int), full_y)
    assert np.array_equal(full_features["T1"].to_numpy(dtype=int), full_y)

    with open(STEP10_PATH, "r", encoding="utf-8") as file:
        step10_log = file.read()
    entropy_n, entropy_pos, entropy_auc, entropy_ci = read_logged_metric(
        step10_log, "Semantic entropy")
    free_n, free_pos, free_logged_auc, free_logged_ci = read_logged_metric(
        step10_log, "FREE OOF probability")
    if (entropy_n, free_n) != (150, 150) or (
            entropy_pos, free_pos) != (int(sample_y.sum()), int(sample_y.sum())):
        raise ValueError("step10 logged metrics do not match the sampled 150 ids")

    section("Collecting SelfCheck-NLI pairs")
    pairs = []
    pair_metadata = []
    skip_counts = {"selfcheck3": 0, "selfcheck10": 0}
    valid_counts = {"selfcheck3": 0, "selfcheck10": 0}

    def add_sample_pair(item_id, question, greedy, greedy_class,
                        sampled_answer, sampled_class, kind):
        greedy_is_abstain = (
            greedy_class.upper() == ABSTAIN
            or greedy.strip().upper() == ABSTAIN)
        invalid = (
            sampled_class.upper() in INVALID_CLASSES
            or sampled_answer.strip().upper() in INVALID_CLASSES)
        if invalid and not greedy_is_abstain:
            skip_counts[kind] += 1
            return
        pairs.append((question + " " + sampled_answer,
                      question + " " + greedy))
        pair_metadata.append((kind, int(item_id)))
        valid_counts[kind] += 1

    for item_id in sample_ids:
        record = generations[int(item_id)]
        greedy = STEP39.answer_text(record["greedy"]["parsed"])
        greedy_class = str(record["greedy"].get("parse_class", ""))
        for sample in record["sampled"]["outputs"][:3]:
            add_sample_pair(
                item_id, str(record["question"]), greedy, greedy_class,
                STEP39.answer_text(sample["parsed"]),
                str(sample.get("parse_class", "")), "selfcheck3")
        sampled = se_samples[int(item_id)]
        answers = sampled["parsed_answers"]
        classes = sampled["parse_classes"]
        if len(answers) != 10 or len(classes) != 10:
            raise ValueError("Expected ten parsed answers and parse classes")
        if len(record["sampled"]["outputs"]) < 3:
            raise ValueError("Missing first-three step4 sampled answers")
        for answer, answer_class in zip(answers, classes):
            add_sample_pair(
                item_id, str(record["question"]), greedy, greedy_class,
                STEP39.answer_text(answer), str(answer_class), "selfcheck10")
    if not pairs:
        raise ValueError("No valid NLI pairs")
    pair_scores = STEP39.nli_sample_scores(pairs)
    if len(pair_scores) != len(pair_metadata):
        raise ValueError("NLI pair score count does not match input pairs")
    score_rows = pd.DataFrame(pair_metadata, columns=["kind", "id"])
    score_rows["score"] = pair_scores
    scores_by_kind = {}
    for kind in ("selfcheck3", "selfcheck10"):
        grouped = score_rows.loc[score_rows["kind"] == kind].groupby(
            "id", sort=False)["score"].mean()
        scores_by_kind[kind] = np.asarray(
            [grouped.get(int(item_id), np.nan) for item_id in sample_ids],
            dtype=float)
        if not np.isfinite(scores_by_kind[kind]).all():
            raise ValueError(f"Missing item scores for {kind}")

    section("Part A: 150-item comparison")
    auc_3 = STEP39.safe_auc(sample_y, scores_by_kind["selfcheck3"])
    ci_3 = STEP39.stratified_auc_ci(sample_y, scores_by_kind["selfcheck3"])
    auc_10 = STEP39.safe_auc(sample_y, scores_by_kind["selfcheck10"])
    ci_10 = STEP39.stratified_auc_ci(sample_y, scores_by_kind["selfcheck10"])
    answer_feature_rows = feature_index.loc[sample_ids].reset_index()
    assert_cv_alignment(answer_feature_rows, sample_y, sample_ids, 150)
    free_columns = STEP37.FREE_FEATS
    free150 = verified_oof_probabilities(
        answer_feature_rows, sample_y, sample_ids, free_columns)
    free150_by_id = free150.set_index("id")["probability"]
    free150_scores = np.asarray(
        [free150_by_id.loc[item_id] for item_id in sample_ids])
    free10_features = answer_feature_rows[["id", "T1"] + free_columns].copy()
    free10_features["selfcheck10"] = scores_by_kind["selfcheck10"]
    free10_columns = free_columns + ["selfcheck10"]
    free10_oof = verified_oof_probabilities(
        free10_features, sample_y, sample_ids, free10_columns)
    free10_by_id = free10_oof.set_index("id")["probability"]
    free10_scores = np.asarray(
        [free10_by_id.loc[item_id] for item_id in sample_ids])
    free_only_auc = STEP39.safe_auc(sample_y, free150_scores)
    free_only_ci = STEP39.stratified_auc_ci(sample_y, free150_scores)
    free_plus_auc = STEP39.safe_auc(sample_y, free10_scores)
    free_plus_ci = STEP39.stratified_auc_ci(sample_y, free10_scores)
    free10_delta_ci = paired_stratified_bootstrap_ci(
        sample_y, free10_scores, free150_scores)
    baseline_rows = [
        ("SelfCheck-NLI, 3 samples", f"{auc_3:.4f}", fmt_ci(ci_3),
         "computed"),
        ("SelfCheck-NLI, 10 samples", f"{auc_10:.4f}", fmt_ci(ci_10),
         "computed"),
        ("Semantic entropy", f"{entropy_auc:.4f}", fmt_ci(entropy_ci),
         "read from step10 log"),
        (f"FREE OOF (full {N}-row CV, restricted)", f"{free_logged_auc:.4f}",
         fmt_ci(free_logged_ci), "read from step10 log"),
    ]
    like_for_like_rows = [
        ("FREE only, CV trained on these 150", f"{free_only_auc:.4f}",
         fmt_ci(STEP39.stratified_auc_ci(sample_y, free150_scores))),
        ("FREE + SelfCheck10, CV trained on these 150",
         f"{free_plus_auc:.4f}", fmt_ci(free_plus_ci)),
        ("SelfCheck10 minus FREE", f"{free_plus_auc - free_only_auc:+.4f}",
         fmt_ci(free10_delta_ci)),
    ]

    section("Part B: overlap paired AUROC differences")
    overlap_by_id = {}
    for item_id in full_ids:
        generation = generations[int(item_id)]
        answer = STEP39.answer_text(generation["greedy"]["parsed"])
        passage = str(generation["retrieved_passage"])
        overlap_by_id[int(item_id)] = {
            "prefix_3": STEP39.word_overlap(answer, passage, 3),
            "prefix_4": STEP39.word_overlap(answer, passage, 4),
            "whole_word": STEP39.word_overlap(answer, passage, "whole"),
        }
    overlap = {
        name: np.asarray([overlap_by_id[int(item_id)][name]
                          for item_id in full_ids], dtype=float)
        for name in ("prefix_3", "prefix_4", "whole_word")
    }
    signal_scores = {name: 1.0 - value for name, value in overlap.items()}
    overlap_differences = [
        ("Single-signal prefix_4 minus whole_word",
         STEP39.safe_auc(full_y, signal_scores["prefix_4"])
         - STEP39.safe_auc(full_y, signal_scores["whole_word"]),
         paired_stratified_bootstrap_ci(
             full_y, signal_scores["prefix_4"], signal_scores["whole_word"])),
        ("Single-signal prefix_3 minus prefix_4",
         STEP39.safe_auc(full_y, signal_scores["prefix_3"])
         - STEP39.safe_auc(full_y, signal_scores["prefix_4"]),
         paired_stratified_bootstrap_ci(
             full_y, signal_scores["prefix_3"], signal_scores["prefix_4"])),
    ]
    prefix4_features = full_features[["id", "T1"] + free_columns].copy()
    prefix4_features["ovl_frac"] = overlap["prefix_4"]
    whole_features = full_features[["id", "T1"] + free_columns].copy()
    whole_features["ovl_frac"] = overlap["whole_word"]
    prefix4_oof = verified_oof_probabilities(
        prefix4_features, full_y, full_ids, free_columns)
    whole_oof = verified_oof_probabilities(
        whole_features, full_y, full_ids, free_columns)
    prefix4_probs = prefix4_oof.set_index("id").loc[full_ids, "probability"]
    whole_probs = whole_oof.set_index("id").loc[full_ids, "probability"]
    overlap_differences.append((
        "FREE logistic prefix_4 minus whole_word",
        STEP39.safe_auc(full_y, prefix4_probs)
        - STEP39.safe_auc(full_y, whole_probs),
        paired_stratified_bootstrap_ci(
            full_y, prefix4_probs, whole_probs),
    ))

    section("Part C: full-data AUROC definitions")
    full_rows = []
    definitions = {}
    for model_name, columns in (
            ("FREE", STEP37.FREE_FEATS),
            ("FULL", STEP37.ALL_FEATS)):
        folds, averaged = cv_predictions(full_features, full_y, full_ids,
                                         columns)
        point, intervals = bootstrap_cv_definitions(
            full_y, full_ids, folds, averaged, n_boot=N_BOOT, seed=SEED,
            diagnostics=(model_name == "FREE"))
        definitions[model_name] = point
        full_rows.extend([
            (model_name, "Pooled OOF predictions",
             f"{point['pooled']:.4f}", fmt_ci(intervals["pooled"]), "n/a"),
            (model_name, "Repeat-averaged OOF probabilities",
             f"{point['repeat_averaged']:.4f}",
             fmt_ci(intervals["repeat_averaged"]), "n/a"),
            (model_name, "Mean of 25 per-fold AUROCs",
             f"{point['fold_mean']:.4f}", fmt_ci(intervals["fold_mean"]),
             f"{point['fold_sd']:.4f}"),
        ])
    logged_free = 0.9347
    logged_full = 0.9389
    reproduces = []
    for model_name, logged in (("FREE", logged_free), ("FULL", logged_full)):
        matching = [
            label for label, key in (
                ("pooled OOF predictions", "pooled"),
                ("repeat-averaged OOF probabilities", "repeat_averaged"),
                ("mean of 25 per-fold AUROCs", "fold_mean"),
            )
            if round(definitions[model_name][key], 4) == logged
        ]
        reproduces.append(
            (model_name, f"{logged:.4f}",
             ", ".join(matching) if matching else "no exact match"))

    report = [
        "# Step 11b - SelfCheck-NLI with 10 samples",
        "",
        f"- Evaluated {len(sample_ids)} sampled items; "
        f"{int(sample_y.sum())} T1 positives.",
        f"- NLI: `{STEP39.NLI_NAME}`; device: `{STEP39.DEVICE}`.",
        f"- Valid NLI pairs: 3-sample={valid_counts['selfcheck3']}, "
        f"10-sample={valid_counts['selfcheck10']}; skipped pairs: "
        f"3-sample={skip_counts['selfcheck3']}, "
        f"10-sample={skip_counts['selfcheck10']}.",
        "- Scoring: contradiction / (entailment + contradiction); premise is "
        "question plus sampled answer, hypothesis is question plus greedy "
        "answer. Skip ABSTAIN or FORMAT_VIOLATION samples unless greedy is "
        "ABSTAIN.",
        "- CV: 5x5 repeated stratified, seed 42. Bootstrap CIs: 2000 "
        "stratified item resamples, seed 42.",
        "",
        "## Part A - 150-item comparison",
        "",
    ]
    report += table(
        ["Signal", "AUROC", "95% CI", "Source"],
        baseline_rows,
    )
    report += [
        "",
        f"The logged FREE OOF baseline is the full-{N}-row CV result restricted "
        "to these 150 items. Semantic entropy and FREE OOF values and CIs are "
        "read from `logs/step10_semantic_entropy.md`.",
        "",
        "### Like-for-like models trained on the same 150 items",
        "",
    ]
    report += table(
        ["Model/comparison", "AUROC or difference", "95% CI"],
        like_for_like_rows,
    )
    report += [
        "",
        "FREE + SelfCheck10 appends only the 10-sample SelfCheck-NLI score to "
        "the eight FREE features. The paired difference is "
        "FREE + SelfCheck10 minus FREE.",
        "",
        f"## Part B - Paired overlap AUROC differences on {N} answered rows",
        "",
    ]
    report += table(
        ["Comparison", "AUROC difference", "95% paired bootstrap CI"],
        [(name, f"{delta:+.4f}", fmt_ci(ci))
         for name, delta, ci in overlap_differences],
    )
    report += [
        "",
        "Single-signal scores are 1 - overlap. FREE variants replace only "
        "`ovl_frac`; model AUROCs use repeat-averaged OOF probabilities.",
        "",
        f"## Part C - FREE and FULL AUROC definitions on {N} rows",
        "",
    ]
    report += table(
        ["Detector", "OOF definition", "AUROC", "95% bootstrap CI",
         "SD across 25 folds"],
        full_rows,
    )
    report += [
        "",
        "Bootstrap resampling is stratified by item ID; each selected ID "
        "retains its five held-out predictions. For fold-mean CIs, the "
        "resampled item multiplicities are applied within each held-out fold.",
        "",
        f"The earlier logged AUROCs were computed on {N} answered rows.",
        "",
    ]
    report.append("")
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(report))
    print("\n".join(report), flush=True)
    print(f"\nWrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
