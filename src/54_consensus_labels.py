"""Build adjudicated consensus labels and evaluate them against judges and detectors."""
import importlib.util
import os
import re
import sys

import numpy as np
import pandas as pd
from joblib import load
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEED = 42
N_BOOT = 2000
MIN_CLASS_COUNT = 5
SUPPORTED = ("FULL", "PARTIAL", "NONE", "NA")
CORRECT = ("YES", "PARTIAL", "NO", "NA")
SUPPORTED_ANSWERED = ("FULL", "PARTIAL", "NONE")
CORRECT_ANSWERED = ("YES", "PARTIAL", "NO")
FREE_FEATS = [
    "top1_score", "score_margin",
    "greedy_mean_logprob", "greedy_min_logprob", "greedy_n_tokens",
    "truncated", "ovl_frac", "ans_n_words",
]

ADJ_PATH = os.path.join(
    "data", "labeling", "adjudication", "adjudication_sheet.txt")
PARQUET_OUT = os.path.join(
    "data", "labeling", "consensus_labels.parquet")
REPORT_OUT = os.path.join("logs", "step18_consensus.md")
TAMIL_LABELS_PATH = os.path.join(
    "data", "processed", "labels_judge1.parquet")
TAMIL_FEATURES_PATH = os.path.join(
    "data", "processed", "detector_features.parquet")
TAN_LABELS_PATH = os.path.join(
    "data", "processed", "labels_tanglish_judge1.parquet")
TAN_GENERATIONS_PATH = os.path.join(
    "data", "processed", "tanglish_generations.jsonl")
DETECTOR_PATH = os.path.join("models", "free_detector.joblib")

HEAD_RE = re.compile(
    r"^=== ADJ (\d+) \((Tamil|Tanglish) id=(\d+)"
    r"(?:\s+variant=(mixed|roman))?\) ===$",
    re.M,
)
PAIR_RE = re.compile(r"([A-Za-z_]+)\s*=\s*([A-Za-z]*)")


def load_second_annotator_module():
    spec = importlib.util.spec_from_file_location(
        "score_second_annotator",
        os.path.join("src", "52_score_second_annotator.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_adjudication(path):
    with open(path, "r", encoding="utf-8") as file:
        text = file.read()
    matches = list(HEAD_RE.finditer(text))
    problems = []
    if len(matches) != 46:
        problems.append(
            f"adjudication sheet has {len(matches)} blocks; expected 46")

    audit_numbers = [int(match.group(1)) for match in matches]
    expected_numbers = set(range(1, 47))
    for audit_no in sorted(set(audit_numbers) - expected_numbers):
        problems.append(f"audit_no {audit_no}: outside expected range")
    for audit_no in sorted(expected_numbers - set(audit_numbers)):
        problems.append(f"audit_no {audit_no}: missing block")
    duplicates = sorted({
        audit_no for audit_no in audit_numbers
        if audit_numbers.count(audit_no) > 1
    })
    for audit_no in duplicates:
        problems.append(f"audit_no {audit_no}: duplicate block")

    records = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        lines = text[match.end():end].splitlines()
        record = {
            "audit_no": int(match.group(1)),
            "dataset": match.group(2),
            "id": int(match.group(3)),
            "variant": match.group(4),
        }
        for prefix in ("A1", "A2", "FINAL"):
            label_line = next(
                (line.strip() for line in lines
                 if line.strip().upper().startswith(prefix + ":")),
                None,
            )
            if label_line is None:
                problems.append(
                    f"{prefix} audit_no {record['audit_no']}: missing label")
                continue
            found = [
                (key.lower(), value.upper())
                for key, value in PAIR_RE.findall(label_line.split(":", 1)[1])
            ]
            pairs = dict(found)
            if len(pairs) != len(found):
                problems.append(
                    f"{prefix} audit_no {record['audit_no']}: duplicate label key")
                continue
            if set(pairs) != {"supported", "correct", "abstained"}:
                problems.append(
                    f"{prefix} audit_no {record['audit_no']}: "
                    "label keys must be supported, correct, abstained")
                continue
            if any(not pairs[key] for key in pairs):
                problems.append(
                    f"{prefix} audit_no {record['audit_no']}: missing label value")
                continue
            supported = pairs["supported"]
            correct = pairs["correct"]
            abstained = pairs["abstained"]
            if supported not in SUPPORTED:
                problems.append(
                    f"{prefix} audit_no {record['audit_no']}: "
                    f"illegal supported={supported}")
            if correct not in CORRECT:
                problems.append(
                    f"{prefix} audit_no {record['audit_no']}: "
                    f"illegal correct={correct}")
            if abstained not in ("YES", "NO"):
                problems.append(
                    f"{prefix} audit_no {record['audit_no']}: "
                    f"illegal abstained={abstained}")
            else:
                is_abstained = abstained == "YES"
                if is_abstained and (
                        supported != "NA" or correct != "NA"):
                    problems.append(
                        f"{prefix} audit_no {record['audit_no']}: "
                        "abstained=YES requires supported=NA and correct=NA")
                if not is_abstained and (
                        supported == "NA" or correct == "NA"):
                    problems.append(
                        f"{prefix} audit_no {record['audit_no']}: "
                        "abstained=NO cannot have NA labels")
            record[f"{prefix.lower()}_supported"] = supported
            record[f"{prefix.lower()}_correct"] = correct
            record[f"{prefix.lower()}_abstained"] = abstained == "YES"
        records.append(record)
    return records, problems


def attach_tanglish_variants(frame, key_path):
    key = pd.read_parquet(key_path)
    required = {
        "id", "variant", "stratum", "supported", "correct", "abstained",
    }
    missing = sorted(required - set(key.columns))
    if missing:
        raise ValueError(
            f"Tanglish audit key missing columns: {missing}")
    if key.duplicated(["id", "variant"]).any():
        raise ValueError("Tanglish audit key has duplicate (id, variant) rows")

    variant_by_occurrence = {}
    for item_id, group in key.groupby("id", sort=True):
        ordered = group.sort_values(
            ["stratum", "supported", "correct", "abstained"],
            kind="mergesort",
        )
        for occurrence, variant in enumerate(ordered["variant"].astype(str)):
            variant_by_occurrence[(int(item_id), occurrence)] = variant

    frame = frame.copy()
    frame["variant"] = None
    for item_id, indices in frame.groupby("id", sort=True).groups.items():
        ordered_indices = list(indices)
        for occurrence, index in enumerate(ordered_indices):
            mapping_key = (int(item_id), occurrence)
            if mapping_key not in variant_by_occurrence:
                raise ValueError(
                    f"Tanglish audit key cannot map id {int(item_id)} "
                    f"occurrence {occurrence}")
            frame.at[index, "variant"] = variant_by_occurrence[mapping_key]
    if frame["variant"].isna().any():
        raise ValueError("Tanglish audit rows could not be assigned variants")
    return frame


def item_key(dataset, item_id, variant=None):
    if dataset == "Tamil":
        return dataset, int(item_id)
    if variant not in ("mixed", "roman"):
        raise ValueError(
            f"Tanglish id {int(item_id)} has no valid variant")
    return dataset, int(item_id), str(variant)


def add_adjudication_variants(records, base):
    problems = []
    for record in records:
        if record["dataset"] != "Tanglish":
            record["variant"] = None
            continue
        candidates = base[
            (base["dataset"] == "Tanglish")
            & (base["id"].astype(int) == record["id"])
        ]
        if record["variant"] is not None:
            if record["variant"] not in ("mixed", "roman"):
                problems.append(
                    f"adjudication audit_no {record['audit_no']}: "
                    "invalid Tanglish variant")
                continue
            candidates = candidates[
                candidates["variant"] == record["variant"]]
        for source in ("a1", "a2"):
            for label in ("supported", "correct"):
                candidates = candidates[
                    candidates[f"{source}_{label}"]
                    == record[f"{source}_{label}"]]
            candidates = candidates[
                candidates[f"{source}_abstained"]
                == record[f"{source}_abstained"]]
        if len(candidates) != 1:
            problems.append(
                f"adjudication audit_no {record['audit_no']}: "
                "A1/A2 labels do not uniquely identify the Tanglish variant")
        else:
            record["variant"] = str(candidates.iloc[0]["variant"])
    return problems


def make_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, random_state=SEED)),
    ])


def cohen_kappa(first, second, categories, weighted=False):
    first = np.asarray(first)
    second = np.asarray(second)
    if len(first) == 0:
        return np.nan
    index = {value: position for position, value in enumerate(categories)}
    observed = np.zeros((len(categories), len(categories)), dtype=float)
    for left, right in zip(first, second):
        observed[index[left], index[right]] += 1
    n = float(observed.sum())
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / n
    if weighted:
        weights = np.array([
            [1.0 - abs(i - j) / (len(categories) - 1)
             for j in range(len(categories))]
            for i in range(len(categories))
        ]) if len(categories) > 1 else np.ones((1, 1))
        agreement = float((weights * observed).sum() / n)
        chance = float((weights * expected).sum() / n)
    else:
        agreement = float(np.trace(observed) / n)
        chance = float(np.trace(expected) / n)
    denominator = 1.0 - chance
    return (agreement - chance) / denominator if abs(denominator) > 1e-12 else np.nan


def raw_agreement(first, second):
    first = np.asarray(first)
    second = np.asarray(second)
    return float(np.mean(first == second)) if len(first) else np.nan


def metric_values(frame, metric, first, second):
    if metric == "abstained":
        left = frame[f"{first}_abstained"].map({False: "NO", True: "YES"}).to_numpy()
        right = frame[f"{second}_abstained"].map({False: "NO", True: "YES"}).to_numpy()
        return left, right, ("NO", "YES"), False
    answered = frame[
        ~frame[f"{first}_abstained"] & ~frame[f"{second}_abstained"]
    ]
    if metric == "supported":
        return (
            answered[f"{first}_supported"].to_numpy(),
            answered[f"{second}_supported"].to_numpy(),
            SUPPORTED_ANSWERED,
            True,
        )
    if metric == "correct":
        return (
            answered[f"{first}_correct"].to_numpy(),
            answered[f"{second}_correct"].to_numpy(),
            CORRECT_ANSWERED,
            True,
        )
    if metric == "hallucinated":
        left = answered[f"{first}_supported"].isin(("PARTIAL", "NONE")).astype(int).to_numpy()
        right = answered[f"{second}_supported"].isin(("PARTIAL", "NONE")).astype(int).to_numpy()
        return left, right, (0, 1), False
    if metric == "wrong answer":
        left = answered[f"{first}_correct"].eq("NO").astype(int).to_numpy()
        right = answered[f"{second}_correct"].eq("NO").astype(int).to_numpy()
        return left, right, (0, 1), False
    raise ValueError(f"Unknown metric: {metric}")


def agreement_metrics(frame, metric, first, second):
    left, right, categories, weighted = metric_values(
        frame, metric, first, second)
    point_agreement = raw_agreement(left, right)
    point_kappa = cohen_kappa(left, right, categories)
    point_weighted = (
        cohen_kappa(left, right, categories, weighted=True)
        if weighted else np.nan)

    rng = np.random.default_rng(SEED)
    agreement_values = []
    kappa_values = []
    weighted_values = []
    datasets = sorted(frame["dataset"].unique())
    for _ in range(N_BOOT):
        indices = []
        for dataset in datasets:
            dataset_frame = frame[frame["dataset"] == dataset]
            positions = dataset_frame.index.to_numpy()
            choices = rng.integers(0, len(positions), size=len(positions))
            indices.extend(positions[choices])
        sample = frame.loc[np.asarray(indices)]
        sample_left, sample_right, sample_categories, sample_weighted = (
            metric_values(sample, metric, first, second))
        agreement_values.append(raw_agreement(sample_left, sample_right))
        kappa_values.append(
            cohen_kappa(sample_left, sample_right, sample_categories))
        weighted_values.append(
            cohen_kappa(
                sample_left, sample_right, sample_categories, weighted=True)
            if sample_weighted else np.nan)

    def percentile(values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        return (
            tuple(np.percentile(values, [2.5, 97.5]))
            if len(values) else (np.nan, np.nan))

    return {
        "n": len(left),
        "agreement": point_agreement,
        "agreement_ci": percentile(agreement_values),
        "kappa": point_kappa,
        "kappa_ci": percentile(kappa_values),
        "weighted_kappa": point_weighted,
        "weighted_ci": percentile(weighted_values),
    }


def format_value(value, signed=False):
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def format_ci(values, signed=False):
    low, high = values
    if not np.isfinite(low) or not np.isfinite(high):
        return "n/a"
    return (
        f"[{format_value(low, signed)}, {format_value(high, signed)}]")


def bootstrap_auc_ci(y, scores):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    positives = np.flatnonzero(y == 1)
    negatives = np.flatnonzero(y == 0)
    if min(len(positives), len(negatives)) < MIN_CLASS_COUNT:
        return None
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(N_BOOT):
        indices = np.concatenate([
            rng.choice(negatives, size=len(negatives), replace=True),
            rng.choice(positives, size=len(positives), replace=True),
        ])
        values.append(roc_auc_score(y[indices], scores[indices]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def detector_metrics(frame, scores, threshold, target_name, source_name):
    frame = frame.copy()
    frame["score"] = np.asarray(scores, dtype=float)
    if target_name == "hallucinated":
        y = frame[f"{source_name}_supported"].isin(
            ("PARTIAL", "NONE")).to_numpy(dtype=int)
    else:
        y = frame[f"{source_name}_correct"].eq("NO").to_numpy(dtype=int)
    n = len(y)
    positives = int(y.sum())
    negatives = n - positives
    if min(positives, negatives) < MIN_CLASS_COUNT:
        auc_text = "not computed"
        ci = None
    else:
        auc = roc_auc_score(y, frame["score"].to_numpy(dtype=float))
        ci = bootstrap_auc_ci(y, frame["score"].to_numpy(dtype=float))
        auc_text = f"{auc:.4f}"
    predictions = (frame["score"].to_numpy(dtype=float) >= threshold).astype(int)
    balanced = (
        balanced_accuracy_score(y, predictions)
        if len(np.unique(y)) == 2 else np.nan)
    return {
        "n": n,
        "positives": positives,
        "auc": auc_text,
        "ci": ci,
        "balanced": balanced,
    }


def read_tanglish_feature_rows():
    import json
    records = []
    with open(TAN_GENERATIONS_PATH, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))
    rows = []
    for record in records:
        required = ("id", "variant", *FREE_FEATS)
        missing = [name for name in required if name not in record]
        if missing:
            raise ValueError(
                f"Tanglish generation missing fields: {missing}")
        row = {"id": int(record["id"]), "variant": str(record["variant"])}
        row.update({name: record[name] for name in FREE_FEATS})
        rows.append(row)
    frame = pd.DataFrame(rows)
    for name in FREE_FEATS:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    if not np.isfinite(frame[FREE_FEATS].to_numpy(dtype=float)).all():
        raise ValueError("Tanglish generation features contain invalid values")
    if frame.duplicated(["id", "variant"]).any():
        raise ValueError("Tanglish generation features contain duplicate id/variant")
    return frame


def load_saved_detector():
    bundle = load(DETECTOR_PATH)
    if not isinstance(bundle, dict):
        raise ValueError("Saved detector artifact must be a dictionary")
    required = {"model", "feature_names", "threshold"}
    missing = sorted(required - set(bundle))
    if missing:
        raise ValueError(
            f"Saved detector artifact missing keys: {missing}")
    if list(bundle["feature_names"]) != FREE_FEATS:
        raise ValueError("Saved detector feature order is unexpected")
    threshold = float(bundle["threshold"])
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Saved detector threshold is invalid")
    return bundle["model"], threshold


def add_label_flags(frame):
    for source in ("a1", "a2", "final", "consensus", "judge"):
        frame[f"{source}_hallucinated"] = (
            frame[f"{source}_supported"].isin(("PARTIAL", "NONE")).astype(bool))
        frame[f"{source}_wrong_answer"] = (
            frame[f"{source}_correct"].eq("NO").astype(bool))
    return frame


def format_detector_cell(result):
    if result["auc"] == "not computed":
        auc = "not computed"
    else:
        auc = (
            f"{result['auc']} {format_ci(result['ci'])}"
            if result["ci"] is not None else result["auc"])
    balanced = (
        f"{result['balanced']:.4f}"
        if np.isfinite(result["balanced"]) else "not computed")
    return result["n"], result["positives"], auc, balanced


def main():
    second_annotator = load_second_annotator_module()
    frames = []
    load_problems = []
    for config in second_annotator.DATASETS:
        frame, problems = second_annotator.load_dataset(config)
        load_problems.extend(problems)
        if frame is not None:
            frames.append(frame)
    if load_problems:
        print("Validation problems:")
        for problem in load_problems:
            print(f"- {problem}")
        return

    final_records, adjudication_problems = parse_adjudication(ADJ_PATH)
    if adjudication_problems:
        print("Validation problems:")
        for problem in adjudication_problems:
            print(f"- {problem}")
        return

    base = pd.concat(frames, ignore_index=True)
    base["variant"] = None
    for config in second_annotator.DATASETS:
        if config["name"] == "Tanglish":
            dataset_mask = base["dataset"] == "Tanglish"
            tanglish = attach_tanglish_variants(
                base.loc[dataset_mask].drop(columns="variant"),
                config["key"],
            )
            base.loc[dataset_mask, "variant"] = tanglish["variant"].to_numpy()
            break
    variant_problems = add_adjudication_variants(final_records, base)
    if variant_problems:
        adjudication_problems.extend(variant_problems)

    print(
        "Join logic: Tamil uses (dataset, id). Tanglish output uses "
        "(dataset, id, variant); repeated Tanglish IDs are assigned variants "
        "by the same label-sort tie-break used in src/52. The annotation "
        "block headers contain IDs but no variant.",
        flush=True,
    )
    print("Annotation item counts and disagreement coverage:")
    disagreement_keys = set()
    adjudication_keys = set()
    for record in final_records:
        try:
            adjudication_keys.add(item_key(
                record["dataset"], record["id"], record["variant"]))
        except ValueError:
            continue

    for dataset in ("Tamil", "Tanglish"):
        group = base[base["dataset"] == dataset]
        a1_count = len(group)
        a2_count = len(group)
        adj_count = sum(
            record["dataset"] == dataset for record in final_records)
        differs = (
            group["a1_supported"].ne(group["a2_supported"])
            | group["a1_correct"].ne(group["a2_correct"])
            | group["a1_abstained"].ne(group["a2_abstained"])
        )
        disagreements = group[differs]
        dataset_keys = {
            item_key(row["dataset"], row["id"], row.get("variant"))
            for _, row in disagreements.iterrows()
        }
        disagreement_keys.update(dataset_keys)
        missing_keys = dataset_keys - adjudication_keys
        print(
            f"- {dataset}: A1={a1_count}, A2={a2_count}, "
            f"adjudication={adj_count}, disagreements={len(disagreements)}, "
            f"disagreements absent from adjudication={len(missing_keys)}",
            flush=True,
        )

    assert sum(key[0] == "Tamil" for key in disagreement_keys) == 33, (
        "Expected 33 Tamil disagreements")
    assert sum(key[0] == "Tanglish" for key in disagreement_keys) == 13, (
        "Expected 13 Tanglish disagreements")
    assert len(disagreement_keys) == 46, "Expected 46 total disagreements"
    assert disagreement_keys == adjudication_keys, (
        "Adjudication items must exactly match A1/A2 disagreements")

    if adjudication_problems:
        print("Validation problems:")
        for problem in adjudication_problems:
            print(f"- {problem}")
        raise ValueError(
            "Invalid adjudication labels; consensus outputs were not written")

    adjudication = pd.DataFrame(final_records)
    final_columns = adjudication[
        ["dataset", "id", "final_supported", "final_correct",
         "final_abstained"]
    ].rename(columns={
        "final_supported": "final_supported",
        "final_correct": "final_correct",
        "final_abstained": "final_abstained",
    })
    base["join_variant"] = base["variant"].fillna("")
    final_columns["join_variant"] = adjudication["variant"].fillna("")
    consensus = base.merge(
        final_columns, on=["dataset", "id", "join_variant"],
        how="left", validate="one_to_one")

    consensus_labels = []
    agreed = 0
    for _, row in consensus.iterrows():
        a1_fields = (
            row["a1_supported"], row["a1_correct"], bool(row["a1_abstained"]))
        a2_fields = (
            row["a2_supported"], row["a2_correct"], bool(row["a2_abstained"]))
        if a1_fields == a2_fields:
            agreed += 1
            consensus_labels.append((
                row["a1_supported"], row["a1_correct"], bool(row["a1_abstained"])))
        else:
            consensus_labels.append((
                row["final_supported"], row["final_correct"],
                bool(row["final_abstained"])))
    consensus[["consensus_supported", "consensus_correct",
               "consensus_abstained"]] = pd.DataFrame(
        consensus_labels, index=consensus.index)

    adjudicated = len(consensus) - agreed
    final_equals_a1 = 0
    final_equals_a2 = 0
    final_equals_neither = 0
    for _, row in consensus.iterrows():
        if (
                row["a1_supported"] == row["a2_supported"]
                and row["a1_correct"] == row["a2_correct"]
                and row["a1_abstained"] == row["a2_abstained"]):
            continue
        final_fields = (
            row["final_supported"], row["final_correct"],
            bool(row["final_abstained"]))
        a1_fields = (
            row["a1_supported"], row["a1_correct"], bool(row["a1_abstained"]))
        a2_fields = (
            row["a2_supported"], row["a2_correct"], bool(row["a2_abstained"]))
        if final_fields == a1_fields:
            final_equals_a1 += 1
        elif final_fields == a2_fields:
            final_equals_a2 += 1
        else:
            final_equals_neither += 1

    consensus = add_label_flags(consensus)
    output_columns = [
        "dataset", "id", "variant", "stratum",
        "a1_supported", "a1_correct", "a1_abstained",
        "a2_supported", "a2_correct", "a2_abstained",
        "final_supported", "final_correct", "final_abstained",
        "consensus_supported", "consensus_correct", "consensus_abstained",
        "judge_supported", "judge_correct", "judge_abstained",
    ]
    for source in ("a1", "a2", "final", "consensus", "judge"):
        output_columns.extend([
            f"{source}_hallucinated", f"{source}_wrong_answer"])
    report = [
        "# Step 18 - Consensus labels",
        "",
        f"- Adjudication validation: 46 items; seed: {SEED}.",
        f"- Bootstrap: {N_BOOT} resamples.",
        "- Consensus parquet was not written, as requested.",
        "",
        "## Consensus construction",
        "",
        "| Dataset | Items | Adjudicated | FINAL = A1 | FINAL = A2 | "
        "FINAL = neither |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dataset in ("Tamil", "Tanglish"):
        group = consensus[consensus["dataset"] == dataset]
        group_agreed = sum(
            (row["a1_supported"], row["a1_correct"], bool(row["a1_abstained"]))
            == (row["a2_supported"], row["a2_correct"], bool(row["a2_abstained"]))
            for _, row in group.iterrows())
        count_adjudicated = len(group) - group_agreed
        equals_a1 = equals_a2 = equals_neither = 0
        for _, row in group.iterrows():
            a1_fields = (
                row["a1_supported"], row["a1_correct"], bool(row["a1_abstained"]))
            a2_fields = (
                row["a2_supported"], row["a2_correct"], bool(row["a2_abstained"]))
            if a1_fields == a2_fields:
                continue
            final_fields = (
                row["final_supported"], row["final_correct"],
                bool(row["final_abstained"]))
            if final_fields == a1_fields:
                equals_a1 += 1
            elif final_fields == a2_fields:
                equals_a2 += 1
            else:
                equals_neither += 1
        report.append(
            f"| {dataset} | {len(group)} | {count_adjudicated} | "
            f"{equals_a1} | {equals_a2} | {equals_neither} |")
    report.append(
        f"| Combined | {len(consensus)} | {adjudicated} | "
        f"{final_equals_a1} | {final_equals_a2} | {final_equals_neither} |")

    report.extend([
        "",
        "## Judge versus consensus",
        "",
        "| Dataset | Label | answered n | Raw agreement [95% CI] | "
        "Cohen kappa [95% CI] | Linear weighted kappa [95% CI] |",
        "|---|---|---:|---|---|---|",
    ])
    groups = [
        ("Tamil", consensus[consensus["dataset"] == "Tamil"]),
        ("Tanglish", consensus[consensus["dataset"] == "Tanglish"]),
        ("Combined", consensus),
    ]
    for group_name, group in groups:
        for metric in ("abstained", "supported", "correct",
                       "hallucinated", "wrong answer"):
            result = agreement_metrics(
                group, metric, "consensus", "judge")
            weighted = (
                f"{format_value(result['weighted_kappa'], True)} "
                f"{format_ci(result['weighted_ci'], True)}"
                if metric in ("supported", "correct")
                else "n/a")
            report.append(
                f"| {group_name} | {metric} | {result['n']} | "
                f"{format_value(result['agreement'])} "
                f"{format_ci(result['agreement_ci'])} | "
                f"{format_value(result['kappa'], True)} "
                f"{format_ci(result['kappa_ci'], True)} | {weighted} |")

    report.extend([
        "",
        "### Hallucination rates on the same jointly answered items",
        "",
        "| Dataset | n | A1 | A2 | Consensus | Judge |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for group_name, group in groups:
        jointly_answered = group[
            ~group["a1_abstained"] & ~group["a2_abstained"]
        & ~group["consensus_abstained"] & ~group["judge_abstained"]]
        rates = []
        for source in ("a1", "a2", "consensus", "judge"):
            rate = (
                jointly_answered[f"{source}_supported"].isin(
                    ("PARTIAL", "NONE")).mean()
                if len(jointly_answered) else np.nan)
            rates.append(
                f"{rate:.4f}" if np.isfinite(rate) else "n/a")
        report.append(
            f"| {group_name} | {len(jointly_answered)} | "
            + " | ".join(rates) + " |")

    report.extend([
        "",
        "## Detector evaluation",
        "",
        "FREE features use the repository feature order. AUROC confidence "
        "intervals use 2000 stratified resamples, seed 42.",
        "",
    ])

    bundle_model, saved_threshold = load_saved_detector()

    tamil_labels = pd.read_parquet(TAMIL_LABELS_PATH)
    tamil_features = pd.read_parquet(TAMIL_FEATURES_PATH)
    tamil_required = {"id", "abstained", "supported", "correct"}
    missing = sorted(tamil_required - set(tamil_labels.columns))
    if missing:
        raise ValueError(f"Tamil labels missing columns: {missing}")
    if not set(FREE_FEATS).issubset(tamil_features.columns):
        raise ValueError("Tamil detector features are missing FREE columns")
    tamil_audit_ids = set(
        consensus.loc[consensus["dataset"] == "Tamil", "id"].astype(int))
    training = tamil_labels[
        ~tamil_labels["abstained"]
        & ~tamil_labels["id"].astype(int).isin(tamil_audit_ids)
    ].copy()
    training = training.merge(
        tamil_features[["id", *FREE_FEATS]],
        on="id", how="left", validate="one_to_one",
        suffixes=("_label", ""))
    if not np.isfinite(training[FREE_FEATS].to_numpy(dtype=float)).all():
        raise ValueError("Tamil training features contain invalid values")

    tamil_audit_features = tamil_features[
        tamil_features["id"].astype(int).isin(tamil_audit_ids)
    ].copy()
    tamil_audit = consensus[consensus["dataset"] == "Tamil"].merge(
        tamil_audit_features[["id", *FREE_FEATS]],
        on="id", how="left", validate="one_to_one")
    tamil_feature_ok = np.isfinite(
        tamil_audit[FREE_FEATS].to_numpy(dtype=float)).all(axis=1)

    tanglish_feature_rows = read_tanglish_feature_rows()
    tanglish_audit = consensus[
        consensus["dataset"] == "Tanglish"
    ].merge(
        tanglish_feature_rows, on=["id", "variant"],
        how="left", validate="one_to_one")
    if tanglish_audit[FREE_FEATS].isna().any().any():
        raise ValueError("Tanglish audit rows have missing generation features")

    for target in ("hallucinated", "wrong answer"):
        report.extend([
            f"### Tamil audit - target: {target}",
            "",
            "| Label source | n | positives | AUROC [95% CI] | "
            "Balanced accuracy at saved threshold |",
            "|---|---:|---:|---|---:|",
        ])
        target_column = "T1" if target == "hallucinated" else "T4"
        if target == "hallucinated":
            training[target_column] = training["supported"].isin(
                ("PARTIAL", "NONE")).astype(int)
        else:
            training[target_column] = training["correct"].eq("NO").astype(int)
        if len(training[target_column].unique()) != 2:
            raise ValueError(
                f"Tamil training data lacks two classes for {target}")
        model = make_pipeline()
        model.fit(
            training[FREE_FEATS],
            training[target_column].to_numpy(dtype=int))
        scores = np.full(len(tamil_audit), np.nan, dtype=float)
        if tamil_feature_ok.any():
            scores[tamil_feature_ok] = model.predict_proba(
                tamil_audit.loc[tamil_feature_ok, FREE_FEATS])[:, 1]
        for source in ("a1", "a2", "consensus", "judge"):
            frame = tamil_audit[
                ~tamil_audit[f"{source}_abstained"] & tamil_feature_ok
            ].copy()
            source_scores = scores[frame.index.to_numpy()]
            result = detector_metrics(
                frame, source_scores, saved_threshold,
                target, source)
            n, positives, auc, balanced = format_detector_cell(result)
            report.append(
                f"| {source.upper()} | {n} | {positives} | {auc} | "
                f"{balanced} |")

    all_tanglish_ids = set(
        tanglish_feature_rows["id"].astype(int).unique())
    tanglish_training_labels = pd.read_parquet(TAMIL_LABELS_PATH)
    tanglish_training_features = pd.read_parquet(TAMIL_FEATURES_PATH)
    tanglish_training = tanglish_training_labels[
        ~tanglish_training_labels["abstained"]
    ].copy()
    tanglish_training = tanglish_training.merge(
        tanglish_training_features[["id", *FREE_FEATS]],
        on="id", how="left", validate="one_to_one",
        suffixes=("_label", ""))
    tanglish_training = tanglish_training[
        ~tanglish_training["id"].astype(int).isin(all_tanglish_ids)
    ].copy()
    tanglish_training["target"] = tanglish_training["supported"].isin(
        ("PARTIAL", "NONE")).astype(int)
    if len(tanglish_training["target"].unique()) != 2:
        raise ValueError(
            "Leakage-free Tamil training data lacks two hallucination classes")
    leakage_model = make_pipeline()
    leakage_model.fit(
        tanglish_training[FREE_FEATS],
        tanglish_training["target"].to_numpy(dtype=int))

    saved_scores = bundle_model.predict_proba(
        tanglish_audit[FREE_FEATS])[:, 1]
    leakage_scores = leakage_model.predict_proba(
        tanglish_audit[FREE_FEATS])[:, 1]

    for detector_name, scores in (
            ("Saved FREE detector", saved_scores),
            ("Leakage-free FREE detector", leakage_scores)):
        report.extend([
            f"### Tanglish audit - {detector_name}",
            "",
            "| Target | Label source | n | positives | AUROC [95% CI] | "
            "Balanced accuracy at saved threshold |",
            "|---|---|---:|---:|---|---:|",
        ])
        for target in ("hallucinated", "wrong answer"):
            for source in ("a1", "a2", "consensus", "judge"):
                frame = tanglish_audit[
                    ~tanglish_audit[f"{source}_abstained"]].copy()
                source_scores = scores[
                    tanglish_audit.index.isin(frame.index)]
                result = detector_metrics(
                    frame, source_scores, saved_threshold,
                    target, source)
                n, positives, auc, balanced = format_detector_cell(result)
                report.append(
                    f"| {target} | {source.upper()} | {n} | {positives} | "
                    f"{auc} | {balanced} |")

    report.extend([
        "",
    ])
    report_text = "\n".join(report)
    os.makedirs(os.path.dirname(REPORT_OUT), exist_ok=True)
    with open(REPORT_OUT, "w", encoding="utf-8") as file:
        file.write(report_text)
    print(report_text)
    print(f"Saved report: {REPORT_OUT}")


if __name__ == "__main__":
    main()
