"""Compare a second annotator with the researcher and judge labels."""
import os
import re

import numpy as np
import pandas as pd


SEED = 42
N_BOOT = 2000
SUPPORTED = ("FULL", "PARTIAL", "NONE", "NA")
CORRECT = ("YES", "PARTIAL", "NO", "NA")
SUPPORTED_ANSWERED = ("FULL", "PARTIAL", "NONE")
CORRECT_ANSWERED = ("YES", "PARTIAL", "NO")
METRICS = ("abstained", "supported", "correct", "hallucinated", "wrong answer")
COMPARISONS = (
    ("annotator 1 vs annotator 2", "a1", "a2"),
    ("annotator 2 vs judge", "a2", "judge"),
    ("annotator 1 vs judge", "a1", "judge"),
)
HEAD_RE = re.compile(r"^=== AUDIT (\d+) \(id=(\d+)\) ===$", re.M)
LABEL_RE = re.compile(r"^LABEL:\s*(.*)$", re.I)
PAIR_RE = re.compile(r"([A-Za-z_]+)\s*=\s*([A-Za-z]*)")
DATASETS = (
    {
        "name": "Tamil",
        "count": 60,
        "annotator2_sheet": os.path.join(
            "data", "labeling", "audit_annotator2", "tamil_filled.txt"),
        "annotator1_scored": os.path.join(
            "data", "labeling", "audit", "audit_scored.parquet"),
        "key": os.path.join(
            "data", "labeling", "audit", "audit_key.parquet"),
    },
    {
        "name": "Tanglish",
        "count": 40,
        "annotator2_sheet": os.path.join(
            "data", "labeling", "audit_annotator2", "tanglish_filled.txt"),
        "annotator1_sheet": os.path.join(
            "data", "labeling_tanglish", "audit", "audit_sheet.txt"),
        "key": os.path.join(
            "data", "labeling_tanglish", "audit", "audit_key.parquet"),
    },
)
OUT_PATH = os.path.join("logs", "step17_second_annotator.md")


def parse_label_line(lines, prefix="a2"):
    label_line = next(
        (line.strip() for line in lines
         if line.strip().upper().startswith("LABEL:")),
        None,
    )
    if label_line is None:
        return None, "missing LABEL line"
    match = LABEL_RE.fullmatch(label_line)
    if not match:
        return None, "malformed LABEL line"
    found_pairs = [
        (key.lower(), value.upper())
        for key, value in PAIR_RE.findall(match.group(1))
    ]
    pairs = dict(found_pairs)
    if len(pairs) != len(found_pairs):
        return None, "duplicate label key"
    if set(pairs) != {"supported", "correct", "abstained"}:
        return None, "LABEL line must contain only supported, correct, abstained"
    missing = [key for key in ("supported", "correct", "abstained")
               if key not in pairs or not pairs[key]]
    if missing:
        return None, f"missing values for: {', '.join(missing)}"

    supported = pairs["supported"]
    correct = pairs["correct"]
    abstained = pairs["abstained"]
    errors = []
    if supported not in SUPPORTED:
        errors.append("illegal supported value")
    if correct not in CORRECT:
        errors.append("illegal correct value")
    if abstained not in ("YES", "NO"):
        errors.append("abstained must be YES or NO")
    if errors:
        return None, "; ".join(errors)
    is_abstained = abstained == "YES"
    if is_abstained and (supported != "NA" or correct != "NA"):
        return None, "abstained=YES requires supported=NA and correct=NA"
    if not is_abstained and (
            supported == "NA" or correct == "NA"):
        return None, "abstained=NO cannot have NA labels"
    return {
        f"{prefix}_supported": supported,
        f"{prefix}_correct": correct,
        f"{prefix}_abstained": is_abstained,
    }, None


def parse_sheet(path):
    with open(path, "r", encoding="utf-8") as file:
        text = file.read()
    matches = list(HEAD_RE.finditer(text))
    blocks = []
    for index, match in enumerate(matches):
        end = (matches[index + 1].start()
               if index + 1 < len(matches) else len(text))
        body = text[match.end():end]
        blocks.append({
            "audit_no": int(match.group(1)),
            "id": int(match.group(2)),
            "lines": body.splitlines(),
        })
    return blocks


def cohen_kappa(human, judge, categories, weighted=False):
    if len(human) == 0:
        return np.nan
    category_index = {value: index for index, value in enumerate(categories)}
    observed = np.zeros((len(categories), len(categories)), dtype=float)
    for h_value, j_value in zip(human, judge):
        if h_value not in category_index or j_value not in category_index:
            raise ValueError("Label not found in kappa category order")
        observed[category_index[h_value], category_index[j_value]] += 1
    n = float(observed.sum())
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / n
    if weighted:
        if len(categories) < 2:
            return np.nan
        weights = np.array([
            [1.0 - abs(i - j) / (len(categories) - 1)
             for j in range(len(categories))]
            for i in range(len(categories))
        ])
        observed_agreement = float((weights * observed).sum() / n)
        expected_agreement = float((weights * expected).sum() / n)
    else:
        observed_agreement = float(np.trace(observed) / n)
        expected_agreement = float(np.trace(expected) / n)
    denominator = 1.0 - expected_agreement
    return ((observed_agreement - expected_agreement) / denominator
            if abs(denominator) > 1e-12 else np.nan)


def raw_agreement(human, judge):
    if len(human) == 0:
        return np.nan
    return float(np.mean(np.asarray(human) == np.asarray(judge)))


def parse_label_sheet(path, dataset_name, expected_count, prefix):
    blocks = parse_sheet(path)
    problems = []
    audit_numbers = [block["audit_no"] for block in blocks]
    duplicates = sorted({
        audit_no for audit_no in audit_numbers
        if audit_numbers.count(audit_no) > 1
    })
    for audit_no in duplicates:
        problems.append(f"audit_no {audit_no}: duplicate block")
    valid_range = set(range(1, expected_count + 1))
    for audit_no in sorted(set(audit_numbers) - valid_range):
        problems.append(f"audit_no {audit_no}: outside expected range")
    for audit_no in sorted(valid_range - set(audit_numbers)):
        problems.append(f"audit_no {audit_no}: missing block")
    if len(blocks) != expected_count and not (
            set(audit_numbers) - valid_range
            or valid_range - set(audit_numbers)):
        problems.append(
            f"audit_no(s) {sorted(audit_numbers)}: expected "
            f"{expected_count} blocks, found {len(blocks)}")

    records = []
    for block in blocks:
        labels, error = parse_label_line(block["lines"], prefix=prefix)
        if error:
            problems.append(f"audit_no {block['audit_no']}: {error}")
            continue
        records.append({
            "audit_no": block["audit_no"],
            "id": block["id"],
            **labels,
        })
    return records, [
        f"{dataset_name}: {problem}" for problem in problems
    ]


def validate_label_columns(frame, dataset_name, prefix, expected_count):
    required = {
        "id", f"{prefix}_supported", f"{prefix}_correct",
        f"{prefix}_abstained",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            f"{dataset_name} data missing columns: {missing}")
    if len(frame) != expected_count:
        raise ValueError(
            f"{dataset_name} data has {len(frame)} rows; "
            f"expected {expected_count}")
    if frame["id"].isna().any():
        raise ValueError(f"{dataset_name} data contains missing IDs")

    supported = frame[f"{prefix}_supported"]
    correct = frame[f"{prefix}_correct"]
    abstained = frame[f"{prefix}_abstained"]
    if not supported.isin(SUPPORTED).all():
        raise ValueError(
            f"{dataset_name} has an invalid {prefix} supported label")
    if not correct.isin(CORRECT).all():
        raise ValueError(
            f"{dataset_name} has an invalid {prefix} correct label")
    if not abstained.map(
            lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError(
            f"{dataset_name} {prefix} abstained values must be boolean")
    abstained = abstained.astype(bool)
    if ((abstained & ((supported != "NA") | (correct != "NA"))).any()
            or ((~abstained)
                & ((supported == "NA") | (correct == "NA"))).any()):
        raise ValueError(
            f"{dataset_name} has inconsistent {prefix} abstention labels")


def validate_id_multiplicities(config, annotator1, annotator2, key):
    def counts(records):
        result = {}
        for record in records:
            item_id = int(record["id"])
            result[item_id] = result.get(item_id, 0) + 1
        return result

    a1_counts = counts(annotator1)
    a2_counts = counts(annotator2)
    key_counts = counts(key)
    all_ids = set(a1_counts) | set(a2_counts) | set(key_counts)
    problems = []
    for item_id in sorted(all_ids):
        multiplicities = (
            a1_counts.get(item_id, 0),
            a2_counts.get(item_id, 0),
            key_counts.get(item_id, 0),
        )
        if len(set(multiplicities)) != 1:
            audit_numbers = sorted(
                record["audit_no"] for record in annotator2
                if int(record["id"]) == item_id
            )
            problems.append(
                f"{config['name']} audit_no(s) {audit_numbers or 'n/a'}: "
                f"id {item_id} occurs {multiplicities[1]} times in "
                "annotator 2, "
                f"{multiplicities[0]} times in annotator 1, and "
                f"{multiplicities[2]} times in the key")
    return problems


def validate_duplicate_id_comparisons(config, annotator1, annotator2, key):
    def labels_by_id(records, prefix):
        grouped = {}
        fields = (
            f"{prefix}_supported", f"{prefix}_correct",
            f"{prefix}_abstained",
        )
        for record in records:
            grouped.setdefault(int(record["id"]), set()).add(
                tuple(record[field] for field in fields))
        return grouped

    a1_labels = labels_by_id(annotator1, "a1")
    a2_labels = labels_by_id(annotator2, "a2")
    judge_labels = labels_by_id(key, "judge")
    problems = []
    for item_id in sorted(a2_labels):
        a2_audit_numbers = sorted(
            record["audit_no"] for record in annotator2
            if int(record["id"]) == item_id
        )
        if len(a2_audit_numbers) < 2:
            continue
        for name, first, second in (
                ("annotator 1 vs annotator 2", a1_labels[item_id],
                 a2_labels[item_id]),
                ("annotator 2 vs judge", a2_labels[item_id],
                 judge_labels[item_id]),
                ("annotator 1 vs judge", a1_labels[item_id],
                 judge_labels[item_id])):
            if len(first) > 1 and len(second) > 1:
                problems.append(
                    f"{config['name']} audit_no(s) {a2_audit_numbers}: "
                    f"id {item_id} cannot be uniquely matched by ID alone "
                    f"for {name}")
    return problems


def load_dataset(config):
    if "annotator1_scored" in config:
        annotator1_frame = pd.read_parquet(config["annotator1_scored"])
        print(
            f"{config['name']} audit_scored.parquet columns: "
            f"{list(annotator1_frame.columns)}",
            flush=True)
        validate_label_columns(
            annotator1_frame, config["name"], "human", config["count"])
        annotator1 = [
            {
                "id": int(row["id"]),
                "a1_supported": str(row["human_supported"]),
                "a1_correct": str(row["human_correct"]),
                "a1_abstained": bool(row["human_abstained"]),
            }
            for _, row in annotator1_frame.iterrows()
        ]
    else:
        annotator1, a1_problems = parse_label_sheet(
            config["annotator1_sheet"], config["name"],
            config["count"], "a1")
        if a1_problems:
            return None, a1_problems

    annotator2, a2_problems = parse_label_sheet(
        config["annotator2_sheet"], config["name"],
        config["count"], "a2")
    if a2_problems:
        return None, a2_problems

    key_frame = pd.read_parquet(config["key"])
    key_required = {
        "id", "stratum", "supported", "correct", "abstained",
    }
    missing = sorted(key_required - set(key_frame.columns))
    if missing:
        raise ValueError(
            f"{config['name']} audit key missing columns: {missing}")
    if len(key_frame) != config["count"]:
        raise ValueError(
            f"{config['name']} audit key has {len(key_frame)} rows; "
            f"expected {config['count']}")
    if key_frame["stratum"].isna().any():
        raise ValueError(f"{config['name']} audit key has missing strata")
    key_labels = key_frame.rename(columns={
        "supported": "judge_supported",
        "correct": "judge_correct",
        "abstained": "judge_abstained",
    })
    validate_label_columns(
        key_labels, config["name"], "judge", config["count"])

    annotator1, annotator2 = list(annotator1), list(annotator2)
    key = [
        {
            "id": int(row["id"]),
            "stratum": str(row["stratum"]),
            "judge_supported": str(row["judge_supported"]),
            "judge_correct": str(row["judge_correct"]),
            "judge_abstained": bool(row["judge_abstained"]),
        }
        for _, row in key_labels.iterrows()
    ]
    problems = validate_id_multiplicities(
        config, annotator1, annotator2, key)
    if problems:
        return None, problems
    problems = validate_duplicate_id_comparisons(
        config, annotator1, annotator2, key)
    if problems:
        return None, problems

    def group_by_id(records):
        grouped = {}
        for record in records:
            grouped.setdefault(int(record["id"]), []).append(record)
        return grouped

    a1_by_id = group_by_id(annotator1)
    a2_by_id = group_by_id(annotator2)
    key_by_id = group_by_id(key)
    records = []
    for item_id in sorted(key_by_id):
        a1_rows = sorted(
            a1_by_id[item_id],
            key=lambda row: (
                row["a1_supported"], row["a1_correct"],
                row["a1_abstained"]))
        a2_rows = sorted(
            a2_by_id[item_id],
            key=lambda row: (
                row["a2_supported"], row["a2_correct"],
                row["a2_abstained"]))
        key_rows = sorted(
            key_by_id[item_id],
            key=lambda row: (
                row["stratum"], row["judge_supported"],
                row["judge_correct"], row["judge_abstained"]))
        for a1_row, a2_row, key_row in zip(a1_rows, a2_rows, key_rows):
            records.append({
                "id": item_id,
                "stratum": key_row["stratum"],
                "a1_supported": a1_row["a1_supported"],
                "a1_correct": a1_row["a1_correct"],
                "a1_abstained": a1_row["a1_abstained"],
                "a2_supported": a2_row["a2_supported"],
                "a2_correct": a2_row["a2_correct"],
                "a2_abstained": a2_row["a2_abstained"],
                "judge_supported": key_row["judge_supported"],
                "judge_correct": key_row["judge_correct"],
                "judge_abstained": key_row["judge_abstained"],
                "dataset": config["name"],
            })
    return pd.DataFrame(records), []


def comparison_data(frame, metric, first, second):
    if metric == "abstained":
        human = frame[f"{first}_abstained"].map(
            {False: "NO", True: "YES"}).tolist()
        judge = frame[f"{second}_abstained"].map(
            {False: "NO", True: "YES"}).tolist()
        return human, judge, ("NO", "YES"), False

    answered = frame[
        ~frame[f"{first}_abstained"] & ~frame[f"{second}_abstained"]]
    if metric == "supported":
        return (
            answered[f"{first}_supported"].tolist(),
            answered[f"{second}_supported"].tolist(),
            SUPPORTED_ANSWERED,
            True,
        )
    if metric == "correct":
        return (
            answered[f"{first}_correct"].tolist(),
            answered[f"{second}_correct"].tolist(),
            CORRECT_ANSWERED,
            True,
        )
    if metric == "hallucinated":
        return (
            answered[f"{first}_supported"].isin(
                ("PARTIAL", "NONE")).astype(int).tolist(),
            answered[f"{second}_supported"].isin(
                ("PARTIAL", "NONE")).astype(int).tolist(),
            (0, 1),
            False,
        )
    if metric == "wrong answer":
        return (
            answered[f"{first}_correct"].eq("NO").astype(int).tolist(),
            answered[f"{second}_correct"].eq("NO").astype(int).tolist(),
            (0, 1),
            False,
        )
    raise ValueError(f"Unknown metric: {metric}")


def stratified_bootstrap_ci(frame, metric, first, second):
    if frame.empty:
        return (np.nan, np.nan), (np.nan, np.nan), (np.nan, np.nan)
    clusters_by_stratum = {}
    for (dataset, _item_id), group in frame.groupby(
            ["dataset", "id"], sort=True, dropna=False):
        stratum_profile = tuple(sorted(group["stratum"].astype(str).unique()))
        clusters_by_stratum.setdefault(
            (dataset, stratum_profile), []).append(group.index.to_numpy())
    rng = np.random.default_rng(SEED)
    agreements = []
    kappas = []
    weighted_kappas = []
    for _ in range(N_BOOT):
        sampled_clusters = []
        for clusters in clusters_by_stratum.values():
            choices = rng.integers(0, len(clusters), size=len(clusters))
            sampled_clusters.extend(clusters[index] for index in choices)
        indices = np.concatenate(sampled_clusters)
        sample = frame.loc[indices]
        human, judge, categories, weighted = comparison_data(
            sample, metric, first, second)
        agreements.append(raw_agreement(human, judge))
        kappas.append(cohen_kappa(human, judge, categories))
        weighted_kappas.append(
            cohen_kappa(human, judge, categories, weighted=True)
            if weighted else np.nan)

    def percentile_ci(values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        return (tuple(np.percentile(values, [2.5, 97.5]))
                if len(values) else (np.nan, np.nan))

    return (percentile_ci(agreements), percentile_ci(kappas),
            percentile_ci(weighted_kappas))


def make_confusion_table(human, judge, categories, first, second):
    table = pd.crosstab(
        pd.Categorical(human, categories=categories),
        pd.Categorical(judge, categories=categories),
        dropna=False,
    ).reindex(index=categories, columns=categories, fill_value=0)
    names = {
        "a1": "Annotator 1",
        "a2": "Annotator 2",
        "judge": "Judge",
    }
    header = f"| {names[first]} \\ {names[second]} | " + " | ".join(
        str(value) for value in categories) + " |"
    separator = "|---|" + "|".join("---:" for _ in categories) + "|"
    lines = [header, separator]
    for category in categories:
        values = [int(table.loc[category, value]) for value in categories]
        lines.append(
            f"| {category} | " + " | ".join(map(str, values)) + " |")
    return "\n".join(lines)


def format_value(value, signed=False):
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def format_ci(value, signed=False):
    low, high = value
    if not np.isfinite(low) or not np.isfinite(high):
        return "n/a"
    return f"[{format_value(low, signed)}, {format_value(high, signed)}]"


def comparison_report(frame, comparison_name, first, second):
    rows = []
    confusion_sections = []
    for metric in METRICS:
        human, judge, categories, weighted = comparison_data(
            frame, metric, first, second)
        agreement = raw_agreement(human, judge)
        kappa = cohen_kappa(human, judge, categories)
        weighted_kappa = (
            cohen_kappa(human, judge, categories, weighted=True)
            if weighted else None)
        agreement_ci, kappa_ci, weighted_ci = stratified_bootstrap_ci(
            frame, metric, first, second)
        rows.append({
            "metric": metric,
            "n": len(human),
            "agreement": agreement,
            "agreement_ci": agreement_ci,
            "kappa": kappa,
            "kappa_ci": kappa_ci,
            "weighted_kappa": weighted_kappa,
            "weighted_ci": weighted_ci,
        })
        confusion_sections.extend([
            f"### {metric}",
            "",
            make_confusion_table(human, judge, categories, first, second),
            "",
        ])

    lines = [
        f"### {comparison_name}",
        "",
        "| Label | n | Raw agreement [95% CI] | Cohen's kappa [95% CI] | "
        "Linear weighted kappa [95% CI] |",
        "|---|---:|---|---|---|",
    ]
    for row in rows:
        weighted = (
            f"{format_value(row['weighted_kappa'], signed=True)} "
            f"{format_ci(row['weighted_ci'], signed=True)}"
            if row["weighted_kappa"] is not None else "n/a"
        )
        lines.append(
            f"| {row['metric']} | {row['n']} | "
            f"{format_value(row['agreement'])} "
            f"{format_ci(row['agreement_ci'])} | "
            f"{format_value(row['kappa'], signed=True)} "
            f"{format_ci(row['kappa_ci'], signed=True)} | "
            f"{weighted} |"
        )
    lines.extend(["", "#### Confusion tables", ""])
    lines.extend(confusion_sections)
    return "\n".join(lines)


def disagreements(frame):
    output = []
    for _, row in frame.iterrows():
        if (
            row["a1_supported"] != row["a2_supported"]
            or row["a1_correct"] != row["a2_correct"]
            or row["a1_abstained"] != row["a2_abstained"]
        ):
            output.append({
                "dataset": row["dataset"],
                "id": int(row["id"]),
                "a1_supported": row["a1_supported"],
                "a1_correct": row["a1_correct"],
                "a1_abstained": row["a1_abstained"],
                "a2_supported": row["a2_supported"],
                "a2_correct": row["a2_correct"],
                "a2_abstained": row["a2_abstained"],
            })
    return output


def build_report(frames):
    combined = pd.concat(frames, ignore_index=True)
    groups = [
        ("Tamil", combined[combined["dataset"] == "Tamil"]),
        ("Tanglish", combined[combined["dataset"] == "Tanglish"]),
        ("Combined", combined),
    ]
    lines = [
        "# Second annotator agreement",
        "",
        f"- Bootstrap: {N_BOOT} stratified resamples, seed {SEED}.",
        "- Supported and correct use jointly non-abstained pairs; their "
        "linear weighted kappas are shown alongside unweighted Cohen's "
        "kappa. Abstained uses all items. Hallucinated and wrong answer use "
        "jointly non-abstained pairs.",
        "- Bootstrap resampling is clustered by item ID and stratified "
        "within dataset and source-stratum profile.",
        "",
    ]
    for group_name, group in groups:
        lines.extend([f"## {group_name} ({len(group)} items)", ""])
        for comparison_name, first, second in COMPARISONS:
            lines.append(comparison_report(
                group, comparison_name, first, second))
            lines.append("")

    disagree = disagreements(combined)
    lines.extend([
        "## Annotator 1 vs annotator 2 disagreements",
        "",
        f"{len(disagree)} of {len(combined)} items differ on one or more "
        "labels. Only dataset, IDs, and labels are listed.",
        "",
        "| Dataset | ID | A1 supported | A1 correct | A1 abstained | "
        "A2 supported | A2 correct | A2 abstained |",
        "|---|---:|---|---|---|---|---|---|",
    ])
    for row in disagree:
        lines.append(
            f"| {row['dataset']} | {row['id']} | {row['a1_supported']} | "
            f"{row['a1_correct']} | {row['a1_abstained']} | "
            f"{row['a2_supported']} | {row['a2_correct']} | "
            f"{row['a2_abstained']} |"
        )
    lines.append("")
    return "\n".join(lines), disagree


def main():
    frames = []
    problems = []
    for config in DATASETS:
        frame, dataset_problems = load_dataset(config)
        problems.extend(dataset_problems)
        if frame is not None:
            frames.append(frame)
    if problems:
        print("Validation problems:")
        for problem in problems:
            print(f"- {problem}")
        return
    report, disagree = build_report(frames)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as file:
        file.write(report)
    print(report)
    print(f"Saved report: {OUT_PATH}")


if __name__ == "__main__":
    main()
