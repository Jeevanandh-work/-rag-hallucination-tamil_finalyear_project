"""Score the Tanglish blind audit against judge labels (CPU-only)."""
import os
import re

import numpy as np
import pandas as pd


SHEET_PATH = os.path.join(
    "data", "labeling_tanglish", "audit", "audit_sheet.txt")
KEY_PATH = os.path.join(
    "data", "labeling_tanglish", "audit", "audit_key.parquet")
OUT_PATH = os.path.join("logs", "step9_tanglish_audit.md")

EXPECTED_N = 40
SEED = 42
N_BOOT = 2000
MIN_VARIANT_N = 10
HEAD_RE = re.compile(r"^=== AUDIT (\d+) \(id=(\d+)\) ===$", re.M)
LABEL_RE = re.compile(r"^LABEL:\s*(.*)$", re.I)
PAIR_RE = re.compile(r"([A-Za-z_]+)\s*=\s*([A-Za-z]*)")
SUPPORTED = ("FULL", "PARTIAL", "NONE", "NA")
CORRECT = ("YES", "PARTIAL", "NO", "NA")
SUPPORTED_ANSWERED = ("FULL", "PARTIAL", "NONE")
CORRECT_ANSWERED = ("YES", "PARTIAL", "NO")


def parse_label_line(lines):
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
    pairs = {
        key.lower(): value.upper()
        for key, value in PAIR_RE.findall(match.group(1))
    }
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
        "human_supported": supported,
        "human_correct": correct,
        "human_abstained": is_abstained,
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


def validate_and_join():
    if not os.path.exists(SHEET_PATH):
        raise FileNotFoundError(f"Missing audit sheet: {SHEET_PATH}")
    if not os.path.exists(KEY_PATH):
        raise FileNotFoundError(f"Missing private audit key: {KEY_PATH}")
    blocks = parse_sheet(SHEET_PATH)
    key = pd.read_parquet(KEY_PATH)
    required_key = {
        "audit_no", "id", "variant", "stratum", "abstained", "supported",
        "correct",
    }
    missing = sorted(required_key - set(key.columns))
    if missing:
        raise ValueError(f"Audit key missing columns: {missing}")
    if len(blocks) != EXPECTED_N:
        raise ValueError(
            f"Expected {EXPECTED_N} audit blocks, found {len(blocks)}")
    if len(key) != EXPECTED_N:
        raise ValueError(
            f"Expected {EXPECTED_N} audit key rows, found {len(key)}")
    if key["audit_no"].duplicated().any():
        raise ValueError("Audit key has duplicate audit_no values")
    if set(key["audit_no"].astype(int)) != set(range(1, EXPECTED_N + 1)):
        raise ValueError("Audit key audit_no values must be 1 through 40")

    by_no = key.set_index("audit_no")
    seen = set()
    records = []
    problems = []
    for block in blocks:
        audit_no = block["audit_no"]
        if audit_no in seen:
            problems.append(f"audit_no {audit_no}: duplicate block")
            continue
        seen.add(audit_no)
        if audit_no not in by_no.index:
            problems.append(f"audit_no {audit_no}: missing from key")
            continue
        judge = by_no.loc[audit_no]
        if int(judge["id"]) != block["id"]:
            problems.append(f"audit_no {audit_no}: id does not match key")
            continue
        if judge["supported"] not in SUPPORTED:
            problems.append(f"audit_no {audit_no}: invalid judge supported value")
            continue
        if judge["correct"] not in CORRECT:
            problems.append(f"audit_no {audit_no}: invalid judge correct value")
            continue
        if not isinstance(judge["abstained"], (bool, np.bool_)):
            problems.append(f"audit_no {audit_no}: judge abstained is not boolean")
            continue
        human, error = parse_label_line(block["lines"])
        if error:
            problems.append(f"audit_no {audit_no}: {error}")
            continue
        records.append({
            "audit_no": audit_no,
            "id": block["id"],
            "variant": str(judge["variant"]),
            **human,
            "judge_supported": str(judge["supported"]),
            "judge_correct": str(judge["correct"]),
            "judge_abstained": bool(judge["abstained"]),
        })

    missing_nos = sorted(set(by_no.index) - seen)
    if missing_nos:
        problems.append(f"audit_nos missing from sheet: {missing_nos}")
    if problems:
        raise ValueError("Audit validation failed:\n" + "\n".join(problems))

    scored = pd.DataFrame(records).sort_values(
        "audit_no").reset_index(drop=True)
    if len(scored) != EXPECTED_N:
        raise ValueError(
            f"Expected {EXPECTED_N} validated rows, found {len(scored)}")
    if not scored["variant"].isin(("mixed", "roman")).all():
        raise ValueError("Audit key contains an unknown variant")

    for prefix in ("human", "judge"):
        abstained = scored[f"{prefix}_abstained"]
        supported = scored[f"{prefix}_supported"]
        correct = scored[f"{prefix}_correct"]
        if ((abstained & ((supported != "NA") | (correct != "NA"))).any()
                or ((~abstained)
                    & ((supported == "NA") | (correct == "NA"))).any()):
            raise ValueError(f"Inconsistent {prefix} abstention labels")
    return scored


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


def bootstrap_hallucination_ci(human, judge):
    human = np.asarray(human, dtype=int)
    judge = np.asarray(judge, dtype=int)
    if len(human) == 0:
        return (np.nan, np.nan), (np.nan, np.nan)
    rng = np.random.default_rng(SEED)
    agreement_values = []
    kappa_values = []
    for _ in range(N_BOOT):
        indices = rng.integers(0, len(human), len(human))
        sample_human = human[indices]
        sample_judge = judge[indices]
        agreement_values.append(raw_agreement(sample_human, sample_judge))
        kappa_values.append(cohen_kappa(
            sample_human, sample_judge, (0, 1)))
    agreement_values = np.asarray(agreement_values, dtype=float)
    kappa_values = np.asarray(kappa_values, dtype=float)
    agreement_values = agreement_values[np.isfinite(agreement_values)]
    kappa_values = kappa_values[np.isfinite(kappa_values)]
    agreement_ci = (
        tuple(np.percentile(agreement_values, [2.5, 97.5]))
        if len(agreement_values) else (np.nan, np.nan)
    )
    kappa_ci = (
        tuple(np.percentile(kappa_values, [2.5, 97.5]))
        if len(kappa_values) else (np.nan, np.nan)
    )
    return agreement_ci, kappa_ci


def comparison_data(frame, metric):
    if metric == "abstained":
        human = frame["human_abstained"].map(
            {False: "NO", True: "YES"}).tolist()
        judge = frame["judge_abstained"].map(
            {False: "NO", True: "YES"}).tolist()
        categories = ("NO", "YES")
        weighted = False
        return human, judge, categories, weighted

    both_answered = frame[
        ~frame["human_abstained"] & ~frame["judge_abstained"]]
    if metric == "supported":
        return (
            both_answered["human_supported"].tolist(),
            both_answered["judge_supported"].tolist(),
            SUPPORTED_ANSWERED,
            True,
        )
    if metric == "correct":
        return (
            both_answered["human_correct"].tolist(),
            both_answered["judge_correct"].tolist(),
            CORRECT_ANSWERED,
            True,
        )
    if metric == "hallucinated":
        human = both_answered["human_supported"].isin(
            ("PARTIAL", "NONE")).astype(int).tolist()
        judge = both_answered["judge_supported"].isin(
            ("PARTIAL", "NONE")).astype(int).tolist()
        return human, judge, (0, 1), False
    if metric == "wrong answer":
        human = both_answered["human_correct"].eq("NO").astype(int).tolist()
        judge = both_answered["judge_correct"].eq("NO").astype(int).tolist()
        return human, judge, (0, 1), False
    raise ValueError(f"Unknown metric: {metric}")


def comparison_row(frame, metric, subgroup):
    human, judge, categories, weighted = comparison_data(frame, metric)
    kappa = cohen_kappa(human, judge, categories, weighted=weighted)
    row = {
        "metric": metric,
        "subgroup": subgroup,
        "n": len(human),
        "agreement": raw_agreement(human, judge),
        "kappa": kappa,
        "weighting": "linear" if weighted else "unweighted",
        "agreement_ci": None,
        "kappa_ci": None,
    }
    if metric == "hallucinated":
        agreement_ci, kappa_ci = bootstrap_hallucination_ci(human, judge)
        row["agreement_ci"] = agreement_ci
        row["kappa_ci"] = kappa_ci
    return row


def format_value(value, signed=False):
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def format_ci(value, signed=False):
    if value is None:
        return "n/a"
    low, high = value
    if not np.isfinite(low) or not np.isfinite(high):
        return "n/a"
    return f"[{format_value(low, signed)}, {format_value(high, signed)}]"


def make_confusion_table(frame, metric):
    human, judge, categories, _ = comparison_data(frame, metric)
    table = pd.crosstab(
        pd.Categorical(human, categories=categories),
        pd.Categorical(judge, categories=categories),
        dropna=False,
    ).reindex(index=categories, columns=categories, fill_value=0)
    header = "| Human \\ Judge | " + " | ".join(
        str(value) for value in categories) + " |"
    separator = "|---|" + "|".join("---:" for _ in categories) + "|"
    lines = [header, separator]
    for category in categories:
        values = [int(table.loc[category, value]) for value in categories]
        lines.append(
            f"| {category} | " + " | ".join(map(str, values)) + " |")
    return "\n".join(lines)


def build_report(scored):
    metrics = (
        "abstained", "supported", "correct", "hallucinated", "wrong answer")
    rows = []
    for metric in metrics:
        rows.append(comparison_row(scored, metric, "all"))
        for variant in ("mixed", "roman"):
            subset = scored[scored["variant"] == variant]
            row = comparison_row(subset, metric, variant)
            if row["n"] >= MIN_VARIANT_N:
                rows.append(row)

    lines = [
        "# Tanglish audit: human vs judge agreement",
        "",
        f"- Validated audit items: {len(scored)}.",
        f"- Bootstrap: {N_BOOT} resamples, seed {SEED}.",
        "- Supported and correct agreement use jointly answered rows; "
        "their kappas are linear-weighted.",
        "- Abstained uses all items. Hallucinated and wrong-answer "
        "agreement use jointly answered rows.",
        "- Variant rows are shown only when that metric has n >= "
        f"{MIN_VARIANT_N}.",
        "",
        "## Agreement summary",
        "",
        "| Metric | Group | n | Raw agreement | Cohen's kappa | "
        "Kappa weighting | Hallucinated agreement 95% CI | "
        "Hallucinated kappa 95% CI |",
        "|---|---|---:|---:|---:|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['metric']} | {row['subgroup']} | {row['n']} | "
            f"{format_value(row['agreement'])} | "
            f"{format_value(row['kappa'], signed=True)} | "
            f"{row['weighting']} | "
            f"{format_ci(row['agreement_ci'])} | "
            f"{format_ci(row['kappa_ci'], signed=True)} |"
        )

    lines.extend(["", "## Confusion tables", ""])
    for metric in metrics:
        lines.append(f"### {metric} - all items")
        lines.append("")
        lines.append(make_confusion_table(scored, metric))
        lines.append("")
        for variant in ("mixed", "roman"):
            subset = scored[scored["variant"] == variant]
            human, _, _, _ = comparison_data(subset, metric)
            if len(human) < MIN_VARIANT_N:
                continue
            lines.append(f"### {metric} - {variant}")
            lines.append("")
            lines.append(make_confusion_table(subset, metric))
            lines.append("")

    disagree = []
    for _, row in scored.iterrows():
        human_hall = (False if row["human_abstained"] else
                      row["human_supported"] in ("PARTIAL", "NONE"))
        judge_hall = (False if row["judge_abstained"] else
                      row["judge_supported"] in ("PARTIAL", "NONE"))
        human_wrong = (False if row["human_abstained"] else
                       row["human_correct"] == "NO")
        judge_wrong = (False if row["judge_abstained"] else
                       row["judge_correct"] == "NO")
        if (
            row["human_abstained"] != row["judge_abstained"]
            or row["human_supported"] != row["judge_supported"]
            or row["human_correct"] != row["judge_correct"]
            or human_hall != judge_hall
            or human_wrong != judge_wrong
        ):
            disagree.append({
                "audit_no": int(row["audit_no"]),
                "id": int(row["id"]),
                "variant": row["variant"],
                "human_supported": row["human_supported"],
                "human_correct": row["human_correct"],
                "human_abstained": row["human_abstained"],
                "judge_supported": row["judge_supported"],
                "judge_correct": row["judge_correct"],
                "judge_abstained": row["judge_abstained"],
            })

    lines.extend([
        "## Disagreeing items",
        "",
        f"{len(disagree)} of {len(scored)} items differ on one or more "
        "labels. Only IDs and labels are listed.",
        "",
        "| Audit no. | ID | Variant | Human supported | Human correct | "
        "Human abstained | Judge supported | Judge correct | "
        "Judge abstained |",
        "|---:|---:|---|---|---|---|---|---|---|",
    ])
    for row in disagree:
        lines.append(
            f"| {row['audit_no']} | {row['id']} | {row['variant']} | "
            f"{row['human_supported']} | {row['human_correct']} | "
            f"{row['human_abstained']} | {row['judge_supported']} | "
            f"{row['judge_correct']} | {row['judge_abstained']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    scored = validate_and_join()
    report = build_report(scored)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as file:
        file.write(report)
    print(report)
    print(f"\nSaved report: {OUT_PATH}")


if __name__ == "__main__":
    main()
