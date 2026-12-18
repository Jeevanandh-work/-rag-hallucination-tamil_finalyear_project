"""Step 19 - Validate + score the blind audit (human vs judge labels).

CPU-only. Does NOT modify the audit sheet/key or any judge/label files.

1. Parses data/labeling/audit/audit_sheet.txt LABEL lines, validates them
   against audit_key, and STOPS before scoring if any problem exists.
2. Saves parsed human+judge labels to audit_scored.parquet.
3-7. Agreement/kappa + bootstrap CIs, stratified population-weighted estimate,
   confusion tables, disagreement listing, and logs/step3_audit_summary.md.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEP = "=" * 78
SHEET_PATH = os.path.join("data", "labeling", "audit", "audit_sheet.txt")
KEY_PATH = os.path.join("data", "labeling", "audit", "audit_key.parquet")
LABELS_PATH = os.path.join("data", "processed", "labels_judge1.parquet")
BATCH_DIR = os.path.join("data", "labeling", "batches")
SCORED_PATH = os.path.join("data", "labeling", "audit",
                           "audit_scored.parquet")
DISAGREE_CSV = os.path.join("data", "labeling", "audit", "disagreements.csv")
LOG_DIR = os.path.join("logs")
SUMMARY_MD = os.path.join(LOG_DIR, "step3_audit_summary.md")

SEED = 42
N_BOOT = 2000
EXPECTED_N = 60

HEAD_RE = re.compile(r"^=== AUDIT (\d+) \(id=(\d+)\) ===$", re.M)
ITEM_RE = re.compile(r"^=== ITEM id=(\d+) ===$", re.M)
SUP_VALS = ["FULL", "PARTIAL", "NONE", "NA"]
COR_VALS = ["YES", "PARTIAL", "NO", "NA"]
SUP3 = ["FULL", "PARTIAL", "NONE"]
COR3 = ["YES", "PARTIAL", "NO"]
STRATA = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]


def section(t):
    print("\n" + SEP)
    print(t)
    print(SEP, flush=True)


def parse_label_line(line):
    """Return (dict, error). Values uppercased; abstained yes/no -> bool."""
    if line is None:
        return None, "no LABEL line in block"
    if ":" not in line:
        return None, f"unparseable LABEL line: {line!r}"
    body = line.split(":", 1)[1]
    pairs = {k.lower(): v.upper()
             for k, v in re.findall(r"(\w+)\s*=\s*([A-Za-z]*)", body)}
    errs = []
    for key in ("supported", "correct", "abstained"):
        if key not in pairs:
            errs.append(f"missing {key}=")
        elif pairs[key] == "":
            errs.append(f"empty value for {key}=")
    if errs:
        return None, "; ".join(errs) + f" in {line!r}"
    sup, cor, abst = pairs["supported"], pairs["correct"], pairs["abstained"]
    if sup not in SUP_VALS:
        errs.append(f"illegal supported={sup!r}")
    if cor not in COR_VALS:
        errs.append(f"illegal correct={cor!r}")
    if abst not in ("YES", "NO"):
        errs.append(f"illegal abstained={abst!r} (need yes/no)")
    if errs:
        return None, "; ".join(errs)
    a = abst == "YES"
    if a and not (sup == "NA" and cor == "NA"):
        errs.append("abstained=yes needs supported=NA correct=NA")
    if not a and (sup == "NA" or cor == "NA"):
        errs.append("abstained=no must not have NA")
    if errs:
        return None, "; ".join(errs)
    return {"supported": sup, "correct": cor, "abstained": a}, None


def parse_sheet(path):
    txt = open(path, encoding="utf-8").read()
    heads = list(HEAD_RE.finditer(txt))
    blocks = []
    for i, m in enumerate(heads):
        start = m.end()
        end = heads[i + 1].start() if i + 1 < len(heads) else len(txt)
        body = txt[start:end]
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        label_line = next((ln for ln in lines if ln.upper().startswith("LABEL:")),
                          None)
        q = next((ln[len("QUESTION:"):].strip() for ln in lines
                  if ln.upper().startswith("QUESTION:")), "")
        a = next((ln[len("ANSWER:"):].strip() for ln in lines
                  if ln.upper().startswith("ANSWER:")), "")
        blocks.append({"audit_no": int(m.group(1)), "id": int(m.group(2)),
                       "label_line": label_line, "question": q, "answer": a})
    return blocks


def cohen_kappa(y1, y2, labels, weighted=False):
    idx = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    O = np.zeros((k, k))
    for a, b in zip(y1, y2):
        O[idx[a], idx[b]] += 1
    n = O.sum()
    if n == 0:
        return np.nan
    row, col = O.sum(1), O.sum(0)
    E = np.outer(row, col) / n
    if weighted:
        if k == 1:
            return np.nan
        W = np.array([[1 - abs(i - j) / (k - 1) for j in range(k)]
                      for i in range(k)])
        po = (W * O).sum() / n
        pe = (W * E).sum() / n
        return (po - pe) / (1 - pe) if abs(1 - pe) > 1e-12 else np.nan
    po = np.trace(O) / n
    pe = (row * col).sum() / n ** 2
    return (po - pe) / (1 - pe) if abs(1 - pe) > 1e-12 else np.nan


def raw_agree(y1, y2):
    y1, y2 = list(y1), list(y2)
    return float(np.mean([a == b for a, b in zip(y1, y2)])) if y1 else np.nan


def boot_ci(y1, y2, kind, labels=None):
    y1, y2 = list(y1), list(y2)
    rng = np.random.default_rng(SEED)
    n = len(y1)
    if n == 0:
        return (np.nan, np.nan), (np.nan, np.nan)
    ag, kap = [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        a = [y1[i] for i in idx]
        b = [y2[i] for i in idx]
        ag.append(raw_agree(a, b))
        kap.append(cohen_kappa(a, b, labels) if kind == "kappa" else np.nan)
    ag = np.array(ag, float)
    ag = ag[np.isfinite(ag)]
    ci_ag = tuple(np.percentile(ag, [2.5, 97.5])) if len(ag) else (np.nan, np.nan)
    if kind == "kappa":
        kap = np.array(kap, float)
        kap = kap[np.isfinite(kap)]
        ci_k = tuple(np.percentile(kap, [2.5, 97.5])) if len(kap) else (np.nan, np.nan)
    else:
        ci_k = (np.nan, np.nan)
    return ci_ag, ci_k


def assign_stratum(sup, cor, abst):
    if bool(abst):
        return "S6"
    if sup == "FULL":
        return {"NO": "S1", "YES": "S3", "PARTIAL": "S7"}.get(cor)
    if sup == "PARTIAL":
        return "S4"
    if sup == "NONE":
        return {"YES": "S2", "NO": "S5", "PARTIAL": "S8"}.get(cor)
    return None


def confusion_table(h, j, row_labels, col_labels):
    tab = pd.crosstab(pd.Categorical(h, categories=row_labels),
                      pd.Categorical(j, categories=col_labels),
                      dropna=False)
    tab = tab.reindex(index=row_labels, columns=col_labels, fill_value=0)
    tab.index.name = "human \\ judge"
    return tab


def fmt_confusion(tab):
    lines = []
    cols = list(tab.columns)
    lines.append("           " + "".join(f"{str(c):>10}" for c in cols)
                 + f"{'total':>10}")
    for r in tab.index:
        vals = [int(tab.loc[r, c]) for c in cols]
        lines.append(f"  {str(r):<9}" + "".join(f"{v:>10}" for v in vals)
                     + f"{sum(vals):>10}")
    colsum = [int(tab[c].sum()) for c in cols]
    lines.append(f"  {'total':<9}" + "".join(f"{v:>10}" for v in colsum)
                 + f"{int(tab.values.sum()):>10}")
    return "\n".join(lines)


def pilot_ids():
    txt = open(os.path.join(BATCH_DIR, "batch_000.txt"),
               encoding="utf-8").read()
    return {int(x) for x in ITEM_RE.findall(txt)}


# ==================================================================== 1) parse
section("[1] Parse + validate audit_sheet.txt")
if not os.path.exists(SHEET_PATH):
    print(f"  FATAL: missing {SHEET_PATH}")
    sys.exit(1)
blocks = parse_sheet(SHEET_PATH)
print(f"  blocks found: {len(blocks)}")

problems = []
if len(blocks) != EXPECTED_N:
    problems.append({"audit_no": "-",
                     "msg": f"block count {len(blocks)} != {EXPECTED_N}"})

key = pd.read_parquet(KEY_PATH)
key_by_no = key.set_index("audit_no")
seen = set()
parsed = {}
for b in blocks:
    no = b["audit_no"]
    if no in seen:
        problems.append({"audit_no": no, "msg": "duplicate audit_no"})
    seen.add(no)
    if no not in key_by_no.index:
        problems.append({"audit_no": no, "msg": "audit_no not in audit_key"})
        continue
    if int(key_by_no.loc[no, "id"]) != b["id"]:
        problems.append({"audit_no": no,
                         "msg": f"id {b['id']} != key id "
                                f"{int(key_by_no.loc[no, 'id'])}"})
    lab, err = parse_label_line(b["label_line"])
    if err:
        problems.append({"audit_no": no, "msg": err})
        continue
    if key_by_no.loc[no, "stratum"] not in STRATA:
        problems.append({"audit_no": no,
                         "msg": f"unexpected stratum "
                                f"{key_by_no.loc[no, 'stratum']!r}"})
    parsed[no] = lab

missing_nos = sorted(set(key_by_no.index) - seen)
if missing_nos:
    problems.append({"audit_no": "-",
                     "msg": f"audit_nos missing from sheet: {missing_nos}"})

if problems:
    print(f"\n  PROBLEMS: {len(problems)}")
    for p in problems:
        print(f"    - audit_no {p['audit_no']}: {p['msg']}")
    print("\n  STOPPING before scoring (fix audit_sheet.txt first; "
          "no files were changed).")
    sys.exit(1)
print("  all 60 LABEL lines parsed; ids match audit_key; no "
      "inconsistencies")

# ==================================================================== 2) join
section("[2] Join to audit_key + save parsed labels")
rows = []
for no in sorted(parsed):
    kr = key_by_no.loc[no]
    h = parsed[no]
    rows.append({
        "audit_no": int(no), "id": int(kr["id"]), "stratum": kr["stratum"],
        "question": next(b["question"] for b in blocks if b["audit_no"] == no),
        "answer": next(b["answer"] for b in blocks if b["audit_no"] == no),
        "human_supported": h["supported"],
        "human_correct": h["correct"],
        "human_abstained": h["abstained"],
        "judge_supported": kr["supported"],
        "judge_correct": kr["correct"],
        "judge_abstained": bool(kr["abstained"]),
        "judge_passage_answers_question": kr["passage_answers_question"],
        "judge_incomplete": bool(kr["incomplete"]),
        "judge_off_topic": bool(kr["off_topic"]),
        "judge_rationale": kr["rationale"],
        "is_context_correct": kr["is_context_correct"],
        "truncated_greedy": kr["truncated_greedy"],
        "hit_at_1": int(kr["hit_at_1"]),
        "top1_score": float(kr["top1_score"]),
    })
sc = pd.DataFrame(rows).sort_values("audit_no").reset_index(drop=True)


def hall(sup, ab):
    return None if ab else (sup in ("PARTIAL", "NONE"))


def hall_strict(sup, ab):
    return None if ab else (sup == "NONE")


sc["human_hallucinated"] = [hall(s, a) for s, a in
                            zip(sc["human_supported"], sc["human_abstained"])]
sc["judge_hallucinated"] = [hall(s, a) for s, a in
                            zip(sc["judge_supported"], sc["judge_abstained"])]
sc["human_hallucinated_strict"] = [hall_strict(s, a) for s, a in
                                   zip(sc["human_supported"],
                                       sc["human_abstained"])]
sc["judge_hallucinated_strict"] = [hall_strict(s, a) for s, a in
                                   zip(sc["judge_supported"],
                                       sc["judge_abstained"])]
sc.to_parquet(SCORED_PATH, index=False)
print(f"  saved {SCORED_PATH}  (rows={len(sc)})")

# ==================================================================== 3) agree
section("[3] Agreement (human vs judge)")
both_na = (~sc["human_abstained"]) & (~sc["judge_abstained"])

sets = {
    "abstained": (sc["human_abstained"].astype(int).tolist(),
                  sc["judge_abstained"].astype(int).tolist(), [0, 1], False),
    "supported (non-abst)": (
        sc.loc[both_na, "human_supported"].tolist(),
        sc.loc[both_na, "judge_supported"].tolist(), SUP3, True),
    "correct (non-abst)": (
        sc.loc[both_na, "human_correct"].tolist(),
        sc.loc[both_na, "judge_correct"].tolist(), COR3, True),
    "hallucinated": (
        sc.loc[both_na, "human_hallucinated"].astype(int).tolist(),
        sc.loc[both_na, "judge_hallucinated"].astype(int).tolist(), [0, 1],
        False),
    "hallucinated_strict": (
        sc.loc[both_na, "human_hallucinated_strict"].astype(int).tolist(),
        sc.loc[both_na, "judge_hallucinated_strict"].astype(int).tolist(),
        [0, 1], False),
}
agree_rows = []
for name, (h, j, labels, weighted) in sets.items():
    n = len(h)
    ag = raw_agree(h, j)
    kp = cohen_kappa(h, j, labels, weighted=False)
    kw = cohen_kappa(h, j, labels, weighted=True) if weighted else None
    agree_rows.append({"label": name, "n": n, "raw": ag,
                       "kappa": kp, "kappa_weighted": kw})
    print(f"  {name:<24} n={n:>2}  raw={ag:.4f}  kappa={kp:+.4f}"
          + (f"  weighted={kw:+.4f}" if weighted else ""))

print("\n  Bootstrap 95% CIs (2000, seed 42):")
ci_out = {}
for name in ("hallucinated", "hallucinated_strict"):
    h, j, labels, _ = sets[name]
    ci_ag, ci_k = boot_ci(h, j, "kappa", labels)
    ci_out[name] = (ci_ag, ci_k)
    print(f"  {name:<20} raw {raw_agree(h, j):.4f} "
          f"[{ci_ag[0]:.4f}, {ci_ag[1]:.4f}]   "
          f"kappa {cohen_kappa(h, j, labels):+.4f} "
          f"[{ci_k[0]:+.4f}, {ci_k[1]:+.4f}]")

# ==================================================================== 4) strat
section("[4] Stratified population-weighted estimate")
labels_all = pd.read_parquet(LABELS_PATH)
pids = pilot_ids()
pop = labels_all[~labels_all["id"].isin(pids)].copy()
pop["stratum"] = [assign_stratum(s, c, a) for s, c, a in
                  zip(pop["supported"], pop["correct"], pop["abstained"])]
pop_n = pop["stratum"].value_counts().to_dict()
print(f"  population: {len(pop)} non-pilot labeled rows")
for s in STRATA:
    print(f"    {s}: N={pop_n.get(s, 0)}")

strat_report = {}
for name, col_h, col_j in (
        ("hallucinated", "human_hallucinated", "judge_hallucinated"),
        ("hallucinated_strict", "human_hallucinated_strict",
         "judge_hallucinated_strict")):
    per = {}
    for s in STRATA:
        d = sc[sc["stratum"] == s]
        dd = d[d[col_h].notna() & d[col_j].notna()]
        n_s = len(dd)
        per[s] = {"N": int(pop_n.get(s, 0)), "n_audit": n_s,
                  "agree": raw_agree(dd[col_h], dd[col_j]) if n_s else None}
    tot = sum(v["N"] for v in per.values()
              if v["n_audit"] > 0 and v["N"] > 0)
    est = sum(v["N"] * v["agree"] for v in per.values()
              if v["n_audit"] > 0 and v["N"] > 0) / tot if tot else None
    strat_report[name] = {"per": per, "estimate": est, "N_total": tot}
    print(f"\n  {name}: weighted estimate = {est:.4f}")
    for s in STRATA:
        v = per[s]
        a = f"{v['agree']:.4f}" if v["agree"] is not None else "n/a"
        print(f"    {s}: N={v['N']:>3}  audit_n={v['n_audit']:>2}  "
              f"agree={a}")

# ==================================================================== 5) conf
section("[5] Confusion tables (human rows x judge cols)")
conf = {}
conf["supported"] = confusion_table(sc["human_supported"],
                                    sc["judge_supported"], SUP_VALS, SUP_VALS)
conf["correct"] = confusion_table(sc["human_correct"],
                                  sc["judge_correct"], COR_VALS, COR_VALS)
conf["abstained"] = confusion_table(
    sc["human_abstained"].map({False: "no", True: "yes"}),
    sc["judge_abstained"].map({False: "no", True: "yes"}),
    ["no", "yes"], ["no", "yes"])
conf["hallucinated"] = confusion_table(
    sc.loc[both_na, "human_hallucinated"].map({False: "no", True: "yes"}),
    sc.loc[both_na, "judge_hallucinated"].map({False: "no", True: "yes"}),
    ["no", "yes"], ["no", "yes"])
for nm, tab in conf.items():
    extra = "" if nm != "hallucinated" else f"  (n={int(tab.values.sum())}, non-abstained pairs)"
    print(f"\n  [{nm}]{extra}")
    print(fmt_confusion(tab))

# ==================================================================== 6) dis
section("[6] Disagreements")
dis = []
for _, r in sc.iterrows():
    if (r["human_supported"] != r["judge_supported"]
            or r["human_correct"] != r["judge_correct"]
            or bool(r["human_abstained"]) != bool(r["judge_abstained"])
            or (r["human_hallucinated"] != r["judge_hallucinated"])):
        dis.append(r)
print(f"  total disagreements: {len(dis)} of {len(sc)}")
hdr = (f"  {'no':>3} {'id':>4} {'strat':<5} | human "
       f"{'sup':<7}{'cor':<8}{'abst':<5}{'hall':<5} | judge "
       f"{'sup':<7}{'cor':<8}{'abst':<5}{'hall':<5}")
print(hdr)
for r in dis:
    print(f"  {int(r['audit_no']):>3} {int(r['id']):>4} {r['stratum']:<5} | "
          f"      {str(r['human_supported']):<7}{str(r['human_correct']):<8}"
          f"{str(bool(r['human_abstained'])):<5}"
          f"{str(r['human_hallucinated']):<5} |       "
          f"{str(r['judge_supported']):<7}{str(r['judge_correct']):<8}"
          f"{str(bool(r['judge_abstained'])):<5}"
          f"{str(r['judge_hallucinated']):<5}")

dis_df = pd.DataFrame(dis)
csv_cols = ["audit_no", "id", "stratum", "question", "answer",
            "human_supported", "human_correct", "human_abstained",
            "human_hallucinated", "human_hallucinated_strict",
            "judge_supported", "judge_correct", "judge_abstained",
            "judge_hallucinated", "judge_hallucinated_strict"]
dis_df[csv_cols].to_csv(DISAGREE_CSV, index=False, encoding="utf-8-sig")
print(f"  saved {DISAGREE_CSV} (UTF-8 BOM)")

# ==================================================================== 7) md
section("[7] Write summary markdown")
os.makedirs(LOG_DIR, exist_ok=True)
lines = []
lines.append("# Step 3 - Blind audit: human vs judge labels\n")
lines.append(f"- Audit items: {len(sc)} (pilot batch_000 excluded from "
             f"population; {len(pop)} non-pilot labeled rows).")
lines.append(f"- Seed {SEED}; bootstrap {N_BOOT}.\n")

lines.append("## Agreement (human vs judge)\n")
lines.append("| label | n | raw agreement | kappa | weighted kappa (linear) |")
lines.append("|---|---|---|---|---|")
for r in agree_rows:
    kw = f"{r['kappa_weighted']:+.4f}" if r["kappa_weighted"] is not None else "n/a"
    lines.append(f"| {r['label']} | {r['n']} | {r['raw']:.4f} | "
                 f"{r['kappa']:+.4f} | {kw} |")
lines.append("")
lines.append("Bootstrap 95% CIs (2000 resamples, seed 42):\n")
lines.append("| label | raw agreement [95% CI] | kappa [95% CI] |")
lines.append("|---|---|---|")
for name, (ci_ag, ci_k) in ci_out.items():
    h, j, labels, _ = sets[name]
    lines.append(f"| {name} | {raw_agree(h, j):.4f} "
                 f"[{ci_ag[0]:.4f}, {ci_ag[1]:.4f}] | "
                 f"{cohen_kappa(h, j, labels):+.4f} "
                 f"[{ci_k[0]:+.4f}, {ci_k[1]:+.4f}] |")
lines.append("")

lines.append("## Stratified population-weighted estimate\n")
for name, rep in strat_report.items():
    lines.append(f"**{name}: {rep['estimate']:.4f}** "
                 f"(weights over strata with audit data; "
                 f"sum N={rep['N_total']})\n")
    lines.append("| stratum | population N | audit n | agreement |")
    lines.append("|---|---|---|---|")
    for s in STRATA:
        v = rep["per"][s]
        a = f"{v['agree']:.4f}" if v["agree"] is not None else "n/a"
        lines.append(f"| {s} | {v['N']} | {v['n_audit']} | {a} |")
    lines.append("")

lines.append("## Confusion tables (human rows x judge cols)\n")
for nm, tab in conf.items():
    lines.append(f"**{nm}**\n")
    lines.append("```")
    lines.append(fmt_confusion(tab))
    lines.append("```\n")

lines.append("## Disagreements\n")
lines.append(f"{len(dis)} of {len(sc)} items differ on at least one label. "
             f"Full table: `data/labeling/audit/disagreements.csv`.")
lines.append("")
lines.append("| audit_no | id | stratum | human sup/cor/abst/hall | "
             "judge sup/cor/abst/hall |")
lines.append("|---|---|---|---|---|")
for r in dis:
    lines.append(
        f"| {int(r['audit_no'])} | {int(r['id'])} | {r['stratum']} | "
        f"{r['human_supported']}/{r['human_correct']}/"
        f"{r['human_abstained']}/{r['human_hallucinated']} | "
        f"{r['judge_supported']}/{r['judge_correct']}/"
        f"{r['judge_abstained']}/{r['judge_hallucinated']} |")
lines.append("")
with open(SUMMARY_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"  saved {SUMMARY_MD}")

print("\n" + SEP)
print("STEP 19 COMPLETE")
print(SEP)