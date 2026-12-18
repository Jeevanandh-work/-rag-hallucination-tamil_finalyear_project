"""Step 20 - Candidate label targets: human-vs-judge reliability.

CPU-only. Reads only; does not modify labels, judge files, or audit files.

Uses audit_scored.parquet (60 human-vs-judge audited items) and
labels_judge1.parquet. For each candidate binary target (True = bad answer)
reports agreement, kappa + bootstrap CIs, 2x2 confusion, base rates, and a
population-weighted (post-stratified) agreement estimate.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEP = "=" * 78
AUDIT_PATH = os.path.join("data", "labeling", "audit", "audit_scored.parquet")
LABELS_PATH = os.path.join("data", "processed", "labels_judge1.parquet")
BATCH_DIR = os.path.join("data", "labeling", "batches")
OUT_MD = os.path.join("logs", "step3b_target_reliability.md")

SEED = 42
N_BOOT = 2000
STRATA = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]

TARGETS = {
    "T1_hallucinated": ("supported in {PARTIAL, NONE}", "T1"),
    "T2_hallucinated_strict": ("supported == NONE", "T2"),
    "T3_not_good_answer": ("NOT (supported == FULL and correct in "
                           "{YES, PARTIAL})", "T3"),
    "T4_wrong_answer": ("correct == NO", "T4"),
    "T5_unsupported_or_wrong_strict": ("supported == NONE or correct == NO",
                                       "T5"),
}


def target_value(tid, sup, cor):
    if tid == "T1":
        return sup in ("PARTIAL", "NONE")
    if tid == "T2":
        return sup == "NONE"
    if tid == "T3":
        return not (sup == "FULL" and cor in ("YES", "PARTIAL"))
    if tid == "T4":
        return cor == "NO"
    if tid == "T5":
        return (sup == "NONE") or (cor == "NO")
    raise ValueError(tid)


def cohen_kappa(y1, y2, labels):
    idx = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    O = np.zeros((k, k))
    for a, b in zip(y1, y2):
        O[idx[a], idx[b]] += 1
    n = O.sum()
    if n == 0:
        return np.nan
    row, col = O.sum(1), O.sum(0)
    po = np.trace(O) / n
    pe = (row * col).sum() / n ** 2
    return (po - pe) / (1 - pe) if abs(1 - pe) > 1e-12 else np.nan


def raw_agree(y1, y2):
    y1, y2 = list(y1), list(y2)
    return float(np.mean([a == b for a, b in zip(y1, y2)])) if y1 else np.nan


def boot_ci(h, j):
    h = np.asarray(h, dtype=bool)
    j = np.asarray(j, dtype=bool)
    n = len(h)
    rng = np.random.default_rng(SEED)
    ag, ka = [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        a, b = h[idx].astype(int), j[idx].astype(int)
        ag.append(float(np.mean(a == b)))
        ka.append(cohen_kappa(a, b, [0, 1]))
    ag = np.asarray(ag, float)
    ka = np.asarray(ka, float)
    ag = ag[np.isfinite(ag)]
    ka = ka[np.isfinite(ka)]
    ci_ag = tuple(np.percentile(ag, [2.5, 97.5])) if len(ag) else (np.nan,) * 2
    ci_ka = tuple(np.percentile(ka, [2.5, 97.5])) if len(ka) else (np.nan,) * 2
    return ci_ag, ci_ka


def confusion(h, j):
    tab = pd.crosstab(
        pd.Categorical(h, categories=[False, True]),
        pd.Categorical(j, categories=[False, True]), dropna=False)
    tab = tab.reindex(index=[False, True], columns=[False, True],
                      fill_value=0)
    tab.index = ["good (F)", "bad (T)"]
    tab.columns = ["good (F)", "bad (T)"]
    tab.index.name = "human \\ judge"
    return tab


def fmt_confusion(tab):
    cols = list(tab.columns)
    out = ["           " + "".join(f"{c:>10}" for c in cols) + f"{'total':>10}"]
    for r in tab.index:
        vals = [int(tab.loc[r, c]) for c in cols]
        out.append(f"  {str(r):<9}" + "".join(f"{v:>10}" for v in vals)
                   + f"{sum(vals):>10}")
    colsum = [int(tab[c].sum()) for c in cols]
    out.append(f"  {'total':<9}" + "".join(f"{v:>10}" for v in colsum)
               + f"{int(tab.values.sum()):>10}")
    return "\n".join(out)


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


def section(t):
    print("\n" + SEP)
    print(t)
    print(SEP, flush=True)


def pilot_ids():
    txt = open(os.path.join(BATCH_DIR, "batch_000.txt"),
               encoding="utf-8").read()
    import re
    return {int(x) for x in re.findall(r"^=== ITEM id=(\d+) ===$", txt, re.M)}


# ---------------------------------------------------------------- load
audit = pd.read_parquet(AUDIT_PATH)
labels = pd.read_parquet(LABELS_PATH)
pids = pilot_ids()

paired = audit[(~audit["human_abstained"]) &
               (~audit["judge_abstained"])].copy()
n_paired = len(paired)

pop = labels[~labels["id"].isin(pids)].copy()
pop["stratum"] = [assign_stratum(s, c, a) for s, c, a in
                  zip(pop["supported"], pop["correct"], pop["abstained"])]
pop_n = pop["stratum"].value_counts().to_dict()
pop_nb = pop[~pop["abstained"]].copy()

section("[Setup]")
print(f"  audit items: {len(audit)}; paired non-abstained (both): {n_paired}")
print(f"  non-pilot labeled population: {len(pop)}; "
      f"non-abstained non-pilot: {len(pop_nb)}")
print(f"  population by stratum: {pop_n}")

# ---------------------------------------------------------------- per target
results = {}
md = {"setup": [], "targets": [], "conf": [], "strat": [], "popbase": []}

section("[1-4] Per-target reliability (paired non-abstained, n=%d)" % n_paired)
hdr = (f"  {'target':<32}{'n':>3} {'raw':>7} {'95% CI':>16} "
       f"{'kappa':>7} {'95% CI':>16} {'h_base':>7} {'j_base':>7}")
print(hdr)
for name, (desc, tid) in TARGETS.items():
    h = [target_value(tid, s, c) for s, c in
         zip(paired["human_supported"], paired["human_correct"])]
    j = [target_value(tid, s, c) for s, c in
         zip(paired["judge_supported"], paired["judge_correct"])]
    n = len(h)
    raw = raw_agree(h, j)
    kap = cohen_kappa([int(x) for x in h], [int(x) for x in j], [0, 1])
    ci_raw, ci_kap = boot_ci(h, j)
    hb, jb = float(np.mean(h)), float(np.mean(j))
    tab = confusion(h, j)
    results[name] = {"desc": desc, "n": n, "raw": raw, "kappa": kap,
                     "ci_raw": ci_raw, "ci_kappa": ci_kap,
                     "human_base": hb, "judge_base": jb, "conf": tab,
                     "h": h, "j": j}
    print(f"  {name:<32}{n:>3} {raw:>7.4f} "
          f"[{ci_raw[0]:.4f},{ci_raw[1]:.4f}] {kap:>+7.4f} "
          f"[{ci_kap[0]:+.4f},{ci_kap[1]:+.4f}] {hb:>7.4f} {jb:>7.4f}")

# ---------------------------------------------------------------- stratified
section("[3] Stratified population-weighted agreement")
strat_summary = {}
for name, r in results.items():
    tid = TARGETS[name][1]
    per = {}
    for s in STRATA:
        d = paired[paired["stratum"] == s]
        hs = [target_value(tid, x, y) for x, y in
              zip(d["human_supported"], d["human_correct"])]
        js = [target_value(tid, x, y) for x, y in
              zip(d["judge_supported"], d["judge_correct"])]
        per[s] = {"N": int(pop_n.get(s, 0)), "n": len(hs),
                  "agree": raw_agree(hs, js) if len(hs) else None}
    used = [s for s in STRATA if per[s]["n"] > 0 and per[s]["N"] > 0]
    not_used = [s for s in STRATA if s not in used]
    tot = sum(per[s]["N"] for s in used)
    est = (sum(per[s]["N"] * per[s]["agree"] for s in used) / tot
           if tot else None)
    strat_summary[name] = {"per": per, "used": used, "not_used": not_used,
                           "estimate": est, "N_total": tot}
    print(f"\n  {name}: weighted={est:.4f}  (weights over {len(used)} "
          f"strata, sum N={tot}; no audit data: "
          f"{', '.join(not_used) if not_used else 'none'})")
    for s in STRATA:
        v = per[s]
        a = f"{v['agree']:.4f}" if v["agree"] is not None else "n/a"
        flag = "" if s in used else "  <- no audit data"
        print(f"    {s}: N={v['N']:>3}  audit_n={v['n']:>2}  agree={a}{flag}")

# ---------------------------------------------------------------- pop base
section("[4] Population base rates (judge labels, non-abstained non-pilot)")
print(f"  n = {len(pop_nb)}")
popbase = {}
for name, (desc, tid) in TARGETS.items():
    vals = [target_value(tid, s, c) for s, c in
            zip(pop_nb["supported"], pop_nb["correct"])]
    rate = float(np.mean(vals))
    popbase[name] = rate
    print(f"  {name:<32} rate={rate:.4f}  (n={len(vals)})")

# ---------------------------------------------------------------- confusion
section("[Confusion tables] human rows x judge cols")
for name, r in results.items():
    print(f"\n  {name}")
    print(fmt_confusion(r["conf"]))

# ---------------------------------------------------------------- markdown
section("[5] Write markdown")
os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
L = []
L.append("# Step 3b - Candidate label targets: human vs judge reliability\n")
L.append(f"- Audit items: {len(audit)}; paired non-abstained (both human and "
         f"judge): {n_paired}.")
L.append(f"- Non-pilot labeled population: {len(pop)} rows; non-abstained: "
         f"{len(pop_nb)}.")
L.append(f"- Seed {SEED}; bootstrap {N_BOOT} resamples.\n")

L.append("## Target definitions (True = bad answer)\n")
L.append("| target | definition |")
L.append("|---|---|")
for name, (desc, _) in TARGETS.items():
    L.append(f"| {name} | {desc} |")
L.append("")

L.append("## Reliability (paired non-abstained rows)\n")
L.append("| target | n | raw agreement | raw 95% CI | Cohen's kappa | "
         "kappa 95% CI | human base | judge base |")
L.append("|---|---|---|---|---|---|---|---|")
for name, r in results.items():
    L.append(f"| {name} | {r['n']} | {r['raw']:.4f} | "
             f"[{r['ci_raw'][0]:.4f}, {r['ci_raw'][1]:.4f}] | "
             f"{r['kappa']:+.4f} | "
             f"[{r['ci_kappa'][0]:+.4f}, {r['ci_kappa'][1]:+.4f}] | "
             f"{r['human_base']:.4f} | {r['judge_base']:.4f} |")
L.append("")

L.append("## Stratified population-weighted agreement\n")
for name, s in strat_summary.items():
    L.append(f"**{name}: {s['estimate']:.4f}** (strata with audit data: "
             f"{', '.join(s['used'])}; sum N={s['N_total']}; no audit data: "
             f"{', '.join(s['not_used']) if s['not_used'] else 'none'})\n")
    L.append("| stratum | population N | audit n | agreement |")
    L.append("|---|---|---|---|")
    for st in STRATA:
        v = s["per"][st]
        a = f"{v['agree']:.4f}" if v["agree"] is not None else "n/a"
        L.append(f"| {st} | {v['N']} | {v['n']} | {a} |")
    L.append("")
L.append("Stratum definitions are from the audit key (S1-S8). The S6 stratum "
         "(abstained items) has no audit data because it is excluded from the "
         "non-abstained analysis; weights are renormalized over strata that "
         "have both a nonzero population and audit data.\n")

L.append("## Population base rates (judge labels)\n")
L.append("| target | non-abstained non-pilot rate |")
L.append("|---|---|")
for name, rate in popbase.items():
    L.append(f"| {name} | {rate:.4f} |")
L.append("")

L.append("## Confusion tables (human rows x judge columns)\n")
for name, r in results.items():
    L.append(f"**{name}**\n")
    L.append("```")
    L.append(fmt_confusion(r["conf"]))
    L.append("```\n")

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(L))
print(f"  saved {OUT_MD}")

section("STEP 20 COMPLETE")