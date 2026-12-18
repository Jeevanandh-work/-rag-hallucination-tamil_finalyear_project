"""Step 22 - Efficiency analysis (additive; appends to step6 results md).

Reuses detector_features.parquet, judge/human labels, and the same logistic
fusion + 5x5 repeated stratified CV (seed 42) as src/21_detector.py.
Writes nothing except an appended "Efficiency analysis" section.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEP = "=" * 78
FEAT_PATH = os.path.join("data", "processed", "detector_features.parquet")
AUDIT_PATH = os.path.join("data", "labeling", "audit", "audit_scored.parquet")
OUT_MD = os.path.join("logs", "step6_detector_results.md")

SEED = 42
N_BOOT = 2000
N_REPEATS = 5
N_SPLITS = 5

GROUPS = {
    "ret": ["top1_score", "score_margin"],
    "cons": ["cons_mean_cos", "cons_exact_frac"],
    "lp": ["greedy_mean_logprob", "greedy_min_logprob", "greedy_n_tokens",
           "truncated"],
    "nli": ["nli_entail", "nli_contrad"],
    "ovl": ["ovl_frac", "ans_n_words"],
}
ALL_FEATS = [c for g in GROUPS.values() for c in g]
FREE = GROUPS["ret"] + GROUPS["lp"] + GROUPS["ovl"]
CONFIGS = {
    "FREE (ret+lp+ovl)": FREE,
    "FREE+NLI": FREE + GROUPS["nli"],
    "FREE+cons": FREE + GROUPS["cons"],
    "full (all)": ALL_FEATS,
}


def section(t):
    print("\n" + SEP)
    print(t)
    print(SEP, flush=True)


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[int(np.argmax(tpr - fpr))])


def safe_auc(y, p):
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan


def make_lr():
    return Pipeline([("sc", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=2000,
                                               random_state=SEED))])


def cv_oof(cols, y):
    X = feat[cols].to_numpy(float)
    ids = feat["id"].to_numpy()
    y = np.asarray(y)
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                   random_state=SEED)
    out = []
    for tr, te in rskf.split(X, y):
        m = make_lr()
        m.fit(X[tr], y[tr])
        thr = youden(y[tr], m.predict_proba(X[tr])[:, 1])
        pte = m.predict_proba(X[te])[:, 1]
        out.append(pd.DataFrame({"id": ids[te], "y": y[te], "p": pte,
                                 "pred": (pte >= thr).astype(int)}))
    return pd.concat(out, ignore_index=True)


def pooled_metrics(df):
    y = df["y"].to_numpy()
    p = df["p"].to_numpy()
    pr = df["pred"].to_numpy()
    return {
        "auroc": safe_auc(y, p),
        "auprc": float(average_precision_score(y, p))
        if len(np.unique(y)) > 1 else np.nan,
        "bal": float(balanced_accuracy_score(y, pr)),
        "f1": float(f1_score(y, pr, zero_division=0)),
    }


def to_mats(df):
    ids = sorted(df["id"].unique())
    mats = {}
    for c in ("y", "p", "pred"):
        mats[c] = np.vstack([df.loc[df["id"] == i, c].to_numpy() for i in ids])
    assert len({mats[c].shape[1] for c in mats}) == 1
    return ids, mats


def boot_ci(df, n_boot=N_BOOT, seed=SEED):
    ids, mats = to_mats(df)
    n_ids = len(ids)
    rng = np.random.default_rng(seed)
    acc = {k: [] for k in ("auroc", "auprc", "bal", "f1")}
    for _ in range(n_boot):
        idx = rng.integers(0, n_ids, n_ids)
        y = mats["y"][idx].ravel()
        if len(np.unique(y)) < 2:
            continue
        p = mats["p"][idx].ravel()
        pr = mats["pred"][idx].ravel()
        acc["auroc"].append(roc_auc_score(y, p))
        acc["auprc"].append(average_precision_score(y, p))
        acc["bal"].append(balanced_accuracy_score(y, pr))
        acc["f1"].append(f1_score(y, pr, zero_division=0))
    ci = {}
    for k, v in acc.items():
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        ci[k] = tuple(np.percentile(v, [2.5, 97.5])) if len(v) else (np.nan,) * 2
    return ci


def paired_diff_ci(df_a, df_b, n_boot=N_BOOT, seed=SEED):
    """Paired over ids; A and B have the same ids/fold structure."""
    ids_a, ma = to_mats(df_a)
    ids_b, mb = to_mats(df_b)
    assert ids_a == ids_b, "paired bootstrap requires identical id order"
    n_ids = len(ids_a)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_ids, n_ids)
        y = ma["y"][idx].ravel()
        if len(np.unique(y)) < 2:
            continue
        diffs.append(roc_auc_score(y, ma["p"][idx].ravel())
                     - roc_auc_score(y, mb["p"][idx].ravel()))
    diffs = np.asarray(diffs, float)
    diffs = diffs[np.isfinite(diffs)]
    if not len(diffs):
        return (np.nan, np.nan), np.nan
    return (tuple(np.percentile(diffs, [2.5, 97.5])),
            float(np.mean(diffs > 0)))


def const_score_df(score, ids):
    """Wrap a per-id score as a 5-repeat 'prediction frame' for pairing."""
    reps = len(feat) * N_REPEATS // len(ids)
    rows = []
    for i, s in zip(ids, score):
        for _ in range(reps):
            rows.append({"id": i, "p": float(s)})
    return pd.DataFrame(rows)


def read_costs():
    try:
        txt = open(OUT_MD, encoding="utf-8").read()
    except OSError:
        return 0.0139, 6.7441, 6.7441 / 3
    m = re.search(r"NLI:\s*([0-9.]+)\s*ms/item", txt)
    nli = float(m.group(1)) / 1000 if m else 0.0139
    m2 = re.search(r"Sampled generation:\s*([0-9.]+)s per 3-sequence batch;"
                   r"\s*([0-9.]+)s per generation", txt)
    sampled = float(m2.group(1)) if m2 else 6.7441
    pergen = float(m2.group(2)) if m2 else sampled / 3
    return nli, sampled, pergen


feat = pd.read_parquet(FEAT_PATH)
audit = pd.read_parquet(AUDIT_PATH)
audit = audit[(~audit["human_abstained"]) & (~audit["judge_abstained"])].copy()
audit["T1_human"] = audit["human_supported"].isin(["PARTIAL", "NONE"]).astype(int)
audit_ids = set(audit["id"])
nli_sec, sampled_sec, pergen_sec = read_costs()

COST = {
    "FREE (ret+lp+ovl)": (0.0, 0),
    "FREE+NLI": (nli_sec, 1),
    "FREE+cons": (sampled_sec, 3),
    "full (all)": (sampled_sec + nli_sec, 4),
}

section("[Setup]")
print(f"  rows={len(feat)}  T1 rate={feat['T1'].mean():.4f}  "
      f"T4 rate={feat['T4'].mean():.4f}")
print(f"  cost basis: NLI={nli_sec*1000:.1f} ms/item; "
      f"consistency={sampled_sec:.3f}s/3 calls ({pergen_sec:.3f}s/gen)")

SIGNALS = {
    "SelfCheck-style": (1 - feat["cons_mean_cos"]).to_numpy(),
    "RAGAS-style proxy": (1 - feat["nli_entail"]).to_numpy(),
    "retrieval": (1 - feat["top1_score"]).to_numpy(),
    "logprob": (-feat["greedy_mean_logprob"]).to_numpy(),
    "overlap": (1 - feat["ovl_frac"]).to_numpy(),
}

# ============================================================ 1) configs
section("[1] Fusion configs (logistic, same 5x5 CV)")
oids = sorted(feat["id"].unique())
results = {}
conf_rows = []
for tgt in ("T1", "T4"):
    y = feat[tgt].to_numpy()
    for cname, cols in CONFIGS.items():
        pool = cv_oof(cols, y)
        met = pooled_metrics(pool)
        ci = boot_ci(pool)
        sec, calls = COST[cname]
        results[(tgt, cname)] = pool
        conf_rows.append({"target": tgt, "config": cname,
                          "n_feats": len(cols), "auroc": met["auroc"],
                          "auroc_ci": ci["auroc"], "bal": met["bal"],
                          "sec": sec, "calls": calls})
        print(f"  {tgt} {cname:<18} k={len(cols):>2} "
              f"AUROC={met['auroc']:.4f} "
              f"[{ci['auroc'][0]:.4f},{ci['auroc'][1]:.4f}] "
              f"bal={met['bal']:.4f}  +{sec:.3f}s +{calls} calls")

# ============================================================ 2) paired diffs
section("[2] Paired bootstrap AUROC differences (2000, seed 42)")
diff_rows = []
best_signal = {}
for tgt in ("T1", "T4"):
    y = feat[tgt].to_numpy()
    aucs = {nm: safe_auc(y, s) for nm, s in SIGNALS.items()}
    bname = max(aucs, key=aucs.get)
    best_signal[tgt] = bname
    full_df = results[(tgt, "full (all)")]
    full_auc = pooled_metrics(full_df)["auroc"]

    com = results[(tgt, "FREE (ret+lp+ovl)")]
    com_auc = pooled_metrics(com)["auroc"]
    ci, pgt = paired_diff_ci(full_df, com)
    diff_rows.append({"target": tgt, "comparison": "full - FREE",
                      "delta": full_auc - com_auc, "ci": ci,
                      "pgt": pgt})
    print(f"  {tgt} full - FREE          = {full_auc-com_auc:+.4f} "
          f"[{ci[0]:+.4f},{ci[1]:+.4f}]  P(diff>0)={pgt:.3f}")

    sig_df = const_score_df(SIGNALS[bname], oids)
    # align y for sig_df (constant scores carry no labels)
    sig_df = sig_df.merge(feat[["id", tgt]], on="id", how="left")
    sig_df = sig_df.rename(columns={tgt: "y"})
    sig_df["pred"] = 0
    ci, pgt = paired_diff_ci(full_df, sig_df)
    sig_auc = safe_auc(y, SIGNALS[bname])
    diff_rows.append({"target": tgt,
                      "comparison": f"full - best single ({bname})",
                      "delta": full_auc - sig_auc, "ci": ci, "pgt": pgt})
    print(f"  {tgt} full - {bname:<10}  = {full_auc-sig_auc:+.4f} "
          f"[{ci[0]:+.4f},{ci[1]:+.4f}]  P(diff>0)={pgt:.3f}")

# ============================================================ 3) human subset
section("[3] Human audit subset (T1 only; train judge -> test human)")
train = feat[feat["is_audit"] == 0]
test = feat[feat["is_audit"] == 1].merge(
    audit[["id", "T1_human"]], on="id", how="inner")
print(f"  train n={len(train)}  test n={len(test)}  "
      f"human T1 pos={test['T1_human'].mean():.4f}")


def boot_test(y, p, pred, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    aucs, bals = [], []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        aucs.append(roc_auc_score(yy, p[idx]))
        bals.append(balanced_accuracy_score(yy, pred[idx]))
    aucs = np.asarray(aucs, float)
    bals = np.asarray(bals, float)
    return (tuple(np.percentile(aucs, [2.5, 97.5])) if len(aucs) else (np.nan,) * 2,
            tuple(np.percentile(bals, [2.5, 97.5])) if len(bals) else (np.nan,) * 2)


human_rows = []
for cname in ("FREE (ret+lp+ovl)", "full (all)"):
    cols = CONFIGS[cname]
    m = make_lr()
    m.fit(train[cols].to_numpy(float), train["T1"].to_numpy())
    thr = youden(train["T1"].to_numpy(),
                 m.predict_proba(train[cols].to_numpy(float))[:, 1])
    pte = m.predict_proba(test[cols].to_numpy(float))[:, 1]
    yte = test["T1_human"].to_numpy()
    pred = (pte >= thr).astype(int)
    a = safe_auc(yte, pte)
    b = float(balanced_accuracy_score(yte, pred))
    ci_a, ci_b = boot_test(yte, pte, pred)
    human_rows.append({"config": cname, "n": len(yte), "auroc": a,
                       "auroc_ci": ci_a, "bal": b, "bal_ci": ci_b})
    print(f"  {cname:<18} AUROC={a:.4f} [{ci_a[0]:.4f},{ci_a[1]:.4f}]  "
          f"bal={b:.4f} [{ci_b[0]:.4f},{ci_b[1]:.4f}]")

# ============================================================ 4) calibration
section("[4] Calibration (T1), per-id mean pooled probability")
cal_rows = []
rel_tables = {}
for cname in ("FREE (ret+lp+ovl)", "full (all)"):
    pool = results[("T1", cname)]
    per_id = (pool.groupby("id")[["y", "p"]].mean().reset_index()
              .sort_values("id"))
    y = per_id["y"].to_numpy()
    p = per_id["p"].to_numpy()
    brier = float(np.mean((p - y) ** 2))
    edges = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    b = np.clip(np.digitize(p, edges, right=False) - 1, 0, 4)
    rows = []
    ece = 0.0
    for k in range(5):
        sel = b == k
        n_k = int(sel.sum())
        if n_k:
            mp = float(p[sel].mean())
            ob = float(y[sel].mean())
            gap = abs(ob - mp)
            ece += n_k / len(p) * gap
        else:
            mp = ob = gap = np.nan
        rows.append({"bin": f"[{edges[k]:.1f},{edges[k+1]:.1f})",
                     "n": n_k, "mean_pred": mp, "observed": ob, "gap": gap})
    rel_tables[cname] = rows
    cal_rows.append({"config": cname, "brier": brier, "ece": ece})
    print(f"  {cname:<18} Brier={brier:.4f}  ECE={ece:.4f}")
    for r in rows:
        if r["n"]:
            print(f"     {r['bin']:<12} n={r['n']:>3} pred={r['mean_pred']:.4f} "
                  f"obs={r['observed']:.4f} gap={r['gap']:.4f}")

# ============================================================ 5) append md
section("[5] Append markdown")
L = []
L.append("\n\n## Efficiency analysis\n")
L.append(f"Cost basis (from step 21): NLI {nli_sec*1000:.1f} ms/item; "
         f"consistency {sampled_sec:.3f}s per 3-sequence batch "
         f"({pergen_sec:.3f}s/generation). "
         f"Exact same logistic fusion and 5x5 repeated stratified CV "
         f"(seed {SEED}).\n")

L.append("### Fusion configurations\n")
L.append("| target | config | features | AUROC [95% CI] | balanced acc | "
         "extra sec/answer | extra model calls |")
L.append("|---|---|---|---|---|---|---|")
for r in conf_rows:
    ci = r["auroc_ci"]
    L.append(f"| {r['target']} | {r['config']} | {r['n_feats']} | "
             f"{r['auroc']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] | "
             f"{r['bal']:.4f} | {r['sec']:.3f} | {r['calls']} |")
L.append("")

L.append("### Paired AUROC differences (2000 bootstrap, seed 42)\n")
L.append("| target | comparison | delta AUROC | 95% CI | P(diff>0) |")
L.append("|---|---|---|---|---|")
for r in diff_rows:
    L.append(f"| {r['target']} | {r['comparison']} | {r['delta']:+.4f} | "
             f"[{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] | {r['pgt']:.3f} |")
L.append("")

L.append("### Human audit subset (T1; train judge labels, test human labels)\n")
L.append("| config | n test | AUROC [95% CI] | balanced acc [95% CI] |")
L.append("|---|---|---|---|")
for r in human_rows:
    L.append(f"| {r['config']} | {r['n']} | {r['auroc']:.4f} "
             f"[{r['auroc_ci'][0]:.4f}, {r['auroc_ci'][1]:.4f}] | "
             f"{r['bal']:.4f} "
             f"[{r['bal_ci'][0]:.4f}, {r['bal_ci'][1]:.4f}] |")
L.append("")

L.append("### Calibration (T1; per-id mean pooled probability)\n")
L.append("| config | Brier score | ECE (5 bins) |")
L.append("|---|---|---|")
for r in cal_rows:
    L.append(f"| {r['config']} | {r['brier']:.4f} | {r['ece']:.4f} |")
L.append("")
for cname, rows in rel_tables.items():
    L.append(f"**{cname} reliability**\n")
    L.append("| bin | n | mean predicted | observed freq | gap |")
    L.append("|---|---|---|---|---|")
    for r in rows:
        if r["n"]:
            L.append(f"| {r['bin']} | {r['n']} | {r['mean_pred']:.4f} | "
                     f"{r['observed']:.4f} | {r['gap']:.4f} |")
        else:
            L.append(f"| {r['bin']} | 0 | - | - | - |")
    L.append("")

with open(OUT_MD, "a", encoding="utf-8") as f:
    f.write("\n".join(L))
print(f"  appended to {OUT_MD}")

section("STEP 22 COMPLETE")