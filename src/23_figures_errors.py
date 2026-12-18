"""Step 23 - Figures + error analysis (CPU-only).

Reuses the logistic fusion / 5x5 repeated stratified CV / Youden-threshold
settings from src/21_detector.py (copied here so importing 21 does not re-run
it). Creates only new files under results/figures/ and logs/error_cases.csv.
No Tamil text is written or printed.
"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SEP = "=" * 78
FEAT_PATH = os.path.join("data", "processed", "detector_features.parquet")
LABELS_PATH = os.path.join("data", "processed", "labels_judge1.parquet")
GEN_PATH = os.path.join("data", "processed", "step4_generations.jsonl")
TANG_PATH = os.path.join("data", "processed", "tanglish_retrieval_results.parquet")
FIG_DIR = os.path.join("results", "figures")
ERR_PATH = os.path.join("logs", "error_cases.csv")

SEED = 42
N_BOOT = 2000
N_SPLITS = 5
N_REPEATS = 5
PREFIX = "\u0baa\u0ba4\u0bbf\u0bb2\u0bcd:"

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

NLI_SEC = 0.0139
CONS_SEC = 6.7441
SE_SEC = 22.48

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.25,
})


def section(t):
    print("\n" + SEP)
    print(t)
    print(SEP, flush=True)


def answer_text(t):
    if PREFIX in t:
        t = t.rsplit(PREFIX, 1)[1]
    return t.strip()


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


def cv_oof(feat, cols, y):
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


def savefig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def boot_mean(vals, n_boot=N_BOOT, seed=SEED):
    vals = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    n = len(vals)
    out = [float(np.mean(vals[rng.integers(0, n, n)])) for _ in range(n_boot)]
    return float(np.mean(vals)), tuple(np.percentile(out, [2.5, 97.5]))


def reliability(p, y, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges, right=False) - 1, 0, bins - 1)
    rows = []
    for k in range(bins):
        sel = idx == k
        n = int(sel.sum())
        rows.append({"bin": f"{edges[k]:.1f}-{edges[k+1]:.1f}", "n": n,
                     "mean_pred": float(p[sel].mean()) if n else np.nan,
                     "observed": float(y[sel].mean()) if n else np.nan})
    return rows


feat = pd.read_parquet(FEAT_PATH)
labels = pd.read_parquet(LABELS_PATH)
gen = {}
with open(GEN_PATH, encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        if not r["is_probe"]:
            gen[int(r["sample_id"])] = r

os.makedirs(FIG_DIR, exist_ok=True)
written = []

section("[1] ROC curves (T1)")
y = feat["T1"].to_numpy()
pool_free = cv_oof(feat, FREE, y)
pool_full = cv_oof(feat, ALL_FEATS, y)

signals = {
    "SelfCheck-style": (1 - feat["cons_mean_cos"]).to_numpy(),
    "RAGAS-style proxy": (1 - feat["nli_entail"]).to_numpy(),
    "retrieval": (1 - feat["top1_score"]).to_numpy(),
    "logprob": (-feat["greedy_mean_logprob"]).to_numpy(),
    "overlap": (1 - feat["ovl_frac"]).to_numpy(),
}
sig_auc = {k: safe_auc(y, v) for k, v in signals.items()}
best_sig = max(sig_auc, key=sig_auc.get)
print(f"  best single signal: {best_sig} (AUROC={sig_auc[best_sig]:.4f})")

roc_series = []
fig, ax = plt.subplots(figsize=(6.4, 5.4))
for label, yy, pp, color in (
        ("full", pool_full["y"], pool_full["p"], "#1f4e9c"),
        ("FREE", pool_free["y"], pool_free["p"], "#2e8b57"),
        (f"best single: {best_sig}", y, signals[best_sig], "#d2691e")):
    fpr, tpr, _ = roc_curve(yy, pp)
    a = safe_auc(yy, pp)
    ax.plot(fpr, tpr, lw=2, color=color, label=f"{label} (AUROC={a:.3f})")
    roc_series.append(pd.DataFrame({"method": label, "fpr": fpr, "tpr": tpr,
                                    "auroc": a}))
ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="chance")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC, target T1 (hallucinated)")
ax.legend(loc="lower right", fontsize=9)
written.append(savefig(fig, "fig_roc_T1.png"))
pd.concat(roc_series, ignore_index=True).to_csv(
    os.path.join(FIG_DIR, "roc_T1.csv"), index=False)
written.append(os.path.join(FIG_DIR, "roc_T1.csv"))
print(f"  saved fig_roc_T1.png")

section("[2] Ablation (T1, drop-one from full)")
full_auc = safe_auc(pool_full["y"], pool_full["p"])
abl = []
for g, cols in GROUPS.items():
    keep = [c for c in ALL_FEATS if c not in cols]
    p = cv_oof(feat, keep, y)
    a = safe_auc(p["y"], p["p"])
    abl.append({"group": g, "auroc_without": a, "delta_vs_full": full_auc - a})
abl_df = pd.DataFrame(abl)
print(abl_df.to_string(index=False))
fig, ax = plt.subplots(figsize=(6.6, 4.4))
colors = ["#2e8b57" if d >= 0 else "#b22222" for d in abl_df["delta_vs_full"]]
ax.bar(abl_df["group"], abl_df["delta_vs_full"], color=colors)
for i, d in enumerate(abl_df["delta_vs_full"]):
    ax.text(i, d + (0.002 if d >= 0 else -0.002), f"{d:+.3f}",
            ha="center", va="bottom" if d >= 0 else "top", fontsize=9)
ax.axhline(0, color="black", lw=1)
ax.set_xlabel("Feature group removed")
ax.set_ylabel("Delta AUROC (full - without group)")
ax.set_title(f"Drop-one ablation, T1 (full AUROC={full_auc:.3f})")
written.append(savefig(fig, "fig_ablation_T1.png"))
abl_df.to_csv(os.path.join(FIG_DIR, "ablation_T1.csv"), index=False)
written.append(os.path.join(FIG_DIR, "ablation_T1.csv"))
print("  saved fig_ablation_T1.png")

section("[3] Cost vs AUROC (T1)")
points = []
for k, v in signals.items():
    if k == "SelfCheck-style":
        sec, kind = CONS_SEC, "single"
    elif k == "RAGAS-style proxy":
        sec, kind = NLI_SEC, "single"
    else:
        sec, kind = 0.0, "single"
    points.append({"method": k, "kind": kind, "sec": sec,
                   "auroc": safe_auc(y, v)})
pool_nli = cv_oof(feat, FREE + GROUPS["nli"], y)
pool_cons = cv_oof(feat, FREE + GROUPS["cons"], y)
cfg = {
    "FREE": (0.0, safe_auc(pool_free["y"], pool_free["p"])),
    "FREE+NLI": (NLI_SEC, safe_auc(pool_nli["y"], pool_nli["p"])),
    "FREE+cons": (CONS_SEC, safe_auc(pool_cons["y"], pool_cons["p"])),
    "full": (NLI_SEC + CONS_SEC, full_auc),
}
for k, (sec, a) in cfg.items():
    points.append({"method": k, "kind": "fusion", "sec": sec, "auroc": a})
cost_df = pd.DataFrame(points)
cost_df["x"] = cost_df["sec"] + 1e-3
print(cost_df[["method", "kind", "sec", "auroc"]].to_string(index=False))

fig, ax = plt.subplots(figsize=(7.4, 5.0))
for kind, marker, color in (("single", "o", "#1f77b4"),
                            ("fusion", "s", "#d2691e")):
    d = cost_df[cost_df["kind"] == kind]
    ax.scatter(d["x"], d["auroc"], marker=marker, s=70, color=color,
               label=kind, zorder=3, edgecolor="black", linewidth=0.5)
offs = {"retrieval": (6, -10), "logprob": (-6, 8), "overlap": (6, 8),
        "FREE": (6, -14), "SelfCheck-style": (-8, 8),
        "RAGAS-style proxy": (6, -12), "FREE+NLI": (6, 6),
        "FREE+cons": (-10, 10), "full": (8, 8)}
for _, r in cost_df.iterrows():
    dx, dy = offs.get(r["method"], (5, 5))
    ax.annotate(r["method"], (r["x"], r["auroc"]), xytext=(dx, dy),
                textcoords="offset points", fontsize=8)
ax.axvline(SE_SEC + 1e-3, color="crimson", ls="--", lw=1.2)
ax.text(SE_SEC + 1e-3, ax.get_ylim()[1] - 0.01,
        " semantic-entropy\n (est., 10 samples)\n not run", color="crimson",
        fontsize=8, va="top", ha="left")
ax.set_xscale("log")
ax.set_xlabel("Extra seconds per answer (+1e-3, log scale)")
ax.set_ylabel("AUROC (T1)")
ax.set_title("Cost vs AUROC, target T1")
ax.legend(loc="lower right")
written.append(savefig(fig, "fig_cost_vs_auroc.png"))
cost_df.drop(columns=["x"]).to_csv(
    os.path.join(FIG_DIR, "cost_vs_auroc.csv"), index=False)
written.append(os.path.join(FIG_DIR, "cost_vs_auroc.csv"))
print("  saved fig_cost_vs_auroc.png")

section("[4] Reliability diagram (T1)")
rel_all = []
fig, ax = plt.subplots(figsize=(6.2, 5.2))
ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="perfect")
for name, pool, color in (("FREE", pool_free, "#2e8b57"),
                          ("full", pool_full, "#1f4e9c")):
    per = pool.groupby("id").agg(y=("y", "mean"), p=("p", "mean")).reset_index()
    yy = per["y"].round().to_numpy()
    pp = per["p"].to_numpy()
    brier = float(np.mean((pp - yy) ** 2))
    rows = reliability(pp, yy, bins=10)
    df = pd.DataFrame(rows)
    df["config"] = name
    df["brier"] = brier
    rel_all.append(df)
    good = df[df["n"] > 0]
    ax.plot(good["mean_pred"], good["observed"], marker="o", lw=1.8,
            color=color, label=f"{name} (Brier={brier:.3f})")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed frequency")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_title("Reliability, target T1 (10 bins)")
ax.legend(loc="upper left", fontsize=9)
written.append(savefig(fig, "fig_reliability_T1.png"))
pd.concat(rel_all, ignore_index=True).to_csv(
    os.path.join(FIG_DIR, "reliability_T1.csv"), index=False)
written.append(os.path.join(FIG_DIR, "reliability_T1.csv"))
print("  saved fig_reliability_T1.png")

section("[5] Retrieval Recall@1 by script condition")
tang = pd.read_parquet(TANG_PATH)
cond = {
    "Tamil": "ta_rank",
    "Mixed-script": "mixed_rank",
    "Romanized": "roman_rank",
}
rec_rows = []
for label, col in cond.items():
    ranks = tang[col].to_numpy()
    mean, ci = boot_mean((ranks == 1).astype(float))
    rec_rows.append({"condition": label, "n": len(ranks),
                     "recall_at_1": mean, "ci_lo": ci[0], "ci_hi": ci[1]})
    print(f"  {label:<13} R@1={mean:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] "
          f"(n={len(ranks)})")
rec_df = pd.DataFrame(rec_rows)
fig, ax = plt.subplots(figsize=(6.2, 4.6))
xs = np.arange(len(rec_df))
yerr = np.vstack([rec_df["recall_at_1"] - rec_df["ci_lo"],
                  rec_df["ci_hi"] - rec_df["recall_at_1"]])
ax.bar(xs, rec_df["recall_at_1"], yerr=yerr, capsize=5,
       color=["#2e8b57", "#1f4e9c", "#d2691e"])
for i, r in rec_df.iterrows():
    ax.text(i, r["recall_at_1"] + 0.02, f"{r['recall_at_1']:.3f}",
            ha="center", fontsize=9)
ax.set_xticks(xs)
ax.set_xticklabels(rec_df["condition"])
ax.set_ylim(0, 1)
ax.set_ylabel("Recall@1")
ax.set_title("Tanglish retrieval Recall@1 (95% bootstrap CI)")
written.append(savefig(fig, "fig_retrieval_codemix.png"))
rec_df.to_csv(os.path.join(FIG_DIR, "retrieval_codemix.csv"), index=False)
written.append(os.path.join(FIG_DIR, "retrieval_codemix.csv"))
print("  saved fig_retrieval_codemix.png")

section("[6] Error cases (FREE fusion, T1)")
per = (pool_free.groupby("id").agg(y=("y", "mean"), p=("p", "mean"))
       .reset_index())
per["y"] = per["y"].round().astype(int)
thr = youden(per["y"].to_numpy(), per["p"].to_numpy())
per["pred"] = (per["p"] >= thr).astype(int)
print(f"  Youden threshold on pooled per-id OOF = {thr:.4f}")

err = per.merge(labels[["id", "supported", "correct",
                        "passage_answers_question", "is_context_correct"]],
                on="id", how="left")
fn = err[(err["y"] == 1) & (err["pred"] == 0)].sort_values("p")
fp = err[(err["y"] == 0) & (err["pred"] == 1)].sort_values(
    "p", ascending=False)
print(f"  all errors: FN={len(fn)}  FP={len(fp)}")
fn_top = fn.head(10).copy()
fp_top = fp.head(10).copy()
print(f"  selected for CSV: FN={len(fn_top)}  FP={len(fp_top)}")

out = []
for d, etype in ((fn_top, "false_negative"), (fp_top, "false_positive")):
    for _, r in d.iterrows():
        rid = int(r["id"])
        g = gen[rid]
        out.append({
            "id": rid, "error_type": etype, "score": float(r["p"]),
            "supported": r["supported"], "correct": r["correct"],
            "passage_answers_question": r["passage_answers_question"],
            "is_context_correct": bool(r["is_context_correct"]),
            "question": g["question"], "passage": g["retrieved_passage"],
            "answer": answer_text(g["greedy"]["parsed"]),
            "gold": g["gold_answer"],
        })
err_df = pd.DataFrame(out, columns=[
    "id", "error_type", "score", "supported", "correct",
    "passage_answers_question", "is_context_correct", "question", "passage",
    "answer", "gold"])
err_df.to_csv(ERR_PATH, index=False, encoding="utf-8-sig")
written.append(ERR_PATH)

print("\n  counts by passage_answers_question (all errors):")
for val in ("YES", "NO"):
    nfn = int((fn["passage_answers_question"] == val).sum())
    nfp = int((fp["passage_answers_question"] == val).sum())
    print(f"    {val:<3}  FN={nfn:<3} FP={nfp:<3} total={nfn+nfp}")
print("  counts by is_context_correct (all errors):")
for val in (True, False):
    nfn = int((fn["is_context_correct"] == val).sum())
    nfp = int((fp["is_context_correct"] == val).sum())
    print(f"    {str(val):<5}  FN={nfn:<3} FP={nfp:<3} total={nfn+nfp}")

section("[7] Files written")
for p in written:
    print(f"  {p}")

section("STEP 23 COMPLETE")