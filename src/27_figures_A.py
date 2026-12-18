"""Extra figures A: FREE/FULL detector diagnostics for target T1. No Tamil text."""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT = os.path.join("results", "figures", "extra")
os.makedirs(OUT, exist_ok=True)
SEED, N_SPLITS, N_REPEATS, N_BOOT, THR = 42, 5, 5, 2000, 0.611

# Feature groups copied from src/21_detector.py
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
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "verm": "#D55E00", "sky": "#56B4E9", "pink": "#CC79A7",
      "yellow": "#F0E442", "black": "#000000"}
plt.rcParams.update({"font.size": 11, "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.facecolor": "white"})

# ------------------------------------------------------------------ data
feat = pd.read_parquet("data/processed/detector_features.parquet")
lab = pd.read_parquet("data/processed/labels_judge1.parquet")
print("features columns/dtypes:\n", feat.dtypes.to_string())
print("labels columns/dtypes:\n", lab.dtypes.to_string())
lab_cols = ["id", "abstained", "supported", "passage_answers_question",
            "is_context_correct"]
df = feat.drop(columns=["T1"]).merge(lab[lab_cols], on="id", how="inner")
df = df[~df["abstained"]].reset_index(drop=True)
df["T1"] = df["supported"].isin(["PARTIAL", "NONE"]).astype(int)
print("rows:", len(df), " base rate:", round(df["T1"].mean(), 4))
y = df["T1"].to_numpy()


def make_lr():
    return Pipeline([("sc", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=2000,
                                               random_state=SEED))])


def cv_oof(cols):
    X = df[cols].to_numpy(float)
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                   random_state=SEED)
    ids, ps = [], []
    for tr, te in rskf.split(X, y):
        m = make_lr()
        m.fit(X[tr], y[tr])
        ids.append(te)
        ps.append(m.predict_proba(X[te])[:, 1])
    ids = np.concatenate(ids)
    ps = np.concatenate(ps)
    pooled_auc = roc_auc_score(y[ids], ps)
    mean_p = np.array([ps[ids == i].mean() for i in range(len(df))])
    return mean_p, pooled_auc


p_free, auc_free = cv_oof(FREE)
p_full, auc_full = cv_oof(ALL_FEATS)
print(f"pooled AUROC FREE={auc_free:.4f} (exp 0.935)  FULL={auc_full:.4f} "
      f"(exp 0.939); mean-of-repeats AUROC FREE="
      f"{roc_auc_score(y, p_free):.4f} FULL={roc_auc_score(y, p_full):.4f}")
if abs(auc_free - 0.935) > 0.01 or abs(auc_full - 0.939) > 0.01:
    print("WARNING: AUROC sanity check outside tolerance.")
else:
    print("sanity check passed")


# ------------------------------------------------------------------ checker
def check_no_overlaps(fig, name):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for a in fig.axes:
        for axis, lim in ((a.xaxis, a.get_xlim()), (a.yaxis, a.get_ylim())):
            lo, hi = min(lim), max(lim)
            for tk in axis.get_major_ticks():
                if not (lo - 1e-9 <= tk.get_loc() <= hi + 1e-9):
                    tk.label1.set_visible(False)
                    tk.label2.set_visible(False)
    fig.canvas.draw()
    fb = fig.bbox
    items = []
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            bb = t.get_window_extent(r)
            if bb.width > 0 and bb.height > 0:
                items.append((t.get_text(), bb))
    bad = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            if (a.x0 < b.x1 - 0.5 and b.x0 < a.x1 - 0.5 and
                    a.y0 < b.y1 - 0.5 and b.y0 < a.y1 - 0.5):
                bad.append((items[i][0], items[j][0]))
    for s, bb in items:
        if bb.x0 < fb.x0 or bb.y0 < fb.y0 or bb.x1 > fb.x1 or bb.y1 > fb.y1:
            bad.append((s, "outside canvas"))
    return bad


def finish(fig, fname, data):
    bad = check_no_overlaps(fig, fname)
    if bad:
        print("OVERLAPS", fname, bad)
        sys.exit(2)
    path = os.path.join(OUT, fname)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    data.to_csv(path.replace(".png", ".csv"), index=False)
    print("no overlaps:", fname)
    written.extend([path, path.replace(".png", ".csv")])


written = []
hal = y == 1
n_h, n_g = int(hal.sum()), int((~hal).sum())

# ------------------------------------------------------------------ fig 1
fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
bins = np.linspace(0, 1, 21)
ax.hist(p_free[hal], bins=bins, density=True, alpha=0.65, color=OI["verm"],
        label=f"Hallucinated (n={n_h})")
ax.hist(p_free[~hal], bins=bins, density=True, alpha=0.65, color=OI["blue"],
        label=f"Grounded (n={n_g})")
ax.axvline(THR, ls="--", color=OI["black"], label=f"Threshold = {THR}")
ax.set_xlabel("FREE out-of-fold hallucination score")
ax.set_ylabel("Density")
ax.set_title("FREE detector score distribution", loc="center", pad=10)
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
h1, _ = np.histogram(p_free[hal], bins=bins, density=True)
h0, _ = np.histogram(p_free[~hal], bins=bins, density=True)
finish(fig, "fig_score_distribution_free.png", pd.DataFrame(
    {"bin_left": bins[:-1], "bin_right": bins[1:],
     "density_hallucinated": h1, "density_grounded": h0}))

# ------------------------------------------------------------------ fig 2
pred = (p_free >= THR).astype(int)
TP = int(((pred == 1) & hal).sum())
FP = int(((pred == 1) & ~hal).sum())
FN = int(((pred == 0) & hal).sum())
TN = int(((pred == 0) & ~hal).sum())
print(f"TP={TP} FP={FP} FN={FN} TN={TN}")
cm = np.array([[TN, FP], [FN, TP]])
rowpct = cm / cm.sum(axis=1, keepdims=True) * 100
fig, ax = plt.subplots(figsize=(5.5, 5), layout="constrained")
ax.imshow(rowpct, cmap="Blues", vmin=0, vmax=100)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]}\n{rowpct[i, j]:.1f}%", ha="center",
                va="center", fontsize=13,
                color="white" if rowpct[i, j] > 55 else "black")
ax.set_xticks([0, 1], ["Grounded", "Hallucinated"])
ax.set_yticks([0, 1], ["Grounded", "Hallucinated"])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"FREE confusion matrix at threshold {THR}", pad=10)
finish(fig, "fig_confusion_free.png", pd.DataFrame(
    {"actual": ["Grounded", "Grounded", "Hallucinated", "Hallucinated"],
     "predicted": ["Grounded", "Hallucinated", "Grounded", "Hallucinated"],
     "count": cm.ravel(), "row_percent": rowpct.ravel()}))

# ------------------------------------------------------------------ fig 3
base = y.mean()
fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")
rows = []
for nm, p, c in (("FREE", p_free, OI["blue"]), ("FULL", p_full, OI["orange"])):
    pr, rc, _ = precision_recall_curve(y, p)
    ap = average_precision_score(y, p)
    ax.plot(rc, pr, color=c, lw=2, label=f"{nm} (AP = {ap:.3f})")
    rows.append(pd.DataFrame({"model": nm, "recall": rc, "precision": pr,
                              "AP": ap}))
ax.axhline(base, ls="--", color=OI["black"], label=f"Base rate = {base:.3f}")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_ylim(0.5, 1.02)
ax.set_xlim(0, 1.0)
ax.set_title("Precision-recall curves, target T1", pad=10)
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
finish(fig, "fig_pr_curve_T1.png", pd.concat(rows, ignore_index=True))

# ------------------------------------------------------------------ fig 4
sig = {
    "SelfCheck-style": 1 - df["cons_mean_cos"].to_numpy(),
    "NLI proxy": 1 - df["nli_entail"].to_numpy(),
    "Retrieval": 1 - df["top1_score"].to_numpy(),
    "Log-prob": -df["greedy_mean_logprob"].to_numpy(),
    "Overlap": 1 - df["ovl_frac"].to_numpy(),
    "FREE fusion": p_free,
    "FULL fusion": p_full,
}
rng = np.random.default_rng(SEED)
idx = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
res = []
for nm, s in sig.items():
    a = roc_auc_score(y, s)
    bs = [roc_auc_score(y[i], s[i]) for i in idx if len(np.unique(y[i])) > 1]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    res.append((nm, a, lo, hi))
res.sort(key=lambda r: r[1])
rd = pd.DataFrame(res, columns=["signal", "auroc", "ci_low", "ci_high"])
print(rd.round(4).to_string(index=False))
fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
colors = [OI["sky"] if "fusion" not in n else OI["verm"] for n in rd["signal"]]
yy = np.arange(len(rd))
ax.barh(yy, rd["auroc"], color=colors,
        xerr=[rd["auroc"] - rd["ci_low"], rd["ci_high"] - rd["auroc"]],
        capsize=3, ecolor="black")
for k, r in rd.iterrows():
    ax.text(r["ci_high"] + 0.005, k, f"{r['auroc']:.3f}", va="center")
ax.set_yticks(yy, rd["signal"])
ax.set_xlim(0.5, 1.03)
ax.set_xlabel("AUROC (target T1, bootstrap 95% CI)")
ax.set_title("Single signals vs fused detectors", pad=10)
finish(fig, "fig_signal_auroc_bars.png", rd)

# ------------------------------------------------------------------ fig 5
m = make_lr().fit(df[FREE].to_numpy(float), y)
coef = m.named_steps["lr"].coef_[0]
names = {"top1_score": "Top-1 retrieval score",
         "score_margin": "Retrieval score margin",
         "greedy_mean_logprob": "Mean log-prob",
         "greedy_min_logprob": "Min log-prob",
         "greedy_n_tokens": "Generated tokens",
         "truncated": "Truncated output",
         "ovl_frac": "Passage overlap fraction",
         "ans_n_words": "Answer length (words)"}
cd = pd.DataFrame({"feature": FREE, "label": [names[f] for f in FREE],
                   "coefficient": coef}).sort_values("coefficient")
fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
ax.barh(cd["label"], cd["coefficient"],
        color=[OI["verm"] if c > 0 else OI["blue"] for c in cd["coefficient"]])
span = np.abs(coef).max()
for k, c in enumerate(cd["coefficient"]):
    ax.text(c + (0.03 * span if c >= 0 else -0.03 * span), k, f"{c:.2f}",
            va="center", ha="left" if c >= 0 else "right")
ax.axvline(0, color="black", lw=0.8)
ax.set_xlim(-span * 1.3, span * 1.3)
ax.set_xlabel("Standardized coefficient (positive = more likely hallucinated)")
ax.set_title("FREE logistic model coefficients", pad=10)
finish(fig, "fig_free_coefficients.png", cd)

# ------------------------------------------------------------------ fig 6
fn_m = (pred == 0) & hal
fp_m = (pred == 1) & ~hal
splits = [("Passage answers question", "passage_answers_question",
           [("NO", "NO"), ("YES", "YES")]),
          ("Context correct", "is_context_correct",
           [("True", True), ("False", False)])]
rows = []
for gname, col, vals in splits:
    for lbl, v in vals:
        mk = (df[col] == v).to_numpy()
        rows.append({"split": gname, "value": lbl,
                     "FN": int((fn_m & mk).sum()),
                     "FP": int((fp_m & mk).sum())})
bd = pd.DataFrame(rows)
print(bd.to_string(index=False))
fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
x = np.arange(len(bd))
w = 0.38
b1 = ax.bar(x - w / 2, bd["FN"], w, color=OI["verm"], label="False negatives")
b2 = ax.bar(x + w / 2, bd["FP"], w, color=OI["blue"], label="False positives")
for bars in (b1, b2):
    ax.bar_label(bars, padding=2)
ax.set_xticks(x, [f"{r.split.replace('Passage answers question', 'Passage answers Q')}"
                  f"\n= {r.value}" for r in bd.itertuples()])
ax.set_ylabel("Count at threshold 0.611")
ax.set_ylim(0, bd[["FN", "FP"]].to_numpy().max() * 1.15)
ax.set_title("FREE errors by passage relevance and context correctness", pad=10)
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
finish(fig, "fig_error_breakdown.png", bd)

print("files written:")
for p in written:
    print(" ", p)
