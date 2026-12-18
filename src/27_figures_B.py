"""Extra figures B: labels, retrieval, audit agreement. No Tamil text."""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from sklearn.metrics import cohen_kappa_score

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = os.path.join("results", "figures", "extra")
os.makedirs(OUT, exist_ok=True)
SEED, N_BOOT = 42, 2000
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "verm": "#D55E00", "sky": "#56B4E9", "pink": "#CC79A7", "black": "#000000"}
plt.rcParams.update({"font.size": 11, "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.facecolor": "white"})
written, flags = [], []


def load(p):
    d = pd.read_parquet(p)
    print(p, d.shape)
    print(d.dtypes.to_string())
    return d


def check_no_overlaps(fig):
    fig.canvas.draw()
    for a in fig.axes:
        for axis, lim in ((a.xaxis, a.get_xlim()), (a.yaxis, a.get_ylim())):
            lo, hi = min(lim), max(lim)
            for tk in axis.get_major_ticks():
                if not (lo - 1e-9 <= tk.get_loc() <= hi + 1e-9):
                    tk.label1.set_visible(False)
                    tk.label2.set_visible(False)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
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
    bad = check_no_overlaps(fig)
    if bad:
        print("OVERLAPS", fname, bad)
        sys.exit(2)
    path = os.path.join(OUT, fname)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    data.to_csv(path.replace(".png", ".csv"), index=False)
    print("no overlaps:", fname)
    written.extend([path, path.replace(".png", ".csv")])


def check(name, got, exp, tol):
    ok = abs(got - exp) <= tol
    print(f"  {name}: got {got:.3f} expected {exp:.3f} {'OK' if ok else 'DIFFERS'}")
    if not ok:
        flags.append(f"{name}: got {got:.3f}, expected {exp:.3f}")


def heat(ax, m, rl, cl, cmap="Blues"):
    ax.imshow(m, cmap=cmap, vmin=0, vmax=max(m.max(), 1))
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, str(int(m[i, j])), ha="center", va="center",
                    fontsize=13, color="white" if m[i, j] > m.max() * 0.55 else "black")
    ax.set_xticks(range(len(cl)), cl)
    ax.set_yticks(range(len(rl)), rl)


lab = load("data/processed/labels_judge1.parquet")
print("supported:", lab["supported"].value_counts(dropna=False).to_dict())
print("correct:", lab["correct"].value_counts(dropna=False).to_dict())
ans = lab[~lab["abstained"]].copy()
print("answered rows:", len(ans))

# ---------------------------------------------------------------- fig 1
SR, CC = ["FULL", "PARTIAL", "NONE"], ["YES", "PARTIAL", "NO"]
ct = pd.crosstab(ans["supported"], ans["correct"]).reindex(index=SR, columns=CC, fill_value=0)
print(ct.to_string())
row_label_counts = [int(ans["supported"].eq(value).sum()) for value in SR]
col_label_counts = [int(ans["correct"].eq(value).sum()) for value in CC]
print("row totals", ct.sum(axis=1).tolist(), "(raw label counts)",
      "col totals", ct.sum(axis=0).tolist(), "(raw label counts)")
assert ct.sum(axis=1).tolist() == row_label_counts
assert ct.sum(axis=0).tolist() == col_label_counts
fig, ax = plt.subplots(figsize=(5.5, 4.8), layout="constrained")
heat(ax, ct.to_numpy(), SR, CC)
ax.set_xlabel("Correct")
ax.set_ylabel("Supported")
ax.set_title(f"Supported vs correct labels (n={len(ans)})", pad=10)
d = ct.reset_index().melt(id_vars="supported", var_name="correct", value_name="count")
finish(fig, "fig_label_heatmap.png", d)


# ---------------------------------------------------------------- fig 2
def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


ans["h"] = ans["supported"].isin(["PARTIAL", "NONE"])
groups = [("All", np.ones(len(ans), bool), None),
          ("Passage answers Q: NO", (ans["passage_answers_question"] == "NO").to_numpy(), 0.908),
          ("Passage answers Q: YES", (ans["passage_answers_question"] == "YES").to_numpy(), 0.118),
          ("Context correct: True", ans["is_context_correct"].to_numpy(), 0.506),
          ("Context correct: False", ~ans["is_context_correct"].to_numpy(), 0.838)]
groups[0] = (groups[0][0], groups[0][1], 0.627)
rows = []
for nm, mk, ex in groups:
    n = int(mk.sum())
    k = int(ans.loc[mk, "h"].sum())
    lo, hi = wilson(k, n)
    rows.append({"group": nm, "n": n, "k": k, "rate": k / n, "ci_low": lo, "ci_high": hi})
    check(f"rate {nm} (n={n})", k / n, ex, 0.0015)
sd = pd.DataFrame(rows)
cols = [OI["black"], OI["verm"], OI["blue"], OI["orange"], OI["green"]]
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
x = np.arange(len(sd))
ax.bar(x, sd["rate"], color=cols,
       yerr=[sd["rate"] - sd["ci_low"], sd["ci_high"] - sd["rate"]],
       capsize=4, ecolor="black")
for i, r in sd.iterrows():
    ax.text(i + 0.12, r["ci_high"] + 0.02, f"{r['rate']:.3f} (n={r['n']})",
            ha="center", va="bottom", fontsize=10)
ax.set_xticks(x, [g.replace(": ", ":\n").replace("Passage answers Q", "Passage answers\nquestion")
                  for g in sd["group"]], fontsize=10)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Hallucination rate (Wilson 95% CI)")
ax.set_title("Hallucination rate by subgroup", pad=10)
finish(fig, "fig_halluc_rate_by_subgroup.png", sd)

# ---------------------------------------------------------------- fig 3
re_ = load("data/processed/retrieval_eval_results.parquet")
co = load("data/processed/retrieval_corpus.parquet")
co = co.assign(plen=co["paragraph"].str.len())[["wiki_id", "plen"]].drop_duplicates("wiki_id")
j = re_.merge(co, left_on="gold_wiki_id", right_on="wiki_id", how="left")
print("join rows:", len(j), "missing length:", int(j["plen"].isna().sum()))
j = j.dropna(subset=["plen"])
edges = [-1, 40, 80, 150, 300, np.inf]
bl = ["0-40", "41-80", "81-150", "151-300", "301+"]
j["bin"] = pd.cut(j["plen"], edges, labels=bl)
exp3 = [0.833, 0.345, 0.080, 0.210, 0.226]
exn = [36, 29, 226, 267, 442]
rows = []
for b, e, en in zip(bl, exp3, exn):
    s = j[j["bin"] == b]
    rows.append({"length_bin": b, "n": len(s), "miss_rate": float((s["rank_of_gold"] == 0).mean())})
    check(f"miss {b}", rows[-1]["miss_rate"], e, 0.0015)
    if len(s) != en:
        flags.append(f"length bin {b}: n={len(s)} expected {en}")
md = pd.DataFrame(rows)
print(md.to_string(index=False))
fig, ax = plt.subplots(figsize=(7, 4.8), layout="constrained")
ax.bar(md["length_bin"], md["miss_rate"], color=OI["blue"])
for i, r in md.iterrows():
    ax.text(i, r["miss_rate"] + 0.015, f"n={r['n']}", ha="center", va="bottom")
ax.set_ylim(0, 1.0)
ax.set_xlabel("Gold paragraph length (characters)")
ax.set_ylabel("Share of gold not in top 10")
ax.set_title("Retrieval miss rate by gold paragraph length", pad=10)
finish(fig, "fig_retrieval_missrate_by_length.png", md)

# ---------------------------------------------------------------- fig 4
tg = load("data/processed/tanglish_retrieval_results.parquet")
ks = np.arange(1, 11)
rng = np.random.default_rng(SEED)
bidx = rng.integers(0, len(tg), (N_BOOT, len(tg)))
scripts = [("Tamil", "ta_rank", OI["blue"], 0.670, 0.787),
           ("Mixed-script", "mixed_rank", OI["orange"], 0.681, 0.787),
           ("Romanized", "roman_rank", OI["verm"], 0.096, 0.138)]
rows = []
fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
for nm, c, col, e1, e10 in scripts:
    r = tg[c].to_numpy()
    hit = np.array([(r >= 1) & (r <= k) for k in ks]).T.astype(float)
    rec = hit.mean(0)
    bs = hit[bidx].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    ax.plot(ks, rec, color=col, marker="o", lw=2, label=nm)
    ax.fill_between(ks, lo, hi, color=col, alpha=0.2)
    for k, a, l, h in zip(ks, rec, lo, hi):
        rows.append({"script": nm, "k": k, "recall": a, "ci_low": l, "ci_high": h, "n": len(tg)})
    check(f"{nm} R@1", rec[0], e1, 0.0015)
    check(f"{nm} R@10", rec[9], e10, 0.0015)
ax.set_xticks(ks)
ax.set_ylim(0, 1)
ax.set_xlabel("k")
ax.set_ylabel("Recall@k")
ax.set_title(f"Recall@k by query script (n={len(tg)}, bootstrap 95% band)", pad=10)
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
finish(fig, "fig_recall_at_k_codemix.png", pd.DataFrame(rows))

# ---------------------------------------------------------------- audit
au = load("data/labeling/audit/audit_scored.parquet")
for c in ["human_supported", "human_correct", "human_hallucinated", "judge_hallucinated"]:
    print(c, au[c].value_counts(dropna=False).to_dict())
pr = au[(~au["human_abstained"]) & (~au["judge_abstained"])].copy()
print("paired non-abstained:", len(pr))


def tobool(s):
    return s.map(lambda v: str(v).strip().lower() in ("true", "1"))


pr["hh"] = tobool(pr["human_hallucinated"])
pr["jh"] = tobool(pr["judge_hallucinated"])
hm = np.array([[((~pr.hh) & (~pr.jh)).sum(), ((~pr.hh) & pr.jh).sum()],
               [(pr.hh & (~pr.jh)).sum(), (pr.hh & pr.jh).sum()]])
print("hallucinated matrix (rows human F/T, cols judge F/T):", hm.tolist())
if len(pr) != 55:
    flags.append(f"paired n={len(pr)} expected 55")
print("  expected [[16,5],[7,27]] (human rows x judge cols, order F/T)")
sm = pd.crosstab(pr["human_supported"], pr["judge_supported"]).reindex(index=SR, columns=SR, fill_value=0)
print(sm.to_string())
if hm.tolist() != [[16, 5], [7, 27]]:
    flags.append(f"audit hallucinated matrix {hm.tolist()} vs [[16,5],[7,27]]")
fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
heat(axs[0], hm, ["Grounded", "Hallucinated"], ["Grounded", "Hallucinated"])
axs[0].set_title("Hallucinated", pad=8)
heat(axs[1], sm.to_numpy(), SR, SR)
axs[1].set_title("Supported", pad=8)
for a in axs:
    a.set_xlabel("Judge")
    a.set_ylabel("Human")
fig.suptitle(f"Human vs judge agreement (n={len(pr)})")
d1 = pd.DataFrame({"panel": "hallucinated",
                   "human": ["Grounded", "Grounded", "Hallucinated", "Hallucinated"],
                   "judge": ["Grounded", "Hallucinated"] * 2, "count": hm.ravel()})
d2 = sm.reset_index().melt(id_vars="human_supported", var_name="judge", value_name="count")
d2 = d2.rename(columns={"human_supported": "human"}).assign(panel="supported")
finish(fig, "fig_audit_confusion.png", pd.concat([d1, d2], ignore_index=True))

# ---------------------------------------------------------------- fig 6
oS = {"FULL": 0, "PARTIAL": 1, "NONE": 2}
oC = {"YES": 0, "PARTIAL": 1, "NO": 2}
specs = [("abstained", au["human_abstained"].astype(int).to_numpy(),
          au["judge_abstained"].astype(int).to_numpy(), None, 0.73),
         ("supported", pr["human_supported"].map(oS).to_numpy(),
          pr["judge_supported"].map(oS).to_numpy(), "linear", 0.51),
         ("correct", pr["human_correct"].map(oC).to_numpy(),
          pr["judge_correct"].map(oC).to_numpy(), "linear", 0.60),
         ("hallucinated", pr.hh.astype(int).to_numpy(), pr.jh.astype(int).to_numpy(), None, 0.55),
         ("wrong answer", (pr["human_correct"] == "NO").astype(int).to_numpy(),
          (pr["judge_correct"] == "NO").astype(int).to_numpy(), None, 0.56)]
rows = []
for nm, a, b, w, ex in specs:
    k = cohen_kappa_score(a, b, weights=w)
    rg = np.random.default_rng(SEED)
    bs = []
    for _ in range(N_BOOT):
        i = rg.integers(0, len(a), len(a))
        if len(np.unique(a[i])) < 2 and len(np.unique(b[i])) < 2:
            continue
        v = cohen_kappa_score(a[i], b[i], weights=w)
        if np.isfinite(v):
            bs.append(v)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rows.append({"measure": nm, "kappa": k, "ci_low": lo, "ci_high": hi, "n": len(a),
                 "weights": w or "none"})
    check(f"kappa {nm}", k, ex, 0.015)
kd = pd.DataFrame(rows)
print(kd.round(3).to_string(index=False))
fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
x = np.arange(len(kd))
ax.bar(x, kd["kappa"], color=OI["sky"],
       yerr=[kd["kappa"] - kd["ci_low"], kd["ci_high"] - kd["kappa"]],
       capsize=4, ecolor="black")
for i, r in kd.iterrows():
    ax.text(i + 0.1, r["ci_high"] + 0.02, f"{r['kappa']:.2f}", ha="center", va="bottom")
ax.set_xticks(x, kd["measure"].str.replace(" ", "\n"))
ax.set_ylim(0, 1.1)
ax.set_ylabel("Cohen's kappa (bootstrap 95% CI)")
ax.set_xlabel("Label")
ax.set_title("Human vs judge agreement", pad=10)
finish(fig, "fig_audit_kappa.png", kd)

print("files written:")
for p in written:
    print(" ", p)
print("flags:", flags if flags else "none")
