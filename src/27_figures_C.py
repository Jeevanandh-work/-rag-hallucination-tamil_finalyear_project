"""Extra figures C: generator pilot bars, pipeline diagram, data-flow diagram.

Matplotlib only (FancyBboxPatch + annotate). No Tamil text.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Text

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = os.path.join("results", "figures", "extra")
os.makedirs(OUT, exist_ok=True)
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "verm": "#D55E00", "sky": "#56B4E9", "pink": "#CC79A7",
      "yellow": "#F0E442", "grey": "#DDDDDD"}
plt.rcParams.update({"font.size": 11, "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.facecolor": "white"})
written = []


def check_no_overlaps(fig, containers=()):
    fig.canvas.draw()
    for a in fig.axes:
        if not a.axison:
            continue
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
    # box text must stay inside its own box
    for t, patch in containers:
        tb = t.get_window_extent(r)
        pb = patch.get_window_extent(r)
        if tb.x0 < pb.x0 or tb.x1 > pb.x1 or tb.y0 < pb.y0 or tb.y1 > pb.y1:
            bad.append((t.get_text(), "exceeds its box"))
    return bad


def finish(fig, fname, data, containers=()):
    bad = check_no_overlaps(fig, containers)
    if bad:
        print("OVERLAPS", fname, bad)
        sys.exit(2)
    path = os.path.join(OUT, fname)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    data.to_csv(path.replace(".png", ".csv"), index=False)
    print("no overlaps:", fname)
    written.extend([path, path.replace(".png", ".csv")])


# ---------------------------------------------------------------- fig 1
cfg = ["Mistral\nEnglish prompt", "Mistral\nTamil v2", "Tamil-LLaMA-7B",
       "Llama-3.1\n120 tokens", "Llama-3.1\n220 tokens (adopted)"]
metrics = {
    "Abstention": [0.900, 0.050, 0.050, 0.000, 0.000],
    "Heuristic non-answer": [0.000, 0.400, 0.800, 0.450, 0.450],
    "English leakage": [0.200, 0.100, 0.000, 0.100, 0.100],
    "Truncation": [0.000, 0.500, 0.000, 0.250, 0.100],
}
fig, ax = plt.subplots(figsize=(11, 5.5), layout="constrained")
x = np.arange(len(cfg))
w = 0.2
cols = [OI["blue"], OI["orange"], OI["verm"], OI["green"]]
for k, ((nm, v), c) in enumerate(zip(metrics.items(), cols)):
    bars = ax.bar(x + (k - 1.5) * w, v, w, color=c, label=nm)
    ax.bar_label(bars, labels=[f"{a:.3f}" for a in v], rotation=90,
                 padding=3, fontsize=10)
ax.set_xticks(x, cfg)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Rate")
ax.set_xlabel("Generator configuration")
ax.set_title("Generator pilot: configuration comparison", pad=10)
fig.legend(*ax.get_legend_handles_labels(), loc="outside right center",
           frameon=False)
fig.supxlabel("20-question pilot, qualitative", fontsize=10)
d = pd.DataFrame(metrics, index=[c.replace("\n", " ") for c in cfg])
finish(fig, "fig_generator_pilot.png",
       d.rename_axis("configuration").reset_index())


# ---------------------------------------------------------------- diagrams
def box(ax, reg, x, y, w, h, text, color="#FFFFFF", fs=10.5, name=None):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                       fc=color, ec="black", lw=1.2)
    ax.add_patch(p)
    t = ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs)
    reg.append((t, p))
    return dict(x=x, y=y, w=w, h=h, text=text.replace("\n", " | "),
                fill=color, name=name or text.split("\n")[0])


def arrow(ax, p0, p1):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color="black",
                                shrinkA=0, shrinkB=0))


def hchain(ax, boxes):
    for a, b in zip(boxes[:-1], boxes[1:]):
        arrow(ax, (a["x"] + a["w"] + 0.03, a["y"] + a["h"] / 2),
              (b["x"] - 0.03, b["y"] + b["h"] / 2))


# ---------------------------------------------------------------- fig 2
fig, ax = plt.subplots(figsize=(16, 8), layout="constrained")
ax.set_xlim(0, 16.2)
ax.set_ylim(0, 9.4)
ax.axis("off")
ax.set_xticks([])
ax.set_yticks([])
reg, rec = [], []
bw, bh, gap, ty = 2.8, 1.3, 0.55, 7.6
xs = [i * (bw + gap) for i in range(5)]
tops = [("Question", "#FFFFFF"),
        ("Retriever\nmultilingual-e5-base\n+ FAISS, 50,000 passages", OI["grey"]),
        ("Top-1 passage", "#FFFFFF"),
        ("Generator\nLlama-3.1-8B, 4-bit", OI["grey"]),
        ("Greedy answer\n+ 3 samples\n+ log-probs", "#FFFFFF")]
top = []
for xx, (tx, c) in zip(xs, tops):
    top.append(box(ax, reg, xx, ty, bw, bh, tx, c))
hchain(ax, top)
rec += top

sig_x, sig_w = 0.0, 6.6
cont = FancyBboxPatch((sig_x, 0.5), sig_w, 6.1,
                      boxstyle="round,pad=0.02,rounding_size=0.15",
                      fc="none", ec="black", lw=1.2, ls="--")
ax.add_patch(cont)
ax.text(sig_x + sig_w / 2, 6.2, "Signals", ha="center", va="center",
        fontsize=12, fontweight="bold")
sigs = [("Retrieval\nfree: no extra calls", OI["green"]),
        ("Log-prob\nfree: no extra calls", OI["green"]),
        ("Overlap\nfree: no extra calls", OI["green"]),
        ("NLI\n13.9 ms, 1 call", OI["yellow"]),
        ("Consistency\n6.7 s, 3 extra generations", OI["orange"])]
sb = []
for i, (tx, c) in enumerate(sigs):
    sb.append(box(ax, reg, sig_x + 0.35, 5.0 - i * 1.07, sig_w - 0.7, 0.92, tx, c))
rec += sb

fus = box(ax, reg, 8.1, 2.9, 3.2, 1.3, "Fusion\n(logistic regression)", OI["sky"])
sco = box(ax, reg, 12.6, 2.9, 3.2, 1.3, "Hallucination score", OI["pink"])
rec += [fus, sco]
# Outputs -> signals container (elbow), signals -> fusion -> score
ox = top[4]["x"] + bw / 2
ax.plot([ox, ox], [ty - 0.03, 7.0], color="black", lw=1.6)
ax.plot([ox, sig_x + sig_w / 2], [7.0, 7.0], color="black", lw=1.6)
arrow(ax, (sig_x + sig_w / 2, 7.0), (sig_x + sig_w / 2, 6.65))
arrow(ax, (sig_x + sig_w + 0.03, 3.55), (fus["x"] - 0.03, 3.55))
arrow(ax, (fus["x"] + fus["w"] + 0.03, 3.55), (sco["x"] - 0.03, 3.55))
ax.set_title("Hallucination detection pipeline", pad=10, fontsize=14)
finish(fig, "fig_pipeline.png",
       pd.DataFrame(rec)[["name", "text", "x", "y", "w", "h", "fill"]], reg)

# ---------------------------------------------------------------- fig 3
fig, ax = plt.subplots(figsize=(16, 8.5), layout="constrained")
ax.set_xlim(0, 16.3)
ax.set_ylim(0, 9.2)
ax.axis("off")
ax.set_xticks([])
ax.set_yticks([])
reg, rec = [], []
bw, bh, gap = 2.3, 1.5, 0.5
xs = [i * (bw + gap) for i in range(6)]
r1 = [("Tamil corpus\n946,544 rows", OI["grey"]),
      ("59,617\nunique articles", OI["grey"]),
      ("50,000\ncorpus passages", OI["grey"])]
b1 = [box(ax, reg, xs[i], 7.0, bw, bh, t, c) for i, (t, c) in enumerate(r1)]
hchain(ax, b1)
r2 = [("1,000\nevaluation questions", OI["sky"]),
      ("500 sampled\nfor generation\n(335 correct /\n165 incorrect top-1)", OI["sky"]),
      ("300 labelled", OI["green"]),
      ("287 answered\n(13 abstained)", OI["green"]),
      ("60 blind\naudit items", OI["orange"]),
      ("55 paired", OI["orange"])]
b2 = [box(ax, reg, xs[i], 3.6, bw, bh + 0.3, t, c) for i, (t, c) in enumerate(r2)]
hchain(ax, b2)
r3 = [("100 sampled", OI["pink"]), ("98 retained", OI["pink"]),
      ("94 final", OI["pink"])]
b3 = [box(ax, reg, xs[i], 0.6, bw, bh, t, c) for i, (t, c) in enumerate(r3)]
hchain(ax, b3)
ax.text(0, 8.85, "Corpus", fontsize=12, fontweight="bold", va="center")
ax.text(0, 5.75, "Evaluation, labelling and audit", fontsize=12,
        fontweight="bold", va="center")
ax.text(0, 2.45, "Tanglish branch", fontsize=12, fontweight="bold",
        va="center")
rec = b1 + b2 + b3
ax.set_title("Data flow and sample counts", pad=10, fontsize=14)
finish(fig, "fig_data_flow.png",
       pd.DataFrame(rec)[["name", "text", "x", "y", "w", "h", "fill"]], reg)

print("files written:")
for p in written:
    print(" ", p)
