"""Generate final Tanglish and semantic-entropy result figures."""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text


OUT_DIR = os.path.join("results", "figures", "extra")
COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def check_text_bboxes(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    text_boxes = []
    issues = []
    for text in fig.findobj(match=Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        if text.get_fontsize() < 10:
            issues.append((text.get_text(), "font below 10 pt"))
        bbox = text.get_window_extent(renderer)
        if bbox.width <= 0 or bbox.height <= 0:
            continue
        if (bbox.x0 < canvas.x0 or bbox.y0 < canvas.y0 or
                bbox.x1 > canvas.x1 or bbox.y1 > canvas.y1):
            issues.append((text.get_text(), "outside figure"))
        text_boxes.append((text.get_text(), bbox))

    for index, (text_a, box_a) in enumerate(text_boxes):
        for text_b, box_b in text_boxes[index + 1:]:
            overlaps = (
                box_a.x0 < box_b.x1 - 1 and
                box_b.x0 < box_a.x1 - 1 and
                box_a.y0 < box_b.y1 - 1 and
                box_b.y0 < box_a.y1 - 1
            )
            if overlaps:
                issues.append((text_a, text_b))
    return issues


def save_figure(fig, filename):
    issues = check_text_bboxes(fig)
    if issues:
        plt.close(fig)
        raise RuntimeError(
            f"Text bounding-box overlap in {filename}: {issues}")

    path = os.path.join(OUT_DIR, filename)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"no overlaps: {filename}")
    return path


def plot_tanglish_auroc():
    names = [
        "Tamil CV",
        "Tanglish mixed-\nscript",
        "Mixed-script\nleakage-free",
        "Romanized",
    ]
    values = np.asarray([0.935, 0.888, 0.883, 0.909])
    lower = np.asarray([0.902, 0.799, 0.792, 0.830])
    upper = np.asarray([0.962, 0.956, 0.954, 0.968])
    colors = [
        COLORS["blue"],
        COLORS["orange"],
        COLORS["green"],
        COLORS["vermillion"],
    ]
    x = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(11, 8))
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.43, top=0.86)
    ax.bar(x, values, width=0.62, color=colors, zorder=2)
    ax.errorbar(
        x,
        values,
        yerr=np.vstack((values - lower, upper - values)),
        fmt="none",
        ecolor="#222222",
        elinewidth=1.4,
        capsize=5,
        capthick=1.4,
        zorder=3,
    )
    ax.set_xticks(x, ["", "", "", ""])
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("AUROC")
    ax.set_title("Tamil-trained FREE detector across evaluation sets", pad=14)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    table_ax = fig.add_axes([0.12, 0.13, 0.86, 0.17])
    table_ax.axis("off")
    table = table_ax.table(
        cellText=[[
            f"{value:.3f} [{lo:.3f}, {hi:.3f}]"
            for value, lo, hi in zip(values, lower, upper)
        ]],
        colLabels=[
            "Tamil CV",
            "Tanglish\nmixed-script",
            "Mixed-script\nleakage-free",
            "Romanized",
        ],
        cellLoc="center",
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for cell in table.get_celld().values():
        cell.set_edgecolor("#B7B7B7")
        cell.set_facecolor("white")

    fig.text(
        0.5,
        0.055,
        "Note: Romanized results include only 7 grounded answers.",
        ha="center",
        va="center",
        fontsize=10,
    )
    return save_figure(fig, "fig_tanglish_detector_auroc.png")


def plot_semantic_entropy_vs_free():
    names = [
        "Semantic\nentropy",
        "Number of\nclusters",
        "FREE",
        "FULL",
        "FREE + SE",
    ]
    values = np.asarray([0.860, 0.861, 0.900, 0.913, 0.904])
    lower = np.asarray([0.800, 0.801, 0.839, 0.855, 0.843])
    upper = np.asarray([0.913, 0.913, 0.952, 0.960, 0.955])
    colors = [
        COLORS["purple"],
        COLORS["vermillion"],
        COLORS["blue"],
        COLORS["green"],
        COLORS["orange"],
    ]
    x = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(12, 8))
    fig.subplots_adjust(left=0.11, right=0.90, bottom=0.40, top=0.80)
    ax.bar(x, values, width=0.62, color=colors, zorder=2)
    ax.errorbar(
        x,
        values,
        yerr=np.vstack((values - lower, upper - values)),
        fmt="none",
        ecolor="#222222",
        elinewidth=1.4,
        capsize=5,
        capthick=1.4,
        zorder=3,
    )
    ax.set_xticks(x, ["", "", "", "", ""])
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("AUROC")
    ax.set_title("AUROC on the 150-item semantic-entropy subset", pad=14)
    ax.axhline(
        0.5,
        color="#555555",
        linestyle="--",
        linewidth=1.2,
        zorder=4,
    )
    ax.text(
        1.015,
        0.5,
        "chance",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=10,
        clip_on=False,
    )
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    table_ax = fig.add_axes([0.11, 0.18, 0.79, 0.17])
    table_ax.axis("off")
    table = table_ax.table(
        cellText=[[
            f"{value:.3f} [{lo:.3f}, {hi:.3f}]"
            for value, lo, hi in zip(values, lower, upper)
        ]],
        colLabels=[
            "Semantic\nentropy",
            "Number of\nclusters",
            "FREE",
            "FULL",
            "FREE + SE",
        ],
        cellLoc="center",
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for cell in table.get_celld().values():
        cell.set_edgecolor("#B7B7B7")
        cell.set_facecolor("white")

    fig.canvas.draw()
    title_box = ax.title.get_window_extent(fig.canvas.get_renderer())
    top_margin = (fig.bbox.y1 - title_box.y1) / fig.bbox.height
    if top_margin < 0.08:
        raise RuntimeError(
            f"Figure title top margin is only {top_margin:.1%}")

    issues = check_text_bboxes(fig)
    if issues:
        plt.close(fig)
        raise RuntimeError(f"Text bounding-box overlap: {issues}")

    filename = "fig_se_vs_free.png"
    path = os.path.join(OUT_DIR, filename)
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=1.0,
        facecolor="white",
    )
    plt.close(fig)

    rendered = plt.imread(path)
    nonwhite = np.any(rendered[:, :, :3] < 0.98, axis=2)
    nonwhite_rows = np.flatnonzero(nonwhite.any(axis=1))
    if len(nonwhite_rows) == 0:
        raise RuntimeError("Rendered figure is blank")
    rendered_top_margin = nonwhite_rows[0] / rendered.shape[0]
    if rendered_top_margin < 0.08:
        raise RuntimeError(
            f"Rendered title top margin is only {rendered_top_margin:.1%}")

    print("no overlaps")
    return path


def plot_cost_vs_auroc():
    names = [
        "FREE detector | AUROC 0.900 | 0 s",
        "FULL detector | AUROC 0.913 | 6.76 s",
        "Semantic entropy | AUROC 0.860 | 26.25 s",
    ]
    seconds = np.asarray([0.0, 6.76, 26.25])
    auroc = np.asarray([0.900, 0.913, 0.860])
    colors = [
        COLORS["blue"],
        COLORS["orange"],
        COLORS["green"],
    ]

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.subplots_adjust(left=0.12, right=0.61, bottom=0.17, top=0.85)
    for name, x, y, color in zip(names, seconds, auroc, colors):
        ax.scatter(
            [x],
            [y],
            s=105,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            label=name,
            zorder=3,
        )

    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(-0.1, 40)
    ax.set_xticks([0, 1, 10, 30], ["0", "1", "10", "30"])
    ax.set_ylim(0.82, 0.95)
    ax.set_xlabel("Extra seconds per answer (symlog scale)")
    ax.set_ylabel("AUROC (150-item subset)")
    ax.set_title("Detection performance versus additional inference cost", pad=14)
    ax.grid(color="#D9D9D9", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(
        title="Method",
        loc="upper left",
        bbox_to_anchor=(1.04, 1.0),
        frameon=False,
        borderaxespad=0,
    )
    return save_figure(fig, "fig_cost_vs_auroc_with_se.png")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    written = [
        plot_tanglish_auroc(),
        plot_semantic_entropy_vs_free(),
        plot_cost_vs_auroc(),
    ]
    print("Files written:")
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
