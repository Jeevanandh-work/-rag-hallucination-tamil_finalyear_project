"""Create journal-style figures and backing data for the paper."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.text import Text


OUT_DIR = os.path.join("results", "journal_figures")
RECALL_CSV = os.path.join(
    "results", "figures", "extra", "fig_recall_at_k_codemix.csv")
SIGNALS_CSV = os.path.join(
    "results", "figures", "extra", "fig_signal_auroc_bars.csv")

OKABE_ITO = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "black": "#000000",
}
MARKERS = ("o", "s", "^", "D", "P", "X", "v", "<")
HATCHES = ("///", "\\\\\\", "xx", "..", "++", "oo")
FONT_CANDIDATES = ("Arial", "Liberation Sans", "DejaVu Sans")

plt.rcParams.update({
    "font.size": 8.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.1,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
})


def choose_font():
    for candidate in FONT_CANDIDATES:
        try:
            font_manager.findfont(
                font_manager.FontProperties(family=candidate),
                fallback_to_default=False,
            )
            plt.rcParams["font.family"] = candidate
            print(f"Font used: {candidate}")
            return candidate
        except ValueError:
            continue
    raise RuntimeError("No supported journal font is installed")


def read_source_csv(path):
    frame = pd.read_csv(path)
    print(f"CSV columns ({path}): {list(frame.columns)}")
    return frame


def write_data(stem, rows, columns):
    path = os.path.join(OUT_DIR, stem + ".csv")
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    return path


def check_text_bboxes(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    entries = []
    issues = []
    for text in fig.findobj(match=Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        content = text.get_text()
        if any(0x0B80 <= ord(character) <= 0x0BFF for character in content):
            issues.append((content, "Tamil Unicode is not allowed"))
        size = text.get_fontsize()
        if size < 8 or size > 10:
            issues.append((content, f"font size outside 8-10 pt: {size:g}"))
        box = text.get_window_extent(renderer)
        if box.width <= 0 or box.height <= 0:
            continue
        if (
                box.x0 < canvas.x0 - 0.5
                or box.y0 < canvas.y0 - 0.5
                or box.x1 > canvas.x1 + 0.5
                or box.y1 > canvas.y1 + 0.5):
            issues.append((content, "outside figure canvas"))
        entries.append((text, content, box))

    for index, (_, text_a, box_a) in enumerate(entries):
        for _, text_b, box_b in entries[index + 1:]:
            overlap_width = min(box_a.x1, box_b.x1) - max(box_a.x0, box_b.x0)
            overlap_height = min(box_a.y1, box_b.y1) - max(box_a.y0, box_b.y0)
            if overlap_width > 1.0 and overlap_height > 1.0:
                issues.append((text_a, text_b, "overlapping text"))
    return issues


def save_figure(fig, stem):
    issues = check_text_bboxes(fig)
    if issues:
        plt.close(fig)
        raise RuntimeError(f"Figure {stem} failed text checks: {issues}")

    pdf_path = os.path.join(OUT_DIR, stem + ".pdf")
    png_path = os.path.join(OUT_DIR, stem + ".png")
    fig.savefig(pdf_path, format="pdf", facecolor="white")
    fig.savefig(png_path, format="png", dpi=600, facecolor="white")
    plt.close(fig)
    print(f"no overlaps: {stem}")
    return [pdf_path, png_path]


def mm_to_inch(value):
    return value / 25.4


def plot_pipeline():
    stem = "fig1_pipeline"
    nodes = [
        ("Question", 0.60, OKABE_ITO["blue"], "///"),
        ("Retriever\nmultilingual-\ne5-base\narticle-level index",
         0.79, OKABE_ITO["sky_blue"], "\\\\\\"),
        ("Top-1\npassage", 0.63, OKABE_ITO["blue"], "xx"),
        ("Generator\nLlama-3.1-8B\n4-bit",
         0.76, OKABE_ITO["orange"], ".."),
        ("Greedy answer\n3 sampled answers\ntoken log-\nprobabilities",
         0.88, OKABE_ITO["orange"], "++"),
        ("Signal groups\nRetrieval /\nlog-probability /\noverlap:\nfree, no extra calls\nNLI: 1 model call\nConsistency:\n3 extra generations",
         1.24, OKABE_ITO["bluish_green"], "oo"),
        ("Fusion\nlogistic regression",
         0.78, OKABE_ITO["reddish_purple"], "///"),
        ("Hallucination\nscore", 0.72, OKABE_ITO["vermillion"], "\\\\\\"),
    ]
    gap = 0.045
    total = sum(node[1] for node in nodes) + gap * (len(nodes) - 1)
    start = (mm_to_inch(174) - total) / 2
    fig = plt.figure(figsize=(mm_to_inch(174), 2.35))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, mm_to_inch(174))
    ax.set_ylim(0, 1)
    ax.axis("off")

    cursor = start
    centers = []
    for label, width, color, hatch in nodes:
        center = cursor + width / 2
        centers.append(center)
        patch = FancyBboxPatch(
            (cursor, 0.04), width, 0.92,
            boxstyle="round,pad=0.035,rounding_size=0.06",
            facecolor="white", edgecolor=color, linewidth=1.1,
            hatch=hatch,
        )
        ax.add_patch(patch)
        ax.text(
            center, 0.50, label, ha="center", va="center",
            fontsize=8.1, linespacing=1.15,
        )
        cursor += width + gap
    for left, right in zip(centers[:-1], centers[1:]):
        ax.add_patch(FancyArrowPatch(
            (left + 0.03, 0.50), (right - 0.03, 0.50),
            arrowstyle="-|>", mutation_scale=8, linewidth=1.0,
            color=OKABE_ITO["black"],
        ))

    data = [
        {"stage": f"{index + 1:02d}", "node": label.replace("\n", " "),
         "width_in": width, "colour_code": color, "hatch": hatch}
        for index, (label, width, color, hatch) in enumerate(nodes)
    ]
    csv_path = write_data(
        stem, data, ["stage", "node", "width_in", "colour_code", "hatch"])
    return save_figure(fig, stem) + [csv_path]


def draw_flow_row(ax, y, dataset, items, color):
    left = 0.66
    right = 6.66
    count = len(items)
    slot = (right - left) / count
    box_width = min(0.80, slot - 0.13)
    records = []
    centers = []
    for index, (count_text, description) in enumerate(items):
        center = left + slot * (index + 0.5)
        centers.append(center)
        patch = FancyBboxPatch(
            (center - box_width / 2, y - 0.34), box_width, 0.68,
            boxstyle="round,pad=0.025,rounding_size=0.045",
            facecolor="white", edgecolor=color, linewidth=1.0,
            hatch=HATCHES[index % len(HATCHES)],
        )
        ax.add_patch(patch)
        ax.text(
            center, y, count_text + "\n" + description,
            ha="center", va="center", fontsize=8.0, linespacing=1.1,
        )
        records.append({
            "dataset": dataset,
            "stage": index + 1,
            "count": count_text,
            "description": description.replace("\n", " "),
        })
    for index, (left_center, right_center) in enumerate(
            zip(centers[:-1], centers[1:])):
        start = left_center + box_width / 2 + 0.015
        end = right_center - box_width / 2 - 0.015
        ax.add_patch(FancyArrowPatch(
            (start, y), (end, y), arrowstyle="-|>",
            mutation_scale=7, linewidth=0.9, color=OKABE_ITO["black"],
        ))
    return records


def plot_data_flow():
    stem = "fig2_data_flow"
    fig = plt.figure(figsize=(mm_to_inch(174), 4.50))
    ax = fig.add_axes([0.015, 0.02, 0.97, 0.96])
    ax.set_xlim(0, 6.85)
    ax.set_ylim(0, 4.50)
    ax.axis("off")
    rows = []

    lanes = [
        ("Tamil", 3.58, OKABE_ITO["blue"], [
            ("946,544", "rows"),
            ("59,617", "articles"),
            ("50,000", "corpus\none paragraph each"),
            ("1,000", "questions"),
            ("500", "generated\n335 correct /\n165 incorrect\ntop-1"),
            ("500", "labelled\n19 abstained /\n481 answered"),
            ("100", "audit\n60 Tamil /\n40 Tanglish"),
        ]),
        ("Tanglish", 2.35, OKABE_ITO["vermillion"], [
            ("100", "sampled"),
            ("98", "verified"),
            ("94", "used"),
        ]),
        ("English", 1.12, OKABE_ITO["bluish_green"], [
            ("6,384,632", "rows"),
            ("90,995", "articles"),
            ("50,000", "corpus"),
            ("1,000", "questions"),
            ("150", "sampled"),
            ("64", "answered"),
        ]),
    ]
    for dataset, y, color, items in lanes:
        ax.text(
            0.04, y, dataset, ha="left", va="center",
            fontsize=8.5, fontweight="bold",
        )
        rows.extend(draw_flow_row(ax, y, dataset, items, color))
    csv_path = write_data(
        stem, rows, ["dataset", "stage", "count", "description"])
    return save_figure(fig, stem) + [csv_path]


def plot_retrieval(recall):
    stem = "fig3_retrieval_codemix"
    required = {"script", "k", "recall", "ci_low", "ci_high", "n"}
    missing = sorted(required - set(recall.columns))
    if missing:
        raise ValueError(f"Recall CSV missing columns: {missing}")
    names = ("Tamil", "Mixed-script", "Romanized")
    colors = (
        OKABE_ITO["blue"],
        OKABE_ITO["vermillion"],
        OKABE_ITO["bluish_green"],
    )
    markers = ("o", "s", "^")
    fig, ax = plt.subplots(figsize=(mm_to_inch(119), 3.45))
    ax.set_position([0.14, 0.18, 0.82, 0.68])
    for name, color, marker in zip(names, colors, markers):
        group = recall[recall["script"] == name].sort_values("k")
        if len(group) != 10 or group["k"].tolist() != list(range(1, 11)):
            raise ValueError(f"Recall CSV has unexpected k rows for {name}")
        x = group["k"].to_numpy(dtype=float)
        y = group["recall"].to_numpy(dtype=float)
        low = group["ci_low"].to_numpy(dtype=float)
        high = group["ci_high"].to_numpy(dtype=float)
        ax.fill_between(x, low, high, color=color, alpha=0.13, linewidth=0)
        ax.plot(
            x, y, color=color, marker=marker, markersize=4.2,
            markerfacecolor="white", markeredgewidth=1.0, linewidth=1.2,
            label=name,
        )
    ax.set_xlim(0.7, 10.3)
    ax.set_ylim(0.45, 1.0)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Retrieval depth (k)")
    ax.set_ylabel("Recall@k")
    ax.grid(axis="y", color="#C8C8C8", linewidth=0.8)
    ax.legend(
        loc="lower right", frameon=False, ncol=1,
        handlelength=1.5, labelspacing=0.45,
    )
    data = recall.sort_values(["script", "k"]).to_dict("records")
    csv_path = write_data(
        stem, data, ["script", "k", "recall", "ci_low", "ci_high", "n"])
    return save_figure(fig, stem) + [csv_path]


def plot_label_sources():
    stem = "fig4_label_sources"
    sources = ("Judge", "Annotator 1", "Annotator 2", "Consensus")
    tamil = [
        (0.924, 0.829, 0.992),
        (0.878, 0.772, 0.957),
        (0.654, 0.493, 0.794),
        (0.771, 0.634, 0.887),
    ]
    tanglish = [
        (0.779, 0.612, 0.914),
        (0.758, 0.578, 0.917),
        (0.789, 0.614, 0.933),
        (0.844, 0.675, 0.972),
    ]
    colors = (
        OKABE_ITO["blue"],
        OKABE_ITO["orange"],
        OKABE_ITO["bluish_green"],
        OKABE_ITO["vermillion"],
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(mm_to_inch(174), 3.55), sharex=True)
    for panel, ax, rows, dataset, n, panel_letter in (
            ("Tamil", axes[0], tamil, "Tamil", 55, "(a)"),
            ("Tanglish", axes[1], tanglish, "Tanglish", 38, "(b)")):
        y = np.arange(len(sources))[::-1]
        for index, (source, values, color) in enumerate(
                zip(sources, rows, colors)):
            point, low, high = values
            yi = y[index]
            ax.errorbar(
                point, yi, xerr=[[point - low], [high - point]],
                fmt=MARKERS[index], color=color, ecolor=color,
                markersize=5.0, markerfacecolor="white",
                markeredgewidth=1.0, capsize=2.8, elinewidth=1.1,
                capthick=1.0, zorder=3,
            )
        ax.set_yticks(y, sources)
        ax.set_xlim(0.42, 1.02)
        ax.set_xticks([0.5, 0.7, 0.9, 1.0])
        ax.set_xlabel(f"{dataset} audit AUROC (n = {n})")
        ax.grid(axis="x", color="#D0D0D0", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.text(
            0.01, 1.025, panel_letter,
            transform=ax.transAxes, ha="left", va="bottom", fontsize=9,
        )
        if dataset == "Tamil":
            ax.axvline(
                0.934, color=OKABE_ITO["black"], linestyle="--",
                linewidth=1.0, zorder=1,
            )
            ax.text(
                0.934, 0.04, "CV judge-label AUROC 0.934 (481 rows)",
                transform=ax.get_xaxis_transform(),
                ha="right", va="bottom", rotation=90, fontsize=8.0,
            )
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.21, top=0.88, wspace=0.33)
    data = []
    for dataset, n, values in (
            ("Tamil", 55, tamil), ("Tanglish", 38, tanglish)):
        for source, (point, low, high) in zip(sources, values):
            data.append({
                "dataset": dataset, "n": n, "label_source": source,
                "auroc": point, "ci_low": low, "ci_high": high,
            })
    data.append({
        "dataset": "Tamil CV", "n": 481, "label_source": "Judge",
        "auroc": 0.934, "ci_low": np.nan, "ci_high": np.nan,
    })
    csv_path = write_data(
        stem, data,
        ["dataset", "n", "label_source", "auroc", "ci_low", "ci_high"])
    return save_figure(fig, stem) + [csv_path]


def plot_cost_auroc():
    stem = "fig5_cost_vs_auroc"
    methods = [
        ("FREE", 0.00, 0.899, 0.839, 0.949),
        ("FULL", 6.83, 0.910, 0.854, 0.958),
        ("Semantic entropy", 26.16, 0.860, 0.800, 0.913),
        ("SelfCheck-NLI, 3 samples", 6.83, 0.690, 0.601, 0.772),
        ("SelfCheck-NLI, 10 samples", 25.79, 0.759, 0.683, 0.831),
    ]
    colors = [
        OKABE_ITO["blue"], OKABE_ITO["orange"],
        OKABE_ITO["bluish_green"], OKABE_ITO["vermillion"],
        OKABE_ITO["reddish_purple"],
    ]
    fig, ax = plt.subplots(figsize=(mm_to_inch(174), 3.70))
    ax.set_position([0.12, 0.20, 0.49, 0.71])
    for index, ((name, seconds, auc, low, high), color) in enumerate(
            zip(methods, colors)):
        ax.errorbar(
            seconds, auc, yerr=[[auc - low], [high - auc]],
            fmt=MARKERS[index], color=color, ecolor=color,
            markersize=5.2, markerfacecolor="white",
            markeredgewidth=1.1, capsize=3.0, elinewidth=1.2,
            capthick=1.0, label=name, zorder=3,
        )
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlim(-0.02, 45)
    ax.set_ylim(0.55, 1.0)
    ax.set_xlabel("Additional seconds per answer (symlog scale)")
    ax.set_ylabel("AUROC")
    ax.grid(color="#D0D0D0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(
        loc="center left", bbox_to_anchor=(1.03, 0.50),
        frameon=False, handlelength=1.4, labelspacing=1.0,
    )
    data = [
        {
            "method": name, "extra_seconds_per_answer": seconds,
            "auroc": auc, "ci_low": low, "ci_high": high,
        }
        for name, seconds, auc, low, high in methods
    ]
    csv_path = write_data(
        stem, data,
        ["method", "extra_seconds_per_answer", "auroc", "ci_low", "ci_high"])
    return save_figure(fig, stem) + [csv_path]


def plot_instruction_language():
    stem = "fig6_instruction_language"
    groups = [
        {
            "content_language": "Tamil",
            "instruction_language": "Tamil",
            "abstained": 1, "n": 91, "rate": 0.011,
            "ci_low": 0.002, "ci_high": 0.060,
            "lower_bound": False,
        },
        {
            "content_language": "Tamil",
            "instruction_language": "English",
            "abstained": 52, "n": 91, "rate": 0.571,
            "ci_low": 0.469, "ci_high": 0.668,
            "lower_bound": True,
        },
        {
            "content_language": "English",
            "instruction_language": "Tamil",
            "abstained": 2, "n": 126, "rate": 0.016,
            "ci_low": 0.004, "ci_high": 0.056,
            "lower_bound": False,
        },
        {
            "content_language": "English",
            "instruction_language": "English",
            "abstained": 123, "n": 126, "rate": 0.976,
            "ci_low": 0.932, "ci_high": 0.992,
            "lower_bound": False,
        },
    ]
    color_by_instruction = {
        "Tamil": OKABE_ITO["blue"],
        "English": OKABE_ITO["orange"],
    }
    fig, ax = plt.subplots(figsize=(mm_to_inch(119), 3.70))
    ax.set_position([0.16, 0.29, 0.80, 0.57])
    positions = [0.82, 1.18, 2.82, 3.18]
    width = 0.30
    for entry, x in zip(groups, positions):
        color = color_by_instruction[entry["instruction_language"]]
        height = entry["rate"]
        ax.bar(
            x, height, width=width, color=color, edgecolor="#222222",
            linewidth=1.0,
            hatch=(HATCHES[0] if entry["instruction_language"] == "Tamil"
                   else HATCHES[1]),
            zorder=2,
        )
        ax.errorbar(
            x, height,
            yerr=[[height - entry["ci_low"]],
                  [entry["ci_high"] - height]],
            fmt="none", ecolor=OKABE_ITO["black"], elinewidth=1.0,
            capsize=3.0, capthick=1.0, zorder=3,
        )
        label_y = min(entry["ci_high"] + 0.045, 1.075)
        ax.text(
            x, label_y,
            f"{entry['rate'] * 100:.1f}%\n"
            f"{entry['abstained']}/{entry['n']}",
            ha="center", va="bottom", fontsize=8.0, linespacing=1.05,
        )
    ax.set_xlim(0.35, 3.65)
    ax.set_ylim(0, 1.17)
    ax.set_xticks([1.0, 3.0], ["Tamil content", "English content"])
    ax.set_ylabel("Abstention rate")
    ax.set_yticks(np.linspace(0, 1, 6), [f"{value:.0%}" for value in np.linspace(0, 1, 6)])
    ax.grid(axis="y", color="#D0D0D0", linewidth=0.8)
    ax.set_axisbelow(True)
    legend_handles = [
        Patch(
            facecolor=color_by_instruction["Tamil"], edgecolor="#222222",
            hatch=HATCHES[0], label="Tamil instruction",
        ),
        Patch(
            facecolor=color_by_instruction["English"], edgecolor="#222222",
            hatch=HATCHES[1], label="English instruction",
        ),
    ]
    ax.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.22),
        ncol=2, frameon=False, handlelength=1.5, columnspacing=1.4,
    )
    fig.text(
        0.5, 0.14,
        "Intervals are Wilson 95% confidence intervals.",
        ha="center", va="center", fontsize=8.0,
    )
    fig.text(
        0.5, 0.075,
        "English-instruction Tamil result is a lower bound; half of its outputs lack the answer tag.",
        ha="center", va="center", fontsize=8.0,
    )
    csv_path = write_data(
        stem, groups,
        ["content_language", "instruction_language", "abstained", "n",
         "rate", "ci_low", "ci_high", "lower_bound"])
    return save_figure(fig, stem) + [csv_path]


def plot_signals(signals):
    stem = "fig7_signals"
    required = {"signal", "auroc", "ci_low", "ci_high"}
    missing = sorted(required - set(signals.columns))
    if missing:
        raise ValueError(f"Signal CSV missing columns: {missing}")
    ordered = signals.sort_values("auroc", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(mm_to_inch(174), 4.35))
    ax.set_position([0.24, 0.14, 0.72, 0.80])
    y = np.arange(len(ordered))
    for index, row in ordered.iterrows():
        color = tuple(OKABE_ITO.values())[index % len(OKABE_ITO)]
        ax.errorbar(
            float(row["auroc"]), y[index],
            xerr=[[
                float(row["auroc"]) - float(row["ci_low"])
            ], [
                float(row["ci_high"]) - float(row["auroc"])
            ]],
            fmt=MARKERS[index % len(MARKERS)], color=color, ecolor=color,
            markersize=5.0, markerfacecolor="white",
            markeredgewidth=1.0, capsize=2.6, elinewidth=1.1,
            capthick=1.0, zorder=3,
        )
    ax.set_yticks(y, ordered["signal"].astype(str))
    ax.set_xlim(0.70, 1.0)
    ax.set_ylim(-0.6, len(ordered) - 0.4)
    ax.set_xlabel("AUROC")
    ax.grid(axis="x", color="#D0D0D0", linewidth=0.8)
    ax.set_axisbelow(True)
    data = ordered.to_dict("records")
    csv_path = write_data(
        stem, data, ["signal", "auroc", "ci_low", "ci_high"])
    return save_figure(fig, stem) + [csv_path]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    choose_font()
    recall = read_source_csv(RECALL_CSV)
    signals = read_source_csv(SIGNALS_CSV)

    output_files = []
    output_files.extend(plot_pipeline())
    output_files.extend(plot_data_flow())
    output_files.extend(plot_retrieval(recall))
    output_files.extend(plot_label_sources())
    output_files.extend(plot_cost_auroc())
    output_files.extend(plot_instruction_language())
    output_files.extend(plot_signals(signals))

    print("Files written:")
    for path in output_files:
        print(path)


if __name__ == "__main__":
    main()
