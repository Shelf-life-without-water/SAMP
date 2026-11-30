import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parent
QUARTILES = ("Near", "Q2", "Q3", "Far")
LABELS = {
    "laughing": "Laughter",
    "brushing_teeth": "Brushing teeth",
    "door_wood_knock": "Door knocking",
    "car_horn": "Car horn",
    "airplane": "Airplane",
    "vacuum_cleaner": "Vacuum cleaner",
    "hand_saw": "Hand saw",
    "chirping_birds": "Bird chirps",
}


def regular_times(font):
    if font is None:
        prop = font_manager.FontProperties(
            family=["Times New Roman", "Liberation Serif", "DejaVu Serif"]
        )
        font = Path(font_manager.findfont(prop))
    font_manager.fontManager.addfont(str(font))
    return str(font)


def compact_data(source, dest):

    ap = defaultdict(list)
    with (source / "esc50_neighbor_counts.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            ap[row["category"]].append(
                float(row["MAPLE_AP_pct"]) - float(row["AudioMosaic_AP_pct"])
            )
    if len(ap) != 50 or {len(a) for a in ap.values()} != {40}:
        raise ValueError("Expected 50 balanced classes with 40 queries each.")
    labels = sorted(ap, key=lambda lab: (-abs(np.mean(ap[lab])), lab))[:8]
    group = defaultdict(list)
    with (source / "audit/spectral_retrieval_per_query.csv").open(
        encoding="utf-8"
    ) as handle:
        for r in csv.DictReader(handle):
            lab = r["category"]
            if lab in labels:
                if int(r["same_class_candidates"]) != 8:
                    raise ValueError("Invalid group support per query.")
                group[(lab, int(r["quartile"]), int(r["fold"]))].append(
                    (int(r["MAPLE_hits_in_32"]), int(r["AudioMosaic_hits_in_32"]))
                )
    with dest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "rank",
                "category",
                "quartile",
                "fold",
                "MAPLE_hits",
                "AudioMosaic_hits",
                "candidates",
            )
        )
        for rank, lab in enumerate(labels, start=1):
            for q in range(1, 5):
                for f in range(1, 6):
                    hits = group[(lab, q, f)]
                    if len(hits) != 8:
                        raise ValueError("Expected eight queries in every class-fold.")
                    maple, mosaic = np.sum(hits, axis=0)
                    writer.writerow((rank, lab, q, f, maple, mosaic, 8 * len(hits)))


def load_counts(path):
    values = {}
    ranks = {}
    with path.open(encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            rank, lab = int(r["rank"]), r["category"]
            if ranks.setdefault(rank, lab) != lab:
                raise ValueError("Inconsistent class ordering.")
            key = lab, int(r["quartile"]), int(r["fold"])
            total, a, m = (
                int(r[k]) for k in ("candidates", "AudioMosaic_hits", "MAPLE_hits")
            )
            if key in values or total != 64 or min(a, m) < 0 or max(a, m) > total:
                raise ValueError("Invalid or repeated fold measurement.")
            values[key] = 100 * (m - a) / total
    if (
        set(ranks) != set(range(1, 9))
        or len(values) != 160
        or len(set(ranks.values())) != 8
    ):
        raise ValueError(
            "Expected eight classes, each with four quartiles and five folds."
        )
    return [ranks[i] for i in range(1, 9)], values


def render(labels, data, dest, font):
    path = regular_times(font)
    colors = ("#8ED3C7", "#7FB1D3", "#D9D9D9", "#FFED6F")
    xs = np.arange(4)
    folds = {
        lab: np.array([[data[lab, q, f] for f in range(1, 6)] for q in range(1, 5)])
        for lab in labels
    }
    low = min(-24, int(np.floor(min(x.min() for x in folds.values()) / 10) * 10) - 2)
    high = max(33, int(np.ceil(max(x.max() for x in folds.values()) / 10) * 10) + 2)
    ticks = np.arange(np.ceil(low / 10) * 10, high, 10, dtype=int)
    ordered = sorted(
        labels, key=lambda lab: (-folds[lab][-1].mean(), labels.index(lab))
    )

    panel_width = 1.28
    panel_height = panel_width * 182.5 / 122
    col_gap = panel_width * 38.4 / 122
    row_gap = 0.31
    left, right, top, bottom = 0.60, 0.09, 0.23, 0.36
    width = left + 4 * panel_width + 3 * col_gap + right
    height = top + 2 * panel_height + row_gap + bottom
    style = {
        "font.family": font_manager.FontProperties(fname=path).get_name(),
        "font.weight": "normal",
        "axes.titleweight": "normal",
        "axes.labelweight": "normal",
        "text.color": "black",
        "pdf.fonttype": 42,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 4, figsize=(width, height), sharey=True)
        fig.subplots_adjust(
            left=left / width,
            right=1 - right / width,
            top=1 - top / height,
            bottom=bottom / height,
            wspace=col_gap / panel_width,
            hspace=row_gap / panel_height,
        )
        n_dots = 0
        for ax, lab in zip(axes.flat, ordered):
            values = folds[lab]
            ax.set_xlim(-0.60, 3.60)
            ax.set_ylim(low, high)
            ax.set_xticks([])
            ax.set_yticks(ticks, [f"{v:+d}" if v else "0" for v in ticks])
            ax.tick_params(
                axis="y",
                labelleft=True,
                labelsize=8.6,
                direction="out",
                width=0.50,
                length=2.2,
                pad=2.0,
                colors="black",
            )
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E8E8E8", linewidth=0.58)
            bars = ax.bar(
                xs,
                values.mean(axis=1),
                width=24 / 29,
                color=colors,
                edgecolor="none",
                zorder=2,
            )
            ax.axhline(0, color="#777777", linewidth=0.48, zorder=3)
            for x, row in zip(xs, values):
                x_points = np.full(5, float(x))
                for val in np.unique(row):
                    same = np.flatnonzero(row == val)
                    x_points[same] += (
                        np.arange(len(same)) - (len(same) - 1) / 2
                    ) * 0.145
                dots = ax.scatter(
                    x_points,
                    row,
                    s=8.0,
                    facecolors="#47505A",
                    edgecolors="white",
                    linewidths=0.28,
                    zorder=4,
                )
                n_dots += len(dots.get_offsets())
            ax.set_title(
                LABELS.get(lab, lab.replace("_", " ").capitalize()),
                fontsize=10.7,
                pad=3.2,
            )
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#202020")
                spine.set_linewidth(0.67)
            np.testing.assert_allclose(
                [b.get_height() for b in bars], values.mean(axis=1)
            )
        assert n_dots == 160

        fig.text(
            0.019,
            (bottom + panel_height + row_gap / 2) / height,
            "Recall@32 difference (pp)",
            rotation=90,
            ha="center",
            va="center",
            fontsize=9.5,
        )
        legend_labels = ("Near", "Q2", "Q3", "Far", "Individual fold")
        handles = [Patch(facecolor=c, edgecolor="none") for c in colors]
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                markersize=3.0,
                linestyle="none",
                markerfacecolor="#47505A",
                markeredgewidth=0,
            )
        )
        fig.legend(
            handles,
            legend_labels,
            loc="center",
            bbox_to_anchor=((left + (width - left - right) / 2) / width, 0.14 / height),
            ncol=5,
            frameon=False,
            handlelength=1.65,
            handletextpad=0.48,
            columnspacing=1.25,
            borderpad=0.30,
            fontsize=8.6,
        )
        fig.canvas.draw()
        for artist in fig.findobj(matplotlib.text.Text):
            if artist.get_text():
                artist.set_fontproperties(
                    font_manager.FontProperties(fname=path, size=artist.get_fontsize())
                )
        fig.savefig(
            dest.with_suffix(".pdf"),
            facecolor="white",
            metadata={"Title": "ESC-50 same-class retrieval by spectral distance"},
        )
        fig.savefig(dest.with_suffix(".png"), facecolor="white", dpi=320)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        help="Full original ESC-50 spectral-analysis directory, to regenerate counts.",
    )
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("esc50_spectral_retrieval"))
    p.add_argument("--font", type=Path)
    args = p.parse_args()
    if args.source:
        compact_data(args.source, args.data)
    labels, data = load_counts(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    render(labels, data, args.output, args.font)


if __name__ == "__main__":
    main()
