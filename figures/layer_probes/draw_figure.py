import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    folder = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description="Draw the paper's AS-20K layer probe comparison"
    )
    p.add_argument("output", type=Path)
    p.add_argument("--csv", type=Path, default=folder / "maple.csv")
    args = p.parse_args()
    keys = [*map(str, range(12)), "weighted", "attentive"]
    with args.csv.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["model"].upper() == "MAPLE"]
    values = {r["readout"]: float(r["map_pct"]) for r in rows}
    if len(rows) != len(keys) or set(values) != set(keys):
        raise ValueError("Expected twelve MAPLE layers and two pooled readouts")
    y = np.asarray([values[k] for k in keys])
    if not np.all((0 <= y) & (y <= 35)):
        raise ValueError(
            "This paper backdrop spans 0–35% mAP. Use maple layer-probes plot for a different scale."
        )
    g = json.loads((folder / "coordinates.json").read_text())
    width, height = g["width"], g["height"]
    dpi = 240
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(
        plt.imread(folder / "baseline_panel.png"),
        extent=(0, width, height, 0),
        interpolation="none",
    )
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    x = np.asarray(g["x"])
    y = g["zero_y"] - y * g["pixels_per_point"]
    pt = 72 / dpi
    for color, line in (("white", 8), ("#202734", 5.2)):
        ax.plot(x[:12], y[:12], color=color, lw=line * pt, solid_capstyle="round")
    for indices, diameter in ((slice(0, 12), 12.4), (slice(12, None), 16.4)):
        ax.plot(
            x[indices],
            y[indices],
            ls="none",
            marker="o",
            ms=diameter * pt,
            mfc="#202734",
            mec="white",
            mew=1.3 * pt,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=dpi, pad_inches=0)
    plt.close(fig)


if __name__ == "__main__":
    main()
