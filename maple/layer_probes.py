import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import torch

from .checkpoints import read_weights
from .data import guard_holdout
from .evaluate import score
from .features import read_cache
from .probe import LinearHead, fit, predict, signature


def names(layers):
    return [str(i) for i in range(layers)] + ["weighted", "attentive"]


def train(a):
    x, _, _, info = read_cache(a.train, "train")
    if not info["all_layers"]:
        raise ValueError("Extract the individual block outputs with --all-layers")
    a.out.mkdir(parents=True, exist_ok=True)
    for head in names(x.shape[1]):
        fit(
            SimpleNamespace(**(vars(a) | {"head": head, "out": a.out / (head + ".pt")}))
        )


def evaluate(a):
    x, y, rows, info = read_cache(a.test, "test")
    records = []
    for name in names(x.shape[1]):
        saved = read_weights(a.checkpoints / (name + ".pt"))
        if (
            saved["kind"] != "probe"
            or saved["head"] != name
            or saved["signature"] != signature(info)
        ):
            raise ValueError("Input cache does not match the fitted layer readouts")
        guard_holdout(rows, saved["train_groups"])
        guard_holdout(rows, saved.get("validation_groups", []))
        if saved["metric"] != "map":
            raise ValueError("Layer-probe plots use AudioSet mAP")
        net = LinearHead(name, *saved["shape"]).to(a.device)
        net.load_state_dict(saved["state"])
        s = score(y, predict(net, x, a.device, a.batch), "map")
        records.append(dict(model=a.name, readout=name, map_pct=s))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


def plot(a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_model = {}
    for file in a.csv:
        with file.open(newline="") as f:
            for r in csv.DictReader(f):
                source = by_model.setdefault(r["model"], {})
                if r["readout"] in source:
                    raise ValueError("Duplicate model and readout")
                source[r["readout"]] = float(r["map_pct"])
    fig, ax = plt.subplots(figsize=(5.1, 2.65), layout="constrained")
    n = max(len([k for k in row if k.isnumeric()]) for row in by_model.values())
    for i, (name, row) in enumerate(by_model.items()):
        if set(row) != set(names(n)):
            raise ValueError(f"Incomplete layer results for {name}")
        color = "#202734" if name.lower() == "maple" else plt.get_cmap("tab10")(i % 10)
        line = ax.plot(
            range(n),
            [row[str(k)] for k in range(n)],
            label=name,
            marker="o",
            ms=3,
            lw=1.6,
            color=color,
        )[0]
        ax.scatter(
            [n + 0.5, n + 2.2],
            [row["weighted"], row["attentive"]],
            s=22,
            color=line.get_color(),
        )
    ax.axvline(n - 0.15, color=".6", lw=0.8, ls=":")
    ax.set_xticks(
        [*range(n), n + 0.5, n + 2.2],
        [*map(str, range(n)), "Weighted\nsum", "Attentive"],
        fontsize=7,
    )
    ax.set(xlabel="Layer index", ylabel="AS-20K mAP (%)")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, ncol=min(3, len(by_model)), fontsize=7)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    t = sub.add_parser("fit")
    t.add_argument("--train", required=True)
    t.add_argument("--val", required=True)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--seed", type=int, default=42)
    e = sub.add_parser("evaluate")
    e.add_argument("--checkpoints", type=Path, required=True)
    e.add_argument("--test", required=True)
    e.add_argument("--name", default="MAPLE")
    for s in (t, e):
        s.add_argument("--batch", type=int, default=512)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
    q = sub.add_parser("plot")
    q.add_argument("--csv", type=Path, nargs="+", required=True)
    q.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    {"fit": train, "evaluate": evaluate, "plot": plot}[a.action](a)


if __name__ == "__main__":
    main()
