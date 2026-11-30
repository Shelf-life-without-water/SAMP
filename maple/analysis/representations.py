import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from .events import Readout
from ..data import wavefile
from .plot_spectral import compact_data, load_counts, render
from .retrieval import (
    MODELS,
    N_CASES,
    align,
    check_spectral_distance,
    cosine_matrix,
    official_rows,
    ranked,
    retrieval_ap,
    save_table,
    selection_check,
    spectral_summary,
)
from .spectra import profile


def extract(a):
    source = Path(a.esc_root)
    out = Path(a.out)
    (out / "features").mkdir(parents=True, exist_ok=True)
    meta = source / "meta/esc50.csv"
    rows = official_rows(meta.read_bytes())
    names = [r["filename"] for r in rows]
    shutil.copyfile(meta, out / "esc50.csv")
    bands = np.stack([profile(source / "audio" / n) for n in names])
    np.savez_compressed(
        out / "esc50_spectral_profiles.npz", filename=names, bands=bands
    )
    for label, ckpt in zip(MODELS, (a.mosaic, a.maple)):
        model = Readout(
            label.lower(), ckpt, a.architecture, a.device, "mixture", a.assets
        )
        chunks = []
        for i in range(0, len(names), a.batch):
            waves = [wavefile(source / "audio" / n) for n in names[i : i + a.batch]]
            chunks.append(model.clips(torch.from_numpy(np.stack(waves))).numpy())
        np.savez_compressed(
            out / "features" / (label.lower() + "_esc50.npz"),
            id=names,
            **{label: np.concatenate(chunks)},
        )
        del model


def score(a):
    base, out = Path(a.source), Path(a.out)
    audit = out / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    rows = official_rows((base / "esc50.csv").read_bytes())
    names = [r["filename"] for r in rows]
    labels = np.array([r["category"] for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    sources = np.array([r["src_file"] for r in rows])
    similarities = []
    for model in MODELS:
        with np.load(
            base / "features" / (model.lower() + "_esc50.npz"), allow_pickle=False
        ) as z:
            similarities.append(
                cosine_matrix(align(z["id"].astype(str), z[model], names))
            )
    ap = []
    for i, r in enumerate(rows):
        g = np.flatnonzero((folds != folds[i]) & (sources != sources[i]))
        row = dict(filename=names[i], category=labels[i], fold=int(folds[i]))
        for model, sim in zip(MODELS, similarities):
            order = ranked(i, g, sim)
            row[model + "_AP_pct"] = 100 * retrieval_ap(
                sim[i, order], labels[order], labels[i]
            )
        ap.append(row)
    save_table(out / "esc50_neighbor_counts.csv", ap)
    held = selection_check(labels, folds, sources, similarities)
    save_table(audit / "heldout_class_selection.csv", held)
    spectral = check_spectral_distance(
        rows, labels, folds, sources, similarities, base / "esc50_spectral_profiles.npz"
    )
    strata, by_class = spectral_summary(spectral)
    save_table(audit / "spectral_retrieval_per_query.csv", spectral)
    save_table(audit / "spectral_retrieval_by_class.csv", by_class)
    compact_data(out, out / "spectral_retrieval_folds.csv")
    labs, counts = load_counts(out / "spectral_retrieval_folds.csv")
    render(labs, counts, out / "spectral_retrieval", a.font)
    picked = [r for r in held if r["discovery_rank"] <= N_CASES]
    summary = dict(
        map_pct={m: float(np.mean([r[m + "_AP_pct"] for r in ap])) for m in MODELS},
        distance_quartiles=strata,
        held_out_agreement=int(sum(r["direction_agrees"] for r in picked)),
        comparisons=len(picked),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("extract")
    for k in ("esc-root", "maple", "out"):
        s.add_argument("--" + k, required=True)
    s.add_argument("--mosaic")
    s.add_argument("--architecture", default="configs/model.json")
    s.add_argument("--assets", default="assets")
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    s = sub.add_parser("score")
    s.add_argument("--source", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--font", type=Path)
    a = p.parse_args()
    (extract if a.action == "extract" else score)(a)


if __name__ == "__main__":
    main()
