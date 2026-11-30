import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

MODELS = ("AudioMosaic", "MAPLE")
GROUPS = ("farthest8", "all32")


def aligned(path, ids_key, features_key, names, shape):
    with np.load(path, allow_pickle=False) as f:
        ids = f[ids_key].astype(str)
        x = np.asarray(f[features_key], dtype=np.float64)
    if len(set(ids)) != len(ids) or set(ids) != set(names):
        raise ValueError(f"{path}: unexpected IDs")
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"{path}: unexpected/nonfinite {features_key}")
    pos = {name: i for i, name in enumerate(ids)}
    return x[[pos[name] for name in names]]


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        csvout = csv.DictWriter(f, fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)


def metrics(x):
    a, m = 100 * np.asarray(x)
    return {
        "AudioMosaic_pct": float(a),
        "MAPLE_pct": float(m),
        "delta_pp": float(m - a),
    }


def run(source, out):
    out.mkdir(parents=True, exist_ok=True)
    files = [
        source / "esc50.csv",
        source / "esc50_spectral_profiles.npz",
        source / "features/audiomosaic_esc50.npz",
        source / "features/maple_esc50.npz",
    ]
    with files[0].open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    rows.sort(key=lambda r: r["filename"])
    names = np.array([r["filename"] for r in rows])
    if len(names) != 2000 or len(set(names)) != len(names):
        raise ValueError("Expected the official 2,000 unique query filenames")
    folds = np.array([int(r["fold"]) for r in rows])
    source_ids = np.array([r["src_file"] for r in rows])
    labs = np.array([r["category"] for r in rows])
    categories, ccode = np.unique(labs, return_inverse=True)
    if len(categories) != 50 or set(folds) != {1, 2, 3, 4, 5}:
        raise ValueError("Unexpected ESC-50 class/fold layout")
    prof = aligned(files[1], "filename", "bands", names, (len(names), 64))
    if np.any(prof < 0) or not np.allclose(prof.sum(axis=1), 1):
        raise ValueError("Expected normalized nonnegative spectral profiles")
    root = np.sqrt(prof)
    h2 = np.maximum(0, 1 - root @ root.T)
    sim = []
    for model, file in zip(MODELS, files[2:]):
        x = aligned(file, "id", model, names, (len(names), 768))
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        if (norm < 1e-12).any():
            raise ValueError("Undefined cosine for at least one example")
        x /= norm
        sim.append(x @ x.T)

    query_rows, class_rows, fold_rows = [], [], []
    digests = [hashlib.sha256() for _ in GROUPS]
    coverage = np.zeros((2, 4), dtype=np.int64)
    ties = np.zeros((2, 2), dtype=np.int64)
    flips = np.zeros((2, 2), dtype=np.int64)
    sq = np.full((2, len(names), 2), np.nan)
    class_indices = [np.flatnonzero(ccode == c) for c in range(50)]
    for i in range(len(names)):
        eligible = (folds != folds[i]) & (source_ids != source_ids[i])
        positives = class_indices[ccode[i]]
        positives = positives[eligible[positives]]
        if len(positives) != 32:
            raise ValueError(f"Unexpected same-class support for {names[i]}")
        positives = positives[np.argsort(h2[i, positives], kind="stable")]
        foils = []
        for c, cand in enumerate(class_indices):
            if c != ccode[i]:
                cand = cand[eligible[cand]]
                if not len(cand):
                    raise ValueError("Empty foil class")
                foils.append(cand[np.argmin(h2[i, cand])])
        foils = np.asarray(foils)
        valid = h2[i, foils][None, :] < h2[i, positives][:, None]
        eligible_counts = valid.sum(axis=1)
        scores = []
        for s in sim:
            diff = s[i, positives][:, None] - s[i, foils][None, :]
            scores.append((diff > 0).astype(float) + 0.5 * (diff == 0))
        for gi, (group, sl) in enumerate(zip(GROUPS, (slice(-8, None), slice(None)))):
            used = valid[sl]
            nfoil = eligible_counts[sl]
            ok = nfoil > 0
            coverage[gi] += [int(ok.any()), int(ok.sum()), int(used.sum()), used.size]
            pidx, fidx = np.where(used)

            triples = np.column_stack(
                (np.full(pidx.size, i), positives[sl][pidx], foils[fidx])
            )
            digests[gi].update(triples.astype("<u4").tobytes(order="C"))
            if ok.any():
                for m in range(2):
                    v = scores[m][sl]
                    ties[gi, m] += ((v == 0.5) & used).sum()
                    flips[gi, m] += ((v == 1) & (scores[1 - m][sl] == 0) & used).sum()
                    sq[gi, i, m] = ((v * used).sum(1)[ok] / nfoil[ok]).mean()
            query_rows.append(
                dict(
                    group=group,
                    filename=names[i],
                    fold=int(folds[i]),
                    category=labs[i],
                    eligible_positives=int(ok.sum()),
                    eligible_triples=int(used.sum()),
                    **metrics(sq[gi, i]),
                )
            )
    summary = {}
    for n, g in enumerate(GROUPS):
        fold_values = []
        for k in range(1, 6):
            class_means = []
            for lab in categories:
                mask = (folds == k) & (labs == lab) & np.isfinite(sq[n, :, 0])
                if not mask.any():
                    raise ValueError(f"No eligible query in {k}, {lab}")
                m = sq[n, mask].mean(axis=0)
                class_rows.append(
                    dict(
                        group=g,
                        fold=k,
                        category=lab,
                        queries=int(mask.sum()),
                        **metrics(m),
                    )
                )
                class_means.append(m)
            kmean = np.mean(class_means, axis=0)
            fold_rows.append(dict(group=g, fold=k, **metrics(kmean)))
            fold_values.append(kmean)
        eligible_q, eligible_p, comparisons, potential = map(int, coverage[n])
        npmax = len(names) * (8 if n == 0 else 32)
        summary[g] = dict(
            **metrics(np.mean(fold_values, axis=0)),
            eligible_queries=eligible_q,
            total_queries=len(names),
            eligible_positives=eligible_p,
            possible_positives=npmax,
            eligible_comparisons=comparisons,
            possible_comparisons=potential,
            judged_comparison_fraction=comparisons / potential,
            mean_eligible_foil_classes_per_covered_positive=comparisons / eligible_p,
            comparison_sha256=digests[n].hexdigest(),
            raw_cosine_ties={model: int(t) for model, t in zip(MODELS, ties[n])},
            wins_against_baseline_loss={
                model: int(v) for model, v in zip(MODELS, flips[n])
            },
        )
    table(out / "index.csv", [dict(index=i, filename=n) for i, n in enumerate(names)])
    table(out / "scores_query.csv", query_rows)
    table(out / "scores_class_fold.csv", class_rows)
    table(out / "scores_fold.csv", fold_rows)
    doc = dict(
        unit="Percent success (ties=half); differences are percentage points",
        gallery="Other folds and different source file from query; shared by both models",
        selection="32 same-class clips ordered by squared Hellinger; top distance quarter and all positives. Nearest foil per other label must be strictly closer. Lexicographic filename breaks ties.",
        aggregation="Equal foil classes per eligible positive, positives per query, queries per fold–class, classes per fold, folds overall. Positives without an eligible foil omitted.",
        digest_definition="SHA256 little-endian uint32 triplets [q,p,f] in query filename, positive distance+filename, foil label order; index.csv maps integers to filenames.",
        inputs_sha256={
            str(f.relative_to(source)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files
        },
        results=summary,
        folds=fold_rows,
    )
    (out / "results.json").write_text(json.dumps(doc, indent=2) + "\n")
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    results = run(a.source, a.out)
    print(json.dumps({k: results[k] for k in ("results", "folds")}, indent=2))


if __name__ == "__main__":
    main()
