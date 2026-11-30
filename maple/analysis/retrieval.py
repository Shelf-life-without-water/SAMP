import csv
import io
from collections import Counter
import numpy as np

MODELS = ("AudioMosaic", "MAPLE")
N_CASES = 8
CUTOFFS = (10, 32, 64)


def official_rows(meta):
    rows = list(csv.DictReader(io.StringIO(meta.decode("utf-8-sig"))))
    rows.sort(key=lambda r: r["filename"])
    counts = Counter((r["category"], int(r["fold"])) for r in rows)
    if (
        len(rows) != 2000
        or len({r["filename"] for r in rows}) != 2000
        or {int(r["fold"]) for r in rows} != {1, 2, 3, 4, 5}
        or len(counts) != 250
        or set(counts.values()) != {8}
        or any(not r["src_file"] for r in rows)
    ):
        raise ValueError(
            "Expected the official balanced ESC-50 metadata and five folds."
        )
    return rows


def align(ids, vectors, names):
    ids = list(ids)
    if (
        len(ids) != len(set(ids))
        or set(names) != set(ids)
        or vectors.shape != (2000, 768)
        or vectors.dtype.kind != "f"
        or not np.isfinite(vectors).all()
    ):
        raise ValueError(
            "The encoder archive must cover exactly 2,000 unique ESC-50 IDs with finite 768-D vectors."
        )
    order = {name: i for i, name in enumerate(ids)}
    return vectors[[order[n] for n in names]].astype(np.float64)


def cosine_matrix(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (norms < 1e-12).any():
        raise ValueError("Undefined cosine for zero-length vector.")
    x = x / norms
    return np.clip(x @ x.T, -1, 1)


def retrieval_ap(scores, labels, name):

    hits = (labels == name).astype(np.int64)
    n_rel = int(hits.sum())
    if n_rel == 0:
        raise ValueError("Empty relevant gallery.")
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    tp = np.cumsum(hits)[ends]
    return float(np.dot(np.diff(np.r_[0, tp]), tp / (ends + 1)) / n_rel)


def save_table(path, rows):
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8") as f:
        t = csv.DictWriter(f, fieldnames=list(rows[0]))
        t.writeheader()
        t.writerows(rows)


def ranked(query, gallery, sim):
    return gallery[np.argsort(-sim[query, gallery], kind="stable")]


def selection_check(labels, folds, sources, similarities):
    classes = sorted(set(labels))
    records = []
    for held in sorted(set(folds)):
        test = folds == held
        pool = (~test) & ~np.isin(sources, sources[test])
        queries = np.flatnonzero(pool | test)
        changes = np.full(len(labels), np.nan)
        for i in queries:
            gallery = np.flatnonzero(
                pool & (folds != folds[i]) & (sources != sources[i])
            )
            scores = []
            for sim in similarities:
                order = ranked(i, gallery, sim)
                scores.append(retrieval_ap(sim[i, order], labels[order], labels[i]))
            changes[i] = 100 * (scores[1] - scores[0])
        discovery = {
            lab: float(changes[(labels == lab) & pool].mean()) for lab in classes
        }
        order = sorted(classes, key=lambda c: (-abs(discovery[c]), c))
        for rank, lab in enumerate(order, 1):
            mask = labels == lab
            delta = float(changes[mask & test].mean())
            records.append(
                dict(
                    outer_fold=int(held),
                    category=lab,
                    discovery_rank=rank,
                    discovery_queries=int((mask & pool).sum()),
                    discovery_delta_pp=discovery[lab],
                    test_queries=int((mask & test).sum()),
                    test_delta_pp=delta,
                    direction_agrees=int(discovery[lab] * delta > 0),
                )
            )
    return records


def check_spectral_distance(rows, labels, folds, sources, similarities, profiles):
    names = [r["filename"] for r in rows]
    with np.load(profiles, allow_pickle=False) as data:
        np.testing.assert_array_equal(names, data["filename"])
        bands = data["bands"]
    if bands.shape != (len(rows), 64) or np.any(bands < 0):
        raise ValueError("Expected nonnegative 64-band spectral energy distributions.")
    np.testing.assert_allclose(bands.sum(axis=1), 1.0)
    roots = np.sqrt(bands)

    spectral_distance = np.maximum(0, 1 - roots @ roots.T)
    records = []
    for i, label in enumerate(labels):
        gallery = np.flatnonzero((folds != folds[i]) & (sources != sources[i]))
        positives = gallery[labels[gallery] == label]
        if len(positives) != 32:
            raise ValueError(f"Unexpected same-class support for {names[i]}.")
        positives = positives[
            np.argsort(spectral_distance[i, positives], kind="stable")
        ]
        ranks = np.empty((2, len(labels)), dtype=int)
        for m, sim in enumerate(similarities):
            ranks[m, ranked(i, gallery, sim)] = np.arange(1, len(gallery) + 1)
        for quartile, group in enumerate(np.split(positives, 4), 1):
            r = dict(
                filename=names[i],
                category=label,
                fold=int(folds[i]),
                quartile=quartile,
                same_class_candidates=len(group),
            )
            for m, model in enumerate(MODELS):
                for k in CUTOFFS:
                    r[f"{model}_hits_in_{k}"] = int(np.sum(ranks[m, group] <= k))
            records.append(r)
    return records


def spectral_summary(records):
    all_classes = sorted({r["category"] for r in records})
    classes = np.array([r["category"] for r in records])
    folds = np.array([r["fold"] for r in records])
    quartiles = np.array([r["quartile"] for r in records])
    support = np.array([r["same_class_candidates"] for r in records])
    rng = np.random.default_rng(20261129)
    resamples = rng.integers(len(all_classes), size=(20000, len(all_classes)))
    summary = {}
    per_class = []
    for k in CUTOFFS:
        hits = np.array([[r[f"{m}_hits_in_{k}"] for m in MODELS] for r in records])
        gains = np.empty((len(all_classes), 4))
        class_rates = np.empty((len(all_classes), 4, 2))
        for c, lab in enumerate(all_classes):
            for q in range(1, 5):
                mask = (classes == lab) & (quartiles == q)
                rates = 100 * hits[mask].sum(axis=0) / support[mask].sum()
                class_rates[c, q - 1] = rates
                gains[c, q - 1] = rates[1] - rates[0]
                per_class.append(
                    dict(
                        category=lab,
                        k=k,
                        quartile=q,
                        AudioMosaic_recall_pct=rates[0],
                        MAPLE_recall_pct=rates[1],
                        delta_pp=gains[c, q - 1],
                    )
                )
        contrast = gains[:, -1] - gains[:, 0]
        limits = np.quantile(contrast[resamples].mean(axis=1), [0.025, 0.975])
        fold_contrasts = {}
        for fold in sorted(set(folds)):
            delta_near_far = []
            for quartile in (1, 4):
                mask = (folds == fold) & (quartiles == quartile)
                counts = hits[mask].sum(axis=0)
                delta_near_far.append(
                    100 * (counts[1] - counts[0]) / support[mask].sum()
                )
            fold_contrasts[int(fold)] = float(delta_near_far[1] - delta_near_far[0])
        summary[k] = {
            "quartiles_nearest_to_farthest": [
                {
                    MODELS[0]: float(v[0]),
                    MODELS[1]: float(v[1]),
                    "delta_pp": float(v[1] - v[0]),
                }
                for v in class_rates.mean(axis=0)
            ],
            "far_minus_near_gain_pp": float(contrast.mean()),
            "far_minus_near_gain_pp_each_fold": fold_contrasts,
            "class_resampling_interval_pp": limits.tolist(),
            "class_resampling": "Percentiles from 20,000 paired resamples of 50 whole classes, with the observed query galleries held fixed.",
        }
    return summary, per_class
