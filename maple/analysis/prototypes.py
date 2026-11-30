import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

MODELS = ("AudioMosaic", "MAPLE")
SHOTS = (1, 2, 4, 8, 16, "all")


def normalize(x):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norms <= 0) or not np.all(np.isfinite(x)):
        raise ValueError("Invalid feature or zero norm.")
    return x / norms


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def load_features(path, model, names):
    with np.load(path, allow_pickle=False) as z:
        ids = z["id"].tolist()
        if len(ids) != len(set(ids)) or set(ids) != set(names):
            raise ValueError(f"{model} recording IDs mismatch.")
        index = {n: i for i, n in enumerate(ids)}
        v = z[model][[index[n] for n in names]].astype(np.float64)
    if v.shape != (2000, 768):
        raise ValueError(f"{model} feature shape mismatch.")
    return normalize(v)


def evaluate_fold(features, queries, target, supports, permutations, episodes):

    Q = features[queries]
    out = {}
    for shot in SHOTS:
        n = 1 if shot == "all" else episodes
        scores = np.empty((n, len(Q), len(supports)), dtype=np.float64)
        direct = np.empty((len(Q), len(supports)))
        for c, idx in enumerate(supports):
            bank = features[idx]
            if shot == "all":
                mask = np.ones((1, len(idx)))
                direct_support = bank
            else:
                choice = permutations[c][:, :shot]
                mask = np.zeros((n, len(idx)))
                np.put_along_axis(mask, choice, 1.0, axis=1)
                direct_support = bank[choice[0]]
            gram = bank @ bank.T
            norm = np.sqrt(np.sum((mask @ gram) * mask, axis=1, keepdims=True))
            sim = mask @ (bank @ Q.T) / norm
            scores[:, :, c] = sim
            direct[:, c] = Q @ normalize(direct_support.mean(axis=0))
        np.testing.assert_allclose(scores[0], direct, atol=1e-12)
        np.testing.assert_array_equal(scores[0].argmax(axis=1), direct.argmax(axis=1))
        out[shot] = np.sum(scores.argmax(axis=2) == target[queries], axis=1)
    return out


def summary(per_fold):
    rows = []
    for s in SHOTS:
        sample = [r for r in per_fold if r["shot"] == s]
        m = [r["MAPLE_accuracy_pct"] for r in sample]
        a = [r["AudioMosaic_accuracy_pct"] for r in sample]
        d = [r["delta_pp"] for r in sample]

        se = np.sqrt(sum(r["paired_MC_SE_pp"] ** 2 for r in sample)) / len(sample)
        rows.append(
            dict(
                shot=s,
                AudioMosaic_pct=np.mean(a),
                MAPLE_pct=np.mean(m),
                delta_pp=np.mean(d),
                fold_min_delta_pp=min(d),
                fold_max_delta_pp=max(d),
                n_positive_folds=sum(x > 0 for x in d),
                paired_MC_SE_pp=se,
                fold_deltas_pp="|".join(f"{x:.6f}" for x in d),
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Source folder with esc50.csv and features/*.npz",
    )
    p.add_argument("--out", type=Path, default=Path.cwd())
    p.add_argument("--episodes", type=int, default=400)
    p.add_argument("--seed", type=int, default=20261130)
    args = p.parse_args()
    if args.episodes < 2:
        p.error("At least two support draws are needed to estimate Monte Carlo error.")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.source / "esc50.csv").open() as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["filename"])
    names = [r["filename"] for r in rows]
    target = np.array([int(r["target"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    sources = np.array([r["src_file"] for r in rows])
    labels = sorted(set(target))
    if (
        len(rows) != 2000
        or labels != list(range(50))
        or not all(
            sum((folds == f) & (target == lab)) == 8
            for f in range(1, 6)
            for lab in labels
        )
    ):
        raise ValueError("Expected 50-way, balanced official ESC-50 labels/folds.")
    keys = {"AudioMosaic": "audiomosaic", "MAPLE": "maple"}
    feats = {
        m: load_features(args.source / f"features/{keys[m]}_esc50.npz", m, names)
        for m in MODELS
    }
    seeds = np.random.SeedSequence(args.seed).spawn(5)
    fold_rows = []
    raw_rows = []
    coverage = []
    support_sha = hashlib.sha256()
    for f in range(1, 6):
        rng = np.random.default_rng(seeds[f - 1])
        queries = np.flatnonzero(folds == f)
        allgal = (folds != f) & ~np.isin(sources, sources[queries])
        bank = [np.flatnonzero(allgal & (target == c)) for c in labels]
        if np.intersect1d(sources[queries], sources[allgal]).size:
            raise ValueError("Source leakage.")
        counts = [len(b) for b in bank]
        if min(counts) < 16:
            raise ValueError("Cannot draw a balanced 16-shot episode.")
        for c, b in enumerate(bank):
            ix = np.flatnonzero(target == c)[0]
            coverage.append(
                dict(fold=f, target=c, category=rows[ix]["category"], gallery=len(b))
            )
        perm = [
            np.stack([rng.permutation(len(b)) for _ in range(args.episodes)])
            for b in bank
        ]
        for b, rr in zip(bank, perm):
            support_sha.update(b[rr].astype("<i4").tobytes())
        results = {
            m: evaluate_fold(x, queries, target, bank, perm, args.episodes)
            for m, x in feats.items()
        }
        for s in SHOTS:
            a, m = [100 * results[key][s] / len(queries) for key in MODELS]
            delta = m - a
            for e, (av, mv) in enumerate(zip(a, m)):
                raw_rows.append(
                    dict(
                        fold=f,
                        shot=s,
                        episode=e + 1,
                        AudioMosaic_accuracy_pct=av,
                        MAPLE_accuracy_pct=mv,
                        delta_pp=mv - av,
                    )
                )
            fold_rows.append(
                dict(
                    fold=f,
                    shot=s,
                    episodes=len(delta),
                    n_queries=len(queries),
                    gallery=len(np.flatnonzero(allgal)),
                    supports_per_class_min=min(counts),
                    supports_per_class_max=max(counts),
                    AudioMosaic_accuracy_pct=a.mean(),
                    MAPLE_accuracy_pct=m.mean(),
                    delta_pp=delta.mean(),
                    paired_MC_SE_pp=delta.std(ddof=1) / np.sqrt(len(delta))
                    if len(delta) > 1
                    else 0,
                )
            )
        print("Evaluated fold", f, flush=True)
    agg = summary(fold_rows)
    save_csv(args.out / "prototype_accuracy.csv", agg)
    save_csv(args.out / "prototype_by_fold.csv", fold_rows)
    save_csv(args.out / "support_coverage.csv", coverage)
    save_csv(args.out / "prototype_per_episode.csv", raw_rows)
    checks = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [args.source / "esc50.csv"]
        + [args.source / f"features/{v}_esc50.npz" for v in keys.values()]
    }
    digest = {
        "episodes_per_shot_per_fold": args.episodes,
        "seed": args.seed,
        "support_hash": support_sha.hexdigest(),
        "numpy_version": np.__version__,
        "source_sha256": checks,
    }
    (args.out / "run.json").write_text(json.dumps(digest, indent=2) + "\n")
    for row in agg:
        print(row, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
