import csv
import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly


@dataclass(frozen=True)
class Clip:
    name: str
    fold: int
    label: int
    category: str
    source: str


METRICS = ("clean_r2_pct", "equal_both_top2_pct", "weak_m6_r2_pct", "weak_m12_r2_pct")
RMS_REF = 0.05


def locate_dataset(root):

    root = Path(root).expanduser()
    roots = [root, root / "raw", root / "ESC-50-master", root / "ESC-50"]
    ready = root / "fold1" / "READY.json"
    if ready.is_file():
        raw = json.loads(ready.read_text()).get("raw_root")
        if raw:
            roots += [Path(raw).expanduser()]
    if root.name == "audio":
        roots += [root.parent]
    meta_candidates = [r / "meta" / "esc50.csv" for r in roots]
    meta = next((p for p in meta_candidates if p.is_file()), None)
    if meta is None:
        raise FileNotFoundError(f"ESC-50 meta/esc50.csv missing under {root}")
    with meta.open(newline="") as f:
        first_name = next(csv.DictReader(f))["filename"]
    for r in roots:
        for folder in (r / "audio", r, r / "raw" / "audio", r / "raw"):
            if (folder / first_name).is_file():
                return meta, folder
    raise FileNotFoundError(f"ESC-50 audio files not found under {root}")


def read_metadata(meta, folder):
    with meta.open(newline="") as f:
        clips = sorted(
            (
                Clip(
                    r["filename"],
                    int(r["fold"]),
                    int(r["target"]),
                    r["category"],
                    r["src_file"].strip(),
                )
                for r in csv.DictReader(f)
            ),
            key=lambda x: x.name,
        )
    counts = Counter((c.fold, c.label) for c in clips)
    if counts != Counter({(f, y): 8 for f in range(1, 6) for y in range(50)}):
        raise ValueError("Expected the 2,000 official ESC-50 clips (8/class/fold).")
    if len({c.name for c in clips}) != len(clips) or any(not c.source for c in clips):
        raise ValueError("Duplicate filenames or missing source IDs in metadata.")
    missing = [c.name for c in clips if not (folder / c.name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} ESC-50 WAV files missing, first: {missing[0]}"
        )
    return clips


def read_wave(path):
    rate, pcm = wavfile.read(path)
    if rate != 44100 or pcm.shape != (5 * rate,) or pcm.dtype != np.dtype("int16"):
        raise ValueError(
            f"Expected official mono 44.1 kHz, 5 s, int16 ESC-50 audio: {path}"
        )
    wave = resample_poly(pcm.astype(np.float32) / 32768.0, 160, 441)
    wave -= np.mean(wave, dtype=np.float64)
    rms = math.sqrt(np.mean(wave.astype(np.float64) ** 2))
    if wave.shape != (80000,) or not np.isfinite(rms) or rms <= 1e-9:
        raise ValueError(f"Invalid resampled waveform or zero RMS: {path}")
    return wave * np.float32(RMS_REF / rms)


def peak_safe(wave):

    peak = float(np.max(np.abs(wave)))
    if peak > 0.98:
        return wave * np.float32(0.98 / peak)
    return wave


def mix(target, companion, db):

    return peak_safe(np.float32(10 ** (db / 20.0)) * target + companion)


def pairs_for_fold(clips, indices, rounds, rng):

    by_class = {}
    for i in indices:
        by_class.setdefault(clips[i].label, []).append(i)
    classes = list(map(int, rng.permutation(sorted(by_class))))
    n = len(classes)
    if n % 2 or not (1 <= rounds <= n - 1):
        raise ValueError(
            f"pairs_per_clip must be in [1,{n - 1}] for an even class count"
        )
    all_pairs = []
    for _ in range(rounds):
        for a, b in zip(classes[: n // 2], reversed(classes[n // 2 :])):
            aa, bb = by_class[a], by_class[b]
            if len(aa) != len(bb):
                raise ValueError("Within-fold class sizes differ")
            cost = rng.random((len(aa), len(bb)))
            conflict = np.array(
                [[clips[i].source == clips[j].source for j in bb] for i in aa]
            )
            cost[conflict] += len(aa) + 1
            ii, jj = linear_sum_assignment(cost)
            if conflict[ii, jj].any():
                raise ValueError(f"No source-disjoint matching for classes {a} and {b}")
            all_pairs += [(aa[i], bb[j]) for i, j in zip(ii, jj)]
        classes = [classes[0], classes[-1], *classes[1:-1]]
    return all_pairs


def normalize(rows):
    rows = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms < 1e-12):
        raise ValueError("Invalid embedding or zero class prototype")
    return rows / norms


def prototypes(clips, features, fold):
    sources = {c.source for c in clips if c.fold == fold}
    support = np.array(
        [i for i, c in enumerate(clips) if c.fold != fold and c.source not in sources]
    )
    labels = np.array([c.label for c in clips])
    means = []
    support_counts = []
    for y in sorted(set(labels)):
        group = support[labels[support] == y]
        if not len(group):
            raise ValueError(
                f"Class {y} has no source-disjoint support for fold {fold}"
            )
        means.append(features[group].mean(axis=0))
        support_counts.append(len(group))
    return normalize(means), support_counts


def top2_credit(scores, labels):

    cutoff = np.partition(scores, -2)[-2]
    if any(scores[y] < cutoff for y in labels):
        return 0.0
    requested_ties = sum(scores[y] == cutoff for y in labels)
    if not requested_ties:
        return 1.0
    slots = 2 - int(np.sum(scores > cutoff))
    tied = int(np.sum(scores == cutoff))
    if requested_ties > slots:
        return 0.0
    return math.comb(slots, requested_ties) / math.comb(tied, requested_ties)


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def embed(encoder, waves):
    import torch

    batch = torch.from_numpy(np.stack(waves))
    with torch.inference_mode():
        values = encoder.clips(batch).detach().cpu().float().numpy()
    if values.ndim != 2 or values.shape[0] != len(waves):
        raise ValueError(f"Invalid clip embeddings with shape {values.shape}")
    return normalize(values)


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def run(args, encoder):
    if args.batch_size < 1 or not (1 <= args.pairs_per_clip <= 49) or args.seed < 0:
        raise ValueError(
            "Use positive batch size, pairs-per-clip in 1..49 and nonnegative seed."
        )
    meta, folder = locate_dataset(args.esc_root)
    clips = read_metadata(meta, folder)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    measurements = np.zeros((len(clips), len(METRICS)), dtype=np.float64)
    fold_classes, fold_rows, pair_rows = [], [], []
    clean_chunks = []
    print(f"[{args.model}] clean ESC-50 embeddings ({len(clips)} clips)", flush=True)
    for group in batches(clips, args.batch_size):
        clean_chunks.append(
            embed(encoder, [peak_safe(read_wave(folder / c.name)) for c in group])
        )
    clean = np.concatenate(clean_chunks)
    plan_hash = hashlib.sha256()
    cohort = hashlib.sha256()
    for c in clips:
        cohort.update(f"{c.fold}\t{c.name}\t{c.source}\t{c.label}\n".encode())
    for fold in range(1, 6):
        indices = [i for i, c in enumerate(clips) if c.fold == fold]
        proto, support_counts = prototypes(clips, clean, fold)
        for i, scores in zip(indices, clean[indices] @ proto.T):
            measurements[i, 0] = top2_credit(scores, [clips[i].label])
        pairs = pairs_for_fold(
            clips,
            indices,
            args.pairs_per_clip,
            np.random.default_rng(np.random.SeedSequence([args.seed, fold])),
        )
        wave = {i: read_wave(folder / clips[i].name) for i in indices}
        fold_pairs = []
        for i, j in pairs:
            a, b = clips[i], clips[j]
            pair_key = f"{fold}\t{a.name}\t{a.label}\t{b.name}\t{b.label}\n".encode()
            plan_hash.update(pair_key)
            cohort.update(pair_key)
            fold_pairs.append(
                dict(
                    fold=fold,
                    clip_a=a.name,
                    class_a=a.category,
                    source_a=a.source,
                    clip_b=b.name,
                    class_b=b.category,
                    source_b=b.source,
                )
            )
        print(
            f"[{args.model}] fold {fold}/5, {len(pairs)} pairs, {5 * len(pairs)} mixtures",
            flush=True,
        )
        for db, reverse, col, key in [
            (0, False, 1, "both_at_0"),
            (-6, False, 2, "a_at_m6"),
            (-6, True, 2, "b_at_m6"),
            (-12, False, 3, "a_at_m12"),
            (-12, True, 3, "b_at_m12"),
        ]:
            for rows in batches(range(len(pairs)), args.batch_size):
                oriented = [pairs[k][::-1] if reverse else pairs[k] for k in rows]
                feats = embed(encoder, [mix(wave[i], wave[j], db) for i, j in oriented])
                for k, (i, j), score in zip(rows, oriented, feats @ proto.T):
                    labels = (
                        [clips[i].label, clips[j].label]
                        if db == 0
                        else [clips[i].label]
                    )
                    hit = top2_credit(score, labels)
                    fold_pairs[k][key] = hit
                    measurements[i, col] += hit
                    if db == 0:
                        measurements[j, col] += hit
        measurements[indices, 1:] /= args.pairs_per_clip
        pair_rows.extend(fold_pairs)
        for y, n_support in enumerate(support_counts):
            subset = [i for i in indices if clips[i].label == y]
            row = dict(
                fold=fold,
                class_id=y,
                category=clips[subset[0]].category,
                query_clips=len(subset),
                prototype_clips=n_support,
            )
            row.update(zip(METRICS, 100 * measurements[subset].mean(axis=0)))
            fold_classes.append(row)
        result = dict(fold=fold)
        for metric in METRICS:
            result[metric] = float(
                np.mean([r[metric] for r in fold_classes if r["fold"] == fold])
            )
        fold_rows.append(result)
    write_csv(out / "pair_scores.csv", pair_rows)
    write_csv(out / "class_fold.csv", fold_classes)
    write_csv(out / "folds.csv", fold_rows)
    write_csv(
        out / "clip_scores.csv",
        [
            dict(
                clip_id=c.name,
                source=c.source,
                fold=c.fold,
                category=c.category,
                **dict(zip(METRICS, 100 * v)),
            )
            for c, v in zip(clips, measurements)
        ],
    )
    summary = {
        "task": "mixture",
        "model": args.model,
        "unit": "percent",
        "n_clips": len(clips),
        "n_pairs": len(pair_rows),
        "n_mixtures": 5 * len(pair_rows),
        "pairs_per_clip": args.pairs_per_clip,
        "seed": args.seed,
        "cohort_sha256": cohort.hexdigest(),
        "pair_plan_sha256": plan_hash.hexdigest(),
        "rms_reference": RMS_REF,
        "snr_definition": "full-clip RMS after 16 kHz resampling and DC removal",
        "averaging": "macro over classes within each held-out fold, then over five folds",
        **{
            metric: float(np.mean([r[metric] for r in fold_rows])) for metric in METRICS
        },
    }
    tmp = out / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(tmp, out / "summary.json")
    return summary
