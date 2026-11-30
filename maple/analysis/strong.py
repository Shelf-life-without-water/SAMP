from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

from .strong_audio import (
    UnusableDuration,
    manifest_map,
    normalize_clip,
    read_clip,
    video_of,
)

POS, NEG = "PRESENT", "NOT_PRESENT"


def read_labels(path, framed=False, stats=None):
    labels = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_num, line in enumerate(stream, 1):
            row = [s.strip() for s in line.rstrip("\r\n").split("\t")]
            if (
                not row[0]
                or row[0].startswith("#")
                or (len(row) > 1 and "start" in row[1].lower())
            ):
                continue
            if len(row) != (5 if framed else 4):
                raise ValueError(
                    f"{path}:{line_num}: expected {5 if framed else 4} tab-separated columns"
                )
            clip = normalize_clip(row[0])
            mid = sys.intern(row[3])
            if not clip or not mid.startswith("/"):
                raise ValueError(
                    f"{path}:{line_num}: invalid timestamped clip ID or MID: {row[:4]}"
                )

            start, stop = (round(float(x) * 1_000_000) for x in row[1:3])
            counts["rows"] += 1
            if start >= stop or stop <= 0 or start >= 10_000_000:
                counts["empty_or_outside_excluded"] += 1
                continue
            if framed:
                status = row[4]
                if status not in (POS, NEG):
                    raise ValueError(
                        f"{path}:{line_num}: use official audioset_eval_strong_framed_posneg.tsv"
                    )
                if (
                    start < 0
                    or stop > 10_000_000
                    or abs(stop - start - 960_000) > 2_000
                ):
                    counts["incomplete_evaluation_bin_excluded"] += 1
                    continue
                labels[clip][mid].append((start, stop, status == POS))
            else:
                if start < 0 or stop > 10_000_000:
                    counts["support_interval_clipped_to_excerpt"] += 1
                labels[clip][mid].append((max(0, start), min(stop, 10_000_000)))
    if stats is not None:
        stats.update(counts)
    if not labels:
        raise ValueError(f"No usable labels in {path}")
    return labels


def binary_bins(rows):
    status = {}
    for start, end, label in rows:
        key = (start, end)
        if key not in status:
            status[key] = label
        elif status[key] != label:
            status[key] = None
    return [(a, b, v) for (a, b), v in sorted(status.items()) if v is not None]


def eligible(rows):
    return bool(rows) and any(v for _, _, v in rows) and any(not v for _, _, v in rows)


def sample_keys(keys, seed, limit):
    keys = sorted(keys)
    if limit is None or limit == 0:
        return keys
    if limit < 0:
        raise ValueError("Clip limits must be nonnegative (0 = full set)")
    ranked = sorted(keys, key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).digest())
    return sorted(ranked[:limit])


def fingerprint(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps(row, separators=(",", ":"), allow_nan=False).encode())
        h.update(b"\n")
    return h.hexdigest()


def make_plan(args):
    tr_labels, ev_labels = {}, {}
    tr = read_labels(args.strong_train, stats=tr_labels)
    ev_all = read_labels(args.strong_eval, framed=True, stats=ev_labels)

    held_videos = {video_of(clip) for clip in ev_all}
    overlap = sorted(k for k in tr if video_of(k) in held_videos)
    for k in overlap:
        del tr[k]
    ev = {}
    for clip, classes in ev_all.items():
        keep = {}
        for mid, items in classes.items():
            bins = binary_bins(items)
            if eligible(bins):
                keep[mid] = bins
        if keep:
            ev[clip] = keep
    del ev_all
    mids = {mid for group in ev.values() for mid in group}
    tr = {
        clip: kept
        for clip, group in tr.items()
        if (kept := {m: v for m, v in group.items() if m in mids})
    }
    train_paths, tr_info = manifest_map(
        args.audio_train, tr, getattr(args, "segments_train", None)
    )
    eval_paths, ev_info = manifest_map(
        args.audio_eval, ev, getattr(args, "segments_eval", None)
    )
    if args.min_support < 1 or args.min_eval_pairs < 1 or args.batch_size < 1:
        raise ValueError("Positive min_support, min_eval_pairs, batch_size required")
    train = sample_keys(train_paths, args.seed, args.max_train)
    evals = sample_keys(eval_paths, args.seed, args.max_eval)
    selected_train = {k: (train_paths[k], tr[k]) for k in train}
    selected_eval = {k: (eval_paths[k], ev[k]) for k in evals}
    metadata = {
        "train_mapping": tr_info,
        "eval_mapping": ev_info,
        "train_label_rows": tr_labels,
        "eval_label_rows": ev_labels,
        "train_clips_removed_for_shared_eval_video": len(overlap),
        "selected_train_clips": len(train),
        "selected_eval_clips": len(evals),
        "train_clip_ids_sha256": fingerprint(train),
        "eval_clip_ids_sha256": fingerprint(evals),
        "seed": args.seed,
        "min_support_videos": args.min_support,
        "min_eval_clip_class_pairs_per_class": args.min_eval_pairs,
    }
    return selected_train, selected_eval, metadata


def preflight(args):

    train, evals, meta = make_plan(args)
    support = defaultdict(set)
    ev_count = Counter()
    for clip, (_, labels) in train.items():
        for mid in labels:
            support[mid].add(video_of(clip))
    for _, labels in evals.values():
        ev_count.update(labels.keys())
    meta["eligible_classes_before_decoding"] = sum(
        len(support[m]) >= args.min_support and n >= args.min_eval_pairs
        for m, n in ev_count.items()
    )
    if not meta["eligible_classes_before_decoding"]:
        raise ValueError(
            f"No eligible classes in selected Strong files. Increase clip limits or review joins: {meta}"
        )
    for split, items in [("support", train), ("eval", evals)]:
        for clip, (reference, _) in items.items():
            try:
                _, duration = read_clip(reference)
            except UnusableDuration:
                continue
            meta[f"{split}_decode_check"] = {"clip_id": clip, "valid_seconds": duration}
            break
        else:
            raise ValueError(
                f"No selected {split} clip has a usable pre-cut duration (9.6 to 10.5 s)."
            )
    return meta


def normalize(x, axis=-1):
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    if not np.isfinite(n).all() or np.any(n <= 1e-10):
        raise ValueError("Zero or non-finite feature: cosine is undefined")
    return x / n


def intervals_union(intervals):
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def weighted(frames, edges, intervals):

    weights = np.zeros(len(frames), dtype=np.float64)
    for a, b in intervals:
        overlap = np.minimum(edges[1:], b) - np.maximum(edges[:-1], a)
        weights += np.maximum(overlap, 0)
    den = weights.sum()
    if den <= 0:
        raise ValueError("No valid overlap between event and real audio")
    return (weights / den).astype(frames.dtype, copy=False) @ frames


def source_reads(items, workers, ahead):

    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from itertools import islice

    it = iter(items.items())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = deque(
            (clip, pool.submit(read_clip, data[0])) for clip, data in islice(it, ahead)
        )
        while queue:
            clip, future = queue.popleft()
            for new_clip, data in islice(it, 1):
                queue.append((new_clip, pool.submit(read_clip, data[0])))
            yield clip, future


def encoded_batches(items, encoder, args, skipped, split):
    import torch

    ids, waves, durations = [], [], []

    def encode():
        with torch.inference_mode():
            token_tensor, center_tensor = encoder.temporal(
                torch.from_numpy(np.stack(waves))
            )
        features = token_tensor.detach().to(device="cpu", dtype=torch.float32).numpy()
        centers = np.asarray(center_tensor, dtype=np.float64)
        if (
            features.ndim != 3
            or features.shape[:2] != (len(ids), len(centers))
            or len(centers) < 2
            or centers.ndim != 1
            or not np.isfinite(centers).all()
            or np.any(np.diff(centers) <= 0)
            or centers[0] < 0
            or centers[-1] > 10
            or centers[0] > 0.5
            or centers[-1] < 9.5
        ):
            raise ValueError(
                "Native time grid or tensor shape does not cover the full 10-second input"
            )
        features = normalize(features)
        output = []
        for clip, cutoff, tokens in zip(ids, durations, features):
            keep = centers < cutoff
            times = centers[keep]

            edges = np.r_[0.0, (times[1:] + times[:-1]) / 2, cutoff] * 1e6
            output.append((clip, tokens[keep], edges, round(cutoff * 1e6)))
        return output

    reads = source_reads(
        items, getattr(args, "io_workers", 1), max(2, 2 * args.batch_size)
    )
    for done, (clip, future) in enumerate(reads, 1):
        try:
            wave, duration = future.result()
        except UnusableDuration as exc:
            skipped.append((split, clip, str(exc)))
            continue
        except Exception as exc:
            raise RuntimeError(f"Cannot decode {split} {clip}: {exc}") from exc
        ids.append(clip)
        durations.append(duration)
        waves.append(wave)
        if len(ids) == args.batch_size:
            yield from encode()
            ids.clear()
            waves.clear()
            durations.clear()
        if done % 500 == 0:
            print(f"{args.model} {split} {done}/{len(items)}", flush=True)
    if waves:
        yield from encode()


def clip_metrics(scores, is_pos):
    p, n = scores[is_pos], scores[~is_pos]
    diff = p[:, None] - n[None, :]
    auroc = np.mean((diff > 0) + 0.5 * (diff == 0))
    winners = scores == scores.max()
    return float(auroc), float(is_pos[winners].mean()), float(is_pos.mean())


def write_table(path, rows, fields):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def run(args, encoder):
    train, evaluation, coverage = make_plan(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    skipped, support_h, accum = [], hashlib.sha256(), {}
    source_ids = defaultdict(set)
    for clip, frames, edges, cutoff in encoded_batches(
        train, encoder, args, skipped, "support"
    ):
        for mid, intervals in sorted(train[clip][1].items()):
            regions = intervals_union(
                (a, min(b, cutoff)) for a, b in intervals if a < cutoff
            )
            if not regions:
                continue
            z = normalize(weighted(frames, edges, regions))
            if mid not in accum:
                accum[mid] = np.zeros(len(z), dtype=np.float64)
            accum[mid] += z
            source_ids[mid].add(video_of(clip))
            support_h.update(
                json.dumps([clip, mid, regions], separators=(",", ":")).encode() + b"\n"
            )
    prototypes = {
        m: normalize(v)
        for m, v in accum.items()
        if len(source_ids[m]) >= args.min_support
    }
    if not prototypes:
        raise ValueError(
            f"No class has {args.min_support} distinct training videos with usable audio"
        )

    by_mid = defaultdict(list)
    for clip, frames, edges, cutoff in encoded_batches(
        evaluation, encoder, args, skipped, "eval"
    ):
        for mid, bins in sorted(evaluation[clip][1].items()):
            if mid not in prototypes:
                continue
            bins = [(a, b, v) for a, b, v in bins if b <= cutoff]
            if not eligible(bins):
                continue
            frame_scores = frames @ prototypes[mid]

            frame_scores -= frame_scores[0]
            scores = np.array(
                [weighted(frame_scores, edges, [(a, b)]) for a, b, _ in bins]
            )

            is_pos = np.array([v for _, _, v in bins], dtype=bool)
            auc, hit, chance = clip_metrics(scores.astype(np.float32), is_pos)
            by_mid[mid].append((clip, bins, (auc, hit, chance)))
    mids = sorted(m for m, rows in by_mid.items() if len(rows) >= args.min_eval_pairs)
    if not mids:
        raise ValueError(
            "No evaluable class; check joins and support/eval counts or increase sample limits."
        )
    met = ["temporal_auroc_pct", "peak_hit_pct", "chance_peak_hit_pct"]
    clip_rows, class_rows = [], []
    for mid in mids:
        rows = by_mid[mid]
        avgs = np.mean([vals for _, _, vals in rows], axis=0) * 100
        class_rows.append(
            dict(
                mid=mid,
                support_videos=len(source_ids[mid]),
                clip_class_pairs=len(rows),
                **dict(zip(met, avgs)),
            )
        )
        for clip, bins, vals in rows:
            npos = sum(v for _, _, v in bins)
            clip_rows.append(
                dict(
                    clip_id=clip,
                    mid=mid,
                    positive_bins=npos,
                    negative_bins=len(bins) - npos,
                    **dict(zip(met, np.array(vals) * 100)),
                )
            )
    cohort = fingerprint((clip, m, bins) for m in mids for clip, bins, _ in by_mid[m])
    support = support_h.hexdigest()
    summary = dict(
        model=args.model,
        classes=len(mids),
        clip_class_pairs=len(clip_rows),
        clips=len({r["clip_id"] for r in clip_rows}),
        **{k: float(np.mean([r[k] for r in class_rows])) for k in met},
        cohort_sha256=cohort,
        support_sha256=support,
    )
    coverage.update(summary)
    coverage.update(
        {
            "mapped_support_classes": len(prototypes),
            "evaluated_classes_before_min_pairs": len(by_mid),
            "unusable_duration_skips": len(skipped),
            "included_mids": mids,
        }
    )
    write_table(
        out / "per_clip.csv",
        clip_rows,
        ["clip_id", "mid", "positive_bins", "negative_bins", *met],
    )
    write_table(
        out / "per_class.csv",
        class_rows,
        ["mid", "support_videos", "clip_class_pairs", *met],
    )
    write_table(
        out / "skipped.csv",
        ({"split": a, "clip_id": b, "reason": c} for a, b, c in skipped),
        ["split", "clip_id", "reason"],
    )
    write_json(out / "coverage.json", coverage)
    write_table(out / "summary.csv", [summary], list(summary))
    write_json(out / "summary.json", summary)
    return summary
