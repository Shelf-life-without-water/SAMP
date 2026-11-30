from __future__ import annotations

import csv
import io
import json
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np

VIDEO = re.compile(r"[A-Za-z0-9_-]{11}")
CLIP = re.compile(r"([A-Za-z0-9_-]{11})_(\d+)")
ARCHIVE = re.compile(r"(.+\.zip):(\d+):(\d+)", re.IGNORECASE)
RATE = 16000


class UnusableDuration(ValueError):
    pass


def normalize_clip(value):
    match = CLIP.fullmatch(str(value).strip())
    return f"{match[1]}_{int(match[2])}" if match else None


def video_of(clip):
    return clip.rsplit("_", 1)[0]


def official_starts(paths, videos):

    if not paths:
        return {}
    if isinstance(paths, (str, Path)):
        paths = [paths]
    starts = defaultdict(set)
    for path in paths:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.reader(stream, skipinitialspace=True):
                if (
                    len(row) < 3
                    or not VIDEO.fullmatch(row[0].strip())
                    or row[0].strip() not in videos
                ):
                    continue
                video = row[0].strip()
                t = Decimal(row[1].strip()) * 1000
                if not t.is_finite() or t != t.to_integral_value():
                    raise ValueError(
                        f"Invalid millisecond segment start in {path}: {row[:2]}"
                    )
                starts[video].add(f"{video}_{int(t)}")
    return {video: next(iter(ids)) for video, ids in starts.items() if len(ids) == 1}


def manifest_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() in {".jsonl", ".ndjson"}:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
        else:
            header = stream.readline()
            stream.seek(0)
            delimiter = "\t" if "\t" in header else ","
            reader = csv.DictReader(stream, delimiter=delimiter)
            if not ({"path", "wav", "audio_path"} & set(reader.fieldnames or [])):
                raise ValueError(
                    f"{path}: expected a clip_id,path CSV/TSV or a project id,wav JSONL"
                )
            yield from reader


def manifest_map(path, wanted, segment_paths=None):
    path = Path(path).expanduser().resolve()
    videos = {video_of(k) for k in wanted}
    starts = official_starts(segment_paths, videos)
    found, counts = {}, Counter()
    for row in manifest_rows(path):
        counts["manifest_rows"] += 1
        if not isinstance(row, dict):
            raise ValueError(f"{path}: expected a JSON object per line")
        raw_id = str(row.get("clip_id") or row.get("id") or "").strip()
        clip = normalize_clip(raw_id)
        explicit_video = str(
            row.get("source_video_id") or row.get("video_id") or row.get("ytid") or ""
        ).strip()
        video = video_of(clip) if clip else (explicit_video or raw_id)
        if video not in videos:
            continue
        if clip and explicit_video and explicit_video != video:
            raise ValueError(
                f"Conflicting clip_id and source video ID in {path}: {raw_id}, {explicit_video}"
            )
        for field, factor in [
            ("start_ms", 1),
            ("start_time_ms", 1),
            ("start_seconds", 1000),
        ]:
            if row.get(field) in (None, ""):
                continue
            ms = Decimal(str(row[field])) * factor
            if not ms.is_finite() or ms != ms.to_integral_value() or ms < 0:
                raise ValueError(f"Invalid {field} in {path}: {row[field]!r}")
            declared = f"{video}_{int(ms)}"
            if clip and clip != declared:
                raise ValueError(
                    f"Conflicting clip_id / start fields for {raw_id} in {path}"
                )
            clip = declared
        if not clip:
            clip = starts.get(video)
        if not clip:
            counts["unresolved_timestamp_rows"] += 1
            continue
        if clip not in wanted:
            continue
        ref = row.get("path") or row.get("wav") or row.get("audio_path")
        if not ref:
            raise ValueError(f"No path for matched clip {clip} in {path}")
        archive = ARCHIVE.fullmatch(str(ref))
        physical = archive[1] if archive else ref
        source = Path(physical).expanduser()
        if not source.is_absolute():
            source = path.parent / source
        ref = f"{source}:{archive[2]}:{archive[3]}" if archive else str(source)
        if clip in found and found[clip] != ref:
            raise ValueError(f"Conflicting waveform references for {clip} in {path}")
        found[clip] = ref
    counts["matched_clips"] = len(found)
    counts["labeled_clips"] = len(wanted)
    if not found:
        raise ValueError(
            f"No Strong clips matched {path}. Bare YouTube IDs need the corresponding official "
            f"AudioSet segments CSV(s), or supply timestamped clip_id,path rows. {dict(counts)}"
        )
    return found, dict(counts)


def read_clip(reference):

    import soundfile as sf
    from scipy.signal import resample_poly

    archive = ARCHIVE.fullmatch(reference)
    source = reference
    if archive:
        offset, length = int(archive[2]), int(archive[3])
        if not 0 < length <= 64 * 1024 * 1024:
            raise ValueError(f"Invalid archive byte count: {length}")
        with open(archive[1], "rb") as stream:
            stream.seek(offset)
            raw = stream.read(length)
        if len(raw) != length:
            raise ValueError("Truncated archive byte range")
        source = io.BytesIO(raw)
    with sf.SoundFile(source) as stream:
        sr = int(stream.samplerate)
        if sr <= 0:
            raise ValueError(f"Invalid audio sampling rate {sr}")
        if len(stream) / sr > 10.5:
            raise UnusableDuration(
                f"Longer than 10.5 s ({len(stream) / sr:.4f} s); cannot verify excerpt origin"
            )
        samples = stream.read(frames=10 * sr, dtype="float32", always_2d=True)
    valid_duration = len(samples) / sr
    if valid_duration < 9.6 - 1 / sr:
        raise UnusableDuration(f"Shorter than 9.6 s ({valid_duration:.4f} s)")
    mono = samples.mean(axis=1)
    if not np.isfinite(mono).all():
        raise ValueError("Nonfinite waveform")
    if sr != RATE:
        factor = math.gcd(sr, RATE)
        mono = resample_poly(mono, RATE // factor, sr // factor)
    out = np.zeros(10 * RATE, dtype=np.float32)
    n = min(len(out), len(mono))
    out[:n] = mono[:n]
    return out, min(valid_duration, n / RATE)
