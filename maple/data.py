import hashlib
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.nn import functional as F
from torch.utils.data import Dataset


def identity(group):
    return hashlib.sha256(group.encode()).hexdigest()


def read_manifest(path, allowed):
    path = Path(path).expanduser().resolve()
    rows, seen = [], set()
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("split") not in allowed or not all(
                isinstance(r.get(k), str) and r[k] for k in ("id", "wav", "group")
            ):
                raise ValueError(
                    f"{path}, line {i}: expected {sorted(allowed)}, id, wav and group"
                )
            if r["id"] in seen:
                raise ValueError(f"Duplicate recording ID {r['id']}")
            seen.add(r["id"])
            r["wav"] = str((path.parent / r["wav"]).resolve())
            rows.append(r)
    if not rows:
        raise ValueError(f"Empty manifest {path}")
    return rows


def groups(rows):
    return sorted(
        {
            identity(prefix + r[key])
            for r in rows
            for prefix, key in (("group:", "group"), ("clip:", "id"))
        }
    )


def guard_holdout(rows, training_groups):
    if set(groups(rows)).intersection(training_groups):
        raise ValueError(
            "The supplied holdout overlaps recording groups used for fitting"
        )


def wavefile(path):
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    if not len(data) or sr <= 0 or not np.isfinite(data).all():
        raise ValueError(f"Invalid audio: {path}")
    wave = data.mean(1)
    if sr != 16000:
        wave = torchaudio.functional.resample(torch.from_numpy(wave), sr, 16000).numpy()
    return wave - wave.mean()


def augment_wave(wave):
    from audiomentations import (
        AddGaussianSNR,
        BandStopFilter,
        Compose,
        Gain,
        HighPassFilter,
        PitchShift,
        PolarityInversion,
        TimeStretch,
    )

    class ObservedStretch(TimeStretch):
        def apply(self, samples, sample_rate):
            self.leave_length_unchanged = False
            try:
                raw = super().apply(samples, sample_rate)
            finally:
                self.leave_length_unchanged = True
            self.valid_samples = min(len(raw), len(samples))
            out = np.zeros_like(samples)
            out[: self.valid_samples] = raw[: self.valid_samples]
            return out

    stretch = ObservedStretch(min_rate=0.7, max_rate=1.3, p=0.7)
    transforms = Compose(
        [
            PolarityInversion(p=0.5),
            stretch,
            AddGaussianSNR(p=0.5),
            Gain(p=0.3),
            HighPassFilter(p=0.3),
            BandStopFilter(p=0.5),
            PitchShift(p=0.6),
        ]
    )
    out = transforms(samples=wave, sample_rate=16000)
    return out, getattr(stretch, "valid_samples", len(wave))


def fbank(wave, frames, mean, std, bands=128, valid_samples=None):
    w = torch.as_tensor(wave, dtype=torch.float32).flatten()
    n = len(w) if valid_samples is None else min(len(w), valid_samples)
    w = w - w.mean()
    if len(w) < 400:
        w = F.pad(w, (0, 400 - len(w)))
    x = torchaudio.compliance.kaldi.fbank(
        w[None],
        htk_compat=True,
        sample_frequency=16000,
        use_energy=False,
        window_type="hanning",
        num_mel_bins=bands,
        dither=0.0,
        frame_shift=10.0,
    )
    count = min(len(x), frames, max(0, 1 + (n - 400) // 160))
    x = F.pad(x[:frames], (0, 0, 0, max(0, frames - len(x))))
    return (x - mean) / (2 * std), (torch.arange(frames // 16) + 1) * 16 <= count


class AudioData(Dataset):
    def __init__(self, rows, cfg, task, training):
        self.rows, self.cfg, self.task, self.training = rows, cfg, task, training

    def __len__(self):
        return len(self.rows)

    def label(self, row):
        target = torch.zeros(self.cfg["classes"])
        ids = row.get("labels")
        if (
            not isinstance(ids, list)
            or not ids
            or any(type(j) is not int or not 0 <= j < len(target) for j in ids)
        ):
            raise ValueError(f"Invalid labels for {row['id']}")
        if self.cfg.get("metric") == "accuracy" and len(set(ids)) != 1:
            raise ValueError(f"Expected one class for {row['id']}")
        target[ids] = 1
        return target

    def __getitem__(self, idx):
        row = self.rows[idx]
        if self.training:
            seed = np.random.SeedSequence(
                [self.cfg["seed"], getattr(self, "epoch", 0), idx]
            ).generate_state(1)[0]
            random.seed(int(seed))
            np.random.seed(seed)
        cfg = self.cfg
        wave = wavefile(row["wav"])
        valid = len(wave)
        ssl = self.task == "pretrain"
        target = torch.empty(0) if ssl else self.label(row)
        if self.training:
            if cfg.get("roll", False):
                wave = np.roll(wave, np.random.randint(len(wave))) * np.float32(
                    np.random.beta(10, 10) + 0.5
                )
            if ssl and cfg.get("augmentation", True):
                wave, valid = augment_wave(wave)
            if (
                not ssl
                and not cfg.get("batch_mix")
                and np.random.random() < cfg.get("mix_prob", 0)
            ):
                second = self.rows[np.random.randint(len(self))]
                other = wavefile(second["wav"])
                other = np.pad(other[: len(wave)], (0, max(0, len(wave) - len(other))))
                weight = float(np.random.beta(cfg["mix_alpha"], cfg["mix_alpha"]))
                wave = weight * wave + (1 - weight) * other
                target = weight * target + (1 - weight) * self.label(second)
        x, valid_rows = fbank(
            wave, cfg["frames"], cfg["mean"], cfg["std"], cfg.get("bands", 128), valid
        )
        if self.training and not ssl and not cfg.get("batch_mix"):
            for dim, name in ((0, "time_mask"), (1, "freq_mask")):
                limit = min(cfg.get(name, 0), x.shape[dim])
                if limit:
                    length = np.random.randint(limit + 1)
                    start = np.random.randint(x.shape[dim] - length + 1)
                    x.narrow(dim, start, length).fill_(-cfg["mean"] / (2 * cfg["std"]))
            if cfg.get("noise"):
                noise = torch.rand(
                    x.shape, generator=torch.Generator().manual_seed(int(seed))
                )
                x = x + noise * np.random.rand() / 10
                x = x.roll(int(np.random.randint(-10, 10)), 0)
        return x, valid_rows, target
