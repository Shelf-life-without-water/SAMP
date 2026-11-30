import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.fft import next_fast_len
from scipy.io import wavfile
from scipy.signal import welch

from .retrieval import official_rows


@lru_cache(maxsize=16)
def analysis_parameters(rate):
    if rate < 16000:
        raise ValueError("This comparison uses bands up to 8 kHz.")
    window = round(rate * 0.032)
    hop = round(rate * 0.010)
    fft = next_fast_len(window)
    frequencies = np.fft.rfftfreq(fft, 1 / rate)
    bounds = np.geomspace(700 + 50, 700 + 8000, 66) - 700
    filters = [
        np.maximum(
            0, np.minimum((frequencies - a) / (b - a), (c - frequencies) / (c - b))
        )
        for a, b, c in zip(bounds[:-2], bounds[1:-1], bounds[2:])
    ]
    return window, hop, fft, np.array(filters)


def profile(path):
    rate, samples = wavfile.read(path)
    if samples.dtype.kind == "u":
        samples = samples.astype(np.float64) - (np.iinfo(samples.dtype).max + 1) / 2
    else:
        samples = samples.astype(np.float64)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    samples -= samples.mean()
    window, hop, fft, filters = analysis_parameters(rate)
    _, density = welch(
        samples,
        fs=rate,
        window="hann",
        nperseg=window,
        noverlap=window - hop,
        nfft=fft,
        detrend=False,
        scaling="density",
    )
    energies = filters @ density
    total = energies.sum()
    if total <= 0 or not np.isfinite(total):
        raise ValueError(f"Undefined spectral profile for {path.name}")
    return energies / total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", type=Path, default=Path("esc50.csv"))
    p.add_argument("--audio", required=True, type=Path)
    p.add_argument("--output", type=Path, default=Path("esc50_spectral_profiles.npz"))
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    names = [r["filename"] for r in official_rows(args.metadata.read_bytes())]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        bands = np.stack(list(pool.map(profile, (args.audio / name for name in names))))
    np.testing.assert_allclose(bands.sum(axis=1), 1.0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, filename=names, bands=bands)
    print(f"{len(names)} spectral profiles saved.")


if __name__ == "__main__":
    main()
