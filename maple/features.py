import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoints import encoder_from_file, file_digest
from .data import AudioData, read_manifest, wavefile
from .model import adapt_frames, tokens
from .runtime import precision, read_config


class WaveData(AudioData):
    def __getitem__(self, idx):
        row = self.rows[idx]
        wave = wavefile(row["wav"])
        n = {1024: 160000, 512: 80000, 128: 16000}[self.cfg["frames"]]
        out = np.zeros(n, dtype=np.float32)
        length = min(len(wave), n)
        out[:length] = wave[:length]
        return torch.from_numpy(out), torch.empty(0), self.label(row)


def extract(a):
    cfg = read_config(a.config)
    dest = Path(a.out)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(a.manifest, {a.split})
    device = torch.device(a.device)
    if a.model in ("maple", "audiomosaic"):
        from .assets import RELEASES, verify_weight

        if a.model == "maple" and not a.encoder:
            raise ValueError("MAPLE needs --encoder")
        weight = a.encoder or str(
            Path(a.assets) / "audiomosaic" / RELEASES["audiomosaic"].weight
        )
        if a.model == "audiomosaic":
            verify_weight(Path(weight), RELEASES[a.model])
        net, arch = encoder_from_file(weight, read_config(a.architecture))
        net = adapt_frames(net, cfg["frames"]).to(device).eval().requires_grad_(False)
        data = AudioData(rows, cfg, "features", False)

        def embed(x):
            with precision(device, a.precision):
                h = tokens(net, x.to(device), layers=a.all_layers)
                return h if a.all_layers else h.mean(1, keepdim=True)
    else:
        from .analysis.baselines import build
        from .assets import paths

        if a.all_layers:
            raise ValueError("These baseline adapters expose final-layer features")
        opts = dict(assets_root=a.assets, checkpoint=a.encoder)
        weight = paths(a.model, opts)[0]
        encode = build(a.model, opts, device)
        arch = {"width": 768}
        data = WaveData(rows, cfg, "features", False)

        def embed(x):
            return encode(x).unsqueeze(1)

    n = len(data)
    cache_shape = (n, arch["depth"] if a.all_layers else 1, arch["width"])
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "cache"
        root.mkdir()
        xmap = np.lib.format.open_memmap(
            root / "x.npy", mode="w+", dtype="float32", shape=cache_shape
        )
        ymap = np.lib.format.open_memmap(
            root / "y.npy", mode="w+", dtype="uint8", shape=(n, cfg["classes"])
        )
        start = 0
        with torch.inference_mode():
            for x, _, y in DataLoader(data, batch_size=a.batch, num_workers=a.workers):
                h = embed(x)
                if not torch.isfinite(h).all():
                    raise FloatingPointError("Nonfinite audio features")
                end = start + len(x)
                xmap[start:end] = h.float().cpu().numpy()
                ymap[start:end] = y.numpy()
                start = end
        del xmap, ymap
        with (root / "items.jsonl").open("w") as stream:
            for r in rows:
                stream.write(
                    json.dumps({k: r[k] for k in ("id", "group", "fold") if k in r})
                    + "\n"
                )
        info = dict(
            split=a.split,
            encoder=file_digest(weight),
            config=cfg,
            all_layers=a.all_layers,
            precision=a.precision
            if a.model in ("maple", "audiomosaic") and device.type == "cuda"
            else "fp32",
        )
        (root / "info.json").write_text(json.dumps(info) + "\n")
        os.rename(root, dest)


def read_cache(path, split):
    p = Path(path)
    info = json.loads((p / "info.json").read_text())
    if info["split"] != split:
        raise ValueError(f"Expected {split} features, received {info['split']}")
    x = np.load(p / "x.npy", mmap_mode="r")
    y = np.load(p / "y.npy", mmap_mode="r")
    with (p / "items.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    if (
        x.ndim != 3
        or y.ndim != 2
        or len(x) != len(y)
        or len(x) != len(rows)
        or not len(rows)
    ):
        raise ValueError("Invalid feature cache")
    return x, y, rows, info


def main():
    p = argparse.ArgumentParser()
    for k in ("config", "manifest", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--encoder")
    p.add_argument(
        "--model",
        choices=("maple", "audiomosaic", "audiomae", "beats", "eat", "sslam"),
        default="maple",
    )
    p.add_argument("--assets", default="assets")
    p.add_argument("--split", choices=("train", "val", "test"), required=True)
    p.add_argument("--architecture", default="configs/model.json")
    p.add_argument("--all-layers", action="store_true")
    p.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    extract(p.parse_args())


if __name__ == "__main__":
    main()
