import argparse
from pathlib import Path

import torch

from ..assets import RELEASES, paths, verify_weight
from ..checkpoints import encoder_from_file
from ..data import fbank
from ..model import adapt_frames, tokens
from ..runtime import precision, read_config
from . import baselines, mixture, strong


class Readout:
    def __init__(self, name, checkpoint, architecture, device, task, assets):
        self.name, self.task = name, task
        self.device = torch.device(device)
        if self.device.type == "cuda" and task == "strong":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.native = name in ("maple", "maple_nopred", "audiomosaic")
        if self.native:
            if name == "audiomosaic" and checkpoint is None:
                checkpoint = Path(assets) / name / RELEASES[name].weight
            if checkpoint is None:
                raise ValueError("Supply a student encoder with --checkpoint")
            if name == "audiomosaic":
                verify_weight(Path(checkpoint), RELEASES[name])
            self.net, self.arch = encoder_from_file(
                checkpoint, read_config(architecture)
            )
            if task == "mixture":
                adapt_frames(self.net, 512)
        else:
            files = paths(name, dict(assets_root=assets, checkpoint=checkpoint))
            verify_weight(files[0], RELEASES[name])
            self.net = baselines._model(name, files)
        self.net = self.net.eval().requires_grad_(False).to(self.device)

    @torch.inference_mode()
    def token_batch(self, waves):
        waves = torch.as_tensor(waves, dtype=torch.float32, device="cpu")
        if waves.ndim != 2 or not torch.isfinite(waves).all():
            raise ValueError("Expected finite 16-kHz mono waveforms")
        if self.name == "beats":
            return self.net.extract_features(waves.to(self.device))[0]
        if self.native:
            cfg = (
                (1024, -4.2677393, 4.5689974)
                if self.task == "strong"
                else (512, -6.6268077, 5.358466)
            )
            x = torch.stack([fbank(w, *cfg)[0] for w in waves]).to(self.device)
            mode = (
                "bf16"
                if self.task == "mixture" and self.name != "audiomosaic"
                else "fp32"
            )
            with precision(self.device, mode):
                return tokens(self.net, x)
        x = baselines._fbanks(waves, self.name).to(self.device)
        if self.name == "audiomae":
            return self.net.forward_features(x)
        return self.net.extract_features(x)

    def clips(self, waves):
        return self.token_batch(waves).float().mean(1).cpu()

    def temporal(self, waves):
        if waves.shape[-1] != 160000 or self.task != "strong":
            raise ValueError(
                "Temporal readout requires a 10-second input and the Strong encoder grid"
            )
        t = self.token_batch(waves)
        if self.name == "beats":
            conv = self.net.patch_embedding
        elif self.name in ("eat", "sslam"):
            conv = self.net.local_encoder.proj
        else:
            conv = self.net.patch_embed.proj
        kt, kf = conv.kernel_size
        st, sf = conv.stride
        if tuple(conv.padding) != (0, 0) or tuple(conv.dilation) != (1, 1):
            raise ValueError("Unsupported patch projection geometry")
        frames = 1 + (160000 - 400) // 160
        full = frames if self.name == "beats" else 1024
        nt, nf = 1 + (full - kt) // st, 1 + (128 - kf) // sf
        keep = 1 + (frames - kt) // st
        prefix = 0 if self.name == "beats" else 1
        if t.shape[1] != prefix + nt * nf:
            raise ValueError(f"Unexpected token count for {self.name}")
        x = t[:, prefix:].reshape(len(t), nt, nf, -1)[:, :keep].mean(2)
        centers = (
            torch.arange(keep, dtype=torch.float64) * st * 160
            + ((kt - 1) * 160 + 400) / 2
        ) / 16000
        return x.float().cpu(), centers


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="task", required=True)
    mix = sub.add_parser("mixture")
    mix.add_argument("--esc-root", type=Path, required=True)
    mix.add_argument("--pairs-per-clip", type=int, default=4)
    model = sub.add_parser("strong")
    for k in ("strong-train", "strong-eval", "audio-train", "audio-eval"):
        model.add_argument("--" + k, type=Path, required=True)
    for k in ("segments-train", "segments-eval"):
        model.add_argument("--" + k, nargs="*", type=Path)
    model.add_argument("--max-train", type=int)
    model.add_argument("--max-eval", type=int)
    model.add_argument("--min-support", type=int, default=5)
    model.add_argument("--min-eval-pairs", type=int, default=3)
    model.add_argument("--io-workers", type=int, default=2)
    for cmd in (mix, model):
        cmd.add_argument(
            "--model",
            choices=(
                "maple",
                "audiomosaic",
                "audiomae",
                "beats",
                "eat",
                "sslam",
                "maple_nopred",
            ),
            required=True,
        )
        cmd.add_argument("--checkpoint", type=Path)
        cmd.add_argument("--architecture", default="configs/model.json")
        cmd.add_argument("--assets", default="assets")
        cmd.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
        cmd.add_argument("--batch-size", type=int, default=8)
        cmd.add_argument("--seed", type=int, default=42)
        cmd.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    enc = Readout(a.model, a.checkpoint, a.architecture, a.device, a.task, a.assets)
    result = (mixture if a.task == "mixture" else strong).run(a, enc)
    print(result)


if __name__ == "__main__":
    main()
