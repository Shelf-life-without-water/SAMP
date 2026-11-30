import argparse
from functools import partial
import importlib.util
import json
from pathlib import PosixPath
import sys
from types import ModuleType, SimpleNamespace

import torch

from ..assets import RELEASES, model_id, paths, verify_weight


def _load_eat(name, folder):

    package_name = f"_maple_esc50_{name}_release"
    package = ModuleType(package_name)
    package.__path__ = [str(folder.resolve())]
    sys.modules[package_name] = package

    sys.modules.pop(f"{package_name}.model_core", None)
    spec = importlib.util.spec_from_file_location(
        f"{package_name}.eat_model", folder / "eat_model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["model_variant"] != "pretrain":
        raise ValueError(f"{name}: expected the self-supervised model")
    return module.EAT(SimpleNamespace(**cfg))


def _model(name, files):
    checkpoint = files[0]
    if name in ("eat", "sslam"):
        from safetensors.torch import load_file

        net = _load_eat(name, files[1].parent)
        state = load_file(str(checkpoint))
        if all(k.startswith("model.") for k in state):
            state = {k.removeprefix("model."): v for k, v in state.items()}
    elif name == "beats":
        from .beats.BEATs import BEATs, BEATsConfig

        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net = BEATs(BEATsConfig(payload["cfg"]))
        if net.predictor is not None:
            raise ValueError(
                "Expected self-supervised BEATs iter3 without an AudioSet classifier"
            )
        state = payload["model"]
    else:
        from timm.models.vision_transformer import VisionTransformer

        net = VisionTransformer(
            img_size=(1024, 128),
            patch_size=16,
            in_chans=1,
            num_classes=0,
            embed_dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4,
            qkv_bias=True,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
        )
        with torch.serialization.safe_globals([argparse.Namespace, PosixPath]):
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)[
                "model"
            ]
        if "mask_token" not in state or "decoder_pred.weight" not in state:
            raise ValueError(
                "Expected the Audio-MAE self-supervised encoder/decoder checkpoint"
            )

        state = {k: state[k] for k in net.state_dict()}
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False)


def _fbanks(waves, name):
    import torchaudio.compliance.kaldi as kaldi
    import torch.nn.functional as F

    mean, std = (-4.2677393, 4.5689974) if name == "audiomae" else (-4.268, 4.569)
    batch = []
    for wave in waves:
        mel = kaldi.fbank(
            (wave - wave.mean()).unsqueeze(0),
            htk_compat=True,
            sample_frequency=16000,
            use_energy=False,
            window_type="hanning",
            num_mel_bins=128,
            dither=0.0,
            frame_shift=10,
        )[:1024]
        padded = F.pad(mel, (0, 0, 0, 1024 - len(mel)))
        batch.append((padded - mean) / (2 * std))
    return torch.stack(batch).unsqueeze(1)


def build(name, cfg, device):

    name = model_id(name)
    files = paths(name, cfg)
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{name}: missing {', '.join(missing)}. "
            "Run python -m maple.assets to download these weights."
        )
    verify_weight(files[0], RELEASES[name])
    device = torch.device(device)
    net = _model(name, files).to(device)

    @torch.inference_mode()
    def encode(waveforms):
        if not isinstance(waveforms, torch.Tensor):
            waveforms = torch.stack([torch.as_tensor(x) for x in waveforms])
        if waveforms.ndim != 2 or waveforms.shape[1] < 400:
            raise ValueError(
                f"Expected [batch, 16-kHz samples], got {tuple(waveforms.shape)}"
            )

        with torch.autocast(device_type=device.type, enabled=False):
            if name == "beats":
                x = waveforms.float().to(device)
                tokens, _ = net.extract_features(x)
            else:
                x = _fbanks(waveforms.float().cpu(), name).to(device)
                if name == "audiomae":
                    patches = net.patch_embed(x)
                    tokens = torch.cat(
                        (net.cls_token.expand(len(x), -1, -1), patches), dim=1
                    )
                    tokens = net.pos_drop(tokens + net.pos_embed)
                    for block in net.blocks:
                        tokens = block(tokens)
                    tokens = net.norm(tokens)
                else:
                    tokens = net.extract_features(x)
        if (
            tokens.ndim != 3
            or tokens.shape[0] != len(waveforms)
            or tokens.shape[-1] != 768
        ):
            raise ValueError(f"{name}: unexpected encoder shape {tuple(tokens.shape)}")

        return tokens.float().mean(dim=1)

    return encode
