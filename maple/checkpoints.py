import hashlib
import os
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file

from .model import backbone


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        torch.save(value, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_weights(path, trusted_legacy=False):
    path = Path(path)
    if path.suffix == ".safetensors":
        return load_file(str(path))
    return torch.load(path, map_location="cpu", weights_only=not trusted_legacy)


def encoder_from_file(path, config, trusted_legacy=False):
    obj = read_weights(path, trusted_legacy)
    settings = obj.get("architecture", config)
    net = backbone(settings)
    if obj.get("kind") == "encoder":
        state = obj["encoder"]
    elif "model" in obj:
        orig = obj["model"]
        state = {
            k.removeprefix("backbone."): v
            for k, v in orig.items()
            if k.startswith("backbone.")
        }
        if not state:
            raise ValueError(
                "Expected a MAPLE SSL checkpoint or an exported student encoder"
            )
        buffers = obj.get("buffers_by_rank")
        if buffers:
            for key, value in buffers[0].items():
                if key.startswith("backbone.") and key[9:] in state:
                    state[key[9:]] = value
    else:
        state = obj
    net.load_state_dict(state, strict=True)
    return net, settings
