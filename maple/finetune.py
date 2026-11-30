import argparse
from contextlib import nullcontext
from pathlib import Path

import torch
import numpy as np
import torchaudio
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from .checkpoints import atomic_save, encoder_from_file, file_digest, read_weights
from .data import AudioData, groups, read_manifest
from .model import adapt_frames, backbone, tokens
from .runtime import (
    cosine,
    ddp,
    loader_stream,
    precision,
    read_config,
    set_seed,
    setup,
    synchronized,
)


class Classifier(nn.Module):
    def __init__(self, net, cfg):
        super().__init__()
        self.encoder = adapt_frames(net, cfg["frames"])
        self.encoder.projector = nn.Identity()
        self.encoder.fc_norm = nn.Identity()
        self.cfg = cfg
        self.norm = nn.LayerNorm(net.embed_dim, eps=1e-6)
        self.head = nn.Linear(net.embed_dim, cfg["classes"])
        nn.init.normal_(self.head.weight, std=cfg["head_std"])
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        ids = None
        mask = self.cfg.get("token_mask", 0) if self.training else 0
        if mask:
            t, f = (v // 16 for v in self.encoder.patch_embed.img_size)
            ti = torch.rand(len(x), t, device=x.device).argsort(1)[
                :, : max(1, int(t * (1 - mask)))
            ]
            fi = torch.rand(len(x), f, device=x.device).argsort(1)[
                :, : max(1, int(f * (1 - mask)))
            ]
            ids = (ti.unsqueeze(-1) * f + fi.unsqueeze(1)).flatten(1)
        h = tokens(self.encoder, x, ids)
        pooled = h[:, 0] if self.cfg["readout"] == "cls" else h.mean(1)
        return self.head(self.norm(pooled))


def optimizer_groups(net, cfg):
    last = len(net.encoder.blocks) + 1
    groups = {}
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("encoder.blocks."):
            layer = int(name.split(".")[2]) + 1
        elif name.startswith("encoder.") and not name.startswith("encoder.norm."):
            layer = 0
        else:
            layer = last
        scale = cfg["layer_decay"] ** (last - layer)
        decay = (
            cfg["weight_decay"]
            if p.ndim > 1 and not name.endswith(("pos_embed", "cls_token"))
            else 0.0
        )
        groups.setdefault((scale, decay), []).append(p)
    return [
        dict(params=params, lr_scale=s, weight_decay=w)
        for (s, w), params in groups.items()
    ]


def loss_for(logits, target, cfg, world):
    if cfg["loss"] == "ce":
        return -(target * logits.float().log_softmax(1)).sum(1).mean()
    if not cfg.get("positive_mass"):
        return F.binary_cross_entropy_with_logits(logits.float(), target)
    amount = target.detach().sum()
    if world > 1:
        dist.all_reduce(amount)
    return (
        F.binary_cross_entropy_with_logits(logits.float(), target, reduction="sum")
        * world
        / amount.clamp_min(1)
    )


def batch_augment(x, y, cfg):
    if not cfg.get("batch_mix"):
        return x, y
    if np.random.random() < cfg["mix_prob"]:
        lam = float(np.random.beta(cfg["mix_alpha"], cfg["mix_alpha"]))
        x = lam * x + (1 - lam) * x.flip(0)
        y = lam * y + (1 - lam) * y.flip(0)
    spec = x.transpose(1, 2).unsqueeze(1)
    spec = torchaudio.transforms.FrequencyMasking(
        x.shape[2] * cfg["specaugment_ratio"], iid_masks=True
    )(spec)
    spec = torchaudio.transforms.TimeMasking(
        x.shape[1] * cfg["specaugment_ratio"], iid_masks=True
    )(spec)
    return spec.squeeze(1).transpose(1, 2), y


def run(a):
    cfg = read_config(a.config)
    device, rank, world = setup(a.device)
    set_seed(cfg["seed"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final.pt").exists() or ((out / "latest.pt").exists() and not a.resume):
        raise FileExistsError("Choose a new run directory or resume its unfinished run")
    rows = read_manifest(a.train, {"train"})
    ds = AudioData(rows, cfg, "supervised", True)
    data_id = file_digest(a.train)
    steps = min(len(rows), cfg.get("draws", len(rows))) // cfg["global_batch"]
    total = cfg["updates"] if "updates" in cfg else cfg["epochs"] * steps
    warm = cfg.get("warmup", cfg.get("warmup_epochs", 0) * steps)
    if not steps or not total:
        raise ValueError("Need at least one effective batch")
    state = None
    if a.resume:
        state = read_weights(out / "latest.pt")
        if (
            state["kind"] != "supervised_resume"
            or state["config"] != cfg
            or state["world"] != world
            or state["data_digest"] != data_id
        ):
            raise ValueError(
                "Resume requires the original fit split, recipe and world size"
            )
        arch = state["architecture"]
        initial_encoder = state["initial_encoder"]
        net = Classifier(backbone(arch), cfg)
        net.load_state_dict(state["model"], strict=True)
    else:
        enc, arch = encoder_from_file(a.encoder, read_config(a.architecture))
        initial_encoder = file_digest(a.encoder)
        net = Classifier(enc, cfg)
    net = net.to(device).train()
    wrap = ddp(net, device, world)
    optim = torch.optim.AdamW(
        optimizer_groups(net, cfg), lr=cfg["peak_lr"], betas=tuple(cfg["betas"])
    )
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=device.type == "cuda" and cfg["precision"] == "fp16",
        init_scale=128,
    )
    start = 0
    if state is not None:
        optim.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start = state["step"]
        del state
    stream = loader_stream(ds, cfg, rank, world, start, a.workers)
    accum = cfg["global_batch"] // (world * cfg["batch"])
    if accum < 1 or cfg["global_batch"] % (world * cfg["batch"]):
        raise ValueError("Invalid accumulation geometry")
    for step in range(start, total):
        lr = cosine(step, total, warm, cfg["peak_lr"], cfg["min_lr"])
        for g in optim.param_groups:
            g["lr"] = lr * g["lr_scale"]
        batches = [next(stream) for _ in range(accum)]
        while True:
            optim.zero_grad(set_to_none=True)
            for i, (x, _, y) in enumerate(batches):
                set_seed(cfg["seed"] + (step * accum + i) * world + rank)
                sync = wrap.no_sync() if world > 1 and i + 1 < accum else nullcontext()
                with sync, precision(device, cfg["precision"]):
                    inputs, targets = batch_augment(x.to(device), y.to(device), cfg)
                    loss = loss_for(wrap(inputs), targets, cfg, world) / accum
                    scaler.scale(loss).backward()
            scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(
                net.parameters(),
                cfg["clip_grad"],
                error_if_nonfinite=not scaler.is_enabled(),
            )
            previous = scaler.get_scale()
            scaler.step(optim)
            scaler.update()
            if scaler.get_scale() >= previous:
                break
            if scaler.get_scale() < 1e-6:
                raise FloatingPointError("Repeated nonfinite fine-tuning gradients")
        done = step + 1
        if done % cfg["save_every"] == 0 or done == total:
            if rank == 0:
                atomic_save(
                    dict(
                        kind="supervised_resume",
                        model=net.state_dict(),
                        config=cfg,
                        architecture=arch,
                        optimizer=optim.state_dict(),
                        scaler=scaler.state_dict(),
                        world=world,
                        data_digest=data_id,
                        initial_encoder=initial_encoder,
                        step=done,
                    ),
                    out / "latest.pt",
                )
                print(f"update {done}/{total}", flush=True)
            synchronized()
    if rank == 0:
        atomic_save(
            dict(
                kind="classifier",
                model=net.state_dict(),
                config=cfg,
                architecture=arch,
                initial_encoder=initial_encoder,
                train_groups=groups(rows),
                step=total,
                budget=total,
            ),
            out / "final.pt",
        )


def main():
    p = argparse.ArgumentParser()
    for arg in ("config", "train", "out"):
        p.add_argument("--" + arg, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--encoder")
    src.add_argument("--resume", action="store_true")
    p.add_argument("--architecture", default="configs/model.json")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device")
    run(p.parse_args())


if __name__ == "__main__":
    main()
