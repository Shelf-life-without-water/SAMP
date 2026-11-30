import argparse
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from .checkpoints import atomic_save, encoder_from_file, file_digest, read_weights
from .data import AudioData, read_manifest
from .model import MAPLE, backbone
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


def calibrate(net, stream, cfg, device, world):
    saved = {n: b.clone() for n, b in net.named_buffers()}
    ratios = []
    try:
        for _ in range(cfg["calibration_batches"]):
            x, valid, _ = next(stream)
            with precision(device, cfg["precision"]):
                contrast, spectral, refs = net(
                    x.to(device), valid.to(device), calibration=True
                )
            norms = []
            for loss in (contrast, spectral):
                gradients = torch.autograd.grad(loss, refs, retain_graph=True)
                squared = sum(g.detach().float().square().sum() for g in gradients)
                if world > 1:
                    dist.all_reduce(squared)
                norms.append(float(squared.sqrt()))
            if not all(math.isfinite(x) for x in norms) or norms[1] == 0:
                raise ValueError("Invalid spectral calibration batch")
            ratios.append(norms[0] / norms[1])
    finally:
        with torch.no_grad():
            for name, value in net.named_buffers():
                value.copy_(saved[name])
    return float(
        np.clip(np.median(ratios) * cfg.get("calibration_ratio", 0.05), 1e-4, 0.1)
    )


def groups(net, cfg):
    result = {}
    for name, p in net.named_parameters():
        if name.startswith("teacher_backbone.") or not p.requires_grad:
            continue
        family = "encoder" if name.startswith("backbone.") else "new"
        decay = (
            cfg["weight_decay"]
            if p.ndim > 1 and not name.endswith(("cls_token", "pos_embed"))
            else 0.0
        )
        result.setdefault((family, decay), []).append(p)
    return [
        dict(params=params, family=f, weight_decay=d)
        for (f, d), params in result.items()
    ]


def run(a):
    cfg, arch = read_config(a.config), read_config(a.architecture)
    device, rank, world = setup(a.device)
    set_seed(cfg["seed"])
    data_id = file_digest(a.train)
    ds = AudioData(read_manifest(a.train, {"pretrain", "train"}), cfg, "pretrain", True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final.pt").exists():
        raise FileExistsError(out / "final.pt")
    state = None
    if a.resume or a.branch_from:
        state = read_weights(out / "latest.pt" if a.resume else a.branch_from)
        if (
            state.get("kind") != "pretrain"
            or state["data_digest"] != data_id
            or state["config"] != cfg
            or state["architecture"] != arch
            or state["world"] != world
        ):
            raise ValueError(
                "Training data, architecture, world size and recipe must match the saved run"
            )
        if a.resume and state["variant"] != a.variant:
            raise ValueError("Use the same variant when resuming")
        if a.branch_from and (
            state["variant"] != "full" or state["step"] >= cfg["updates"]
        ):
            raise ValueError(
                "An ablation must start from an intermediate full-model snapshot"
            )
        student = backbone(arch)
    else:
        if not a.init:
            raise ValueError("Supply the AudioMosaic initialization with --init")
        student, architecture = encoder_from_file(a.init, arch)
        if architecture != arch:
            raise ValueError("Initialization architecture differs")
    if not a.resume and (out / "latest.pt").exists():
        raise FileExistsError(out / "latest.pt")
    net = MAPLE(student, arch, a.variant)
    if state is not None:
        net.load_state_dict(state["model"], strict=True)
    if world > 1 and device.type == "cuda":
        net = nn.SyncBatchNorm.convert_sync_batchnorm(net)
    net = net.to(device).train()
    wrap = ddp(net, device, world, unused=a.variant == "no_prediction")
    optim = torch.optim.AdamW(
        groups(net, cfg), lr=cfg["encoder_lr"], betas=tuple(cfg["betas"]), eps=1e-8
    )
    start = 0
    if state is not None:
        optim.load_state_dict(state["optimizer"])
        start, beta = state["step"], state["spectral_weight"]
        del state
    else:
        beta = cfg.get("spectral_weight")
        if beta is None:
            beta = calibrate(
                net,
                loader_stream(ds, cfg, rank, world, 0, a.workers),
                cfg,
                device,
                world,
            )
    stream = loader_stream(ds, cfg, rank, world, start, a.workers)
    accum = cfg["global_batch"] // (world * cfg["batch"])
    if accum < 1 or cfg["global_batch"] % (world * cfg["batch"]):
        raise ValueError("Invalid accumulation geometry")
    first, total = cfg["initial_updates"], cfg["updates"]
    if not 0 < first <= total:
        raise ValueError("Invalid initial training length")
    for step in range(start, total):
        for group in optim.param_groups:
            family = group["family"]
            floor, peak = cfg[family + "_floor"], cfg[family + "_lr"]
            group["lr"] = (
                cosine(step, first, round(cfg["warmup_fraction"] * first), peak, floor)
                if step < first
                else floor
            )
        optim.zero_grad(set_to_none=True)
        ramp = min(1.0, (step + 1) / max(1.0, first * cfg["patch_warmup"]))
        for micro in range(accum):
            x, valid, _ = next(stream)
            set_seed(cfg["seed"] + (step * accum + micro) * world + rank)
            sync = wrap.no_sync() if world > 1 and micro + 1 < accum else nullcontext()
            with sync, precision(device, cfg["precision"]):
                contrast, spectral, pred = wrap(x.to(device), valid.to(device))
                loss = (contrast + beta * spectral + ramp * pred) / accum
                loss.backward()
        nn.utils.clip_grad_norm_(
            net.parameters(), cfg["clip_grad"], error_if_nonfinite=True
        )
        optim.step()
        done = step + 1
        if done % cfg["save_every"] == 0 or done in (first, total):
            if rank == 0:
                payload = dict(
                    kind="pretrain",
                    config=cfg,
                    architecture=arch,
                    variant=a.variant,
                    world=world,
                    data_digest=data_id,
                    step=done,
                    model=net.state_dict(),
                    optimizer=optim.state_dict(),
                    spectral_weight=beta,
                )
                atomic_save(payload, out / "latest.pt")
                if done == first and done < total:
                    atomic_save(payload, out / "initial-stage.pt")
                if done == total:
                    atomic_save(
                        dict(
                            kind="encoder",
                            architecture=arch,
                            encoder=net.backbone.state_dict(),
                            variant=a.variant,
                        ),
                        out / "final.pt",
                    )
                print(
                    f"update {done}/{total} loss {float(loss.detach()) * accum:.4f}",
                    flush=True,
                )
            synchronized()
    if rank == 0 and not (out / "final.pt").exists() and start == total:
        atomic_save(
            dict(
                kind="encoder",
                architecture=arch,
                encoder=net.backbone.state_dict(),
                variant=a.variant,
            ),
            out / "final.pt",
        )


def main():
    p = argparse.ArgumentParser()
    for arg, default in (
        ("config", "configs/pretrain.json"),
        ("architecture", "configs/model.json"),
    ):
        p.add_argument("--" + arg, default=default)
    for arg in ("train", "out"):
        p.add_argument("--" + arg, required=True)
    init = p.add_mutually_exclusive_group(required=True)
    init.add_argument("--init")
    init.add_argument("--resume", action="store_true")
    init.add_argument("--branch-from")
    p.add_argument(
        "--variant",
        choices=["full", "last_layer", "whole_view", "no_prediction"],
        default="full",
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device")
    run(p.parse_args())


if __name__ == "__main__":
    main()
