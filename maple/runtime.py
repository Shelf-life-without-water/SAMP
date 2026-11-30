import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler


def read_config(path):
    return json.loads(Path(path).read_text())


def setup(device=None):
    size = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        device = torch.device(
            "cuda",
            int(os.environ.get("LOCAL_RANK", 0))
            if device.index is None
            else device.index,
        )
        torch.cuda.set_device(device)
    if size > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return device, (dist.get_rank() if size > 1 else 0), size


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def precision(device, name):
    names = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if name not in names:
        raise ValueError(f"Unknown precision {name}")
    enabled = name != "fp32" and device.type == "cuda"
    return torch.autocast(
        device.type, enabled=enabled, dtype=names[name] if enabled else None
    )


def cosine(step, total, warm, peak, floor, start=0.0):
    if not 0 <= warm <= total or not 0 <= step < total:
        raise ValueError("Invalid schedule")
    if step < warm:
        return start + (peak - start) * (step + 1) / max(1, warm)
    progress = (step - warm) / max(1, total - warm - 1)
    return floor + (peak - floor) * (1 + math.cos(math.pi * progress)) * 0.5


class EpochSampler(Sampler):
    def __init__(self, size, seed, rank, world, global_batch, weights=None, draws=None):
        self.size, self.seed, self.rank, self.world = size, seed, rank, world
        self.weights = weights
        self.count = min(size, draws or size) // global_batch * global_batch
        if not self.count:
            raise ValueError("The training set is smaller than the effective batch")
        self.epoch, self.skip = 0, 0

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        if self.weights is None:
            items = torch.randperm(self.size, generator=g)[: self.count]
        else:
            items = torch.multinomial(
                self.weights, self.count, replacement=False, generator=g
            )
        return iter(items[self.rank : self.count : self.world][self.skip :].tolist())

    def __len__(self):
        return self.count // self.world - self.skip


def loader_stream(dataset, cfg, rank, world, first_update, workers):
    batch = cfg["batch"]
    global_batch = cfg["global_batch"]
    if batch < 1 or global_batch % (batch * world):
        raise ValueError(
            "Effective batch must be divisible by local batch times world size"
        )
    weights = None
    if cfg.get("weighted"):
        if all("weight" in row for row in dataset.rows):
            weights = torch.tensor(
                [r["weight"] for r in dataset.rows], dtype=torch.float64
            )
        else:
            counts = np.zeros(cfg["classes"], dtype=np.int64)
            for row in dataset.rows:
                counts[np.asarray(row["labels"], dtype=int)] += 1
            weights = torch.tensor(
                [sum(1 / max(1, counts[c]) for c in r["labels"]) for r in dataset.rows],
                dtype=torch.float64,
            )
        if not (torch.isfinite(weights).all() and (weights > 0).all()):
            raise ValueError("All sampling weights must be finite and positive")
    sampler = EpochSampler(
        len(dataset), cfg["seed"], rank, world, global_batch, weights, cfg.get("draws")
    )
    epoch_updates = sampler.count // global_batch
    first_epoch, within = divmod(first_update, epoch_updates)
    while True:
        sampler.epoch = first_epoch
        sampler.skip = within * global_batch // world
        dataset.epoch = first_epoch
        generator = torch.Generator().manual_seed(cfg["seed"] + first_epoch)
        yield from DataLoader(
            dataset,
            batch_size=batch,
            sampler=sampler,
            num_workers=workers,
            generator=generator,
            pin_memory=torch.cuda.is_available(),
        )
        first_epoch += 1
        within = 0


def ddp(module, device, world, unused=False):
    if world == 1:
        return module
    return torch.nn.parallel.DistributedDataParallel(
        module,
        device_ids=[device.index] if device.type == "cuda" else None,
        find_unused_parameters=unused,
    )


def synchronized():
    if dist.is_initialized():
        dist.barrier()
