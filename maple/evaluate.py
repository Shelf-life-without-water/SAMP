import argparse

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from .checkpoints import read_weights
from .data import AudioData, guard_holdout, read_manifest
from .finetune import Classifier
from .model import backbone
from .report import emit


def score(labels, logits, metric):
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite predictions")
    if metric == "accuracy":
        return float((labels.argmax(1) == logits.argmax(1)).mean() * 100)
    keep = labels.any(0)
    if not keep.any():
        raise ValueError("No positive labels")
    return float(
        100 * average_precision_score(labels[:, keep], logits[:, keep], average="macro")
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--output")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    state = read_weights(a.checkpoint)
    if state.get("kind") != "classifier" or state["step"] != state["budget"]:
        raise ValueError(
            "Evaluation requires the final classifier from a completed schedule"
        )
    rows = read_manifest(a.test, {"test"})
    guard_holdout(rows, state["train_groups"])
    cfg = state["config"]
    net = Classifier(backbone(state["architecture"]), cfg)
    net.load_state_dict(state["model"], strict=True)
    net = net.eval().to(a.device)
    data = AudioData(rows, cfg, "supervised", False)
    targets, preds = [], []
    with torch.inference_mode():
        for x, _, y in DataLoader(data, batch_size=a.batch, num_workers=a.workers):
            preds.append(net(x.to(a.device)).float().cpu().numpy())
            targets.append(y.numpy())
    metric = cfg["metric"]
    protocol = {
        "kind": "classifier",
        "config": cfg,
        "encoder": state["initial_encoder"],
        "architecture": state["architecture"],
    }
    emit(
        rows,
        metric,
        score(np.concatenate(targets), np.concatenate(preds), metric),
        protocol,
        a.output,
    )


if __name__ == "__main__":
    main()
