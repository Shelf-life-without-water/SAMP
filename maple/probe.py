import argparse
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from .checkpoints import atomic_save, read_weights
from .data import groups, guard_holdout
from .evaluate import score
from .features import read_cache
from .runtime import cosine
from .report import emit


class LinearHead(nn.Module):
    def __init__(self, kind, layers, dim, classes):
        super().__init__()
        self.kind = kind
        self.linear = nn.Linear(dim, classes)
        if kind in ("weighted", "attentive"):
            self.mix = nn.Parameter(torch.zeros(layers if kind == "weighted" else dim))
        elif kind != "final" and not (kind.isdecimal() and int(kind) < layers):
            raise ValueError("Use final, a zero-based layer, weighted, or attentive")

    def forward(self, x):
        if self.kind in ("weighted", "attentive"):
            weights = (
                self.mix
                if self.kind == "weighted"
                else x @ self.mix / math.sqrt(x.shape[-1])
            )
            v = (x * weights.softmax(-1).unsqueeze(-1)).sum(1)
        else:
            v = x[:, -1 if self.kind == "final" else int(self.kind)]
        return self.linear(v)


def predict(net, x, device, batch):
    net.eval()
    with torch.inference_mode():
        return np.concatenate(
            [
                net(torch.tensor(x[i : i + batch], device=device)).cpu().numpy()
                for i in range(0, len(x), batch)
            ]
        )


def signature(info):
    return {k: info[k] for k in ("encoder", "config", "all_layers", "precision")}


def fit(a):
    x, y, rows, info = read_cache(a.train, "train")
    shape = (x.shape[1], x.shape[2], y.shape[1])
    group_keys = groups(rows)
    meta = dict(
        kind="probe",
        signature=signature(info),
        train_groups=group_keys,
        head=a.head,
        shape=shape,
        metric=info["config"]["metric"],
    )
    if a.head != "logistic":
        meta["fit_config"] = dict(
            epochs=a.epochs, batch=a.batch, seed=a.seed, validation=bool(a.val)
        )
    if Path(a.out).exists():
        raise FileExistsError(a.out)
    if a.head == "logistic":
        if meta["metric"] != "accuracy" or a.val:
            raise ValueError(
                "Logistic regression uses one labeled training split and a fixed estimator"
            )
        values = np.asarray(x[:, -1])
        scale = StandardScaler().fit(values)
        reg = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, tol=1e-5).fit(
            scale.transform(values), y.argmax(1)
        )
        if len(reg.classes_) != shape[2] or not np.array_equal(
            reg.classes_, np.arange(shape[2])
        ):
            raise ValueError("Training split must cover every class")
        meta.update(
            mean=torch.tensor(scale.mean_),
            scale=torch.tensor(scale.scale_),
            weight=torch.tensor(reg.coef_),
            bias=torch.tensor(reg.intercept_),
        )
        atomic_save(meta, a.out)
        return
    if a.head != "final" and not info["all_layers"]:
        raise ValueError("Layer readouts need --all-layers during extraction")
    val = None
    if a.val:
        vx, vy, vr, vi = read_cache(a.val, "val")
        if signature(vi) != signature(info):
            raise ValueError("Inconsistent features")
        guard_holdout(vr, group_keys)
        meta["validation_groups"] = groups(vr)
        val = vx, vy
    if a.epochs < 1 or a.batch < 1:
        raise ValueError("epochs and batch must be positive")
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    net = LinearHead(a.head, *shape).to(dev)
    optim = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0)
    gen = torch.Generator().manual_seed(a.seed)
    steps = math.ceil(len(x) / a.batch)
    best = -math.inf
    for epoch in range(a.epochs):
        net.train()
        for i, indices in enumerate(
            torch.randperm(len(x), generator=gen).split(a.batch)
        ):
            opt_step = epoch * steps + i
            optim.param_groups[0]["lr"] = cosine(
                opt_step, a.epochs * steps, steps, 0.001, 0.00001
            )
            idx = indices.numpy()
            pred = net(torch.tensor(x[idx], device=dev))
            loss = F.binary_cross_entropy_with_logits(
                pred, torch.tensor(y[idx], dtype=torch.float32, device=dev)
            )
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        if val is not None:
            current = score(val[1], predict(net, val[0], dev, a.batch), meta["metric"])
            if current > best:
                best = current
                meta["state"] = {
                    k: v.detach().cpu().clone() for k, v in net.state_dict().items()
                }
    if val is None:
        meta["state"] = net.cpu().state_dict()
    atomic_save(meta, a.out)


def evaluate(a):
    s = read_weights(a.checkpoint)
    x, y, r, info = read_cache(a.test, "test")
    if s["kind"] != "probe" or signature(info) != s["signature"]:
        raise ValueError("Incompatible probe and features")
    guard_holdout(r, s["train_groups"])
    guard_holdout(r, s.get("validation_groups", []))
    if s["head"] == "logistic":
        z = (x[:, -1] - s["mean"].numpy()) / s["scale"].numpy()
        pred = z @ s["weight"].numpy().T + s["bias"].numpy()
        if pred.shape[1] == 1 and y.shape[1] == 2:
            pred = np.concatenate((-pred, pred), axis=1)
    else:
        net = LinearHead(s["head"], *s["shape"]).to(a.device)
        net.load_state_dict(s["state"])
        pred = predict(net, x, a.device, a.batch)
    protocol = {k: s[k] for k in ("kind", "signature", "head", "fit_config") if k in s}
    emit(
        r,
        s["metric"],
        score(y, pred, s["metric"]),
        protocol,
        getattr(a, "output", None),
    )


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--train", required=True)
    f.add_argument("--val")
    f.add_argument("--out", required=True)
    f.add_argument(
        "--head",
        default="final",
        help="final, zero-based layer index, weighted, attentive, or logistic",
    )
    f.add_argument("--epochs", type=int, default=30)
    f.add_argument("--seed", type=int, default=42)
    e = sub.add_parser("evaluate")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--test", required=True)
    e.add_argument("--output")
    for s in (f, e):
        s.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
        s.add_argument("--batch", type=int, default=512)
    a = p.parse_args()
    (fit if a.action == "fit" else evaluate)(a)


if __name__ == "__main__":
    main()
