from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import AudioMosaicPretrain, interpolate_pos_embed_audio
from .objectives import (
    eligible_contrast,
    route_masks,
    shared_physical_indices,
    spectral_penalty,
    valid_l1,
)
from .predictor import CheckpointedPatchPredictor


def backbone(config):
    return AudioMosaicPretrain(
        spec_size=tuple(config["spec_size"]),
        embed_dim=config["width"],
        depth=config["depth"],
        num_heads=config["heads"],
        proj_bias=True,
        pre_norm=True,
        pos_trainable=True,
        pooling="avg",
        use_fc_norm=True,
        drop_path_rate=config.get("drop_path", 0.1),
        project_embedding_dim=128,
    )


def embedded(net, spectrogram):
    if spectrogram.ndim == 3:
        spectrogram = spectrogram.unsqueeze(1)
    return net.norm_pre(net.patch_drop(net._pos_embed(net.patch_embed(spectrogram))))


def tokens(net, spectrogram, indices=None, layers=False):
    x = embedded(net, spectrogram)
    if indices is not None:
        patch = x[:, 1:].gather(1, indices[..., None].expand(-1, -1, x.shape[-1]))
        x = torch.cat((x[:, :1], patch), dim=1)
    means = []
    for block in net.blocks:
        x = block(x)
        if layers:
            means.append(x.mean(1))
    x = net.norm(x)
    if layers:
        means[-1] = x.mean(1)
        return torch.stack(means, dim=1)
    return x


def adapt_frames(net, frames):
    old, bands = net.patch_embed.img_size
    if frames == old:
        return net
    if frames % 16 or bands % 16 or frames <= 0:
        raise ValueError("Input dimensions must be positive multiples of 16")
    target = (bands // 16, frames // 16)
    count = net.pos_embed.shape[1] - 1
    if count % target[1]:
        raise ValueError("Incompatible positional embedding grid")
    state = {"pos_embed": net.pos_embed.detach()}
    interpolate_pos_embed_audio(net, state, (count // target[1], target[1]), target)
    net.pos_embed = nn.Parameter(state["pos_embed"])
    net.img_size = net.patch_embed.img_size = (frames, bands)
    net.patch_embed.patch_hw = target
    net.patch_embed.num_patches = target[0] * target[1]
    return net


def channel_norm(values):
    return F.layer_norm(values.float(), (values.shape[-1],), eps=1e-6)


class MAPLE(nn.Module):
    def __init__(self, student, config, variant="full"):
        super().__init__()
        if variant not in {"full", "last_layer", "whole_view", "no_prediction"}:
            raise ValueError(f"Unknown variant {variant}")
        self.backbone = student
        self.variant = variant
        self.grid = tuple(v // 16 for v in student.patch_embed.img_size)
        self.depths = (
            config["teacher_layers"]
            if variant != "last_layer"
            else [len(student.blocks)]
        )
        if (
            not self.depths
            or sorted(set(self.depths)) != self.depths
            or not 1 <= self.depths[0] <= self.depths[-1] <= len(student.blocks)
        ):
            raise ValueError(
                "Teacher layers must be distinct, ordered, one-based block indices"
            )
        self.temperature = config.get("temperature", 0.1)
        self.teacher_backbone = deepcopy(student).requires_grad_(False).eval()
        self.predictor = CheckpointedPatchPredictor(
            student_dim=student.embed_dim,
            teacher_dim=student.embed_dim,
            predictor_dim=config["predictor_width"],
            depth=config["predictor_depth"],
            num_heads=config["predictor_heads"],
            grid=self.grid,
            grad_checkpointing=False,
        )

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, "teacher_backbone"):
            self.teacher_backbone.eval()
        return self

    @torch.no_grad()
    def teacher_targets(self, spec, selected):
        x = embedded(self.teacher_backbone, spec)
        row, patch = selected.nonzero(as_tuple=True)
        total = x.new_zeros((len(row), x.shape[-1]), dtype=torch.float32)
        for depth, block in enumerate(self.teacher_backbone.blocks, 1):
            x = block(x)
            if depth in self.depths:
                total += channel_norm(x[row, patch + 1])
        target = x.new_zeros(
            (len(x), selected.shape[1], x.shape[-1]), dtype=torch.float32
        )
        target[row, patch] = channel_norm(total / len(self.depths))
        return target

    def forward(self, spec, valid_rows, calibration=False):
        batch = len(spec)
        valid = valid_rows[..., None].expand(-1, -1, self.grid[1]).reshape(batch, -1)
        it, jf = shared_physical_indices(batch, self.grid, spec.device)
        masks = route_masks(it, jf, valid)
        ht = tokens(self.backbone, spec, it)
        hf = tokens(self.backbone, spec, jf)
        representations = []
        for h, ids, branch in ((ht, it, "time_visible"), (hf, jf, "frequency_visible")):
            region = masks[branch] if self.variant == "whole_view" else masks["common"]
            mask = region.gather(1, ids).unsqueeze(-1)
            mean = torch.where(mask, h[:, 1:].float(), 0.0).sum(1) / mask.sum(
                1
            ).clamp_min(1)
            representations.append(self.backbone.projector(self.backbone.fc_norm(mean)))
        with torch.autocast(device_type=spec.device.type, enabled=False):
            contrast, _, _ = eligible_contrast(
                *representations, masks["common"].any(1), self.temperature
            )
            spectral = (
                spectral_penalty(ht.mean(1))[0] + spectral_penalty(hf.mean(1))[0]
            ) * 0.5
        if calibration:
            return contrast, spectral, (ht, hf)
        patch_loss = contrast.detach().new_zeros(())
        if self.variant != "no_prediction":
            t = masks["from_time"] & masks["time_visible"].any(1, keepdim=True)
            f = masks["from_frequency"] & masks["frequency_visible"].any(
                1, keepdim=True
            )
            target = self.teacher_targets(spec, t | f)
            pred_t = self.predictor(ht[:, 1:], it, valid_mask=valid)
            pred_f = self.predictor(hf[:, 1:], jf, valid_mask=valid)
            patch_loss = (
                valid_l1(pred_t, target, t)[0] + valid_l1(pred_f, target, f)[0]
            ) * 0.5
        return contrast, spectral, patch_loss
