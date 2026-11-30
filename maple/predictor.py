import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


def sincos_2d(grid: tuple[int, int], dim: int) -> Tensor:

    time, frequency = map(int, grid)
    if time < 1 or frequency < 1 or dim < 4 or dim % 4:
        raise ValueError(
            "Positive grid and predictor dimension divisible by four required"
        )
    t, f = torch.meshgrid(torch.arange(time), torch.arange(frequency), indexing="ij")
    scales = 10000.0 ** (-torch.arange(dim // 4, dtype=torch.float32) / (dim // 4))
    phases_t = t.reshape(-1, 1).float() * scales
    phases_f = f.reshape(-1, 1).float() * scales
    return torch.cat(
        (phases_t.sin(), phases_t.cos(), phases_f.sin(), phases_f.cos()), dim=1
    )


def _validate_indices(
    indices: Tensor, batch: int, count: int, device: torch.device
) -> None:
    if indices.ndim != 2 or indices.shape[0] != batch or indices.shape[1] < 1:
        raise ValueError(
            "Visible indices must have shape [batch, nonzero visible tokens]"
        )
    if indices.dtype != torch.long or indices.device != device:
        raise ValueError("Visible indices must be int64 on the token device")
    if bool((indices < 0).any()) or bool((indices >= count).any()):
        raise ValueError("Visible index outside physical patch grid")
    if indices.shape[1] > 1 and bool(
        (indices.sort(dim=1).values.diff(dim=1) == 0).any()
    ):
        raise ValueError("Duplicate visible patch index")


class MaskedPatchPredictor(nn.Module):
    def __init__(
        self,
        student_dim: int = 768,
        teacher_dim: int = 768,
        predictor_dim: int = 384,
        depth: int = 6,
        num_heads: int = 12,
        grid: tuple[int, int] = (64, 8),
        mlp_ratio: float = 4.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if student_dim < 1 or teacher_dim < 1 or depth < 1 or num_heads < 1:
            raise ValueError("Positive dimensions, depth and number of heads required")
        if predictor_dim % num_heads or mlp_ratio <= 0:
            raise ValueError(
                "Predictor dimension must divide heads; positive MLP ratio required"
            )
        self.grid = tuple(map(int, grid))
        self.student_dim, self.teacher_dim = int(student_dim), int(teacher_dim)
        self.num_patches = self.grid[0] * self.grid[1]
        self.input_projection = nn.Linear(student_dim, predictor_dim)
        self.mask_token = nn.Parameter(torch.empty(1, 1, predictor_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.register_buffer(
            "position",
            sincos_2d(self.grid, predictor_dim).unsqueeze(0),
            persistent=True,
        )

        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=predictor_dim,
                    nhead=num_heads,
                    dim_feedforward=int(predictor_dim * mlp_ratio),
                    dropout=0.0,
                    activation="gelu",
                    layer_norm_eps=norm_eps,
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(predictor_dim, eps=norm_eps)
        self.output_projection = nn.Linear(predictor_dim, teacher_dim)

    def forward(
        self,
        visible_tokens: Tensor,
        visible_indices: Tensor,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        if visible_tokens.ndim != 3 or visible_tokens.shape[-1] != self.student_dim:
            raise ValueError("Expected [batch, visible tokens, student_dim]")
        batch = visible_tokens.shape[0]
        _validate_indices(
            visible_indices, batch, self.num_patches, visible_tokens.device
        )
        if visible_tokens.shape[:2] != visible_indices.shape:
            raise ValueError("Visible features and indices disagree")
        padding = None
        if valid_mask is not None:
            if (
                valid_mask.shape != (batch, self.num_patches)
                or valid_mask.dtype != torch.bool
            ):
                raise ValueError("valid_mask must be boolean [batch, physical patches]")
            if valid_mask.device != visible_tokens.device:
                raise ValueError("valid_mask must be on the token device")
            if not bool(valid_mask.gather(1, visible_indices).any(dim=1).all()):
                raise ValueError(
                    "Every sample needs at least one valid visible context token"
                )
            padding = ~valid_mask
        projected = self.input_projection(visible_tokens)
        full = (
            self.mask_token.to(projected.dtype)
            .expand(batch, self.num_patches, -1)
            .clone()
        )
        full.scatter_(1, visible_indices.unsqueeze(-1).expand_as(projected), projected)
        full = full + self.position.to(device=full.device, dtype=full.dtype)
        for layer in self.layers:
            full = layer(full, src_key_padding_mask=padding)
        return self.output_projection(self.norm(full))


class CheckpointedPatchPredictor(MaskedPatchPredictor):
    def __init__(self, *args, grad_checkpointing=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.grad_checkpointing = bool(grad_checkpointing)

    def forward(self, visible_tokens, visible_indices, valid_mask=None):
        if visible_tokens.ndim != 3 or visible_tokens.shape[-1] != self.student_dim:
            raise ValueError("Expected [batch, visible patches, student_dim]")
        batch = len(visible_tokens)
        _validate_indices(
            visible_indices, batch, self.num_patches, visible_tokens.device
        )
        if visible_tokens.shape[:2] != visible_indices.shape:
            raise ValueError("Visible features and coordinates disagree")
        if valid_mask is None:
            valid_mask = torch.ones(
                batch, self.num_patches, device=visible_tokens.device, dtype=torch.bool
            )
        if valid_mask.dtype != torch.bool or valid_mask.shape != (
            batch,
            self.num_patches,
        ):
            raise ValueError("valid_mask must be boolean [batch, physical patches]")
        if valid_mask.device != visible_tokens.device:
            raise ValueError("Validity and context must share device")
        projected = self.input_projection(visible_tokens)
        mask_value = self.mask_token.to(projected.dtype)
        context_valid = valid_mask.gather(1, visible_indices)
        projected = torch.where(context_valid[..., None], projected, mask_value)
        full = mask_value.expand(batch, self.num_patches, -1).clone()
        full.scatter_(1, visible_indices[..., None].expand_as(projected), projected)
        full = full + self.position.to(device=full.device, dtype=full.dtype)
        padding = ~valid_mask.clone()
        empty = ~valid_mask.any(1)
        padding[empty, 0] = False
        for layer in self.layers:
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                full = checkpoint(
                    layer, full, src_key_padding_mask=padding, use_reentrant=False
                )
            else:
                full = layer(full, src_key_padding_mask=padding)
        return self.output_projection(self.norm(full))
