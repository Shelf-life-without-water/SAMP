import collections.abc
from itertools import repeat
import numpy as np
import timm
import torch
from torch import nn
import torch.utils.checkpoint as checkpoint
from timm.layers import LayerNorm, RmsNorm


def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable):
            return x
        return tuple(repeat(x, n))

    return parse


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):

    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega

    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)

    emb_sin = np.sin(out)
    emb_cos = np.cos(out)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)
    return emb


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    emb = np.concatenate([emb_h, emb_w], axis=1)
    return emb


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0)
    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate(
            [np.zeros([1, embed_dim], dtype=np.float32), pos_embed], axis=0
        )
    return pos_embed


def get_2d_sincos_pos_embed_flexible(embed_dim, grid_size, cls_token=False):
    grid_h = np.arange(grid_size[0], dtype=np.float32)
    grid_w = np.arange(grid_size[1], dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0)
    grid = grid.reshape([2, 1, grid_size[0], grid_size[1]])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate(
            [np.zeros([1, embed_dim], dtype=np.float32), pos_embed], axis=0
        )
    return pos_embed


to_2tuple = _ntuple(2)


class PatchEmbed(nn.Module):
    def __init__(
        self,
        img_size=(512, 128),
        patch_size=16,
        in_chans=1,
        embed_dim=1024,
        norm_layer=None,
    ):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.patch_hw = (img_size[1] // patch_size[1], img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()
        self.init_weights()

    def init_weights(self):
        nn.init.trunc_normal_(self.proj.weight, std=0.01)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x


def override_norm_eps(model):

    for module in model.modules():
        if isinstance(
            module, (nn.LayerNorm, LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, RmsNorm)
        ):
            module.eps = 1.0e-6


class AudioMosaicTransformer(timm.models.vision_transformer.VisionTransformer):
    def __init__(
        self,
        spec_size=(1024, 128),
        patch_size=(16, 16),
        in_chans=1,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_norm=False,
        proj_bias=False,
        pre_norm=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        use_checkpoint=False,
        norm_layer_type="layernorm",
        act_type="gelu",
        mask_ratio=None,
        pos_trainable=False,
        mask_ratio_time=0.8,
        mask_ratio_freq=0.8,
        checkpointing_fraction=1.0,
        freeze_patch_embed=False,
        debug=False,
    ):
        if norm_layer_type == "layernorm":
            norm_layer = LayerNorm
        elif norm_layer_type == "rmsnorm":
            norm_layer = RmsNorm
        if act_type == "gelu":
            act_layer = nn.GELU
        elif act_type == "silu":
            act_layer = nn.SiLU
        super(AudioMosaicTransformer, self).__init__(
            img_size=spec_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            pre_norm=pre_norm,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            proj_bias=proj_bias,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_layer=norm_layer,
            act_layer=act_layer,
        )
        self.img_size = spec_size
        self.grad_checkpointing = use_checkpoint
        self.checkpointing_fraction = checkpointing_fraction
        self.patch_embed = PatchEmbed(
            img_size=spec_size,
            patch_size=patch_size,
            in_chans=1,
            embed_dim=embed_dim,
            norm_layer=norm_layer,
        )
        self.norm = norm_layer(self.num_features)
        self.mask_ratio = mask_ratio
        self.mask_ratio_time = mask_ratio_time
        self.mask_ratio_freq = mask_ratio_freq
        self.pos_trainable = pos_trainable

        num_patches = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim), requires_grad=pos_trainable
        )
        self.debug = debug
        self._init_weights()
        override_norm_eps(self)
        if freeze_patch_embed:
            for param in self.patch_embed.parameters():
                param.requires_grad = False

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(
                m, (nn.LayerNorm, nn.BatchNorm2d, nn.BatchNorm1d, RmsNorm, LayerNorm)
            ):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.ones_(m.weight)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)

        if hasattr(self, "pos_embed") and self.pos_embed is not None:
            pos_embed = get_2d_sincos_pos_embed_flexible(
                self.pos_embed.shape[-1], self.patch_embed.patch_hw, cls_token=True
            )
            self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

    def random_masking(self, x, mask_ratio):
        N, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio))
        noise = torch.rand(N, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_masked, mask, ids_restore, ids_keep

    def time_masking(self, x, mask_ratio):

        B, T, F, D = x.shape
        len_keep = int(T * (1 - mask_ratio))
        noise = torch.rand(B, T, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]

        x_masked = torch.gather(
            x, dim=1, index=ids_keep[:, :, None, None].expand(-1, -1, F, D)
        )
        x_masked = x_masked.reshape(B, -1, D)

        mask_time = torch.ones([B, T], device=x.device)
        mask_time[:, :len_keep] = 0
        mask_time = torch.gather(mask_time, dim=1, index=ids_restore)
        mask = mask_time.unsqueeze(-1).expand(-1, -1, F).reshape(B, -1)

        freq_idx = torch.arange(F, device=x.device)
        ids_keep_tokens = (ids_keep.unsqueeze(-1) * F + freq_idx).reshape(B, -1)
        ids_restore_tokens = (ids_restore.unsqueeze(-1) * F + freq_idx).reshape(B, -1)

        return x_masked, mask, ids_restore_tokens, ids_keep_tokens

    def freq_masking(self, x, mask_ratio):

        B, T, F, D = x.shape
        len_keep = int(F * (1 - mask_ratio))
        noise = torch.rand(B, F, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]

        x_masked = torch.gather(
            x, dim=2, index=ids_keep[:, None, :, None].expand(-1, T, -1, D)
        )
        x_masked = x_masked.reshape(B, -1, D)

        mask_freq = torch.ones([B, F], device=x.device)
        mask_freq[:, :len_keep] = 0
        mask_freq = torch.gather(mask_freq, dim=1, index=ids_restore)
        mask = mask_freq.unsqueeze(1).expand(-1, T, -1).reshape(B, -1)

        time_idx = torch.arange(T, device=x.device).view(1, T, 1)
        ids_keep_tokens = (time_idx * F + ids_keep.view(B, 1, -1)).reshape(B, -1)
        ids_restore_tokens = (time_idx * F + ids_restore.view(B, 1, -1)).reshape(B, -1)

        return x_masked, mask, ids_restore_tokens, ids_keep_tokens

    def forward_features(
        self,
        x: torch.Tensor,
        get_layer_results=False,
        get_mask=False,
        masking_type=None,
    ) -> torch.Tensor:
        x = self.patch_embed(x)
        x = self._pos_embed(x)
        x = self.patch_drop(x)
        x = self.norm_pre(x)

        mask, ids_restore, ids_keep = None, None, None
        B, L, D = x.shape
        if self.training and (self.mask_ratio is not None or masking_type is not None):
            cls, x = x[:, :1, :], x[:, 1:, :]
            if masking_type == "time":
                T = self.patch_embed.patch_hw[0]
                F = self.patch_embed.patch_hw[1]
                x = x.view(B, T, F, D)
                x, mask, ids_restore, ids_keep = self.time_masking(
                    x, self.mask_ratio_time
                )
            elif masking_type == "freq":
                T = self.patch_embed.patch_hw[0]
                F = self.patch_embed.patch_hw[1]
                x = x.view(B, T, F, D)
                x, mask, ids_restore, ids_keep = self.freq_masking(
                    x, self.mask_ratio_freq
                )
            else:
                x, mask, ids_restore, ids_keep = self.random_masking(x, self.mask_ratio)
            x = torch.cat((cls, x), dim=1)

        layer_results = []
        if self.grad_checkpointing and not torch.jit.is_scripting():
            layer_index = int(len(self.blocks) * self.checkpointing_fraction)
            for i, blk in enumerate(self.blocks):
                if i < layer_index:
                    x = checkpoint.checkpoint(blk, x, use_reentrant=False)
                else:
                    x = blk(x)
                if get_layer_results:
                    layer_results.append(x)
        else:
            for blk in self.blocks:
                x = blk(x)
                if get_layer_results:
                    layer_results.append(x)
        x = self.norm(x)
        if get_layer_results:
            return x, layer_results
        if get_mask:
            return x, mask, ids_restore, ids_keep
        return x

    def forward(self, x, get_layer_results=False, masking_type=None):
        if len(x.shape) == 3:
            x = x.unsqueeze(1)
        x = self.forward_features(
            x, get_layer_results=get_layer_results, masking_type=masking_type
        )
        if get_layer_results:
            x, layer_results = x
            return x, layer_results
        return x


class BatchNorm1dNoBias(nn.BatchNorm1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bias.requires_grad = False


class AudioMosaicPretrain(AudioMosaicTransformer):
    def __init__(
        self,
        spec_size=(1024, 128),
        patch_size=(16, 16),
        in_chans=1,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_norm=False,
        proj_bias=False,
        pre_norm=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        use_checkpoint=False,
        norm_layer_type="layernorm",
        act_type="gelu",
        mask_ratio=None,
        pos_trainable=False,
        mask_ratio_time=0.8,
        mask_ratio_freq=0.8,
        checkpointing_fraction=1.0,
        freeze_patch_embed=False,
        logit_scale_init=0.07,
        pooling="cls",
        learnable_tau=False,
        project_embedding_dim=128,
        learnable_bias=False,
        online_classifier=False,
        num_classes=527,
        use_fc_norm=False,
        **kwargs,
    ):
        super(AudioMosaicPretrain, self).__init__(
            spec_size=spec_size,
            patch_size=patch_size,
            pre_norm=pre_norm,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            proj_bias=proj_bias,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            use_checkpoint=use_checkpoint,
            norm_layer_type=norm_layer_type,
            act_type=act_type,
            mask_ratio=mask_ratio,
            pos_trainable=pos_trainable,
            mask_ratio_time=mask_ratio_time,
            mask_ratio_freq=mask_ratio_freq,
            checkpointing_fraction=checkpointing_fraction,
            freeze_patch_embed=freeze_patch_embed,
        )
        del self.head
        self.checkpointing_fraction = checkpointing_fraction
        self.pooling = pooling
        self.learnable_tau = learnable_tau
        self.learnable_bias = learnable_bias
        self.online_classifier = online_classifier
        self.use_fc_norm = use_fc_norm
        if learnable_tau:
            self.logit_scale = nn.Parameter(
                torch.ones([]) * np.log(1 / logit_scale_init)
            )
        if learnable_bias:
            self.logit_bias = nn.Parameter(torch.zeros([]))
        if online_classifier:
            self.online_classifier = nn.Linear(embed_dim, num_classes)
            self.online_classifier.weight.data.normal_(mean=0.0, std=0.01)
            self.online_classifier.bias.data.zero_()
        if use_fc_norm:
            self.norm = nn.Identity()
            if norm_layer_type == "layernorm":
                self.fc_norm = LayerNorm(embed_dim)
                nn.init.constant_(self.fc_norm.bias, 0)
                nn.init.constant_(self.fc_norm.weight, 1.0)
            elif norm_layer_type == "rmsnorm":
                self.fc_norm = RmsNorm(embed_dim)
                nn.init.constant_(self.fc_norm.weight, 1.0)
        else:
            self.fc_norm = nn.Identity()
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=False),
            nn.Linear(512, project_embedding_dim, bias=False),
            BatchNorm1dNoBias(project_embedding_dim),
        )

        for m in self.projector.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
            elif isinstance(m, nn.BatchNorm1d) or isinstance(m, BatchNorm1dNoBias):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def get_features(self, x):
        x = super().forward(x)
        if self.pooling == "avg":
            f = x.mean(dim=1)
        else:
            f = x[:, 0, :]
        return f

    def get_logit_scale(self, min_tau=0.01, max_tau=1.0):

        tau = (1.0 / self.logit_scale.exp()).clamp(min_tau, max_tau)
        return 1.0 / tau

    def forward(self, x):
        if type(x) is dict:
            x, masking_type = x["x"], x["branch"]
        else:
            masking_type = None
        x = super().forward(x, masking_type=masking_type)
        toks = x
        if self.pooling == "avg":
            f = x.mean(dim=1)
        elif self.pooling == "cls":
            f = x[:, 0, :]
        z = self.projector(self.fc_norm(f))
        results = {
            "z": z,
            "f": f,
            "toks": toks,
        }
        if self.learnable_tau:
            results["logit_scale"] = self.get_logit_scale()
        if self.learnable_bias:
            results["logit_bias"] = self.logit_bias
        if self.online_classifier:
            results["online_logits"] = self.online_classifier(f.detach())
        return results


def interpolate_pos_embed_audio(model, checkpoint_model, orig_size, new_size):

    if "pos_embed" in checkpoint_model:
        pos_embed_checkpoint = checkpoint_model["pos_embed"]
        embedding_size = pos_embed_checkpoint.shape[-1]

        if orig_size != new_size:
            print(
                "Position interpolate from %dx%d to %dx%d"
                % (orig_size[0], orig_size[1], new_size[0], new_size[1]),
                flush=True,
            )

            cls_token = pos_embed_checkpoint[:, :1, :]
            pos_tokens = pos_embed_checkpoint[:, 1:, :]

            T_old, F_old = orig_size
            pos_tokens = pos_tokens.reshape(-1, T_old, F_old, embedding_size)

            pos_tokens = pos_tokens.permute(0, 3, 1, 2)
            T_new, F_new = new_size
            pos_tokens = torch.nn.functional.interpolate(
                pos_tokens, size=(T_new, F_new), mode="bilinear", align_corners=False
            )

            pos_tokens = pos_tokens.permute(0, 2, 3, 1)

            pos_tokens = pos_tokens.flatten(1, 2)

            new_pos_embed = torch.cat((cls_token, pos_tokens), dim=1)
            checkpoint_model["pos_embed"] = new_pos_embed
