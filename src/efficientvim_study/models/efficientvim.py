"""课程规模 EfficientViM 模型与 HSM 消融变体实现。

Adapted from https://github.com/mlvlab/EfficientViM
(commit 304340cb9c339b61669250d058525c9cdadd5e93, MIT License).

相对官方实现的主要课程适配与扩展：
1. 新增 CifarStem（总 2x 下采样），使 32x32 输入在三个 Stage 中保持
   16x16 (L=256) -> 8x8 (L=64) -> 4x4 (L=16)，避免原版 16x Stem 导致特征塌缩至 1x1。
2. 支持 mixer_type 参数（'hsm_ssd' / 'conv_equiv' / 'none'），便于严格检验假设 H2：
   - 'none': 去掉 HSM 混合层；
   - 'conv_equiv': 使用近似等参数量（~3D^2）的局部深度卷积+门控点卷积替代 HSM-SSD。
3. 支持 use_msf 开关，便于消融多阶段隐藏状态融合（MSF）。
4. 新增 inspect_stage_shapes 方法，便于审计和教学验证各 Stage 张量尺寸。
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import SqueezeExcite, trunc_normal_

MixerType = Literal["hsm_ssd", "conv_equiv", "none"]
StemType = Literal["cifar", "imagenet"]


class LayerNorm2D(nn.Module):
    """对 2D 特征图 (B, C, H, W) 沿通道维度执行 LayerNorm。"""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class LayerNorm1D(nn.Module):
    """对 1D 序列张量 (B, C, L) 沿通道维度执行 LayerNorm。"""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class ConvLayer2D(nn.Module):
    """2D 卷积 + 可选 BatchNorm + 可选激活函数。"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        norm: type[nn.Module] | None = nn.BatchNorm2d,
        act_layer: type[nn.Module] | None = nn.ReLU,
        bn_weight_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_dim,
            out_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.norm = norm(num_features=out_dim) if norm is not None else None
        self.act = act_layer() if act_layer is not None else None
        if isinstance(self.norm, nn.BatchNorm2d):
            nn.init.constant_(self.norm.weight, bn_weight_init)
            nn.init.constant_(self.norm.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        if self.act is not None:
            x = self.act(x)
        return x


class ConvLayer1D(nn.Module):
    """1D 卷积（常用于 1x1 通道投影）+ 可选 BatchNorm + 可选激活函数。"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        norm: type[nn.Module] | None = nn.BatchNorm1d,
        act_layer: type[nn.Module] | None = nn.ReLU,
        bn_weight_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_dim,
            out_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.norm = norm(num_features=out_dim) if norm is not None else None
        self.act = act_layer() if act_layer is not None else None
        if isinstance(self.norm, nn.BatchNorm1d):
            nn.init.constant_(self.norm.weight, bn_weight_init)
            nn.init.constant_(self.norm.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        if self.act is not None:
            x = self.act(x)
        return x


class FFN(nn.Module):
    """两层 1x1 卷积组成的前馈网络（expansion ratio 默认 4）。"""

    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = ConvLayer2D(in_dim, hidden_dim, kernel_size=1)
        self.fc2 = ConvLayer2D(
            hidden_dim,
            in_dim,
            kernel_size=1,
            act_layer=None,
            bn_weight_init=0.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(x))


class ImageNetStem(nn.Module):
    """原论文 16x 下采样 Stem（适用于 224x224 输入）。"""

    def __init__(self, in_dim: int = 3, dim: int = 128) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            ConvLayer2D(in_dim, dim // 8, kernel_size=3, stride=2, padding=1),
            ConvLayer2D(dim // 8, dim // 4, kernel_size=3, stride=2, padding=1),
            ConvLayer2D(dim // 4, dim // 2, kernel_size=3, stride=2, padding=1),
            ConvLayer2D(
                dim // 2, dim, kernel_size=3, stride=2, padding=1, act_layer=None
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class CifarStem(nn.Module):
    """CIFAR-100 (32x32) 适配 Stem：总下采样 2x，输出 16x16 (L=256) 特征图。"""

    def __init__(self, in_dim: int = 3, dim: int = 128) -> None:
        super().__init__()
        mid_dim = max(dim // 2, 32)
        self.conv = nn.Sequential(
            ConvLayer2D(in_dim, mid_dim, kernel_size=3, stride=1, padding=1),
            ConvLayer2D(mid_dim, dim, kernel_size=3, stride=2, padding=1),
            ConvLayer2D(dim, dim, kernel_size=3, stride=1, padding=1, act_layer=None),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class PatchMerging(nn.Module):
    """Stage 间 2x 下采样与通道扩展模块（含 SE 注意力）。"""

    def __init__(self, in_dim: int, out_dim: int, ratio: float = 4.0) -> None:
        super().__init__()
        hidden_dim = int(out_dim * ratio)
        self.conv = nn.Sequential(
            ConvLayer2D(in_dim, hidden_dim, kernel_size=1),
            ConvLayer2D(
                hidden_dim,
                hidden_dim,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=hidden_dim,
            ),
            SqueezeExcite(hidden_dim, 0.25),
            ConvLayer2D(hidden_dim, out_dim, kernel_size=1, act_layer=None),
        )
        self.dwconv1 = ConvLayer2D(
            in_dim, in_dim, kernel_size=3, padding=1, groups=in_dim, act_layer=None
        )
        self.dwconv2 = ConvLayer2D(
            out_dim, out_dim, kernel_size=3, padding=1, groups=out_dim, act_layer=None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dwconv1(x)
        x = self.conv(x)
        x = x + self.dwconv2(x)
        return x


class HSMSSD(nn.Module):
    """单头隐藏状态混合器-状态空间对偶层（HSM-SSD, CVPR 2025 Algorithm 1）。

    核心思想：先将长度为 L 的序列压缩至 N 个隐藏状态 (B, D, N)，在隐藏状态空间
    执行 O(N D^2) 线性投影与 SiLU 门控，再通过 C 广播回 (B, D, H, W)。
    """

    def __init__(
        self,
        d_model: int,
        ssd_expand: float = 1.0,
        a_init_range: tuple[float, float] = (1.0, 16.0),
        state_dim: int = 49,
    ) -> None:
        super().__init__()
        self.d_inner = int(ssd_expand * d_model)
        self.state_dim = state_dim

        self.bcdt_proj = ConvLayer1D(
            d_model, 3 * state_dim, kernel_size=1, norm=None, act_layer=None
        )
        conv_dim = 3 * state_dim
        self.dw = ConvLayer2D(
            conv_dim,
            conv_dim,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=conv_dim,
            norm=None,
            act_layer=None,
            bn_weight_init=0.0,
        )
        self.hz_proj = ConvLayer1D(
            d_model, 2 * self.d_inner, kernel_size=1, norm=None, act_layer=None
        )
        self.out_proj = ConvLayer1D(
            self.d_inner,
            d_model,
            kernel_size=1,
            norm=None,
            act_layer=None,
            bn_weight_init=0.0,
        )

        a_init = torch.empty(self.state_dim, dtype=torch.float32).uniform_(
            *a_init_range
        )
        self.A = nn.Parameter(a_init)
        self.act = nn.SiLU()
        self.D = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """前向计算。

        Args:
            x: 展平且经 LayerNorm1D 归一化后的输入，形状 (B, D, L)，其中 L = H * H。

        Returns:
            (y, h): y 形状为 (B, D, H, W)，隐藏状态 h 形状为 (B, D, N)。
        """
        batch, _, seq_len = x.shape
        height = int(math.isqrt(seq_len))
        if height * height != seq_len:
            raise ValueError(
                f"HSMSSD expects square token grid L=H*H, got L={seq_len}."
            )

        # Step 1-2: 生成 B, C, dt 并经局部 3x3 DWConv 平滑 -> 各为 (B, N, L)
        bcdt = self.dw(self.bcdt_proj(x).view(batch, -1, height, height)).flatten(2)
        b_mat, c_mat, dt = torch.split(
            bcdt, [self.state_dim, self.state_dim, self.state_dim], dim=1
        )

        # Step 3: 状态级重要性权重 A ∈ (B, N, L)，单头设计避免多头 copy/reshape 开销
        a_mat = (dt + self.A.view(1, -1, 1)).softmax(dim=-1)

        # Step 4: 序列压缩到隐藏状态 h_in ∈ (B, D, N)  [O(LND)]
        ab = a_mat * b_mat
        h = x @ ab.transpose(-2, -1)

        # Step 5-6: 在压缩的隐藏状态空间执行线性投影与 SiLU 门控  [O(ND^2)]
        h, z = torch.split(self.hz_proj(h), [self.d_inner, self.d_inner], dim=1)
        h = self.out_proj(h * self.act(z) + h * self.D)

        # Step 7: 通过 C 广播回二维空间 (B, D, H, W)  [O(LND)]
        y = (h @ c_mat).view(batch, -1, height, height).contiguous()
        return y, h


class EquivConvMixer(nn.Module):
    """H2 消融模块：用近似等参数量（~3D^2）的局部卷积+门控替代 HSM-SSD。

    保留与 HSM-SSD 相同的通道投影容量（D->2D 门控 + D->D 输出）与 SiLU 激活，
    但将全局隐藏状态压缩替换为局部 3x3 深度卷积，从而分离「全局状态空间混合」
    与「单纯参数量」的贡献。
    """

    def __init__(self, d_model: int, ssd_expand: float = 1.0) -> None:
        super().__init__()
        self.d_inner = int(ssd_expand * d_model)
        self.dw = ConvLayer2D(
            d_model,
            d_model,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=d_model,
            norm=None,
            act_layer=None,
        )
        self.in_proj = ConvLayer2D(
            d_model, 2 * self.d_inner, kernel_size=1, norm=None, act_layer=None
        )
        self.out_proj = ConvLayer2D(
            self.d_inner, d_model, kernel_size=1, norm=None, act_layer=None
        )
        self.act = nn.SiLU()
        self.D = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, seq_len = x.shape
        height = int(math.isqrt(seq_len))
        if height * height != seq_len:
            raise ValueError(f"Expected square token grid L=H*H, got L={seq_len}.")
        feat = self.dw(x.view(batch, -1, height, height))
        u, z = torch.split(self.in_proj(feat), [self.d_inner, self.d_inner], dim=1)
        y = self.out_proj(u * self.act(z) + u * self.D)
        return y, y.flatten(2)


class EfficientViMBlock(nn.Module):
    """EfficientViM 基础块：DWConv -> (LN + Mixer) -> DWConv -> FFN。"""

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        ssd_expand: float = 1.0,
        state_dim: int = 49,
        mixer_type: MixerType = "hsm_ssd",
    ) -> None:
        super().__init__()
        self.mixer_type = mixer_type
        self.dwconv1 = ConvLayer2D(
            dim,
            dim,
            kernel_size=3,
            padding=1,
            groups=dim,
            bn_weight_init=0.0,
            act_layer=None,
        )
        self.dwconv2 = ConvLayer2D(
            dim,
            dim,
            kernel_size=3,
            padding=1,
            groups=dim,
            bn_weight_init=0.0,
            act_layer=None,
        )
        self.ffn = FFN(in_dim=dim, hidden_dim=int(dim * mlp_ratio))

        if mixer_type == "hsm_ssd":
            self.norm: nn.Module | None = LayerNorm1D(dim)
            self.mixer: nn.Module | None = HSMSSD(
                d_model=dim, ssd_expand=ssd_expand, state_dim=state_dim
            )
        elif mixer_type == "conv_equiv":
            self.norm = LayerNorm1D(dim)
            self.mixer = EquivConvMixer(d_model=dim, ssd_expand=ssd_expand)
        elif mixer_type == "none":
            self.norm = None
            self.mixer = None
        else:
            raise ValueError(f"Unsupported mixer_type: {mixer_type}")

        # 论文原实现采用 sigmoid 门控式 LayerScale，保证残差分支稳定起步
        self.alpha = nn.Parameter(1e-4 * torch.ones(4, dim))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.sigmoid(self.alpha).view(4, -1, 1, 1)

        x = (1.0 - alpha[0]) * x + alpha[0] * self.dwconv1(x)

        if self.mixer is not None and self.norm is not None:
            x_prev = x
            mixed, hidden = self.mixer(self.norm(x.flatten(2)))
            x = (1.0 - alpha[1]) * x_prev + alpha[1] * mixed
        else:
            hidden = x.flatten(2)

        x = (1.0 - alpha[2]) * x + alpha[2] * self.dwconv2(x)
        x = (1.0 - alpha[3]) * x + alpha[3] * self.ffn(x)
        return x, hidden


class EfficientViMStage(nn.Module):
    """由多个 EfficientViMBlock 和可选下采样层构成的阶段模块。"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int | None,
        depth: int,
        mlp_ratio: float = 4.0,
        ssd_expand: float = 1.0,
        state_dim: int = 49,
        mixer_type: MixerType = "hsm_ssd",
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                EfficientViMBlock(
                    dim=in_dim,
                    mlp_ratio=mlp_ratio,
                    ssd_expand=ssd_expand,
                    state_dim=state_dim,
                    mixer_type=mixer_type,
                )
                for _ in range(depth)
            ]
        )
        self.downsample = (
            PatchMerging(in_dim=in_dim, out_dim=out_dim)
            if out_dim is not None
            else None
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = x.flatten(2)
        for blk in self.blocks:
            x, hidden = blk(x)
        stage_out = x
        if self.downsample is not None:
            x = self.downsample(x)
        return x, stage_out, hidden


class EfficientViM(nn.Module):
    """课程规模可配置 EfficientViM 分类网络。

    Args:
        in_dim: 输入图像通道数，RGB 为 3。
        num_classes: 分类类别数，CIFAR-100 为 100。
        embed_dim: 三个 Stage 的通道数元组。
        depths: 三个 Stage 的 Block 重复次数元组。
        state_dim: 三个 Stage 的隐藏状态数 N。
        mlp_ratio: FFN 扩展倍率。
        ssd_expand: HSM-SSD 内部扩展倍率。
        stem_type: 'cifar'（2x 下采样，适用于 32x32）或 'imagenet'（16x 下采样）。
        mixer_type: 混合器类型，可选 'hsm_ssd'、'conv_equiv'（等容量卷积）或 'none'。
        use_msf: 是否启用多阶段隐藏状态融合（MSF）。
    """

    def __init__(
        self,
        in_dim: int = 3,
        num_classes: int = 100,
        embed_dim: tuple[int, int, int] = (128, 192, 320),
        depths: tuple[int, int, int] = (2, 2, 2),
        state_dim: tuple[int, int, int] = (49, 25, 9),
        mlp_ratio: float = 4.0,
        ssd_expand: float = 1.0,
        stem_type: StemType = "cifar",
        mixer_type: MixerType = "hsm_ssd",
        use_msf: bool = True,
    ) -> None:
        super().__init__()
        if not (len(embed_dim) == len(depths) == len(state_dim) == 3):
            raise ValueError("embed_dim, depths, and state_dim must all have length 3.")

        self.num_classes = num_classes
        self.use_msf = use_msf
        self.stem_type = stem_type
        self.mixer_type = mixer_type

        if stem_type == "cifar":
            self.patch_embed: nn.Module = CifarStem(in_dim=in_dim, dim=embed_dim[0])
        elif stem_type == "imagenet":
            self.patch_embed = ImageNetStem(in_dim=in_dim, dim=embed_dim[0])
        else:
            raise ValueError(f"Unsupported stem_type: {stem_type}")

        self.stages = nn.ModuleList(
            [
                EfficientViMStage(
                    in_dim=embed_dim[i],
                    out_dim=embed_dim[i + 1] if i < 2 else None,
                    depth=depths[i],
                    mlp_ratio=mlp_ratio,
                    ssd_expand=ssd_expand,
                    state_dim=state_dim[i],
                    mixer_type=mixer_type,
                )
                for i in range(3)
            ]
        )

        self.final_norm = LayerNorm2D(embed_dim[-1])
        self.final_head = nn.Linear(embed_dim[-1], num_classes)

        if self.use_msf:
            self.msf_weights = nn.Parameter(torch.ones(4))
            self.msf_norms = nn.ModuleList([LayerNorm1D(dim) for dim in embed_dim])
            self.msf_heads = nn.ModuleList(
                [nn.Linear(dim, num_classes) for dim in embed_dim]
            )
        else:
            self.msf_weights = None
            self.msf_norms = None
            self.msf_heads = None

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
        elif isinstance(
            module, (LayerNorm1D, LayerNorm2D, nn.BatchNorm1d, nn.BatchNorm2d)
        ):
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
            if module.weight is not None:
                nn.init.constant_(module.weight, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向推理，返回形状为 (B, num_classes) 的 logits。"""
        x = self.patch_embed(x)

        if self.use_msf and self.msf_weights is not None:
            assert self.msf_norms is not None and self.msf_heads is not None
            weights = self.msf_weights.softmax(dim=-1)
            logits = torch.zeros(
                (x.shape[0], self.num_classes), device=x.device, dtype=x.dtype
            )
            for idx, stage in enumerate(self.stages):
                x, _, hidden = stage(x)
                pooled_h = F.adaptive_avg_pool1d(
                    self.msf_norms[idx](hidden), 1
                ).flatten(1)
                logits = logits + weights[idx] * self.msf_heads[idx](pooled_h)
            pooled_x = F.adaptive_avg_pool2d(self.final_norm(x), 1).flatten(1)
            return logits + weights[3] * self.final_head(pooled_x)

        for stage in self.stages:
            x, _, _ = stage(x)
        pooled_x = F.adaptive_avg_pool2d(self.final_norm(x), 1).flatten(1)
        return self.final_head(pooled_x)

    @torch.no_grad()
    def inspect_stage_shapes(self, x: torch.Tensor) -> dict[str, tuple[int, ...]]:
        """返回输入经 Stem 和各 Stage 后的张量尺寸，用于结构审计与调试。"""
        shapes: dict[str, tuple[int, ...]] = {"input": tuple(x.shape)}
        feat = self.patch_embed(x)
        shapes["stem"] = tuple(feat.shape)
        for idx, stage in enumerate(self.stages, start=1):
            feat, stage_out, hidden = stage(feat)
            shapes[f"stage{idx}_out"] = tuple(stage_out.shape)
            shapes[f"stage{idx}_hidden"] = tuple(hidden.shape)
        shapes["final_feat"] = tuple(feat.shape)
        return shapes
