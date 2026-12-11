# -*- coding: utf-8 -*-
"""Stage 1: Shared-Projection Static Context Block (SCB) and Stage-P5 attention baselines.

SCB replaces stage-P5 self-attention (C2PSA/PSABlock) with a 9-operator pure additive
convolutional block (zero multiplicative gating, zero pooling reductions, zero layout
transposes) aligned to 8-channel NPU vector lanes.

Also provides the controlled attention replacement baselines (SE, ECA, CBAM, CoordAtt)
evaluated in Section V-B of the EdgeAero-YOLO paper.
"""

import math
import torch
import torch.nn as nn


def _conv_bn_silu(c_in: int, c_out: int, k: int = 1, act: bool = True) -> nn.Module:
    """Use Ultralytics Conv when available so checkpoints stay 100% compatible; fallback to pure PyTorch."""
    try:
        from ultralytics.nn.modules import Conv

        return Conv(c_in, c_out, k, act=act)
    except ImportError:
        layers = [
            nn.Conv2d(c_in, c_out, kernel_size=k, stride=1, padding=k // 2, bias=False),
            nn.BatchNorm2d(c_out),
        ]
        if act:
            layers.append(nn.SiLU(inplace=True))
        return nn.Sequential(*layers)


class SharedContextBlock(nn.Module):
    """Stage 1 (SCB): Pure-convolutional additive replacement for stage-P5 PSABlock.

    Given branch feature map X in R^{C x H x W}:
        U   = SiLU(BN(Conv1x1(X)))                      in R^{h x H x W}, h = ratio * C
        F_s = SiLU(BN(Conv3x3(U)))                      (local spatial context)
        F_c = BN(Conv1x1(SiLU(BN(Conv1x1(U)))))         (channel interaction)
        Y   = X + BN(Conv1x1(F_s + F_c))                (additive fusion + identity residual)
    """

    def __init__(self, c: int, ratio: float = 0.5):
        super().__init__()
        h = int(c * ratio)
        if h <= 0 or h % 8 != 0:
            raise ValueError(f"Hidden width h={h} (from c={c}, ratio={ratio}) must be positive and divisible by 8.")
        self.hidden_channels = h
        self.reduce = _conv_bn_silu(c, h, 1, act=True)
        self.spatial = _conv_bn_silu(h, h, 3, act=True)
        self.channel = nn.Sequential(
            _conv_bn_silu(h, h, 1, act=True),
            _conv_bn_silu(h, h, 1, act=False),
        )
        self.expand = _conv_bn_silu(h, c, 1, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.reduce(x)
        return x + self.expand(self.spatial(u) + self.channel(u))


class SEAttention(nn.Module):
    """Squeeze-and-Excitation (Hu et al., CVPR 2018)."""

    def __init__(self, c: int, reduction: int = 16):
        super().__init__()
        mid = max(c // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(c, mid, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, c, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class ECAAttention(nn.Module):
    """Efficient Channel Attention (Wang et al., CVPR 2020) in 4D NCHW-compatible form."""

    def __init__(self, c: int, gamma: int = 2, b: int = 1):
        super().__init__()
        t = int(abs((math.log2(c) + b) / gamma))
        k = t if t % 2 else t + 1
        self.k = max(k, 3)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(1, 1, kernel_size=(1, self.k), padding=(0, self.k // 2), bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        y = self.pool(x).view(b, 1, 1, c)
        y = self.sigmoid(self.conv(y)).view(b, c, 1, 1)
        return x * y


class CBAMAttention(nn.Module):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018)."""

    def __init__(self, c: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        mid = max(c // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(c, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, c, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()
        self.spatial = nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=spatial_kernel // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ca = self.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))
        x = x * ca
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa = self.sigmoid(self.spatial(torch.cat([avg_out, max_out], dim=1)))
        return x * sa


class CoordAttention(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021)."""

    def __init__(self, c: int, reduction: int = 16):
        super().__init__()
        mid = max(8, c // reduction)
        self.conv1 = nn.Conv2d(c, mid, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.SiLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, c, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mid, c, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)
        a_h = self.conv_h(y_h).sigmoid()
        a_w = self.conv_w(y_w).sigmoid()
        return x * a_h * a_w


class AttnFFNBlock(nn.Module):
    """Preserves YOLO11 PSABlock outer residual + FFN while swapping only the attention operator."""

    def __init__(self, attn_module: nn.Module, ffn_module: nn.Module):
        super().__init__()
        self.attn = attn_module
        self.ffn = ffn_module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x)
        x = x + self.ffn(x)
        return x
