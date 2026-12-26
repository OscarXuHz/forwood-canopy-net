"""Original lightweight 1D PyTorch whorl detection network (CPU & V100 compatible).

Architecture (`WhorlRingNet1D`):
- Input: (B, 22, L) density-invariant features along 1 cm stem height bins + (B, 1, L) mask.
- Stem projection: Conv1d(22 -> C, k=5) + GroupNorm + SiLU.
- 5 Masked Dilated Residual Blocks (dilations 1, 2, 4, 8, 16; receptive field ~1.91 m)
  with masked Squeeze-and-Excitation channel attention (adapts channel gains per tree
  across TLS vs UAV without BatchNorm batch-size/padding drift).
- Fine + Deep skip fusion (Block 1 sharp +/-5 cm localization + Block 5 crown-base &
  inter-whorl context) -> 1D whorl heatmap logits.

Default (`channels=48`): ~118k parameters (~0.47 MB FP32).
CPU-tiny (`channels=32`): ~54k parameters (~0.22 MB FP32).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapter import BIN_SIZE_M, NUM_FEATURES


def _safe_group_count(channels: int, target_groups: int = 8) -> int:
    g = math.gcd(channels, target_groups)
    return g if g > 0 else 1


class MaskedGroupNorm1D(nn.Module):
    """GroupNorm computed strictly over valid (unpadded) bins so outputs are batch-padding invariant."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_groups = int(num_groups)
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1))

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        b, c, length = x.shape
        g = self.num_groups
        c_per_g = c // g
        xg = x.view(b, g, c_per_g, length)
        mg = valid_mask.view(b, 1, 1, length)
        denom = (mg.sum(dim=3, keepdim=True) * float(c_per_g)).clamp(min=1.0)
        mean = (xg * mg).sum(dim=(2, 3), keepdim=True) / denom
        diff = (xg - mean) * mg
        var = (diff * diff).sum(dim=(2, 3), keepdim=True) / denom
        xn = diff / torch.sqrt(var + self.eps)
        out = xn.view(b, c, length) * self.weight + self.bias
        return out * valid_mask


class MaskedSE1D(nn.Module):
    """Squeeze-and-Excitation using masked global average pooling over valid tree bins."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc1 = nn.Conv1d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv1d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        denom = valid_mask.sum(dim=2, keepdim=True).clamp(min=1.0)
        pooled = (x * valid_mask).sum(dim=2, keepdim=True) / denom
        gate = torch.sigmoid(self.fc2(F.silu(self.fc1(pooled))))
        return x * gate


class MaskedDilatedResBlock(nn.Module):
    """Length-preserving dilated 1D residual block with GroupNorm, Masked SE, and zero-masking."""

    def __init__(self, channels: int, dilation: int, dropout: float = 0.1) -> None:
        super().__init__()
        groups = _safe_group_count(channels, 8)
        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=5,
            padding=2 * dilation,
            dilation=dilation,
            bias=False,
        )
        self.gn1 = MaskedGroupNorm1D(groups, channels)
        self.drop = nn.Dropout(p=dropout)
        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.gn2 = MaskedGroupNorm1D(groups, channels)
        self.se = MaskedSE1D(channels)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x), valid_mask))
        h = self.drop(h)
        h = self.gn2(self.conv2(h), valid_mask)
        h = self.se(h, valid_mask)
        out = F.silu(x + h)
        return out * valid_mask


@dataclass(frozen=True)
class WhorlNetConfig:
    """Architecture hyperparameters for `WhorlRingNet1D`."""

    in_channels: int = NUM_FEATURES
    channels: int = 48
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16)
    dropout: float = 0.12

    @classmethod
    def cpu_tiny(cls) -> "WhorlNetConfig":
        """Compact preset (~54k params) for rapid CPU-only smoke experiments."""
        return cls(in_channels=NUM_FEATURES, channels=32, dilations=(1, 2, 4, 8, 16), dropout=0.10)

    @classmethod
    def standard(cls) -> "WhorlNetConfig":
        """Default preset (~118k params) for V100 / multi-core CPU cross-validation."""
        return cls(in_channels=NUM_FEATURES, channels=48, dilations=(1, 2, 4, 8, 16), dropout=0.12)


class WhorlRingNet1D(nn.Module):
    """Lightweight multi-scale 1D CNN for whorl detection from multi-ring stem profiles."""

    def __init__(self, cfg: Optional[WhorlNetConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else WhorlNetConfig.standard()
        c = self.cfg.channels
        groups = _safe_group_count(c, 8)

        self.stem_conv = nn.Conv1d(self.cfg.in_channels, c, kernel_size=5, padding=2, bias=False)
        self.stem_gn = MaskedGroupNorm1D(groups, c)
        self.blocks = nn.ModuleList(
            [
                MaskedDilatedResBlock(c, dilation=d, dropout=self.cfg.dropout)
                for d in self.cfg.dilations
            ]
        )
        self.head_conv1 = nn.Conv1d(c * 2, c, kernel_size=3, padding=1, bias=False)
        self.head_gn1 = MaskedGroupNorm1D(groups, c)
        self.head_drop = nn.Dropout(p=self.cfg.dropout)
        self.head_out = nn.Conv1d(c, 1, kernel_size=1, bias=True)
        # Initialize output bias to reflect ~5% prior whorl bin density (stable early training).
        nn.init.constant_(self.head_out.bias, -2.8)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass returning raw heatmap logits of shape (B, 1, L)."""
        if valid_mask is None:
            valid_mask = torch.ones(
                (x.shape[0], 1, x.shape[2]), dtype=x.dtype, device=x.device
            )
        else:
            valid_mask = valid_mask.to(dtype=x.dtype, device=x.device)

        x_masked = x * valid_mask
        h = F.silu(self.stem_gn(self.stem_conv(x_masked), valid_mask)) * valid_mask
        fine_feat: Optional[torch.Tensor] = None
        for idx, block in enumerate(self.blocks):
            h = block(h, valid_mask)
            if idx == 0:
                fine_feat = h

        if fine_feat is None:
            fine_feat = h
        fused = torch.cat([fine_feat, h], dim=1)
        h_head = F.silu(self.head_gn1(self.head_conv1(fused), valid_mask))
        h_head = self.head_drop(h_head) * valid_mask
        logits = self.head_out(h_head)
        return logits


class WhorlFocalDiceLoss(nn.Module):
    """Rule-aligned masked Focal-BCE + Soft-Dice loss (FP32 & V100 FP16 AMP safe)."""

    def __init__(
        self,
        *,
        gamma: float = 2.0,
        pos_weight: float = 4.0,
        dice_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.pos_weight = float(pos_weight)
        self.dice_weight = float(dice_weight)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        loss_mask: torch.Tensor,
        spatial_weight: torch.Tensor,
        tree_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Compute loss in FP32 even under V100 FP16 autocast for numerical stability.
        logits_f = logits.float()
        targets_f = targets.float()
        mask_f = loss_mask.float()
        sw_f = spatial_weight.float()

        if tree_weights is not None:
            tw = tree_weights.float().view(-1, 1, 1)
        else:
            tw = torch.ones((logits_f.shape[0], 1, 1), dtype=torch.float32, device=logits_f.device)

        bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
        probs = torch.sigmoid(logits_f)
        pt_err = torch.abs(probs - targets_f).clamp(min=1e-6)
        focal = pt_err.pow(self.gamma)
        pos_map = 1.0 + (self.pos_weight - 1.0) * targets_f

        eff_w = sw_f * tw
        focal_loss = (bce * focal * pos_map * eff_w).sum() / eff_w.sum().clamp(min=1.0)

        # Masked per-tree Soft-Dice weighted by source-balancing tree weights.
        mp = probs * mask_f
        my = targets_f * mask_f
        inter = (mp * my).sum(dim=(1, 2))
        union = mp.sum(dim=(1, 2)) + my.sum(dim=(1, 2))
        per_tree_dice = 1.0 - (2.0 * inter + 1.0) / (union + 1.0)
        tw_flat = tw.view(-1)
        dice_loss = (per_tree_dice * tw_flat).sum() / tw_flat.sum().clamp(min=1.0)

        return focal_loss + self.dice_weight * dice_loss


def _smooth_prob_1d(probs: np.ndarray, sigma_bins: float) -> np.ndarray:
    if sigma_bins <= 0.0 or probs.size < 3:
        return probs.astype(np.float64, copy=False)
    radius = max(1, int(math.ceil(3.0 * sigma_bins)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_bins) ** 2)
    kernel /= np.sum(kernel)
    padded = np.pad(probs.astype(np.float64), (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def decode_whorl_peaks(
    probs_1d: np.ndarray,
    *,
    prob_threshold: float,
    min_distance_m: float = 0.16,
    min_z_m: float = 0.40,
    smooth_sigma_bins: float = 1.5,
    bin_size_m: float = BIN_SIZE_M,
    fallback_top1_if_empty: bool = False,
) -> tuple[list[float], bool]:
    """Decode 1D predicted whorl probabilities into sub-bin refined whorl heights (meters).

    Returns:
        (whorl_heights_m_sorted, used_fallback_top1)
    """
    p = np.asarray(probs_1d, dtype=np.float64).reshape(-1)
    n = p.size
    if n < 3:
        return [], False

    ps = _smooth_prob_1d(p, sigma_bins=smooth_sigma_bins)
    candidates: list[tuple[float, float]] = []  # (score, z_m)

    for k in range(1, n - 1):
        yk = float(ps[k])
        if yk < prob_threshold:
            continue
        if not (yk >= float(ps[k - 1]) and yk > float(ps[k + 1])):
            continue

        # Parabolic sub-bin peak refinement (< 0.5 cm precision on 1 cm grid).
        ym = float(ps[k - 1])
        yp = float(ps[k + 1])
        denom = ym - 2.0 * yk + yp
        if denom < -1e-12:
            delta = max(-0.5, min(0.5, 0.5 * (ym - yp) / denom))
        else:
            delta = 0.0
        z_peak = (k + 0.5 + delta) * bin_size_m
        if z_peak < min_z_m:
            continue
        candidates.append((yk, z_peak))

    if not candidates:
        if fallback_top1_if_empty:
            min_idx = min(n - 1, max(0, int(math.floor(min_z_m / bin_size_m))))
            best_k = min_idx + int(np.argmax(ps[min_idx:]))
            return [float((best_k + 0.5) * bin_size_m)], True
        return [], False

    # Greedy NMS by descending peak probability.
    candidates.sort(key=lambda item: item[0], reverse=True)
    accepted: list[float] = []
    for _, z_cand in candidates:
        if all(abs(z_cand - z_acc) >= min_distance_m for z_acc in accepted):
            accepted.append(z_cand)

    accepted.sort()
    return accepted, False
