"""Training-only physics-motivated augmentations for TLS <-> UAV density transfer.

Applied strictly inside training folds (never on validation, held-out, or test trees).
Simulates Norway UAV sparsity, height-dependent occlusion, radial tracking jitter, and
small vertical bin shifts directly on the (5, L) multi-ring count histogram.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .adapter import BIN_SIZE_M, NUM_RINGS


@dataclass(frozen=True)
class CountAugmentConfig:
    """Hyperparameters controlling training-only multi-ring count augmentation."""

    enabled: bool = True
    thin_prob: float = 0.75
    min_keep_rate: float = 0.025  # Up to 40x thinning (dense TLS -> sparse UAV regime)
    max_keep_rate: float = 1.0
    height_ramp_prob: float = 0.50
    ramp_min_factor: float = 0.15
    ring_spill_prob: float = 0.45
    max_spill_frac: float = 0.15
    shift_prob: float = 0.35
    max_shift_bins: int = 2


def augment_ring_counts(
    counts: np.ndarray,
    gt_whorls_m: Sequence[float],
    quality: float,
    rng: np.random.Generator,
    *,
    cfg: CountAugmentConfig = CountAugmentConfig(),
    bin_size_m: float = BIN_SIZE_M,
) -> tuple[np.ndarray, list[float], float]:
    """Augment a training tree's (5, L) ring counts, GT whorl heights, and quality."""
    c = np.maximum(np.asarray(counts, dtype=np.float32).copy(), 0.0)
    gt = [float(z) for z in gt_whorls_m]
    q = float(np.clip(quality, 0.0, 1.0))

    if not cfg.enabled:
        return c, gt, q

    n_bins = c.shape[1]

    # 1. Binomial point-cloud thinning + optional height-dependent occlusion/sparsity ramp.
    if rng.random() < cfg.thin_prob:
        log_lo = float(np.log10(max(cfg.min_keep_rate, 1e-4)))
        log_hi = float(np.log10(min(cfg.max_keep_rate, 1.0)))
        p_global = float(10.0 ** rng.uniform(log_lo, log_hi))

        p_profile = np.full(n_bins, p_global, dtype=np.float64)
        if rng.random() < cfg.height_ramp_prob and n_bins > 1:
            ramp = np.linspace(cfg.ramp_min_factor, 1.0, n_bins, dtype=np.float64)
            if rng.random() < 0.5:
                # TLS-like top occlusion; otherwise UAV-like bottom sparsity.
                ramp = ramp[::-1]
            p_profile = np.clip(p_profile * ramp, 0.0, 1.0)

        int_counts = np.rint(c).astype(np.int64)
        int_counts = np.maximum(int_counts, 0)
        p_mat = np.broadcast_to(p_profile[None, :], int_counts.shape)
        c = rng.binomial(int_counts, p_mat).astype(np.float32)

        # Lower point density degrades circle-tracker quality similarly to UAV scans.
        q = float(np.clip(q * (p_global ** 0.35), 0.0, 1.0))

    # 2. Adjacent-ring radial spill (simulates UAV radial jitter / slight stem radius error).
    if rng.random() < cfg.ring_spill_prob and c.shape[0] == NUM_RINGS:
        spill_frac = float(rng.uniform(0.03, cfg.max_spill_frac))
        out = c.copy()
        for r in range(NUM_RINGS - 1):
            # Bidirectional conservative spill between ring r and ring r + 1.
            out_to_next = c[r] * spill_frac * float(rng.uniform(0.5, 1.0))
            in_from_next = c[r + 1] * spill_frac * float(rng.uniform(0.3, 0.8))
            out[r] = np.maximum(0.0, out[r] - out_to_next + in_from_next)
            out[r + 1] = np.maximum(0.0, out[r + 1] + out_to_next - in_from_next)
        c = out

    # 3. Small integer vertical shift applied identically to counts and GT whorls.
    if rng.random() < cfg.shift_prob and cfg.max_shift_bins > 0 and n_bins > 2 * cfg.max_shift_bins:
        shift = int(rng.integers(-cfg.max_shift_bins, cfg.max_shift_bins + 1))
        if shift != 0:
            shifted = np.zeros_like(c)
            if shift > 0:
                shifted[:, shift:] = c[:, :-shift]
            else:
                shifted[:, :shift] = c[:, -shift:]
            dz = shift * bin_size_m
            max_z = n_bins * bin_size_m
            shifted_gt = [z + dz for z in gt if 0.0 < (z + dz) < max_z]
            if shifted_gt or not gt:
                c = shifted
                gt = shifted_gt

    return np.ascontiguousarray(c, dtype=np.float32), gt, q
