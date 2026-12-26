"""Direct adapter from `input/geometry/geometry.py:profile(points)` to 1D network tensors.

Consumes the exact 4-tuple `(stem, counts, H, quality)` returned by `profile(points)`:
- `stem`: list of (z_m, diameter_m) pairs
- `counts`: shape (5, L) counts at 1 cm vertical bins across 5 radial rings:
      [-0.02, 0.02), [0.02, 0.07), [0.07, 0.16), [0.16, 0.35), [0.35, 0.70) m
- `H`: float tree height in meters
- `quality`: float in [0, 1] fraction of circle-tracked stem slices

Builds 22 density-invariant 1D channels along stem height designed to transfer across
dense TLS (FI/SE) and sparse noisy UAV-LS (NO), plus rule-aligned Gaussian whorl targets
whose supervision mask ignores unannotated upper crown (> max(gt_Z) + 0.08 m) while
fully supervising bare-stem lower negatives.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

BIN_SIZE_M: float = 0.01
NUM_RINGS: int = 5
RING_BOUNDS_M: tuple[tuple[float, float], ...] = (
    (-0.02, 0.02),
    (0.02, 0.07),
    (0.07, 0.16),
    (0.16, 0.35),
    (0.35, 0.70),
)
NUM_FEATURES: int = 22
SOURCES: tuple[str, str, str] = ("FI", "NO", "SE")

OFFICIAL_DATASET_VERSION: str = "v2"
OFFICIAL_ZENODO_RECORD_ID: str = "24083541"
FORBIDDEN_LEGACY_RECORD_IDS: frozenset[str] = frozenset({"23012506"})
_LEGACY_V1_NAME_RE = re.compile(r"(?i)(?:^|[^a-z0-9])v1(?:[^a-z0-9]|$)")

ProfileTuple = Tuple[Sequence[Tuple[float, float]], np.ndarray, float, float]


def infer_source(tree_id: str) -> str:
    """Infer FOR-wood source from TreeID: digits -> FI, 'plot...' -> NO, else SE."""
    if not isinstance(tree_id, str) or not tree_id or tree_id != tree_id.strip():
        raise ValueError(f"Invalid TreeID: {tree_id!r}.")
    if tree_id.isascii() and tree_id.isdigit():
        return "FI"
    if tree_id.startswith("plot"):
        return "NO"
    return "SE"


def assert_v2_only(path: Union[str, Path]) -> None:
    """Reject paths referencing forbidden legacy v1 / Zenodo 23012506 dataset files."""
    p_str = str(path)
    name = Path(p_str).name
    for legacy_id in FORBIDDEN_LEGACY_RECORD_IDS:
        if legacy_id in p_str:
            raise ValueError(
                f"Forbidden legacy dataset record '{legacy_id}' in path {p_str!r}. "
                f"Use official {OFFICIAL_DATASET_VERSION} (Zenodo {OFFICIAL_ZENODO_RECORD_ID}) only."
            )
    if _LEGACY_V1_NAME_RE.search(name):
        raise ValueError(
            f"Forbidden legacy v1 filename {name!r}. "
            f"Use official {OFFICIAL_DATASET_VERSION} (Zenodo {OFFICIAL_ZENODO_RECORD_ID}) only."
        )


@dataclass(frozen=True)
class TreeProfileSample:
    """Canonical per-tree sample wrapping the output of `geometry.profile(points)`."""

    tree_id: str
    source: str
    stem: tuple[tuple[float, float], ...]
    counts: np.ndarray  # shape (5, L), float32, >= 0
    height_m: float
    quality: float
    gt_whorls_m: Optional[tuple[float, ...]] = None

    @property
    def n_bins(self) -> int:
        return int(self.counts.shape[1])


def sample_from_profile_output(
    tree_id: str,
    profile_output: ProfileTuple,
    *,
    gt_whorls_m: Optional[Sequence[float]] = None,
) -> TreeProfileSample:
    """Wrap `(stem, counts, H, quality)` directly returned by `geometry.profile(points)`."""
    if len(profile_output) != 4:
        raise ValueError(
            f"Expected 4-tuple (stem, counts, H, quality) from profile(points), got length {len(profile_output)}."
        )
    stem_raw, counts_raw, height_raw, quality_raw = profile_output

    counts = np.asarray(counts_raw, dtype=np.float32)
    if counts.ndim != 2 or counts.shape[0] != NUM_RINGS or counts.shape[1] < 2:
        raise ValueError(
            f"counts must have shape ({NUM_RINGS}, L>=2), got {counts.shape} for TreeID {tree_id!r}."
        )
    if not np.all(np.isfinite(counts)) or float(np.min(counts)) < 0.0:
        raise ValueError(f"counts for TreeID {tree_id!r} must be finite and non-negative.")

    height_m = float(height_raw)
    if not math.isfinite(height_m) or height_m <= 0.0:
        raise ValueError(f"Invalid tree height H={height_raw!r} for TreeID {tree_id!r}.")

    quality = float(quality_raw)
    if not math.isfinite(quality):
        raise ValueError(f"Invalid tracker quality={quality_raw!r} for TreeID {tree_id!r}.")
    quality = float(np.clip(quality, 0.0, 1.0))

    stem_clean: list[tuple[float, float]] = []
    for z_val, d_val in stem_raw:
        fz, fd = float(z_val), float(d_val)
        if math.isfinite(fz) and math.isfinite(fd):
            stem_clean.append((fz, max(0.0, fd)))
    stem_clean.sort(key=lambda item: item[0])

    gt_tuple: Optional[tuple[float, ...]] = None
    if gt_whorls_m is not None:
        gt_list = sorted(float(z) for z in gt_whorls_m)
        if not all(math.isfinite(z) for z in gt_list):
            raise ValueError(f"Non-finite ground-truth whorl height for TreeID {tree_id!r}.")
        gt_tuple = tuple(gt_list)

    return TreeProfileSample(
        tree_id=tree_id,
        source=infer_source(tree_id),
        stem=tuple(stem_clean),
        counts=np.ascontiguousarray(counts, dtype=np.float32),
        height_m=height_m,
        quality=quality,
        gt_whorls_m=gt_tuple,
    )


def extract_profile_sample(
    tree_id: str,
    points: np.ndarray,
    *,
    profile_fn: Callable[[np.ndarray], ProfileTuple],
    gt_whorls_m: Optional[Sequence[float]] = None,
) -> TreeProfileSample:
    """Invoke `input/geometry/geometry.py:profile(points)` and wrap into TreeProfileSample."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or pts.shape[0] == 0:
        raise ValueError(f"points must have shape (N>0, >=3), got {pts.shape}.")
    out = profile_fn(pts[:, :3])
    return sample_from_profile_output(tree_id, out, gt_whorls_m=gt_whorls_m)


def save_profile_cache(
    cache_path: Union[str, Path],
    samples: Sequence[TreeProfileSample],
) -> None:
    """Save precomputed `profile(points)` samples to a single compressed .npz cache."""
    p = Path(cache_path)
    assert_v2_only(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "tree_ids": np.asarray([s.tree_id for s in samples], dtype=str),
        "heights": np.asarray([s.height_m for s in samples], dtype=np.float64),
        "qualities": np.asarray([s.quality for s in samples], dtype=np.float64),
    }
    for idx, s in enumerate(samples):
        payload[f"counts_{idx}"] = s.counts.astype(np.float32)
        payload[f"stem_{idx}"] = np.asarray(s.stem, dtype=np.float32).reshape(-1, 2)
        if s.gt_whorls_m is not None:
            payload[f"gt_{idx}"] = np.asarray(s.gt_whorls_m, dtype=np.float64)
    np.savez_compressed(p, **payload)


def load_profile_cache(cache_path: Union[str, Path]) -> list[TreeProfileSample]:
    """Load precomputed `profile(points)` samples from a .npz cache."""
    p = Path(cache_path)
    assert_v2_only(p)
    samples: list[TreeProfileSample] = []
    with np.load(p, allow_pickle=False) as data:
        tree_ids = [str(x) for x in data["tree_ids"].tolist()]
        heights = data["heights"].tolist()
        qualities = data["qualities"].tolist()
        for idx, tid in enumerate(tree_ids):
            counts = data[f"counts_{idx}"]
            stem_arr = data[f"stem_{idx}"]
            stem = [(float(r[0]), float(r[1])) for r in stem_arr]
            gt_key = f"gt_{idx}"
            gt = [float(z) for z in data[gt_key].tolist()] if gt_key in data.files else None
            samples.append(
                sample_from_profile_output(
                    tid,
                    (stem, counts, float(heights[idx]), float(qualities[idx])),
                    gt_whorls_m=gt,
                )
            )
    return samples


def _gaussian_smooth_1d_rows(arr: np.ndarray, sigma_bins: float) -> np.ndarray:
    """Pure-NumPy reflect-padded 1D Gaussian smoothing along axis=-1 (zero scipy dependency)."""
    radius = max(1, int(math.ceil(3.0 * sigma_bins)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / max(sigma_bins, 1e-6)) ** 2)
    kernel = (kernel / np.sum(kernel)).astype(np.float32)

    out = np.empty_like(arr, dtype=np.float32)
    n_bins = arr.shape[1]
    pad_r = min(radius, max(0, n_bins - 1))
    for r in range(arr.shape[0]):
        row = arr[r]
        if pad_r > 0:
            padded = np.pad(row, (radius, radius), mode="edge")
            out[r] = np.convolve(padded, kernel, mode="valid")
        else:
            out[r] = row
    return out


def _rolling_mean_1d_rows(arr: np.ndarray, half_win: int) -> np.ndarray:
    """Fast O(L) exact box-average background along axis=-1."""
    n_rows, n_bins = arr.shape
    out = np.empty((n_rows, n_bins), dtype=np.float32)
    idx = np.arange(n_bins, dtype=np.int64)
    lo = np.maximum(0, idx - half_win)
    hi = np.minimum(n_bins, idx + half_win + 1)
    width = (hi - lo).astype(np.float64)
    for r in range(n_rows):
        csum = np.concatenate(([0.0], np.cumsum(arr[r], dtype=np.float64)))
        out[r] = ((csum[hi] - csum[lo]) / width).astype(np.float32)
    return out


def _interpolate_stem_diameter(
    stem: Sequence[tuple[float, float]], z_centers: np.ndarray
) -> np.ndarray:
    if not stem:
        return np.zeros_like(z_centers, dtype=np.float32)
    zs = np.asarray([p[0] for p in stem], dtype=np.float64)
    ds = np.asarray([p[1] for p in stem], dtype=np.float64)
    interp = np.interp(z_centers, zs, ds, left=ds[0], right=0.0)
    return np.maximum(0.0, interp).astype(np.float32)


def build_density_invariant_features(
    counts: np.ndarray,
    *,
    stem: Sequence[tuple[float, float]],
    height_m: float,
    quality: float,
    bin_size_m: float = BIN_SIZE_M,
) -> np.ndarray:
    """Convert raw (5, L) multi-ring counts into (22, L) float32 density-invariant features.

    Channel layout (22 channels):
      [0..4]   Scale-invariant radial share across rings 0..4 (smooth sigma=2 cm)
      [5..9]   Density-adaptive bounded local contrast (smooth 2 cm vs +/-20 cm background)
      [10..14] Tree-normalized log1p ring density (preserves bare-stem vs crown envelope)
      [15]     Tree-normalized total point density across all rings
      [16]     Branchiness ratio: rings (1+2+3) / total
      [17]     Sparse-bin occupancy in +/-5 cm window across branch rings (1..3)
      [18]     Relative height z / H
      [19]     Normalized stem diameter D(z) / max(D_base, 0.05)
      [20]     Scaled absolute height min(z / 25.0, 1.5)
      [21]     Tracker confidence `quality` broadcast along height
    """
    c = np.maximum(np.asarray(counts, dtype=np.float32), 0.0)
    if c.ndim != 2 or c.shape[0] != NUM_RINGS:
        raise ValueError(f"Expected counts shape ({NUM_RINGS}, L), got {c.shape}.")
    n_bins = c.shape[1]
    z_centers = (np.arange(n_bins, dtype=np.float64) + 0.5) * bin_size_m

    # Fine local smoothing (sigma = 2.0 cm) and broad local background (+/-20 cm).
    smooth_fine = _gaussian_smooth_1d_rows(c, sigma_bins=2.0)
    bg_broad = _rolling_mean_1d_rows(smooth_fine, half_win=20)

    total_raw = np.sum(c, axis=0)  # (L,)
    total_fine = np.sum(smooth_fine, axis=0)  # (L,)

    # Robust active-tree scale factor for scale-invariant normalization across TLS & UAV.
    nonzero_tot = total_raw[total_raw > 0.0]
    if nonzero_tot.size > 0:
        q90 = float(np.percentile(nonzero_tot, 90.0))
        mean_active = float(np.mean(nonzero_tot))
    else:
        q90 = 1.0
        mean_active = 0.0
    q90 = max(q90, 0.5)
    log_denom = float(math.log1p(q90))

    # 1. Scale-invariant radial ring fractions (5 channels).
    eps_frac = np.float32(max(0.05, 0.05 * mean_active))
    ring_frac = smooth_fine / (total_fine[None, :] + eps_frac)

    # 2. Density-adaptive bounded local vertical contrast in (-1, 1) (5 channels).
    tau_adapt = np.float32(max(0.05, 0.08 * mean_active))
    local_contrast = (smooth_fine - bg_broad) / (smooth_fine + bg_broad + tau_adapt)

    # 3. Tree-normalized log1p ring density (5 channels).
    log_rings = np.log1p(smooth_fine) / np.float32(log_denom)

    # 4. Local density, branchiness, and sparse-bin occupancy (3 channels).
    log_total = (np.log1p(total_fine) / np.float32(log_denom))[None, :]
    branch_sum = np.sum(smooth_fine[1:4], axis=0)
    branchiness = (branch_sum / (total_fine + eps_frac))[None, :]
    branch_present = (np.sum(c[1:4], axis=0) > 0.0).astype(np.float32)[None, :]
    sparse_occ = _rolling_mean_1d_rows(branch_present, half_win=5)

    # 5. Geometric & tracker confidence context (4 channels).
    h_safe = max(float(height_m), 1.0)
    rel_z = np.clip(z_centers / h_safe, 0.0, 1.5).astype(np.float32)[None, :]

    diam = _interpolate_stem_diameter(stem, z_centers)
    d_base = float(np.max(diam)) if diam.size > 0 else 0.0
    norm_diam = np.clip(diam / max(d_base, 0.05), 0.0, 1.5).astype(np.float32)[None, :]

    abs_z = np.clip(z_centers / 25.0, 0.0, 1.5).astype(np.float32)[None, :]
    qual_ch = np.full((1, n_bins), float(np.clip(quality, 0.0, 1.0)), dtype=np.float32)

    feats = np.concatenate(
        [
            ring_frac,
            local_contrast,
            log_rings,
            log_total,
            branchiness,
            sparse_occ,
            rel_z,
            norm_diam,
            abs_z,
            qual_ch,
        ],
        axis=0,
    )
    return np.ascontiguousarray(feats, dtype=np.float32)


def build_whorl_targets(
    n_bins: int,
    gt_whorls_m: Sequence[float],
    *,
    bin_size_m: float = BIN_SIZE_M,
    target_sigma_m: float = 0.025,
    top_ignore_margin_m: float = 0.08,
    low_stem_neg_weight: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build rule-aligned Gaussian peak targets, top-cutoff loss mask, and spatial weights.

    Rules encoded directly into supervision:
    - Peaks centered tightly (sigma = 2.5 cm) inside the +/-5 cm 1-to-1 matching window.
    - Bins strictly above `max(gt_whorls) + top_ignore_margin_m` receive `loss_mask = 0`
      because unannotated upper-crown whorls are ignored by official evaluation.
    - Bins below `min(gt_whorls) - 0.10 m` receive full negative supervision with modest
      `low_stem_neg_weight` because low false positives are penalized.

    Returns:
        (targets, loss_mask, spatial_weight) each of shape (1, n_bins) float32.
    """
    z_centers = (np.arange(n_bins, dtype=np.float64) + 0.5) * bin_size_m
    targets = np.zeros(n_bins, dtype=np.float64)
    loss_mask = np.ones(n_bins, dtype=np.float64)
    spatial_weight = np.ones(n_bins, dtype=np.float64)

    gt = sorted(float(g) for g in gt_whorls_m)
    if gt:
        inv_2s2 = 1.0 / (2.0 * target_sigma_m * target_sigma_m)
        for g in gt:
            diff = z_centers - g
            gauss = np.exp(-(diff * diff) * inv_2s2)
            targets = np.maximum(targets, gauss)

        max_gt = gt[-1]
        min_gt = gt[0]
        # Mask out unannotated upper crown (> max_gt + 8 cm; official ignore starts at +5 cm).
        loss_mask[z_centers > max_gt + top_ignore_margin_m] = 0.0
        # Emphasize bare lower stem below lowest true whorl to curb low FPs.
        low_zone = z_centers < (min_gt - 0.10)
        spatial_weight[low_zone] = float(low_stem_neg_weight)

    spatial_weight = spatial_weight * loss_mask
    return (
        targets.astype(np.float32)[None, :],
        loss_mask.astype(np.float32)[None, :],
        spatial_weight.astype(np.float32)[None, :],
    )
