"""FOR-wood v2 +/-5 cm whorl evaluation, train-only comb fitting, and `peaks(counts)` comparator.

Self-contained (no external path assumptions) while matching the official FOR-wood v2
scoring rules and `forwood_v2_eval` mathematically:
- Exact 1D maximum-cardinality 1-to-1 matching within +/-5 cm (+/-0.05 m + 1e-9 eps).
- Top cutoff: predictions strictly > max(gt_Z) + 0.05 m ignored.
- Low false positives: predictions below min(gt_Z) kept and penalized as FP.
- Missing trees receive F1 = 0.0 and remain in their source denominator.
- Per-source mean F1 -> per-source Skill -> equal-weight mean across present sources.
- Train-only comb fitting is explicitly labeled `is_official_baseline = False` (estimated).
"""

from __future__ import annotations

import csv
import io
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from .adapter import (
    BIN_SIZE_M,
    SOURCES,
    assert_v2_only,
    infer_source,
    _gaussian_smooth_1d_rows,
)

WHORL_TOLERANCE_M: float = 0.05
FLOAT_EPS: float = 1e-9
BRANCH_FILENAME: str = "branch_references.csv"
BRANCH_COLUMNS: tuple[str, str, str] = ("TreeID", "Z", "whorl_number")


def score_tree_f1(
    gt_heights: Sequence[float],
    pred_heights: Optional[Sequence[float]],
    *,
    tolerance_m: float = WHORL_TOLERANCE_M,
    float_eps: float = FLOAT_EPS,
) -> tuple[float, int, int, int, int]:
    """Return (f1, tp, fp, fn, ignored_above_top) for a single tree."""
    n_gt = len(gt_heights)
    if pred_heights is None:
        return 0.0, 0, 0, n_gt, 0

    gt_sorted = sorted(float(z) for z in gt_heights)
    pred_sorted = sorted(float(z) for z in pred_heights)
    eff_tol = tolerance_m + float_eps

    if gt_sorted:
        upper = gt_sorted[-1] + eff_tol
        retained = [p for p in pred_sorted if p <= upper]
        ignored = len(pred_sorted) - len(retained)
    else:
        retained = pred_sorted
        ignored = 0

    i = 0
    j = 0
    tp = 0
    n_pred = len(retained)
    while i < n_gt and j < n_pred:
        diff = retained[j] - gt_sorted[i]
        if abs(diff) <= eff_tol:
            tp += 1
            i += 1
            j += 1
        elif diff < 0.0:
            j += 1
        else:
            i += 1

    fp = n_pred - tp
    fn = n_gt - tp
    if n_gt == 0 and n_pred == 0:
        return 1.0, 0, 0, 0, ignored
    denom = n_gt + n_pred
    f1 = (2.0 * tp) / denom if denom > 0 else 0.0
    return f1, tp, fp, fn, ignored


def generate_comb_for_gt(
    gt_by_tree: Mapping[str, Sequence[float]],
    comb_params_by_source: Mapping[str, tuple[float, float]],
    *,
    tolerance_m: float = WHORL_TOLERANCE_M,
    float_eps: float = FLOAT_EPS,
) -> dict[str, list[float]]:
    """Generate equal-spacing comb predictions (start_z + k * spacing) per tree."""
    out: dict[str, list[float]] = {}
    for tid, gt_z in gt_by_tree.items():
        src = infer_source(tid)
        if src not in comb_params_by_source:
            raise ValueError(f"Missing comb parameters for source {src!r}.")
        start_z, spacing = comb_params_by_source[src]
        if not gt_z:
            out[tid] = []
            continue
        limit = max(float(z) for z in gt_z) + tolerance_m
        heights: list[float] = []
        k = 0
        while True:
            z = start_z + k * spacing
            if z > limit + float_eps:
                break
            heights.append(z)
            k += 1
        out[tid] = heights
    return out


def evaluate_whorls_dict(
    gt_by_tree: Mapping[str, Sequence[float]],
    pred_by_tree: Mapping[str, Sequence[float]],
    *,
    comb_params_by_source: Optional[Mapping[str, tuple[float, float]]] = None,
    f1_comb_by_source: Optional[Mapping[str, float]] = None,
    is_official_baseline: bool = False,
    baseline_note: str = "no_baseline",
    tolerance_m: float = WHORL_TOLERANCE_M,
) -> dict[str, Any]:
    """Evaluate predictions under exact FOR-wood v2 per-source F1 -> Skill -> equal-weight rules."""
    if not gt_by_tree:
        raise ValueError("gt_by_tree must be non-empty.")

    by_source_f1: dict[str, list[float]] = {src: [] for src in SOURCES}
    missing_ids: list[str] = []
    all_f1: list[float] = []

    for tid in sorted(gt_by_tree.keys()):
        src = infer_source(tid)
        pred_z = pred_by_tree.get(tid)
        if pred_z is None:
            missing_ids.append(tid)
        f1, _, _, _, _ = score_tree_f1(gt_by_tree[tid], pred_z, tolerance_m=tolerance_m)
        by_source_f1[src].append(f1)
        all_f1.append(f1)

    present_sources = [src for src in SOURCES if by_source_f1[src]]
    mean_f1_by_source = {
        src: math.fsum(by_source_f1[src]) / len(by_source_f1[src])
        for src in present_sources
    }
    equal_weight_mean_f1 = (
        math.fsum(mean_f1_by_source[src] for src in present_sources) / len(present_sources)
    )
    tree_weighted_mean_f1 = math.fsum(all_f1) / len(all_f1)

    resolved_f1_comb: Optional[dict[str, float]] = None
    if f1_comb_by_source is not None:
        resolved_f1_comb = {src: float(f1_comb_by_source[src]) for src in present_sources}
    elif comb_params_by_source is not None:
        comb_preds = generate_comb_for_gt(
            gt_by_tree, comb_params_by_source, tolerance_m=tolerance_m
        )
        comb_eval = evaluate_whorls_dict(
            gt_by_tree, comb_preds, tolerance_m=tolerance_m
        )
        resolved_f1_comb = dict(comb_eval["mean_f1_by_source"])

    skill_by_source: Optional[dict[str, float]] = None
    overall_skill: Optional[float] = None
    if resolved_f1_comb is not None:
        skill_by_source = {}
        for src in present_sources:
            f1_c = resolved_f1_comb[src]
            if f1_c >= 1.0 - 1e-12:
                skill_by_source[src] = 0.0
            else:
                skill_by_source[src] = (mean_f1_by_source[src] - f1_c) / (1.0 - f1_c)
        overall_skill = (
            math.fsum(skill_by_source[src] for src in present_sources) / len(present_sources)
        )

    return {
        "sources_evaluated": present_sources,
        "tree_counts_by_source": {src: len(by_source_f1[src]) for src in present_sources},
        "mean_f1_by_source": mean_f1_by_source,
        "equal_weight_mean_f1": equal_weight_mean_f1,
        "tree_weighted_mean_f1": tree_weighted_mean_f1,
        "f1_comb_by_source": resolved_f1_comb,
        "skill_by_source": skill_by_source,
        "overall_skill": overall_skill,
        "is_official_baseline": bool(is_official_baseline),
        "baseline_note": baseline_note,
        "missing_tree_ids": missing_ids,
    }


@dataclass(frozen=True)
class EstimatedCombResult:
    """Train-split-fitted comb baseline (explicitly marked non-official estimate)."""

    params_by_source: dict[str, tuple[float, float]]  # source -> (start_z, spacing)
    train_f1_by_source: dict[str, float]
    is_official_baseline: bool = False
    note: str = "estimated_on_train_split_only_not_official"


def _fit_single_comb_grid(
    gt_trees: Sequence[Sequence[float]],
    *,
    spacings: Sequence[float],
    start_steps: int = 12,
    tolerance_m: float = WHORL_TOLERANCE_M,
) -> tuple[tuple[float, float], float]:
    """Deterministic grid search for best (start_z, spacing) on a list of GT whorl trees."""
    if not gt_trees:
        raise ValueError("Cannot fit comb parameters on an empty tree list.")

    best_f1 = -1.0
    best_pair = (0.5, 0.5)

    for spacing in spacings:
        sp = float(spacing)
        # Search start_z across [0.10, min(2.50, 0.10 + sp * 2)] cleanly.
        starts = np.linspace(0.10, min(2.50, max(0.10 + sp, 1.50)), start_steps)
        for start_z_val in starts:
            sz = float(start_z_val)
            f1_sum = 0.0
            for gt_z in gt_trees:
                if not gt_z:
                    continue
                limit = max(gt_z) + tolerance_m
                preds: list[float] = []
                k = 0
                while True:
                    z = sz + k * sp
                    if z > limit + FLOAT_EPS:
                        break
                    preds.append(z)
                    k += 1
                f1, _, _, _, _ = score_tree_f1(gt_z, preds, tolerance_m=tolerance_m)
                f1_sum += f1
            mean_f1 = f1_sum / len(gt_trees)
            if mean_f1 > best_f1:
                best_f1 = mean_f1
                best_pair = (sz, sp)

    return best_pair, best_f1


def fit_comb_params_on_train(
    train_gt_by_tree: Mapping[str, Sequence[float]],
    *,
    spacings: Optional[Sequence[float]] = None,
    tolerance_m: float = WHORL_TOLERANCE_M,
) -> EstimatedCombResult:
    """Fit per-source comb (start_z, spacing) STRICTLY on training trees (non-official estimate)."""
    sp_grid = (
        list(spacings)
        if spacings is not None
        else [round(0.25 + 0.05 * i, 4) for i in range(18)]  # 0.25 .. 1.10 m
    )
    by_source: dict[str, list[Sequence[float]]] = {src: [] for src in SOURCES}
    for tid, gt_z in train_gt_by_tree.items():
        by_source[infer_source(tid)].append(gt_z)

    params: dict[str, tuple[float, float]] = {}
    train_f1: dict[str, float] = {}
    for src in SOURCES:
        if by_source[src]:
            pair, f1_val = _fit_single_comb_grid(
                by_source[src], spacings=sp_grid, tolerance_m=tolerance_m
            )
            params[src] = pair
            train_f1[src] = f1_val

    return EstimatedCombResult(
        params_by_source=params,
        train_f1_by_source=train_f1,
        is_official_baseline=False,
        note="estimated_on_train_split_only_not_official",
    )


def fit_global_comb_on_train(
    train_gt_by_tree: Mapping[str, Sequence[float]],
    *,
    spacings: Optional[Sequence[float]] = None,
    tolerance_m: float = WHORL_TOLERANCE_M,
) -> tuple[tuple[float, float], float]:
    """Fit a single source-agnostic comb strictly on training sources (for blind LOSO reference)."""
    sp_grid = (
        list(spacings)
        if spacings is not None
        else [round(0.25 + 0.05 * i, 4) for i in range(18)]
    )
    all_trees = list(train_gt_by_tree.values())
    return _fit_single_comb_grid(all_trees, spacings=sp_grid, tolerance_m=tolerance_m)


def geometry_peaks_baseline(counts: np.ndarray) -> list[float]:
    """Pure-NumPy equivalent of `input/geometry/geometry.py:peaks(counts)` for apples-to-apples comparison."""
    c = np.asarray(counts, dtype=np.float32)
    if c.ndim != 2 or c.shape[0] != 5 or c.shape[1] < 3:
        return [1.3]

    weights = (0.0, 1.0, 0.7, 0.35, 0.12)
    signal = np.zeros(c.shape[1], dtype=np.float64)
    local_all = _gaussian_smooth_1d_rows(c, sigma_bins=2.1)
    bg_all = _gaussian_smooth_1d_rows(local_all, sigma_bins=19.0)

    for r_idx, w in enumerate(weights):
        if w == 0.0:
            continue
        loc = local_all[r_idx].astype(np.float64)
        bg = bg_all[r_idx].astype(np.float64)
        signal += w * np.log((loc + 0.05) / (bg + 0.05))

    # Match scipy.signal.find_peaks(signal, distance=11, height=0.05) greedy highest-first NMS.
    candidates: list[tuple[float, int]] = []
    n = signal.shape[0]
    for i in range(1, n - 1):
        val = float(signal[i])
        if val >= 0.05 and val > float(signal[i - 1]) and val >= float(signal[i + 1]):
            candidates.append((val, i))

    candidates.sort(key=lambda item: item[0], reverse=True)
    kept: list[int] = []
    for _, idx in candidates:
        if all(abs(idx - prev) >= 11 for prev in kept):
            kept.append(idx)
    kept.sort()
    peaks_m = [float((i + 0.5) * BIN_SIZE_M) for i in kept if i >= 60]
    return peaks_m if peaks_m else [1.3]


def serialize_branch_csv(branch_by_tree: Mapping[str, Sequence[float]]) -> str:
    """Serialize predictions to strict Codabench branch_references.csv (UTF-8, no BOM)."""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(BRANCH_COLUMNS)
    for tid in sorted(branch_by_tree.keys()):
        infer_source(tid)
        heights = sorted(float(z) for z in branch_by_tree[tid])
        for idx, z in enumerate(heights, start=1):
            if not math.isfinite(z):
                raise ValueError(f"Non-finite predicted whorl height for TreeID {tid!r}: {z!r}.")
            writer.writerow([tid, repr(z), str(idx)])
    return buf.getvalue()


def write_branch_submission(
    branch_by_tree: Mapping[str, Sequence[float]],
    *,
    out_csv: Optional[Union[str, Path]] = None,
    out_zip: Optional[Union[str, Path]] = None,
) -> None:
    """Write branch_references.csv and/or single-task Codabench submission ZIP."""
    csv_bytes = serialize_branch_csv(branch_by_tree).encode("utf-8")
    if out_csv is not None:
        p_csv = Path(out_csv)
        assert_v2_only(p_csv)
        p_csv.parent.mkdir(parents=True, exist_ok=True)
        p_csv.write_bytes(csv_bytes)
    if out_zip is not None:
        p_zip = Path(out_zip)
        assert_v2_only(p_zip)
        p_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(p_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(BRANCH_FILENAME, csv_bytes)
