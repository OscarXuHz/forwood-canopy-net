"""Command-line interface for `whorl_net` (CPU smoke, stratified CV, blind LOSO, predict)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from .adapter import TreeProfileSample, load_profile_cache
from .model import WhorlNetConfig
from .splits import DEFAULT_SEED
from .train_eval import (
    TrainConfig,
    predict_ensemble_and_export,
    run_blind_loso,
    run_stratified_cv,
)


def _emit_json(payload: dict[str, Any], out_path: Optional[str]) -> None:
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


def _load_official_f1_comb(path: Optional[str]) -> Optional[dict[str, float]]:
    if path is None:
        return None
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(k): float(v) for k, v in raw.items()}


def _build_builtin_cpu_smoke_samples(seed: int) -> list[TreeProfileSample]:
    """Build a small self-contained 18-tree synthetic 3-source dataset for CPU smoke testing."""
    import numpy as np
    from .adapter import sample_from_profile_output

    rng = np.random.default_rng(seed)
    samples: list[TreeProfileSample] = []

    specs = [
        ("FI", [f"{100 + i}" for i in range(6)]),
        ("NO", [f"plot_{i + 1:02d}_t1" for i in range(6)]),
        ("SE", [f"SE_{i + 1:02d}" for i in range(6)]),
    ]
    for src, tids in specs:
        for tid in tids:
            height_m = float(rng.uniform(11.0, 16.0))
            n_bins = int(round(height_m * 100.0)) + 2
            z = (np.arange(n_bins, dtype=np.float64) + 0.5) * 0.01
            counts = np.zeros((5, n_bins), dtype=np.float64)

            if src == "NO":
                # Sparse noisy UAV profile: very thin lower stem, radial spill into ring 1.
                stem_rate = np.linspace(0.15, 0.9, n_bins)
                whorl_scale = float(rng.uniform(0.7, 1.4))
                quality = float(rng.uniform(0.18, 0.45))
                ring_weights = (0.35, 0.8, 1.2, 1.0, 0.7)
                whorl_sigma = 0.030
            elif src == "SE":
                # TLS with top occlusion above 80% height.
                stem_rate = np.where(z <= 0.80 * height_m, 14.0, 1.8)
                whorl_scale = float(rng.uniform(10.0, 18.0))
                quality = float(rng.uniform(0.65, 0.90))
                ring_weights = (0.15, 1.4, 1.1, 0.7, 0.4)
                whorl_sigma = 0.020
            else:
                # Dense FI TLS.
                stem_rate = np.where(z <= 0.85 * height_m, 22.0, 3.0)
                whorl_scale = float(rng.uniform(14.0, 26.0))
                quality = float(rng.uniform(0.75, 0.95))
                ring_weights = (0.12, 1.6, 1.2, 0.7, 0.35)
                whorl_sigma = 0.018

            # Bark counts in ring 0 (+ slight radial spill into ring 1 on UAV).
            counts[0] = rng.poisson(stem_rate)
            if src == "NO":
                counts[1] += rng.poisson(0.20 * stem_rate)
            else:
                counts[1] += rng.poisson(0.03 * stem_rate)

            # Ground / low understory clutter in outer rings below 0.9 m (low-FP trap).
            low_mask = z < 0.9
            counts[4, low_mask] += rng.poisson(0.8 if src == "NO" else 3.5, size=int(np.sum(low_mask)))
            counts[3, low_mask] += rng.poisson(0.15 if src == "NO" else 0.5, size=int(np.sum(low_mask)))

            # True whorls starting above bare lower stem.
            crown_start = float(rng.uniform(2.4, 3.5))
            gt_whorls: list[float] = []
            cur = crown_start
            while cur <= height_m * 0.82:
                gt_whorls.append(round(cur, 3))
                cur += float(rng.uniform(0.65, 1.05))

            for gw in gt_whorls:
                for r_idx, rw in enumerate(ring_weights):
                    droop = 0.0 if r_idx <= 2 else (0.015 * (r_idx - 2))
                    prof = np.exp(-0.5 * ((z - (gw - droop)) / whorl_sigma) ** 2)
                    counts[r_idx] += rng.poisson(np.maximum(0.0, whorl_scale * rw * prof))

            # Unannotated upper whorl above max(gt_whorls) + 0.35 m (tests top-cutoff rule).
            top_extra = gt_whorls[-1] + 0.75
            if top_extra < height_m - 0.5:
                for r_idx, rw in enumerate(ring_weights):
                    prof = np.exp(-0.5 * ((z - top_extra) / whorl_sigma) ** 2)
                    counts[r_idx] += rng.poisson(np.maximum(0.0, 0.7 * whorl_scale * rw * prof))

            base_d = float(rng.uniform(0.20, 0.32))
            stem = [(float(h), max(0.0, base_d * (1.0 - h / height_m))) for h in [0.6, 1.3] + list(range(2, int(height_m) + 1))]
            samples.append(
                sample_from_profile_output(
                    tid,
                    (stem, counts, height_m, quality),
                    gt_whorls_m=gt_whorls,
                )
            )
    return samples


def _cmd_cpu_smoke(args: argparse.Namespace) -> int:
    if args.profile_cache is not None:
        samples = load_profile_cache(args.profile_cache)
        if args.max_trees is not None and args.max_trees < len(samples):
            # Deterministic stratified subsample across FI/NO/SE for quick CPU experiment.
            by_src: dict[str, list[TreeProfileSample]] = {"FI": [], "NO": [], "SE": []}
            for s in sorted(samples, key=lambda item: item.tree_id):
                by_src[s.source].append(s)
            picked: list[TreeProfileSample] = []
            per_src = max(2, args.max_trees // max(1, sum(1 for v in by_src.values() if v)))
            for src in ("FI", "NO", "SE"):
                picked.extend(by_src[src][:per_src])
            samples = picked[: args.max_trees]
        data_origin = f"profile_cache:{args.profile_cache}"
    else:
        samples = _build_builtin_cpu_smoke_samples(seed=args.seed)
        data_origin = "builtin_synthetic_3source_seed2026"

    cfg = TrainConfig.cpu_smoke(seed=args.seed)
    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        patience=cfg.patience,
        inner_val_fraction=cfg.inner_val_fraction,
        device="cpu",
        use_amp=False,
        seed=args.seed,
        net_cfg=cfg.net_cfg,
        augment_cfg=cfg.augment_cfg,
        threshold_grid=cfg.threshold_grid,
        min_distance_grid_m=cfg.min_distance_grid_m,
    )

    cv_rep = run_stratified_cv(
        samples,
        n_splits=args.n_splits,
        cfg=cfg,
        save_dir=args.save_dir,
    )
    loso_rep = run_blind_loso(
        samples,
        cfg=cfg,
        holdout_sources=["NO"],
    )
    payload = {
        "mode": "cpu_only_small_experiment",
        "data_origin": data_origin,
        "seed": args.seed,
        "stratified_cv": cv_rep,
        "blind_loso_NO": loso_rep,
    }
    _emit_json(payload, args.output_json)
    return 0


def _cmd_train_cv(args: argparse.Namespace) -> int:
    samples = load_profile_cache(args.profile_cache)
    net_cfg = WhorlNetConfig.cpu_tiny() if args.model_size == "tiny" else WhorlNetConfig.standard()
    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        device=args.device,
        use_amp=bool(args.amp),
        seed=args.seed,
        net_cfg=net_cfg,
    )
    report = run_stratified_cv(
        samples,
        n_splits=args.n_splits,
        cfg=cfg,
        save_dir=args.save_dir,
        official_f1_comb=_load_official_f1_comb(args.official_f1_comb_json),
        official_provenance=args.official_provenance,
    )
    _emit_json(report, args.output_json)
    return 0


def _cmd_train_loso(args: argparse.Namespace) -> int:
    samples = load_profile_cache(args.profile_cache)
    net_cfg = WhorlNetConfig.cpu_tiny() if args.model_size == "tiny" else WhorlNetConfig.standard()
    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        device=args.device,
        use_amp=bool(args.amp),
        seed=args.seed,
        net_cfg=net_cfg,
    )
    holdout = None if not args.holdout_sources else [s.strip() for s in args.holdout_sources.split(",")]
    report = run_blind_loso(samples, cfg=cfg, holdout_sources=holdout)
    _emit_json(report, args.output_json)
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    test_samples = load_profile_cache(args.profile_cache)
    ckpt_paths = sorted(Path(args.checkpoints_dir).glob("*.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No .pt checkpoints found in {args.checkpoints_dir!r}.")
    _, meta = predict_ensemble_and_export(
        ckpt_paths,
        test_samples,
        device=args.device,
        batch_size=args.batch_size,
        use_amp=bool(args.amp),
        fallback_top1_if_empty=not args.allow_empty_tree,
        out_csv=args.out_csv,
        out_zip=args.out_zip,
    )
    _emit_json(meta, args.output_json)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whorl_net",
        description="FOR-wood v2 lightweight 1D PyTorch whorl detection network (CPU & V100).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cpu = sub.add_parser(
        "cpu-smoke",
        help="Run a compact CPU-only experiment (nested CV + blind NO LOSO) before GPU is ready.",
    )
    p_cpu.add_argument("--profile-cache", default=None, help="Optional .npz cache of real v2 training profiles; omit to run built-in synthetic 3-source smoke set.")
    p_cpu.add_argument("--max-trees", type=int, default=24, help="Stratified tree cap when using --profile-cache on CPU (default: 24).")
    p_cpu.add_argument("--n-splits", type=int, default=2, help="Number of CV folds for CPU smoke (default: 2).")
    p_cpu.add_argument("--epochs", type=int, default=12, help="Training epochs per fold (default: 12).")
    p_cpu.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 2026).")
    p_cpu.add_argument("--save-dir", default=None, help="Optional directory to save fold checkpoints.")
    p_cpu.add_argument("--output-json", default=None, help="Optional path to save JSON report.")
    p_cpu.set_defaults(func=_cmd_cpu_smoke)

    p_cv = sub.add_parser("train-cv", help="Run leak-free stratified tree-level K-fold CV.")
    p_cv.add_argument("--profile-cache", required=True, help="Path to .npz cache of v2 training `profile(points)` outputs.")
    p_cv.add_argument("--n-splits", type=int, default=5)
    p_cv.add_argument("--epochs", type=int, default=40)
    p_cv.add_argument("--batch-size", type=int, default=8)
    p_cv.add_argument("--lr", type=float, default=2e-3)
    p_cv.add_argument("--patience", type=int, default=10)
    p_cv.add_argument("--model-size", choices=("standard", "tiny"), default="standard")
    p_cv.add_argument("--device", default="auto", help="auto, cpu, or cuda.")
    p_cv.add_argument("--amp", action="store_true", help="Enable FP16 AMP on CUDA (V100 Volta safe).")
    p_cv.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_cv.add_argument("--save-dir", default=None, help="Directory to save CV fold checkpoints with OOF threshold.")
    p_cv.add_argument("--official-f1-comb-json", default=None, help="Optional verified official F1_comb JSON.")
    p_cv.add_argument("--official-provenance", default=None, help="Required provenance string when using --official-f1-comb-json.")
    p_cv.add_argument("--output-json", default=None)
    p_cv.set_defaults(func=_cmd_train_cv)

    p_loso = sub.add_parser("train-loso", help="Run strict blind Leave-One-Source-Out evaluation.")
    p_loso.add_argument("--profile-cache", required=True, help="Path to .npz cache of v2 training `profile(points)` outputs.")
    p_loso.add_argument("--holdout-sources", default=None, help="Optional comma-separated subset e.g. 'NO' or 'NO,FI,SE'.")
    p_loso.add_argument("--epochs", type=int, default=40)
    p_loso.add_argument("--batch-size", type=int, default=8)
    p_loso.add_argument("--lr", type=float, default=2e-3)
    p_loso.add_argument("--patience", type=int, default=10)
    p_loso.add_argument("--model-size", choices=("standard", "tiny"), default="standard")
    p_loso.add_argument("--device", default="auto")
    p_loso.add_argument("--amp", action="store_true")
    p_loso.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_loso.add_argument("--output-json", default=None)
    p_loso.set_defaults(func=_cmd_train_loso)

    p_pred = sub.add_parser("predict", help="Predict on unlabeled test profiles using CV ensemble checkpoints.")
    p_pred.add_argument("--profile-cache", required=True, help="Path to .npz cache of test `profile(points)` outputs.")
    p_pred.add_argument("--checkpoints-dir", required=True, help="Directory containing saved fold .pt checkpoints.")
    p_pred.add_argument("--device", default="auto")
    p_pred.add_argument("--batch-size", type=int, default=8)
    p_pred.add_argument("--amp", action="store_true")
    p_pred.add_argument("--allow-empty-tree", action="store_true", help="Disable top-1 fallback when a tree has 0 peaks above OOF threshold.")
    p_pred.add_argument("--out-csv", default=None, help="Output branch_references.csv path.")
    p_pred.add_argument("--out-zip", default=None, help="Output Codabench submission ZIP path.")
    p_pred.add_argument("--output-json", default=None)
    p_pred.set_defaults(func=_cmd_predict)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, RuntimeError, FileNotFoundError, AssertionError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
