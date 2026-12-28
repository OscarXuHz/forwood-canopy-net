"""Leak-free training, nested inner-val threshold tuning, stratified CV, and blind LOSO.

Strict anti-leakage protocol:
1. All splits are strictly tree-level (`assert_disjoint_trees`).
2. Inside every outer CV fold and every blind LOSO split, training trees are further split
   into `(inner_train, inner_val)` strictly by TreeID.
3. Model weights, early stopping, AND decoding hyperparameters `(prob_threshold, min_distance_m)`
   are selected EXCLUSIVELY on `inner_val` — outer validation, held-out LOSO source, and
   test labels are NEVER used to tune thresholds or stop training.
4. Comb baselines in CV / LOSO are fitted strictly on training trees (marked estimated/non-official),
   unless verified official F1_comb values are externally provided with provenance.
5. Compatible with both CPU and NVIDIA V100 (FP32 default, optional FP16 AMP on CUDA).
"""

from __future__ import annotations

import contextlib
import copy
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .adapter import (
    SOURCES,
    TreeProfileSample,
    assert_v2_only,
    build_density_invariant_features,
    build_whorl_targets,
    infer_source,
)
from .augment import CountAugmentConfig, augment_ring_counts
from .metrics_bridge import (
    evaluate_whorls_dict,
    fit_comb_params_on_train,
    fit_global_comb_on_train,
    generate_comb_for_gt,
    geometry_peaks_baseline,
    write_branch_submission,
)
from .model import (
    WhorlFocalDiceLoss,
    WhorlNetConfig,
    WhorlRingNet1D,
    decode_whorl_peaks,
)
from .splits import (
    DEFAULT_SEED,
    TreeSplit,
    assert_disjoint_trees,
    inner_stratified_split,
    leave_one_source_out_splits,
    set_deterministic_seed,
    stratified_tree_kfold,
)


@dataclass(frozen=True)
class TrainConfig:
    """Training and validation hyperparameters (CPU & V100 compatible)."""

    epochs: int = 40
    batch_size: int = 8
    lr: float = 2e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 10
    inner_val_fraction: float = 0.25
    device: str = "auto"  # "auto", "cpu", or "cuda"
    use_amp: bool = False  # FP16 AMP on CUDA (V100 Volta safe; ignored on CPU)
    seed: int = DEFAULT_SEED
    source_balance_weights: bool = True
    net_cfg: WhorlNetConfig = field(default_factory=WhorlNetConfig.standard)
    augment_cfg: CountAugmentConfig = field(default_factory=CountAugmentConfig)
    threshold_grid: tuple[float, ...] = (
        0.15,
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.65,
    )
    min_distance_grid_m: tuple[float, ...] = (0.12, 0.16, 0.20)
    min_whorl_z_m: float = 0.40
    smooth_sigma_bins: float = 1.5
    fallback_top1_on_predict: bool = True

    @classmethod
    def cpu_smoke(cls, *, seed: int = DEFAULT_SEED) -> "TrainConfig":
        """Fast deterministic CPU-only small experiment preset (no GPU required)."""
        return cls(
            epochs=12,
            batch_size=4,
            lr=3e-3,
            weight_decay=1e-4,
            patience=5,
            inner_val_fraction=0.25,
            device="cpu",
            use_amp=False,
            seed=seed,
            net_cfg=WhorlNetConfig.cpu_tiny(),
            augment_cfg=CountAugmentConfig(enabled=True, thin_prob=0.65),
            threshold_grid=(0.20, 0.30, 0.40, 0.50, 0.60),
            min_distance_grid_m=(0.14, 0.18),
        )


def resolve_device(device_spec: str) -> torch.device:
    spec = device_spec.strip().lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec == "cpu":
        return torch.device("cpu")
    if spec.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device {device_spec!r}, but CUDA is not available.")
        return torch.device(spec)
    raise ValueError(f"Unsupported device {device_spec!r}; expected 'auto', 'cpu', or 'cuda'.")


def _make_autocast_ctx(use_amp: bool, device: torch.device) -> Any:
    if not use_amp or device.type != "cuda":
        return contextlib.nullcontext()
    # V100 (Volta SM 7.0) natively accelerates FP16 (not BF16).
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return torch.cuda.amp.autocast(dtype=torch.float16)


def _make_grad_scaler(use_amp: bool, device: torch.device) -> Optional[Any]:
    if not use_amp or device.type != "cuda":
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda")
    return torch.cuda.amp.GradScaler()


def _compute_source_tree_weights(
    samples: Sequence[TreeProfileSample], *, balance: bool
) -> dict[str, float]:
    """Compute source-balancing weights so FI, NO, SE contribute equally during training."""
    if not balance or not samples:
        return {s.tree_id: 1.0 for s in samples}
    counts: dict[str, int] = {}
    for s in samples:
        counts[s.source] = counts.get(s.source, 0) + 1
    n_total = len(samples)
    n_src = len(counts)
    out: dict[str, float] = {}
    for s in samples:
        raw_w = n_total / float(n_src * counts[s.source])
        out[s.tree_id] = float(min(3.0, max(0.5, raw_w)))
    return out


class WhorlProfileDataset(Dataset):
    """PyTorch Dataset wrapping TreeProfileSamples with deterministic per-epoch augmentation."""

    def __init__(
        self,
        samples: Sequence[TreeProfileSample],
        *,
        is_train: bool,
        augment_cfg: CountAugmentConfig,
        tree_weights: Mapping[str, float],
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.samples = list(samples)
        self.is_train = bool(is_train)
        self.augment_cfg = augment_cfg
        self.tree_weights = dict(tree_weights)
        self.base_seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        gt = list(sample.gt_whorls_m) if sample.gt_whorls_m is not None else []
        counts = sample.counts
        quality = sample.quality

        if self.is_train and self.augment_cfg.enabled:
            # Deterministic per-(seed, epoch, index) RNG so multi-epoch training is 100% reproducible.
            item_seed = (self.base_seed * 1_000_003 + self.epoch * 10_007 + idx) & 0xFFFFFFFF
            rng = np.random.default_rng(item_seed)
            counts, gt, quality = augment_ring_counts(
                counts, gt, quality, rng, cfg=self.augment_cfg
            )

        feats = build_density_invariant_features(
            counts,
            stem=sample.stem,
            height_m=sample.height_m,
            quality=quality,
        )
        n_bins = feats.shape[1]
        if sample.gt_whorls_m is not None:
            targets, loss_mask, spatial_weight = build_whorl_targets(n_bins, gt)
        else:
            targets = np.zeros((1, n_bins), dtype=np.float32)
            loss_mask = np.zeros((1, n_bins), dtype=np.float32)
            spatial_weight = np.zeros((1, n_bins), dtype=np.float32)

        return {
            "tree_id": sample.tree_id,
            "source": sample.source,
            "features": torch.from_numpy(feats),
            "targets": torch.from_numpy(targets),
            "loss_mask": torch.from_numpy(loss_mask),
            "spatial_weight": torch.from_numpy(spatial_weight),
            "tree_weight": float(self.tree_weights.get(sample.tree_id, 1.0)),
            "length": n_bins,
        }


def collate_whorl_batch(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable-length 1D tree sequences cleanly on the right with explicit valid masks."""
    bsz = len(items)
    n_feat = int(items[0]["features"].shape[0])
    max_len = max(max(int(it["length"]) for it in items), 16)

    features = torch.zeros((bsz, n_feat, max_len), dtype=torch.float32)
    targets = torch.zeros((bsz, 1, max_len), dtype=torch.float32)
    loss_mask = torch.zeros((bsz, 1, max_len), dtype=torch.float32)
    spatial_weight = torch.zeros((bsz, 1, max_len), dtype=torch.float32)
    valid_mask = torch.zeros((bsz, 1, max_len), dtype=torch.float32)
    tree_weights = torch.ones((bsz,), dtype=torch.float32)
    lengths: list[int] = []
    tree_ids: list[str] = []

    for b, it in enumerate(items):
        length = int(it["length"])
        features[b, :, :length] = it["features"]
        targets[b, :, :length] = it["targets"]
        loss_mask[b, :, :length] = it["loss_mask"]
        spatial_weight[b, :, :length] = it["spatial_weight"]
        valid_mask[b, 0, :length] = 1.0
        tree_weights[b] = float(it["tree_weight"])
        lengths.append(length)
        tree_ids.append(str(it["tree_id"]))

    return {
        "tree_ids": tree_ids,
        "lengths": lengths,
        "features": features,
        "targets": targets,
        "loss_mask": loss_mask,
        "spatial_weight": spatial_weight,
        "valid_mask": valid_mask,
        "tree_weights": tree_weights,
    }


@torch.no_grad()
def predict_probabilities(
    model: WhorlRingNet1D,
    samples: Sequence[TreeProfileSample],
    *,
    device: torch.device,
    batch_size: int = 8,
    use_amp: bool = False,
) -> dict[str, np.ndarray]:
    """Run deterministic inference returning {TreeID: prob_1d_array_of_length_L}."""
    model.eval()
    ds = WhorlProfileDataset(
        samples,
        is_train=False,
        augment_cfg=CountAugmentConfig(enabled=False),
        tree_weights={},
    )
    loader = DataLoader(
        ds,
        batch_size=max(1, batch_size),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_whorl_batch,
    )
    probs_by_tree: dict[str, np.ndarray] = {}
    for batch in loader:
        feats = batch["features"].to(device)
        vmask = batch["valid_mask"].to(device)
        with _make_autocast_ctx(use_amp, device):
            logits = model(feats, vmask)
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        for b, tid in enumerate(batch["tree_ids"]):
            length = batch["lengths"][b]
            probs_by_tree[tid] = np.ascontiguousarray(probs[b, 0, :length], dtype=np.float32)
    return probs_by_tree


def tune_decoding_threshold_on_val(
    probs_by_tree: Mapping[str, np.ndarray],
    gt_by_tree: Mapping[str, Sequence[float]],
    *,
    threshold_grid: Sequence[float],
    min_distance_grid_m: Sequence[float],
    min_whorl_z_m: float = 0.40,
    smooth_sigma_bins: float = 1.5,
) -> tuple[float, float, float]:
    """Select (prob_threshold, min_distance_m) strictly on an inner validation set.

    Maximizes official equal-weight source-mean +/-5 cm F1 on the supplied validation set.
    """
    best_f1 = -1.0
    best_thr = float(threshold_grid[len(threshold_grid) // 2])
    best_dist = float(min_distance_grid_m[0])

    for dist_m in min_distance_grid_m:
        for thr in threshold_grid:
            preds = {
                tid: decode_whorl_peaks(
                    probs_by_tree[tid],
                    prob_threshold=float(thr),
                    min_distance_m=float(dist_m),
                    min_z_m=min_whorl_z_m,
                    smooth_sigma_bins=smooth_sigma_bins,
                    fallback_top1_if_empty=False,
                )[0]
                for tid in gt_by_tree.keys()
            }
            ev = evaluate_whorls_dict(gt_by_tree, preds)
            score = float(ev["equal_weight_mean_f1"])
            if score > best_f1 + 1e-12:
                best_f1 = score
                best_thr = float(thr)
                best_dist = float(dist_m)

    return best_thr, best_dist, best_f1


@dataclass
class TrainedFoldArtifact:
    """Self-contained trained fold artifact with frozen inner-val-selected threshold."""

    split_name: str
    model_state_dict: dict[str, torch.Tensor]
    net_cfg: WhorlNetConfig
    prob_threshold: float
    min_distance_m: float
    min_whorl_z_m: float
    smooth_sigma_bins: float
    best_epoch: int
    best_inner_val_f1: float
    best_inner_val_loss: float
    inner_train_ids: tuple[str, ...]
    inner_val_ids: tuple[str, ...]


def train_single_split(
    split_name: str,
    outer_train_samples: Sequence[TreeProfileSample],
    *,
    cfg: TrainConfig,
    seed_offset: int = 0,
) -> TrainedFoldArtifact:
    """Train one model strictly inside `outer_train_samples` using nested inner validation."""
    run_seed = int(cfg.seed) + int(seed_offset)
    set_deterministic_seed(run_seed)
    device = resolve_device(cfg.device)

    by_id = {s.tree_id: s for s in outer_train_samples}
    inner_split = inner_stratified_split(
        list(by_id.keys()),
        val_fraction=cfg.inner_val_fraction,
        seed=run_seed,
    )
    assert_disjoint_trees(
        inner_split.train_ids,
        inner_split.val_ids,
        label_a=f"{split_name}:inner_train",
        label_b=f"{split_name}:inner_val",
    )

    inner_train = [by_id[t] for t in inner_split.train_ids]
    inner_val = [by_id[t] for t in inner_split.val_ids]
    inner_val_gt = {s.tree_id: list(s.gt_whorls_m or ()) for s in inner_val}

    tree_weights = _compute_source_tree_weights(
        inner_train, balance=cfg.source_balance_weights
    )
    train_ds = WhorlProfileDataset(
        inner_train,
        is_train=True,
        augment_cfg=cfg.augment_cfg,
        tree_weights=tree_weights,
        seed=run_seed,
    )
    val_ds = WhorlProfileDataset(
        inner_val,
        is_train=False,
        augment_cfg=CountAugmentConfig(enabled=False),
        tree_weights={s.tree_id: 1.0 for s in inner_val},
    )

    gen = torch.Generator()
    gen.manual_seed(run_seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=min(cfg.batch_size, len(inner_train)),
        shuffle=True,
        num_workers=0,
        collate_fn=collate_whorl_batch,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(cfg.batch_size, len(inner_val)),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_whorl_batch,
    )

    model = WhorlRingNet1D(cfg.net_cfg).to(device)
    criterion = WhorlFocalDiceLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.epochs), eta_min=cfg.lr * 0.05
    )
    scaler = _make_grad_scaler(cfg.use_amp, device)

    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    best_val_loss = float("inf")
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()

        for batch in train_loader:
            feats = batch["features"].to(device)
            targets = batch["targets"].to(device)
            lmask = batch["loss_mask"].to(device)
            sw = batch["spatial_weight"].to(device)
            vmask = batch["valid_mask"].to(device)
            tw = batch["tree_weights"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with _make_autocast_ctx(cfg.use_amp, device):
                logits = model(feats, vmask)
                loss = criterion(logits, targets, lmask, sw, tw)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

        scheduler.step()

        # Evaluate loss and +/-5 cm F1 strictly on inner_val.
        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for batch in val_loader:
                feats = batch["features"].to(device)
                targets = batch["targets"].to(device)
                lmask = batch["loss_mask"].to(device)
                sw = batch["spatial_weight"].to(device)
                vmask = batch["valid_mask"].to(device)
                tw = batch["tree_weights"].to(device)
                with _make_autocast_ctx(cfg.use_amp, device):
                    logits = model(feats, vmask)
                    vloss = criterion(logits, targets, lmask, sw, tw)
                val_losses.append(float(vloss.item()))

        mean_val_loss = float(sum(val_losses) / max(1, len(val_losses)))
        inner_probs = predict_probabilities(
            model, inner_val, device=device, batch_size=cfg.batch_size, use_amp=cfg.use_amp
        )
        # Quick inner-val F1 monitor at fixed mid-threshold (0.40) + loss tie-break.
        quick_preds = {
            tid: decode_whorl_peaks(
                inner_probs[tid],
                prob_threshold=0.40,
                min_distance_m=0.16,
                min_z_m=cfg.min_whorl_z_m,
                smooth_sigma_bins=cfg.smooth_sigma_bins,
                fallback_top1_if_empty=False,
            )[0]
            for tid in inner_val_gt.keys()
        }
        val_f1 = float(evaluate_whorls_dict(inner_val_gt, quick_preds)["equal_weight_mean_f1"])

        improved = (val_f1 > best_val_f1 + 1e-4) or (
            abs(val_f1 - best_val_f1) <= 1e-4 and mean_val_loss < best_val_loss - 1e-5
        )
        if improved:
            best_val_f1 = val_f1
            best_val_loss = mean_val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                break

    # Restore best inner-val checkpoint and tune decoding threshold STRICTLY on inner_val.
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    best_inner_probs = predict_probabilities(
        model, inner_val, device=device, batch_size=cfg.batch_size, use_amp=cfg.use_amp
    )
    tuned_thr, tuned_dist, tuned_f1 = tune_decoding_threshold_on_val(
        best_inner_probs,
        inner_val_gt,
        threshold_grid=cfg.threshold_grid,
        min_distance_grid_m=cfg.min_distance_grid_m,
        min_whorl_z_m=cfg.min_whorl_z_m,
        smooth_sigma_bins=cfg.smooth_sigma_bins,
    )

    return TrainedFoldArtifact(
        split_name=split_name,
        model_state_dict=best_state,
        net_cfg=cfg.net_cfg,
        prob_threshold=tuned_thr,
        min_distance_m=tuned_dist,
        min_whorl_z_m=cfg.min_whorl_z_m,
        smooth_sigma_bins=cfg.smooth_sigma_bins,
        best_epoch=best_epoch,
        best_inner_val_f1=tuned_f1,
        best_inner_val_loss=best_val_loss,
        inner_train_ids=inner_split.train_ids,
        inner_val_ids=inner_split.val_ids,
    )


def _safe_torch_load(path: Path) -> dict[str, Any]:
    """Load checkpoint safely with weights_only=True when supported by installed PyTorch."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def save_fold_checkpoint(
    path: Union[str, Path],
    artifact: TrainedFoldArtifact,
    *,
    oof_prob_threshold: Optional[float] = None,
    oof_min_distance_m: Optional[float] = None,
) -> None:
    p = Path(path)
    assert_v2_only(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    net_cfg_dict = asdict(artifact.net_cfg)
    net_cfg_dict["dilations"] = list(artifact.net_cfg.dilations)
    payload = {
        "split_name": artifact.split_name,
        "model_state_dict": artifact.model_state_dict,
        "net_cfg": net_cfg_dict,
        "prob_threshold": float(
            oof_prob_threshold if oof_prob_threshold is not None else artifact.prob_threshold
        ),
        "min_distance_m": float(
            oof_min_distance_m if oof_min_distance_m is not None else artifact.min_distance_m
        ),
        "min_whorl_z_m": float(artifact.min_whorl_z_m),
        "smooth_sigma_bins": float(artifact.smooth_sigma_bins),
        "best_epoch": int(artifact.best_epoch),
        "best_inner_val_f1": float(artifact.best_inner_val_f1),
        "inner_train_ids": list(artifact.inner_train_ids),
        "inner_val_ids": list(artifact.inner_val_ids),
    }
    torch.save(payload, p)


def run_stratified_cv(
    samples: Sequence[TreeProfileSample],
    *,
    n_splits: int = 5,
    cfg: TrainConfig = TrainConfig(),
    save_dir: Optional[Union[str, Path]] = None,
    official_f1_comb: Optional[Mapping[str, float]] = None,
    official_provenance: Optional[str] = None,
) -> dict[str, Any]:
    """Run leak-free stratified tree-level K-fold CV with nested inner-val threshold tuning."""
    t0 = time.perf_counter()
    set_deterministic_seed(cfg.seed)
    device = resolve_device(cfg.device)

    if official_f1_comb is not None and (not official_provenance or not official_provenance.strip()):
        raise ValueError("official_f1_comb requires a non-empty official_provenance string.")

    by_id = {s.tree_id: s for s in samples}
    for s in samples:
        if s.gt_whorls_m is None:
            raise ValueError(f"TreeID {s.tree_id!r} is missing gt_whorls_m for CV.")

    splits = stratified_tree_kfold(list(by_id.keys()), n_splits=n_splits, seed=cfg.seed)

    oof_probs: dict[str, np.ndarray] = {}
    oof_preds_nested: dict[str, list[float]] = {}
    oof_peaks_baseline: dict[str, list[float]] = {}
    oof_comb_preds_train_fitted: dict[str, list[float]] = {}
    fold_reports: list[dict[str, Any]] = []
    artifacts: list[TrainedFoldArtifact] = []

    for fold_idx, sp in enumerate(splits):
        assert_disjoint_trees(
            sp.train_ids, sp.val_ids, label_a=f"{sp.name}:train", label_b=f"{sp.name}:val"
        )
        outer_train = [by_id[t] for t in sp.train_ids]
        outer_val = [by_id[t] for t in sp.val_ids]
        outer_train_gt = {s.tree_id: list(s.gt_whorls_m or ()) for s in outer_train}
        outer_val_gt = {s.tree_id: list(s.gt_whorls_m or ()) for s in outer_val}

        artifact = train_single_split(
            sp.name,
            outer_train,
            cfg=cfg,
            seed_offset=fold_idx * 97,
        )
        artifacts.append(artifact)

        # Frozen inference on outer_val using ONLY inner-val-tuned threshold.
        model = WhorlRingNet1D(artifact.net_cfg).to(device)
        model.load_state_dict({k: v.to(device) for k, v in artifact.model_state_dict.items()})
        val_probs = predict_probabilities(
            model, outer_val, device=device, batch_size=cfg.batch_size, use_amp=cfg.use_amp
        )

        val_preds: dict[str, list[float]] = {}
        val_peaks: dict[str, list[float]] = {}
        n_fallback = 0
        for s in outer_val:
            tid = s.tree_id
            oof_probs[tid] = val_probs[tid]
            whorls, used_fb = decode_whorl_peaks(
                val_probs[tid],
                prob_threshold=artifact.prob_threshold,
                min_distance_m=artifact.min_distance_m,
                min_z_m=artifact.min_whorl_z_m,
                smooth_sigma_bins=artifact.smooth_sigma_bins,
                fallback_top1_if_empty=False,
            )
            if used_fb:
                n_fallback += 1
            val_preds[tid] = whorls
            oof_preds_nested[tid] = whorls
            pk = geometry_peaks_baseline(s.counts)
            val_peaks[tid] = pk
            oof_peaks_baseline[tid] = pk

        # Fit comb baseline strictly on outer_train (never on outer_val) unless official provided.
        if official_f1_comb is not None:
            fold_eval = evaluate_whorls_dict(
                outer_val_gt,
                val_preds,
                f1_comb_by_source=official_f1_comb,
                is_official_baseline=True,
                baseline_note=f"official_f1_comb ({official_provenance})",
            )
            fold_peaks_eval = evaluate_whorls_dict(
                outer_val_gt,
                val_peaks,
                f1_comb_by_source=official_f1_comb,
                is_official_baseline=True,
                baseline_note=f"official_f1_comb ({official_provenance})",
            )
            train_comb_params = None
        else:
            est_comb = fit_comb_params_on_train(outer_train_gt)
            train_comb_params = {
                src: {"start_z": p[0], "spacing": p[1]}
                for src, p in est_comb.params_by_source.items()
            }
            fold_eval = evaluate_whorls_dict(
                outer_val_gt,
                val_preds,
                comb_params_by_source=est_comb.params_by_source,
                is_official_baseline=False,
                baseline_note=est_comb.note,
            )
            fold_peaks_eval = evaluate_whorls_dict(
                outer_val_gt,
                val_peaks,
                comb_params_by_source=est_comb.params_by_source,
                is_official_baseline=False,
                baseline_note=est_comb.note,
            )
            # Store out-of-fold train-fitted comb predictions for pooled OOF Skill.
            oof_comb_preds_train_fitted.update(
                generate_comb_for_gt(outer_val_gt, est_comb.params_by_source)
            )

        fold_reports.append(
            {
                "fold": sp.name,
                "n_outer_train": len(outer_train),
                "n_outer_val": len(outer_val),
                "n_inner_train": len(artifact.inner_train_ids),
                "n_inner_val": len(artifact.inner_val_ids),
                "best_epoch": artifact.best_epoch,
                "frozen_prob_threshold_from_inner_val": artifact.prob_threshold,
                "frozen_min_distance_m_from_inner_val": artifact.min_distance_m,
                "inner_val_f1": artifact.best_inner_val_f1,
                "outer_val_network": fold_eval,
                "outer_val_geometry_peaks": fold_peaks_eval,
                "delta_f1_over_peaks": (
                    fold_eval["equal_weight_mean_f1"] - fold_peaks_eval["equal_weight_mean_f1"]
                ),
                "train_fitted_comb_params_estimated": train_comb_params,
                "n_empty_fallback": n_fallback,
            }
        )

    # Pooled leak-free OOF evaluation (each tree predicted by the fold that never saw it).
    all_gt = {s.tree_id: list(s.gt_whorls_m or ()) for s in samples}
    if official_f1_comb is not None:
        oof_f1_comb = dict(official_f1_comb)
        oof_is_official = True
        oof_note = f"official_f1_comb ({official_provenance})"
    else:
        oof_comb_eval = evaluate_whorls_dict(all_gt, oof_comb_preds_train_fitted)
        oof_f1_comb = dict(oof_comb_eval["mean_f1_by_source"])
        oof_is_official = False
        oof_note = "oof_comb_fitted_strictly_per_train_fold_estimated_not_official"

    oof_net_eval = evaluate_whorls_dict(
        all_gt,
        oof_preds_nested,
        f1_comb_by_source=oof_f1_comb,
        is_official_baseline=oof_is_official,
        baseline_note=oof_note,
    )
    oof_peaks_eval = evaluate_whorls_dict(
        all_gt,
        oof_peaks_baseline,
        f1_comb_by_source=oof_f1_comb,
        is_official_baseline=oof_is_official,
        baseline_note=oof_note,
    )

    # Deployment threshold selected strictly on OOF predictions (for future unlabeled test trees).
    deploy_thr, deploy_dist, deploy_oof_f1 = tune_decoding_threshold_on_val(
        oof_probs,
        all_gt,
        threshold_grid=cfg.threshold_grid,
        min_distance_grid_m=cfg.min_distance_grid_m,
        min_whorl_z_m=cfg.min_whorl_z_m,
        smooth_sigma_bins=cfg.smooth_sigma_bins,
    )

    checkpoint_paths: list[str] = []
    if save_dir is not None:
        out_root = Path(save_dir)
        assert_v2_only(out_root)
        out_root.mkdir(parents=True, exist_ok=True)
        for art in artifacts:
            ckpt_path = out_root / f"{art.split_name}.pt"
            save_fold_checkpoint(
                ckpt_path,
                art,
                oof_prob_threshold=deploy_thr,
                oof_min_distance_m=deploy_dist,
            )
            checkpoint_paths.append(str(ckpt_path))

    param_count = WhorlRingNet1D(cfg.net_cfg).count_parameters()
    return {
        "protocol": "stratified_tree_kfold_nested_inner_val",
        "seed": cfg.seed,
        "device": str(device),
        "n_splits": n_splits,
        "n_trees": len(samples),
        "model_parameters": param_count,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "leakage_checks_passed": True,
        "oof_nested_network": oof_net_eval,
        "oof_geometry_peaks": oof_peaks_eval,
        "oof_delta_f1_over_peaks": (
            oof_net_eval["equal_weight_mean_f1"] - oof_peaks_eval["equal_weight_mean_f1"]
        ),
        "deployment_threshold_from_oof": {
            "prob_threshold": deploy_thr,
            "min_distance_m": deploy_dist,
            "oof_f1_note": (
                "Selected on training OOF only for unlabeled test inference; "
                "reported CV score above uses strictly nested inner-val thresholds."
            ),
            "oof_tuned_f1_diagnostic": deploy_oof_f1,
        },
        "checkpoints": checkpoint_paths,
        "folds": fold_reports,
    }


def run_blind_loso(
    samples: Sequence[TreeProfileSample],
    *,
    cfg: TrainConfig = TrainConfig(),
    holdout_sources: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Run strict blind Leave-One-Source-Out evaluation (never tunes on held-out source)."""
    t0 = time.perf_counter()
    set_deterministic_seed(cfg.seed)
    device = resolve_device(cfg.device)

    by_id = {s.tree_id: s for s in samples}
    for s in samples:
        if s.gt_whorls_m is None:
            raise ValueError(f"TreeID {s.tree_id!r} is missing gt_whorls_m for LOSO.")

    all_splits = leave_one_source_out_splits(list(by_id.keys()))
    if holdout_sources is not None:
        wanted = {s.strip().upper() for s in holdout_sources}
        splits = [sp for sp in all_splits if sp.held_out_source in wanted]
        if not splits:
            raise ValueError(f"None of holdout_sources={sorted(wanted)} present in dataset.")
    else:
        splits = all_splits

    loso_reports: list[dict[str, Any]] = []
    for idx, sp in enumerate(splits):
        assert sp.held_out_source is not None
        train_samples = [by_id[t] for t in sp.train_ids]
        blind_samples = [by_id[t] for t in sp.val_ids]
        train_gt = {s.tree_id: list(s.gt_whorls_m or ()) for s in train_samples}
        blind_gt = {s.tree_id: list(s.gt_whorls_m or ()) for s in blind_samples}

        # Hard blindness guard: train and inner_val contain ZERO held-out-source trees.
        artifact = train_single_split(
            sp.name,
            train_samples,
            cfg=cfg,
            seed_offset=500 + idx * 131,
        )
        assert_disjoint_trees(
            artifact.inner_train_ids, blind_gt.keys(), label_a="inner_train", label_b="blind"
        )
        assert_disjoint_trees(
            artifact.inner_val_ids, blind_gt.keys(), label_a="inner_val", label_b="blind"
        )

        model = WhorlRingNet1D(artifact.net_cfg).to(device)
        model.load_state_dict({k: v.to(device) for k, v in artifact.model_state_dict.items()})
        blind_probs = predict_probabilities(
            model, blind_samples, device=device, batch_size=cfg.batch_size, use_amp=cfg.use_amp
        )

        blind_preds: dict[str, list[float]] = {}
        blind_peaks: dict[str, list[float]] = {}
        for s in blind_samples:
            whorls, _ = decode_whorl_peaks(
                blind_probs[s.tree_id],
                prob_threshold=artifact.prob_threshold,
                min_distance_m=artifact.min_distance_m,
                min_z_m=artifact.min_whorl_z_m,
                smooth_sigma_bins=artifact.smooth_sigma_bins,
                fallback_top1_if_empty=False,
            )
            blind_preds[s.tree_id] = whorls
            blind_peaks[s.tree_id] = geometry_peaks_baseline(s.counts)

        # Fit global source-agnostic comb ONLY on the 2 training sources (zero held-out leakage).
        global_comb_pair, _ = fit_global_comb_on_train(train_gt)
        blind_comb_map = {sp.held_out_source: global_comb_pair}

        net_eval = evaluate_whorls_dict(
            blind_gt,
            blind_preds,
            comb_params_by_source=blind_comb_map,
            is_official_baseline=False,
            baseline_note="blind_global_comb_fitted_only_on_other_sources_estimated_not_official",
        )
        peaks_eval = evaluate_whorls_dict(
            blind_gt,
            blind_peaks,
            comb_params_by_source=blind_comb_map,
            is_official_baseline=False,
            baseline_note="blind_global_comb_fitted_only_on_other_sources_estimated_not_official",
        )

        loso_reports.append(
            {
                "split": sp.name,
                "held_out_source": sp.held_out_source,
                "train_sources": sorted({infer_source(t) for t in sp.train_ids}),
                "n_train_trees": len(train_samples),
                "n_blind_trees": len(blind_samples),
                "best_epoch": artifact.best_epoch,
                "frozen_prob_threshold_from_train_sources": artifact.prob_threshold,
                "frozen_min_distance_m_from_train_sources": artifact.min_distance_m,
                "blind_network": net_eval,
                "blind_geometry_peaks": peaks_eval,
                "delta_f1_over_peaks": (
                    net_eval["equal_weight_mean_f1"] - peaks_eval["equal_weight_mean_f1"]
                ),
                "train_only_global_comb_estimated": {
                    "start_z": global_comb_pair[0],
                    "spacing": global_comb_pair[1],
                },
            }
        )

    mean_blind_f1 = float(
        sum(r["blind_network"]["equal_weight_mean_f1"] for r in loso_reports) / len(loso_reports)
    )
    mean_peaks_f1 = float(
        sum(r["blind_geometry_peaks"]["equal_weight_mean_f1"] for r in loso_reports)
        / len(loso_reports)
    )
    return {
        "protocol": "blind_leave_one_source_out_zero_leakage",
        "seed": cfg.seed,
        "device": str(device),
        "model_parameters": WhorlRingNet1D(cfg.net_cfg).count_parameters(),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "leakage_checks_passed": True,
        "mean_blind_f1": mean_blind_f1,
        "mean_blind_geometry_peaks_f1": mean_peaks_f1,
        "mean_delta_f1_over_peaks": mean_blind_f1 - mean_peaks_f1,
        "splits": loso_reports,
    }


def predict_ensemble_and_export(
    checkpoint_paths: Sequence[Union[str, Path]],
    test_samples: Sequence[TreeProfileSample],
    *,
    device: str = "auto",
    batch_size: int = 8,
    use_amp: bool = False,
    fallback_top1_if_empty: bool = True,
    out_csv: Optional[Union[str, Path]] = None,
    out_zip: Optional[Union[str, Path]] = None,
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Average predicted probabilities across CV fold checkpoints and export branch_references.csv/ZIP.

    Decoding threshold is loaded directly from the OOF-tuned checkpoint metadata — NEVER tuned on test.
    """
    if not checkpoint_paths:
        raise ValueError("checkpoint_paths must be non-empty.")
    if not test_samples:
        raise ValueError("test_samples must be non-empty.")

    dev = resolve_device(device)
    accum_probs: dict[str, np.ndarray] = {}
    thresholds: list[float] = []
    min_dists: list[float] = []
    min_zs: list[float] = []
    sigmas: list[float] = []

    for ckpt_path in checkpoint_paths:
        p = Path(ckpt_path)
        assert_v2_only(p)
        ckpt = _safe_torch_load(p)
        ncfg_dict = ckpt["net_cfg"]
        ncfg = WhorlNetConfig(
            in_channels=int(ncfg_dict["in_channels"]),
            channels=int(ncfg_dict["channels"]),
            dilations=tuple(int(d) for d in ncfg_dict["dilations"]),
            dropout=float(ncfg_dict["dropout"]),
        )
        model = WhorlRingNet1D(ncfg).to(dev)
        model.load_state_dict({k: v.to(dev) for k, v in ckpt["model_state_dict"].items()})
        probs = predict_probabilities(
            model, test_samples, device=dev, batch_size=batch_size, use_amp=use_amp
        )
        for tid, arr in probs.items():
            if tid not in accum_probs:
                accum_probs[tid] = arr.astype(np.float64)
            else:
                accum_probs[tid] += arr.astype(np.float64)

        thresholds.append(float(ckpt["prob_threshold"]))
        min_dists.append(float(ckpt["min_distance_m"]))
        min_zs.append(float(ckpt.get("min_whorl_z_m", 0.40)))
        sigmas.append(float(ckpt.get("smooth_sigma_bins", 1.5)))

    n_models = float(len(checkpoint_paths))
    frozen_thr = float(np.median(thresholds))
    frozen_dist = float(np.median(min_dists))
    frozen_min_z = float(np.median(min_zs))
    frozen_sigma = float(np.median(sigmas))

    preds: dict[str, list[float]] = {}
    fallback_trees: list[str] = []
    for s in sorted(test_samples, key=lambda item: item.tree_id):
        avg_p = accum_probs[s.tree_id] / n_models
        whorls, used_fb = decode_whorl_peaks(
            avg_p,
            prob_threshold=frozen_thr,
            min_distance_m=frozen_dist,
            min_z_m=frozen_min_z,
            smooth_sigma_bins=frozen_sigma,
            fallback_top1_if_empty=fallback_top1_if_empty,
        )
        if used_fb:
            fallback_trees.append(s.tree_id)
        preds[s.tree_id] = whorls

    if out_csv is not None or out_zip is not None:
        write_branch_submission(preds, out_csv=out_csv, out_zip=out_zip)

    meta = {
        "n_models_ensembled": len(checkpoint_paths),
        "n_trees_predicted": len(preds),
        "total_whorls_predicted": sum(len(v) for v in preds.values()),
        "frozen_oof_prob_threshold": frozen_thr,
        "frozen_oof_min_distance_m": frozen_dist,
        "fallback_top1_trees": fallback_trees,
        "out_csv": None if out_csv is None else str(out_csv),
        "out_zip": None if out_zip is None else str(out_zip),
    }
    return preds, meta
