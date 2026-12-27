"""Strict tree-level splitting, stratified K-fold CV, blind LOSO, and reproducibility."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np
import torch

from .adapter import SOURCES, infer_source

DEFAULT_SEED: int = 2026


def set_deterministic_seed(
    seed: int = DEFAULT_SEED, *, strict_deterministic_algos: bool = False
) -> None:
    """Fix Python, NumPy, and PyTorch (CPU + CUDA/V100) seeds for reproducibility."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(s)
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if strict_deterministic_algos and hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)


def assert_disjoint_trees(
    set_a: Iterable[str],
    set_b: Iterable[str],
    *,
    label_a: str = "train",
    label_b: str = "val",
) -> None:
    """Hard anti-leakage guard: fail immediately if any TreeID appears in both splits."""
    a = set(set_a)
    b = set(set_b)
    overlap = sorted(a & b)
    if overlap:
        raise AssertionError(
            f"TreeID leakage detected between '{label_a}' and '{label_b}': "
            f"{len(overlap)} overlapping TreeID(s), e.g. {overlap[:5]}."
        )


@dataclass(frozen=True)
class TreeSplit:
    """Immutable tree-level split with hard disjointness verification."""

    name: str
    train_ids: tuple[str, ...]
    val_ids: tuple[str, ...]
    held_out_source: Optional[str] = None

    def __post_init__(self) -> None:
        assert_disjoint_trees(
            self.train_ids, self.val_ids, label_a=f"{self.name}:train", label_b=f"{self.name}:val"
        )
        if not self.train_ids or not self.val_ids:
            raise ValueError(f"Split '{self.name}' must have non-empty train_ids and val_ids.")
        if self.held_out_source is not None:
            train_sources = {infer_source(t) for t in self.train_ids}
            val_sources = {infer_source(t) for t in self.val_ids}
            if self.held_out_source in train_sources:
                raise AssertionError(
                    f"Blind LOSO leakage: held_out_source '{self.held_out_source}' appeared in train_ids!"
                )
            if val_sources != {self.held_out_source}:
                raise AssertionError(
                    f"Blind LOSO split '{self.name}' val_ids must contain only '{self.held_out_source}', got {val_sources}."
                )


def stratified_tree_kfold(
    tree_ids: Sequence[str],
    *,
    n_splits: int = 5,
    seed: int = DEFAULT_SEED,
) -> list[TreeSplit]:
    """Stratified tree-level K-fold CV preserving FI / NO / SE proportions per fold."""
    unique_ids = sorted(set(tree_ids))
    if len(unique_ids) != len(tree_ids):
        raise ValueError("Duplicate TreeIDs found in input to stratified_tree_kfold.")
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}.")

    by_source: dict[str, list[str]] = {src: [] for src in SOURCES}
    for tid in unique_ids:
        by_source[infer_source(tid)].append(tid)

    present_sources = [src for src in SOURCES if by_source[src]]
    for src in present_sources:
        if len(by_source[src]) < n_splits:
            raise ValueError(
                f"Source '{src}' has only {len(by_source[src])} tree(s); cannot form n_splits={n_splits}."
            )

    rng = random.Random(int(seed))
    fold_buckets: list[list[str]] = [[] for _ in range(n_splits)]

    for src in present_sources:
        src_ids = list(by_source[src])
        rng.shuffle(src_ids)
        for idx, tid in enumerate(src_ids):
            fold_buckets[idx % n_splits].append(tid)

    splits: list[TreeSplit] = []
    all_set = set(unique_ids)
    for k in range(n_splits):
        val_ids = tuple(sorted(fold_buckets[k]))
        train_ids = tuple(sorted(all_set - set(val_ids)))
        splits.append(TreeSplit(name=f"fold_{k}", train_ids=train_ids, val_ids=val_ids))
    return splits


def leave_one_source_out_splits(tree_ids: Sequence[str]) -> list[TreeSplit]:
    """Create blind Leave-One-Source-Out (LOSO) splits over all present sources.

    Ordered with NO (Norway UAV) first to prioritize blind TLS -> UAV generalization.
    """
    unique_ids = sorted(set(tree_ids))
    if len(unique_ids) != len(tree_ids):
        raise ValueError("Duplicate TreeIDs found in input to leave_one_source_out_splits.")

    by_source: dict[str, list[str]] = {src: [] for src in SOURCES}
    for tid in unique_ids:
        by_source[infer_source(tid)].append(tid)

    present = [src for src in ("NO", "FI", "SE") if by_source[src]]
    if len(present) < 2:
        raise ValueError(f"LOSO requires at least 2 sources; found {present}.")

    splits: list[TreeSplit] = []
    for held_out in present:
        val_ids = tuple(sorted(by_source[held_out]))
        train_ids = tuple(sorted(t for t in unique_ids if infer_source(t) != held_out))
        splits.append(
            TreeSplit(
                name=f"loso_holdout_{held_out}",
                train_ids=train_ids,
                val_ids=val_ids,
                held_out_source=held_out,
            )
        )
    return splits


def inner_stratified_split(
    train_ids: Sequence[str],
    *,
    val_fraction: float = 0.25,
    seed: int = DEFAULT_SEED,
) -> TreeSplit:
    """Create a nested inner train/val tree split strictly inside an outer training set.

    Used for early stopping AND decoding threshold tuning so outer validation, held-out
    LOSO sources, and test labels are NEVER touched during threshold selection.
    """
    unique_ids = sorted(set(train_ids))
    if not (0.05 <= val_fraction <= 0.5):
        raise ValueError(f"val_fraction must be in [0.05, 0.5], got {val_fraction}.")
    if len(unique_ids) < 2:
        raise ValueError("inner_stratified_split requires at least 2 training trees.")

    by_source: dict[str, list[str]] = {src: [] for src in SOURCES}
    for tid in unique_ids:
        by_source[infer_source(tid)].append(tid)

    rng = random.Random(int(seed))
    inner_train: list[str] = []
    inner_val: list[str] = []

    for src in SOURCES:
        src_ids = list(by_source[src])
        if not src_ids:
            continue
        rng.shuffle(src_ids)
        if len(src_ids) == 1:
            inner_train.extend(src_ids)
            continue
        n_val = max(1, min(len(src_ids) - 1, int(round(len(src_ids) * val_fraction))))
        inner_val.extend(src_ids[:n_val])
        inner_train.extend(src_ids[n_val:])

    if not inner_val:
        # Extreme fallback when every present source has only 1 tree.
        shuffled = list(unique_ids)
        rng.shuffle(shuffled)
        inner_val = [shuffled[0]]
        inner_train = shuffled[1:]

    return TreeSplit(
        name="inner_nested_split",
        train_ids=tuple(sorted(inner_train)),
        val_ids=tuple(sorted(inner_val)),
    )
