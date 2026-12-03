"""Canonical stratified cross-validation splits and strictly fold-safe group scaling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from hack4hack.config import N_SPLITS, RANDOM_STATE


def get_cv_splits(
    y: np.ndarray | pd.Series,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return deterministic StratifiedKFold (train_idx, val_idx) splits."""
    y_arr = np.asarray(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    dummy_X = np.zeros((len(y_arr), 1), dtype=np.int8)
    return [(tr_idx, va_idx) for tr_idx, va_idx in skf.split(dummy_X, y_arr)]


class GroupStandardScaler:
    """Leakage-free groupwise z-score scaler fitted strictly on training fold rows.

    Computes per-group mean and standard deviation over ``group_cols`` (default:
    ``("machine_type", "sensor_mount")``) with global fallback for groups with
    ``< 2`` training samples or unseen groups encountered at transform time.
    """

    def __init__(
        self,
        group_cols: tuple[str, ...] = ("machine_type", "sensor_mount"),
        feature_cols: list[str] | None = None,
        eps: float = 1e-6,
        suffix: str = "",
    ) -> None:
        self.group_cols = tuple(group_cols)
        self.feature_cols = list(feature_cols) if feature_cols is not None else None
        self.eps = float(eps)
        self.suffix = suffix

        self.feature_cols_: list[str] = []
        self.global_mean_: np.ndarray | None = None
        self.global_std_: np.ndarray | None = None
        self.group_stats_: dict[tuple[object, ...], tuple[np.ndarray, np.ndarray]] = {}

    def _extract_keys(self, meta_df: pd.DataFrame) -> list[tuple[object, ...]]:
        missing = [c for c in self.group_cols if c not in meta_df.columns]
        if missing:
            raise KeyError(f"Missing group columns in meta_df: {missing}")
        cols = [meta_df[c].tolist() for c in self.group_cols]
        return list(zip(*cols, strict=True))

    def fit(self, X_df: pd.DataFrame, meta_df: pd.DataFrame) -> GroupStandardScaler:
        """Fit per-group and global mean/std statistics solely on ``X_df`` and ``meta_df``."""
        if len(X_df) != len(meta_df):
            raise ValueError(f"Length mismatch: len(X_df)={len(X_df)} vs len(meta_df)={len(meta_df)}")

        if self.feature_cols is not None:
            missing_feat = [c for c in self.feature_cols if c not in X_df.columns]
            if missing_feat:
                raise KeyError(f"Missing feature columns in X_df: {missing_feat}")
            self.feature_cols_ = list(self.feature_cols)
        else:
            self.feature_cols_ = list(X_df.select_dtypes(include=[np.number]).columns)

        if not self.feature_cols_:
            raise ValueError("No feature columns available for GroupStandardScaler.")

        X_mat = X_df[self.feature_cols_].to_numpy(dtype=np.float64, copy=False)
        global_mean = np.mean(X_mat, axis=0)
        global_std_raw = np.std(X_mat, axis=0, ddof=1) if len(X_mat) >= 2 else np.ones(X_mat.shape[1], dtype=np.float64)
        global_std = np.where(global_std_raw < self.eps, 1.0, global_std_raw)

        self.global_mean_ = global_mean
        self.global_std_ = global_std
        self.group_stats_ = {}

        keys = self._extract_keys(meta_df)
        key_to_indices: dict[tuple[object, ...], list[int]] = {}
        for idx, k in enumerate(keys):
            key_to_indices.setdefault(k, []).append(idx)

        for k, idxs in key_to_indices.items():
            if len(idxs) < 2:
                self.group_stats_[k] = (global_mean, global_std)
            else:
                grp_mat = X_mat[idxs]
                grp_mean = np.mean(grp_mat, axis=0)
                grp_std_raw = np.std(grp_mat, axis=0, ddof=1)
                grp_std = np.where(grp_std_raw < self.eps, 1.0, grp_std_raw)
                self.group_stats_[k] = (grp_mean, grp_std)

        return self

    def transform(self, X_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
        """Transform ``X_df`` using group statistics learned during ``fit``."""
        if self.global_mean_ is None or self.global_std_ is None:
            raise RuntimeError("GroupStandardScaler must be fitted before calling transform().")
        if len(X_df) != len(meta_df):
            raise ValueError(f"Length mismatch: len(X_df)={len(X_df)} vs len(meta_df)={len(meta_df)}")

        X_mat = X_df[self.feature_cols_].to_numpy(dtype=np.float64, copy=False)
        keys = self._extract_keys(meta_df)

        means = np.empty_like(X_mat, dtype=np.float64)
        stds = np.empty_like(X_mat, dtype=np.float64)

        fallback = (self.global_mean_, self.global_std_)
        for i, k in enumerate(keys):
            m, s = self.group_stats_.get(k, fallback)
            means[i] = m
            stds[i] = s

        z = (X_mat - means) / np.maximum(stds, self.eps)
        z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        out_cols = [f"{c}{self.suffix}" for c in self.feature_cols_] if self.suffix else list(self.feature_cols_)
        return pd.DataFrame(z, index=X_df.index, columns=out_cols)

    def fit_transform(self, X_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
        """Fit on ``(X_df, meta_df)`` and return standardized features."""
        return self.fit(X_df, meta_df).transform(X_df, meta_df)
