"""Canonical stratified cross-validation splits and strictly fold-safe group scaling."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold

from hack4hack.config import EPS, N_SPLITS, RANDOM_STATE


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


class HealthyBaselineResidualTransformer:
    """Strictly in-fold healthy-machine baseline regressor producing physics excess residuals.

    Fits regressors exclusively on ``y == healthy_label`` training rows using operating
    metadata (excluding ``temperature_c`` and vibration features) so that every row gets
    leakage-free residuals and z-scores measuring deviation from a healthy twin.
    """

    DEFAULT_META_PREDICTORS: tuple[str, ...] = (
        "rpm",
        "f1",
        "load_pct",
        "power_kw",
        "age_years",
        "is_motor_base",
        "machine_type_pump",
        "machine_type_fan",
        "machine_type_compressor",
        "machine_type_conveyor_motor",
        "bearing_model_6205",
        "bearing_model_6206",
        "bearing_model_6305",
        "bearing_model_6308",
        "bearing_model_NU206",
        "bearing_model_22310",
    )

    DEFAULT_LOG_TARGETS: tuple[str, ...] = (
        "amp_1x",
        "amp_1x_ls",
        "rms",
        "non_hum_rms",
        "amp_2x",
        "amp_3x",
        "sum_3_10x",
        "sin_res_rms_ratio",
        "max_bearing_env_amp",
        "env500_max_bearing_amp",
    )

    def __init__(
        self,
        healthy_value: int | str = 0,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.healthy_value = healthy_value
        self.random_state = random_state
        self.predictor_cols_: list[str] = []
        self.target_specs_: list[tuple[str, bool]] = []  # (col_name, use_log1p_1e4)
        self.models_: dict[str, tuple[HistGradientBoostingRegressor, float]] = {}

    @staticmethod
    def _transform_target(vals: np.ndarray, use_log: bool) -> np.ndarray:
        if use_log:
            return np.log1p(np.maximum(vals, 0.0) / 1e-4)
        return vals

    def fit(self, X_df: pd.DataFrame, y_tr: np.ndarray | pd.Series) -> HealthyBaselineResidualTransformer:
        """Fit baseline regressors strictly on training-fold healthy rows."""
        y_arr = np.asarray(y_tr)
        if len(X_df) != len(y_arr):
            raise ValueError(f"Length mismatch: len(X_df)={len(X_df)} vs len(y_tr)={len(y_arr)}")
        hl_mask = y_arr == self.healthy_value
        if int(np.sum(hl_mask)) < 10:
            raise ValueError(f"Too few healthy rows ({int(np.sum(hl_mask))}) to fit HealthyBaselineResidualTransformer.")

        self.predictor_cols_ = [c for c in self.DEFAULT_META_PREDICTORS if c in X_df.columns]
        if not self.predictor_cols_:
            raise ValueError("No metadata predictor columns found in X_df.")

        self.target_specs_ = [(c, True) for c in self.DEFAULT_LOG_TARGETS if c in X_df.columns]
        if "temperature_c" in X_df.columns:
            self.target_specs_.append(("temperature_c", False))

        X_hl = X_df.loc[hl_mask, self.predictor_cols_].to_numpy(dtype=np.float64, copy=False)
        self.models_ = {}
        for idx, (col, use_log) in enumerate(self.target_specs_):
            y_hl = self._transform_target(X_df.loc[hl_mask, col].to_numpy(dtype=np.float64), use_log)
            reg = HistGradientBoostingRegressor(
                max_depth=4,
                max_iter=150,
                learning_rate=0.05,
                min_samples_leaf=30,
                l2_regularization=1.0,
                random_state=self.random_state + idx,
            )
            reg.fit(X_hl, y_hl)
            pred_hl = reg.predict(X_hl)
            r_std = float(np.std(y_hl - pred_hl, ddof=1)) if len(y_hl) > 2 else 1.0
            self.models_[col] = (reg, max(r_std, 1e-6))

        return self

    def transform(self, X_df: pd.DataFrame) -> pd.DataFrame:
        """Compute healthy baseline residuals and standardized excess scores."""
        if not self.models_:
            raise RuntimeError("HealthyBaselineResidualTransformer must be fitted before transform().")
        X_pred = X_df[self.predictor_cols_].to_numpy(dtype=np.float64, copy=False)
        out: dict[str, np.ndarray] = {}
        for col, use_log in self.target_specs_:
            reg, r_std = self.models_[col]
            actual = self._transform_target(X_df[col].to_numpy(dtype=np.float64), use_log)
            expected = reg.predict(X_pred)
            resid = actual - expected
            out[f"hres_{col}"] = resid
            out[f"hz_{col}"] = resid / (r_std + EPS)

        if "hz_max_bearing_env_amp" in out and "hz_amp_1x" in out:
            out["hz_bearing_vs_1x"] = out["hz_max_bearing_env_amp"] - out["hz_amp_1x"]
        excess_parts = [out[k] for k in ("hz_amp_1x_ls", "hz_amp_2x", "hz_max_bearing_env_amp", "hz_sum_3_10x") if k in out]
        if excess_parts:
            out["hz_max_fault_excess"] = np.maximum.reduce(excess_parts)
        return pd.DataFrame(out, index=X_df.index)


def compute_infold_noise_weights(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    n_classes: int = 5,
    inner_splits: int = 3,
    downweight_val: float = 0.15,
    p_true_thresh: float = 0.03,
    p_max_thresh: float = 0.90,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify likely mislabeled training-fold samples via inner CV without touching val/test.

    Returns ``(sample_weights, inner_oof_probs)`` computed strictly within ``(X_tr, y_tr)``.
    """
    skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=random_state)
    inner_oof = np.zeros((len(y_tr), n_classes), dtype=np.float64)
    min_child = min(40, max(5, len(y_tr) // (n_classes * 4)))
    for k, (itr, iva) in enumerate(skf.split(X_tr, y_tr)):
        clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=min_child,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=3.0,
            class_weight="balanced",
            random_state=random_state + k,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(
            X_tr[itr],
            y_tr[itr],
            eval_set=[(X_tr[iva], y_tr[iva])],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        inner_oof[iva] = clf.predict_proba(X_tr[iva])

    p_true = inner_oof[np.arange(len(y_tr)), y_tr]
    p_max = np.max(inner_oof, axis=1)
    noisy_mask = (p_true < p_true_thresh) & (p_max > p_max_thresh)
    weights = np.where(noisy_mask, float(downweight_val), 1.0).astype(np.float64)
    return weights, inner_oof
