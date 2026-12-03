"""Tabular feature baselines and 5-fold Stratified CV GBDT model trainers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

from hack4hack.config import ARTIFACTS_DIR, DEFAULT_BATCH_SIZE, EPS, MACHINE_TYPES, RANDOM_STATE, VALID_LABELS
from hack4hack.cv import GroupStandardScaler, HealthyBaselineResidualTransformer, compute_infold_noise_weights

_BASELINE_BANDS: tuple[tuple[int, int], ...] = (
    (0, 50),
    (50, 100),
    (100, 200),
    (200, 400),
    (400, 1025),
)


@dataclass
class CVModelResult:
    """Container for 5-fold OOF and test probability predictions."""

    name: str
    oof_probs: np.ndarray
    test_probs: np.ndarray
    oof_macro_f1: float
    per_class_f1: dict[str, float]
    fold_scores: list[float]


def compute_metrics(
    y_true_idx: np.ndarray,
    probs: np.ndarray,
    class_weights: np.ndarray | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute Macro-F1 and per-class F1 scores from probability matrix."""
    if class_weights is not None:
        pred_idx = np.argmax(probs * class_weights[None, :], axis=1)
    else:
        pred_idx = np.argmax(probs, axis=1)

    macro = float(f1_score(y_true_idx, pred_idx, labels=list(range(len(VALID_LABELS))), average="macro"))
    per_cls_arr = f1_score(y_true_idx, pred_idx, labels=list(range(len(VALID_LABELS))), average=None)
    per_cls = {lbl: float(per_cls_arr[i]) for i, lbl in enumerate(VALID_LABELS)}
    return macro, per_cls


def extract_baseline_features(
    X: np.ndarray,
    df: pd.DataFrame,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> pd.DataFrame:
    """Starter-notebook-style baseline features (time stats + 5 wide bands + raw metadata)."""
    n_rows = X.shape[0]
    cols: dict[str, list[np.ndarray]] = {
        "rms": [],
        "peak": [],
        "crest": [],
        "kurtosis": [],
        "skew": [],
        "p01": [],
        "p99": [],
    }
    for a, b in _BASELINE_BANDS:
        cols[f"band_{a}_{b}"] = []

    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        xb = np.asarray(X[start:end], dtype=np.float32)
        x64 = xb.astype(np.float64)
        mean = np.mean(x64, axis=1, keepdims=True)
        xc = x64 - mean
        rms = np.std(x64, axis=1)
        peak = np.max(np.abs(x64), axis=1)
        crest = np.where(rms > EPS, peak / (rms + EPS), 0.0)

        m2 = np.mean(xc * xc, axis=1)
        m3 = np.mean(xc * xc * xc, axis=1)
        m4 = np.mean((xc * xc) ** 2, axis=1)
        valid = rms > EPS
        skew = np.zeros(len(rms), dtype=np.float64)
        kurt = np.zeros(len(rms), dtype=np.float64)
        if np.any(valid):
            skew[valid] = m3[valid] / (np.power(m2[valid], 1.5) + 1e-24)
            kurt[valid] = (m4[valid] / (m2[valid] * m2[valid] + 1e-32)) - 3.0

        p01 = np.percentile(x64, 1.0, axis=1)
        p99 = np.percentile(x64, 99.0, axis=1)

        S = np.abs(np.fft.rfft(xb, axis=1)).astype(np.float64) ** 2

        cols["rms"].append(rms)
        cols["peak"].append(peak)
        cols["crest"].append(crest)
        cols["kurtosis"].append(kurt)
        cols["skew"].append(skew)
        cols["p01"].append(p01)
        cols["p99"].append(p99)
        for a, b in _BASELINE_BANDS:
            cols[f"band_{a}_{b}"].append(np.log(np.sum(S[:, a:b], axis=1) + 1e-9))

    out = {k: np.concatenate(v, axis=0) for k, v in cols.items()}
    meta = df.reset_index(drop=True)
    out["rpm"] = meta["rpm"].to_numpy(dtype=np.float64)
    out["load_pct"] = meta["load_pct"].to_numpy(dtype=np.float64)
    out["power_kw"] = meta["power_kw"].to_numpy(dtype=np.float64)
    out["age_years"] = meta["age_years"].to_numpy(dtype=np.float64)
    out["temperature_c"] = meta["temperature_c"].to_numpy(dtype=np.float64)
    out["motor_base"] = (meta["sensor_mount"].astype(str) == "motor_base").to_numpy(dtype=np.float64)
    for ty in MACHINE_TYPES:
        out[ty] = (meta["machine_type"].astype(str) == ty).to_numpy(dtype=np.float64)
    return pd.DataFrame(out, index=df.index)


def run_baseline_hgb_cv(
    X_train_df: pd.DataFrame,
    y_train_idx: np.ndarray,
    X_test_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> CVModelResult:
    """Iteration 1: 5-fold Stratified CV with starter-style HistGradientBoostingClassifier."""
    n_classes = len(VALID_LABELS)
    oof_probs = np.zeros((len(X_train_df), n_classes), dtype=np.float64)
    test_probs = np.zeros((len(X_test_df), n_classes), dtype=np.float64)
    fold_scores: list[float] = []

    X_tr_np = X_train_df.to_numpy(dtype=np.float32)
    X_te_np = X_test_df.to_numpy(dtype=np.float32)

    for fold_id, (tr_idx, va_idx) in enumerate(splits):
        model = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.06,
            class_weight="balanced",
            random_state=RANDOM_STATE + fold_id,
        )
        model.fit(X_tr_np[tr_idx], y_train_idx[tr_idx])
        va_p = model.predict_proba(X_tr_np[va_idx])
        oof_probs[va_idx] = va_p
        test_probs += model.predict_proba(X_te_np) / len(splits)
        fold_f1, _ = compute_metrics(y_train_idx[va_idx], va_p)
        fold_scores.append(fold_f1)

    macro, per_cls = compute_metrics(y_train_idx, oof_probs)
    return CVModelResult(
        name="baseline_hgb",
        oof_probs=oof_probs,
        test_probs=test_probs,
        oof_macro_f1=macro,
        per_class_f1=per_cls,
        fold_scores=fold_scores,
    )


def select_group_norm_columns(feature_cols: list[str]) -> list[str]:
    """Select amplitude, spectral, and envelope features sensitive to machine/mount scaling."""
    prefixes = (
        "rms",
        "peak",
        "ptp",
        "crest_factor",
        "kurtosis",
        "p01",
        "p05",
        "p75",
        "p95",
        "p99",
        "iqr",
        "amp_",
        "snr_",
        "sum_",
        "ratio_",
        "frac_",
        "spectral_",
        "band_log_e_",
        "band_share_",
        "high_low_energy_ratio",
        "env_",
        "env500_",
        "env250_",
        "env750_",
        "wenv_",
        "max_bearing_env_",
        "max_subband_",
        "bearing_vs_1x_env_ratio",
        "sin_res_rms_ratio",
        "res_no1x_",
        "half_",
        "non_hum_rms",
        "even_orders_sum",
        "odd_orders_sum",
        "temperature_c",
        "temp_per_load",
        "rms_per_load",
        "rms_per_f1",
    )
    selected = [c for c in feature_cols if c.startswith(prefixes)]
    return selected


def _prepare_fold_matrices(
    X_train_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    train_meta: pd.DataFrame | None = None,
    test_meta: pd.DataFrame | None = None,
    group_norm_cols: list[str] | None = None,
    y_train_idx: np.ndarray | None = None,
    use_healthy_residuals: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build fold-specific feature matrices with optional strictly in-fold scalers & healthy residuals."""
    X_tr_base = X_train_df.iloc[tr_idx]
    X_va_base = X_train_df.iloc[va_idx]

    tr_blocks = [X_tr_base.to_numpy(dtype=np.float32)]
    va_blocks = [X_va_base.to_numpy(dtype=np.float32)]
    te_blocks = [X_test_df.to_numpy(dtype=np.float32)]

    if train_meta is not None and test_meta is not None and group_norm_cols:
        scaler = GroupStandardScaler(
            group_cols=("machine_type", "sensor_mount"),
            feature_cols=group_norm_cols,
            suffix="_grp_z",
        )
        scaler.fit(X_tr_base, train_meta.iloc[tr_idx])
        tr_blocks.append(scaler.transform(X_tr_base, train_meta.iloc[tr_idx]).to_numpy(dtype=np.float32))
        va_blocks.append(scaler.transform(X_va_base, train_meta.iloc[va_idx]).to_numpy(dtype=np.float32))
        te_blocks.append(scaler.transform(X_test_df, test_meta).to_numpy(dtype=np.float32))

    if use_healthy_residuals and y_train_idx is not None:
        hl_tr = HealthyBaselineResidualTransformer(healthy_value=0, random_state=RANDOM_STATE)
        hl_tr.fit(X_tr_base, y_train_idx[tr_idx])
        tr_blocks.append(hl_tr.transform(X_tr_base).to_numpy(dtype=np.float32))
        va_blocks.append(hl_tr.transform(X_va_base).to_numpy(dtype=np.float32))
        te_blocks.append(hl_tr.transform(X_test_df).to_numpy(dtype=np.float32))

    return np.hstack(tr_blocks), np.hstack(va_blocks), np.hstack(te_blocks)


def run_lgbm_cv(
    X_train_df: pd.DataFrame,
    y_train_idx: np.ndarray,
    X_test_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    train_meta: pd.DataFrame | None = None,
    test_meta: pd.DataFrame | None = None,
    group_norm_cols: list[str] | None = None,
    params: dict[str, Any] | None = None,
    model_name: str = "lgbm",
    use_healthy_residuals: bool = False,
    sample_weight: np.ndarray | None = None,
    noise_downweight: float | None = None,
) -> CVModelResult:
    """Train regularized multiclass LightGBM across canonical 5-fold Stratified CV."""
    n_classes = len(VALID_LABELS)
    oof_probs = np.zeros((len(X_train_df), n_classes), dtype=np.float64)
    test_probs = np.zeros((len(X_test_df), n_classes), dtype=np.float64)
    fold_scores: list[float] = []

    base_params: dict[str, Any] = {
        "objective": "multiclass",
        "num_class": n_classes,
        "n_estimators": 2000,
        "learning_rate": 0.035,
        "num_leaves": 47,
        "min_child_samples": 35,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "class_weight": "balanced",
        "n_jobs": -1,
        "verbose": -1,
    }
    if params:
        base_params.update(params)

    for fold_id, (tr_idx, va_idx) in enumerate(splits):
        X_tr, X_va, X_te = _prepare_fold_matrices(
            X_train_df,
            X_test_df,
            tr_idx,
            va_idx,
            train_meta=train_meta,
            test_meta=test_meta,
            group_norm_cols=group_norm_cols,
            y_train_idx=y_train_idx,
            use_healthy_residuals=use_healthy_residuals,
        )
        fold_params = dict(base_params)
        fold_params["random_state"] = RANDOM_STATE + fold_id
        model = lgb.LGBMClassifier(**fold_params)
        fit_kw: dict[str, Any] = {
            "eval_set": [(X_va, y_train_idx[va_idx])],
            "callbacks": [lgb.early_stopping(stopping_rounds=80, verbose=False)],
        }
        if noise_downweight is not None:
            nw, _ = compute_infold_noise_weights(
                X_tr,
                y_train_idx[tr_idx],
                n_classes=n_classes,
                downweight_val=noise_downweight,
                random_state=RANDOM_STATE + fold_id,
            )
            fit_kw["sample_weight"] = nw if sample_weight is None else nw * sample_weight[tr_idx]
        elif sample_weight is not None:
            fit_kw["sample_weight"] = sample_weight[tr_idx]
        model.fit(X_tr, y_train_idx[tr_idx], **fit_kw)
        va_p = model.predict_proba(X_va)
        oof_probs[va_idx] = va_p
        test_probs += model.predict_proba(X_te) / len(splits)
        fold_f1, _ = compute_metrics(y_train_idx[va_idx], va_p)
        fold_scores.append(fold_f1)

    macro, per_cls = compute_metrics(y_train_idx, oof_probs)
    return CVModelResult(
        name=model_name,
        oof_probs=oof_probs,
        test_probs=test_probs,
        oof_macro_f1=macro,
        per_class_f1=per_cls,
        fold_scores=fold_scores,
    )


def run_xgb_cv(
    X_train_df: pd.DataFrame,
    y_train_idx: np.ndarray,
    X_test_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    train_meta: pd.DataFrame | None = None,
    test_meta: pd.DataFrame | None = None,
    group_norm_cols: list[str] | None = None,
    params: dict[str, Any] | None = None,
    model_name: str = "xgboost",
) -> CVModelResult:
    """Train regularized multiclass XGBoost (hist) across canonical 5-fold Stratified CV."""
    n_classes = len(VALID_LABELS)
    oof_probs = np.zeros((len(X_train_df), n_classes), dtype=np.float64)
    test_probs = np.zeros((len(X_test_df), n_classes), dtype=np.float64)
    fold_scores: list[float] = []

    base_params: dict[str, Any] = {
        "objective": "multi:softprob",
        "num_class": n_classes,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "n_estimators": 2000,
        "learning_rate": 0.035,
        "max_depth": 6,
        "min_child_weight": 10,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
        "early_stopping_rounds": 80,
        "n_jobs": -1,
    }
    if params:
        base_params.update(params)

    for fold_id, (tr_idx, va_idx) in enumerate(splits):
        X_tr, X_va, X_te = _prepare_fold_matrices(
            X_train_df,
            X_test_df,
            tr_idx,
            va_idx,
            train_meta=train_meta,
            test_meta=test_meta,
            group_norm_cols=group_norm_cols,
        )
        # Inverse-frequency sample weights fitted strictly inside training fold
        counts = np.bincount(y_train_idx[tr_idx], minlength=n_classes).astype(np.float64)
        cls_w = len(tr_idx) / (n_classes * np.maximum(counts, 1.0))
        sample_w = cls_w[y_train_idx[tr_idx]]

        fold_params = dict(base_params)
        fold_params["random_state"] = RANDOM_STATE + fold_id
        model = xgb.XGBClassifier(**fold_params)
        model.fit(
            X_tr,
            y_train_idx[tr_idx],
            sample_weight=sample_w,
            eval_set=[(X_va, y_train_idx[va_idx])],
            verbose=False,
        )
        va_p = model.predict_proba(X_va)
        oof_probs[va_idx] = va_p
        test_probs += model.predict_proba(X_te) / len(splits)
        fold_f1, _ = compute_metrics(y_train_idx[va_idx], va_p)
        fold_scores.append(fold_f1)

    macro, per_cls = compute_metrics(y_train_idx, oof_probs)
    return CVModelResult(
        name=model_name,
        oof_probs=oof_probs,
        test_probs=test_probs,
        oof_macro_f1=macro,
        per_class_f1=per_cls,
        fold_scores=fold_scores,
    )


def run_catboost_cv(
    X_train_df: pd.DataFrame,
    y_train_idx: np.ndarray,
    X_test_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    train_meta: pd.DataFrame | None = None,
    test_meta: pd.DataFrame | None = None,
    group_norm_cols: list[str] | None = None,
    params: dict[str, Any] | None = None,
    model_name: str = "catboost",
) -> CVModelResult:
    """Train regularized multiclass CatBoost across canonical 5-fold Stratified CV."""
    n_classes = len(VALID_LABELS)
    oof_probs = np.zeros((len(X_train_df), n_classes), dtype=np.float64)
    test_probs = np.zeros((len(X_test_df), n_classes), dtype=np.float64)
    fold_scores: list[float] = []

    base_params: dict[str, Any] = {
        "loss_function": "MultiClass",
        "eval_metric": "MultiClass",
        "iterations": 2200,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 6.0,
        "auto_class_weights": "Balanced",
        "early_stopping_rounds": 100,
        "thread_count": -1,
        "train_dir": str(ARTIFACTS_DIR / "catboost_info"),
        "verbose": False,
    }
    if params:
        base_params.update(params)

    for fold_id, (tr_idx, va_idx) in enumerate(splits):
        X_tr, X_va, X_te = _prepare_fold_matrices(
            X_train_df,
            X_test_df,
            tr_idx,
            va_idx,
            train_meta=train_meta,
            test_meta=test_meta,
            group_norm_cols=group_norm_cols,
        )
        fold_params = dict(base_params)
        fold_params["random_seed"] = RANDOM_STATE + fold_id
        model = CatBoostClassifier(**fold_params)
        model.fit(
            X_tr,
            y_train_idx[tr_idx],
            eval_set=(X_va, y_train_idx[va_idx]),
            use_best_model=True,
        )
        va_p = model.predict_proba(X_va)
        oof_probs[va_idx] = va_p
        test_probs += model.predict_proba(X_te) / len(splits)
        fold_f1, _ = compute_metrics(y_train_idx[va_idx], va_p)
        fold_scores.append(fold_f1)

    macro, per_cls = compute_metrics(y_train_idx, oof_probs)
    return CVModelResult(
        name=model_name,
        oof_probs=oof_probs,
        test_probs=test_probs,
        oof_macro_f1=macro,
        per_class_f1=per_cls,
        fold_scores=fold_scores,
    )
