"""OOF probability blending, Macro-F1 class-prior calibration, and nested OOF validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import log_loss

from hack4hack.models_tabular import compute_metrics


@dataclass
class EnsembleSummary:
    """Results from nested OOF validation and full-OOF ensemble calibration."""

    model_names: list[str]
    alpha_weights: np.ndarray
    class_multipliers: np.ndarray
    nested_oof_macro_f1: float
    nested_oof_uncalibrated_macro_f1: float
    nested_oof_per_class_f1: dict[str, float]
    full_oof_macro_f1: float
    full_oof_per_class_f1: dict[str, float]
    oof_blend_probs: np.ndarray
    test_blend_probs: np.ndarray


def blend_probabilities(prob_list: Sequence[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Compute convex linear blend of model probability matrices."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    out = np.zeros_like(prob_list[0], dtype=np.float64)
    for wi, p in zip(w, prob_list, strict=True):
        out += wi * p
    return out


def optimize_blend_weights(
    oof_list: Sequence[np.ndarray],
    y_true_idx: np.ndarray,
    l2_uniform_reg: float = 1e-3,
) -> np.ndarray:
    """Fit non-negative convex ensemble weights minimizing OOF multiclass log-loss."""
    n_models = len(oof_list)
    if n_models == 1:
        return np.array([1.0], dtype=np.float64)

    clipped = [np.clip(p.astype(np.float64), 1e-7, 1.0 - 1e-7) for p in oof_list]
    uniform = np.full(n_models, 1.0 / n_models, dtype=np.float64)

    def objective(logits: np.ndarray) -> float:
        ex = np.exp(logits - np.max(logits))
        w = ex / np.sum(ex)
        p_blend = blend_probabilities(clipped, w)
        p_blend = p_blend / np.sum(p_blend, axis=1, keepdims=True)
        loss = log_loss(y_true_idx, p_blend, labels=list(range(p_blend.shape[1])))
        reg = l2_uniform_reg * float(np.sum((w - uniform) ** 2))
        return float(loss + reg)

    res = minimize(objective, np.zeros(n_models, dtype=np.float64), method="BFGS")
    ex = np.exp(res.x - np.max(res.x))
    w_opt = ex / np.sum(ex)
    return w_opt


def optimize_class_multipliers(
    probs: np.ndarray,
    y_true_idx: np.ndarray,
    n_passes: int = 3,
    grid_min: float = 0.70,
    grid_max: float = 1.35,
    grid_steps: int = 53,
    prior_reg: float = 1e-4,
) -> np.ndarray:
    """Coordinate-ascent optimization of class multipliers w_c maximizing Macro-F1."""
    n_classes = probs.shape[1]
    w = np.ones(n_classes, dtype=np.float64)
    grid = np.linspace(grid_min, grid_max, grid_steps)

    best_score, _ = compute_metrics(y_true_idx, probs, class_weights=w)
    best_obj = best_score

    for _ in range(n_passes):
        for c in range(1, n_classes):  # anchor class 0 at 1.0 for scale identifiability
            best_wc = w[c]
            for cand in grid:
                w_try = w.copy()
                w_try[c] = cand
                f1_val, _ = compute_metrics(y_true_idx, probs, class_weights=w_try)
                obj = f1_val - prior_reg * float(np.sum((w_try - 1.0) ** 2))
                if obj > best_obj + 1e-9:
                    best_obj = obj
                    best_wc = cand
            w[c] = best_wc

    # Normalize mean multiplier to 1.0 for readability
    w = w / np.mean(w)
    return w


def nested_oof_validate_and_fit(
    model_names: list[str],
    oof_list: list[np.ndarray],
    test_list: list[np.ndarray],
    y_true_idx: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
) -> EnsembleSummary:
    """Validate blend weights and class multipliers strictly via nested OOF CV before full fit."""
    n_samples, n_classes = oof_list[0].shape
    nested_uncal_oof = np.zeros((n_samples, n_classes), dtype=np.float64)
    nested_cal_preds = np.zeros(n_samples, dtype=np.int64)

    for tr_idx, va_idx in splits:
        tr_oofs = [p[tr_idx] for p in oof_list]
        va_oofs = [p[va_idx] for p in oof_list]
        y_tr = y_true_idx[tr_idx]

        alpha_fold = optimize_blend_weights(tr_oofs, y_tr)
        tr_blend = blend_probabilities(tr_oofs, alpha_fold)
        va_blend = blend_probabilities(va_oofs, alpha_fold)
        w_fold = optimize_class_multipliers(tr_blend, y_tr)

        nested_uncal_oof[va_idx] = va_blend
        nested_cal_preds[va_idx] = np.argmax(va_blend * w_fold[None, :], axis=1)

    # Evaluate calibrated nested OOF predictions directly
    from sklearn.metrics import f1_score
    from hack4hack.config import VALID_LABELS

    nested_cal_f1 = float(
        f1_score(y_true_idx, nested_cal_preds, labels=list(range(n_classes)), average="macro")
    )
    nested_cal_per_arr = f1_score(y_true_idx, nested_cal_preds, labels=list(range(n_classes)), average=None)
    nested_uncal_f1, nested_uncal_per_cls = compute_metrics(y_true_idx, nested_uncal_oof)

    # Fit final ensemble weights & class multipliers on full OOF
    alpha_full = optimize_blend_weights(oof_list, y_true_idx)
    full_oof_blend = blend_probabilities(oof_list, alpha_full)
    full_test_blend = blend_probabilities(test_list, alpha_full)
    w_full = optimize_class_multipliers(full_oof_blend, y_true_idx)

    # Use calibrated multipliers only if nested OOF validates improvement
    if nested_cal_f1 >= nested_uncal_f1:
        final_w = w_full
        chosen_nested_f1 = nested_cal_f1
        chosen_nested_per = {lbl: float(nested_cal_per_arr[i]) for i, lbl in enumerate(VALID_LABELS)}
    else:
        final_w = np.ones(n_classes, dtype=np.float64)
        chosen_nested_f1 = nested_uncal_f1
        chosen_nested_per = nested_uncal_per_cls

    full_oof_f1, full_per_cls = compute_metrics(y_true_idx, full_oof_blend, class_weights=final_w)

    return EnsembleSummary(
        model_names=model_names,
        alpha_weights=alpha_full,
        class_multipliers=final_w,
        nested_oof_macro_f1=chosen_nested_f1,
        nested_oof_uncalibrated_macro_f1=nested_uncal_f1,
        nested_oof_per_class_f1=chosen_nested_per,
        full_oof_macro_f1=full_oof_f1,
        full_oof_per_class_f1=full_per_cls,
        oof_blend_probs=full_oof_blend,
        test_blend_probs=full_test_blend,
    )
