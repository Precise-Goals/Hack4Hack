"""Level-2 probability/log-odds stacking and Nested-CV Macro-F1 post-processing."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from hack4hack.config import ARTIFACTS_DIR, VALID_LABELS
from hack4hack.cv_utils import FoldEvalMetrics, evaluate_oof_folds
from hack4hack.ensemble import blend_probabilities, optimize_blend_weights, optimize_class_multipliers

MODEL_SPECS: tuple[tuple[str, str], ...] = (
    ("lgbm_5fold_5seed", "iter15_lgbm_s4_5seed"),
    ("xgb_5fold_5seed", "iter17_xgb_s4_5seed"),
    ("catboost_5fold_5seed", "iter18_catboost_5seed"),
    ("tabular_resmlp_5seed", "iter19_tab_resmlp_5seed"),
    ("order_resnet_3seed", "iter21_order_resnet_3seed"),
    ("xgb_10fold_3seed", "iter22_xgb_10fold"),
    ("lgbm_10fold_3seed", "iter22_lgbm_10fold"),
)


def load_v2_model_predictions() -> tuple[list[str], list[np.ndarray], list[np.ndarray]]:
    """Load OOF and test probability matrices for all 7 V2 models."""
    names: list[str] = []
    oofs: list[np.ndarray] = []
    tests: list[np.ndarray] = []
    for name, prefix in MODEL_SPECS:
        oof = np.load(ARTIFACTS_DIR / f"{prefix}_oof.npy").astype(np.float64)
        te = np.load(ARTIFACTS_DIR / f"{prefix}_test.npy").astype(np.float64)
        oof = np.clip(oof, 1e-7, 1.0)
        oof /= oof.sum(axis=1, keepdims=True)
        te = np.clip(te, 1e-7, 1.0)
        te /= te.sum(axis=1, keepdims=True)
        names.append(name)
        oofs.append(oof)
        tests.append(te)
    return names, oofs, tests


def blend_log_probabilities(prob_list: Sequence[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Geometric / log-odds weighted blend followed by row-wise softmax normalization."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    log_acc = np.zeros_like(prob_list[0], dtype=np.float64)
    for wi, p in zip(w, prob_list, strict=True):
        log_acc += wi * np.log(np.clip(p, 1e-7, 1.0))
    log_acc -= np.max(log_acc, axis=1, keepdims=True)
    ex = np.exp(log_acc)
    return ex / np.sum(ex, axis=1, keepdims=True)


def optimize_log_blend_weights(
    oof_list: Sequence[np.ndarray],
    y_true_idx: np.ndarray,
    l2_uniform_reg: float = 1e-3,
) -> np.ndarray:
    """Fit non-negative convex weights for log-probability blend minimizing OOF log-loss."""
    n_models = len(oof_list)
    uniform = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    labels_list = list(range(oof_list[0].shape[1]))

    def obj(logits: np.ndarray) -> float:
        ex = np.exp(logits - np.max(logits))
        w = ex / np.sum(ex)
        pb = blend_log_probabilities(oof_list, w)
        loss = log_loss(y_true_idx, pb, labels=labels_list)
        reg = l2_uniform_reg * float(np.sum((w - uniform) ** 2))
        return float(loss + reg)

    res = minimize(obj, np.zeros(n_models, dtype=np.float64), method="BFGS")
    ex = np.exp(res.x - np.max(res.x))
    return ex / np.sum(ex)


def _stack_log_features(prob_list: Sequence[np.ndarray]) -> np.ndarray:
    return np.hstack([np.log(np.clip(p, 1e-6, 1.0)) for p in prob_list])


def run_nested_level2_comparison(
    names: list[str],
    oof_list: list[np.ndarray],
    test_list: list[np.ndarray],
    y_idx: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
) -> dict[str, object]:
    """Compare linear prob blend, log-prob blend, and Logistic meta-stacker strictly in Nested CV."""
    n_samples, n_classes = oof_list[0].shape
    oof_lin = np.zeros((n_samples, n_classes), dtype=np.float64)
    oof_log = np.zeros((n_samples, n_classes), dtype=np.float64)
    oof_lr = np.zeros((n_samples, n_classes), dtype=np.float64)

    X_stack_all = _stack_log_features(oof_list)
    X_stack_test = _stack_log_features(test_list)
    test_lr = np.zeros((test_list[0].shape[0], n_classes), dtype=np.float64)

    for tr_idx, va_idx in splits:
        tr_o = [p[tr_idx] for p in oof_list]
        va_o = [p[va_idx] for p in oof_list]
        y_tr = y_idx[tr_idx]

        w_lin = optimize_blend_weights(tr_o, y_tr, l2_uniform_reg=1e-3)
        oof_lin[va_idx] = blend_probabilities(va_o, w_lin)

        w_log = optimize_log_blend_weights(tr_o, y_tr, l2_uniform_reg=1e-3)
        oof_log[va_idx] = blend_log_probabilities(va_o, w_log)

        meta_clf = LogisticRegression(C=0.25, max_iter=2000, random_state=42)
        meta_clf.fit(X_stack_all[tr_idx], y_tr)
        oof_lr[va_idx] = meta_clf.predict_proba(X_stack_all[va_idx])
        test_lr += meta_clf.predict_proba(X_stack_test) / len(splits)

    m_lin = evaluate_oof_folds(y_idx, oof_lin, splits)
    m_log = evaluate_oof_folds(y_idx, oof_log, splits)
    m_lr = evaluate_oof_folds(y_idx, oof_lr, splits)

    w_lin_full = optimize_blend_weights(oof_list, y_idx, l2_uniform_reg=1e-3)
    w_log_full = optimize_log_blend_weights(oof_list, y_idx, l2_uniform_reg=1e-3)
    test_lin = blend_probabilities(test_list, w_lin_full)
    test_log = blend_log_probabilities(test_list, w_log_full)

    candidates = [
        ("linear_prob_blend", m_lin, oof_lin, test_lin, w_lin_full),
        ("log_prob_blend", m_log, oof_log, test_log, w_log_full),
        ("logistic_meta_stack", m_lr, oof_lr, test_lr, np.full(len(names), 1.0 / len(names))),
    ]
    best_name, best_m, best_oof, best_test, best_w = max(candidates, key=lambda x: x[1].penalized_score)

    return {
        "best_method": best_name,
        "best_metrics": best_m,
        "best_oof": best_oof,
        "best_test": best_test,
        "best_weights": {n: round(float(w), 6) for n, w in zip(names, best_w, strict=True)},
        "method_scores": {
            "linear_prob_blend": m_lin.oof_macro_f1,
            "log_prob_blend": m_log.oof_macro_f1,
            "logistic_meta_stack": m_lr.oof_macro_f1,
        },
        "method_penalized": {
            "linear_prob_blend": m_lin.penalized_score,
            "log_prob_blend": m_log.penalized_score,
            "logistic_meta_stack": m_lr.penalized_score,
        },
    }


def optimize_multipliers_nelder_mead(
    probs: np.ndarray,
    y_true_idx: np.ndarray,
    prior_reg: float = 2e-4,
) -> np.ndarray:
    """Optimize class multipliers via Nelder-Mead with L2 shrinkage toward uniform 1.0."""
    n_classes = probs.shape[1]
    labels_list = list(range(n_classes))
    from sklearn.metrics import f1_score

    def obj(free_log_w: np.ndarray) -> float:
        w = np.ones(n_classes, dtype=np.float64)
        w[1:] = np.exp(np.clip(free_log_w, -0.5, 0.5))
        preds = np.argmax(probs * w[None, :], axis=1)
        f1 = float(f1_score(y_true_idx, preds, labels=labels_list, average="macro"))
        reg = prior_reg * float(np.sum((w - 1.0) ** 2))
        return -(f1 - reg)

    res = minimize(obj, np.zeros(n_classes - 1, dtype=np.float64), method="Nelder-Mead", options={"maxiter": 400})
    w_opt = np.ones(n_classes, dtype=np.float64)
    w_opt[1:] = np.exp(np.clip(res.x, -0.5, 0.5))
    w_opt /= np.mean(w_opt)
    return w_opt


def benchmark_postprocessing_nested_cv(
    oof_probs: np.ndarray,
    y_idx: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
) -> dict[str, object]:
    """Compare uncalibrated, coordinate-ascent, and Nelder-Mead multipliers strictly inside Nested CV."""
    n_samples, n_classes = oof_probs.shape
    pred_uncal = np.argmax(oof_probs, axis=1)
    pred_coord = np.zeros(n_samples, dtype=np.int64)
    pred_nm = np.zeros(n_samples, dtype=np.int64)

    for tr_idx, va_idx in splits:
        p_tr, y_tr = oof_probs[tr_idx], y_idx[tr_idx]
        p_va = oof_probs[va_idx]

        w_coord = optimize_class_multipliers(p_tr, y_tr)
        pred_coord[va_idx] = np.argmax(p_va * w_coord[None, :], axis=1)

        w_nm = optimize_multipliers_nelder_mead(p_tr, y_tr)
        pred_nm[va_idx] = np.argmax(p_va * w_nm[None, :], axis=1)

    from sklearn.metrics import f1_score

    labels_list = list(range(n_classes))
    f1_uncal = float(f1_score(y_idx, pred_uncal, labels=labels_list, average="macro"))
    f1_coord = float(f1_score(y_idx, pred_coord, labels=labels_list, average="macro"))
    f1_nm = float(f1_score(y_idx, pred_nm, labels=labels_list, average="macro"))

    w_coord_full = optimize_class_multipliers(oof_probs, y_idx)
    w_nm_full = optimize_multipliers_nelder_mead(oof_probs, y_idx)

    best_name = "uncalibrated"
    best_w = np.ones(n_classes, dtype=np.float64)
    best_nested_f1 = f1_uncal
    if f1_coord > best_nested_f1:
        best_nested_f1 = f1_coord
        best_name = "coordinate_ascent"
        best_w = w_coord_full
    if f1_nm > best_nested_f1:
        best_nested_f1 = f1_nm
        best_name = "nelder_mead"
        best_w = w_nm_full

    return {
        "best_postproc": best_name,
        "best_nested_f1": best_nested_f1,
        "scores": {
            "uncalibrated": f1_uncal,
            "coordinate_ascent": f1_coord,
            "nelder_mead": f1_nm,
        },
        "class_multipliers": {lbl: round(float(w), 6) for lbl, w in zip(VALID_LABELS, best_w, strict=True)},
        "weights_arr": best_w,
    }
