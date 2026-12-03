"""Staged Optuna Bayesian hyperparameter optimization with MedianPruner and multi-seed variance penalty."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import optuna
import xgboost as xgb
from catboost import CatBoostClassifier

from hack4hack.config import ARTIFACTS_DIR, RANDOM_STATE, REPORTS_DIR, VALID_LABELS
from hack4hack.cv_utils import DEFAULT_STD_PENALTY, evaluate_oof_folds

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", message=".*The argument 'eval_set' is deprecated.*")
warnings.filterwarnings("ignore", message=".*Falling back to prediction using DMatrix.*")


def _eval_lgbm_multi_seed(
    fold_mats: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    y_idx: np.ndarray,
    params: dict[str, Any],
    seeds: Sequence[int],
    trial: optuna.Trial | None = None,
    stopping_rounds: int = 80,
) -> tuple[float, float, float, np.ndarray, np.ndarray, list[int]]:
    """Run 5-fold LightGBM averaged across multiple seeds and return penalized CV score."""
    n_train = len(y_idx)
    n_test = fold_mats[0][2].shape[0]
    n_classes = len(VALID_LABELS)

    oof_accum = np.zeros((n_train, n_classes), dtype=np.float64)
    test_accum = np.zeros((n_test, n_classes), dtype=np.float64)
    best_iters: list[int] = []

    for s_idx, seed in enumerate(seeds):
        oof_s = np.zeros((n_train, n_classes), dtype=np.float64)
        test_s = np.zeros((n_test, n_classes), dtype=np.float64)
        for fold_id, ((X_tr, X_va, X_te), (tr_idx, va_idx)) in enumerate(
            zip(fold_mats, splits, strict=True)
        ):
            p = dict(params)
            p["random_state"] = int(seed) + fold_id
            model = lgb.LGBMClassifier(**p)
            model.fit(
                X_tr,
                y_idx[tr_idx],
                eval_set=[(X_va, y_idx[va_idx])],
                callbacks=[lgb.early_stopping(stopping_rounds=stopping_rounds, verbose=False)],
            )
            oof_s[va_idx] = model.predict_proba(X_va)
            test_s += model.predict_proba(X_te) / len(splits)
            best_iters.append(int(getattr(model, "best_iteration_", p.get("n_estimators", 500))))

        oof_accum += oof_s
        test_accum += test_s
        running_oof = oof_accum / float(s_idx + 1)
        m_running = evaluate_oof_folds(y_idx, running_oof, splits)
        if trial is not None:
            trial.report(m_running.penalized_score, step=s_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

    oof_avg = oof_accum / float(len(seeds))
    test_avg = test_accum / float(len(seeds))
    final_m = evaluate_oof_folds(y_idx, oof_avg, splits)
    return (
        final_m.penalized_score,
        final_m.oof_macro_f1,
        final_m.fold_f1_std,
        oof_avg,
        test_avg,
        best_iters,
    )


def tune_lgbm_stage1_2(
    fold_mats: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    y_idx: np.ndarray,
    n_trials: int = 16,
    seeds: Sequence[int] = (42, 1042, 2042),
) -> dict[str, Any]:
    """Stage 1 (lr=0.05 + early stopping) & Stage 2 (capacity Optuna TPE + MedianPruner)."""
    n_classes = len(VALID_LABELS)
    stage1_params: dict[str, Any] = {
        "objective": "multiclass",
        "num_class": n_classes,
        "n_estimators": 2500,
        "learning_rate": 0.05,
        "num_leaves": 47,
        "max_depth": -1,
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
    s1_pen, s1_oof_f1, s1_std, s1_oof, s1_test, s1_iters = _eval_lgbm_multi_seed(
        fold_mats, splits, y_idx, stage1_params, seeds=(RANDOM_STATE,)
    )

    def objective(trial: optuna.Trial) -> float:
        max_depth = trial.suggest_int("max_depth", 5, 11)
        num_leaves = trial.suggest_int("num_leaves", 20, min(110, 2**max_depth))
        min_child_samples = trial.suggest_int("min_child_samples", 15, 90)
        p = dict(
            stage1_params,
            max_depth=max_depth,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
        )
        pen, _, _, _, _, _ = _eval_lgbm_multi_seed(
            fold_mats, splits, y_idx, p, seeds=seeds, trial=trial
        )
        return pen

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
    )
    study.optimize(objective, n_trials=n_trials)

    best_cap = study.best_params
    best_params = dict(stage1_params, **best_cap)
    s2_pen, s2_oof_f1, s2_std, s2_oof, s2_test, s2_iters = _eval_lgbm_multi_seed(
        fold_mats, splits, y_idx, best_params, seeds=seeds
    )
    return {
        "stage1": {
            "oof_macro_f1": s1_oof_f1,
            "fold_std": s1_std,
            "penalized": s1_pen,
            "mean_best_iter": float(np.mean(s1_iters)),
        },
        "stage2": {
            "best_params": best_cap,
            "oof_macro_f1": s2_oof_f1,
            "fold_std": s2_std,
            "penalized": s2_pen,
            "mean_best_iter": float(np.mean(s2_iters)),
            "n_trials": n_trials,
            "n_pruned": len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]),
        },
        "best_params": best_params,
        "oof_probs": s2_oof,
        "test_probs": s2_test,
    }


def tune_lgbm_stage3_4(
    fold_mats: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    y_idx: np.ndarray,
    stage2_params: dict[str, Any],
    n_trials: int = 16,
    search_seeds: Sequence[int] = (42, 1042, 2042),
    final_seeds: Sequence[int] = (42, 1042, 2042, 3042, 4042),
) -> dict[str, Any]:
    """Stage 3 (regularization/subsampling Optuna) & Stage 4 (lr=0.01 + 5-seed final fit)."""

    def objective(trial: optuna.Trial) -> float:
        reg_params = {
            "subsample": trial.suggest_float("subsample", 0.65, 0.98),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.2, 12.0, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.15),
        }
        p = dict(stage2_params, **reg_params)
        pen, _, _, _, _, _ = _eval_lgbm_multi_seed(
            fold_mats, splits, y_idx, p, seeds=search_seeds, trial=trial
        )
        return pen

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE + 7),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
    )
    study.optimize(objective, n_trials=n_trials)

    best_reg = study.best_params
    stage3_params = dict(stage2_params, **best_reg)
    s3_pen, s3_oof_f1, s3_std, _, _, s3_iters = _eval_lgbm_multi_seed(
        fold_mats, splits, y_idx, stage3_params, seeds=search_seeds
    )

    # Stage 4: Lower learning rate (0.01) + 5-seed final averaging
    stage4_params = dict(stage3_params, learning_rate=0.01, n_estimators=6000)
    s4_pen, s4_oof_f1, s4_std, s4_oof, s4_test, s4_iters = _eval_lgbm_multi_seed(
        fold_mats,
        splits,
        y_idx,
        stage4_params,
        seeds=final_seeds,
        stopping_rounds=140,
    )
    return {
        "stage3": {
            "best_reg_params": best_reg,
            "oof_macro_f1": s3_oof_f1,
            "fold_std": s3_std,
            "penalized": s3_pen,
            "mean_best_iter": float(np.mean(s3_iters)),
            "n_trials": n_trials,
            "n_pruned": len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]),
        },
        "stage4": {
            "final_params": stage4_params,
            "oof_macro_f1": s4_oof_f1,
            "fold_std": s4_std,
            "penalized": s4_pen,
            "mean_best_iter": float(np.mean(s4_iters)),
            "n_seeds": len(final_seeds),
        },
        "oof_probs": s4_oof,
        "test_probs": s4_test,
    }


def _eval_xgb_multi_seed(
    fold_mats: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    y_idx: np.ndarray,
    params: dict[str, Any],
    seeds: Sequence[int],
    trial: optuna.Trial | None = None,
    stopping_rounds: int = 80,
) -> tuple[float, float, float, np.ndarray, np.ndarray, list[int]]:
    """Run 5-fold XGBoost (CUDA hist with CPU fallback) averaged across seeds."""
    n_train = len(y_idx)
    n_test = fold_mats[0][2].shape[0]
    n_classes = len(VALID_LABELS)

    oof_accum = np.zeros((n_train, n_classes), dtype=np.float64)
    test_accum = np.zeros((n_test, n_classes), dtype=np.float64)
    best_iters: list[int] = []

    for s_idx, seed in enumerate(seeds):
        oof_s = np.zeros((n_train, n_classes), dtype=np.float64)
        test_s = np.zeros((n_test, n_classes), dtype=np.float64)
        for fold_id, ((X_tr, X_va, X_te), (tr_idx, va_idx)) in enumerate(
            zip(fold_mats, splits, strict=True)
        ):
            counts = np.bincount(y_idx[tr_idx], minlength=n_classes).astype(np.float64)
            cls_w = len(tr_idx) / (n_classes * np.maximum(counts, 1.0))
            sample_w = cls_w[y_idx[tr_idx]]

            p = dict(params)
            p["random_state"] = int(seed) + fold_id
            p["early_stopping_rounds"] = stopping_rounds
            model = xgb.XGBClassifier(**p)
            model.fit(
                X_tr,
                y_idx[tr_idx],
                sample_weight=sample_w,
                eval_set=[(X_va, y_idx[va_idx])],
                verbose=False,
            )
            oof_s[va_idx] = model.predict_proba(X_va)
            test_s += model.predict_proba(X_te) / len(splits)
            best_iters.append(int(getattr(model, "best_iteration", p.get("n_estimators", 500))))

        oof_accum += oof_s
        test_accum += test_s
        running_oof = oof_accum / float(s_idx + 1)
        m_running = evaluate_oof_folds(y_idx, running_oof, splits)
        if trial is not None:
            trial.report(m_running.penalized_score, step=s_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

    oof_avg = oof_accum / float(len(seeds))
    test_avg = test_accum / float(len(seeds))
    final_m = evaluate_oof_folds(y_idx, oof_avg, splits)
    return (
        final_m.penalized_score,
        final_m.oof_macro_f1,
        final_m.fold_f1_std,
        oof_avg,
        test_avg,
        best_iters,
    )


def tune_xgb_stage1_2(
    fold_mats: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    y_idx: np.ndarray,
    n_trials: int = 16,
    seeds: Sequence[int] = (42, 1042, 2042),
    device: str = "cuda",
) -> dict[str, Any]:
    """XGBoost Stage 1 (lr=0.05 + early stopping) & Stage 2 Optuna capacity tuning."""
    n_classes = len(VALID_LABELS)
    stage1_params: dict[str, Any] = {
        "objective": "multi:softprob",
        "num_class": n_classes,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "device": device,
        "n_estimators": 2500,
        "learning_rate": 0.05,
        "max_depth": 6,
        "min_child_weight": 10.0,
        "max_bin": 256,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
        "n_jobs": -1,
    }
    s1_pen, s1_oof_f1, s1_std, _, _, s1_iters = _eval_xgb_multi_seed(
        fold_mats, splits, y_idx, stage1_params, seeds=(RANDOM_STATE,)
    )

    def objective(trial: optuna.Trial) -> float:
        cap = {
            "max_depth": trial.suggest_int("max_depth", 4, 9),
            "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 35.0, log=True),
            "max_bin": trial.suggest_categorical("max_bin", [128, 256, 512]),
        }
        p = dict(stage1_params, **cap)
        pen, _, _, _, _, _ = _eval_xgb_multi_seed(
            fold_mats, splits, y_idx, p, seeds=seeds, trial=trial
        )
        return pen

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE + 13),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
    )
    study.optimize(objective, n_trials=n_trials)

    best_cap = study.best_params
    best_params = dict(stage1_params, **best_cap)
    s2_pen, s2_oof_f1, s2_std, s2_oof, s2_test, s2_iters = _eval_xgb_multi_seed(
        fold_mats, splits, y_idx, best_params, seeds=seeds
    )
    return {
        "stage1": {
            "oof_macro_f1": s1_oof_f1,
            "fold_std": s1_std,
            "penalized": s1_pen,
            "mean_best_iter": float(np.mean(s1_iters)),
        },
        "stage2": {
            "best_params": best_cap,
            "oof_macro_f1": s2_oof_f1,
            "fold_std": s2_std,
            "penalized": s2_pen,
            "mean_best_iter": float(np.mean(s2_iters)),
            "n_trials": n_trials,
            "n_pruned": len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]),
        },
        "best_params": best_params,
        "oof_probs": s2_oof,
        "test_probs": s2_test,
    }


def tune_xgb_stage3_4(
    fold_mats: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    y_idx: np.ndarray,
    stage2_params: dict[str, Any],
    n_trials: int = 16,
    search_seeds: Sequence[int] = (42, 1042, 2042),
    final_seeds: Sequence[int] = (42, 1042, 2042, 3042, 4042),
) -> dict[str, Any]:
    """XGBoost Stage 3 (regularization/subsampling Optuna) & Stage 4 (lr=0.01 + 5-seed final fit)."""

    def objective(trial: optuna.Trial) -> float:
        reg_params = {
            "subsample": trial.suggest_float("subsample", 0.65, 0.98),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.3, 15.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 0.5),
        }
        p = dict(stage2_params, **reg_params)
        pen, _, _, _, _, _ = _eval_xgb_multi_seed(
            fold_mats, splits, y_idx, p, seeds=search_seeds, trial=trial
        )
        return pen

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE + 19),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
    )
    study.optimize(objective, n_trials=n_trials)

    best_reg = study.best_params
    stage3_params = dict(stage2_params, **best_reg)
    s3_pen, s3_oof_f1, s3_std, _, _, s3_iters = _eval_xgb_multi_seed(
        fold_mats, splits, y_idx, stage3_params, seeds=search_seeds
    )

    stage4_params = dict(stage3_params, learning_rate=0.01, n_estimators=6000)
    s4_pen, s4_oof_f1, s4_std, s4_oof, s4_test, s4_iters = _eval_xgb_multi_seed(
        fold_mats,
        splits,
        y_idx,
        stage4_params,
        seeds=final_seeds,
        stopping_rounds=140,
    )
    return {
        "stage3": {
            "best_reg_params": best_reg,
            "oof_macro_f1": s3_oof_f1,
            "fold_std": s3_std,
            "penalized": s3_pen,
            "mean_best_iter": float(np.mean(s3_iters)),
            "n_trials": n_trials,
            "n_pruned": len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]),
        },
        "stage4": {
            "final_params": stage4_params,
            "oof_macro_f1": s4_oof_f1,
            "fold_std": s4_std,
            "penalized": s4_pen,
            "mean_best_iter": float(np.mean(s4_iters)),
            "n_seeds": len(final_seeds),
        },
        "oof_probs": s4_oof,
        "test_probs": s4_test,
    }


def tune_catboost_staged(
    fold_mats: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    y_idx: np.ndarray,
    n_trials: int = 10,
    search_seeds: Sequence[int] = (42, 1042),
    final_seeds: Sequence[int] = (42, 1042, 2042, 3042, 4042),
) -> dict[str, Any]:
    """CatBoost staged tuning (lr=0.05 -> depth/l2/rsm Optuna -> lr=0.02 5-seed fit)."""
    n_classes = len(VALID_LABELS)
    n_train = len(y_idx)
    n_test = fold_mats[0][2].shape[0]

    def _run_cb(params: dict[str, Any], seeds: Sequence[int], trial: optuna.Trial | None = None):
        oof_accum = np.zeros((n_train, n_classes), dtype=np.float64)
        test_accum = np.zeros((n_test, n_classes), dtype=np.float64)
        for s_idx, seed in enumerate(seeds):
            oof_s = np.zeros((n_train, n_classes), dtype=np.float64)
            test_s = np.zeros((n_test, n_classes), dtype=np.float64)
            for fold_id, ((X_tr, X_va, X_te), (tr_idx, va_idx)) in enumerate(
                zip(fold_mats, splits, strict=True)
            ):
                p = dict(params, random_seed=int(seed) + fold_id)
                m = CatBoostClassifier(**p)
                m.fit(X_tr, y_idx[tr_idx], eval_set=(X_va, y_idx[va_idx]), use_best_model=True)
                oof_s[va_idx] = m.predict_proba(X_va)
                test_s += m.predict_proba(X_te) / len(splits)
            oof_accum += oof_s
            test_accum += test_s
            mr = evaluate_oof_folds(y_idx, oof_accum / float(s_idx + 1), splits)
            if trial is not None:
                trial.report(mr.penalized_score, step=s_idx)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        oof_avg = oof_accum / float(len(seeds))
        test_avg = test_accum / float(len(seeds))
        fm = evaluate_oof_folds(y_idx, oof_avg, splits)
        return fm.penalized_score, fm.oof_macro_f1, fm.fold_f1_std, oof_avg, test_avg

    base_cb: dict[str, Any] = {
        "loss_function": "MultiClass",
        "eval_metric": "MultiClass",
        "iterations": 3000,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 6.0,
        "bootstrap_type": "Bernoulli",
        "subsample": 0.85,
        "random_strength": 1.0,
        "auto_class_weights": "Balanced",
        "early_stopping_rounds": 100,
        "task_type": "GPU",
        "train_dir": str(ARTIFACTS_DIR / "catboost_info"),
        "verbose": False,
    }
    s1_pen, s1_f1, s1_std, _, _ = _run_cb(base_cb, seeds=(RANDOM_STATE,))

    def objective(trial: optuna.Trial) -> float:
        cand = {
            "depth": trial.suggest_int("depth", 5, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.5, 16.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 0.96),
            "random_strength": trial.suggest_float("random_strength", 0.3, 3.0),
        }
        pen, _, _, _, _ = _run_cb(dict(base_cb, **cand), seeds=search_seeds, trial=trial)
        return pen

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE + 29),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=0),
    )
    study.optimize(objective, n_trials=n_trials)

    best_cb = dict(base_cb, **study.best_params, learning_rate=0.02, iterations=4500, early_stopping_rounds=140)
    s4_pen, s4_f1, s4_std, s4_oof, s4_test = _run_cb(best_cb, seeds=final_seeds)
    return {
        "stage1": {"oof_macro_f1": s1_f1, "fold_std": s1_std, "penalized": s1_pen},
        "best_params": {k: v for k, v in best_cb.items() if k != "train_dir"},
        "stage4": {"oof_macro_f1": s4_f1, "fold_std": s4_std, "penalized": s4_pen, "n_seeds": len(final_seeds)},
        "oof_probs": s4_oof,
        "test_probs": s4_test,
    }
