"""Unit tests for staged Optuna multi-seed optimization."""

from __future__ import annotations

import numpy as np

from hack4hack.config import VALID_LABELS
from hack4hack.cv import get_cv_splits
from hack4hack.tuning_optuna import tune_lgbm_stage1_2, tune_lgbm_stage3_4


def test_staged_optuna_lgbm_smoke() -> None:
    """Smoke test Stage 1->2->3->4 Optuna pipeline with 2 trials and 2 seeds on synthetic data."""
    rng = np.random.default_rng(123)
    n_classes = len(VALID_LABELS)
    n_per = 45
    X_parts, y_parts = [], []
    for c in range(n_classes):
        mu = np.zeros(8, dtype=np.float32)
        mu[c] = 3.0
        X_parts.append(rng.normal(loc=mu, scale=0.8, size=(n_per, 8)).astype(np.float32))
        y_parts.append(np.full(n_per, c, dtype=np.int64))
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    X_te = rng.normal(size=(30, 8)).astype(np.float32)

    splits = get_cv_splits(y, n_splits=3, random_state=42)
    fold_mats = [(X[tr], X[va], X_te) for tr, va in splits]

    res12 = tune_lgbm_stage1_2(fold_mats, splits, y, n_trials=2, seeds=(42, 43))
    assert 0.0 <= res12["stage2"]["oof_macro_f1"] <= 1.0
    assert res12["oof_probs"].shape == (len(y), n_classes)

    res34 = tune_lgbm_stage3_4(
        fold_mats,
        splits,
        y,
        stage2_params=res12["best_params"],
        n_trials=2,
        search_seeds=(42, 43),
        final_seeds=(42, 43),
    )
    assert res34["stage4"]["final_params"]["learning_rate"] == 0.01
    assert res34["test_probs"].shape == (len(X_te), n_classes)
    assert np.allclose(res34["oof_probs"].sum(axis=1), 1.0, atol=1e-5)
