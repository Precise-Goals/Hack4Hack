"""Unit tests for V2 PyTorch TabularResMLP and neural CV invariants."""

from __future__ import annotations

import numpy as np

from hack4hack.config import VALID_LABELS
from hack4hack.cv import get_cv_splits
from hack4hack.models_mlp import run_tabular_resmlp_cv


def test_tabular_resmlp_cv_smoke_and_probability_invariants() -> None:
    rng = np.random.default_rng(77)
    n_classes = len(VALID_LABELS)
    n_per = 35
    X_parts, y_parts = [], []
    for c in range(n_classes):
        mu = np.zeros(12, dtype=np.float32)
        mu[c] = 3.5
        X_parts.append(rng.normal(loc=mu, scale=0.6, size=(n_per, 12)).astype(np.float32))
        y_parts.append(np.full(n_per, c, dtype=np.int64))
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    X_te = rng.normal(size=(25, 12)).astype(np.float32)

    splits = get_cv_splits(y, n_splits=3, random_state=42)
    fold_mats = [(X[tr], X[va], X_te) for tr, va in splits]

    oof, test_p, metrics = run_tabular_resmlp_cv(
        fold_mats, splits, y, seeds=(42, 43), epochs=8, batch_size=32, hidden_dim=64
    )
    assert oof.shape == (len(y), n_classes)
    assert test_p.shape == (len(X_te), n_classes)
    assert np.allclose(oof.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(test_p.sum(axis=1), 1.0, atol=1e-5)
    assert metrics.oof_macro_f1 > 0.85
