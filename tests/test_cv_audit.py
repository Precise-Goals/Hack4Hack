"""Unit tests for adversarial validation and stratified CV fold-balance checks."""

from __future__ import annotations

import pandas as pd

from hack4hack.config import CURATED_TEST_FILE, CURATED_TRAIN_FILE, VALID_LABELS
from hack4hack.cv import get_cv_splits
from hack4hack.cv_audit import run_adversarial_validation, verify_stratified_fold_balance
from hack4hack.cv_utils import evaluate_oof_folds, record_v2_iteration
from hack4hack.data import load_machines


def test_stratified_5_and_10_fold_balance() -> None:
    label_to_idx = {lbl: idx for idx, lbl in enumerate(VALID_LABELS)}
    y_idx = load_machines("train")["label"].map(label_to_idx).to_numpy()
    for k in (5, 10):
        res = verify_stratified_fold_balance(y_idx, n_splits=k)
        assert res["n_splits"] == k
        assert res["max_class_proportion_diff"] < 0.002


def test_adversarial_validation_no_covariate_shift() -> None:
    tr = pd.read_csv(CURATED_TRAIN_FILE)
    te = pd.read_csv(CURATED_TEST_FILE)
    feat_cols = [c for c in te.columns if c != "id"]
    adv = run_adversarial_validation(tr, te, feat_cols, n_splits=5)
    assert 0.45 <= adv["oof_auc"] <= 0.55, f"Unexpected train-vs-test AUC: {adv['oof_auc']}"


def test_cv_utils_fold_metrics_and_logging(tmp_path) -> None:
    import numpy as np

    rng = np.random.default_rng(7)
    y = np.tile(np.arange(len(VALID_LABELS)), 20)
    splits = get_cv_splits(y, n_splits=5, random_state=42)
    probs = np.full((len(y), len(VALID_LABELS)), 0.05, dtype=np.float64)
    probs[np.arange(len(y)), y] = 0.80
    probs += rng.uniform(0.0, 0.01, size=probs.shape)
    probs /= probs.sum(axis=1, keepdims=True)

    m = evaluate_oof_folds(y, probs, splits)
    assert m.oof_macro_f1 > 0.99
    assert abs(m.penalized_score - (m.fold_f1_mean - 0.15 * m.fold_f1_std)) < 1e-9

    jpath = tmp_path / "eval_v2.json"
    lpath = tmp_path / "EVAL_LOG.md"
    lpath.write_text("# Log\n- `iter_1_baseline`\n", encoding="utf-8")
    record_v2_iteration(
        iter_id="iter_test",
        name="Test Iteration",
        models_dict={"m1": m.oof_macro_f1},
        oof_probs=probs,
        y_true_idx=y,
        splits=splits,
        notes="unit test",
        json_path=jpath,
        log_path=lpath,
    )
    assert jpath.is_file()
    assert "iter_test" in lpath.read_text(encoding="utf-8")
