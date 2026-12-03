"""Unit tests for adversarial validation and stratified CV fold-balance checks."""

from __future__ import annotations

import pandas as pd

from hack4hack.config import CURATED_TEST_FILE, CURATED_TRAIN_FILE, VALID_LABELS
from hack4hack.cv_audit import run_adversarial_validation, verify_stratified_fold_balance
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
