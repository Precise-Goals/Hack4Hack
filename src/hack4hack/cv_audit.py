"""Adversarial validation and stratified CV split balance auditing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from hack4hack.config import (
    CURATED_TEST_FILE,
    CURATED_TRAIN_FILE,
    N_SPLITS,
    RANDOM_STATE,
    REPORTS_DIR,
    VALID_LABELS,
)
from hack4hack.cv import get_cv_splits
from hack4hack.data import load_machines


def run_adversarial_validation(
    train_feat_df: pd.DataFrame,
    test_feat_df: pd.DataFrame,
    feature_cols: list[str],
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run strictly in-fold LightGBM adversarial validation (train=0 vs test=1)."""
    X_tr = train_feat_df[feature_cols].to_numpy(dtype=np.float32)
    X_te = test_feat_df[feature_cols].to_numpy(dtype=np.float32)
    X_all = np.vstack([X_tr, X_te])
    y_adv = np.concatenate(
        [np.zeros(len(X_tr), dtype=np.int64), np.ones(len(X_te), dtype=np.int64)]
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(len(X_all), dtype=np.float64)
    fold_aucs: list[float] = []
    importances = np.zeros(len(feature_cols), dtype=np.float64)

    for fold_idx, (tr_i, va_i) in enumerate(skf.split(X_all, y_adv)):
        clf = LGBMClassifier(
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=random_state + fold_idx,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(X_all[tr_i], y_adv[tr_i])
        p_va = clf.predict_proba(X_all[va_i])[:, 1]
        oof_probs[va_i] = p_va
        fold_aucs.append(float(roc_auc_score(y_adv[va_i], p_va)))
        importances += clf.feature_importances_.astype(np.float64) / n_splits

    oof_auc = float(roc_auc_score(y_adv, oof_probs))
    top_idx = np.argsort(-importances)[:10]
    top_drift_features = [
        {"feature": feature_cols[i], "gain_importance": round(float(importances[i]), 2)}
        for i in top_idx
    ]
    return {
        "oof_auc": oof_auc,
        "fold_aucs": fold_aucs,
        "fold_auc_std": float(np.std(fold_aucs)),
        "top_drift_features": top_drift_features,
    }


def verify_stratified_fold_balance(
    y_idx: np.ndarray,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Verify exact class-proportion stratification across CV folds."""
    splits = get_cv_splits(y_idx, n_splits=n_splits, random_state=random_state)
    global_props = np.bincount(y_idx, minlength=len(VALID_LABELS)) / float(len(y_idx))

    max_prop_diff = 0.0
    fold_counts: list[dict[str, int]] = []
    for _, va_idx in splits:
        cnts = np.bincount(y_idx[va_idx], minlength=len(VALID_LABELS))
        props = cnts / float(len(va_idx))
        max_prop_diff = max(max_prop_diff, float(np.max(np.abs(props - global_props))))
        fold_counts.append({lbl: int(cnts[i]) for i, lbl in enumerate(VALID_LABELS)})

    return {
        "n_splits": n_splits,
        "max_class_proportion_diff": max_prop_diff,
        "fold_counts": fold_counts,
    }


def main() -> None:
    train_cur = pd.read_csv(CURATED_TRAIN_FILE)
    test_cur = pd.read_csv(CURATED_TEST_FILE)
    feature_cols = [c for c in test_cur.columns if c != "id"]

    train_meta = load_machines("train")
    label_to_idx = {lbl: idx for idx, lbl in enumerate(VALID_LABELS)}
    y_idx = train_meta["label"].map(label_to_idx).to_numpy(dtype=np.int64)

    adv = run_adversarial_validation(train_cur, test_cur, feature_cols)
    bal_5 = verify_stratified_fold_balance(y_idx, n_splits=5)
    bal_10 = verify_stratified_fold_balance(y_idx, n_splits=10)

    out = {
        "adversarial_validation": adv,
        "stratified_5fold": bal_5,
        "stratified_10fold": bal_10,
    }
    out_path = REPORTS_DIR / "cv_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Adversarial OOF AUC: {adv['oof_auc']:.5f} (std={adv['fold_auc_std']:.5f})")
    print(f"5-fold max class prop diff: {bal_5['max_class_proportion_diff']:.6f}")
    print(f"10-fold max class prop diff: {bal_10['max_class_proportion_diff']:.6f}")


if __name__ == "__main__":
    main()
