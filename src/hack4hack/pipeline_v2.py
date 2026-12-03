"""Modular V2 pipeline steps for incremental evaluation and PR progression."""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from hack4hack.config import (
    ARTIFACTS_DIR,
    CURATED_TEST_FILE,
    CURATED_TRAIN_FILE,
    N_SPLITS,
    RANDOM_STATE,
    VALID_LABELS,
)
from hack4hack.cv import get_cv_splits
from hack4hack.cv_utils import record_v2_iteration
from hack4hack.data import load_all_raw, load_machines, save_curated_csv
from hack4hack.features import extract_features
from hack4hack.models_tabular import run_lgbm_cv, select_group_norm_columns

LABEL_TO_IDX: dict[str, int] = {lbl: idx for idx, lbl in enumerate(VALID_LABELS)}


def _load_curated_or_raise() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    tr_cur = pd.read_csv(CURATED_TRAIN_FILE)
    te_cur = pd.read_csv(CURATED_TEST_FILE)
    train_meta = load_machines("train")
    test_meta = load_machines("test")
    y_idx = train_meta["label"].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)
    return tr_cur, te_cur, train_meta, test_meta, y_idx


def step_curated_v2_bench() -> None:
    """PR #7: Regenerate curated train/test feature CSVs (V2 DSP) and benchmark baseline LightGBM."""
    t0 = time.perf_counter()
    X_train, train_df, X_test, test_df, bearings_df = load_all_raw(mmap_vibration=True)

    feat_tr = extract_features(X_train, train_df, bearings_df)
    feat_te = extract_features(X_test, test_df, bearings_df)

    curated_tr = pd.concat([train_df[["id"]].reset_index(drop=True), feat_tr.reset_index(drop=True), train_df[["label"]].reset_index(drop=True)], axis=1)
    curated_te = pd.concat([test_df[["id"]].reset_index(drop=True), feat_te.reset_index(drop=True)], axis=1)

    save_curated_csv(curated_tr, CURATED_TRAIN_FILE)
    save_curated_csv(curated_te, CURATED_TEST_FILE)

    y_idx = train_df["label"].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)
    splits = get_cv_splits(y_idx, n_splits=N_SPLITS, random_state=RANDOM_STATE)

    lgbm_params = {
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
    }
    res = run_lgbm_cv(feat_tr, y_idx, feat_te, splits, params=lgbm_params, model_name="v2_features_lgbm")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / "iter10_v2features_lgbm_oof.npy", res.oof_probs.astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter10_v2features_lgbm_test.npy", res.test_probs.astype(np.float32))

    m = record_v2_iteration(
        iter_id="iter_10_curated_csv_v2_bench",
        name=f"DSP V2 Curated Features ({feat_tr.shape[1]} cols) + Baseline LightGBM",
        models_dict={"v2_features_lgbm": res.oof_macro_f1},
        oof_probs=res.oof_probs,
        y_true_idx=y_idx,
        splits=splits,
        notes=(
            f"Regenerated {feat_tr.shape[1]}-feature curated CSVs in {time.perf_counter() - t0:.1f}s; "
            f"OOF={res.oof_macro_f1:.6f} vs V1 iter_2_physics_lgbm=0.963291."
        ),
    )
    print(f"V2 Features ({feat_tr.shape[1]} cols) LightGBM OOF={m.oof_macro_f1:.6f}, Fold={m.fold_f1_mean:.6f}+-{m.fold_f1_std:.6f}")
    print("Per-class F1:", {k: round(v, 5) for k, v in m.per_class_f1.items()})


def step_healthy_residuals() -> None:
    """PR #8: Benchmark strictly in-fold HealthyBaselineResidualTransformer + GroupStandardScaler V2."""
    t0 = time.perf_counter()
    tr_cur, te_cur, train_meta, test_meta, y_idx = _load_curated_or_raise()
    feat_cols = [c for c in te_cur.columns if c != "id"]
    X_tr_df = tr_cur[feat_cols]
    X_te_df = te_cur[feat_cols]
    splits = get_cv_splits(y_idx, n_splits=N_SPLITS, random_state=RANDOM_STATE)
    grp_cols = select_group_norm_columns(feat_cols)

    lgbm_params = {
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
    }
    res = run_lgbm_cv(
        X_tr_df,
        y_idx,
        X_te_df,
        splits,
        train_meta=train_meta,
        test_meta=test_meta,
        group_norm_cols=grp_cols,
        params=lgbm_params,
        model_name="v2_healthy_res_lgbm",
        use_healthy_residuals=True,
    )
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / "iter11_healthy_res_lgbm_oof.npy", res.oof_probs.astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter11_healthy_res_lgbm_test.npy", res.test_probs.astype(np.float32))

    m = record_v2_iteration(
        iter_id="iter_11_healthy_residuals",
        name="In-Fold HealthyBaselineResiduals + GroupStandardScaler + LightGBM",
        models_dict={"v2_healthy_res_lgbm": res.oof_macro_f1},
        oof_probs=res.oof_probs,
        y_true_idx=y_idx,
        splits=splits,
        notes=(
            f"Added strictly in-fold HealthyBaselineResidualTransformer (11 target residuals + z-scores) + "
            f"{len(grp_cols)} GroupStandardScaler features in {time.perf_counter() - t0:.1f}s."
        ),
    )
    print(f"HealthyResiduals LightGBM OOF={m.oof_macro_f1:.6f}, Fold={m.fold_f1_mean:.6f}+-{m.fold_f1_std:.6f}")
    print("Per-class F1:", {k: round(v, 5) for k, v in m.per_class_f1.items()})


def step_noise_reweighting() -> None:
    """PR #9: Benchmark strictly in-fold confident-learning noise sample reweighting."""
    from sklearn.metrics import log_loss

    t0 = time.perf_counter()
    tr_cur, te_cur, train_meta, test_meta, y_idx = _load_curated_or_raise()
    feat_cols = [c for c in te_cur.columns if c != "id"]
    X_tr_df = tr_cur[feat_cols]
    X_te_df = te_cur[feat_cols]
    splits = get_cv_splits(y_idx, n_splits=N_SPLITS, random_state=RANDOM_STATE)
    grp_cols = select_group_norm_columns(feat_cols)

    lgbm_params = {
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
    }

    best_dw = 0.25
    best_res = None
    scores_summary: dict[str, float] = {}
    for dw in (0.25, 0.10):
        res_dw = run_lgbm_cv(
            X_tr_df,
            y_idx,
            X_te_df,
            splits,
            train_meta=train_meta,
            test_meta=test_meta,
            group_norm_cols=grp_cols,
            params=lgbm_params,
            model_name=f"v2_lgbm_dw_{dw}",
            use_healthy_residuals=True,
            noise_downweight=dw,
        )
        ll = float(log_loss(y_idx, np.clip(res_dw.oof_probs, 1e-7, 1.0 - 1e-7)))
        scores_summary[f"lgbm_dw_{dw}"] = res_dw.oof_macro_f1
        print(f"Noise downweight={dw}: OOF Macro-F1={res_dw.oof_macro_f1:.6f}, OOF logloss={ll:.5f}")
        if best_res is None or res_dw.oof_macro_f1 > best_res.oof_macro_f1:
            best_res = res_dw
            best_dw = dw

    assert best_res is not None
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / "iter12_noise_reweight_lgbm_oof.npy", best_res.oof_probs.astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter12_noise_reweight_lgbm_test.npy", best_res.test_probs.astype(np.float32))

    # Also log baseline OOF log-loss comparison from iter11
    oof_11 = np.load(ARTIFACTS_DIR / "iter11_healthy_res_lgbm_oof.npy")
    ll_11 = float(log_loss(y_idx, np.clip(oof_11, 1e-7, 1.0 - 1e-7)))
    ll_12 = float(log_loss(y_idx, np.clip(best_res.oof_probs, 1e-7, 1.0 - 1e-7)))

    m = record_v2_iteration(
        iter_id="iter_12_noise_reweighting",
        name=f"In-Fold Confident-Learning Noise Reweighting (dw={best_dw})",
        models_dict=scores_summary,
        oof_probs=best_res.oof_probs,
        y_true_idx=y_idx,
        splits=splits,
        notes=(
            f"Tested in-fold inner-CV downweight={best_dw} on ~1% high-confidence mislabeled training rows; "
            f"OOF logloss {ll_11:.5f} -> {ll_12:.5f} in {time.perf_counter() - t0:.1f}s."
        ),
    )
    print(f"Best NoiseReweight (dw={best_dw}) OOF={m.oof_macro_f1:.6f}, Fold={m.fold_f1_mean:.6f}+-{m.fold_f1_std:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", required=True)
    args = parser.parse_args()
    steps = {
        "curated_v2_bench": step_curated_v2_bench,
        "healthy_residuals": step_healthy_residuals,
        "noise_reweighting": step_noise_reweighting,
    }
    if args.step not in steps:
        raise ValueError(f"Unknown step {args.step!r}")
    steps[args.step]()


if __name__ == "__main__":
    main()
