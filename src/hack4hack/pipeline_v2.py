"""Modular V2 pipeline steps for incremental evaluation and PR progression."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from hack4hack.config import (
    ARTIFACTS_DIR,
    CURATED_TEST_FILE,
    CURATED_TRAIN_FILE,
    N_SPLITS,
    RANDOM_STATE,
    REPORTS_DIR,
    SUBMISSION_FILE,
    VALID_LABELS,
)
from hack4hack.cv import GroupStandardScaler, HealthyBaselineResidualTransformer, get_cv_splits
from hack4hack.cv_utils import evaluate_oof_folds, record_v2_iteration
from hack4hack.data import load_all_raw, load_machines, load_sample_submission, save_curated_csv
from hack4hack.features import extract_features
from hack4hack.models_mlp import run_tabular_resmlp_cv
from hack4hack.models_resnet_v2 import build_order_tracked_tensors, run_order_resnet_cv
from hack4hack.models_tabular import compute_metrics, run_lgbm_cv, select_group_norm_columns
from hack4hack.stacking_v2 import (
    benchmark_postprocessing_nested_cv,
    load_v2_model_predictions,
    run_nested_level2_comparison,
)
from hack4hack.tuning_optuna import (
    _eval_lgbm_multi_seed,
    _eval_xgb_multi_seed,
    tune_catboost_staged,
    tune_lgbm_stage1_2,
    tune_lgbm_stage3_4,
    tune_xgb_stage1_2,
    tune_xgb_stage3_4,
)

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


def build_fold_feature_cache(
    n_splits: int = N_SPLITS,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]], np.ndarray, list[str]]:
    """Build strictly in-fold feature matrices (raw + GroupStandardScaler + HealthyResiduals) per split."""
    tr_cur, te_cur, train_meta, test_meta, y_idx = _load_curated_or_raise()
    feat_cols = [c for c in te_cur.columns if c != "id"]
    X_tr_df = tr_cur[feat_cols]
    X_te_df = te_cur[feat_cols]
    splits = get_cv_splits(y_idx, n_splits=n_splits, random_state=RANDOM_STATE)
    grp_cols = select_group_norm_columns(feat_cols)

    fold_mats: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    full_names: list[str] = []
    for fold_id, (tr_idx, va_idx) in enumerate(splits):
        X_tr_b = X_tr_df.iloc[tr_idx]
        X_va_b = X_tr_df.iloc[va_idx]

        scaler = GroupStandardScaler(
            group_cols=("machine_type", "sensor_mount"),
            feature_cols=grp_cols,
            suffix="_grp_z",
        )
        scaler.fit(X_tr_b, train_meta.iloc[tr_idx])
        tr_g = scaler.transform(X_tr_b, train_meta.iloc[tr_idx])
        va_g = scaler.transform(X_va_b, train_meta.iloc[va_idx])
        te_g = scaler.transform(X_te_df, test_meta)

        hl_tr = HealthyBaselineResidualTransformer(healthy_value=0, random_state=RANDOM_STATE)
        hl_tr.fit(X_tr_b, y_idx[tr_idx])
        tr_h = hl_tr.transform(X_tr_b)
        va_h = hl_tr.transform(X_va_b)
        te_h = hl_tr.transform(X_te_df)

        if fold_id == 0:
            full_names = list(feat_cols) + list(tr_g.columns) + list(tr_h.columns)

        X_tr = np.hstack([X_tr_b.to_numpy(dtype=np.float32), tr_g.to_numpy(dtype=np.float32), tr_h.to_numpy(dtype=np.float32)])
        X_va = np.hstack([X_va_b.to_numpy(dtype=np.float32), va_g.to_numpy(dtype=np.float32), va_h.to_numpy(dtype=np.float32)])
        X_te = np.hstack([X_te_df.to_numpy(dtype=np.float32), te_g.to_numpy(dtype=np.float32), te_h.to_numpy(dtype=np.float32)])
        fold_mats.append((X_tr, X_va, X_te))

    return fold_mats, splits, y_idx, full_names


def step_feature_stability() -> None:
    """PR #10: Strictly in-fold feature importance stability audit and pruning ablation."""
    t0 = time.perf_counter()
    fold_mats, splits, y_idx, feat_names = build_fold_feature_cache(n_splits=N_SPLITS)
    n_classes = len(VALID_LABELS)
    n_feats = len(feat_names)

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

    # First pass: gather strictly in-fold split-gain importances per fold
    fold_gains = np.zeros((len(splits), n_feats), dtype=np.float64)
    for fold_id, ((X_tr, X_va, _), (tr_idx, va_idx)) in enumerate(zip(fold_mats, splits, strict=True)):
        p = dict(base_params, random_state=RANDOM_STATE + fold_id)
        m = lgb.LGBMClassifier(**p)
        m.fit(
            X_tr,
            y_idx[tr_idx],
            eval_set=[(X_va, y_idx[va_idx])],
            callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
        )
        fold_gains[fold_id] = m.booster_.feature_importance(importance_type="gain")

    mean_gains = fold_gains.mean(axis=0)
    top_idx = np.argsort(-mean_gains)[:25]
    top_feats = [
        {"feature": feat_names[i], "mean_gain": round(float(mean_gains[i]), 2), "std_gain": round(float(fold_gains[:, i].std()), 2)}
        for i in top_idx
    ]

    # Strictly in-fold pruning test (keep top 100%, 85%, 70% ranked by training-fold gain)
    results: dict[str, float] = {}
    best_oof: np.ndarray | None = None
    best_test: np.ndarray | None = None
    best_penalized = -1.0
    best_frac = 1.0

    for frac in (1.0, 0.85, 0.70):
        k_keep = max(40, int(round(n_feats * frac)))
        oof_p = np.zeros((len(y_idx), n_classes), dtype=np.float64)
        te_p = np.zeros((fold_mats[0][2].shape[0], n_classes), dtype=np.float64)
        for fold_id, ((X_tr, X_va, X_te), (tr_idx, va_idx)) in enumerate(zip(fold_mats, splits, strict=True)):
            keep_cols = np.argsort(-fold_gains[fold_id])[:k_keep]
            p = dict(base_params, random_state=RANDOM_STATE + 100 + fold_id)
            m = lgb.LGBMClassifier(**p)
            m.fit(
                X_tr[:, keep_cols],
                y_idx[tr_idx],
                eval_set=[(X_va[:, keep_cols], y_idx[va_idx])],
                callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
            )
            oof_p[va_idx] = m.predict_proba(X_va[:, keep_cols])
            te_p += m.predict_proba(X_te[:, keep_cols]) / len(splits)

        fm = evaluate_oof_folds(y_idx, oof_p, splits)
        results[f"keep_{int(frac * 100)}pct"] = fm.oof_macro_f1
        print(f"Keep {int(frac * 100)}% ({k_keep} feats): OOF={fm.oof_macro_f1:.6f}, Fold={fm.fold_f1_mean:.6f}+-{fm.fold_f1_std:.6f}, Pen={fm.penalized_score:.6f}")
        if fm.penalized_score > best_penalized:
            best_penalized = fm.penalized_score
            best_oof = oof_p
            best_test = te_p
            best_frac = frac

    assert best_oof is not None and best_test is not None
    stab_path = REPORTS_DIR / "feature_stability.json"
    stab_path.write_text(json.dumps({
        "total_features": n_feats,
        "keep_results": results,
        "best_keep_frac": best_frac,
        "top_25_features": top_feats,
    }, indent=2), encoding="utf-8")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / "iter13_feat_stability_lgbm_oof.npy", best_oof.astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter13_feat_stability_lgbm_test.npy", best_test.astype(np.float32))

    m = record_v2_iteration(
        iter_id="iter_13_feature_stability",
        name=f"In-Fold Feature Stability & Gain Pruning ({int(best_frac * 100)}% of {n_feats} feats)",
        models_dict=results,
        oof_probs=best_oof,
        y_true_idx=y_idx,
        splits=splits,
        notes=(
            f"Audited {n_feats} combined features across 5 folds and tested strictly in-fold gain pruning "
            f"(100%/85%/70%); best={int(best_frac*100)}% in {time.perf_counter() - t0:.1f}s."
        ),
    )
    print("Top 8 features:", [(d["feature"], d["mean_gain"]) for d in top_feats[:8]])


def _load_optuna_params() -> dict[str, Any]:
    p_path = REPORTS_DIR / "optuna_params.json"
    if p_path.is_file():
        return json.loads(p_path.read_text(encoding="utf-8"))
    return {}


def _save_optuna_params(data: dict[str, Any]) -> None:
    p_path = REPORTS_DIR / "optuna_params.json"
    p_path.parent.mkdir(parents=True, exist_ok=True)
    p_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def step_lgbm_stage1_2() -> None:
    """PR #11: LightGBM Stage 1 (lr=0.05 early stop) & Stage 2 Optuna capacity tuning (3-seed)."""
    t0 = time.perf_counter()
    fold_mats, splits, y_idx, _ = build_fold_feature_cache(n_splits=N_SPLITS)
    res = tune_lgbm_stage1_2(fold_mats, splits, y_idx, n_trials=14, seeds=(42, 1042, 2042))

    opt_data = _load_optuna_params()
    opt_data["lgbm_stage1"] = res["stage1"]
    opt_data["lgbm_stage2"] = res["stage2"]
    opt_data["lgbm_stage2_best_params"] = res["best_params"]
    _save_optuna_params(opt_data)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / "iter14_lgbm_s2_oof.npy", res["oof_probs"].astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter14_lgbm_s2_test.npy", res["test_probs"].astype(np.float32))

    m = record_v2_iteration(
        iter_id="iter_14_lgbm_stage1_2",
        name="LightGBM Stage 1 (lr=0.05) + Stage 2 Optuna Capacity (3-seed)",
        models_dict={
            "lgbm_stage1": res["stage1"]["oof_macro_f1"],
            "lgbm_stage2_3seed": res["stage2"]["oof_macro_f1"],
        },
        oof_probs=res["oof_probs"],
        y_true_idx=y_idx,
        splits=splits,
        notes=(
            f"Stage 1 OOF={res['stage1']['oof_macro_f1']:.6f} (iter={res['stage1']['mean_best_iter']:.0f}); "
            f"Stage 2 Optuna (14 trials, {res['stage2']['n_pruned']} pruned, 3-seed) "
            f"best={res['stage2']['best_params']} -> OOF={res['stage2']['oof_macro_f1']:.6f} "
            f"in {time.perf_counter() - t0:.1f}s."
        ),
    )
    print(f"LGBM S1={res['stage1']['oof_macro_f1']:.6f} -> S2(3-seed) OOF={m.oof_macro_f1:.6f}, Fold={m.fold_f1_mean:.6f}+-{m.fold_f1_std:.6f}")


def step_lgbm_stage3_4() -> None:
    """PR #12: LightGBM Stage 3 Optuna regularization (3-seed) & Stage 4 (lr=0.01, 5-seed)."""
    t0 = time.perf_counter()
    fold_mats, splits, y_idx, _ = build_fold_feature_cache(n_splits=N_SPLITS)
    opt_data = _load_optuna_params()
    s2_params = opt_data["lgbm_stage2_best_params"]

    res = tune_lgbm_stage3_4(
        fold_mats,
        splits,
        y_idx,
        stage2_params=s2_params,
        n_trials=14,
        search_seeds=(42, 1042, 2042),
        final_seeds=(42, 1042, 2042, 3042, 4042),
    )
    opt_data["lgbm_stage3"] = res["stage3"]
    opt_data["lgbm_stage4"] = res["stage4"]
    _save_optuna_params(opt_data)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / "iter15_lgbm_s4_5seed_oof.npy", res["oof_probs"].astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter15_lgbm_s4_5seed_test.npy", res["test_probs"].astype(np.float32))

    m = record_v2_iteration(
        iter_id="iter_15_lgbm_stage3_4",
        name="LightGBM Stage 3 Reg Optuna + Stage 4 (lr=0.01, 5-seed)",
        models_dict={
            "lgbm_stage3_3seed": res["stage3"]["oof_macro_f1"],
            "lgbm_stage4_5seed": res["stage4"]["oof_macro_f1"],
        },
        oof_probs=res["oof_probs"],
        y_true_idx=y_idx,
        splits=splits,
        notes=(
            f"Stage 3 reg best={res['stage3']['best_reg_params']} ({res['stage3']['n_pruned']} pruned) -> "
            f"Stage 4 lr=0.01, 5-seed mean_iter={res['stage4']['mean_best_iter']:.0f}, "
            f"OOF={res['stage4']['oof_macro_f1']:.6f} in {time.perf_counter() - t0:.1f}s."
        ),
    )
    print(f"LGBM S3={res['stage3']['oof_macro_f1']:.6f} -> S4(5-seed) OOF={m.oof_macro_f1:.6f}, Fold={m.fold_f1_mean:.6f}+-{m.fold_f1_std:.6f}")


def step_xgb_stage1_2() -> None:
    """PR #13: XGBoost Stage 1 (lr=0.05) & Stage 2 Optuna capacity tuning (3-seed, CUDA)."""
    t0 = time.perf_counter()
    fold_mats, splits, y_idx, _ = build_fold_feature_cache(n_splits=N_SPLITS)
    res = tune_xgb_stage1_2(fold_mats, splits, y_idx, n_trials=14, seeds=(42, 1042, 2042), device="cuda")

    opt_data = _load_optuna_params()
    opt_data["xgb_stage1"] = res["stage1"]
    opt_data["xgb_stage2"] = res["stage2"]
    opt_data["xgb_stage2_best_params"] = res["best_params"]
    _save_optuna_params(opt_data)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / "iter16_xgb_s2_oof.npy", res["oof_probs"].astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter16_xgb_s2_test.npy", res["test_probs"].astype(np.float32))

    m = record_v2_iteration(
        iter_id="iter_16_xgb_stage1_2",
        name="XGBoost CUDA Stage 1 (lr=0.05) + Stage 2 Optuna Capacity (3-seed)",
        models_dict={
            "xgb_stage1": res["stage1"]["oof_macro_f1"],
            "xgb_stage2_3seed": res["stage2"]["oof_macro_f1"],
        },
        oof_probs=res["oof_probs"],
        y_true_idx=y_idx,
        splits=splits,
        notes=(
            f"Stage 1 OOF={res['stage1']['oof_macro_f1']:.6f} (iter={res['stage1']['mean_best_iter']:.0f}); "
            f"Stage 2 Optuna (14 trials, {res['stage2']['n_pruned']} pruned, 3-seed) "
            f"best={res['stage2']['best_params']} -> OOF={res['stage2']['oof_macro_f1']:.6f} "
            f"in {time.perf_counter() - t0:.1f}s."
        ),
    )
    print(f"XGB S1={res['stage1']['oof_macro_f1']:.6f} -> S2(3-seed) OOF={m.oof_macro_f1:.6f}, Fold={m.fold_f1_mean:.6f}+-{m.fold_f1_std:.6f}")


def step_xgb_stage3_4() -> None:
    """PR #14: XGBoost Stage 3 Optuna regularization (3-seed) & Stage 4 (lr=0.01, 5-seed)."""
    t0 = time.perf_counter()
    fold_mats, splits, y_idx, _ = build_fold_feature_cache(n_splits=N_SPLITS)
    opt_data = _load_optuna_params()
    s2_params = opt_data["xgb_stage2_best_params"]

    res = tune_xgb_stage3_4(
        fold_mats,
        splits,
        y_idx,
        stage2_params=s2_params,
        n_trials=10,
        search_seeds=(42, 1042),
        final_seeds=(42, 1042, 2042, 3042, 4042),
    )
    opt_data["xgb_stage3"] = res["stage3"]
    opt_data["xgb_stage4"] = res["stage4"]
    _save_optuna_params(opt_data)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / "iter17_xgb_s4_5seed_oof.npy", res["oof_probs"].astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter17_xgb_s4_5seed_test.npy", res["test_probs"].astype(np.float32))

    m = record_v2_iteration(
        iter_id="iter_17_xgb_stage3_4",
        name="XGBoost CUDA Stage 3 Reg Optuna + Stage 4 (lr=0.01, 5-seed)",
        models_dict={
            "xgb_stage3_3seed": res["stage3"]["oof_macro_f1"],
            "xgb_stage4_5seed": res["stage4"]["oof_macro_f1"],
        },
        oof_probs=res["oof_probs"],
        y_true_idx=y_idx,
        splits=splits,
        notes=(
            f"Stage 3 reg best={res['stage3']['best_reg_params']} ({res['stage3']['n_pruned']} pruned) -> "
            f"Stage 4 lr=0.01, 5-seed mean_iter={res['stage4']['mean_best_iter']:.0f}, "
            f"OOF={res['stage4']['oof_macro_f1']:.6f} in {time.perf_counter() - t0:.1f}s."
        ),
    )
    print(f"XGB S3={res['stage3']['oof_macro_f1']:.6f} -> S4(5-seed) OOF={m.oof_macro_f1:.6f}, Fold={m.fold_f1_mean:.6f}+-{m.fold_f1_std:.6f}")


def step_catboost_staged() -> None:
    """PR #15: CatBoost staged Optuna tuning (lr=0.05 -> capacity/reg -> lr=0.02 5-seed)."""
    t0 = time.perf_counter()
    fold_mats, splits, y_idx, _ = build_fold_feature_cache(n_splits=N_SPLITS)
    res = tune_catboost_staged(
        fold_mats,
        splits,
        y_idx,
        n_trials=10,
        search_seeds=(42, 1042),
        final_seeds=(42, 1042, 2042, 3042, 4042),
    )
    opt_data = _load_optuna_params()
    opt_data["catboost_stage1"] = res["stage1"]
    opt_data["catboost_best_params"] = res["best_params"]
    opt_data["catboost_stage4"] = res["stage4"]
    _save_optuna_params(opt_data)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / "iter18_catboost_5seed_oof.npy", res["oof_probs"].astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter18_catboost_5seed_test.npy", res["test_probs"].astype(np.float32))

    m = record_v2_iteration(
        iter_id="iter_18_catboost_staged",
        name="CatBoost Staged Optuna + lr=0.02 5-Seed Fit",
        models_dict={
            "catboost_stage1": res["stage1"]["oof_macro_f1"],
            "catboost_stage4_5seed": res["stage4"]["oof_macro_f1"],
        },
        oof_probs=res["oof_probs"],
        y_true_idx=y_idx,
        splits=splits,
        notes=(
            f"Stage 1 OOF={res['stage1']['oof_macro_f1']:.6f} -> Stage 4 5-seed OOF={res['stage4']['oof_macro_f1']:.6f} "
            f"(std={res['stage4']['fold_std']:.6f}) in {time.perf_counter() - t0:.1f}s."
        ),
    )
    print(f"CatBoost S1={res['stage1']['oof_macro_f1']:.6f} -> S4(5-seed) OOF={m.oof_macro_f1:.6f}, Fold={m.fold_f1_mean:.6f}+-{m.fold_f1_std:.6f}")


def step_tabular_resmlp() -> None:
    """PR #16: Train 5-seed PyTorch TabularResMLP with in-fold Quantile-Normal scaling."""
    t0 = time.perf_counter()
    fold_mats, splits, y_idx, _ = build_fold_feature_cache(n_splits=N_SPLITS)
    oof, test_p, m = run_tabular_resmlp_cv(
        fold_mats,
        splits,
        y_idx,
        seeds=(42, 1042, 2042, 3042, 4042),
        epochs=40,
        batch_size=256,
        lr=2e-3,
        hidden_dim=256,
        dropout=0.25,
    )
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / "iter19_tab_resmlp_5seed_oof.npy", oof.astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter19_tab_resmlp_5seed_test.npy", test_p.astype(np.float32))

    record_v2_iteration(
        iter_id="iter_19_tabular_resmlp",
        name="TabularResMLP (Quantile-Normal + 5-Seed GPU)",
        models_dict={"tabular_resmlp_5seed": m.oof_macro_f1},
        oof_probs=oof,
        y_true_idx=y_idx,
        splits=splits,
        notes=f"5-seed TabularResMLP (hidden=256, SiLU, LayerNorm, label_smoothing=0.03) in {time.perf_counter() - t0:.1f}s.",
    )
    print(f"TabularResMLP (5-seed) OOF={m.oof_macro_f1:.6f}, Fold={m.fold_f1_mean:.6f}+-{m.fold_f1_std:.6f}")
    print("Per-class F1:", {k: round(v, 5) for k, v in m.per_class_f1.items()})


def step_order_tracked_resnet() -> None:
    """PR #18: Build order-tracked tensors and train 3-seed OrderTrackedResNet1D on GTX 1650."""
    t0 = time.perf_counter()
    X_train, train_df, X_test, test_df, bearings_df = load_all_raw(mmap_vibration=True)
    time_tr, order_tr = build_order_tracked_tensors(X_train, train_df, bearings_df)
    time_te, order_te = build_order_tracked_tensors(X_test, test_df, bearings_df)

    fold_mats, splits, y_idx, _ = build_fold_feature_cache(n_splits=N_SPLITS)
    oof, test_p, m = run_order_resnet_cv(
        time_tr=time_tr,
        order_tr=order_tr,
        time_te=time_te,
        order_te=order_te,
        fold_mats=fold_mats,
        splits=splits,
        y_idx=y_idx,
        seeds=(42, 1042, 2042),
        epochs=22,
        batch_size=128,
        lr=1.5e-3,
    )
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / "iter21_order_resnet_3seed_oof.npy", oof.astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter21_order_resnet_3seed_test.npy", test_p.astype(np.float32))

    record_v2_iteration(
        iter_id="iter_21_order_resnet_train",
        name="OrderTrackedResNet1D (10-ch Order Spectra + Waveform + Residuals, 3-Seed)",
        models_dict={"order_tracked_resnet_3seed": m.oof_macro_f1},
        oof_probs=oof,
        y_true_idx=y_idx,
        splits=splits,
        notes=(
            f"3-seed OrderTrackedResNet1D (22 epochs, AMP GTX 1650) reached OOF={m.oof_macro_f1:.6f} "
            f"(vs V1 CNN 0.948326) in {time.perf_counter() - t0:.1f}s."
        ),
    )
    print(f"OrderTrackedResNet1D (3-seed) OOF={m.oof_macro_f1:.6f}, Fold={m.fold_f1_mean:.6f}+-{m.fold_f1_std:.6f}")
    print("Per-class F1:", {k: round(v, 5) for k, v in m.per_class_f1.items()})


def step_10fold_gbdt() -> None:
    """PR #19: High-coverage 10-fold multi-seed XGBoost CUDA + LightGBM models (90% train/fold)."""
    t0 = time.perf_counter()
    fold_mats_10, splits_10, y_idx, _ = build_fold_feature_cache(n_splits=10)
    opt_data = _load_optuna_params()
    xgb_p = dict(opt_data["xgb_stage4"]["final_params"])
    lgb_p = dict(opt_data["lgbm_stage4"]["final_params"])

    _, xgb10_f1, xgb10_std, xgb10_oof, xgb10_test, _ = _eval_xgb_multi_seed(
        fold_mats_10, splits_10, y_idx, xgb_p, seeds=(42, 1042, 2042), stopping_rounds=140
    )
    _, lgb10_f1, lgb10_std, lgb10_oof, lgb10_test, _ = _eval_lgbm_multi_seed(
        fold_mats_10, splits_10, y_idx, lgb_p, seeds=(42, 1042, 2042), stopping_rounds=140
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / "iter22_xgb_10fold_oof.npy", xgb10_oof.astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter22_xgb_10fold_test.npy", xgb10_test.astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter22_lgbm_10fold_oof.npy", lgb10_oof.astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter22_lgbm_10fold_test.npy", lgb10_test.astype(np.float32))

    blend_oof = 0.5 * xgb10_oof + 0.5 * lgb10_oof
    m = record_v2_iteration(
        iter_id="iter_22_10fold_extra_gbdt",
        name="10-Fold High-Coverage Tuned XGBoost + LightGBM (3-Seed Each)",
        models_dict={"xgb_10fold_3seed": xgb10_f1, "lgbm_10fold_3seed": lgb10_f1},
        oof_probs=blend_oof,
        y_true_idx=y_idx,
        splits=splits_10,
        notes=(
            f"90% train/fold coverage: XGB10 OOF={xgb10_f1:.6f} (std={xgb10_std:.6f}), "
            f"LGBM10 OOF={lgb10_f1:.6f} (std={lgb10_std:.6f}) in {time.perf_counter() - t0:.1f}s."
        ),
    )
    print(f"10-Fold XGB={xgb10_f1:.6f}, LGBM={lgb10_f1:.6f}, Blend OOF={m.oof_macro_f1:.6f}, Fold={m.fold_f1_mean:.6f}+-{m.fold_f1_std:.6f}")


def step_level2_stacker() -> None:
    """PR #20: Level-2 Meta-Stacker comparison across 7 diverse V2 models inside Nested CV."""
    train_meta = load_machines("train")
    y_idx = train_meta["label"].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)
    splits = get_cv_splits(y_idx, n_splits=N_SPLITS, random_state=RANDOM_STATE)
    names, oofs, tests = load_v2_model_predictions()

    res = run_nested_level2_comparison(names, oofs, tests, y_idx, splits)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / "iter23_level2_stack_oof.npy", res["best_oof"].astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter23_level2_stack_test.npy", res["best_test"].astype(np.float32))

    opt_data = _load_optuna_params()
    opt_data["level2_stacker"] = {
        "best_method": res["best_method"],
        "method_scores": res["method_scores"],
        "method_penalized": res["method_penalized"],
        "weights": res["best_weights"],
    }
    _save_optuna_params(opt_data)

    m = record_v2_iteration(
        iter_id="iter_23_level2_stacker",
        name=f"Level-2 Stacker ({res['best_method']} across 7 V2 models)",
        models_dict=res["method_scores"],
        oof_probs=res["best_oof"],
        y_true_idx=y_idx,
        splits=splits,
        notes=f"Nested-CV comparison: {res['method_scores']}; weights={res['best_weights']}.",
    )
    print(f"Level-2 Best={res['best_method']} OOF={m.oof_macro_f1:.6f}, Fold={m.fold_f1_mean:.6f}+-{m.fold_f1_std:.6f}")
    print("Weights:", res["best_weights"])
    print("Per-class F1:", {k: round(v, 5) for k, v in m.per_class_f1.items()})


def step_postproc_nelder_mead() -> None:
    """PR #21: Benchmark Macro-F1 post-processing (coordinate-ascent vs Nelder-Mead) in Nested CV."""
    train_meta = load_machines("train")
    y_idx = train_meta["label"].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)
    splits = get_cv_splits(y_idx, n_splits=N_SPLITS, random_state=RANDOM_STATE)

    oof_stack = np.load(ARTIFACTS_DIR / "iter23_level2_stack_oof.npy").astype(np.float64)
    test_stack = np.load(ARTIFACTS_DIR / "iter23_level2_stack_test.npy").astype(np.float64)

    pp = benchmark_postprocessing_nested_cv(oof_stack, y_idx, splits)
    w_arr = pp["weights_arr"]
    cal_oof = oof_stack * w_arr[None, :]
    cal_oof /= cal_oof.sum(axis=1, keepdims=True)
    cal_test = test_stack * w_arr[None, :]
    cal_test /= cal_test.sum(axis=1, keepdims=True)

    np.save(ARTIFACTS_DIR / "iter24_postproc_oof.npy", cal_oof.astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter24_postproc_test.npy", cal_test.astype(np.float32))

    opt_data = _load_optuna_params()
    opt_data["postproc_v2"] = {
        "best_postproc": pp["best_postproc"],
        "best_nested_f1": pp["best_nested_f1"],
        "scores": pp["scores"],
        "class_multipliers": pp["class_multipliers"],
    }
    _save_optuna_params(opt_data)

    m = record_v2_iteration(
        iter_id="iter_24_postproc_nelder_mead",
        name=f"Nested-CV Macro-F1 Post-Processing ({pp['best_postproc']})",
        models_dict=pp["scores"],
        oof_probs=cal_oof,
        y_true_idx=y_idx,
        splits=splits,
        notes=f"Nested-CV scores={pp['scores']}; multipliers={pp['class_multipliers']}.",
    )
    print(f"Postproc best={pp['best_postproc']} Nested={pp['best_nested_f1']:.6f}, Full OOF={m.oof_macro_f1:.6f}")
    print("Multipliers:", pp["class_multipliers"])


def step_error_slice_audit() -> None:
    """PR #22: Compare V1 vs V2 OOF confusion matrices and hard-error slices."""
    from sklearn.metrics import confusion_matrix

    train_meta = load_machines("train")
    y_idx = train_meta["label"].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)
    oof_v1 = np.load(ARTIFACTS_DIR / "iter4_ensemble_oof.npy")
    oof_v2 = np.load(ARTIFACTS_DIR / "iter24_postproc_oof.npy")

    p1 = np.argmax(oof_v1, axis=1)
    p2 = np.argmax(oof_v2, axis=1)
    err1 = p1 != y_idx
    err2 = p2 != y_idx
    hard1 = err1 & (oof_v1[np.arange(len(y_idx)), y_idx] >= 0.05)
    hard2 = err2 & (oof_v2[np.arange(len(y_idx)), y_idx] >= 0.05)

    train_meta = train_meta.copy()
    train_meta["err_v1"] = err1
    train_meta["err_v2"] = err2

    audit = {
        "v1_total_errors": int(err1.sum()),
        "v2_total_errors": int(err2.sum()),
        "v1_hard_errors": int(hard1.sum()),
        "v2_hard_errors": int(hard2.sum()),
        "v1_acc": round(float((~err1).mean()), 6),
        "v2_acc": round(float((~err2).mean()), 6),
        "error_by_sensor_mount": {
            k: {"v1": round(float(g["err_v1"].mean()), 5), "v2": round(float(g["err_v2"].mean()), 5)}
            for k, g in train_meta.groupby("sensor_mount")
        },
        "error_by_machine_type": {
            k: {"v1": round(float(g["err_v1"].mean()), 5), "v2": round(float(g["err_v2"].mean()), 5)}
            for k, g in train_meta.groupby("machine_type")
        },
        "v2_confusion_matrix": confusion_matrix(y_idx, p2).tolist(),
    }
    (REPORTS_DIR / "error_audit_v2.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"V1 errors={audit['v1_total_errors']} (hard={audit['v1_hard_errors']}) -> V2 errors={audit['v2_total_errors']} (hard={audit['v2_hard_errors']})")
    print("Sensor mount error rates:", audit["error_by_sensor_mount"])
    print("Machine type error rates:", audit["error_by_machine_type"])


def step_export_final_submission() -> None:
    """PR #23: Lock V2 stacked ensemble, export submission.csv, and audit class distribution."""
    test_meta = load_machines("test")
    sample_sub = load_sample_submission()
    assert (test_meta["id"].to_numpy() == sample_sub["id"].to_numpy()).all()

    prev_sub = pd.read_csv(SUBMISSION_FILE)
    test_probs = np.load(ARTIFACTS_DIR / "iter24_postproc_test.npy")
    pred_idx = np.argmax(test_probs, axis=1)
    pred_labels = [VALID_LABELS[int(i)] for i in pred_idx]

    sub_df = pd.DataFrame({"id": test_meta["id"].astype(str), "label": pred_labels})
    sub_df.to_csv(SUBMISSION_FILE, index=False, lineterminator="\n")

    changed = int((prev_sub["label"].astype(str) != sub_df["label"].astype(str)).sum())
    counts = sub_df["label"].value_counts().to_dict()
    print(f"Exported V2 submission.csv ({len(sub_df)} rows); changed predictions vs V1: {changed} / {len(sub_df)}")
    print("V2 test class counts:", {k: int(counts.get(k, 0)) for k in VALID_LABELS})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", required=True)
    args = parser.parse_args()
    steps = {
        "curated_v2_bench": step_curated_v2_bench,
        "healthy_residuals": step_healthy_residuals,
        "noise_reweighting": step_noise_reweighting,
        "feature_stability": step_feature_stability,
        "lgbm_stage1_2": step_lgbm_stage1_2,
        "lgbm_stage3_4": step_lgbm_stage3_4,
        "xgb_stage1_2": step_xgb_stage1_2,
        "xgb_stage3_4": step_xgb_stage3_4,
        "catboost_staged": step_catboost_staged,
        "tabular_resmlp": step_tabular_resmlp,
        "order_tracked_resnet": step_order_tracked_resnet,
        "tenfold_gbdt": step_10fold_gbdt,
        "level2_stacker": step_level2_stacker,
        "postproc_nelder_mead": step_postproc_nelder_mead,
        "error_slice_audit": step_error_slice_audit,
        "export_submission": step_export_final_submission,
    }
    if args.step not in steps:
        raise ValueError(f"Unknown step {args.step!r}")
    steps[args.step]()


if __name__ == "__main__":
    main()
