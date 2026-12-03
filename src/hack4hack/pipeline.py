"""End-to-end iterative evaluation pipeline and reporting utilities."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hack4hack.config import (
    ARTIFACTS_DIR,
    CURATED_TEST_FILE,
    CURATED_TRAIN_FILE,
    EVAL_LOG_FILE,
    EVAL_RESULTS_FILE,
    N_SPLITS,
    RANDOM_STATE,
    REPORTS_DIR,
    SUBMISSION_FILE,
    VALID_LABELS,
)
from hack4hack.cv import get_cv_splits
from hack4hack.data import load_all_raw, load_machines, load_sample_submission, save_curated_csv
from hack4hack.ensemble import nested_oof_validate_and_fit
from hack4hack.features import extract_features
from hack4hack.models_cnn import run_cnn_cv
from hack4hack.models_tabular import (
    CVModelResult,
    compute_metrics,
    extract_baseline_features,
    run_baseline_hgb_cv,
    run_catboost_cv,
    run_lgbm_cv,
    run_xgb_cv,
    select_group_norm_columns,
)

LABEL_TO_IDX: dict[str, int] = {lbl: idx for idx, lbl in enumerate(VALID_LABELS)}
IDX_TO_LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(VALID_LABELS)}


def _encode_labels(labels: pd.Series) -> np.ndarray:
    return labels.astype(str).map(LABEL_TO_IDX).to_numpy(dtype=np.int64)


def _save_oof_and_test(prefix: str, res: CVModelResult) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / f"{prefix}_oof.npy", res.oof_probs.astype(np.float32))
    np.save(ARTIFACTS_DIR / f"{prefix}_test.npy", res.test_probs.astype(np.float32))


def _load_eval_results(path: Path = EVAL_RESULTS_FILE) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "metric": "macro_f1",
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "classes": list(VALID_LABELS),
        "iterations": [],
    }


def _upsert_iteration_report(entry: dict[str, Any]) -> dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_eval_results(EVAL_RESULTS_FILE)
    iterations: list[dict[str, Any]] = [
        it for it in data.get("iterations", []) if it.get("iteration") != entry["iteration"]
    ]
    iterations.append(entry)
    iterations.sort(key=lambda x: int(x["iteration"]))
    data["iterations"] = iterations

    EVAL_RESULTS_FILE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _write_markdown_log(data)
    return data


def _write_markdown_log(data: dict[str, Any]) -> None:
    lines: list[str] = [
        "# Factory Doctor — 5-Fold Stratified CV Evaluation Log",
        "",
        f"- **Metric**: `{data['metric']}` (5-class equal-weighted Macro-F1)",
        f"- **CV Strategy**: `StratifiedKFold(n_splits={data['n_splits']}, shuffle=True, random_state={data['random_state']})`",
        f"- **Classes**: {', '.join(f'`{c}`' for c in data['classes'])}",
        "",
        "## Progression Summary",
        "",
        "| Iter | ID | Name | OOF Macro-F1 | healthy | imbalance | misalignment | bearing_fault | looseness |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for it in data.get("iterations", []):
        pc = it["per_class_f1"]
        lines.append(
            f"| {it['iteration']} | `{it['id']}` | {it['name']} | "
            f"**{it['oof_macro_f1']:.4f}** | "
            f"{pc['healthy']:.4f} | {pc['imbalance']:.4f} | {pc['misalignment']:.4f} | "
            f"{pc['bearing_fault']:.4f} | {pc['looseness']:.4f} |"
        )

    lines.append("")
    lines.append("## Detailed Iteration Notes")
    lines.append("")
    for it in data.get("iterations", []):
        lines.append(f"### Iteration {it['iteration']}: {it['name']} (`{it['id']}`)")
        lines.append(f"- **OOF Macro-F1**: `{it['oof_macro_f1']:.6f}`")
        if "notes" in it:
            lines.append(f"- **Details**: {it['notes']}")
        if it.get("models"):
            lines.append("- **Models**:")
            for m_name, m_info in it["models"].items():
                m_f1 = m_info.get("oof_macro_f1", 0.0)
                lines.append(f"  - `{m_name}`: OOF Macro-F1 = `{m_f1:.6f}`")
        lines.append("")

    EVAL_LOG_FILE.write_text("\n".join(lines), encoding="utf-8")


def run_iteration_1() -> dict[str, Any]:
    """Execute Iteration 1: starter-style baseline features + HistGradientBoostingClassifier."""
    t0 = time.perf_counter()
    X_train, train_df, X_test, test_df, _ = load_all_raw(mmap_vibration=True)
    y_idx = _encode_labels(train_df["label"])
    splits = get_cv_splits(y_idx, n_splits=N_SPLITS, random_state=RANDOM_STATE)

    X_tr_feat = extract_baseline_features(X_train, train_df)
    X_te_feat = extract_baseline_features(X_test, test_df)

    res = run_baseline_hgb_cv(X_tr_feat, y_idx, X_te_feat, splits)
    _save_oof_and_test("iter1_baseline_hgb", res)

    elapsed = time.perf_counter() - t0
    entry: dict[str, Any] = {
        "iteration": 1,
        "id": "iter_1_baseline",
        "name": "Baseline (Starter Features + HistGradientBoostingClassifier)",
        "oof_macro_f1": round(res.oof_macro_f1, 6),
        "per_class_f1": {k: round(v, 6) for k, v in res.per_class_f1.items()},
        "models": {
            "baseline_hgb": {
                "oof_macro_f1": round(res.oof_macro_f1, 6),
                "fold_scores": [round(s, 6) for s in res.fold_scores],
                "n_features": int(X_tr_feat.shape[1]),
            }
        },
        "runtime_sec": round(elapsed, 2),
        "notes": (
            f"Starter-style time stats + 5 wide FFT bands + metadata ({X_tr_feat.shape[1]} features), "
            f"5-fold Stratified CV with HistGradientBoostingClassifier(class_weight='balanced')."
        ),
    }
    _upsert_iteration_report(entry)
    print(f"[Iter 1] OOF Macro-F1 = {res.oof_macro_f1:.4f} ({elapsed:.1f}s)")
    return entry


def build_or_load_curated_datasets(
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Generate (or load cached) curated train/test feature CSVs with strict ID alignment."""
    if not force_recompute and CURATED_TRAIN_FILE.exists() and CURATED_TEST_FILE.exists():
        cur_tr = pd.read_csv(CURATED_TRAIN_FILE)
        cur_te = pd.read_csv(CURATED_TEST_FILE)
        feat_cols = [c for c in cur_tr.columns if c not in ("id", "label")]
        if [c for c in cur_te.columns if c != "id"] != feat_cols:
            raise ValueError("Cached curated train/test feature columns do not match.")
        return cur_tr, cur_te, feat_cols

    X_train, train_df, X_test, test_df, bearings_df = load_all_raw(mmap_vibration=True)

    tr_feats = extract_features(X_train, train_df, bearings_df)
    te_feats = extract_features(X_test, test_df, bearings_df)
    feat_cols = list(tr_feats.columns)
    assert list(te_feats.columns) == feat_cols

    cur_tr = pd.concat(
        [
            pd.Series(train_df["id"].to_numpy(), name="id", index=tr_feats.index),
            tr_feats,
            pd.Series(train_df["label"].to_numpy(), name="label", index=tr_feats.index),
        ],
        axis=1,
    )
    cur_te = pd.concat(
        [
            pd.Series(test_df["id"].to_numpy(), name="id", index=te_feats.index),
            te_feats,
        ],
        axis=1,
    )

    save_curated_csv(cur_tr, CURATED_TRAIN_FILE, float_format="%.6g")
    save_curated_csv(cur_te, CURATED_TEST_FILE, float_format="%.6g")
    return cur_tr, cur_te, feat_cols


def run_iteration_2(force_recompute_curated: bool = False) -> dict[str, Any]:
    """Execute Iteration 2: curated physics features + regularized LightGBM 5-fold CV."""
    t0 = time.perf_counter()
    cur_tr, cur_te, feat_cols = build_or_load_curated_datasets(
        force_recompute=force_recompute_curated
    )
    y_idx = _encode_labels(cur_tr["label"])
    splits = get_cv_splits(y_idx, n_splits=N_SPLITS, random_state=RANDOM_STATE)

    res = run_lgbm_cv(
        cur_tr[feat_cols],
        y_idx,
        cur_te[feat_cols],
        splits,
        model_name="physics_lgbm",
    )
    _save_oof_and_test("iter2_physics_lgbm", res)

    tr_mb = CURATED_TRAIN_FILE.stat().st_size / (1024 * 1024)
    te_mb = CURATED_TEST_FILE.stat().st_size / (1024 * 1024)
    elapsed = time.perf_counter() - t0
    entry: dict[str, Any] = {
        "iteration": 2,
        "id": "iter_2_physics_lgbm",
        "name": "Physics-Informed Curated Features + Regularized LightGBM",
        "oof_macro_f1": round(res.oof_macro_f1, 6),
        "per_class_f1": {k: round(v, 6) for k, v in res.per_class_f1.items()},
        "models": {
            "physics_lgbm": {
                "oof_macro_f1": round(res.oof_macro_f1, 6),
                "fold_scores": [round(s, 6) for s in res.fold_scores],
                "n_features": len(feat_cols),
            }
        },
        "curated_csv_sizes_mib": {
            "train": round(tr_mb, 2),
            "test": round(te_mb, 2),
        },
        "runtime_sec": round(elapsed, 2),
        "notes": (
            f"Generated {len(feat_cols)} physics DSP + Hilbert envelope + metadata features "
            f"(train={tr_mb:.2f} MiB, test={te_mb:.2f} MiB); trained regularized LGBMClassifier "
            f"(min_child_samples=35, reg_alpha=0.5, reg_lambda=2.0, early_stopping=80)."
        ),
    }
    _upsert_iteration_report(entry)
    print(
        f"[Iter 2] OOF Macro-F1 = {res.oof_macro_f1:.4f} | "
        f"Curated sizes: train={tr_mb:.2f} MiB, test={te_mb:.2f} MiB ({elapsed:.1f}s)"
    )
    return entry


def run_iteration_3() -> dict[str, Any]:
    """Execute Iteration 3: fold-safe GroupStandardScaler + LightGBM, XGBoost, CatBoost suite."""
    t0 = time.perf_counter()
    cur_tr, cur_te, feat_cols = build_or_load_curated_datasets(force_recompute=False)
    train_meta = load_machines("train")
    test_meta = load_machines("test")

    if not (cur_tr["id"].astype(str).to_numpy() == train_meta["id"].astype(str).to_numpy()).all():
        raise ValueError("curated_train_features.csv IDs do not match train_machines.csv")
    if not (cur_te["id"].astype(str).to_numpy() == test_meta["id"].astype(str).to_numpy()).all():
        raise ValueError("curated_test_features.csv IDs do not match test_machines.csv")

    y_idx = _encode_labels(cur_tr["label"])
    splits = get_cv_splits(y_idx, n_splits=N_SPLITS, random_state=RANDOM_STATE)
    grp_cols = select_group_norm_columns(feat_cols)

    X_tr_df = cur_tr[feat_cols]
    X_te_df = cur_te[feat_cols]

    res_lgbm = run_lgbm_cv(
        X_tr_df,
        y_idx,
        X_te_df,
        splits,
        train_meta=train_meta,
        test_meta=test_meta,
        group_norm_cols=grp_cols,
        params={
            "n_estimators": 2400,
            "learning_rate": 0.03,
            "num_leaves": 55,
            "min_child_samples": 35,
            "colsample_bytree": 0.7,
            "reg_alpha": 0.6,
            "reg_lambda": 2.5,
        },
        model_name="lgbm_grp",
    )
    _save_oof_and_test("iter3_lgbm_grp", res_lgbm)

    res_xgb = run_xgb_cv(
        X_tr_df,
        y_idx,
        X_te_df,
        splits,
        train_meta=train_meta,
        test_meta=test_meta,
        group_norm_cols=grp_cols,
        params={
            "n_estimators": 2200,
            "learning_rate": 0.035,
            "max_depth": 6,
            "min_child_weight": 10,
            "colsample_bytree": 0.7,
            "reg_alpha": 0.6,
            "reg_lambda": 3.0,
        },
        model_name="xgb_grp",
    )
    _save_oof_and_test("iter3_xgb_grp", res_xgb)

    res_cat = run_catboost_cv(
        X_tr_df,
        y_idx,
        X_te_df,
        splits,
        train_meta=train_meta,
        test_meta=test_meta,
        group_norm_cols=grp_cols,
        params={
            "iterations": 2000,
            "learning_rate": 0.055,
            "depth": 6,
            "l2_leaf_reg": 6.0,
        },
        model_name="catboost_grp",
    )
    _save_oof_and_test("iter3_catboost_grp", res_cat)

    blend_oof = (res_lgbm.oof_probs + res_xgb.oof_probs + res_cat.oof_probs) / 3.0
    blend_test = (res_lgbm.test_probs + res_xgb.test_probs + res_cat.test_probs) / 3.0
    blend_macro, blend_per_cls = compute_metrics(y_idx, blend_oof)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / "iter3_gbdt_blend_oof.npy", blend_oof.astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter3_gbdt_blend_test.npy", blend_test.astype(np.float32))

    elapsed = time.perf_counter() - t0
    entry: dict[str, Any] = {
        "iteration": 3,
        "id": "iter_3_gbdt_suite",
        "name": "Fold-Safe Group-Normalized Multi-GBDT Suite (LGBM + XGB + CatBoost)",
        "oof_macro_f1": round(blend_macro, 6),
        "per_class_f1": {k: round(v, 6) for k, v in blend_per_cls.items()},
        "models": {
            "lgbm_grp": {
                "oof_macro_f1": round(res_lgbm.oof_macro_f1, 6),
                "fold_scores": [round(s, 6) for s in res_lgbm.fold_scores],
                "n_features": len(feat_cols) + len(grp_cols),
            },
            "xgb_grp": {
                "oof_macro_f1": round(res_xgb.oof_macro_f1, 6),
                "fold_scores": [round(s, 6) for s in res_xgb.fold_scores],
                "n_features": len(feat_cols) + len(grp_cols),
            },
            "catboost_grp": {
                "oof_macro_f1": round(res_cat.oof_macro_f1, 6),
                "fold_scores": [round(s, 6) for s in res_cat.fold_scores],
                "n_features": len(feat_cols) + len(grp_cols),
            },
            "gbdt_equal_blend": {
                "oof_macro_f1": round(blend_macro, 6),
                "weights": {"lgbm_grp": 0.3333, "xgb_grp": 0.3333, "catboost_grp": 0.3333},
            },
        },
        "runtime_sec": round(elapsed, 2),
        "notes": (
            f"Added strictly in-fold GroupStandardScaler(machine_type, sensor_mount) on "
            f"{len(grp_cols)} physics features ({len(feat_cols) + len(grp_cols)} total features); "
            f"OOF Macro-F1: LGBM={res_lgbm.oof_macro_f1:.4f}, XGB={res_xgb.oof_macro_f1:.4f}, "
            f"CatBoost={res_cat.oof_macro_f1:.4f}, Blend={blend_macro:.4f}."
        ),
    }
    _upsert_iteration_report(entry)
    print(
        f"[Iter 3] LGBM={res_lgbm.oof_macro_f1:.4f}, XGB={res_xgb.oof_macro_f1:.4f}, "
        f"CatBoost={res_cat.oof_macro_f1:.4f} -> Blend OOF Macro-F1 = {blend_macro:.4f} ({elapsed:.1f}s)"
    )
    return entry


def write_submission(
    test_ids: pd.Series | np.ndarray,
    probs: np.ndarray,
    class_multipliers: np.ndarray,
    out_path: Path = SUBMISSION_FILE,
) -> Path:
    """Write validated 10,000-row submission.csv matching sample_submission.csv order."""
    pred_idx = np.argmax(probs * class_multipliers[None, :], axis=1)
    labels = [IDX_TO_LABEL[int(i)] for i in pred_idx]

    sub = pd.DataFrame({"id": np.asarray(test_ids, dtype=str), "label": labels})
    sample_sub = load_sample_submission()
    if len(sub) != len(sample_sub) or not (sub["id"].to_numpy() == sample_sub["id"].to_numpy()).all():
        raise ValueError("Generated submission IDs do not match sample_submission.csv order.")
    if not set(sub["label"].unique()).issubset(set(VALID_LABELS)):
        raise ValueError("Submission contains invalid label values.")

    sub.to_csv(out_path, index=False)
    return out_path


def run_iteration_4(force_retrain_cnn: bool = True) -> dict[str, Any]:
    """Execute Iteration 4: 1D Spectral-Envelope ResNet + nested OOF ensemble & calibration."""
    t0 = time.perf_counter()
    X_train, train_df, X_test, test_df, bearings_df = load_all_raw(mmap_vibration=True)
    y_idx = _encode_labels(train_df["label"])
    splits = get_cv_splits(y_idx, n_splits=N_SPLITS, random_state=RANDOM_STATE)

    # Ensure Iteration 3 GBDT OOF/test matrices exist
    req_prefixes = ("iter3_lgbm_grp", "iter3_xgb_grp", "iter3_catboost_grp")
    if not all(
        (ARTIFACTS_DIR / f"{p}_oof.npy").exists() and (ARTIFACTS_DIR / f"{p}_test.npy").exists()
        for p in req_prefixes
    ):
        run_iteration_3()

    lgbm_oof = np.load(ARTIFACTS_DIR / "iter3_lgbm_grp_oof.npy").astype(np.float64)
    lgbm_test = np.load(ARTIFACTS_DIR / "iter3_lgbm_grp_test.npy").astype(np.float64)
    xgb_oof = np.load(ARTIFACTS_DIR / "iter3_xgb_grp_oof.npy").astype(np.float64)
    xgb_test = np.load(ARTIFACTS_DIR / "iter3_xgb_grp_test.npy").astype(np.float64)
    cat_oof = np.load(ARTIFACTS_DIR / "iter3_catboost_grp_oof.npy").astype(np.float64)
    cat_test = np.load(ARTIFACTS_DIR / "iter3_catboost_grp_test.npy").astype(np.float64)

    cnn_oof_path = ARTIFACTS_DIR / "iter4_cnn_resnet_oof.npy"
    cnn_test_path = ARTIFACTS_DIR / "iter4_cnn_resnet_test.npy"
    if force_retrain_cnn or not (cnn_oof_path.exists() and cnn_test_path.exists()):
        res_cnn = run_cnn_cv(
            X_train,
            train_df,
            y_idx,
            X_test,
            test_df,
            bearings_df,
            splits,
            batch_size=128,
            max_epochs=22,
            patience=6,
            lr=1.5e-3,
            label_smoothing=0.03,
        )
        _save_oof_and_test("iter4_cnn_resnet", res_cnn)
        cnn_oof = res_cnn.oof_probs
        cnn_test = res_cnn.test_probs
        cnn_f1 = res_cnn.oof_macro_f1
        cnn_folds = [round(s, 6) for s in res_cnn.fold_scores]
    else:
        cnn_oof = np.load(cnn_oof_path).astype(np.float64)
        cnn_test = np.load(cnn_test_path).astype(np.float64)
        cnn_f1, _ = compute_metrics(y_idx, cnn_oof)
        cnn_folds = []

    model_names = ["lgbm_grp", "xgb_grp", "catboost_grp", "cnn_resnet"]
    oof_list = [lgbm_oof, xgb_oof, cat_oof, cnn_oof]
    test_list = [lgbm_test, xgb_test, cat_test, cnn_test]

    summary = nested_oof_validate_and_fit(model_names, oof_list, test_list, y_idx, splits)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS_DIR / "iter4_ensemble_oof.npy", summary.oof_blend_probs.astype(np.float32))
    np.save(ARTIFACTS_DIR / "iter4_ensemble_test.npy", summary.test_blend_probs.astype(np.float32))

    sub_path = write_submission(
        test_ids=test_df["id"],
        probs=summary.test_blend_probs,
        class_multipliers=summary.class_multipliers,
        out_path=SUBMISSION_FILE,
    )

    elapsed = time.perf_counter() - t0
    weights_dict = {n: round(float(w), 6) for n, w in zip(model_names, summary.alpha_weights)}
    mult_dict = {lbl: round(float(m), 6) for lbl, m in zip(VALID_LABELS, summary.class_multipliers)}

    lgbm_f1, _ = compute_metrics(y_idx, lgbm_oof)
    xgb_f1, _ = compute_metrics(y_idx, xgb_oof)
    cat_f1, _ = compute_metrics(y_idx, cat_oof)

    entry: dict[str, Any] = {
        "iteration": 4,
        "id": "iter_4_cnn_ensemble",
        "name": "1D Spectral-Envelope ResNet + Nested OOF Ensemble & Macro-F1 Calibration",
        "oof_macro_f1": round(summary.nested_oof_macro_f1, 6),
        "per_class_f1": {k: round(v, 6) for k, v in summary.nested_oof_per_class_f1.items()},
        "models": {
            "cnn_resnet": {
                "oof_macro_f1": round(cnn_f1, 6),
                "fold_scores": cnn_folds,
            },
            "lgbm_grp": {"oof_macro_f1": round(lgbm_f1, 6)},
            "xgb_grp": {"oof_macro_f1": round(xgb_f1, 6)},
            "catboost_grp": {"oof_macro_f1": round(cat_f1, 6)},
            "nested_oof_ensemble_uncalibrated": {
                "oof_macro_f1": round(summary.nested_oof_uncalibrated_macro_f1, 6),
            },
            "nested_oof_ensemble_final": {
                "oof_macro_f1": round(summary.nested_oof_macro_f1, 6),
                "full_oof_macro_f1": round(summary.full_oof_macro_f1, 6),
                "blend_weights": weights_dict,
                "class_multipliers": mult_dict,
            },
        },
        "submission_path": str(sub_path.name),
        "runtime_sec": round(elapsed, 2),
        "notes": (
            f"Trained 5-fold PyTorch 1D Spectral-Envelope ResNet (OOF={cnn_f1:.4f}) with strict in-fold "
            f"scaling & label_smoothing=0.03; combined with GBDT suite via nested OOF optimization "
            f"(weights={weights_dict}, nested uncalibrated={summary.nested_oof_uncalibrated_macro_f1:.4f}, "
            f"nested calibrated={summary.nested_oof_macro_f1:.4f}); wrote validated 10,000-row submission.csv."
        ),
    }
    _upsert_iteration_report(entry)
    print(
        f"[Iter 4] 1D ResNet={cnn_f1:.4f} | Nested OOF Blend={summary.nested_oof_uncalibrated_macro_f1:.4f} "
        f"-> Calibrated Nested OOF Macro-F1={summary.nested_oof_macro_f1:.4f} ({elapsed:.1f}s)"
    )
    return entry
