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
    VALID_LABELS,
)
from hack4hack.cv import get_cv_splits
from hack4hack.data import load_all_raw, load_machines, save_curated_csv
from hack4hack.features import extract_features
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
