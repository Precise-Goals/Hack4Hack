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
from hack4hack.data import load_all_raw
from hack4hack.models_tabular import (
    CVModelResult,
    extract_baseline_features,
    run_baseline_hgb_cv,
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
