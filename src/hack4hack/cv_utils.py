"""Structured CV evaluation, fold-variance penalty scoring, and V2 evaluation logging."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import f1_score

from hack4hack.config import (
    EVAL_LOG_FILE,
    N_SPLITS,
    RANDOM_STATE,
    REPORTS_DIR,
    VALID_LABELS,
)

EVAL_RESULTS_V2_FILE: Path = REPORTS_DIR / "eval_results_v2.json"
DEFAULT_STD_PENALTY: float = 0.15


@dataclass
class FoldEvalMetrics:
    """Summary of OOF and per-fold Macro-F1 metrics including variance penalty."""

    oof_macro_f1: float
    fold_f1_mean: float
    fold_f1_std: float
    penalized_score: float
    fold_scores: list[float]
    per_class_f1: dict[str, float]


def evaluate_oof_folds(
    y_true_idx: np.ndarray,
    oof_probs: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    class_weights: np.ndarray | None = None,
    std_penalty: float = DEFAULT_STD_PENALTY,
) -> FoldEvalMetrics:
    """Compute overall OOF Macro-F1, fold mean/std, and variance-penalized CV score."""
    probs = oof_probs.astype(np.float64, copy=False)
    if class_weights is not None:
        probs = probs * np.asarray(class_weights, dtype=np.float64)[None, :]
    preds = np.argmax(probs, axis=1)

    labels_list = list(range(len(VALID_LABELS)))
    oof_macro = float(f1_score(y_true_idx, preds, labels=labels_list, average="macro"))
    per_cls_arr = f1_score(y_true_idx, preds, labels=labels_list, average=None)
    per_class = {lbl: float(per_cls_arr[i]) for i, lbl in enumerate(VALID_LABELS)}

    fold_scores: list[float] = []
    for _, va_idx in splits:
        f_val = float(
            f1_score(y_true_idx[va_idx], preds[va_idx], labels=labels_list, average="macro")
        )
        fold_scores.append(f_val)

    f_mean = float(np.mean(fold_scores))
    f_std = float(np.std(fold_scores))
    penalized = float(f_mean - std_penalty * f_std)
    return FoldEvalMetrics(
        oof_macro_f1=oof_macro,
        fold_f1_mean=f_mean,
        fold_f1_std=f_std,
        penalized_score=penalized,
        fold_scores=fold_scores,
        per_class_f1=per_class,
    )


def record_v2_iteration(
    iter_id: str,
    name: str,
    models_dict: dict[str, float],
    oof_probs: np.ndarray,
    y_true_idx: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    notes: str,
    public_lb: float | None = None,
    class_weights: np.ndarray | None = None,
    json_path: Path | None = None,
    log_path: Path | None = None,
) -> FoldEvalMetrics:
    """Evaluate OOF metrics and upsert a V2 iteration entry in eval_results_v2.json & EVALUATION_LOG.md."""
    metrics = evaluate_oof_folds(y_true_idx, oof_probs, splits, class_weights=class_weights)
    target_json = json_path if json_path is not None else EVAL_RESULTS_V2_FILE
    target_log = log_path if log_path is not None else EVAL_LOG_FILE

    target_json.parent.mkdir(parents=True, exist_ok=True)
    if target_json.is_file():
        payload: dict[str, Any] = json.loads(target_json.read_text(encoding="utf-8"))
    else:
        payload = {
            "metric": "macro_f1",
            "n_splits": len(splits) if splits else N_SPLITS,
            "random_state": RANDOM_STATE,
            "classes": list(VALID_LABELS),
            "v1_best_oof": 0.964065,
            "v1_best_public_lb": 0.9775,
            "iterations": [],
        }

    entry = {
        "id": iter_id,
        "name": name,
        "oof_macro_f1": round(metrics.oof_macro_f1, 6),
        "fold_f1_mean": round(metrics.fold_f1_mean, 6),
        "fold_f1_std": round(metrics.fold_f1_std, 6),
        "penalized_score": round(metrics.penalized_score, 6),
        "fold_scores": [round(s, 6) for s in metrics.fold_scores],
        "public_lb": public_lb,
        "per_class_f1": {k: round(v, 6) for k, v in metrics.per_class_f1.items()},
        "models": {k: round(float(v), 6) for k, v in models_dict.items()},
        "notes": notes,
    }

    existing = [it for it in payload["iterations"] if it.get("id") != iter_id]
    existing.append(entry)
    payload["iterations"] = existing
    target_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Render V2 section into EVALUATION_LOG.md without disturbing V1 rows 1..4
    if target_log.is_file():
        raw_md = target_log.read_text(encoding="utf-8")
        marker = "\n## V2 Progression (0.99+ Campaign)"
        base_md = raw_md.split(marker)[0].rstrip()
    else:
        base_md = "# Factory Doctor — Evaluation Log"

    lines = [
        base_md,
        "",
        "## V2 Progression (0.99+ Campaign)",
        "",
        "| ID | Name | OOF Macro-F1 | Fold Mean ± Std | Penalized | healthy | imbalance | misalignment | bearing_fault | looseness |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for it in payload["iterations"]:
        pc = it["per_class_f1"]
        lines.append(
            f"| `{it['id']}` | {it['name']} | **{it['oof_macro_f1']:.4f}** | "
            f"{it['fold_f1_mean']:.4f} ± {it['fold_f1_std']:.4f} | {it['penalized_score']:.4f} | "
            f"{pc['healthy']:.4f} | {pc['imbalance']:.4f} | {pc['misalignment']:.4f} | "
            f"{pc['bearing_fault']:.4f} | {pc['looseness']:.4f} |"
        )
    lines.append("")
    lines.append("### V2 Iteration Notes")
    for it in payload["iterations"]:
        lines.append(f"- **`{it['id']}`** ({it['name']}): OOF=`{it['oof_macro_f1']:.6f}`, {it['notes']}")

    target_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics
