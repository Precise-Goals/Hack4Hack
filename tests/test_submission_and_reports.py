"""Black-box acceptance tests for submission.csv, evaluation reports, and documentation."""

from __future__ import annotations

import json

import pandas as pd

from hack4hack.config import (
    EVAL_LOG_FILE,
    EVAL_RESULTS_FILE,
    N_SPLITS,
    PROJECT_ROOT,
    RANDOM_STATE,
    SUBMISSION_FILE,
    VALID_LABELS,
)
from hack4hack.data import load_machines, load_sample_submission


def test_submission_csv_format_and_alignment() -> None:
    """submission.csv has exact header 'id,label', 10,000 aligned rows, and valid labels."""
    assert SUBMISSION_FILE.is_file(), f"Missing {SUBMISSION_FILE}"

    lines = SUBMISSION_FILE.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10_001, f"Expected 10,001 lines (header + 10,000 rows), got {len(lines)}"
    assert lines[0] == "id,label", f"Unexpected submission header: {lines[0]!r}"

    sub = pd.read_csv(SUBMISSION_FILE)
    assert list(sub.columns) == ["id", "label"]
    assert len(sub) == 10_000
    assert sub["id"].isna().sum() == 0
    assert sub["label"].isna().sum() == 0
    assert sub["id"].is_unique

    sample_sub = load_sample_submission()
    test_df = load_machines("test")
    assert (sub["id"].astype(str).to_numpy() == sample_sub["id"].to_numpy()).all()
    assert (sub["id"].astype(str).to_numpy() == test_df["id"].to_numpy()).all()

    predicted_labels = set(sub["label"].astype(str).unique())
    assert predicted_labels.issubset(set(VALID_LABELS))
    assert len(predicted_labels) == len(VALID_LABELS)


def test_eval_results_json_schema_and_progression() -> None:
    """reports/eval_results.json matches Section 3.1 schema across Iterations 1-4 with F1 gain."""
    assert EVAL_RESULTS_FILE.is_file(), f"Missing {EVAL_RESULTS_FILE}"
    data = json.loads(EVAL_RESULTS_FILE.read_text(encoding="utf-8"))

    assert data["metric"] == "macro_f1"
    assert data["n_splits"] == N_SPLITS
    assert data["random_state"] == RANDOM_STATE
    assert data["classes"] == list(VALID_LABELS)

    iterations = data["iterations"]
    assert isinstance(iterations, list)
    assert len(iterations) == 4

    expected_ids = [
        "iter_1_baseline",
        "iter_2_physics_lgbm",
        "iter_3_gbdt_suite",
        "iter_4_cnn_ensemble",
    ]
    for idx, (entry, exp_id) in enumerate(zip(iterations, expected_ids, strict=True), start=1):
        assert entry["iteration"] == idx
        assert entry["id"] == exp_id
        assert isinstance(entry["name"], str) and len(entry["name"].strip()) > 0
        assert isinstance(entry["models"], dict) and len(entry["models"]) > 0

        macro_f1 = float(entry["oof_macro_f1"])
        assert 0.0 <= macro_f1 <= 1.0

        per_class = entry["per_class_f1"]
        assert set(per_class.keys()) == set(VALID_LABELS)
        for cls_f1 in per_class.values():
            assert 0.0 <= float(cls_f1) <= 1.0

    # Strict measurable improvement from baseline to final ensemble
    assert float(iterations[-1]["oof_macro_f1"]) > float(iterations[0]["oof_macro_f1"])


def test_plan_and_evaluation_log_exist_and_non_empty() -> None:
    """PLAN_AND_APPROACH.md and reports/EVALUATION_LOG.md exist and are non-empty."""
    plan_path = PROJECT_ROOT / "PLAN_AND_APPROACH.md"
    assert plan_path.is_file(), f"Missing {plan_path}"
    plan_text = plan_path.read_text(encoding="utf-8").strip()
    assert len(plan_text) > 500

    assert EVAL_LOG_FILE.is_file(), f"Missing {EVAL_LOG_FILE}"
    log_text = EVAL_LOG_FILE.read_text(encoding="utf-8").strip()
    assert len(log_text) > 200
    for iter_id in (
        "iter_1_baseline",
        "iter_2_physics_lgbm",
        "iter_3_gbdt_suite",
        "iter_4_cnn_ensemble",
    ):
        assert iter_id in log_text
