"""Project configuration, domain vocabularies, and canonical file paths."""

from __future__ import annotations

from pathlib import Path

VALID_LABELS: tuple[str, ...] = (
    "healthy",
    "imbalance",
    "misalignment",
    "bearing_fault",
    "looseness",
)

MACHINE_TYPES: tuple[str, ...] = (
    "pump",
    "fan",
    "compressor",
    "conveyor_motor",
)

BEARING_MODELS: tuple[str, ...] = (
    "6205",
    "6206",
    "6305",
    "6308",
    "NU206",
    "22310",
)

SENSOR_MOUNTS: tuple[str, ...] = (
    "bearing_housing",
    "motor_base",
)

FS: int = 2048
N_SAMPLES: int = 2048
RANDOM_STATE: int = 42
N_SPLITS: int = 5
EPS: float = 1e-8
DEFAULT_BATCH_SIZE: int = 1000
MAX_CURATED_CSV_BYTES: int = 45 * 1024 * 1024  # 45 MiB GitHub tracking cap

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_CURATED_DIR: Path = PROJECT_ROOT / "data" / "curated"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"

TRAIN_VIBRATION_FILE: Path = PROJECT_ROOT / "train_vibration.npy"
TEST_VIBRATION_FILE: Path = PROJECT_ROOT / "test_vibration.npy"
TRAIN_MACHINES_FILE: Path = PROJECT_ROOT / "train_machines.csv"
TEST_MACHINES_FILE: Path = PROJECT_ROOT / "test_machines.csv"
BEARINGS_FILE: Path = PROJECT_ROOT / "bearings.csv"
SAMPLE_SUBMISSION_FILE: Path = PROJECT_ROOT / "sample_submission.csv"

CURATED_TRAIN_FILE: Path = DATA_CURATED_DIR / "curated_train_features.csv"
CURATED_TEST_FILE: Path = DATA_CURATED_DIR / "curated_test_features.csv"
SUBMISSION_FILE: Path = PROJECT_ROOT / "submission.csv"
EVAL_RESULTS_FILE: Path = REPORTS_DIR / "eval_results.json"
EVAL_LOG_FILE: Path = REPORTS_DIR / "EVALUATION_LOG.md"
