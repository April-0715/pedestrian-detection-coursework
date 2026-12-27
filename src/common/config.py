"""Global paths and constants for the pedestrian detection project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
IMAGES_DIR = PROCESSED_DIR / "images"
LABELS_DIR = PROCESSED_DIR / "labels"
ANNOT_DIR = PROCESSED_DIR / "annotations"
SPLITS_DIR = PROCESSED_DIR / "splits"
STATS_DIR = PROCESSED_DIR / "stats"
AUG_DIR = DATA_DIR / "augmented"
SAMPLES_DIR = DATA_DIR / "samples"

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
LOGS_DIR = ROOT / "logs"

SYSTEM_DIR = ROOT / "src" / "system"
DOCS_DIR = ROOT / "docs"
SNAPSHOTS_DIR = ROOT / "snapshots"

# Dataset sources
PENN_FUDAN_RAW = RAW_DIR / "penn_fudan" / "extracted" / "PennFudanPed"
MOT17_RAW = RAW_DIR / "mot17" / "ablation"
WIDER_PERSON_PARQUET = (
    RAW_DIR / "widerperson" / "data" / "validation-00000-of-00001.parquet"
)

# Unified class: single "person" class for detection; original category kept for type statistics.
CLASS_NAMES = ["person"]

WP_CATEGORY_MAP = {
    0: "pedestrian",
    1: "rider",
    2: "partially-visible-person",
    3: "crowd",
}

SEED = 42
# Split ratios per dataset (train / val / test)
SPLIT_RATIOS = (0.70, 0.15, 0.15)

# Sampling controls
MOT17_FRAME_STEP = 5       # keep every 5th frame -> ~60 frames from MOT17-02
WP_SAMPLE_IMAGES = 400     # sampled from 1000 validation images for training/eval
AUG_SAMPLE_IMAGES = 60     # number of images expanded offline as augmentation demo

# Model training defaults (v1.2 improved configuration; v1.0 baseline archived in results/metrics/archive)
YOLO_IMGSZ = 416
YOLO_EPOCHS = 16
YOLO_BATCH = 16
SSD_IMGSZ = 320
SSD_EPOCHS = 10
SSD_TRAIN_MAX = 440        # full train split; v1.0 baseline used 4 epochs / 400 images
EVAL_IOU = 0.5
EVAL_CONF = 0.25


def ensure_dirs() -> None:
    for d in [
        IMAGES_DIR, LABELS_DIR, ANNOT_DIR, SPLITS_DIR, STATS_DIR, AUG_DIR,
        SAMPLES_DIR, MODELS_DIR, METRICS_DIR, FIGURES_DIR, PREDICTIONS_DIR,
        LOGS_DIR, DOCS_DIR, SNAPSHOTS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
