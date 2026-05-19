from pathlib import Path

from core.models_registry import DEFAULT_MODEL_NAME, get_model_path

PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent

DATA_DIR = PROJECT_DIR / "data"
RAW_PDF_DIR = DATA_DIR / "raw"
INTERMEDIATE_TXT_DIR = DATA_DIR / "intermediate" / "txt"
INTERMEDIATE_PREANNOTATED_DIR = DATA_DIR / "intermediate" / "preannotated"
RESULTS_JSON_DIR = DATA_DIR / "results" / "final_json"
FIGURES_DIR = DATA_DIR / "figures"

TRAINING_DIR = DATA_DIR / "training"
GOLD_STANDARD_PATH = TRAINING_DIR / "gold_standard_labelstudio.json"
MODEL_OUTPUTS_DIR = TRAINING_DIR / "model_outputs"

MODEL_NAME = DEFAULT_MODEL_NAME
MODEL_PATH = get_model_path(MODEL_NAME)

DASHBOARD_SCRIPT = PROJECT_DIR / "dashboard.py"
