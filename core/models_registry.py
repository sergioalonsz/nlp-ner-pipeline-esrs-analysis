"""Model registry: resolves trained spaCy model paths and detects compute devices."""

import os
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR: Path = REPO_ROOT / "models"
DEFAULT_MODEL_NAME: str = "modelo_e30_b32_d0.3_rF"


def get_models_dir() -> Path:
    """Return the models directory, honouring the ``MODELS_DIR`` env var.

    Returns:
        Path to the directory containing trained spaCy NER models.
    """
    env = os.environ.get("MODELS_DIR")
    return Path(env) if env else DEFAULT_MODELS_DIR


def get_model_path(name: str = DEFAULT_MODEL_NAME) -> Path:
    """Build the full path to a specific trained model.

    Args:
        name: Model folder name inside the models directory.

    Returns:
        Absolute path to the requested model.
    """
    return get_models_dir() / name


def detect_device() -> str:
    """Auto-detect the best available compute device for PyTorch.

    Returns:
        ``"mps"`` on Apple Silicon, ``"cuda"`` when a GPU is available,
        or ``"cpu"`` as fallback.
    """
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"
