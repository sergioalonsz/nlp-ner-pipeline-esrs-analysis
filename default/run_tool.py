"""CLI entry point for the default project."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from default.pipeline import main_menu  # noqa: E402


if __name__ == "__main__":
    main_menu()
