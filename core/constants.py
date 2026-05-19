"""Shared constants for NER entity labels, ESRS mapping thresholds, and displaCy colours."""

SPACY_LAYOUT_MODEL: str = "en_core_web_sm"

ALLOWED_ENTITIES_MAP = {"VOBJ", "IND", "REG", "METRIC", "STK", "ORG", "GPE", "DATE"}
MAPPABLE_ENTITY_LABELS = {"IND", "STK"}
TRIGGER_LABELS = {"VOBJ", "IND"}
KEY_LABELS = {"IND", "METRIC"}
MAX_GAP_CHARS = 25

DISPLACY_COLORS = {
    "IND": "#85C1E9",
    "VOBJ": "#F5B041",
    "METRIC": "#82E0AA",
    "STK": "#D7BDE2",
    "OBJ": "#E74C3C",
    "REG": "#AED6F1",
}
DISPLACY_OPTIONS = {"colors": DISPLACY_COLORS}
