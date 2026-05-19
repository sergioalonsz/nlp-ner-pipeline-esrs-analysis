# Default Project — GICS ESG/CSRD Training & Inference

This project processes sustainability reports sourced from the **Global
Industry Classification Standard (GICS)** dataset. It extracts text from
PDFs, trains a custom spaCy NER model on manually curated annotations,
identifies strategic objectives from entity chains, and maps them against
the **ESRS** taxonomy using sentence-transformer embeddings.

Companies included: AstraZeneca, Capgemini, Iberdrola, Inditex, Linde,
Nestle, Santander, Shell, Siemens, Telefonica, Vonovia.

## Entry point

```bash
python default/run_tool.py
```

## Dashboard

```bash
streamlit run default/dashboard.py
```

## Data layout

```text
default/data/
├── raw/                  # Source PDF reports
├── intermediate/
│   ├── txt/              # Extracted sentences (phase 1 output)
│   └── preannotated/     # Pre-annotated JSON for Label Studio (phase 2 output)
├── results/
│   └── final_json/       # Pipeline inference results
├── training/
│   ├── gold_standard_labelstudio.json   # Curated Label Studio export
│   ├── model_outputs/                   # Phase output JSONs + classified report
│   └── registro_experimentos.csv        # Experiment tracker
└── figures/              # Generated charts (fase4/, fase5/, extra/)
```

## Training phases

Run from the repo root with the virtual environment active:

```bash
# Phase 1 — PDF to text
python default/training/phase1_extraction.py

# Phase 2 — Pre-annotation (spaCy NER + EntityRuler)
python default/training/phase2_preannotation.py

# Phase 3 — Custom NER training
python default/training/phase3_training.py \
    --epochs 30 --batch_size 32 --dropout 0.3 \
    --reiniciar_ner 1 \
    --input_json default/data/training/gold_standard_labelstudio.json

# Phase 4 — Objective extraction
python default/training/phase4_objectives.py

# Phase 5 — ESRS semantic mapping
python default/training/phase5_mapping.py
```

## Statistics / extras

```bash
python default/training/extras/phase4_stats.py
python default/training/extras/phase5_stats.py
python default/training/extras/generate_model_comparison.py
python default/training/extras/label_studio_stats.py
```
