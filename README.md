# NLP-NER Pipeline for ESG/CSRD Sustainability Report Analysis

**Trabajo de Fin de Grado (Double Bachelor's Thesis)**
Computer Science Engineering & Business Administration and Management
Universidad de Alcala (UAH)

**Author:** Sergio Alonso Zarcero

---

## Abstract

End-to-end NLP system that extracts, labels, and semantically maps
sustainability-related entities from corporate PDF reports against the
**European Sustainability Reporting Standards (ESRS)** taxonomy. The
pipeline trains a custom **spaCy NER** model on manually curated data,
identifies strategic objectives from entity chains, and classifies them
into ESRS standards and subtopics using **sentence-transformer**
embeddings with hierarchical cosine-similarity search.

The **default project** processes reports sourced from the **Global
Industry Classification Standard (GICS)** dataset to train and evaluate
the NER model.

## Tech Stack

| Layer | Technologies |
|-------|-------------|
| NLP / NER | spaCy (custom NER + EntityRuler), spaCy-layout, pypdf |
| Semantic mapping | sentence-transformers (all-MiniLM-L6-v2), scikit-learn |
| Dashboards | Streamlit, Plotly, Altair, Matplotlib, Seaborn |
| CLI | Rich, tqdm |
| Compute | PyTorch (MPS / CUDA / CPU auto-detection) |
| Data | Pandas, NumPy |

## Repository Structure

```text
.
├── core/                   # Shared library (constants, ESRS taxonomy,
│   ├── constants.py        #   NLP helpers, model registry, UI helpers)
│   ├── esrs_knowledge.py
│   ├── models_registry.py
│   ├── nlp_helpers.py
│   └── ui_helpers.py
│
├── default/                # Default project — GICS-based training & inference
│   ├── run_tool.py         #   CLI entry point
│   ├── pipeline.py         #   5-phase pipeline (PDF → TXT → NER → OBJ → ESRS)
│   ├── dashboard.py        #   Streamlit dashboard
│   ├── config.py
│   ├── training/           #   Phase scripts + extras (statistics, comparison)
│   └── data/               #   raw/ intermediate/ results/ training/ figures/
│
├── models/                 # Trained spaCy NER models (Git LFS)
├── requirements.txt
└── .gitattributes          # Git LFS tracking rules
```

## Quick Start

```bash
# 1. Clone and enter the repository
git clone <repo-url>
cd nlp-ner-pipeline-esrs-analysis

# 2. Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Download the spaCy base model
python -m spacy download en_core_web_sm

# 4. Run the default pipeline (GICS)
python default/run_tool.py

# 5. Launch the dashboard
streamlit run default/dashboard.py
```

## Modules

### Default Project (`default/`)

Processes sustainability reports from **GICS** companies (AstraZeneca,
Capgemini, Iberdrola, Inditex, Linde, Nestle, Santander, Shell,
Siemens, Telefonica, Vonovia). Includes the full training pipeline
(phases 1-5) and a Streamlit dashboard for result exploration.

See [`default/README.md`](default/README.md) for detailed training
instructions.

## License

This project is part of an academic thesis at Universidad de Alcala.
