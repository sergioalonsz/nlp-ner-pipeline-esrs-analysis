# -*- coding: utf-8 -*-
import spacy
from spacy.training.example import Example
from spacy.scorer import Scorer
import json
import random
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import argparse
from sklearn.metrics import confusion_matrix
from spacy.training import offsets_to_biluo_tags
from pathlib import Path

from core.models_registry import get_models_dir
from default import config

MODELS_DIR = get_models_dir()
TRAINING_DIR = config.TRAINING_DIR

# --- Seed for reproducibility ---
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
spacy.util.fix_random_seed(RANDOM_SEED)


# --- 1. Configuration and Constants ---

# Base model 'en_core_web_lg' entities to exclude for noise reduction
ENTITIES_TO_EXCLUDE = [
    'LAW', 'EVENT', 'FAC', 'LANGUAGE', 'LOC', 'MONEY', 'NOPR',
    'ORDINAL', 'PERCENT', 'PERSON', 'PRODUCT', 'QUANTITY', 'TIME', 'WORK_OF_ART', 'REG'
]



REG_PATTERNS = [
    # --- 1. DYNAMIC GENERIC RULES (OPTIMIZED - OPTION 1) ---
    
    # 1.A. Regulations with numbers, allowing intermediate text or punctuation
    # Matches: "Directive 2014/95/EU", "Regulation (EU) 2019/2088", "Law of 2023"
    {"label": "REG", "pattern": [
        {"lower": {"IN": ["regulation", "directive", "law", "act", "decree"]}}, # 1. Keyword
        {"IS_PUNCT": True, "OP": "?"},  # 2. Optional punctuation (e.g. '(' )
        {"IS_ALPHA": True, "OP": "*"},  # 3. Optional intermediate text (e.g. 'EU', 'of', 'the')
        {"IS_PUNCT": True, "OP": "?"},  # 4. Optional punctuation (e.g. ')' )
        {"TEXT": {"REGEX": ".*[0-9].*"}} # 5. The token containing the number
    ]},

    # 1.B. Regulations followed only by (EU) or (UE) without a number (safety net if the regulation ends there)
    # Catches: "Regulation (EU)", "Directive (UE)"
    {"label": "REG", "pattern": [
        {"lower": {"IN": ["regulation", "directive"]}}, 
        {"text": "("}, 
        {"lower": {"IN": ["eu", "ue"]}}, 
        {"text": ")"}
    ]},

    # --- 2. SPECIFIC STANDARDS AND REGULATIONS ---
    
    # Original Frameworks
    {"label": "REG", "pattern": "GRI"},
    {"label": "REG", "pattern": "Global Reporting Initiative"},
    {"label": "REG", "pattern": "SASB"},
    {"label": "REG", "pattern": "Sustainability Accounting Standards Board"},
    {"label": "REG", "pattern": "TCFD"},
    {"label": "REG", "pattern": "Task Force on Climate-related Financial Disclosures"},
    {"label": "REG", "pattern": "CDP"},
    {"label": "REG", "pattern": "Carbon Disclosure Project"},
    {"label": "REG", "pattern": "ISSB"},
    {"label": "REG", "pattern": "International Sustainability Standards Board"},
    {"label": "REG", "pattern": "IFRS S1"},
    {"label": "REG", "pattern": "IFRS S2"},
    {"label": "REG", "pattern": "Integrated Reporting Framework"},
    {"label": "REG", "pattern": "IR"},
    {"label": "REG", "pattern": "CDSB"},
    {"label": "REG", "pattern": "Climate Disclosure Standards Board"},
    {"label": "REG", "pattern": "UN Global Compact"},
    {"label": "REG", "pattern": "ODS"},
    {"label": "REG", "pattern": "Objetivos de Desarrollo Sostenible"},
    {"label": "REG", "pattern": "SDGs"},
    {"label": "REG", "pattern": "Principios de Ecuador"},
    {"label": "REG", "pattern": "GRESB"},
    {"label": "REG", "pattern": "Global Real Estate Sustainability Benchmark"},
    {"label": "REG", "pattern": "ISO 14001"},
    {"label": "REG", "pattern": "ISO 45001"},
    {"label": "REG", "pattern": "ISO 26000"},
    {"label": "REG", "pattern": "CSRD"},
    {"label": "REG", "pattern": "Corporate Sustainability Reporting Directive"},
    {"label": "REG", "pattern": "ESRS"},
    {"label": "REG", "pattern": "European Sustainability Reporting Standards"},
    {"label": "REG", "pattern": "SFDR"},
    {"label": "REG", "pattern": "Sustainable Finance Disclosure Regulation"},
    {"label": "REG", "pattern": "EU Taxonomy"},
    {"label": "REG", "pattern": "Taxonomía de la UE"},
    {"label": "REG", "pattern": "NFRD"},
    {"label": "REG", "pattern": "Non-Financial Reporting Directive"},
    {"label": "REG", "pattern": "CSDDD"},
    {"label": "REG", "pattern": "Corporate Sustainability Due Diligence Directive"},
    {"label": "REG", "pattern": "CBAM"},
    {"label": "REG", "pattern": "Carbon Border Adjustment Mechanism"},
    {"label": "REG", "pattern": "EU Green Claims Directive"},
    {"label": "REG", "pattern": "Green Claims Directive"},
    {"label": "REG", "pattern": "EU Deforestation-free Regulation"},
    {"label": "REG", "pattern": "EUDR"},
    {"label": "REG", "pattern": "EU Ecodesign for Sustainable Products"},
    {"label": "REG", "pattern": "ESPR"},
    {"label": "REG", "pattern": "Packaging and Packaging Waste Regulation"},
    {"label": "REG", "pattern": "PPWR"},
    {"label": "REG", "pattern": "Fit for 55 Package"},

    # --- NEW ADDITIONS (Highly probable ESG frameworks in this context) ---
    
    # Nature and Biodiversity (TCFD sibling)
    {"label": "REG", "pattern": "TNFD"},
    {"label": "REG", "pattern": "Taskforce on Nature-related Financial Disclosures"},
    
    # Carbon Emissions and Targets
    {"label": "REG", "pattern": "GHG Protocol"},
    {"label": "REG", "pattern": "Greenhouse Gas Protocol"},
    {"label": "REG", "pattern": "SBTi"},
    {"label": "REG", "pattern": "Science Based Targets initiative"},
    
    # Responsible Investment and Reporting
    {"label": "REG", "pattern": "PRI"},
    {"label": "REG", "pattern": "Principles for Responsible Investment"},
    {"label": "REG", "pattern": "EFRAG"},
    {"label": "REG", "pattern": "European Financial Reporting Advisory Group"},
    
    # EU Energy and Building Directives
    {"label": "REG", "pattern": "EPBD"},
    {"label": "REG", "pattern": "Energy Performance of Buildings Directive"},
    {"label": "REG", "pattern": "EED"},
    {"label": "REG", "pattern": "Energy Efficiency Directive"}
]

# --- 2. Data Processing Functions ---

def load_json_data(filepath):
    """Carga y valida el archivo JSON de entrada."""
    print(f"Cargando datos desde: {filepath}")
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error crítico: No se encontró el archivo en {filepath}")
        exit()
    except json.JSONDecodeError:
        print(f"Error crítico: Formato JSON inválido en {filepath}")
        exit()

def convert_to_spacy(data_from_json):
    """
    Convierte el formato de exportación de Label Studio al formato de entrenamiento de spaCy.
    Excluimos 'REG' junto con las otras entidades para ignorarlo completamente en entrenamiento y evaluación.
    Esto evita que el NER lo confunda con IND u ORG, y el EntityRuler lo maneja en inferencia.
    """
    dataset = []
    print(f"Filtrando entidades excluidas: {ENTITIES_TO_EXCLUDE}")
    
    for item in data_from_json:
        text = item["text"]
        entities = []
        
        for ann in item.get("label", []):
            if ann.get("labels"):
                label = ann["labels"][0]
                # Only add the entity if it is not in the exclusion list
                if label not in ENTITIES_TO_EXCLUDE:
                    entities.append((ann["start"], ann["end"], label))
                    
        dataset.append((text, {"entities": entities}))
    
    return dataset

# --- 3. Main Execution ---

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Se esperaba un valor booleano (True/False, 1/0).')

if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Entrenamiento de modelo NER con spaCy. Proporciona todos los parámetros requeridos.")

    parser.add_argument('--epochs', type=int, required=True, help='Número de épocas de entrenamiento (ej: 30)')
    parser.add_argument('--batch_size', type=int, required=True, help='Tamaño del batch (ej: 32)')
    parser.add_argument('--dropout', type=float, required=True, help='Tasa de dropout (ej: 0.3)')
    parser.add_argument('--reiniciar_ner', type=str2bool, required=True, help='1 para entrenar desde cero, 0 para fine-tuning')
    parser.add_argument('--input_json', type=str, required=True, help='Ruta al archivo JSON de datos etiquetados (ej: /Users/sergioalonsz/Downloads/datos_etiquetados.json)')

    args = parser.parse_args()

    # Assign variables from arguments (replaces hardcoded ones)
    EPOCHS = args.epochs
    BATCH_SIZE = args.batch_size
    DROPOUT = args.dropout
    REINICIAR_NER = args.reiniciar_ner

    # Format the boolean to 'T' or 'F' to keep the name short
    r_str = "T" if REINICIAR_NER else "F"

    # Generate the dynamic folder name (same as before)
    folder_name = f"modelo_e{EPOCHS}_b{BATCH_SIZE}_d{DROPOUT}_r{r_str}"

    # Create paths automatically
    OUTPUT_MODEL = MODELS_DIR / folder_name
    OUTPUT_MODEL.mkdir(parents=True, exist_ok=True)

    PLOTS_DIR = OUTPUT_MODEL / "graficos"
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_JSON_PATH = TRAINING_DIR / "model_outputs" / f"resultados_{folder_name}.json"
    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)

    INPUT_JSON = Path(args.input_json)  # Now from argument

    print(f"Ejecución iniciada. Los resultados se guardarán en: {OUTPUT_MODEL}")

    # A. Data loading and preparation
    raw_data = load_json_data(INPUT_JSON)
    dataset = convert_to_spacy(raw_data)
    random.shuffle(dataset)

    # B. Dataset split (70% Train, 15% Dev, 15% Test)
    n = len(dataset)
    train_end = int(n * 0.70)
    dev_end = int(n * 0.85)

    train_data = dataset[:train_end]
    dev_data   = dataset[train_end:dev_end]
    test_data  = dataset[dev_end:]

    print(f"\nResumen de partición de datos:")
    print(f" - Total: {n}")
    print(f" - Entrenamiento: {len(train_data)}")
    print(f" - Validación:    {len(dev_data)}")
    print(f" - Prueba:        {len(test_data)}")
# C. Hybrid Model Initialization
    print("\nInicializando pipeline 'en_core_web_lg'...")
    nlp = spacy.load("en_core_web_lg")

    if REINICIAR_NER:
        print(">>> MODO: Entrenar NER desde CERO (Se conservan los vectores de palabras)")
        # 1. Remove the pre-trained statistical NER
        if "ner" in nlp.pipe_names:
            nlp.remove_pipe("ner")
        
        # 2. Add a completely empty NER
        ner = nlp.add_pipe("ner", last=True)
        
        # 3. Teach it the labels it needs to learn
        existing_labels = set()
        new_labels = {lbl for _, ann in train_data for _, _, lbl in ann["entities"]}
        for label in new_labels:
            ner.add_label(label)
            
        # 4. Initialize its weights (requires passing some examples)
        train_examples_init = [Example.from_dict(nlp.make_doc(text), annot) for text, annot in train_data]

        optimizer = nlp.initialize(lambda: train_examples_init)
        
    else:
        print(">>> MODO: Fine-tuning (Ajuste fino del NER pre-entrenado)")
        if "ner" not in nlp.pipe_names:
            print("Error: El modelo base no contiene un componente NER.")
            exit()
        ner = nlp.get_pipe("ner")

        existing_labels = set(ner.labels)
        new_labels = {lbl for _, ann in train_data for _, _, lbl in ann["entities"]}

        


        for label in new_labels:
            if label not in existing_labels:
                ner.add_label(label)

        optimizer = nlp.resume_training()


    # Entity Ruler configuration (common for both modes)
    config_ruler = {"overwrite_ents": True}
    ruler = nlp.add_pipe("entity_ruler", after="ner", config=config_ruler)
    ruler.add_patterns(REG_PATTERNS)
    print("Entity Ruler configurado e integrado en el pipeline.")

    # Evaluation data preparation (Gold Standard with all labels)
    dev_examples_gold = [Example.from_dict(nlp.make_doc(text), annot) for text, annot in dev_data]
    test_examples_gold = [Example.from_dict(nlp.make_doc(text), annot) for text, annot in test_data]

    # D. Training Loop (Fine-tuning)
    print(f"\nIniciando entrenamiento del componente NER ({EPOCHS} épocas)...")
    
    other_pipes = [pipe for pipe in nlp.pipe_names if pipe != "ner"]
    best_f1 = 0.0
  
    
    # Lists for the plot
    history_epochs = []
    history_loss = []
    history_f1 = []

    for epoch in range(EPOCHS):
        random.shuffle(train_data)
        losses = {}

        with nlp.disable_pipes(*other_pipes):
            for i in range(0, len(train_data), BATCH_SIZE):
                batch = train_data[i:i + BATCH_SIZE]
                examples = []
                for text, annot in batch:
                    examples.append(Example.from_dict(nlp.make_doc(text), annot))
                
                nlp.update(examples, drop=DROPOUT, losses=losses, sgd=optimizer)

        with nlp.disable_pipes("entity_ruler"):
            scores = nlp.evaluate(dev_examples_gold)
        f1 = scores["ents_f"]
        
        # Save epoch data
        history_epochs.append(epoch + 1)
        history_loss.append(losses.get('ner', 0))
        history_f1.append(f1)
        
        print(f"Época {epoch+1:02d} | Loss: {losses.get('ner',0):8.2f} | Dev F1: {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            nlp.to_disk(OUTPUT_MODEL)

    # ---> GENERATE LEARNING CURVE PLOT <---
    fig, ax1 = plt.subplots(figsize=(10, 5))

    color = 'tab:red'
    ax1.set_xlabel('Épocas')
    ax1.set_ylabel('Pérdida (Loss)', color=color)
    ax1.plot(history_epochs, history_loss, color=color, marker='o', label='Loss')
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()  
    color = 'tab:blue'
    ax2.set_ylabel('F1-Score (Validación)', color=color)  
    ax2.plot(history_epochs, history_f1, color=color, marker='s', label='F1-Score')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title(f'Curva de Aprendizaje del Modelo NER ({folder_name})')
    fig.tight_layout()  
    plt.savefig(PLOTS_DIR / "curva_aprendizaje.png", dpi=300)
    plt.close('all')

    # E. Final Evaluation (Test Set)
    print("\n" + "="*60)
    print("EVALUACIÓN FINAL (CONJUNTO DE PRUEBA)")
    print("="*60)

    # Load the best model saved to disk
    final_nlp = spacy.load(OUTPUT_MODEL)
    with final_nlp.disable_pipes("entity_ruler"):
        test_scores = final_nlp.evaluate(test_examples_gold)

    # ---> GENERATE RESULTS TABLE IMAGE <---
    metrics_data = []
    if 'ents_per_type' in test_scores:
        for label, m in sorted(test_scores["ents_per_type"].items()):
            metrics_data.append([label, f"{m['p']:.4f}", f"{m['r']:.4f}", f"{m['f']:.4f}"])
    
     
    metrics_data.append(["GLOBAL", f"{test_scores['ents_p']:.4f}", f"{test_scores['ents_r']:.4f}", f"{test_scores['ents_f']:.4f}"])
    
    fig, ax = plt.subplots(figsize=(8, len(metrics_data) * 0.5 + 1))
    ax.axis('tight')
    ax.axis('off')
    table = ax.table(cellText=metrics_data, colLabels=["Entidad", "Precisión", "Exhaustividad", "F1-Score"], loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    plt.title(f"Métricas de Evaluación (Conjunto de Prueba) - {folder_name}", pad=20)
    plt.savefig(PLOTS_DIR / "tabla_metricas.png", bbox_inches="tight", dpi=300)
    plt.close('all')

    # ---> GENERATE CONFUSION MATRIX (Token level) <---
    y_true = []
    y_pred = []

    for text, annot in test_data:
        with final_nlp.disable_pipes("entity_ruler"):
            doc = final_nlp(text)
        
        # Get the real (Gold) labels aligned to spaCy tokens
        gold_tags = offsets_to_biluo_tags(doc, annot["entities"])
        
        # Clean BIO tags (e.g. from "B-IND" to "IND", "O" stays "O")
        # If a token doesn't align well, spaCy returns "-", we treat it as "O"
        gold_clean = [t.split("-")[-1] if t not in ("O", "-") else "O" for t in gold_tags]
        
        # Get model predictions
        pred_clean = [token.ent_type_ if token.ent_type_ else "O" for token in doc]
        
        y_true.extend(gold_clean)
        y_pred.extend(pred_clean)

    # Identify all unique labels that exist
    etiquetas = sorted(list(set(y_true + y_pred)))
    
    # Compute matrix
    cm = confusion_matrix(y_true, y_pred, labels=etiquetas)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=etiquetas, yticklabels=etiquetas)
    plt.title(f"Matriz de Confusión (A nivel de Token) - {folder_name}")
    plt.ylabel('Etiqueta Real (Gold)')
    plt.xlabel('Etiqueta Predicha')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "matriz_confusion.png", dpi=300)
    plt.close('all')
    
    print(f"\n¡Imágenes generadas con éxito en la carpeta: {PLOTS_DIR}!")

    
    print("\nMétricas Globales (sin REG):")
    print(f" - Precisión : {test_scores['ents_p']:.4f}")
    print(f" - Recall : {test_scores['ents_r']:.4f}")
    print(f" - F1-Score : {test_scores['ents_f']:.4f}")

    # F. Prediction Sample Generation
    test_results = []
    print(f"\nGenerando predicciones de muestra para 15 documentos...")
    
    for text, _ in test_data[:15]:
        doc = final_nlp(text)
        entities_found = [{
            "text": ent.text,
            "start": ent.start_char,
            "end": ent.end_char,
            "label": ent.label_
        } for ent in doc.ents]
        
        test_results.append({"text": text, "entities": entities_found})

    

    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(test_results, f, ensure_ascii=False, indent=4)
    
    print(f"Resultados cualitativos guardados en: {OUTPUT_JSON_PATH}")

    # G. Save record for global comparison
    import csv
    csv_path = TRAINING_DIR / "registro_experimentos.csv"
    file_exists = csv_path.is_file()
    
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            # If the file doesn't exist, write the header
            writer.writerow(['Modelo', 'Epochs', 'Batch_Size', 'Dropout', 'Desde_Cero', 'Precision', 'Recall', 'F1_Score'])
    
 

        # Write this execution's results
        writer.writerow([
            folder_name, 
            EPOCHS, 
            BATCH_SIZE, 
            DROPOUT, 
            REINICIAR_NER, 
            round(test_scores['ents_p'], 4), 
            round(test_scores['ents_r'], 4), 
            round(test_scores['ents_f'], 4)
        ])
    print(f"Registro añadido a la comparativa global en: {csv_path}")