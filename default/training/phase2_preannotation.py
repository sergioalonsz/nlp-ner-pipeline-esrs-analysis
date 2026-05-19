import spacy
import json
import os
import warnings
from tqdm import tqdm

from default import config

SPACY_NER_MODEL = "en_core_web_lg"
INPUT_TEXT_DIRECTORY = str(config.INTERMEDIATE_TXT_DIR)
OUTPUT_JSON_DIRECTORY = str(config.INTERMEDIATE_PREANNOTATED_DIR)

# Label Studio configuration
LABEL_STUDIO_FROM_NAME = "label"
LABEL_STUDIO_TO_NAME = "text"

# --- 2. Entity Configuration and Mapping ---

# Native spaCy entities to keep
ENTITIES_TO_KEEP = {"DATE", "ORG", "GPE", "LOC", "LAW", "CARDINAL", "PERCENT"}

# Entity renaming for standardization (e.g. CARDINAL -> METRIC)
ENTITY_RENAMES = {"CARDINAL": "METRIC", "PERCENT": "METRIC"}

# Final set of target labels (Native + Custom)
# Renamed native labels are excluded to avoid duplication.
TARGET_LABELS = ENTITIES_TO_KEEP.union({"IND", "METRIC", "STK", "REG", "VOBJ"})
TARGET_LABELS.discard("CARDINAL")
TARGET_LABELS.discard("PERCENT")

# --- 3. Taxonomies (Term Lists) ---

STAKEHOLDER_TERMS = {
    # Corporate Governance and Employees
    "employees", "shareholders", "board of directors", "board", "management", 
    "ceo", "cfo", "cto", "cmo", "coo", "chief executive officer", "executive",
    "team members", "personnel", "workforce", "labor", "labor union", "union", 
    "worker representatives", "governance bodies", "senior management",
    
    # Investors and Financial
    "investors", "partners", "creditors", "lenders", "financial institutions", 
    "analysts", "rating agencies", "asset managers", "fund managers", "asset owners",
    
    # Value Chain
    "customers", "clients", "suppliers", "vendors", "distributors", "retailers", 
    "intermediaries", "business partners",
    
    # Society and Regulation
    "communities", "regulators", "government", "general public", "consumers", 
    "non-profit organizations", "NGO", "media", "competitors", "civil society", 
    "local residents", "interest groups", "authorities", "administrations",
    "environmental groups", "academic community", "academics",
    
    # Specific Social Groups
    "women", "minorities", "indigenous people", "vulnerable groups", 
    "marginalized communities", "underdeveloped communities", "gender groups", 
    "minority groups", "advocacy groups", "human rights organizations",
    "refugees", "migrants", "people with disabilities", "local communities", 
    "host communities",
    
    # Generic Terms
    "interested parties", "key parties", "direct stakeholders", "indirect stakeholders", 
    "stakeholder group", "key audience", "affected parties", "target group"
}

REG_TERMS = {
    # Global Standards and Frameworks
    "GRI", "Global Reporting Initiative", "SASB", "Sustainability Accounting Standards Board",
    "TCFD", "Task Force on Climate-related Financial Disclosures", "CDP", "Carbon Disclosure Project",
    "ISSB", "International Sustainability Standards Board", "IFRS S1", "IFRS S2",
    "Integrated Reporting Framework", "IR", "CDSB", "Climate Disclosure Standards Board",
    "UN Global Compact", "ODS", "Objetivos de Desarrollo Sostenible", "SDGs", 
    "Principios de Ecuador", "GRESB", "Global Real Estate Sustainability Benchmark",
    "ISO 14001", "ISO 45001", "ISO 26000",
    
    # EU and ESG Regulations
    "CSRD", "Corporate Sustainability Reporting Directive",
    "ESRS", "European Sustainability Reporting Standards",
    "SFDR", "Sustainable Finance Disclosure Regulation",
    "EU Taxonomy", "Taxonomía de la UE", "NFRD", "Non-Financial Reporting Directive",
    "CSDDD", "Corporate Sustainability Due Diligence Directive",
    "CBAM", "Carbon Border Adjustment Mechanism",
    "EU Green Claims Directive", "Green Claims Directive",
    "EU Deforestation-free Regulation", "EUDR",
    "EU Ecodesign for Sustainable Products", "ESPR",
    "Packaging and Packaging Waste Regulation", "PPWR", "Fit for 55 Package"
}

INDICATOR_TERMS = {
    # Environmental (E)
    "climate change", "climate transition plan", "climate adaptation", "climate mitigation",
    "carbon emissions", "ghg emissions", "scope 1 emissions", "scope 2 emissions", "scope 3 emissions", 
    "net zero", "carbon neutrality", "decarbonization", "energy consumption", "energy efficiency", 
    "renewable energy", "fossil fuels", "pollution", "air pollution", "water pollution", 
    "soil pollution", "substances of concern", "waste management", "hazardous waste", 
    "non-hazardous waste", "water consumption", "water usage", "water withdrawal", 
    "marine resources", "biodiversity", "ecosystems", "deforestation", "land use",
    "resource use", "circular economy", "resource efficiency", "environmental performance", 
    "environmental management system", "environmental risks",

    # Social (S)
    "own workforce", "working conditions", "equal treatment", "equal opportunities", "equal pay",
    "diversity and inclusion", "d&i", "gender diversity", "age diversity", "ethnic diversity",
    "human capital management", "training and development", "skills development", "employee wellbeing",
    "health and safety", "occupational health", "industrial accidents", "fatalities",
    "labour standards", "collective bargaining", "freedom of association", "forced labor", "child labor",
    "talent attraction", "talent retention", "remuneration", "workers in the value chain", 
    "supply chain labor practices", "human rights", "human rights due diligence", 
    "community engagement", "affected communities", "indigenous peoples' rights", 
    "consumer safety", "product quality", "social inclusion", "end-users",
    
    # Governance (G)
    "business ethics", "corporate culture", "business conduct", "anti-corruption", "bribery", 
    "fraud", "board structure", "board composition", "board independence", "executive compensation", 
    "remuneration policy", "say on pay", "whistleblowing", "protection of whistle-blowers",
    "risk management", "sustainability risk management", "governance policies", "tax transparency", 
    "tax strategy", "shareholder rights", "shareholder engagement", "investor relations",
    "lobbying activities", "political engagement", "data privacy", "cyber security", 
    "information security", "internal control", "internal audit",
    
    # General
    "sustainability reporting", "materiality assessment", "double materiality",
    "esg criteria", "triple bottom line", "corporate sustainability", 
    "environmental dimension", "social dimension", "governance dimension",
    "value chain impacts", "impacts risks and opportunities"
}

ACTION_VERBS = {
    # Measurement, Management, Analysis and Reporting
    "reduce", "reducing", "increase", "increasing", "optimize", "optimizing",
    "improve", "improving", "enhance", "enhancing", "accelerate", "accelerating",
    "expand", "expanding", "raise", "raising", "lower", "lowering", "boost", "boosting",
    "minimize", "minimizing", "maximize", "maximizing", "streamline", "streamlining",
    "upgrade", "upgrading", "adjust", "adjusting", "amend", "amending",
    "manage", "managing", "lead", "leading", "direct", "directing", "coordinate", "coordinating",
    "oversee", "overseeing", "execute", "executing", "perform", "performing", 
    "establish", "establishing", "develop", "developing", "maintain", "maintaining", 
    "sustain", "sustaining", "operate", "operating", "handle", "handling", 
    "control", "controlling", "administer", "administering", "govern", "governing",
    "analyze", "analyzing", "assess", "assessing", "evaluate", "evaluating", "review", "reviewing", 
    "examine", "examining", "audit", "auditing", "monitor", "monitoring", "track", "tracking", 
    "measure", "measuring", "quantify", "quantifying", "determine", "determining", 
    "identify", "identifying", "define", "defining", "test", "testing", "validate", "validating",
    "achieve", "achieving", "deliver", "delivering", "complete", "completing",
    "attain", "attaining", "reach", "reaching", "fulfill", "fulfilling", 
    "comply", "complying", "adhere", "adhering", "conform", "conforming", 
    "meet", "meeting", "satisfy", "satisfying",
    "report", "reporting", "document", "documenting", "present", "presenting", 
    "communicate", "communicating", "publish", "publishing", "explain", "explaining", 
    "detail", "detailing", "clarify", "clarifying", "disclose", "disclosing",
    "summarize", "summarizing", "outline", "outlining", "compile", "compiling",
    "create", "creating", "design", "designing", "invent", "inventing", "innovate", "innovating", 
    "engineer", "engineering", "generate", "generating", "formulate", "formulating", 
    "pioneer", "pioneering", "launch", "launching", "introduce", "introducing", 
    "prototype", "prototyping",
    "allocate", "allocating", "budget", "budgeting", "fund", "funding", "secure", "securing", 
    "acquire", "acquiring", "save", "saving", "spend", "spending", "invest", "investing", 
    "recover", "recovering", "utilize", "utilizing", "source", "sourcing", "procure", "procuring", 
    "conserve", "conserving", "reallocate", "reallocating",
    "propose", "proposing", "recommend", "recommending", "share", "sharing", "distribute", "distributing",
    "plan", "planning", "strategize", "strategizing", "target", "targeting", 
    "commit", "committing", "pledge", "pledging", "promise", "promising"
}

# --- 4. Helper Functions ---

def create_ruler_patterns(nlp, entity_dict, label):
    """
    Genera patrones compatibles con EntityRuler a partir de una lista de términos.
    Tokeniza cada término para asegurar coincidencias precisas en frases multi-palabra.
    """
    patterns = []
    for term in entity_dict:
        doc = nlp.make_doc(term)
        pattern_tokens = [{"LOWER": token.lower_} for token in doc]
        patterns.append({"label": label, "pattern": pattern_tokens})
    return patterns

def create_label_studio_tasks(nlp_pipeline, text_list, source_filename):
    """
    Procesa una lista de textos y genera el formato JSON específico para Label Studio.
    Realiza detección de entidades (NER) y detección basada en reglas de verbos (VOBJ).
    Evita la superposición de etiquetas (overlapping spans).
    """
    tasks = []
    
    # Batch processing for efficiency
    for doc in tqdm(nlp_pipeline.pipe(text_list), total=len(text_list), desc="Generando etiquetas", leave=False):
        results = []
        spans = set()
        
        # Helper function to detect range overlap
        def overlap(start, end):
            return any(x < end and start < y for x, y in spans)

        # 1. Process Entities (Native + EntityRuler)
        for ent in doc.ents:
            s, e = ent.start_char, ent.end_char
            # Rename label if in the map (e.g. CARDINAL -> METRIC)
            label = ENTITY_RENAMES.get(ent.label_, ent.label_)
            
            if label in TARGET_LABELS and not overlap(s, e):
                results.append({
                    "from_name": LABEL_STUDIO_FROM_NAME,
                    "to_name": LABEL_STUDIO_TO_NAME,
                    "type": "labels",
                    "value": {
                        "start": s, 
                        "end": e, 
                        "text": ent.text, 
                        "labels": [label]
                    }
                })
                spans.add((s, e))

        # 2. Process Action Verbs (VOBJ) based on lemmas
        for token in doc:
            s = token.idx
            e = token.idx + len(token.text)
            
            if token.pos_ == "VERB" and token.lemma_.lower() in ACTION_VERBS and not overlap(s, e):
                results.append({
                    "from_name": LABEL_STUDIO_FROM_NAME,
                    "to_name": LABEL_STUDIO_TO_NAME,
                    "type": "labels",
                    "value": {
                        "start": s, 
                        "end": e, 
                        "text": token.text, 
                        "labels": ["VOBJ"]
                    }
                })
                spans.add((s, e))

        # Final task structure for Label Studio
        tasks.append({
            "data": {
                "text": doc.text, 
                "source_file": source_filename
            },
            "predictions": [{
                "model_version": f"{SPACY_NER_MODEL}_custom_ruler", 
                "result": results
            }]
        })
        
    return tasks

# --- 5. Main Execution ---

if __name__ == "__main__":
    # Environment configuration
    warnings.filterwarnings("ignore", category=UserWarning)
    spacy.prefer_gpu()
    
    print(f"Cargando modelo base ({SPACY_NER_MODEL})...")
    try:
        nlp = spacy.load(SPACY_NER_MODEL)
    except Exception as e:
        print(f"Error cargando el modelo: {e}. Asegúrate de descargar: python -m spacy download {SPACY_NER_MODEL}")
        exit()

    # Pipeline configuration: Cleanup and EntityRuler addition
    if "custom_entity_ruler" in nlp.pipe_names:
        nlp.remove_pipe("custom_entity_ruler")
    if "entity_ruler" in nlp.pipe_names:
        nlp.remove_pipe("entity_ruler")

    # EntityRuler is added AFTER NER ('after="ner"').
    # 'overwrite_ents=True' ensures our custom patterns (e.g. REG, IND)
    # take priority over generic entities detected by the base model (e.g. ORG).
    nlp.add_pipe(
        "entity_ruler", 
        name="custom_entity_ruler", 
        after="ner", 
        config={"overwrite_ents": True, "ent_id_sep": "||"}
    )
    
    ruler = nlp.get_pipe("custom_entity_ruler")
    
    # Pattern creation and loading
    print("Generando patrones de reglas...")
    patterns = []
    patterns += create_ruler_patterns(nlp, INDICATOR_TERMS, "IND")
    patterns += create_ruler_patterns(nlp, STAKEHOLDER_TERMS, "STK")
    patterns += create_ruler_patterns(nlp, REG_TERMS, "REG")
    
    ruler.add_patterns(patterns)
    print(f"Patrones cargados: {len(patterns)}")
    
    # File processing
    if not os.path.exists(INPUT_TEXT_DIRECTORY):
        print(f"Error: Directorio de entrada no encontrado: {INPUT_TEXT_DIRECTORY}")
        exit()

    os.makedirs(OUTPUT_JSON_DIRECTORY, exist_ok=True)
    files = [f for f in os.listdir(INPUT_TEXT_DIRECTORY) if f.endswith(".txt")]
    
    print(f"Procesando {len(files)} archivos de texto...")
    
    # Main progress bar
    main_progress_bar = tqdm(files, desc="Progreso Total", unit="archivo")
    
    for file in main_progress_bar:
        file_path = os.path.join(INPUT_TEXT_DIRECTORY, file)
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                # Filter empty lines
                lines = [l.strip() for l in f if l.strip()]
            
            if lines:
                tasks = create_label_studio_tasks(nlp, lines, file)
                
                out_filename = f"{os.path.splitext(file)[0]}_preannotations.json"
                out_path = os.path.join(OUTPUT_JSON_DIRECTORY, out_filename)
                
                with open(out_path, "w", encoding="utf-8") as f_out:
                    json.dump(tasks, f_out, indent=4, ensure_ascii=False)
                    
        except Exception as e:
            tqdm.write(f"Error procesando {file}: {e}")

    print("-" * 30)
    print("Proceso completado.")
    print(f"Archivos JSON generados en: '{OUTPUT_JSON_DIRECTORY}'")