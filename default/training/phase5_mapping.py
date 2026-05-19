import json
import textwrap
import os
import numpy as np
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

from default import config

INPUT_JSON_FILE = str(config.MODEL_OUTPUTS_DIR / "final_results_with_objectives.json")
OUTPUT_JSON_FILE = str(config.MODEL_OUTPUTS_DIR / "final_classified_report_with_subtopics.json")
MODEL_NAME = 'all-MiniLM-L6-v2'
SIMILARITY_THRESHOLD = 0.35
TARGET_ENTITY_TYPES = {"IND", "STK"}

# ESRS Knowledge Base (Hierarchical)
ESRS_KNOWLEDGE_BASE = {
    "ESRS 1": {
        "description": "General requirements. Double materiality, Reasonable efforts, Value chain, Qualitative characteristics (Relevance, Faithful Representation, Comparability, Verifiability, Understandability).",
        "subtopics": {}
    },
    "ESRS 2": {
        "description": "General disclosures. Governance, Strategy, Impact, Risk and Opportunity Management (IRO-1, SBM-3), Metrics and targets, Structure of the sustainability statement, Data. Companies, operations, strategy, targets, collaboration, countries.",
        "subtopics": {}
    },
    "ESRS E1": {
        "description": "Climate change: Climate change adaptation, Climate change mitigation, Energy. GHG emissions, physical and transition risks.",
        "subtopics": {
            "E1_Adaptation": "Climate change adaptation",
            "E1_Mitigation": "Climate change mitigation",
            "E1_Energy": "Energy consumption",
            "E1_GHG": "Gross Scopes 1, 2, 3 and Total GHG emissions",
            "E1_Financial_Effects": "Anticipated financial effects from material physical and transition risks and potential climate-related opportunities (E1-9)."
        }
    },
    "ESRS E2": {
        "description": "Pollution: Air, Water, Soil, Living organisms and food resources, Substances of concern/very high concern, Microplastics.",
        "subtopics": {
            "E2_Air": "Pollution of air",
            "E2_Water": "Pollution of water",
            "E2_Soil": "Pollution of soil",
            "E2_Organisms": "Pollution of living organisms and food resources",
            "E2_Substances": "Substances of concern, Substances of very high concern",
            "E2_Microplastics": "Microplastics",
            "E2_Financial_Effects": "Anticipated financial effects from pollution-related impacts, risks and opportunities (E2-6)."
        }
    },
    "ESRS E3": {
        "description": "Water and marine resources: Water consumption, withdrawals, discharges, marine resource extraction.",
        "subtopics": {
            "E3_Water_Consump": "Water consumption, Water withdrawals, Water discharges",
            "E3_Marine_Resources": "Marine resources, Water discharges in the oceans, Extraction and use of marine resources",
            "E3_Financial_Effects": "Anticipated financial effects from water and marine resources-related impacts, risks and opportunities (E3-5)."
        }
    },
    "ESRS E4": {
        "description": "Biodiversity and ecosystems: Direct impact drivers of loss, state of species, extent and condition of ecosystems, ecosystem services.",
        "subtopics": {
            "E4_Drivers": "Direct impact drivers of biodiversity loss (Climate Change, Land-use change, Direct exploitation, Invasive alien species, Pollution)",
            "E4_Species": "Impacts on the state of species (population size, global extinction risk)",
            "E4_Ecosystems": "Impacts on the extent and condition of ecosystems (Land degradation, Desertification, Soil sealing)",
            "E4_Dependencies": "Impacts and dependencies on ecosystem services",
            "E4_Financial_Effects": "Anticipated financial effects from biodiversity and ecosystem-related impacts, risks and opportunities (E4-6)."
        }
    },
    "ESRS E5": {
        "description": "Circular economy: Resources inflows/outflows, resource use, waste minimization.",
        "subtopics": {
            "E5_Inflows": "Resources inflows, including resource use",
            "E5_Outflows": "Resource outflows related to products and services",
            "E5_Waste": "Waste",
            "E5_Financial_Effects": "Anticipated financial effects from resource use and circular economy-related impacts, risks and opportunities (E5-6)."
        }
    },
    "ESRS S1": {
        "description": "Own workforce: Working conditions, equal treatment (including women representation), other work-related rights (child labour, privacy), employees, training of workforce, workforce.",
        "subtopics": {
            "S1_Working_Cond": "Working conditions (Secure employment, Working time, Adequate wages, Social dialogue, Collective bargaining, Work-life balance, Health and safety)",
            "S1_Equality": "Equal treatment and opportunities for all (Gender equality, Training and skills development, Inclusion of persons with disabilities, Violence and harassment, Diversity)",
            "S1_Other_Rights": "Other work-related rights (Child labour, Forced labour, Adequate housing, Privacy)"
        }
    },
    "ESRS S2": {
        "description": "Workers in the value chain: Working conditions, equal treatment, other work-related rights (water, sanitation, privacy), suppliers.",
        "subtopics": {
            "S2_Working_Cond": "Working conditions (Secure employment, Working time, Adequate wages, Social dialogue, Collective bargaining, Work-life balance, Health and safety)",
            "S2_Equality": "Equal treatment and opportunities for all (Gender equality, Training and skills development, Inclusion of persons with disabilities, Violence and harassment, Diversity)",
            "S2_Other_Rights": "Other work-related rights (Child labour, Forced labour, Adequate housing, Water and sanitation, Privacy)"
        }
    },
    "ESRS S3": {
        "description": "Affected communities: Economic, social and cultural rights, civil and political rights, indigenous peoples' rights, land and security impacts, people, communities.",
        "subtopics": {
            "S3_Socio_Cult": "Communities' economic, social and cultural rights (Adequate housing, Adequate food, Water and sanitation)",
            "S3_Civil_Polit": "Communities' civil and political rights (Freedom expression, Freedom of assembly, Impacts on human rights defenders, political rights)",
            "S3_Indigenous": "Rights of indigenous peoples (Free, prior and informed consent, Self-determination, Cultural rights)",
            "S3_Other": "Land-related impacts, Security-related impacts, Privacy"
        }
    },
    "ESRS S4": {
        "description": "Consumers and end-users: Personal safety, social inclusion, information-related impacts (privacy, expression), customers, access, end-users, tenants.",
        "subtopics": {
            "S4_Safety": "Personal safety of consumers and/or end-users (Health and safety, Security of a person, Protection of children)",
            "S4_Social_Incl": "Social inclusion of consumers and/or end-users (Non-discrimination, Access to products and services, Responsible marketing practices, Access)",
            "S4_Info_Impacts": "Information-related impacts (Privacy, Freedom of expression, Access to (quality) information)"
        }
    },
    "ESRS G1": {
        "description": "Business conduct: Corporate culture, whistleblowers, animal welfare, political engagement, supplier relationships, corruption and bribery. Compliance, governance, complaints, ethics, integrity.",
        "subtopics": {
            "G1_Culture": "Corporate culture",
            "G1_Conduct": "Business conduct policies (Protection of whistleblowers, Animal welfare, Political engagement, Management of relationships with suppliers including payment practices, Compliance)",
            "G1_Corruption": "Corruption and bribery (Prevention and detection including training, Incidents, Complaints mechanisms)"
        }
    }
}

# --- 2. Semantic Classification Class ---

class ESRSClassifier:
    """
    Maneja la carga del modelo y la vectorización de la base de conocimiento ESRS.
    Optimizado para calcular embeddings una sola vez durante la inicialización.
    """
    def __init__(self, model_name: str, knowledge_base: Dict):
        print(f"-> Cargando modelo de embeddings: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.kb = knowledge_base
        
        # Pre-compute embeddings for Level 1 (Main Topics)
        print("-> Vectorizando Nivel 1 (Temas Principales)...")
        self.main_ids = list(self.kb.keys())
        self.main_texts = [data["description"] for data in self.kb.values()]
        self.main_embeddings = self.model.encode(self.main_texts)
        
        # Pre-compute embeddings for Level 2 (Subtopics)
        # Structure: self.subtopic_map[MAIN_ID] = {ids: [], embeddings: []}
        print("-> Vectorizando Nivel 2 (Subtemas)...")
        self.subtopic_map = {}
        for main_id, data in self.kb.items():
            subtopics = data.get("subtopics", {})
            if subtopics:
                s_ids = list(subtopics.keys())
                s_texts = list(subtopics.values())
                s_embeddings = self.model.encode(s_texts)
                self.subtopic_map[main_id] = {
                    "ids": s_ids,
                    "embeddings": s_embeddings
                }

    def _find_best_match(self, query_emb, candidate_ids, candidate_embeddings, threshold):
        """Función auxiliar para cálculo de similitud coseno."""
        similarities = cosine_similarity([query_emb], candidate_embeddings)[0]
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]
        
        if best_score >= threshold:
            return candidate_ids[best_idx], best_score
        return "NO_MATCH", best_score

    def classify_two_step(self, query_text: str, threshold: float = 0.35) -> Tuple[str, str, str, str]:
        """
        Realiza la clasificación jerárquica:
        1. Encuentra el mejor ESRS Principal (ej. ESRS S1).
        2. Si hay coincidencia, busca el mejor Subtema dentro de ese ESRS (ej. S1_Working_Cond).
        """
        query_embedding = self.model.encode([query_text])[0]
        
        # Paso 1: Clasificación Principal
        main_id, main_score = self._find_best_match(
            query_embedding, self.main_ids, self.main_embeddings, threshold
        )
        
        sub_id = "N/A"
        sub_score = 0.0
        
        # Paso 2: Clasificación de Subtema (si aplica)
        if main_id != "NO_MATCH" and main_id in self.subtopic_map:
            sub_data = self.subtopic_map[main_id]
            sub_id, sub_score = self._find_best_match(
                query_embedding, sub_data["ids"], sub_data["embeddings"], threshold
            )
            
        return main_id, f"{main_score:.4f}", sub_id, f"{sub_score:.4f}"

# --- 3. Main Functions ---

def load_data(filepath: str) -> List[Dict]:
    print(f"-> Cargando datos desde: {filepath}")
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error crítico cargando JSON: {e}")
        exit()

def save_data(data: List[Dict], filepath: str):
    print(f"-> Guardando reporte enriquecido en: {filepath}")
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        print("✅ Guardado exitoso.")
    except Exception as e:
        print(f"❌ Error al guardar: {e}")

def print_report(data: List[Dict]):
    print("\n" + "=" * 145)
    print("| {:<10} | {:<16} | {:<5} | {:<30} | {:<75} |".format(
        "ESRS ID", "Subtopic ID", "Type", "Entity/Objective", "Context"
    ))
    print("=" * 145)

    wrapper = textwrap.TextWrapper(width=75)

    for item in data:
        context = item.get("text", "")
        # Format context for table display (first line truncated)
        context_wrapped = wrapper.fill(context).split('\n')[0]
        if len(context) > 75:
            context_wrapped += "..."
            
        entries = []

        # Collect classified entities
        for ent in item.get("entities", []):
            if ent.get("esrs_match", "NO_MATCH") != "NO_MATCH":
                entries.append({
                    "id": ent["esrs_match"],
                    "sub": ent.get("subtopic_match", "N/A"),
                    "type": ent["label"],
                    "text": ent["text"][:30],
                    "ctx": context_wrapped
                })
        
        # Collect classified objectives
        for obj in item.get("objectives", []):
            if obj.get("esrs_match", "NO_MATCH") != "NO_MATCH":
                entries.append({
                    "id": obj["esrs_match"],
                    "sub": obj.get("subtopic_match", "N/A"),
                    "type": "OBJ",
                    "text": obj["text"][:30],
                    "ctx": f"(OBJ) {context_wrapped}"
                })

        for row in entries:
            print("| {:<10} | {:<16} | {:<5} | {:<30} | {:<75} |".format(
                row["id"], row["sub"], row["type"], row["text"], row["ctx"]
            ))
            
        if entries:
            print("|" + "-" * 143 + "|")

    print("=" * 145)

# --- 4. Execution ---

if __name__ == "__main__":
    # A. Data Loading
    all_data = load_data(INPUT_JSON_FILE)
    
    # B. Classifier Initialization
    classifier = ESRSClassifier(MODEL_NAME, ESRS_KNOWLEDGE_BASE)
    
    # C. Processing (Classification and Propagation)
    print(f"-> Procesando {len(all_data)} registros...")
    
    for item in all_data:
        context_phrase = item["text"]
        
        # 1. Classify Entities (IND, STK)
        for entity in item.get("entities", []):
            if entity["label"] in TARGET_ENTITY_TYPES:
                # Build the semantic query
                query = f"Context: {context_phrase}. Entity: {entity['text']}"
                
                # Two-step classification
                m_id, m_score, s_id, s_score = classifier.classify_two_step(
                    query, threshold=SIMILARITY_THRESHOLD
                )
                
                # Assign results
                entity["esrs_match"] = m_id
                entity["esrs_score"] = m_score
                entity["subtopic_match"] = s_id
                entity["subtopic_score"] = s_score

        # 2. Propagar clasificación a Objetivos (OBJ)
        # Un objetivo hereda la clasificación del Indicador (IND) que contiene.
        for obj in item.get("objectives", []):
            obj_start, obj_end = obj["start"], obj["end"]
            
            # Valores por defecto
            found_match = "NO_MATCH"
            found_score = "0.0000"
            found_sub = "N/A"
            
            # Buscar el IND "padre" dentro del rango del objetivo
            for entity in item.get("entities", []):
                if (entity["label"] == "IND" and 
                    obj_start <= entity["start"] < obj_end and
                    entity.get("esrs_match") != "NO_MATCH"):
                    
                    found_match = entity["esrs_match"]
                    found_score = entity["esrs_score"]
                    found_sub = entity["subtopic_match"]
                    break
            
            obj["esrs_match"] = found_match
            obj["esrs_score"] = found_score
            obj["subtopic_match"] = found_sub

    # D. Finalización
    save_data(all_data, OUTPUT_JSON_FILE)
    print_report(all_data)