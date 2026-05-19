import json
from pathlib import Path
from typing import List, Dict, Any

from default import config

MAX_GAP_CHARS = 25

INPUT_JSON_FILE = config.MODEL_OUTPUTS_DIR / "resultados_modelo_e30_b32_d0.3_rF.json"
OUTPUT_JSON_FILE = config.MODEL_OUTPUTS_DIR / "final_results_with_objectives.json"

# --- 2. Objective Extraction Logic ---

def extract_strategic_objectives(original_text: str, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Aplica una heurística basada en reglas y proximidad para identificar 'Objetivos' (OBJ).
    
    Lógica del algoritmo:
    1. Busca un verbo de acción (VOBJ) como nodo inicial.
    2. Busca entidades subsecuentes (IND o METRIC) dentro de una ventana de caracteres (MAX_GAP_CHARS).
    3. Agrupa estas entidades si la secuencia es continua y coherente.
    4. Valida el grupo solo si contiene al menos un indicador (IND).

    Args:
        original_text (str): El texto completo del documento/fragmento.
        entities (list): Lista de diccionarios con entidades detectadas (keys: start, end, label, text).

    Returns:
        list: Lista de diccionarios con los objetivos construidos (label: OBJ).
    """
    
    # Sort entities by start position to ensure correct sequential processing
    entities.sort(key=lambda x: x['start'])
    
    found_objectives = []
    
    # Iterate over entities looking for anchor points (VOBJ)
    for i in range(len(entities)):
        entity = entities[i]
        
        # 1. Starting point: Identify action verb
        if entity['label'] == 'VOBJ':
            
            current_obj_entities = [entity]
            last_entity_end = entity['end']
            
            # 2. Lookahead: Search for related entities forward
            for j in range(i + 1, len(entities)):
                next_entity = entities[j]
                next_label = next_entity['label']
                next_start = next_entity['start']
                
                # Distance calculation between the end of the last entity and the start of the current one
                gap = next_start - last_entity_end
                
                # Break criterion 1: Excessive distance
                if gap > MAX_GAP_CHARS:
                    break
                
                # Break criterion 2: Semantic interruption (disallowed label)
                # Only allow extending the objective with Indicators (IND) or Metrics (METRIC)
                if next_label in {"IND", "METRIC"}:
                    current_obj_entities.append(next_entity)
                    last_entity_end = next_entity['end']
                else:
                    # If an ORG, REG, or another VOBJ appears, the current objective ends
                    break
            
            # 3. Validation: An objective must contain substantive information (at least one IND)
            has_ind = any(e['label'] == 'IND' for e in current_obj_entities)
            
            if has_ind:
                # Build the new composite entity 'OBJ'
                obj_start = current_obj_entities[0]['start']
                obj_end = current_obj_entities[-1]['end']
                
                # Extract the surface text spanning from the VOBJ to the last IND/METRIC
                obj_text = original_text[obj_start:obj_end]
                
                found_objectives.append({
                    "text": obj_text,
                    "start": obj_start,
                    "end": obj_end,
                    "label": "OBJ"
                })
                
    return found_objectives

# --- 3. Main Execution ---

if __name__ == "__main__":
    
    # A. Data loading
    print(f"Cargando dataset desde: {INPUT_JSON_FILE}")
    try:
        with open(INPUT_JSON_FILE, "r", encoding="utf-8") as f:
            all_data = json.load(f)
    except FileNotFoundError:
        print(f"Error crítico: No se encontró el archivo {INPUT_JSON_FILE}")
        exit()
    except json.JSONDecodeError:
        print(f"Error crítico: El archivo {INPUT_JSON_FILE} no tiene un formato JSON válido.")
        exit()

    print(f"Datos cargados: {len(all_data)} registros.")
    print(f"Ejecutando extracción de objetivos (Gap Threshold: {MAX_GAP_CHARS})...")

    # B. Processing
    processed_count = 0
    objectives_count = 0

    for item in all_data:
        text = item.get('text', "")
        entities = item.get('entities', [])
        
        # Invoke business logic
        objectives = extract_strategic_objectives(text, entities)
        
        # Enrich the original record
        item['objectives'] = objectives
        
        # Track basic statistics
        processed_count += 1
        objectives_count += len(objectives)
        
        # Detailed console output (Logging)
        print(f"\n--- Registro {processed_count} ---")
        print(f"Texto: {text[:100]}..." if len(text) > 100 else f"Texto: {text}")
        
        if objectives:
            print(f" > Objetivos detectados ({len(objectives)}):")
            for obj in objectives:
                print(f"   • [{obj['start']}-{obj['end']}] {obj['text']}")
        else:
            print(" > No se detectaron objetivos.")

    # C. Save results
    print(f"\n========================================")
    print(f"Resumen: {objectives_count} objetivos identificados en {processed_count} textos.")
    print(f"Guardando resultados en: {OUTPUT_JSON_FILE}")
    
    try:
        with open(OUTPUT_JSON_FILE, "w", encoding="utf-8") as f:
            json.dump(all_data, f, ensure_ascii=False, indent=4)
        print("Proceso finalizado exitosamente.")
    except Exception as e:
        print(f"Error al escribir el archivo de salida: {e}")