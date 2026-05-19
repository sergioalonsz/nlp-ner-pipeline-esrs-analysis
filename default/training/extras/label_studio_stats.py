import json
from collections import Counter

from default import config

INPUT_JSON = config.GOLD_STANDARD_PATH

def analyze_labels():
    if not INPUT_JSON.exists():
        print(f"Error: no se encontró el archivo en {INPUT_JSON}")
        return

    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    total_frases = len(data)
    frases_con_etiquetas = 0
    frases_sin_etiquetas = 0
    label_counter = Counter()
    
    for item in data:
        tiene_etiquetas = False
        
        # Current export format: each item has a "label" list with entities
        if 'label' in item and item['label']:
            tiene_etiquetas = True
            for entity in item['label']:
                for label in entity.get('labels', []):
                    label_counter[label] += 1

        # Alternative Label Studio format (annotations/result)
        elif 'annotations' in item and item['annotations']:
            for annotation in item['annotations']:
                if 'result' in annotation and annotation['result']:
                    tiene_etiquetas = True
                    for result in annotation['result']:
                        if 'value' in result and 'labels' in result['value']:
                            for label in result['value']['labels']:
                                label_counter[label] += 1
        
        if tiene_etiquetas:
            frases_con_etiquetas += 1
        else:
            frases_sin_etiquetas += 1
    
    porcentaje_con_etiquetas = (frases_con_etiquetas / total_frases * 100) if total_frases > 0 else 0
    porcentaje_sin_etiquetas = (frases_sin_etiquetas / total_frases * 100) if total_frases > 0 else 0
    
    print("=" * 60)
    print("RESUMEN DE FRASES")
    print("=" * 60)
    print(f"Total de frases: {total_frases}")
    print(f"Frases con etiquetas: {frases_con_etiquetas} ({porcentaje_con_etiquetas:.2f}%)")
    print(f"Frases sin etiquetas: {frases_sin_etiquetas} ({porcentaje_sin_etiquetas:.2f}%)")
    print("\n" + "=" * 60)
    print("ESTADÍSTICAS POR ETIQUETA")
    print("=" * 60)
    
    total_labels = sum(label_counter.values())
    
    for label, count in label_counter.most_common():
        percentage = (count / total_labels * 100) if total_labels > 0 else 0
        print(f"{label}: {count} ({percentage:.2f}%)")

if __name__ == "__main__":
    print(f"Analizando archivo Label Studio (solo lectura): {INPUT_JSON}")
    print("Nota: este script NO genera ni sobreescribe archivos, solo muestra estadísticas en consola.")
    analyze_labels()