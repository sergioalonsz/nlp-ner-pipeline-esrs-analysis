import spacy
from spacy import displacy

# 1. Load the large English model
# The en_core_web_lg model includes the largest set of entities.
try:
    nlp = spacy.load("en_core_web_lg")
except OSError:
    print("El modelo 'en_core_web_lg' no está instalado. Ejecuta:")
    print("python -m spacy download en_core_web_lg")
    exit()

# 2. Access the Named Entity Recognition (NER) component
# Get the 'ner' component from the pipeline.
ner_component = nlp.get_pipe("ner")

# 3. Extract the list of labels that the NER component can identify
available_entities = ner_component.labels

print("---  Entidades Disponibles en 'en_core_web_lg' ---")
print(f"Total de entidades identificables: **{len(available_entities)}**\n")

# Print labels in list format for ease of use
print("Lista de Etiquetas:")
print("-" * 20)

for label in sorted(available_entities):
    # Print the label and its official spaCy explanation
    explanation = spacy.explain(label)
    print(f"| **{label:<15}** | {explanation}")

print("-" * 20)
print("\nNota: Estas son las entidades que el modelo fue entrenado para identificar.")