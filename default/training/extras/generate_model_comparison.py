# -*- coding: utf-8 -*-
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from default import config

csv_path = config.TRAINING_DIR / "registro_experimentos.csv"

if not csv_path.exists():
    print("Error: Aún no hay datos. Ejecuta tu modelo principal varias veces primero.")
    exit()

# Load the data
df = pd.read_csv(csv_path)

# Sort from highest to lowest F1-Score so it is clear which one won
df = df.sort_values(by='F1_Score', ascending=False)

# Create the chart
plt.figure(figsize=(12, 6))
sns.set_theme(style="whitegrid")

# Draw the bar chart (F1-Score per model)
ax = sns.barplot(x='F1_Score', y='Modelo', data=df, palette='viridis')

# Add the exact values at the end of each bar
for i in ax.containers:
    ax.bar_label(i, padding=5, fmt='%.4f')

plt.title('Comparativa Global de Modelos (F1-Score)', fontsize=16, pad=20)
plt.xlabel('F1-Score (Conjunto de Prueba)', fontsize=12)
plt.ylabel('Configuración del Modelo', fontsize=12)

# Adjust margins and save
plt.tight_layout()
output_path = config.FIGURES_DIR / "extra" / "comparativa_global_modelos.png"
output_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output_path, dpi=300)
plt.show()

print(f"¡Gráfico comparativo generado con éxito en: {output_path}!")