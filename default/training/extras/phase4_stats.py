# -*- coding: utf-8 -*-
"""
phase4_stats.py
===============
Generates visual statistics for Phase 4 results (Objective Creation):

  Outputs (in graficos_fase4/):
    - fase4_tabla_resumen.png      → Summary table per report
    - fase4_tipos_entidad.png      → Distribution of extracted entity types
    - fase4_objs_por_informe.png   → Extracted entities vs created objectives per report
"""

import json
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from default import config

JSON_DIR    = config.RESULTS_JSON_DIR
OUT_DIR              = config.FIGURES_DIR / "fase4"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_TABLA            = OUT_DIR / "fase4_tabla_resumen.png"
OUT_TIPOS_ENTIDAD    = OUT_DIR / "fase4_tipos_entidad.png"
OUT_OBJS_POR_INF     = OUT_DIR / "fase4_objs_por_informe.png"

# --- Corporate colors ---
C_HEADER  = "#2C3E50"
C_TOTAL   = "#1A252F"
C_PAR     = "#ECF0F1"
C_IMPAR   = "#FFFFFF"
C_TEXTO   = "#2C3E50"
C_BLANCO  = "#FFFFFF"
C_ACCENT  = "#2980B9"

LABEL_COLORS = {
    "IND":    "#2980B9",
    "VOBJ":   "#8E44AD",
    "ORG":    "#16A085",
    "STK":    "#E67E22",
    "DATE":   "#7F8C8D",
    "METRIC": "#C0392B",
    "GPE":    "#2ECC71",
    "REG":    "#F1C40F",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def cargar_datos():
    if not JSON_DIR.exists():
        print(f"No se encontró el directorio: {JSON_DIR}")
        raise SystemExit(0)
    archivos = sorted(JSON_DIR.glob("*.json"))
    if not archivos:
        print(f"No hay archivos JSON en: {JSON_DIR}")
        raise SystemExit(0)
    datos = []
    for archivo in archivos:
        try:
            datos.append(json.loads(archivo.read_text(encoding="utf-8")))
        except Exception as e:
            print(f"  Error leyendo {archivo.name}: {e}")
    return datos


# ---------------------------------------------------------------------------
# 1. SUMMARY TABLE PER REPORT
# ---------------------------------------------------------------------------

def generar_tabla(data):
    filas = []
    for d in data:
        nombre = Path(d["informe"]).stem
        ents   = len(d.get("entidades_extraidas", []))
        objs   = len(d.get("objetivos_creados", []))
        maps   = len(d.get("entidades_mapeadas", []))
        ratio  = f"{objs/ents*100:.1f}%" if ents else "N/A"
        filas.append((nombre, ents, objs, maps, ratio))

    total_ents = sum(f[1] for f in filas)
    total_objs = sum(f[2] for f in filas)
    total_maps = sum(f[3] for f in filas)
    total_ratio = f"{total_objs/total_ents*100:.1f}%" if total_ents else "N/A"

    # --- Figure ---
    n = len(filas)
    fig_h = 1.2 + n * 0.44 + 0.9
    fig, ax = plt.subplots(figsize=(14, fig_h))
    ax.axis("off")
    fig.suptitle(
        "Resultados de la Fase 4 — Extracción de Objetivos por Informe",
        fontsize=13, fontweight="bold", color=C_HEADER, y=0.98
    )

    col_headers = ["Informe", "Entidades extraídas", "Objetivos creados",
                   "Entidades mapeadas", "% Obj / Ent."]
    col_widths  = [0.38, 0.16, 0.16, 0.16, 0.12]
    row_h = 0.055
    hdr_h = 0.065
    x0    = 0.02
    y0    = 0.88

    def cell(ax, x, y, w, h, txt, bg, fg, bold=False, align="center"):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="square,pad=0",
            linewidth=0.5, edgecolor="#BDC3C7", facecolor=bg,
            transform=ax.transAxes, clip_on=False
        ))
        xt = x + 0.012 if align == "left" else x + w / 2
        ax.text(xt, y + h / 2, txt, ha="left" if align == "left" else "center",
                va="center", fontsize=9.2, color=fg,
                fontweight="bold" if bold else "normal",
                transform=ax.transAxes, clip_on=False)

    # Header
    x = x0
    for hdr, cw in zip(col_headers, col_widths):
        cell(ax, x, y0, cw, hdr_h, hdr, C_HEADER, C_BLANCO, bold=True)
        x += cw

    # Rows
    y = y0 - hdr_h
    for i, (nombre, ents, objs, maps, ratio) in enumerate(filas):
        bg = C_PAR if i % 2 == 0 else C_IMPAR
        x = x0
        cell(ax, x, y, col_widths[0], row_h, nombre,         bg, C_TEXTO, align="left"); x += col_widths[0]
        cell(ax, x, y, col_widths[1], row_h, f"{ents:,}".replace(",","."),  bg, C_TEXTO); x += col_widths[1]
        cell(ax, x, y, col_widths[2], row_h, f"{objs:,}".replace(",","."),  bg, C_TEXTO); x += col_widths[2]
        cell(ax, x, y, col_widths[3], row_h, f"{maps:,}".replace(",","."),  bg, C_TEXTO); x += col_widths[3]
        cell(ax, x, y, col_widths[4], row_h, ratio,           bg, C_ACCENT, bold=True)
        y -= row_h

    # Total row
    x = x0
    cell(ax, x, y, col_widths[0], row_h, f"TOTAL  ({len(filas)} informes)", C_TOTAL, C_BLANCO, bold=True, align="left"); x += col_widths[0]
    cell(ax, x, y, col_widths[1], row_h, f"{total_ents:,}".replace(",","."), C_TOTAL, C_BLANCO, bold=True); x += col_widths[1]
    cell(ax, x, y, col_widths[2], row_h, f"{total_objs:,}".replace(",","."), C_TOTAL, C_BLANCO, bold=True); x += col_widths[2]
    cell(ax, x, y, col_widths[3], row_h, f"{total_maps:,}".replace(",","."), C_TOTAL, C_BLANCO, bold=True); x += col_widths[3]
    cell(ax, x, y, col_widths[4], row_h, total_ratio, C_TOTAL, "#F1C40F", bold=True)

    plt.savefig(OUT_TABLA, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Tabla guardada en:    {OUT_TABLA}")


# ---------------------------------------------------------------------------
# 2. CHARTS (entity types + entities vs objectives per report)
# ---------------------------------------------------------------------------

def generar_graficos(data):
    label_counter = Counter(
        e["label"]
        for d in data for e in d.get("entidades_extraidas", [])
    )

    # ── Chart 1: Entity types (vertical bars) ─────────────────────
    orden_lab  = ["IND", "VOBJ", "ORG", "STK", "DATE", "METRIC", "GPE", "REG"]
    lab_vals   = [label_counter.get(l, 0) for l in orden_lab]
    bar_colors = [LABEL_COLORS.get(l, C_ACCENT) for l in orden_lab]

    fig1, ax1 = plt.subplots(figsize=(9, 6))
    bars1 = ax1.bar(orden_lab, lab_vals, color=bar_colors, edgecolor="white", width=0.65)
    ax1.bar_label(bars1, padding=3, fontsize=9, color=C_TEXTO,
                  labels=[f"{v:,}".replace(",",".") for v in lab_vals])
    ax1.set_ylabel("Frecuencia total", fontsize=10, color=C_TEXTO)
    ax1.set_title("Distribución de Tipos de Entidad Extraídos — Fase 4\n(corpus completo)",
                  fontsize=12, fontweight="bold", color=C_HEADER)
    ax1.tick_params(axis="x", labelsize=10)
    ax1.tick_params(axis="y", labelsize=9)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.set_ylim(0, max(lab_vals) * 1.15)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUT_TIPOS_ENTIDAD, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Guardado: {OUT_TIPOS_ENTIDAD}")

    # ── Chart 2: Extracted entities vs Created objectives per report ──────
    nombres = [Path(d["informe"]).stem.replace("_2024", "").replace("_2023", "") for d in data]
    n_ents  = [len(d.get("entidades_extraidas", [])) for d in data]
    n_objs  = [len(d.get("objetivos_creados", []))   for d in data]

    x     = np.arange(len(nombres))
    width = 0.38

    fig2, ax2 = plt.subplots(figsize=(13, 6))
    b1 = ax2.bar(x - width / 2, n_ents, width, label="Entidades extraídas",
                 color=C_ACCENT, edgecolor="white")
    b2 = ax2.bar(x + width / 2, n_objs, width, label="Objetivos creados",
                 color="#8E44AD", edgecolor="white")
    ax2.bar_label(b1, padding=3, fontsize=7.5, color=C_TEXTO,
                  labels=[f"{v:,}".replace(",",".") for v in n_ents])
    ax2.bar_label(b2, padding=3, fontsize=7.5, color=C_TEXTO,
                  labels=[f"{v:,}".replace(",",".") for v in n_objs])
    ax2.set_xticks(x)
    ax2.set_xticklabels(nombres, rotation=30, ha="right", fontsize=9)
    ax2.set_ylabel("Número de elementos", fontsize=10, color=C_TEXTO)
    ax2.set_title("Entidades Extraídas vs Objetivos Creados por Informe — Fase 4",
                  fontsize=12, fontweight="bold", color=C_HEADER)
    ax2.legend(fontsize=10, framealpha=0.85)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.set_ylim(0, max(n_ents) * 1.18)
    plt.tight_layout()
    plt.savefig(OUT_OBJS_POR_INF, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Guardado: {OUT_OBJS_POR_INF}")


# ---------------------------------------------------------------------------

def main():
    data = cargar_datos()
    print(f"\n  Informes cargados: {len(data)}")
    print("  Generando tabla resumen...")
    generar_tabla(data)
    print("  Generando gráficos individuales...")
    generar_graficos(data)
    print()


if __name__ == "__main__":
    main()
