# -*- coding: utf-8 -*-
"""
phase5_stats.py
===============
Generates visual statistics for Phase 5 results (ESRS Mapping):

  Outputs:
    - graficos_fase5.png  → 4 charts: report×ESRS heatmap, top subtopics,
                            score distribution, and mapping confidence
"""

import json
from pathlib import Path
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np

from default import config

JSON_DIR          = config.RESULTS_JSON_DIR
OUT_DIR           = config.FIGURES_DIR / "fase5"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_HEATMAP       = OUT_DIR / "fase5_heatmap_esrs.png"
OUT_SUBTOPICS     = OUT_DIR / "fase5_top_subtopics.png"
OUT_SCORES        = OUT_DIR / "fase5_scores_similitud.png"
OUT_ESRS_BARPLOT  = OUT_DIR / "fase5_distribucion_esrs_barplot.png"
OUT_NO_MATCH      = OUT_DIR / "fase5_top_no_match_entidades.png"

# --- Palette ---
C_HEADER = "#2C3E50"
C_ACCENT = "#2980B9"
CONF_COLORS = {"HIGH": "#27AE60", "MEDIUM": "#F39C12", "LOW": "#E74C3C"}
ESRS_COLORS = {
    "ESRS 1":   "#2196F3",
    "ESRS 2":   "#1976D2",
    "ESRS E1":  "#4CAF50",
    "ESRS E2":  "#66BB6A",
    "ESRS E3":  "#81C784",
    "ESRS E4":  "#A5D6A7",
    "ESRS E5":  "#C8E6C9",
    "ESRS S1":  "#FF9800",
    "ESRS S2":  "#FFA726",
    "ESRS S3":  "#FFB74D",
    "ESRS S4":  "#FFCC02",
    "ESRS G1":  "#9C27B0",
    "NO_MATCH": "#B0BEC5",
}

# Order and abbreviations of standards for the heatmap
ESRS_ORDER = ["ESRS 1", "ESRS 2", "ESRS E1", "ESRS E2", "ESRS E3",
              "ESRS E4", "ESRS E5", "ESRS G1", "ESRS S1", "ESRS S2",
              "ESRS S3", "ESRS S4"]
ESRS_SHORT = {e: e.replace("ESRS ", "").replace("ESRS", "Gen") for e in ESRS_ORDER}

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


def main():
    data = cargar_datos()
    informes = [Path(d["informe"]).stem for d in data]

    # ── Data ──────────────────────────────────────────────────────────────

    # 1. Heatmap: report × ESRS  (mapped entities)
    matrix = defaultdict(Counter)
    for d in data:
        inf = Path(d["informe"]).stem
        for e in d.get("entidades_mapeadas", []):
            esrs = e.get("esrs_match", "")
            if esrs and esrs != "NO_MATCH":
                matrix[inf][esrs] += 1

    heat = np.array(
        [[matrix[inf].get(esrs, 0) for esrs in ESRS_ORDER] for inf in informes],
        dtype=float,
    )
    # Normalize by row (% within each report) to make it comparable
    row_sums = heat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    heat_norm = heat / row_sums * 100

    # Abbreviated report names
    inf_labels = [i.replace("_2024", "").replace("_2023", "") for i in informes]

    # 2. Top subtopics (most frequent)
    subtopics = Counter(
        e.get("subtopic_match", "")
        for d in data for e in d.get("entidades_mapeadas", [])
        if e.get("subtopic_match") and e.get("subtopic_match") not in ("N/A", "")
    )
    top_sub = subtopics.most_common(14)

    # 3. Distribution of similarity scores
    scores = [
        float(e["esrs_score"])
        for d in data for e in d.get("entidades_mapeadas", [])
        if e.get("esrs_score")
    ]

    # 4. Mapping confidence (entities)
    conf = Counter(
        e.get("confidence", "?")
        for d in data for e in d.get("entidades_mapeadas", [])
    )

    # 5. Global ESRS distribution (including NO_MATCH)
    esrs_global = Counter(
        e.get("esrs_match", "NO_MATCH")
        for d in data for e in d.get("entidades_mapeadas", [])
    )

    # 6. Top NO_MATCH entity texts
    no_match_texts = Counter(
        e["text"].lower()
        for d in data for e in d.get("entidades_mapeadas", [])
        if e.get("esrs_match", "NO_MATCH") == "NO_MATCH"
    )

    # ── Figure 1: Report × ESRS heatmap ───────────────────────────────────
    fig1, ax1 = plt.subplots(figsize=(14, 7))
    im = ax1.imshow(heat_norm, aspect="auto", cmap="YlOrRd", vmin=0)
    ax1.set_xticks(range(len(ESRS_ORDER)))
    ax1.set_xticklabels([ESRS_SHORT[e] for e in ESRS_ORDER],
                        fontsize=10, fontweight="bold", color=C_HEADER)
    ax1.set_yticks(range(len(informes)))
    ax1.set_yticklabels(inf_labels, fontsize=10)
    ax1.set_title("Distribución de Entidades Mapeadas por Informe y Norma ESRS (%)",
                  fontsize=12, fontweight="bold", color=C_HEADER, pad=12)
    for i in range(len(informes)):
        for j in range(len(ESRS_ORDER)):
            val = heat_norm[i, j]
            if val > 0:
                fg = "white" if val > 22 else C_HEADER
                ax1.text(j, i, f"{val:.0f}%", ha="center", va="center",
                         fontsize=8, color=fg, fontweight="bold")
    cbar = fig1.colorbar(im, ax=ax1, fraction=0.015, pad=0.01)
    cbar.set_label("% del total mapeado por informe", fontsize=9, color=C_HEADER)
    plt.tight_layout()
    plt.savefig(OUT_HEATMAP, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Guardado: {OUT_HEATMAP}")

    # ── Figure 2: Top subtopics ─────────────────────────────────────────────
    sub_names = [x[0] for x in reversed(top_sub)]
    sub_vals  = [x[1] for x in reversed(top_sub)]

    def color_subtopic(name):
        if name.startswith("E1"): return "#E74C3C"
        if name.startswith("E2"): return "#E67E22"
        if name.startswith("E3"): return "#3498DB"
        if name.startswith("E4"): return "#27AE60"
        if name.startswith("E5"): return "#16A085"
        if name.startswith("S"):  return "#8E44AD"
        if name.startswith("G"):  return "#F39C12"
        return C_ACCENT

    fig2, ax2 = plt.subplots(figsize=(11, 8))
    bar_colors = [color_subtopic(n) for n in sub_names]
    bars = ax2.barh(sub_names, sub_vals, color=bar_colors, edgecolor="white", height=0.7)
    ax2.bar_label(bars, padding=4, fontsize=9, color=C_HEADER,
                  labels=[f"{v:,}".replace(",", ".") for v in sub_vals])
    ax2.set_xlabel("Nº de entidades mapeadas", fontsize=10, color=C_HEADER)
    ax2.set_title("Top 14 Subtemas ESRS más Frecuentes — Fase 5\n(entidades mapeadas, corpus completo)",
                  fontsize=12, fontweight="bold", color=C_HEADER)
    ax2.tick_params(axis="y", labelsize=9.5)
    ax2.tick_params(axis="x", labelsize=9)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_xlim(0, max(sub_vals) * 1.18)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUT_SUBTOPICS, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Guardado: {OUT_SUBTOPICS}")

    # ── Figure 3: Similarity scores histogram ─────────────────────────
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    n, bins, patches = ax3.hist(scores, bins=30, edgecolor="white", linewidth=0.5)
    for patch, left in zip(patches, bins[:-1]):
        if left >= 0.50:    patch.set_facecolor("#27AE60")
        elif left >= 0.35:  patch.set_facecolor("#F39C12")
        else:               patch.set_facecolor("#E74C3C")
    ax3.axvline(0.35, color="#E74C3C", linestyle="--", linewidth=1.3, label="Umbral LOW (0.35)")
    ax3.axvline(0.50, color="#27AE60", linestyle="--", linewidth=1.3, label="Umbral HIGH (0.50)")
    ax3.axvline(np.mean(scores), color=C_HEADER, linestyle="-", linewidth=1.5,
                label=f"Media ({np.mean(scores):.3f})")
    ax3.set_xlabel("Score de similitud semántica (coseno)", fontsize=10, color=C_HEADER)
    ax3.set_ylabel("Frecuencia", fontsize=10, color=C_HEADER)
    ax3.set_title("Distribución de Scores de Mapeado Semántico — Fase 5\n(entidades mapeadas, corpus completo)",
                  fontsize=12, fontweight="bold", color=C_HEADER)
    ax3.legend(fontsize=9, framealpha=0.7)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.grid(axis="y", linestyle="--", alpha=0.4)
    total = len(scores)
    pct_high   = sum(1 for s in scores if s >= 0.50) / total * 100
    pct_medium = sum(1 for s in scores if 0.35 <= s < 0.50) / total * 100
    pct_low    = sum(1 for s in scores if s < 0.35) / total * 100
    ax3.text(0.97, 0.95,
             f"HIGH   ≥0.50: {pct_high:.1f}%\nMEDIUM 0.35-0.50: {pct_medium:.1f}%\nLOW    <0.35: {pct_low:.1f}%",
             transform=ax3.transAxes, ha="right", va="top", fontsize=9, color=C_HEADER,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#BDC3C7", alpha=0.9))
    plt.tight_layout()
    plt.savefig(OUT_SCORES, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Guardado: {OUT_SCORES}")

    print(f"\n  Entidades mapeadas totales : {len(scores):,}".replace(",", "."))
    print(f"  Score medio de similitud   : {np.mean(scores):.4f}")
    print(f"  Confianza — HIGH  : {conf.get('HIGH',0):,}".replace(",", "."))
    print(f"  Confianza — MEDIUM: {conf.get('MEDIUM',0):,}".replace(",", "."))
    print(f"  Confianza — LOW   : {conf.get('LOW',0):,}".replace(",", "."))
    print()
    # ── Figure 4: Global ESRS distribution (barplot with NO_MATCH) ──────────
    import matplotlib.patches as mpatches
    esrs_full_order = [k for k in (ESRS_ORDER + ["NO_MATCH"]) if k in esrs_global]
    total_mapped = sum(esrs_global.values())
    f4_counts = [esrs_global[k] for k in esrs_full_order]
    f4_pcts   = [c / total_mapped * 100 for c in f4_counts]
    f4_colors = [ESRS_COLORS.get(k, C_ACCENT) for k in esrs_full_order]

    fig4, ax4 = plt.subplots(figsize=(12, 6))
    x4   = np.arange(len(esrs_full_order))
    bars4 = ax4.bar(x4, f4_counts, color=f4_colors, edgecolor="white", linewidth=0.8, width=0.7)
    for bar, pct in zip(bars4, f4_pcts):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + total_mapped * 0.002,
                 f"{pct:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax4.set_xticks(x4)
    ax4.set_xticklabels(esrs_full_order, rotation=35, ha="right", fontsize=10)
    ax4.set_ylabel("Número de entidades mapeadas", fontsize=11)
    ax4.set_title("Distribución de Entidades Mapeadas por Norma ESRS — Fase 5",
                  fontsize=13, fontweight="bold", color=C_HEADER, pad=14)
    ax4.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax4.set_axisbelow(True)
    legend4 = [
        mpatches.Patch(color="#2196F3", label="ESRS 1–2 (Generales)"),
        mpatches.Patch(color="#4CAF50", label="ESRS E1–E5 (Medioambiente)"),
        mpatches.Patch(color="#FF9800", label="ESRS S1–S4 (Social)"),
        mpatches.Patch(color="#9C27B0", label="ESRS G1 (Gobernanza)"),
        mpatches.Patch(color="#B0BEC5", label="NO_MATCH"),
    ]
    ax4.legend(handles=legend4, fontsize=9, loc="upper right", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(OUT_ESRS_BARPLOT, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Guardado: {OUT_ESRS_BARPLOT}")

    # ── Figure 5: Top 20 NO_MATCH entities ─────────────────────────────────
    top20 = no_match_texts.most_common(20)
    nm_labels = [t[0].title() for t in top20][::-1]
    nm_counts  = [t[1]         for t in top20][::-1]
    nm_colors  = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(nm_labels)))

    fig5, ax5 = plt.subplots(figsize=(9, 7))
    hbars = ax5.barh(nm_labels, nm_counts, color=nm_colors, edgecolor="white",
                     linewidth=0.6, height=0.75)
    for bar, val in zip(hbars, nm_counts):
        ax5.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                 str(val), va="center", ha="left", fontsize=9, fontweight="bold")
    total_no_match = esrs_global.get("NO_MATCH", 0)
    ax5.set_xlabel("Frecuencia de aparición", fontsize=11)
    ax5.set_title(
        f"Top 20 Entidades sin Mapeo ESRS (NO_MATCH) — Fase 5\n"
        f"Total NO_MATCH: {total_no_match:,} de {total_mapped:,} ({total_no_match/total_mapped*100:.1f}%)".replace(",", "."),
        fontsize=12, fontweight="bold", color=C_HEADER, pad=12
    )
    ax5.xaxis.grid(True, linestyle="--", alpha=0.5)
    ax5.set_axisbelow(True)
    ax5.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT_NO_MATCH, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Guardado: {OUT_NO_MATCH}")
    print()

if __name__ == "__main__":
    main()
