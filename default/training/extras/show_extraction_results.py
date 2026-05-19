# -*- coding: utf-8 -*-
"""
show_extraction_results.py
==========================
Statistics about text extraction from sustainability reports:
  - Number of processed reports
  - Number of pages per report (read from the original PDFs)
  - Number of sentences/lines extracted per report (from TXT files)
"""

from pathlib import Path
import re
import pypdf
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from default import config

TXT_DIR    = config.INTERMEDIATE_TXT_DIR
PDF_DIR    = config.RAW_PDF_DIR

# ---------------------------------------------------------------------------

# Pattern to split into sentences: period/question mark/exclamation mark followed by space or end of text
_SENT_SPLIT = re.compile(r'(?<=[.?!])\s+')

def contar_frases_txt(ruta_txt: Path) -> int:
    """Count real sentences in a TXT file by splitting on end-of-sentence punctuation."""
    total = 0
    with open(ruta_txt, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            partes = [p.strip() for p in _SENT_SPLIT.split(line) if p.strip()]
            total += max(len(partes), 1)  # at least 1 per non-empty block
    return total


def contar_paginas_pdf(ruta_pdf: Path):
    """Return the page count of a PDF using pypdf, or None if the file cannot be read."""
    try:
        reader = pypdf.PdfReader(str(ruta_pdf))
        return len(reader.pages)
    except Exception:
        print(f"  [AVISO] {ruta_pdf.name}: PDF cifrado o protegido, no se pueden contar páginas.")
        return None


def obtener_nombre_base(path: Path) -> str:
    """Return the stem (filename without extension) of a given path."""
    return path.stem


# ---------------------------------------------------------------------------

def main():
    # Collect all TXT files (excluding hidden files)
    txts = sorted(p for p in TXT_DIR.glob("*.txt") if not p.name.startswith("."))

    if not txts:
        print(f"No se encontraron ficheros TXT en: {TXT_DIR}")
        return

    print("=" * 65)
    print("  ESTADÍSTICAS DE EXTRACCIÓN DE INFORMES")
    print("=" * 65)
    print(f"{'Informe':<30} {'Páginas':>8} {'Frases':>10} {'Fr/Pág':>8}")
    print("-" * 65)

    total_paginas  = 0
    total_frases   = 0
    no_legibles    = []
    filas          = []   # (name, pages|None, sentences)

    for txt_path in txts:
        nombre   = obtener_nombre_base(txt_path)
        pdf_path = PDF_DIR / (nombre + ".pdf")

        if pdf_path.exists():
            paginas = contar_paginas_pdf(pdf_path)
        else:
            paginas = None

        frases = contar_frases_txt(txt_path)

        paginas_str = str(paginas) if paginas is not None else "N/A"
        ratio_str = f"{frases/paginas:.1f}" if paginas else "N/A"
        print(f"  {nombre:<28} {paginas_str:>8} {frases:>10} {ratio_str:>8}")

        filas.append((nombre, paginas, frases))
        if paginas is not None:
            total_paginas += paginas
        else:
            no_legibles.append(nombre)
        total_frases += frases

    total_informes = len(txts)

    ratio_total_str = f"{total_frases/total_paginas:.1f}" if total_paginas else "N/A"
    print("=" * 65)
    paginas_label = str(total_paginas)
    if no_legibles:
        paginas_label += f"  (+ {len(no_legibles)} N/A)"
    print(f"  {'TOTAL':<28} {paginas_label:>8} {total_frases:>10} {ratio_total_str:>8}")
    print("=" * 65)
    print(f"\n  Informes procesados  : {total_informes}")
    print(f"  Páginas totales      : {total_paginas}", end="")
    if no_legibles:
        print(f"  (PDFs cifrados, no contados: {', '.join(no_legibles)})")
    else:
        print()
    print(f"  Frases totales       : {total_frases}")
    print(f"  Frases/página (media): {ratio_total_str}")
    print()

    generar_tabla_imagen(filas, total_informes, total_paginas, total_frases, no_legibles)


def generar_tabla_imagen(filas, total_informes, total_paginas, total_frases, no_legibles):
    """Build and save a visual summary table as a PNG image."""
    OUTPUT_PATH = config.FIGURES_DIR / "tabla_resultados_extraccion_texto.png"
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Colors
    COLOR_HEADER   = "#2C3E50"
    COLOR_TOTAL    = "#1A252F"
    COLOR_PAR      = "#ECF0F1"
    COLOR_IMPAR    = "#FFFFFF"
    COLOR_TEXTO    = "#2C3E50"
    COLOR_NA       = "#E74C3C"
    COLOR_BLANCO   = "#FFFFFF"

    # Header and data rows
    col_headers = ["Informe", "Páginas (PDF)", "Frases extraídas", "Frases / Página"]

    n_filas = len(filas)
    fig_height = 1.4 + n_filas * 0.42 + 1.0  # header + rows + total row + margin
    fig, ax = plt.subplots(figsize=(13, fig_height))
    ax.axis("off")

    # Title
    fig.suptitle(
        "Estadísticas de Extracción de Texto — Informes de Sostenibilidad",
        fontsize=14, fontweight="bold", color=COLOR_HEADER, y=0.98
    )

    # Table dimensions
    col_widths = [0.44, 0.18, 0.22, 0.16]   # relative column proportions
    row_height = 0.055
    header_h   = 0.065
    x_start    = 0.03
    y_start    = 0.88

    def draw_cell(ax, x, y, w, h, text, bg, fg, bold=False, align="left"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="square,pad=0",
            linewidth=0.5, edgecolor="#BDC3C7",
            facecolor=bg, transform=ax.transAxes, clip_on=False
        )
        ax.add_patch(rect)
        ha = "left" if align == "left" else "center"
        xtext = x + 0.015 if align == "left" else x + w / 2
        ax.text(
            xtext, y + h / 2, text,
            ha=ha, va="center",
            fontsize=9.5, color=fg,
            fontweight="bold" if bold else "normal",
            transform=ax.transAxes, clip_on=False
        )

    # --- Header ---
    x = x_start
    for header, cw in zip(col_headers, col_widths):
        draw_cell(ax, x, y_start, cw, header_h, header,
                  bg=COLOR_HEADER, fg=COLOR_BLANCO, bold=True,
                  align="center")
        x += cw

    # --- Data rows ---
    y = y_start - header_h
    for i, (nombre, paginas_val, frases_val) in enumerate(filas):
        bg = COLOR_PAR if i % 2 == 0 else COLOR_IMPAR
        paginas_str = str(paginas_val) if paginas_val is not None else "N/A"
        frases_str  = f"{frases_val:,}".replace(",", ".")
        ratio_str   = f"{frases_val/paginas_val:.1f}" if paginas_val else "N/A"

        x = x_start
        draw_cell(ax, x, y, col_widths[0], row_height, nombre,         bg=bg, fg=COLOR_TEXTO);              x += col_widths[0]
        cell_fg = COLOR_NA if paginas_val is None else COLOR_TEXTO
        draw_cell(ax, x, y, col_widths[1], row_height, paginas_str,    bg=bg, fg=cell_fg,    align="center"); x += col_widths[1]
        draw_cell(ax, x, y, col_widths[2], row_height, frases_str,     bg=bg, fg=COLOR_TEXTO, align="center"); x += col_widths[2]
        draw_cell(ax, x, y, col_widths[3], row_height, ratio_str,      bg=bg, fg=COLOR_TEXTO, align="center")
        y -= row_height

    # --- TOTAL row ---
    total_p_str   = f"{total_paginas:,}".replace(",", ".")
    if no_legibles:
        total_p_str += f" (+{len(no_legibles)} N/A)"
    total_f_str   = f"{total_frases:,}".replace(",", ".")
    total_ratio   = f"{total_frases/total_paginas:.1f}" if total_paginas else "N/A"

    x = x_start
    draw_cell(ax, x, y, col_widths[0], row_height, f"TOTAL  ({total_informes} informes)",
              bg=COLOR_TOTAL, fg=COLOR_BLANCO, bold=True);                                    x += col_widths[0]
    draw_cell(ax, x, y, col_widths[1], row_height, total_p_str,
              bg=COLOR_TOTAL, fg=COLOR_BLANCO, bold=True, align="center");                    x += col_widths[1]
    draw_cell(ax, x, y, col_widths[2], row_height, total_f_str,
              bg=COLOR_TOTAL, fg=COLOR_BLANCO, bold=True, align="center");                    x += col_widths[2]
    draw_cell(ax, x, y, col_widths[3], row_height, total_ratio,
              bg=COLOR_TOTAL, fg=COLOR_BLANCO, bold=True, align="center")

    # Footnote if there are encrypted PDFs
    if no_legibles:
        nota = "* PDFs protegidos (N/A): " + ", ".join(no_legibles)
        ax.text(x_start, y - 0.025, nota, ha="left", va="top",
                fontsize=8, color=COLOR_NA, style="italic",
                transform=ax.transAxes, clip_on=False)

    plt.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Tabla guardada en: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
