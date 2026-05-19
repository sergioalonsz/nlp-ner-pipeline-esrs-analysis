"""Default project inference pipeline (PDF → TXT → NER → ESRS mapping)."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import webbrowser

from tqdm import tqdm

from core.constants import (
    ALLOWED_ENTITIES_MAP,
    DISPLACY_OPTIONS,
    SPACY_LAYOUT_MODEL,
    MAPPABLE_ENTITY_LABELS,
)
from core.esrs_knowledge import ESRS_KNOWLEDGE_BASE
from core.models_registry import detect_device
from core.nlp_helpers import (
    build_esrs_embeddings,
    find_objectives,
    hierarchical_smart_search,
    process_single_pdf_to_sentences,
)
from core.ui_helpers import (
    HAVE_LANG,
    HAVE_RICH,
    clear_screen,
    console,
    get_files_for_processing,
    get_valid_output_directory,
)
from pathlib import Path

from default import config

logging.basicConfig(level=logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("docling").setLevel(logging.WARNING)
logging.getLogger("docling.pipeline").setLevel(logging.WARNING)
logging.getLogger("docling_core.types.doc.document").setLevel(logging.ERROR)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

DEVICE = detect_device()


def run_phase_1_pdf_to_txt(pre_input_dir: Path | None = None, pre_output_dir: Path | None = None) -> None:
    """Phase 1: extract clean sentences from PDF reports into TXT files.

    Args:
        pre_input_dir: Pre-selected directory containing source PDFs.
            When ``None``, the user is prompted interactively.
        pre_output_dir: Pre-selected output directory for TXT files.
            When ``None``, the user is prompted interactively.
    """
    print("\n" + "=" * 60)
    print("📂 FASE 1: CONVERSIÓN PDF -> TXT")
    print("=" * 60)

    if pre_input_dir:
        pdf_files_paths = list(pre_input_dir.glob("*.pdf"))
        if not pdf_files_paths:
            print(f"⚠️ No se encontraron PDFs en: {pre_input_dir}")
            return
    else:
        pdf_files_paths = get_files_for_processing(
            "Selecciona origen de INFORMES PDF",
            str(config.RAW_PDF_DIR),
            ".pdf",
        )

    if pre_output_dir:
        txt_output_dir = pre_output_dir
    else:
        txt_output_dir = get_valid_output_directory(
            "Selecciona carpeta de DESTINO para los archivos TXT",
            str(config.INTERMEDIATE_TXT_DIR),
        )

    try:
        from spacy_layout import spaCyLayout
        import spacy
    except ImportError:
        print("❌ Faltan librerías. Ejecuta: pip install pypdf spacy spacy-layout")
        return

    print(f"⏳ Cargando modelo layout ({SPACY_LAYOUT_MODEL})...")
    try:
        nlp_layout_model = spacy.load(SPACY_LAYOUT_MODEL)
        if "sentencizer" not in nlp_layout_model.pipe_names:
            nlp_layout_model.add_pipe("sentencizer")
        layout_parser = spaCyLayout(nlp_layout_model)
    except Exception as e:
        print(f"❌ Error cargando modelo Spacy: {e}")
        return

    for pdf_path in tqdm(pdf_files_paths, desc="Procesando Archivos", unit="pdf", colour="green"):
        filename = pdf_path.name
        sentences = process_single_pdf_to_sentences(str(pdf_path), filename, nlp_layout_model, layout_parser)
        if sentences:
            txt_path = txt_output_dir / f"{pdf_path.stem}.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(sentences))

    print(f"✅ FASE 1 completada. {len(pdf_files_paths)} procesados.")
    print(f"📂 Archivos guardados en: {txt_output_dir}")


def run_phase_2_nlp_analysis(pre_input_dir: Path | None = None, pre_output_dir: Path | None = None) -> None:
    """Phase 2: NER extraction, objective grouping, and ESRS semantic mapping.

    Args:
        pre_input_dir: Pre-selected directory containing TXT files from
            Phase 1.  When ``None``, the user is prompted interactively.
        pre_output_dir: Pre-selected output directory for result JSONs.
            When ``None``, the user is prompted interactively.
    """
    print("\n" + "=" * 60)
    print("🧠 FASE 2: ANÁLISIS NLP (NER + MAPEO JERÁRQUICO)")
    print("=" * 60)

    if pre_input_dir:
        txt_files_paths = list(pre_input_dir.glob("*.txt"))
        if not txt_files_paths:
            print(f"⚠️ No se encontraron TXTs en: {pre_input_dir}")
            return
    else:
        default_txt_input = str(config.INTERMEDIATE_TXT_DIR) if config.INTERMEDIATE_TXT_DIR.exists() else "."
        txt_files_paths = get_files_for_processing(
            "Selecciona archivos TXT a analizar (Origen)",
            default_txt_input,
            ".txt",
        )

    if pre_output_dir:
        output_json_dir = pre_output_dir
    else:
        output_json_dir = get_valid_output_directory(
            "Selecciona carpeta para guardar los RESULTADOS JSON (Destino)",
            str(config.RESULTS_JSON_DIR),
        )

    try:
        import spacy
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("❌ Faltan librerías: pip install spacy sentence-transformers")
        return

    print(f"⏳ Cargando modelo NER ({config.MODEL_PATH.name})...")
    if not config.MODEL_PATH.exists():
        print(f"❌ ERROR: No existe el modelo en {config.MODEL_PATH}")
        return
    nlp_extraction = spacy.load(config.MODEL_PATH)

    print(f"⏳ Cargando SBERT (all-MiniLM-L6-v2) en {DEVICE.upper()}...")
    model_st = SentenceTransformer("all-MiniLM-L6-v2", device=DEVICE)

    print("📚 Vectorizando ESRS Knowledge Base...")
    main_ids, main_embeddings, subtopic_cache = build_esrs_embeddings(model_st, ESRS_KNOWLEDGE_BASE)

    files_pbar = tqdm(txt_files_paths, desc="INFORMES (Total)", unit="file", position=0, colour="green")
    for informe_path in files_pbar:
        try:
            with open(informe_path, "r", encoding="utf-8") as f_in:
                text = f_in.read()

            doc = nlp_extraction(text)
            entities_list = []
            for ent in doc.ents:
                if ent.label_ in ALLOWED_ENTITIES_MAP:
                    entities_list.append(
                        {
                            "text": ent.text,
                            "label": ent.label_,
                            "start": ent.start_char,
                            "end": ent.end_char,
                        }
                    )

            found_objectives = find_objectives(text, entities_list)
            entities_to_map = [e for e in entities_list if e["label"] in MAPPABLE_ENTITY_LABELS]
            file_name_short = informe_path.name.replace(".txt", "")[:15]
            entities_pbar = tqdm(
                entities_to_map,
                desc=f"   ↳ Mapeando '{file_name_short}...'",
                unit="ent",
                position=1,
                leave=False,
                colour="cyan",
            )

            for entity in entities_pbar:
                query_text = entity["text"]
                eid, escore, sid, sscore, conf = hierarchical_smart_search(
                    query_text, model_st, main_ids, main_embeddings, subtopic_cache
                )
                if eid == "NO_MATCH" or conf == "LOW":
                    ctx_s = max(0, entity["start"] - 250)
                    ctx_e = min(len(text), entity["end"] + 250)
                    query_ctx = f"Context: {text[ctx_s:ctx_e]}. Entity: {entity['text']}"
                    eid_ctx, escore_ctx, sid_ctx, sscore_ctx, conf_ctx = hierarchical_smart_search(
                        query_ctx, model_st, main_ids, main_embeddings, subtopic_cache
                    )
                    if float(escore_ctx) > float(escore):
                        eid, escore, sid, sscore, conf = eid_ctx, escore_ctx, sid_ctx, sscore_ctx, conf_ctx
                entity.update(
                    {
                        "esrs_match": eid,
                        "esrs_score": escore,
                        "subtopic_match": sid,
                        "subtopic_score": sscore,
                        "confidence": conf,
                    }
                )

            for obj in found_objectives:
                obj_start, obj_end = obj["start"], obj["end"]
                mapped_by = "NONE"
                best_classification = None
                candidates = [
                    e for e in entities_to_map if obj_start <= e["start"] < obj_end and e["esrs_match"] != "NO_MATCH"
                ]
                if candidates:
                    best_classification = max(candidates, key=lambda x: float(x["esrs_score"]))
                    mapped_by = best_classification["label"]

                if best_classification:
                    obj["esrs_match"] = best_classification["esrs_match"]
                    obj["esrs_score"] = best_classification["esrs_score"]
                    obj["subtopic_match"] = best_classification["subtopic_match"]
                    obj["confidence"] = best_classification["confidence"]
                else:
                    mapped_by = "OBJ_FALLBACK"
                    ctx_s = max(0, obj["start"] - 300)
                    ctx_e = min(len(text), obj["end"] + 300)
                    query = f"Context: {text[ctx_s:ctx_e]}. Target: {obj['text']}"
                    eid, escore, sid, sscore, conf = hierarchical_smart_search(
                        query, model_st, main_ids, main_embeddings, subtopic_cache
                    )
                    obj.update(
                        {
                            "esrs_match": eid,
                            "esrs_score": escore,
                            "subtopic_match": sid,
                            "subtopic_score": sscore,
                            "confidence": conf,
                        }
                    )
                obj["mapped_by"] = mapped_by

            base_name = informe_path.stem
            output_filename = f"{base_name}_resultados_finales.json"
            output_path = output_json_dir / output_filename
            output_data = {
                "informe": f"{base_name}.pdf",
                "entidades_extraidas": entities_list,
                "objetivos_creados": found_objectives,
                "entidades_mapeadas": entities_to_map,
            }
            with open(output_path, "w", encoding="utf-8") as f_out:
                json.dump(output_data, f_out, indent=4, ensure_ascii=False)
        except Exception as e:
            tqdm.write(f"❌ Error en {informe_path.name}: {e}")

    print(f"\n✅ FASE 2 Completada. Resultados guardados en: {output_json_dir}")


def run_full_pipeline() -> None:
    """Run phases 1 and 2 end-to-end after prompting for directories."""
    print("\n" + "=" * 60)
    print("🚀 EJECUCIÓN COMPLETA (CONFIGURACIÓN INICIAL)")
    print("=" * 60)
    pdf_dir = get_valid_output_directory(
        "Selecciona la carpeta de PDFs originales", str(config.RAW_PDF_DIR)
    )
    txt_dir = get_valid_output_directory(
        "Selecciona carpeta temporal para TXT", str(config.INTERMEDIATE_TXT_DIR)
    )
    json_dir = get_valid_output_directory(
        "Selecciona carpeta final de resultados", str(config.RESULTS_JSON_DIR)
    )
    run_phase_1_pdf_to_txt(pre_input_dir=pdf_dir, pre_output_dir=txt_dir)
    run_phase_2_nlp_analysis(pre_input_dir=txt_dir, pre_output_dir=json_dir)


def run_interactive_mode() -> None:
    """Launch an interactive REPL for ad-hoc NER + ESRS analysis."""
    clear_screen()
    print("\n" + "=" * 60)
    print("🧪 MODO INTERACTIVO")
    print("=" * 60)
    try:
        import spacy
        from spacy import displacy
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("❌ Error: Faltan librerías.")
        return

    if not config.MODEL_PATH.exists():
        print(f"❌ ERROR: No existe el modelo en {config.MODEL_PATH}")
        return
    nlp_extraction = spacy.load(config.MODEL_PATH)
    model_st = SentenceTransformer("all-MiniLM-L6-v2", device=DEVICE)
    main_ids, main_embeddings, subtopic_cache = build_esrs_embeddings(model_st, ESRS_KNOWLEDGE_BASE)

    print("✅ Listo. Escribe 'salir' para volver.")
    while True:
        if HAVE_RICH:
            user_text = console.input("[bold green]✍️  Introduce texto: [/]")
        else:
            user_text = input("\n✍️  Introduce texto: ")

        if user_text.lower() in ["salir", "exit"]:
            break
        if not user_text.strip():
            continue

        if HAVE_LANG:
            try:
                from langdetect import detect, LangDetectException
                if detect(user_text) != "es":
                    print("⚠️ Idioma no español detectado.")
            except LangDetectException:
                pass

        doc = nlp_extraction(user_text)
        entities_list = []
        for ent in doc.ents:
            if ent.label_ in ALLOWED_ENTITIES_MAP:
                entities_list.append(
                    {"text": ent.text, "label": ent.label_, "start": ent.start_char, "end": ent.end_char}
                )

        found_objectives = find_objectives(user_text, entities_list)
        spans_objs = [
            doc.char_span(obj["start"], obj["end"], label="OBJ")
            for obj in found_objectives
            if doc.char_span(obj["start"], obj["end"], label="OBJ")
        ]
        try:
            doc.ents = list(doc.ents) + spans_objs
        except Exception:
            pass

        html = displacy.render(doc, style="ent", page=True, options=DISPLACY_OPTIONS)
        with open("temp_visualizacion.html", "w", encoding="utf-8") as f:
            f.write(html)
        webbrowser.open("file://" + os.path.abspath("temp_visualizacion.html"))

        entities_to_map = [e for e in entities_list if e["label"] in MAPPABLE_ENTITY_LABELS]
        for entity in entities_to_map:
            eid, _, sid, _, conf = hierarchical_smart_search(
                entity["text"], model_st, main_ids, main_embeddings, subtopic_cache
            )
            entity.update({"esrs": eid, "sub": sid, "conf": conf})


def run_dashboard() -> None:
    """Start the Streamlit dashboard for result exploration."""
    print("\n" + "=" * 60)
    print("📊 DASHBOARD")
    print("=" * 60)
    command = ["streamlit", "run", str(config.DASHBOARD_SCRIPT)]
    try:
        subprocess.run(command, check=False)
    except KeyboardInterrupt:
        print("\n🛑 Interrupción detectada.")
    except Exception as e:
        print(f"❌ Error lanzando dashboard: {e}")
        try:
            subprocess.run([sys.executable, "-m", "streamlit", "run", str(config.DASHBOARD_SCRIPT)], check=False)
        except KeyboardInterrupt:
            print("\n🛑 Interrupción detectada.")


def main_menu() -> None:
    """Display the default-project CLI menu loop."""
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    while True:
        clear_screen()
        if HAVE_RICH:
            console.print(Panel(Text("HERRAMIENTA TFG - ANÁLISIS DE SOSTENIBILIDAD (DEFAULT)", style="bold white"), border_style="blue"))
            table = Table(show_header=True, header_style="bold magenta")
            table.add_column("Opción")
            table.add_column("Acción")
            table.add_row("1", "📄 PDF -> TXT")
            table.add_row("2", "🧠 NLP + Mapeo")
            table.add_row("3", "🚀 Ejecutar TODO")
            table.add_row("4", "📊 Dashboard")
            table.add_row("5", "🧪 Modo Interactivo")
            table.add_row("6", "❌ Salir")
            console.print(table)
            choice = console.input("[bold green]👉 Selección: [/]")
        else:
            print("1. PDF -> TXT\n2. NLP + Mapeo\n3. Todo\n4. Dashboard\n5. Interactivo\n6. Salir")
            choice = input("👉 Selección: ")

        if choice == "1":
            run_phase_1_pdf_to_txt()
            input("Enter...")
        elif choice == "2":
            run_phase_2_nlp_analysis()
            input("Enter...")
        elif choice == "3":
            run_full_pipeline()
            input("Enter...")
        elif choice == "4":
            run_dashboard()
        elif choice == "5":
            run_interactive_mode()
        elif choice == "6":
            break
        else:
            print("Opción inválida")
