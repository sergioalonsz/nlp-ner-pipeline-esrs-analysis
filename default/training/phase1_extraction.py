import spacy
import os
import re
import io
import warnings
import unicodedata
from pathlib import Path
from tqdm import tqdm
from pypdf import PdfReader, PdfWriter
from spacy_layout import spaCyLayout

from default import config

SPACY_LAYOUT_MODEL = "en_core_web_sm"
INPUT_PDF_DIRECTORY = str(config.RAW_PDF_DIR)
OUTPUT_TEXT_DIRECTORY = str(config.INTERMEDIATE_TXT_DIR)

# --- 2. Processing Functions ---

def process_single_pdf(filepath, filename, nlp_layout_model, layout_parser):
    """
    Procesa un archivo PDF individual, extrae el texto utilizando spaCyLayout,
    normaliza la codificación Unicode y limpia el contenido mediante expresiones regulares.

    Args:
        filepath (str): Ruta completa al archivo PDF.
        filename (str): Nombre del archivo (para propósitos de registro).
        nlp_layout_model (spacy.Language): Modelo de spaCy cargado.
        layout_parser (spaCyLayout): Instancia del parser de layout inicializada.

    Returns:
        list: Una lista de cadenas de texto (frases) limpias y normalizadas.
    """
    all_clean_sentences = []

    # Suppress warnings from pypdf or auxiliary libraries to keep output clean
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        try:
            reader = PdfReader(filepath)
            num_pages = len(reader.pages)

            # Internal progress bar for pages of the current document
            page_progress_bar = tqdm(
                range(num_pages),
                desc=f"Procesando páginas: {filename[:20]}...",
                unit="pág",
                leave=False
            )

            for page_num in page_progress_bar:
                # Create a temporary object to process page by page
                writer_page = PdfWriter()
                writer_page.add_page(reader.pages[page_num])
                pdf_bytes_io = io.BytesIO()
                writer_page.write(pdf_bytes_io)
                pdf_bytes_io.seek(0)

                # Layout analysis
                doc_page = layout_parser(pdf_bytes_io.getvalue())
                page_text = doc_page.text or ""

                # Unicode normalization (NFC):
                # Converts combining characters (e.g. 'e' + '´') into their precomposed form ('é').
                # This is essential for RegEx to work correctly with Spanish text.
                page_text = unicodedata.normalize('NFC', page_text)

                lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
                
                for line in lines:
                    words = line.split()
                    
                    # Heuristic filtering: Discard very short lines or uppercase headers
                    if len(words) <= 4 or line.isupper():
                        continue

                    # Cleanup via Regular Expression (Allowlist):
                    # Explicitly allowed:
                    # - Alphanumeric characters
                    # - Standard punctuation
                    # - Extended Latin characters (accents, diaeresis, ñ, ç)
                    # - Typographic quotation marks
                    line = re.sub(
                        r'•|\t|[^a-zA-Z0-9\s.,:;()%-/\[\]\{\}\<\>áéíóúÁÉÍÓÚñÑüÜçÇ\'"«»“”‘’]',
                        ' ',
                        line
                    ).strip()

                    if not line:
                        continue

                    # Linguistic processing with spaCy for sentence segmentation
                    doc_line = nlp_layout_model(line)
                    sents = [s.text.strip() for s in doc_line.sents if s.text.strip()]

                    for sent_text in sents:
                        # Reduce multiple whitespace characters to a single space
                        text = re.sub(r'\s+', ' ', sent_text).strip()
                        if text:
                            all_clean_sentences.append(text)

        except Exception as e:
            print(f"\nError al procesar el archivo '{filename}': {e}")

    return all_clean_sentences

# --- 3. Main Execution ---

if __name__ == "__main__":

    # A. Model loading and initialization
    print(f"Cargando modelo de layout ({SPACY_LAYOUT_MODEL})...")
    try:
        nlp_layout_model = spacy.load(SPACY_LAYOUT_MODEL)
        if "sentencizer" not in nlp_layout_model.pipe_names:
            nlp_layout_model.add_pipe("sentencizer")
    except Exception as e:
        print(f"Error crítico cargando {SPACY_LAYOUT_MODEL}: {e}. Verifique la instalación.")
        exit()

    print("Inicializando el parser de layout...")
    layout_parser = spaCyLayout(nlp_layout_model)

    # B. Directory structure verification
    if not os.path.exists(INPUT_PDF_DIRECTORY):
        print(f"Error: El directorio de entrada '{INPUT_PDF_DIRECTORY}' no existe.")
        exit()

    os.makedirs(OUTPUT_TEXT_DIRECTORY, exist_ok=True)
    pdf_files = [f for f in os.listdir(INPUT_PDF_DIRECTORY) if f.endswith(".pdf")]

    print(f"Iniciando procesamiento de {len(pdf_files)} documentos...")

    # C. Main processing loop
    main_progress_bar = tqdm(pdf_files, desc="Progreso Total", unit="informe")

    for filename in main_progress_bar:
        main_progress_bar.set_postfix_str(filename)
        filepath = os.path.join(INPUT_PDF_DIRECTORY, filename)

        # Process the current file
        sentences_for_this_file = process_single_pdf(filepath, filename, nlp_layout_model, layout_parser)

        if sentences_for_this_file:
            # Save results: one sentence per line
            base_name = os.path.splitext(filename)[0]
            output_filename = f"{base_name}.txt"
            output_path = os.path.join(OUTPUT_TEXT_DIRECTORY, output_filename)

            with open(output_path, "w", encoding="utf-8") as f:
                f.write("\n".join(sentences_for_this_file))
        else:
            # Log to console if the file produced no valid text
            tqdm.write(f"Aviso: No se extrajo contenido válido de {filename}")

    # D. Finalization
    print("-" * 30)
    print("Proceso finalizado.")
    print(f"Resultados disponibles en: '{OUTPUT_TEXT_DIRECTORY}'")