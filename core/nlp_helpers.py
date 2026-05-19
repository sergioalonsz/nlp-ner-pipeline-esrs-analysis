"""NLP helper utilities for NER objective extraction and ESRS semantic mapping."""

from __future__ import annotations

import io
import re
import unicodedata
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from core.constants import KEY_LABELS, MAX_GAP_CHARS, TRIGGER_LABELS


def find_objectives(
    original_text: str,
    entities: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Group consecutive NER entities into strategic-objective spans.

    Scans *entities* left-to-right.  When a trigger label (``VOBJ`` or
    ``IND``) is found, subsequent entities within ``MAX_GAP_CHARS``
    characters are accumulated until a key label (``IND`` or ``METRIC``)
    closes the span.  Valid combinations produce an ``OBJ`` record.

    Args:
        original_text: Full source text from which character offsets
            are sliced.
        entities: List of entity dicts, each containing ``start``,
            ``end``, ``label``, and ``text`` keys.

    Returns:
        De-duplicated list of objective dicts with keys ``text``,
        ``start``, ``end``, ``label`` (always ``"OBJ"``), and
        ``vobj_text``.
    """
    entities.sort(key=lambda x: x["start"])
    found_objectives: list[dict[str, Any]] = []
    for i in range(len(entities)):
        entity = entities[i]
        start_label = entity["label"]
        if start_label in TRIGGER_LABELS:
            vobj_text = entity["text"] if start_label == "VOBJ" else "Nominal"
            current_obj_entities = [entity]
            last_entity_end = entity["end"]
            last_key_entity_index = -1
            if start_label in KEY_LABELS:
                last_key_entity_index = 0
            for j in range(i + 1, len(entities)):
                next_entity = entities[j]
                gap = next_entity["start"] - last_entity_end
                if gap > MAX_GAP_CHARS:
                    break
                if next_entity["label"] == "VOBJ":
                    break
                current_obj_entities.append(next_entity)
                last_entity_end = next_entity["end"]
                if next_entity["label"] in KEY_LABELS:
                    last_key_entity_index = len(current_obj_entities) - 1
            if last_key_entity_index > 0:
                final_obj_entities = current_obj_entities[: last_key_entity_index + 1]
                final_labels = {e["label"] for e in final_obj_entities}
                is_valid = False
                if start_label == "VOBJ" and ("IND" in final_labels or "METRIC" in final_labels):
                    is_valid = True
                if start_label == "IND" and "METRIC" in final_labels:
                    is_valid = True
                if is_valid:
                    obj_start = final_obj_entities[0]["start"]
                    obj_end = final_obj_entities[-1]["end"]
                    found_objectives.append(
                        {
                            "text": original_text[obj_start:obj_end],
                            "start": obj_start,
                            "end": obj_end,
                            "label": "OBJ",
                            "vobj_text": vobj_text,
                        }
                    )
    unique_objs: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for obj in found_objectives:
        sig = (obj["start"], obj["end"])
        if sig not in seen:
            seen.add(sig)
            unique_objs.append(obj)
    return unique_objs


def get_confidence_label(score: float | str) -> str:
    """Map a similarity score to a human-readable confidence tier.

    Args:
        score: Cosine-similarity value (``float`` or numeric string).

    Returns:
        ``"HIGH"`` (>= 0.60), ``"MEDIUM"`` (>= 0.40), or ``"LOW"``.
    """
    s = float(score)
    if s >= 0.60:
        return "HIGH"
    if s >= 0.40:
        return "MEDIUM"
    return "LOW"


def hierarchical_smart_search(
    query_text: str,
    model: Any,
    main_ids: list[str],
    main_embeddings: NDArray[np.float32],
    subtopic_embeddings_cache: dict[str, dict[str, Any]],
    main_threshold: float = 0.30,
) -> tuple[str, str, str, str, str]:
    """Two-tier cosine-similarity search against the ESRS taxonomy.

    First compares *query_text* against main ESRS standard embeddings,
    then drills into the subtopics of the top-3 candidates.  Returns the
    best-matching standard, subtopic, scores, and confidence tier.

    Args:
        query_text: Text to classify (typically an objective span).
        model: ``SentenceTransformer`` instance used for encoding.
        main_ids: Ordered list of ESRS standard identifiers.
        main_embeddings: Pre-computed embeddings for each main standard.
        subtopic_embeddings_cache: Per-standard cache of subtopic
            embeddings produced by :func:`build_esrs_embeddings`.
        main_threshold: Minimum similarity to consider a match valid.

    Returns:
        5-tuple ``(main_id, main_score, sub_id, sub_score, confidence)``.
        All scores are formatted as 4-decimal strings.
    """
    from sklearn.metrics.pairwise import cosine_similarity

    query_embedding = model.encode([query_text])[0].reshape(1, -1)
    main_similarities = cosine_similarity(query_embedding, main_embeddings)[0]
    top_k_indices = np.argsort(main_similarities)[-3:][::-1]
    best_overall_score = -1.0
    best_main_id = "NO_MATCH"
    best_sub_id = "N/A"
    for idx in top_k_indices:
        current_main_id = main_ids[idx]
        current_main_score = main_similarities[idx]
        if current_main_score < 0.15:
            continue
        best_sub_score_branch = 0.0
        best_sub_id_branch = "N/A"
        if current_main_id in subtopic_embeddings_cache:
            sub_embs = subtopic_embeddings_cache[current_main_id]["embeddings"]
            sub_ids = subtopic_embeddings_cache[current_main_id]["ids"]
            if len(sub_ids) > 0:
                sub_sims = cosine_similarity(query_embedding, sub_embs)[0]
                best_sub_idx = np.argmax(sub_sims)
                best_sub_score_branch = sub_sims[best_sub_idx]
                best_sub_id_branch = sub_ids[best_sub_idx]
        branch_max_score = max(current_main_score, best_sub_score_branch)
        if branch_max_score > best_overall_score:
            best_overall_score = branch_max_score
            best_main_id = current_main_id
            if best_sub_score_branch > current_main_score:
                best_sub_id = best_sub_id_branch
            else:
                best_sub_id = best_sub_id_branch if best_sub_score_branch > 0.35 else "N/A"
    if best_overall_score < main_threshold:
        return "NO_MATCH", "0.0000", "N/A", "0.0000", "LOW"
    return (
        best_main_id,
        f"{best_overall_score:.4f}",
        best_sub_id,
        f"{best_overall_score:.4f}" if best_sub_id != "N/A" else "0.0000",
        get_confidence_label(best_overall_score),
    )


def process_single_pdf_to_sentences(
    filepath: Path | str,
    filename: str,
    nlp_layout_model: Any,
    layout_parser: Any,
) -> list[str]:
    """Extract clean sentences from a single PDF via spaCy-layout.

    Reads the PDF page-by-page, normalises Unicode, discards short /
    all-caps header lines, removes non-alphabetic noise, and splits
    remaining text into sentences using the spaCy sentencizer.

    Args:
        filepath: Absolute path to the source PDF file.
        filename: Display name used in the progress bar.
        nlp_layout_model: Loaded spaCy ``Language`` pipeline with a
            sentencizer component.
        layout_parser: ``spaCyLayout`` instance for structural parsing.

    Returns:
        Ordered list of cleaned sentence strings.
    """
    from pypdf import PdfReader, PdfWriter

    all_clean_sentences: list[str] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            reader = PdfReader(filepath)
            num_pages = len(reader.pages)
            for page_num in tqdm(range(num_pages), desc=f"   📄 {filename[:15]}...", leave=False, unit="pág"):
                writer_page = PdfWriter()
                writer_page.add_page(reader.pages[page_num])
                pdf_bytes_io = io.BytesIO()
                writer_page.write(pdf_bytes_io)
                pdf_bytes_io.seek(0)
                doc_page = layout_parser(pdf_bytes_io.getvalue())
                page_text = doc_page.text or ""
                page_text = unicodedata.normalize("NFC", page_text)
                lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
                for line in lines:
                    words = line.split()
                    if len(words) <= 4 or (line.isupper() and len(words) < 10):
                        continue
                    line = re.sub(
                        r'•|\t|[^a-zA-Z0-9\s.,:;()%-/\[\]\{\}\<\>áéíóúÁÉÍÓÚñÑüÜçÇ\'"«»""'']',
                        " ",
                        line,
                    ).strip()
                    if not line:
                        continue
                    doc_line = nlp_layout_model(line)
                    for s in doc_line.sents:
                        text = re.sub(r"\s+", " ", s.text).strip()
                        if text:
                            all_clean_sentences.append(text)
        except Exception as e:
            tqdm.write(f"⚠️ Advertencia: Error en '{filename}': {e}")
    return all_clean_sentences


def build_esrs_embeddings(
    model_st: Any,
    esrs_knowledge_base: dict[str, dict[str, Any]],
) -> tuple[list[str], NDArray[np.float32], dict[str, dict[str, Any]]]:
    """Pre-compute sentence-transformer embeddings for the ESRS taxonomy.

    Encodes main-standard descriptions and, for each standard, its
    subtopic descriptions.  The results feed into
    :func:`hierarchical_smart_search`.

    Args:
        model_st: Loaded ``SentenceTransformer`` model.
        esrs_knowledge_base: ESRS taxonomy dict as defined in
            :mod:`core.esrs_knowledge`.

    Returns:
        3-tuple ``(main_ids, main_embeddings, subtopic_cache)`` where
        *subtopic_cache* maps each standard id to its subtopic ids and
        their embeddings.
    """
    main_ids: list[str] = list(esrs_knowledge_base.keys())
    main_texts: list[str] = [data["description"] for data in esrs_knowledge_base.values()]
    main_embeddings: NDArray[np.float32] = model_st.encode(main_texts, show_progress_bar=False)
    subtopic_cache: dict[str, dict[str, Any]] = {}
    for esrs_id, data in esrs_knowledge_base.items():
        sub_dict = data.get("subtopics", {})
        if sub_dict:
            s_ids = list(sub_dict.keys())
            s_texts = list(sub_dict.values())
            s_embs = model_st.encode(s_texts, show_progress_bar=False)
            subtopic_cache[esrs_id] = {"ids": s_ids, "embeddings": s_embs}
        else:
            subtopic_cache[esrs_id] = {"ids": [], "embeddings": []}
    return main_ids, main_embeddings, subtopic_cache
