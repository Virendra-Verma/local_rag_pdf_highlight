\
import yaml
from pathlib import Path
from typing import List, Dict, Any
from .utils.pdf_utils import extract_pages_with_spans, chunk_text_from_pages
from .ocr import ocr_pdf_to_text_spans

def chunk_pdf(pdf_path: str, config_path: str) -> List[Dict[str, Any]]:
    cfg = yaml.safe_load(Path(config_path).read_text())
    target = cfg["chunk"]["target_chars"]
    overlap = cfg["chunk"]["overlap_chars"]
    # Attempt native extraction
    pages = extract_pages_with_spans(pdf_path)
    total_text = sum(len(" ".join(s["text"] for s in p["spans"])) for p in pages)
    # If text very low, fallback to OCR
    if total_text < 30:
        pages = ocr_pdf_to_text_spans(pdf_path)
    chunks = chunk_text_from_pages(pages, target, overlap)
    # decorate with source
    for c in chunks:
        c["source_pdf"] = pdf_path
    return chunks
