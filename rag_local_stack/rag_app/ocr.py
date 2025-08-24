\
from typing import Dict, Any, List
import os
import tempfile
import pdfplumber
import pytesseract
from PIL import Image

def ocr_pdf_to_text_spans(pdf_path: str) -> List[Dict[str, Any]]:
    """OCR each page image to words with bbox-like spans (approx by line)."""
    out_pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            # Rasterize page to image
            im = page.to_image(resolution=200).original
            # Run OCR
            data = pytesseract.image_to_data(im, output_type=pytesseract.Output.DICT)
            # Build spans (group by line number)
            spans = []
            n = len(data["text"])
            for idx in range(n):
                txt = data["text"][idx].strip()
                if not txt:
                    continue
                (x, y, w, h) = (data["left"][idx], data["top"][idx], data["width"][idx], data["height"][idx])
                spans.append({
                    "text": txt,
                    "bbox": (x, y, x + w, y + h)
                })
            out_pages.append({
                "page_index": i,
                "width": im.width,
                "height": im.height,
                "spans": spans
            })
    return out_pages
