\
from typing import List, Dict, Any, Tuple
import fitz  # PyMuPDF

def highlight_citations(pdf_path: str, boxes: List[Tuple[int, Tuple[float,float,float,float]]], out_path: str, color=(1,0,0)):
    doc = fitz.open(pdf_path)
    for page_idx, bbox in boxes:
        if page_idx < 0 or page_idx >= len(doc):
            continue
        page = doc[page_idx]
        rect = fitz.Rect(*bbox)
        annot = page.add_rect_annot(rect)
        annot.set_colors(stroke=color, fill=(1,0,0,0.05))
        annot.set_border(width=1)
        annot.update()
    doc.save(out_path)
    doc.close()
