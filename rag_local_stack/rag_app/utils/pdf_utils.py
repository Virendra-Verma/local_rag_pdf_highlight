\
import io
from typing import List, Tuple, Dict, Any
import pdfplumber

# Structure returned by extract_pages_with_spans:
# [
#   {
#     "page_index": int,
#     "width": float,
#     "height": float,
#     "spans": [
#         {"text": "string", "bbox": (x0,y0,x1,y1)}
#     ]
#   },
#   ...
# ]

def extract_pages_with_spans(pdf_path: str) -> List[Dict[str, Any]]:
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            words = page.extract_words(x_tolerance=1, y_tolerance=1, keep_blank_chars=False, use_text_flow=True)
            spans = []
            if words:
                for w in words:
                    spans.append({
                        "text": w["text"],
                        "bbox": (w["x0"], w["top"], w["x1"], w["bottom"]),
                    })
            pages.append({
                "page_index": i,
                "width": page.width,
                "height": page.height,
                "spans": spans
            })
    return pages

def page_text(spans: List[Dict[str, Any]]) -> str:
    return " ".join(s["text"] for s in spans)

def spans_to_chunks(spans: List[Dict[str, Any]], target_chars: int = 1200, overlap_chars: int = 200):
    # Greedy chunker over span texts; keeps rough layout ordering.
    chunks = []
    buf = []
    buf_len = 0
    for s in spans:
        t = s["text"]
        if buf_len + len(t) + 1 > target_chars and buf:
            chunks.append(buf.copy())
            # overlap by last ~overlap_chars worth of spans
            back = []
            count = 0
            for span in reversed(buf):
                back.append(span)
                count += len(span["text"]) + 1
                if count >= overlap_chars:
                    break
            buf = list(reversed(back))
            buf_len = sum(len(x["text"]) + 1 for x in buf)
        buf.append(s)
        buf_len += len(t) + 1
    if buf:
        chunks.append(buf)
    return chunks

def chunk_text_from_pages(pages, target_chars=1200, overlap_chars=200):
    out = []
    for p in pages:
        chunks = spans_to_chunks(p["spans"], target_chars, overlap_chars)
        for idx, c in enumerate(chunks):
            text = " ".join(x["text"] for x in c)
            # Store minimal bounding box union for highlighting
            if c:
                x0 = min(s["bbox"][0] for s in c)
                y0 = min(s["bbox"][1] for s in c)
                x1 = max(s["bbox"][2] for s in c)
                y1 = max(s["bbox"][3] for s in c)
                bbox = (x0, y0, x1, y1)
            else:
                bbox = (0,0,0,0)
            out.append({
                "page_index": p["page_index"],
                "text": text,
                "bbox": bbox,
                "page_size": (p["width"], p["height"])
            })
    return out
