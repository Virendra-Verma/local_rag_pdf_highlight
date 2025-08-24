\
import os, json, yaml
from pathlib import Path
from typing import List, Dict, Any
from .chunk import chunk_pdf
from .embed import build_embeddings
from .index import upsert

def ingest(pdf_paths: List[str], config_path: str):
    cfg = yaml.safe_load(Path(config_path).read_text())
    index_dir = cfg["index_dir"]
    all_chunks: List[Dict[str, Any]] = []
    for p in pdf_paths:
        chunks = chunk_pdf(p, config_path)
        all_chunks.extend(chunks)
    X = build_embeddings(all_chunks, config_path)
    upsert(index_dir, X.astype("float32"), all_chunks)
    print(f"Ingested {len(all_chunks)} chunks from {len(pdf_paths)} PDFs into {index_dir}")
