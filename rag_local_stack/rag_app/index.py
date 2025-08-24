\
import os, yaml, faiss
import numpy as np
from pathlib import Path
from typing import List, Dict, Any

def save_index(index_dir: str, index: faiss.IndexFlatIP, embeddings: np.ndarray, meta: List[Dict[str, Any]]):
    os.makedirs(index_dir, exist_ok=True)
    faiss.write_index(index, str(Path(index_dir) / "faiss.index"))
    np.save(Path(index_dir) / "embeddings.npy", embeddings)
    import json
    Path(index_dir).joinpath("meta.json").write_text(json.dumps(meta, indent=2))

def load_index(index_dir: str):
    import json
    index = faiss.read_index(str(Path(index_dir) / "faiss.index"))
    embeddings = np.load(str(Path(index_dir) / "embeddings.npy"))
    meta = json.loads(Path(index_dir).joinpath("meta.json").read_text())
    return index, embeddings, meta

def build_faiss_index(embeddings: np.ndarray):
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(embeddings.astype('float32'))
    return index

def upsert(index_dir: str, embeddings: np.ndarray, meta: List[Dict[str, Any]]):
    # Overwrite for simplicity
    idx = build_faiss_index(embeddings)
    save_index(index_dir, idx, embeddings, meta)
