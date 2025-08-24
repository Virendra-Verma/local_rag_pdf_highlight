\
import yaml
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, config_path: str):
        cfg = yaml.safe_load(Path(config_path).read_text())
        self.model_name = cfg["embedding"]["model_name"]
        self.device = cfg["embedding"].get("device", "cpu")
        self.model = SentenceTransformer(self.model_name, device=self.device)

    def encode(self, texts: List[str]) -> np.ndarray:
        return np.array(self.model.encode(texts, normalize_embeddings=True))

def build_embeddings(chunks: List[Dict[str, Any]], config_path: str):
    emb = Embedder(config_path)
    X = emb.encode([c["text"] for c in chunks])
    return X
