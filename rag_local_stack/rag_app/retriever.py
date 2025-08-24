\
import yaml, numpy as np, json
from pathlib import Path
from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
from .embed import Embedder
from .index import load_index

def cosine_sim(a, b):
    return (a @ b.T)

def hybrid_search(query: str, config_path: str, top_k: int = 8) -> List[Dict[str, Any]]:
    cfg = yaml.safe_load(Path(config_path).read_text())
    index_dir = cfg["index_dir"]
    top_k = cfg["retriever"]["top_k"]
    index, embeddings, meta = load_index(index_dir)
    embedder = Embedder(config_path)
    q = embedder.encode([query])[0].astype('float32')
    sims = (embeddings @ q.T)  # cosine since normalized
    top_idx = np.argsort(-sims)[:top_k].tolist()
    candidates = [{"score_vec": float(sims[i]), **meta[i]} for i in top_idx]

    if cfg["retriever"].get("hybrid_bm25", True):
        corpus = [m["text"] for m in meta]
        bm25 = BM25Okapi([c.split() for c in corpus])
        bm_scores = bm25.get_scores(query.split())
        for i, c in enumerate(candidates):
            c["score_bm25"] = float(bm_scores[top_idx[i]])
        # simple re-rank by sum
        candidates = sorted(candidates, key=lambda x: x.get("score_vec",0)+x.get("score_bm25",0), reverse=True)

    # Optional rerank with bge reranker
    if cfg.get("reranker", {}).get("enabled", False):
        try:
            from FlagEmbedding import FlagReranker
            r_model = FlagReranker(cfg["reranker"]["model_name"], use_fp16=True)
            pairs = [(query, c["text"]) for c in candidates]
            r_scores = r_model.compute_score(pairs, normalize=True)
            for c, s in zip(candidates, r_scores):
                c["rerank"] = float(s)
            candidates = sorted(candidates, key=lambda x: x.get("rerank",0), reverse=True)
        except Exception as e:
            pass

    return candidates[:top_k]
