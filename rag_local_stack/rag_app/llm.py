\
import yaml, json, requests
from pathlib import Path
from typing import List, Dict, Any

SYS_PROMPT = """You are a precise RAG assistant. Answer using ONLY the provided context.
- Cite sources like (source.pdf p.3) for each claim.
- If unsure, say you don't know.
- Include a brief bullet list of quoted evidence lines under 'Evidence'.
"""

def generate_answer(query: str, contexts: List[Dict[str, Any]], config_path: str) -> Dict[str, Any]:
    cfg = yaml.safe_load(Path(config_path).read_text())
    host = cfg["generator"]["host"]
    model = cfg["generator"]["model"]
    context_text = ""
    for i, c in enumerate(contexts):
        context_text += f"[{i+1}] FILE={Path(c['source_pdf']).name} PAGE={c['page_index']+1}\n{c['text']}\n\n"

    prompt = f"{SYS_PROMPT}\n\nContext:\n{context_text}\nUser question: {query}\n\nAnswer:"
    if cfg["generator"]["provider"] == "ollama":
        resp = requests.post(f"{host}/api/generate", json={"model": model, "prompt": prompt, "stream": False}, timeout=120)
        resp.raise_for_status()
        out = resp.json()["response"]
        return {"answer": out}
    else:
        raise ValueError("Only 'ollama' provider implemented in this template.")
