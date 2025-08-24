# Local RAG over PDFs — Citations & Exact Highlight

This repository provides an **end-to-end Retrieval-Augmented Generation (RAG)** pipeline using a **local, open-source stack** with **exact PDF highlights** for cited evidence.

## Features
- Mixed PDF ingestion: native text and scanned via **Tesseract OCR**
- Layout-preserving chunking with span bounding boxes
- Local embeddings via `BAAI/bge-small-en-v1.5` (SentenceTransformers)
- Vector index with **FAISS**
- Hybrid retrieval (Vector + BM25), optional **BGE reranker**
- Generation via local **Ollama** LLM (e.g., `llama3.1:8b`)
- **Citations & exact highlights** saved as annotated PDFs (PyMuPDF)
- Optional **Streamlit** chat UI

## Quickstart

```bash
# 1) Create venv & install deps
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt

# 2) (One-time) Install OCR engine
# - Windows/Mac/Linux: install Tesseract from https://tesseract-ocr.github.io/tessdoc/Installation.html

# 3) (Optional) Local LLM via Ollama
# https://ollama.com
ollama pull llama3.1:8b

# 4) Ingest your PDFs
python main.py ingest sample_pdfs/native_sample.pdf sample_pdfs/scanned_sample.pdf

# 5) Ask a question
python main.py query "What is this document about?"

# 6) Streamlit UI
streamlit run rag_app/ui_app.py
```

## Folder layout
```
rag_app/
  utils/pdf_utils.py   # text+spans from PDFs
  ocr.py               # OCR fallback
  chunk.py             # chunking with bbox union per chunk
  embed.py             # local embeddings
  index.py             # FAISS index save/load
  retriever.py         # hybrid retrieval (+optional reranker)
  llm.py               # generator via local Ollama
  highlight.py         # annotate PDFs with rectangles
ui_app.py              # Streamlit chat
main.py                # CLI (ingest, query)
config.yaml            # tweak models and params
sample_pdfs/           # two tiny PDFs for smoke tests
```

## Evaluation
- Basic retrieval metrics (hit rate, MRR) can be added in `evaluate.py`.
- For faithfulness, you can prompt the local LLM to judge, or integrate RAGAS-style metrics.

## Notes
- Exact highlights are **chunk-level** unions; you can refine by matching answer spans and shrinking boxes.
- Everything runs locally; internet is only needed the first time to download models.
