\
import streamlit as st
from pathlib import Path
import yaml, tempfile, os
from rag_app.ingest import ingest
from rag_app.retriever import hybrid_search
from rag_app.llm import generate_answer
from rag_app.highlight import highlight_citations

st.set_page_config(page_title="Local RAG (PDF) — Citations & Highlights", layout="wide")

st.title("Local RAG over PDFs — Citations with Highlight")

with st.sidebar:
    st.header("Ingestion")
    cfg_path = st.text_input("Config path", "config.yaml")
    uploaded = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    if st.button("Ingest PDFs"):
        tmp_paths = []
        for f in uploaded or []:
            tmp = Path(tempfile.gettempdir()) / f.name
            tmp.write_bytes(f.read())
            tmp_paths.append(str(tmp))
        if tmp_paths:
            ingest(tmp_paths, cfg_path)
            st.success(f"Ingested {len(tmp_paths)} PDFs.")
        else:
            st.warning("Please upload at least one PDF.")

st.divider()
query = st.text_input("Ask a question about the ingested PDFs")
if st.button("Search") and query:
    hits = hybrid_search(query, cfg_path)
    contexts = hits[:4]
    answer = generate_answer(query, contexts, cfg_path)["answer"]
    st.subheader("Answer")
    st.write(answer)

    st.subheader("Evidence")
    for i, c in enumerate(contexts, start=1):
        st.markdown(f"**[{i}] {Path(c['source_pdf']).name} — page {c['page_index']+1}**")
        st.write(c["text"][:500] + ("..." if len(c["text"])>500 else ""))
        # produce a highlighted pdf and show as a rendered image
        src_pdf = c["source_pdf"]
        stem = Path(src_pdf).stem
        out_pdf = str(Path(src_pdf).with_name(stem + f"_hit{i}_highlighted.pdf"))
        highlight_citations(src_pdf, boxes=[(c["page_index"], c["bbox"])], out_path=out_pdf, color=tuple(yaml.safe_load(Path(cfg_path).read_text())["ui"]["highlight_color"]))
        st.caption(f"Saved: {out_pdf}")
