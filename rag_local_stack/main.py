
import argparse, yaml, json, os # pyright: ignore[reportMissingModuleSource]
from pathlib import Path
from rag_app.ingest import ingest
from rag_app.retriever import hybrid_search
from rag_app.llm import generate_answer
from rag_app.highlight import highlight_citations

def cmd_ingest(args):
    ingest(args.pdfs, args.config)

def cmd_query(args):
    hits = hybrid_search(args.query, args.config)
    # Take top 4 for generation
    contexts = hits[:4]
    out = generate_answer(args.query, contexts, args.config)
    print("\n=== ANSWER ===\n")
    print(out["answer"])
    # Prepare highlights
    boxes = [(c["page_index"], c["bbox"]) for c in contexts]
    cfg = yaml.safe_load(Path(args.config).read_text())
    color = tuple(cfg["ui"]["highlight_color"])
    # Save annotated copies next to sources
    for c in contexts:
        src_pdf = c["source_pdf"]
        stem = Path(src_pdf).stem
        out_path = str(Path(src_pdf).with_name(stem + "_highlighted.pdf"))
        highlight_citations(src_pdf, boxes=[(c["page_index"], c["bbox"])], out_path=out_path, color=color)
        print(f"Highlighted: {out_path} (page {c['page_index']+1})")

def main():
    p = argparse.ArgumentParser(description="Local RAG Stack")
    sub = p.add_subparsers()

    p_ing = sub.add_parser("ingest", help="Ingest PDF files")
    p_ing.add_argument("--config", default="config.yaml")
    p_ing.add_argument("pdfs", nargs="+", help="PDF paths")
    p_ing.set_defaults(func=cmd_ingest)

    p_q = sub.add_parser("query", help="Query the index")
    p_q.add_argument("--config", default="config.yaml")
    p_q.add_argument("query")
    p_q.set_defaults(func=cmd_query)

    args = p.parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        p.print_help()

if __name__ == "__main__":
    main()
