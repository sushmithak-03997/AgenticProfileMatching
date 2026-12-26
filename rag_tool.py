"""Adapter: Milestone 2 hybrid retrieval (BM25 + semantic + RRF) over the resume folder."""
import os
from functools import lru_cache
from pathlib import Path
os.environ.setdefault("RAG_CANDIDATES", "1000")   # enough chunks to rank 100 resumes
import rag_pipeline

@lru_cache
def _retriever():   # index is rebuilt once per run, so new resumes are picked up
    index = Path("resume_index")
    rag_pipeline.ingest(Path(os.getenv("RESUME_DIR", "resumes")), index)
    return rag_pipeline.Retriever(index)

def search(query: str, k: int = 10) -> list:
    """Top k resume filenames; each resume ranks by its best chunk."""
    r = _retriever()
    # no _access.yaml for resumes, so Milestone 2 defaults every file to admin only
    hits = r.search(query, role="admin", k=len(r.chunks)).hits
    return list(dict.fromkeys(r.chunks[h["chunk_id"]].source_path for h in hits))[:k]
