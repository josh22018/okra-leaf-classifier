"""Small local retrieval over the documents in knowledge/ (TF-IDF, no downloads)."""

import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"
CHUNK_CHARS = 1000


def read_document(name: str, data) -> str:
    """Text of a .md, .txt or .pdf file. `data` is a path or a file-like object."""
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(data).pages)
    raw = data.read_bytes() if isinstance(data, Path) else data.getvalue()
    return raw.decode("utf-8", errors="ignore")


def chunk(name: str, text: str):
    """Split on headings and blank lines; each chunk keeps the document title."""
    title = next((l.lstrip("# ").strip() for l in text.splitlines() if l.startswith("# ")), name)
    pieces, current = [], ""
    for block in re.split(r"\n\s*\n|\n(?=## )", text):
        block = block.strip()
        while len(block) > CHUNK_CHARS:
            pieces.append(block[:CHUNK_CHARS])
            block = block[CHUNK_CHARS:]
        if current and (block.startswith("## ") or len(current) + len(block) > CHUNK_CHARS):
            pieces.append(current)
            current = ""
        current = f"{current}\n{block}".strip()
    pieces.append(current)
    return [{"source": name, "text": f"{title}\n{p}"} for p in pieces if p and p != f"# {title}"]


def load_chunks():
    files = sorted(p for p in KNOWLEDGE_DIR.glob("*") if p.suffix.lower() in {".md", ".txt", ".pdf"})
    return [c for p in files for c in chunk(p.name, read_document(p.name, p))]


def search(query: str, chunks, k: int = 4):
    if not chunks:
        return []
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vec.fit_transform(c["text"] for c in chunks)
    scores = (matrix @ vec.transform([query]).T).toarray().ravel()
    return [chunks[i] for i in scores.argsort()[::-1][:k] if scores[i] > 0]
