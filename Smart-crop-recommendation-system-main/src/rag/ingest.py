"""Read PDF, DOCX, TXT and MD files, clean the text and split it into overlapping chunks."""
import re
from pathlib import Path

def read(path: Path):
    """Return [(page_number_or_None, text)]."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        return [(i, p.extract_text() or "") for i, p in enumerate(PdfReader(path).pages, 1)]
    if ext == ".docx":
        from docx import Document
        d = Document(path)
        rows = [" | ".join(c.text for c in r.cells) for t in d.tables for r in t.rows]
        return [(None, "\n".join([p.text for p in d.paragraphs] + rows))]
    if ext in (".txt", ".md"):
        return [(None, path.read_text(encoding="utf-8", errors="ignore"))]
    raise ValueError(f"Unsupported file type: {ext}")

def chunk(path: Path, size=180, overlap=30):
    out = []
    for page, raw in read(path):
        text = re.sub(r"-\n(?=\w)", "", raw)
        sections = re.split(r"(?m)^(?=## )", text) if path.suffix.lower() == ".md" else [text]
        for section in sections:
            words = section.split()
            for i in range(0, len(words), size - overlap):
                out.append({"source": path.name, "page": page, "text": " ".join(words[i:i + size])})
                if i + size >= len(words):
                    break
    return out
