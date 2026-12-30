"""Document text extraction and deterministic chunking."""

from pathlib import Path

import fitz
from docx import Document as DocxDocument

from rag_lab.config import SUPPORTED_EXTENSIONS


def extract_pages(path: Path) -> list[tuple[int | None, str]]:
    """Return (page_number, text) pairs; non-paginated formats use None."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix}")

    if suffix == ".pdf":
        with fitz.open(path) as pdf:
            return [
                (page_number, page.get_text("text").strip())
                for page_number, page in enumerate(pdf, start=1)
                if page.get_text("text").strip()
            ]

    if suffix == ".docx":
        document = DocxDocument(path)
        text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
        return [(None, text)] if text.strip() else []

    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return [(None, text)] if text else []


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[str]:
    """Split text by words, retaining a configurable overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    words = text.split()
    if not words:
        return []

    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def chunk_pages(
    pages: list[tuple[int | None, str]],
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[dict]:
    """Chunk each page independently so page citations remain reliable."""
    result = []
    for page_number, text in pages:
        for chunk_index, chunk in enumerate(
            chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        ):
            result.append(
                {
                    "text": chunk,
                    "page_number": page_number,
                    "page_chunk_index": chunk_index,
                }
            )
    return result
