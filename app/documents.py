"""Reading PDFs and splitting them into chunks."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.cleaning import clean_pages
from app.config import Settings

READY = "ready"
NEEDS_OCR = "needs_ocr"
FAILED = "failed"
SKIPPED = "skipped"


@dataclass
class Extraction:
    status: str
    message: str = ""
    page_count: int = 0
    pages: list[Document] = field(default_factory=list)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_pdf(path: Path, settings: Settings) -> Extraction:
    """Read text page by page. Never raises: problems come back as a status and a short reason."""
    try:
        size = path.stat().st_size
        if size > settings.max_pdf_mb * 1024 * 1024:
            return Extraction(SKIPPED, f"larger than the {settings.max_pdf_mb} MB limit")
        with open(path, "rb") as handle:
            if b"%PDF" not in handle.read(1024):
                return Extraction(FAILED, "not a valid PDF file")

        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                unlocked = reader.decrypt("")
            except Exception:  # noqa: BLE001 - wrong or unsupported encryption
                unlocked = 0
            if not unlocked:
                return Extraction(FAILED, "password-protected")

        page_count = len(reader.pages)
        if page_count > settings.max_pdf_pages:
            return Extraction(SKIPPED, f"more than {settings.max_pdf_pages} pages", page_count)

        raw_pages: list[str] = []
        for page in reader.pages:
            try:
                raw_pages.append(page.extract_text() or "")
            except Exception:  # noqa: BLE001 - one bad page should not lose the whole file
                raw_pages.append("")

        pages: list[Document] = []
        for number, text in enumerate(clean_pages(raw_pages), start=1):
            if text:
                pages.append(Document(page_content=text, metadata={"source": path.name, "page": number}))

        if not pages:
            return Extraction(NEEDS_OCR, "no readable text (probably a scanned PDF)", page_count)
        return Extraction(READY, "", page_count, pages)
    except Exception as exc:  # noqa: BLE001
        return Extraction(FAILED, f"could not be read ({type(exc).__name__})")


def chunk_pages(pages: list[Document], sha256: str, settings: Settings) -> list[Document]:
    """Split pages into overlapping chunks; each chunk keeps its file name and page number."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(pages)
    filename = pages[0].metadata["source"] if pages else ""
    for number, chunk in enumerate(chunks):
        chunk.metadata["document_id"] = sha256
        chunk.metadata["chunk_id"] = hashlib.sha256(f"{filename}|{sha256}|{number}".encode()).hexdigest()[:32]
    return chunks
