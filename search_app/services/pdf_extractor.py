"""PDF text extraction using PyMuPDF (fitz) with page-level fidelity."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF

from search_app.services.text_processing import (
    normalize_uzbek_text,
    strip_repeated_headers_footers,
)


@dataclass(frozen=True)
class ExtractedPage:
    """Extracted and cleaned text for a single 1-indexed PDF page."""

    page_number: int
    text: str
    word_count: int
    is_likely_scanned: bool


@dataclass(frozen=True)
class ExtractedPDF:
    """Full extraction output for a PDF document."""

    page_count: int
    pages: list[ExtractedPage]
    empty_pages_count: int


def extract_pdf_pages(file_path: str | Path) -> ExtractedPDF:
    """Extract readable text page by page from a PDF file.

    Uses PyMuPDF's sorted text extraction to maintain natural reading order
    across paragraphs and columns, removes repeated headers/footers across
    multi-page books, and flags pages with virtually no selectable text
    (likely scanned images).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF fayl topilmadi: {path}")

    raw_pages: list[str] = []
    with fitz.open(str(path)) as pdf_doc:
        if pdf_doc.is_encrypted and not pdf_doc.authenticate(""):
            raise ValueError(
                "PDF fayl parol bilan himoyalangan. Iltimos, parolsiz fayl yuklang."
            )

        page_count = pdf_doc.page_count
        if page_count == 0:
            raise ValueError("PDF faylda birorta ham sahifa topilmadi.")

        for page in pdf_doc:
            # sort=True keeps multi-column / block reading order coherent
            text = page.get_text("text", sort=True)
            raw_pages.append(normalize_uzbek_text(text))

    cleaned_pages = strip_repeated_headers_footers(raw_pages)

    extracted: list[ExtractedPage] = []
    empty_count = 0
    for idx, text in enumerate(cleaned_pages, start=1):
        words = text.split()
        word_count = len(words)
        # Fewer than 5 words usually indicates a cover image or scanned page
        is_empty = word_count < 5
        if is_empty:
            empty_count += 1
        extracted.append(
            ExtractedPage(
                page_number=idx,
                text=text,
                word_count=word_count,
                is_likely_scanned=is_empty,
            )
        )

    return ExtractedPDF(
        page_count=page_count,
        pages=extracted,
        empty_pages_count=empty_count,
    )
