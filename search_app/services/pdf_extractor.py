"""PDF text extraction using PyMuPDF with layout-aware tables & Tesseract OCR fallback."""
from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
from django.conf import settings

from search_app.services.text_processing import (
    normalize_uzbek_text,
    strip_repeated_headers_footers,
)

logger = logging.getLogger(__name__)

_PREFERRED_OCR_LANGS: tuple[str, ...] = ("uzb", "uzb_cyrl", "rus", "eng")
_cached_ocr_lang_str: str | None = None


@dataclass(frozen=True)
class ExtractedPage:
    """Extracted and cleaned text for a single 1-indexed PDF page."""

    page_number: int
    text: str
    word_count: int
    is_likely_scanned: bool
    used_ocr: bool = False
    tables_count: int = 0


@dataclass(frozen=True)
class ExtractedPDF:
    """Full extraction output for a PDF document."""

    page_count: int
    pages: list[ExtractedPage]
    empty_pages_count: int
    ocr_pages_count: int = 0
    tables_count: int = 0


def _resolve_ocr_lang_string() -> str | None:
    """Return available Tesseract language string (e.g. 'uzb+uzb_cyrl+rus+eng') or None."""
    global _cached_ocr_lang_str
    if _cached_ocr_lang_str is not None:
        return _cached_ocr_lang_str or None

    if not shutil.which("tesseract"):
        _cached_ocr_lang_str = ""
        return None

    try:
        import pytesseract

        available = set(pytesseract.get_languages(config=""))
        picked = [lang for lang in _PREFERRED_OCR_LANGS if lang in available]
        if not picked and available:
            picked = [next(iter(available))]
        _cached_ocr_lang_str = "+".join(picked)
        if _cached_ocr_lang_str:
            logger.info("Tesseract OCR tayyor (tillar: %s)", _cached_ocr_lang_str)
        return _cached_ocr_lang_str or None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Tesseract OCR tekshirishda xatolik: %s", exc)
        _cached_ocr_lang_str = ""
        return None


def _ocr_pdf_page(page: fitz.Page) -> str:
    """Render a scanned PDF page to grayscale image and extract Uzbek/Russian/English text."""
    lang_str = _resolve_ocr_lang_string()
    if not lang_str:
        return ""

    try:
        import pytesseract
        from PIL import Image

        dpi = getattr(settings, "OCR_DPI", 220)
        pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
        img = Image.frombytes("L", [pix.width, pix.height], pix.samples)
        raw_text = pytesseract.image_to_string(img, lang=lang_str, config="--psm 6")
        return normalize_uzbek_text(raw_text)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Sahifa OCR qilishda xatolik (p.%d): %s", page.number + 1, exc)
        return ""


def _format_table_as_markdown(rows: list[list[str | None]]) -> str:
    """Convert extracted table cells into a clean Markdown table preserving columns."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cleaned_cells = [
            normalize_uzbek_text(cell or "").replace("\n", " ").replace("|", "/")
            for cell in row
        ]
        if any(cleaned_cells):
            cleaned_rows.append(cleaned_cells)

    if len(cleaned_rows) < 2:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    if col_count < 2:
        return ""

    # Require meaningful text across the table (avoid decorative layout borders)
    total_alpha = sum(
        sum(1 for ch in cell if ch.isalpha())
        for row in cleaned_rows
        for cell in row
    )
    if total_alpha < 20:
        return ""

    padded = [row + [""] * (col_count - len(row)) for row in cleaned_rows]
    header = padded[0]
    separator = ["---"] * col_count
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for data_row in padded[1:]:
        lines.append("| " + " | ".join(data_row) + " |")
    return "\n".join(lines)


def _extract_page_with_tables(page: fitz.Page) -> tuple[str, int]:
    """Extract text preserving layout-aware Markdown tables in reading order."""
    table_items: list[tuple[float, fitz.Rect, str]] = []

    try:
        table_finder = page.find_tables()
        for tbl in getattr(table_finder, "tables", []):
            raw_rows = tbl.extract()
            if not raw_rows:
                continue
            md = _format_table_as_markdown(raw_rows)
            if md:
                rect = fitz.Rect(tbl.bbox)
                table_items.append((rect.y0, rect, md))
    except Exception as exc:  # noqa: BLE001
        logger.debug("Jadval aniqlash o'tkazib yuborildi (p.%d): %s", page.number + 1, exc)

    if not table_items:
        return normalize_uzbek_text(page.get_text("text", sort=True)), 0

    # Combine non-table text blocks and Markdown tables ordered top-to-bottom
    ordered_parts: list[tuple[float, float, str]] = []
    for y0, _, md in table_items:
        ordered_parts.append((y0, 0.0, md))

    blocks = page.get_text("blocks", sort=True)
    for block in blocks:
        # Block tuple: (x0, y0, x1, y1, text, block_no, block_type)
        if len(block) < 7 or block[6] != 0:
            continue
        bx0, by0, bx1, by1, btext = block[0], block[1], block[2], block[3], block[4]
        center = fitz.Point((bx0 + bx1) / 2.0, (by0 + by1) / 2.0)
        if any(rect.contains(center) for _, rect, _ in table_items):
            continue
        cleaned = normalize_uzbek_text(btext)
        if cleaned:
            ordered_parts.append((by0, bx0, cleaned))

    ordered_parts.sort(key=lambda item: (round(item[0], 1), round(item[1], 1)))
    combined = "\n\n".join(part for _, _, part in ordered_parts)
    return normalize_uzbek_text(combined), len(table_items)


def extract_pdf_pages(file_path: str | Path) -> ExtractedPDF:
    """Extract readable text page by page with Markdown tables & automatic OCR fallback.

    1. Extracts native text + Markdown tables via PyMuPDF.
    2. Strips repeated headers/footers across multi-page books.
    3. For pages with < 10 native words (likely scanned images), automatically
       falls back to Tesseract OCR (Uzbek Latin + Cyrillic + Russian + English)
       when OCR_ENABLED=True and tesseract is installed.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF fayl topilmadi: {path}")

    ocr_enabled = getattr(settings, "OCR_ENABLED", True)
    raw_pages: list[str] = []
    table_counts: list[int] = []
    ocr_flags: list[bool] = []

    with fitz.open(str(path)) as pdf_doc:
        if pdf_doc.is_encrypted and not pdf_doc.authenticate(""):
            raise ValueError(
                "PDF fayl parol bilan himoyalangan. Iltimos, parolsiz fayl yuklang."
            )

        page_count = pdf_doc.page_count
        if page_count == 0:
            raise ValueError("PDF faylda birorta ham sahifa topilmadi.")

        for page in pdf_doc:
            text, n_tables = _extract_page_with_tables(page)
            used_ocr = False

            # Automatic OCR fallback for scanned / image-only pages
            if ocr_enabled and len(text.split()) < 10:
                ocr_text = _ocr_pdf_page(page)
                if len(ocr_text.split()) > len(text.split()):
                    text = ocr_text
                    used_ocr = True

            raw_pages.append(text)
            table_counts.append(n_tables)
            ocr_flags.append(used_ocr)

    cleaned_pages = strip_repeated_headers_footers(raw_pages)

    extracted: list[ExtractedPage] = []
    empty_count = 0
    ocr_count = 0
    total_tables = sum(table_counts)

    for idx, (text, n_tables, used_ocr) in enumerate(
        zip(cleaned_pages, table_counts, ocr_flags), start=1
    ):
        words = text.split()
        word_count = len(words)
        is_empty = word_count < 5
        if is_empty:
            empty_count += 1
        if used_ocr and not is_empty:
            ocr_count += 1
        extracted.append(
            ExtractedPage(
                page_number=idx,
                text=text,
                word_count=word_count,
                is_likely_scanned=is_empty,
                used_ocr=used_ocr and not is_empty,
                tables_count=n_tables,
            )
        )

    return ExtractedPDF(
        page_count=page_count,
        pages=extracted,
        empty_pages_count=empty_count,
        ocr_pages_count=ocr_count,
        tables_count=total_tables,
    )
