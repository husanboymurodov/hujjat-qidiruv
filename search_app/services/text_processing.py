"""Uzbek-aware text cleaning, normalization, header stripping, and chunking."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

# All apostrophe / modifier-letter variants frequently encountered in Uzbek PDFs
# (o', g', ma'lumot, ta'til, etc.). Standardizing them avoids broken tokenization.
_APOSTROPHE_VARIANTS = re.compile(r"[`´’‘ʼʻʹ′]")
_SOFT_HYPHEN = "\u00ad"
_LINE_WRAP_HYPHEN = re.compile(r"([A-Za-zА-Яа-яЎўҚқҒғҲҳЁё])-\s*\n\s*([A-Za-zА-Яа-яЎўҚқҒғҲҳЁё])")
_MULTI_SPACE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_DIGITS_ONLY = re.compile(r"^\s*[-–—]?\s*\d+\s*[-–—]?\s*$")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZА-ЯЎҚҒҲЁ0-9«\"(\[])")

# Cross-lingual concept clusters bridging Uzbek (Latin/Cyrillic), English, and Russian.
# Enables both colloquial-vs-formal Uzbek matching AND cross-lingual search
# (e.g., searching "salary", "зарплата", or "beard" across Uzbek PDFs, or vice versa).
MULTILINGUAL_CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("ish haqi", "maosh", "oylik to'lov", "oylik daromad", "salary", "wage", "payroll", "зарплата", "оклад"),
    ("dam olish", "ta'til", "mehnat ta'tili", "vacation", "annual leave", "holiday", "отпуск"),
    ("parol", "maxfiy kalit", "kirish kaliti", "autentifikatsiya", "password", "authentication", "пароль"),
    ("imtiyoz", "yengillik", "soliqdan ozod", "tax exemption", "privilege", "benefit", "льгота"),
    ("soliq", "tax", "taxation", "налог"),
    ("shartnoma", "bitim", "kelishuv", "contract", "agreement", "договор"),
    ("bekor qilish", "tugatish", "rad etish", "terminate", "cancel", "расторжение"),
    ("ariza", "murojaat", "shikoyat", "application", "complaint", "request", "заявление", "жалоба"),
    ("jarima", "penya", "neustoyka", "fine", "penalty", "штраф"),
    ("zaxira nusxa", "backup", "tiklash", "restore", "резервная копия"),
    ("komandirovka", "xizmat safari", "business trip", "командировка"),
    ("masofaviy ish", "uydan ishlash", "remote work", "удаленная работа"),
    ("elektron imzo", "raqamli imzo", "eri", "digital signature", "электронная подпись"),
    ("ishdan bo'shatish", "mehnat shartnomasini bekor qilish", "dismissal", "termination", "увольнение"),
    ("hujjat", "qog'oz", "ma'lumotnoma", "document", "certificate", "документ"),
    ("qarz", "qarzdorlik", "kredit", "debt", "loan", "credit", "долг", "кредит"),
    ("xodim", "ishchi", "mutaxassis", "employee", "staff", "worker", "сотрудник"),
    ("soqol", "beard", "борода"),
    ("kiyinish", "tashqi ko'rinish", "dress code", "appearance", "одежда", "дресс-код"),
    ("maxfiylik", "maxfiy", "confidentiality", "privacy", "secret", "конфиденциальность"),
    ("manfaatlar to'qnashuvi", "conflict of interest", "конфликт интересов"),
    ("odob", "axloq", "etika", "ethics", "conduct", "этика"),
    ("statistika", "statistics", "statistical", "статистика"),
)

# Backward-compatible alias
UZBEK_SYNONYM_GROUPS = MULTILINGUAL_CONCEPT_GROUPS


def build_uzbek_synonym_rewrite(query: str) -> str | None:
    """Create a concept-enriched query variant if cross-lingual or Uzbek synonyms match.

    - For Uzbek queries: expands to alternative Uzbek register synonyms (e.g.
      'ish haqi' -> 'maosh oylik to\'lov') without injecting noisy foreign tokens
      into inflected Uzbek words.
    - For English/Russian queries: bridges to the primary Uzbek concept terms
      (e.g. 'salary' -> 'ish haqi maosh', 'beard' -> 'soqol') to anchor retrieval.
    Returns None when no concept cluster applies, preserving the pure query vector.
    """
    lower = normalize_uzbek_text(query).lower()
    rewritten = lower
    changed = False

    for group in MULTILINGUAL_CONCEPT_GROUPS:
        for idx, term in enumerate(group):
            pattern = re.compile(
                r"(?<![A-Za-zА-Яа-яЎўҚқҒғҲҳЁё'])"
                + re.escape(term)
                + r"[a-zа-яўқғҳё']*"
            )
            if pattern.search(rewritten):
                # First items in each group are Uzbek; later items are EN/RU.
                # If the user already wrote the first Uzbek term and the only other
                # entries are foreign translations (e.g. ("soqol", "beard", "борода")),
                # keep the pure Uzbek query untouched.
                if idx == 0 and len(group) <= 3:
                    break
                alternatives = [alt for alt in group[:3] if alt != term]
                if not alternatives:
                    break
                rewritten = pattern.sub(" ".join(alternatives), rewritten, count=1)
                changed = True
                break

    return rewritten if changed else None


@dataclass(frozen=True)
class TextChunk:
    """A single page-attributed (or cross-page bridge) chunk ready for embedding."""

    page_number: int
    chunk_index: int
    content: str
    normalized_content: str
    page_end: int | None = None

    @property
    def effective_page_end(self) -> int:
        return (
            self.page_end
            if self.page_end and self.page_end >= self.page_number
            else self.page_number
        )


def normalize_uzbek_text(text: str) -> str:
    """Normalize Unicode forms, Uzbek apostrophes, and PDF extraction artifacts.

    Preserves readable capitalization and punctuation for display & semantic
    embedding while fixing common Uzbek PDF encoding inconsistencies.
    """
    if not text:
        return ""

    # Normalize Unicode compatibility characters (ligatures, non-breaking spaces)
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.replace(_SOFT_HYPHEN, "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    # Standardize Uzbek apostrophe variants to ASCII single quote "'"
    cleaned = _APOSTROPHE_VARIANTS.sub("'", cleaned)

    # Rejoin words split across PDF line breaks with a trailing hyphen
    cleaned = _LINE_WRAP_HYPHEN.sub(r"\1\2", cleaned)

    # Clean whitespace per line while preserving paragraph boundaries
    lines = [_MULTI_SPACE.sub(" ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE.sub("\n\n", cleaned)
    return cleaned.strip()


def normalize_for_lexical(text: str) -> str:
    """Produce lowercase, punctuation-light text for lexical / hybrid matching."""
    base = normalize_uzbek_text(text).lower()
    # Keep letters (Latin + Cyrillic Uzbek), digits, apostrophe, and spaces
    base = re.sub(r"[^0-9a-zа-яўқғҳё'\s]", " ", base)
    return _MULTI_SPACE.sub(" ", base).strip()


def _header_footer_signature(line: str) -> str:
    """Replace digits with '#' so running headers/footers with page numbers match."""
    return re.sub(r"\d+", "#", line.strip().lower())


def strip_repeated_headers_footers(pages: list[str]) -> list[str]:
    """Remove boilerplate headers, footers, and standalone page numbers.

    If a book has >= 4 pages and a top/bottom line pattern repeats on at least
    40% of pages, strip it so running titles do not dilute chunk embeddings.
    """
    if len(pages) < 4:
        return [_strip_standalone_page_numbers(p) for p in pages]

    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()
    split_pages: list[list[str]] = []

    for page_text in pages:
        lines = [line.strip() for line in page_text.split("\n") if line.strip()]
        split_pages.append(lines)
        if lines:
            top_counts[_header_footer_signature(lines[0])] += 1
            if len(lines) > 1:
                bottom_counts[_header_footer_signature(lines[-1])] += 1

    threshold = max(3, int(len(pages) * 0.4))
    repeated_tops = {
        sig for sig, cnt in top_counts.items() if cnt >= threshold and len(sig) <= 120
    }
    repeated_bottoms = {
        sig for sig, cnt in bottom_counts.items() if cnt >= threshold and len(sig) <= 120
    }

    cleaned_pages: list[str] = []
    for raw_page in pages:
        lines = raw_page.split("\n")
        # Strip matching first non-empty line
        for idx, line in enumerate(lines):
            if line.strip():
                if (
                    _header_footer_signature(line) in repeated_tops
                    or _DIGITS_ONLY.match(line)
                ):
                    lines[idx] = ""
                break
        # Strip matching last non-empty line
        for idx in range(len(lines) - 1, -1, -1):
            if lines[idx].strip():
                if (
                    _header_footer_signature(lines[idx]) in repeated_bottoms
                    or _DIGITS_ONLY.match(lines[idx])
                ):
                    lines[idx] = ""
                break

        rebuilt = _MULTI_NEWLINE.sub("\n\n", "\n".join(lines)).strip()
        cleaned_pages.append(rebuilt)

    return cleaned_pages


def _strip_standalone_page_numbers(page_text: str) -> str:
    lines = page_text.split("\n")
    filtered = [line for line in lines if not _DIGITS_ONLY.match(line)]
    return _MULTI_NEWLINE.sub("\n\n", "\n".join(filtered)).strip()


def _split_into_segments(page_text: str) -> list[str]:
    """Split page text into coherent paragraphs / sentences."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", page_text) if p.strip()]
    segments: list[str] = []

    for para in paragraphs:
        # Collapse internal single newlines inside a paragraph into spaces
        collapsed = _MULTI_SPACE.sub(" ", para.replace("\n", " ")).strip()
        if not collapsed:
            continue
        words = collapsed.split()
        if len(words) <= 90:
            segments.append(collapsed)
        else:
            # Break long paragraphs along sentence boundaries
            sentences = [s.strip() for s in _SENTENCE_SPLIT.split(collapsed) if s.strip()]
            segments.extend(sentences if sentences else [collapsed])

    return segments


def chunk_page_text(
    page_number: int,
    page_text: str,
    target_words: int = 135,
    overlap_words: int = 30,
    min_words: int = 15,
) -> list[TextChunk]:
    """Split a single page's text into overlapping, semantically coherent chunks.

    Each chunk stays well within multilingual-e5's 512-token context window
    (~135 Uzbek words ≈ 220-320 SentencePiece tokens) while retaining enough
    context to preserve meaning and attribution to an exact page number.
    """
    cleaned = normalize_uzbek_text(page_text)
    if not cleaned:
        return []

    segments = _split_into_segments(cleaned)
    if not segments:
        return []

    raw_chunks: list[str] = []
    current_segments: list[str] = []
    current_word_count = 0

    for seg in segments:
        seg_words = seg.split()
        seg_len = len(seg_words)

        # If a single segment exceeds target_words, split it cleanly by word window
        if seg_len > target_words * 1.35:
            if current_segments:
                raw_chunks.append(" ".join(current_segments))
                current_segments = []
                current_word_count = 0

            step = max(1, target_words - overlap_words)
            for start in range(0, seg_len, step):
                window = seg_words[start : start + target_words]
                if window:
                    raw_chunks.append(" ".join(window))
                if start + target_words >= seg_len:
                    break
            continue

        if current_word_count + seg_len > target_words and current_segments:
            raw_chunks.append(" ".join(current_segments))

            # Carry over trailing words for sliding overlap
            overlap_buffer: list[str] = []
            overlap_count = 0
            for prev_seg in reversed(current_segments):
                prev_len = len(prev_seg.split())
                if overlap_count + prev_len <= overlap_words or not overlap_buffer:
                    overlap_buffer.insert(0, prev_seg)
                    overlap_count += prev_len
                if overlap_count >= overlap_words:
                    break

            # Keep overlap strictly bounded if the previous segment itself was long
            if overlap_count > overlap_words * 1.5:
                tail_words = " ".join(overlap_buffer).split()[-overlap_words:]
                overlap_buffer = [" ".join(tail_words)]
                overlap_count = len(tail_words)

            current_segments = overlap_buffer + [seg]
            current_word_count = overlap_count + seg_len
        else:
            current_segments.append(seg)
            current_word_count += seg_len

    if current_segments:
        final_chunk = " ".join(current_segments)
        # Merge a tiny trailing remainder into the previous chunk when possible
        if (
            raw_chunks
            and len(final_chunk.split()) < min_words
            and len(raw_chunks[-1].split()) + len(final_chunk.split()) <= target_words * 1.5
        ):
            raw_chunks[-1] = f"{raw_chunks[-1]} {final_chunk}"
        else:
            raw_chunks.append(final_chunk)

    # Deduplicate and skip degenerate noise chunks (e.g., standalone "1." or "6.")
    results: list[TextChunk] = []
    seen: set[str] = set()
    for content in raw_chunks:
        content = content.strip()
        if not content or content in seen:
            continue
        alpha_chars = sum(1 for ch in content if ch.isalpha())
        if len(content.split()) < 4 or alpha_chars < 15:
            continue
        seen.add(content)
        results.append(
            TextChunk(
                page_number=page_number,
                chunk_index=len(results),
                content=content,
                normalized_content=normalize_for_lexical(content),
                page_end=page_number,
            )
        )

    return results


def build_cross_page_bridge_chunk(
    prev_page_number: int,
    prev_page_text: str,
    next_page_number: int,
    next_page_text: str,
    *,
    bridge_words: int = 35,
    chunk_index: int = 9999,
) -> TextChunk | None:
    """Create a cross-page bridge chunk connecting the end of page N and start of page N+1.

    Prevents ideas, articles, or sentences split across a PDF page break from
    losing context during vector search, while clearly reporting 'N–(N+1)-sahifa'.
    """
    prev_clean = normalize_uzbek_text(prev_page_text)
    next_clean = normalize_uzbek_text(next_page_text)
    if not prev_clean or not next_clean:
        return None

    prev_words = _MULTI_SPACE.sub(" ", prev_clean.replace("\n", " ")).strip().split()
    next_words = _MULTI_SPACE.sub(" ", next_clean.replace("\n", " ")).strip().split()
    if len(prev_words) < 10 or len(next_words) < 10:
        return None

    tail = prev_words[-bridge_words:]
    head = next_words[:bridge_words]
    combined = " ".join(tail + head).strip()

    alpha_chars = sum(1 for ch in combined if ch.isalpha())
    if len(combined.split()) < 12 or alpha_chars < 40:
        return None

    return TextChunk(
        page_number=prev_page_number,
        page_end=next_page_number,
        chunk_index=chunk_index,
        content=combined,
        normalized_content=normalize_for_lexical(combined),
    )
