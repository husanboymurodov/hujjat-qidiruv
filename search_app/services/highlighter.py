"""Uzbek-aware semantic & lexical highlighting for search result passages.

Highlights:
1. Direct query stems (with Uzbek agglutinative suffix & q->g'/k->g alternation support).
2. Semantically related Uzbek synonym stems (from the shared synonym clusters).
3. Cross-script Latin <-> Cyrillic Uzbek equivalents so a Latin query highlights
   matching Cyrillic words (and vice versa).
4. Semantic best-sentence fallback: if a passage has very few word-level matches
   (pure paraphrase), highlights the single sentence with highest cosine similarity
   to the query vector.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from django.utils.html import escape

from search_app.services.text_processing import (
    UZBEK_SYNONYM_GROUPS,
    normalize_uzbek_text,
)

# High-frequency Uzbek function/question words that should not be highlighted alone
_UZBEK_STOPWORDS: frozenset[str] = frozenset(
    {
        "va",
        "ham",
        "hamda",
        "yoki",
        "bilan",
        "uchun",
        "bo'yicha",
        "haqida",
        "qanday",
        "qaysi",
        "qachon",
        "qayerda",
        "nima",
        "nimaga",
        "kim",
        "kimga",
        "kimlar",
        "necha",
        "nechta",
        "kerak",
        "lozim",
        "mumkin",
        "shart",
        "emas",
        "bor",
        "yo'q",
        "har",
        "bir",
        "bu",
        "shu",
        "o'sha",
        "esa",
        "agar",
        "chunki",
        "lekin",
        "biroq",
        "ammo",
        "qilish",
        "qilinadi",
        "etiladi",
        "beriladi",
        "olinadi",
        "bo'ladi",
        "bo'lsa",
        "tartibi",
        "qoidalari",
        "asosan",
        "orqali",
        "ichida",
        "keyin",
        "oldin",
        "avval",
        "barcha",
        "turli",
        "ko'ra",
        "sifatida",
        "turlari",
        "ва",
        "ҳам",
        "ҳамда",
        "ёки",
        "билан",
        "учун",
        "бўйича",
        "қандай",
        "қайси",
        "нима",
        "кимга",
        "неча",
        "керак",
        "мумкин",
        "шарт",
        "тартиби",
        # English stopwords
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "what",
        "when",
        "where",
        "which",
        "how",
        "who",
        "why",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "can",
        "could",
        "should",
        "would",
        "about",
        "into",
        "does",
        "not",
        "you",
        "your",
        "our",
        "their",
        "rules",
        "policy",
        # Russian stopwords
        "как",
        "что",
        "где",
        "когда",
        "кто",
        "для",
        "или",
        "при",
        "про",
        "без",
        "под",
        "над",
        "это",
        "все",
        "если",
        "есть",
        "быть",
        "можно",
        "нельзя",
        "нужно",
        "порядок",
        "правила",
    }
)

# Token finder supporting Uzbek Latin (including apostrophe inside o'/g'/ta'til) & Cyrillic
_WORD_RE = re.compile(r"[0-9A-Za-zА-Яа-яЎўҚқҒғҲҳЁё]+(?:'[A-Za-zА-Яа-яЎўҚқҒғҲҳЁё]+)*")
_SENTENCE_SPAN_RE = re.compile(r"[^.!?]+(?:[.!?]+|$)")

# Deterministic Uzbek Latin <-> Cyrillic transliteration helpers for cross-script highlighting
_LAT_DIGRAPHS: tuple[tuple[str, str], ...] = (
    ("o'", "ў"),
    ("g'", "ғ"),
    ("sh", "ш"),
    ("ch", "ч"),
    ("ya", "я"),
    ("yo", "ё"),
    ("yu", "ю"),
    ("ye", "е"),
    ("ts", "ц"),
)
_LAT_TO_CYR = str.maketrans(
    {
        "a": "а",
        "b": "б",
        "d": "д",
        "e": "е",
        "f": "ф",
        "g": "г",
        "h": "ҳ",
        "i": "и",
        "j": "ж",
        "k": "к",
        "l": "л",
        "m": "м",
        "n": "н",
        "o": "о",
        "p": "п",
        "q": "қ",
        "r": "р",
        "s": "с",
        "t": "т",
        "u": "у",
        "v": "в",
        "x": "х",
        "y": "й",
        "z": "з",
        "'": "ъ",
    }
)
_CYR_TO_LAT: dict[str, str] = {
    "а": "a",
    "б": "b",
    "в": "v",
    "г": "g",
    "д": "d",
    "е": "e",
    "ё": "yo",
    "ж": "j",
    "з": "z",
    "и": "i",
    "й": "y",
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "о": "o",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "у": "u",
    "ф": "f",
    "х": "x",
    "ц": "ts",
    "ч": "ch",
    "ш": "sh",
    "ъ": "'",
    "э": "e",
    "ю": "yu",
    "я": "ya",
    "ў": "o'",
    "қ": "q",
    "ғ": "g'",
    "ҳ": "h",
}

# Common Uzbek noun/verb suffixes stripped conservatively to obtain searchable roots
_UZBEK_SUFFIXES: tuple[str, ...] = (
    "larining",
    "laridan",
    "lariga",
    "larini",
    "larda",
    "larga",
    "larni",
    "larning",
    "lari",
    "lar",
    "lanadi",
    "lanish",
    "lash",
    "ning",
    "dagi",
    "dan",
    "ga",
    "ka",
    "qa",
    "da",
    "ni",
    "si",
    "gi",
    "li",
    "lik",
    "ligi",
    "ishi",
    "ish",
    "ларининг",
    "ларидан",
    "ларига",
    "ларини",
    "ларда",
    "ларга",
    "ларни",
    "лари",
    "лар",
    "нинг",
    "даги",
    "дан",
    "га",
    "да",
    "ни",
    "си",
    "лик",
    "иши",
    "иш",
)


@dataclass(frozen=True)
class HighlightResult:
    """Structured highlight spans + safe HTML for a passage."""

    highlighted_html: str
    matched_terms: list[str]
    spans: list[dict]


def latin_to_cyrillic_uz(text: str) -> str:
    s = normalize_uzbek_text(text).lower()
    s = re.sub(r"\be", "э", s)
    for lat, cyr in _LAT_DIGRAPHS:
        s = s.replace(lat, cyr)
    return s.translate(_LAT_TO_CYR)


def cyrillic_to_latin_uz(text: str) -> str:
    s = normalize_uzbek_text(text).lower()
    return "".join(_CYR_TO_LAT.get(ch, ch) for ch in s)


def _uzbek_root_variants(word: str) -> set[str]:
    """Generate conservative root prefixes including Uzbek q->g' and k->g alternations."""
    w = word.lower().strip("'")
    if len(w) < 3 or w in _UZBEK_STOPWORDS:
        return set()

    roots: set[str] = {w}
    stem = w
    for suffix in _UZBEK_SUFFIXES:
        if stem.endswith(suffix) and len(stem) - len(suffix) >= 3:
            stem = stem[: -len(suffix)]
            roots.add(stem)
            break

    # Apply one more suffix strip for double-affixed Uzbek nouns (e.g. ta'til-lar-i)
    for suffix in _UZBEK_SUFFIXES:
        if stem.endswith(suffix) and len(stem) - len(suffix) >= 3:
            stem2 = stem[: -len(suffix)]
            roots.add(stem2)
            stem = stem2
            break

    # Uzbek consonant lenition before vowel suffixes: soliq -> solig'i, eshik -> eshigi
    extra: set[str] = set()
    for r in roots:
        if len(r) >= 4 and r.endswith("q"):
            extra.add(r[:-1] + "g'")
        elif len(r) >= 4 and r.endswith("g'"):
            extra.add(r[:-2] + "q")
        elif len(r) >= 4 and r.endswith("k"):
            extra.add(r[:-1] + "g")
        elif len(r) >= 4 and r.endswith("қ"):
            extra.add(r[:-1] + "ғ")
        elif len(r) >= 4 and r.endswith("ғ"):
            extra.add(r[:-1] + "қ")
    roots |= extra

    # Add cross-script variants (Latin <-> Cyrillic)
    cross: set[str] = set()
    for r in roots:
        if re.search(r"[a-z]", r):
            cross.add(latin_to_cyrillic_uz(r))
        if re.search(r"[а-яўқғҳё]", r):
            cross.add(cyrillic_to_latin_uz(r))
    roots |= cross

    return {r for r in roots if len(r) >= 3}


def extract_related_roots(query: str) -> tuple[set[str], set[str]]:
    """Return (direct_roots, synonym_roots) derived from the user's query."""
    norm_q = normalize_uzbek_text(query).lower()
    direct_roots: set[str] = set()
    synonym_roots: set[str] = set()

    for match in _WORD_RE.finditer(norm_q):
        tok = match.group(0)
        direct_roots |= _uzbek_root_variants(tok)

    # Expand with multilingual concept cluster words (safely preserving script)
    def _safe_concept_roots(word: str) -> set[str]:
        w = word.lower().strip("'")
        if len(w) < 3 or w in _UZBEK_STOPWORDS:
            return set()
        if re.search(r"[а-яё]", w) and not re.search(r"[ўқғҳ]", w):
            out = {w}
            for suf in ("ость", "ение", "ание", "ать", "ять", "ый", "ий", "ая", "ое", "ые", "ов", "ев", "а", "я", "ы", "и", "у", "ю", "е", "о"):
                if w.endswith(suf) and len(w) - len(suf) >= 4:
                    out.add(w[: -len(suf)])
                    break
            return out
        return _uzbek_root_variants(w)

    for group in UZBEK_SYNONYM_GROUPS:
        if any(term in norm_q for term in group):
            for term in group:
                for match in _WORD_RE.finditer(term):
                    tok = match.group(0)
                    synonym_roots |= _safe_concept_roots(tok)

    # Also match individual stemmed terms against synonym clusters (e.g., "soliq imtiyozlari" -> "imtiyoz")
    query_words = [m.group(0) for m in _WORD_RE.finditer(norm_q)]
    for group in UZBEK_SYNONYM_GROUPS:
        group_single_words = [t for t in group if " " not in t and len(t) >= 4]
        if any(
            qw.startswith(gw) or gw.startswith(qw[:5])
            for qw in query_words
            if len(qw) >= 4 and qw not in _UZBEK_STOPWORDS
            for gw in group_single_words
        ):
            for term in group:
                for match in _WORD_RE.finditer(term):
                    synonym_roots |= _safe_concept_roots(match.group(0))

    synonym_roots -= direct_roots
    return direct_roots, synonym_roots


def _word_matches_roots(word_lower: str, roots: set[str]) -> bool:
    if len(word_lower) < 3 or word_lower in _UZBEK_STOPWORDS:
        return False
    for r in roots:
        if word_lower == r:
            return True
        if len(r) >= 4 and word_lower.startswith(r):
            return True
        # Handle short 3-letter exact roots with common Uzbek suffixes (e.g. kun -> kunlari, haq -> haqi)
        if len(r) == 3 and word_lower.startswith(r) and len(word_lower) <= 8:
            tail = word_lower[3:]
            if tail in {
                "i",
                "ni",
                "ga",
                "da",
                "dan",
                "lar",
                "lari",
                "larni",
                "larga",
                "larda",
                "idan",
                "iga",
                "и",
                "ни",
                "га",
                "да",
                "дан",
                "лар",
                "лари",
            }:
                return True
    return False


def _pick_best_semantic_sentence_span(
    text: str,
    query_vector: np.ndarray,
    embedder,
) -> tuple[int, int] | None:
    """Find the (start, end) span of the single most semantically relevant sentence."""
    sentence_spans: list[tuple[int, int, str]] = []
    for match in _SENTENCE_SPAN_RE.finditer(text):
        seg = match.group(0).strip()
        if len(seg.split()) >= 5:
            start = text.find(seg, match.start(), match.end())
            if start != -1:
                sentence_spans.append((start, start + len(seg), seg))

    if len(sentence_spans) < 2:
        return None

    vectors = np.asarray(
        embedder.encode_passages([s[2] for s in sentence_spans]),
        dtype=np.float32,
    )
    scores = vectors @ query_vector
    best_idx = int(np.argmax(scores))
    return sentence_spans[best_idx][0], sentence_spans[best_idx][1]


def render_highlighted_html(text: str, spans: list[dict]) -> str:
    """Safely escape text and wrap non-overlapping highlight spans in <mark>."""
    if not spans:
        return escape(text)

    ordered = sorted(spans, key=lambda s: (s["start"], -s["end"]))
    merged: list[dict] = []
    for span in ordered:
        if not merged or span["start"] >= merged[-1]["end"]:
            merged.append(span)

    parts: list[str] = []
    cursor = 0
    for span in merged:
        start, end, kind = span["start"], span["end"], span["kind"]
        if start > cursor:
            parts.append(escape(text[cursor:start]))
        css_class = {
            "direct": "hl-direct",
            "related": "hl-related",
            "sentence": "hl-sentence",
        }.get(kind, "hl-related")
        parts.append(f'<mark class="{css_class}">{escape(text[start:end])}</mark>')
        cursor = end

    if cursor < len(text):
        parts.append(escape(text[cursor:]))

    return "".join(parts)


def highlight_passage(
    text: str,
    *,
    direct_roots: set[str],
    synonym_roots: set[str],
    query_vector: np.ndarray | None = None,
    embedder=None,
) -> HighlightResult:
    """Compute related-word highlights (plus semantic sentence fallback) for a snippet."""
    spans: list[dict] = []
    matched_terms: list[str] = []
    seen_terms: set[str] = set()

    for match in _WORD_RE.finditer(text):
        raw_word = match.group(0)
        norm_word = normalize_uzbek_text(raw_word).lower()

        kind: str | None = None
        if _word_matches_roots(norm_word, direct_roots):
            kind = "direct"
        elif _word_matches_roots(norm_word, synonym_roots):
            kind = "related"

        if kind is not None:
            spans.append({"start": match.start(), "end": match.end(), "kind": kind})
            if norm_word not in seen_terms:
                seen_terms.add(norm_word)
                matched_terms.append(raw_word)

    # Pure semantic fallback: ONLY when zero direct/synonym words matched
    # (never overwrite an exact matched keyword like "soqolni"!).
    if len(spans) == 0 and query_vector is not None and embedder is not None:
        sent_span = _pick_best_semantic_sentence_span(text, query_vector, embedder)
        if sent_span is not None:
            spans = [{"start": sent_span[0], "end": sent_span[1], "kind": "sentence"}]

    return HighlightResult(
        highlighted_html=render_highlighted_html(text, spans),
        matched_terms=matched_terms[:12],
        spans=spans,
    )
