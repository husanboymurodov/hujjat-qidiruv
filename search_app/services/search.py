"""Semantic and hybrid vector search over indexed PDF chunks using pgvector."""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass

import numpy as np
from django.conf import settings
from django.db.models import Q

if settings.DB_BACKEND == "postgres":
    from pgvector.django import CosineDistance
else:
    CosineDistance = None

from search_app.models import Document, DocumentChunk
from search_app.services.embeddings import (
    EmbeddingService,
    calibrate_similarity_percentage,
)
from search_app.services.highlighter import (
    _UZBEK_STOPWORDS,
    _WORD_RE,
    _uzbek_root_variants,
    extract_related_roots,
    highlight_passage,
)
from search_app.services.reranker import RerankerService
from search_app.services.text_processing import (
    MULTILINGUAL_CONCEPT_GROUPS,
    build_uzbek_synonym_rewrite,
    normalize_for_lexical,
    normalize_uzbek_text,
)


@dataclass(frozen=True)
class SearchResult:
    """A single ranked passage returned to the user."""

    rank: int
    document_id: int
    filename: str
    title: str
    page_number: int
    page_end: int
    chunk_id: int
    snippet: str
    highlighted_snippet: str
    matched_terms: list[str]
    similarity_percent: float
    raw_cosine: float
    lexical_score: float
    rerank_score: float | None = None

    @property
    def page_label(self) -> str:
        if self.page_end > self.page_number:
            return f"{self.page_number}–{self.page_end}-sahifa"
        return f"{self.page_number}-sahifa"


@dataclass(frozen=True)
class SearchResponse:
    """Complete search response including timing and metadata."""

    query: str
    mode: str
    results: list[SearchResult]
    elapsed_ms: int
    searched_documents: int
    searched_chunks: int
    reranked: bool = False


def _concept_alt_variants(alt_token: str) -> set[str]:
    """Return safe lexical variants for a cross-lingual concept synonym.

    Avoids applying Uzbek suffix-stripping + Cyrillic-to-Latin transliteration
    to Russian terms (e.g., preventing 'борода' -> 'боро' -> 'boro' matching
    unrelated Uzbek words like 'axborot' or 'iborat').
    """
    w = alt_token.lower().strip("'")
    if len(w) < 3 or w in _UZBEK_STOPWORDS:
        return set()
    if re.search(r"[а-яё]", w) and not re.search(r"[ўқғҳ]", w):
        # Russian Cyrillic term: keep word and conservative 4+ char stem, no Latin translit
        variants = {w}
        for rus_suf in ("ость", "ение", "ание", "ать", "ять", "ый", "ий", "ая", "ое", "ые", "ов", "ев", "ам", "ах", "а", "я", "ы", "и", "у", "ю", "е", "о"):
            if w.endswith(rus_suf) and len(w) - len(rus_suf) >= 4:
                variants.add(w[: -len(rus_suf)])
                break
        return variants
    # Uzbek / English Latin term: keep word + conservative stem (no fake translit for English)
    variants = {w}
    for uz_suf in ("larning", "lardan", "larga", "larni", "lari", "lar", "ning", "dagi", "dan", "ga", "da", "ni", "si", "lik", "ish"):
        if w.endswith(uz_suf) and len(w) - len(uz_suf) >= 4:
            variants.add(w[: -len(uz_suf)])
            break
    return variants


def _extract_query_keyword_groups(
    clean_query: str,
) -> tuple[list[set[str]], list[set[str]]]:
    """Return (direct_groups, expanded_groups) for each content token in query.

    - `direct_groups`: exact/Uzbek-stemmed root variants of the user's own query words
      (always prioritized first in lexical candidate retrieval).
    - `expanded_groups`: direct variants PLUS cross-lingual concept equivalents
      (Uzbek <-> English <-> Russian) for IDF lexical scoring and cross-lingual recall.
    """
    norm_lower = clean_query.lower()
    raw_tokens = [m.group(0).lower() for m in _WORD_RE.finditer(clean_query)]
    content_tokens = [
        tok for tok in raw_tokens if len(tok) >= 3 and tok not in _UZBEK_STOPWORDS
    ]
    if not content_tokens:
        content_tokens = [tok for tok in raw_tokens if len(tok) >= 2]

    direct_groups: list[set[str]] = []
    expanded_groups: list[set[str]] = []
    seen_primary: set[str] = set()
    for tok in content_tokens:
        if tok in seen_primary:
            continue
        seen_primary.add(tok)
        direct_variants = _uzbek_root_variants(tok) or {tok}
        # Conservative prefix for long inflected Uzbek verbs (e.g., o'stirgan -> o'stir)
        if len(tok) >= 6:
            direct_variants.add(tok[: min(6, len(tok) - 2)])

        all_variants = set(direct_variants)
        # Enrich with cross-lingual concept equivalents matching this token or phrase
        for concept_group in MULTILINGUAL_CONCEPT_GROUPS:
            if any(
                term == tok
                or (len(term) >= 4 and tok.startswith(term))
                or (" " in term and term in norm_lower and tok in term.split())
                for term in concept_group
            ):
                for alt in concept_group:
                    for alt_m in _WORD_RE.finditer(alt):
                        alt_tok = alt_m.group(0).lower()
                        all_variants |= _concept_alt_variants(alt_tok)

        direct_groups.append(direct_variants)
        expanded_groups.append(all_variants)
    return direct_groups, expanded_groups


def _chunk_matches_variant_group(chunk_norm: str, variants: set[str]) -> float:
    """Return 1.0 for exact word match, 0.88 for root-prefix match, else 0.0."""
    words = chunk_norm.split()
    best = 0.0
    for word in words:
        for v in variants:
            if word == v:
                return 1.0
            if len(v) >= 4 and word.startswith(v):
                best = max(best, 0.88)
            elif len(v) == 3 and word.startswith(v) and len(word) <= 7:
                best = max(best, 0.85)
    return best


def _compute_idf_lexical_scores(
    candidates: list[DocumentChunk],
    query_lexical: str,
    keyword_groups: list[set[str]],
    total_corpus_chunks: int,
) -> dict[int, float]:
    """Compute IDF-weighted Uzbek lexical relevance in [0.0, 1.0] per candidate."""
    if not candidates or not keyword_groups:
        return {}

    n_groups = len(keyword_groups)
    df = [0] * n_groups
    match_matrix: dict[int, list[float]] = {}

    for chunk in candidates:
        row: list[float] = []
        for idx, variants in enumerate(keyword_groups):
            score = _chunk_matches_variant_group(chunk.normalized_content, variants)
            row.append(score)
            if score > 0:
                df[idx] += 1
        match_matrix[chunk.id] = row

    n_total = max(total_corpus_chunks, len(candidates), 2)
    idfs = [math.log((n_total + 1.0) / (freq + 1.0)) + 0.5 for freq in df]
    total_idf = sum(idfs) or 1.0

    scores: dict[int, float] = {}
    has_phrase = len(query_lexical.split()) >= 2
    for chunk in candidates:
        row = match_matrix[chunk.id]
        weighted = sum(m * w for m, w in zip(row, idfs)) / total_idf
        # Exact substring phrase bonus when a multi-word phrase appears verbatim
        if has_phrase and query_lexical in chunk.normalized_content:
            weighted = max(weighted, 0.98)
        scores[chunk.id] = max(0.0, min(1.0, weighted))

    return scores


def _hybrid_noisy_or_percentage(sem_pct: float, lex_score: float) -> float:
    """Probabilistic Noisy-OR fusion of semantic and lexical relevance.

    P = 1 - (1 - s) * (1 - alpha * l)
    - When lex_score == 0 (pure semantic paraphrase): preserves sem_pct untouched.
    - When lex_score is high (exact/rare Uzbek keyword like 'soqolni'): strongly
      lifts the chunk even if the multilingual bi-encoder gave a modest cosine.
    """
    s = max(0.0, min(1.0, sem_pct / 100.0))
    l = max(0.0, min(1.0, lex_score))
    alpha = 0.72
    combined = 1.0 - (1.0 - s) * (1.0 - alpha * l)
    return round(min(100.0, combined * 100.0), 1)


def _fetch_lexical_candidate_ids(
    chunks_qs,
    direct_groups: list[set[str]],
    expanded_groups: list[set[str]],
    limit: int,
) -> list[int]:
    """Pull lexical candidate chunk IDs, strictly prioritizing direct query roots first."""
    if not direct_groups and not expanded_groups:
        return []

    def _query_groups(groups: list[set[str]], max_rows: int) -> list[int]:
        if max_rows <= 0:
            return []
        q_filter = Q()
        roots_added = 0
        for variants in groups:
            picked = sorted(variants, key=len)[:12]
            for root in picked:
                if len(root) >= 3:
                    q_filter |= Q(normalized_content__icontains=root)
                    roots_added += 1
        if roots_added == 0:
            return []
        return list(chunks_qs.filter(q_filter).values_list("id", flat=True)[:max_rows])

    # Pass 1: Direct user query roots (never crowded out by cross-lingual synonyms)
    ids = _query_groups(direct_groups, limit)
    seen = set(ids)

    # Pass 2: Cross-lingual concept equivalents (e.g. EN "beard" -> UZ "soqol")
    synonym_only_groups = [
        exp - direct for direct, exp in zip(direct_groups, expanded_groups) if exp - direct
    ]
    if synonym_only_groups:
        extra_budget = max(limit - len(ids), limit // 2)
        for cid in _query_groups(synonym_only_groups, extra_budget):
            if cid not in seen:
                seen.add(cid)
                ids.append(cid)

    return ids


def search_documents(
    query: str,
    *,
    top_k: int | None = None,
    document_id: int | None = None,
    mode: str = "hybrid",
    rerank: bool = False,
    session_key: str | None = None,
    hidden_sample_ids: set[int] | None = None,
) -> SearchResponse:
    """Find the top-K closest passages using True Hybrid (default) or Pure Semantic search.

    Modes:
      - "hybrid" (default): Independent Dense Vector + Uzbek Keyword/Stem candidate
        retrieval fused via Probabilistic Noisy-OR (handles both paraphrases and
        exact/rare Uzbek keywords like 'soqolni' or article numbers).
      - "semantic": Pure dense vector cosine similarity via pgvector / NumPy.
    """
    started = time.perf_counter()
    clean_query = normalize_uzbek_text(query)
    limit = top_k or settings.TOP_K_RESULTS
    search_mode = "semantic" if mode == "semantic" else "hybrid"

    ready_docs_qs = Document.objects.filter(status=Document.Status.READY)
    if session_key is not None:
        hidden = hidden_sample_ids or set()
        visibility = Q(session_key=session_key, is_sample=False) | (
            Q(is_sample=True) & ~Q(pk__in=hidden)
        )
        ready_docs_qs = ready_docs_qs.filter(visibility)
    if document_id is not None:
        ready_docs_qs = ready_docs_qs.filter(pk=document_id)

    searched_docs = ready_docs_qs.count()
    chunks_qs = DocumentChunk.objects.filter(document__in=ready_docs_qs)
    searched_chunks = chunks_qs.count()

    if not clean_query or searched_chunks == 0:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return SearchResponse(
            query=clean_query,
            mode=search_mode,
            results=[],
            elapsed_ms=elapsed_ms,
            searched_documents=searched_docs,
            searched_chunks=searched_chunks,
        )

    embedder = EmbeddingService.get_instance()
    orig_vector = np.asarray(embedder.encode_query(clean_query), dtype=np.float32)

    # Blend with a general Uzbek register-synonym rewrite when applicable
    # (55% original query + 45% synonym variant, re-normalized to unit length)
    # so colloquial Uzbek queries match formal legal/business terminology.
    synonym_variant = build_uzbek_synonym_rewrite(clean_query)
    if synonym_variant:
        alt_vector = np.asarray(
            embedder.encode_query(synonym_variant), dtype=np.float32
        )
        blended = 0.55 * orig_vector + 0.45 * alt_vector
        norm = float(np.linalg.norm(blended))
        query_vector = (blended / norm).tolist() if norm > 0 else orig_vector.tolist()
    else:
        query_vector = orig_vector.tolist()

    query_lexical = normalize_for_lexical(clean_query)
    query_vector_np = np.asarray(query_vector, dtype=np.float32)
    direct_keyword_groups, keyword_groups = _extract_query_keyword_groups(clean_query)

    # Fetch generous candidate pools from BOTH dense and lexical channels
    candidate_pool = max(limit * 6, 60)
    candidate_map: dict[int, tuple[DocumentChunk, float]] = {}

    if settings.DB_BACKEND == "postgres":
        # Channel 1: Dense vector search via pgvector HNSW
        dense_candidates = list(
            chunks_qs.select_related("document")
            .annotate(cosine_distance=CosineDistance("embedding", query_vector))
            .order_by("cosine_distance")[:candidate_pool]
        )
        for chunk in dense_candidates:
            raw_cos = max(-1.0, min(1.0, 1.0 - float(chunk.cosine_distance)))
            candidate_map[chunk.id] = (chunk, raw_cos)

        # Channel 2: Independent lexical keyword/stem search across the entire corpus
        if search_mode == "hybrid" and keyword_groups:
            lex_ids = _fetch_lexical_candidate_ids(
                chunks_qs, direct_keyword_groups, keyword_groups, limit=candidate_pool
            )
            missing_ids = [cid for cid in lex_ids if cid not in candidate_map]
            if missing_ids:
                lex_candidates = list(
                    chunks_qs.filter(pk__in=missing_ids)
                    .select_related("document")
                    .annotate(
                        cosine_distance=CosineDistance("embedding", query_vector)
                    )
                )
                for chunk in lex_candidates:
                    raw_cos = max(
                        -1.0, min(1.0, 1.0 - float(chunk.cosine_distance))
                    )
                    candidate_map[chunk.id] = (chunk, raw_cos)
    else:
        # Exact vectorized NumPy cosine similarity across all chunks (SQLite mode)
        all_chunks = list(chunks_qs.select_related("document"))
        if all_chunks:
            matrix = np.vstack(
                [
                    np.frombuffer(bytes(c.embedding), dtype=np.float32)
                    for c in all_chunks
                ]
            )
            cosines = matrix @ query_vector_np
            top_indices = np.argsort(-cosines)[:candidate_pool]
            cos_by_id: dict[int, float] = {}
            chunk_by_id: dict[int, DocumentChunk] = {}

            for i, chunk in enumerate(all_chunks):
                cos_val = max(-1.0, min(1.0, float(cosines[i])))
                cos_by_id[chunk.id] = cos_val
                chunk_by_id[chunk.id] = chunk

            for idx in top_indices:
                chunk = all_chunks[int(idx)]
                candidate_map[chunk.id] = (chunk, cos_by_id[chunk.id])

            if search_mode == "hybrid" and keyword_groups:
                lex_ids = _fetch_lexical_candidate_ids(
                    chunks_qs, direct_keyword_groups, keyword_groups, limit=candidate_pool
                )
                for cid in lex_ids:
                    if cid not in candidate_map and cid in chunk_by_id:
                        candidate_map[cid] = (chunk_by_id[cid], cos_by_id[cid])

    all_candidates = [pair[0] for pair in candidate_map.values()]
    lex_scores = (
        _compute_idf_lexical_scores(
            all_candidates, query_lexical, keyword_groups, searched_chunks
        )
        if search_mode == "hybrid"
        else {}
    )

    scored_candidates: list[tuple[float, float, float, DocumentChunk]] = []
    for chunk, raw_cos in candidate_map.values():
        sem_pct = calibrate_similarity_percentage(raw_cos)
        if search_mode == "hybrid":
            lex_norm = lex_scores.get(chunk.id, 0.0)
            lex_pct = round(lex_norm * 100.0, 1)
            final_pct = _hybrid_noisy_or_percentage(sem_pct, lex_norm)
        else:
            lex_pct = 0.0
            final_pct = sem_pct

        scored_candidates.append((final_pct, raw_cos, lex_pct, chunk))

    # Strict descending sort by stage-1 similarity percentage, tie-broken by lexical then raw cosine
    scored_candidates.sort(key=lambda item: (item[0], item[2], item[1]), reverse=True)

    # Optional Stage-2 Cross-Encoder reranking on top-N candidates
    rerank_scores_by_id: dict[int, float] = {}
    did_rerank = False
    if rerank and getattr(settings, "RERANKER_ENABLED", True) and scored_candidates:
        top_n = min(len(scored_candidates), getattr(settings, "RERANKER_TOP_N", 20))
        top_slice = scored_candidates[:top_n]
        try:
            ce_scores = RerankerService.get_instance().score_pairs(
                clean_query, [item[3].content for item in top_slice]
            )
            reranked_slice: list[tuple[float, float, float, DocumentChunk]] = []
            for (stage1_pct, raw_cos, lex_pct, chunk), ce_pct in zip(top_slice, ce_scores):
                rerank_scores_by_id[chunk.id] = ce_pct
                weight_s1 = 0.60 if lex_pct >= 75.0 else 0.50
                blended_pct = round(
                    min(100.0, weight_s1 * stage1_pct + (1.0 - weight_s1) * ce_pct),
                    1,
                )
                reranked_slice.append((blended_pct, raw_cos, lex_pct, chunk))
            reranked_slice.sort(key=lambda item: (item[0], item[2], item[1]), reverse=True)
            scored_candidates = reranked_slice + scored_candidates[top_n:]
            did_rerank = True
        except Exception:  # noqa: BLE001
            did_rerank = False

    # Prefer distinct (document_id, page_number, page_end) hits first so overlapping
    # chunks on the same page don't crowd out other relevant pages.
    selected: list[tuple[float, float, float, DocumentChunk]] = []
    overflow: list[tuple[float, float, float, DocumentChunk]] = []
    seen_pages: set[tuple[int, int, int]] = set()

    for item in scored_candidates:
        chunk = item[3]
        p_end = chunk.page_end if chunk.page_end >= chunk.page_number else chunk.page_number
        page_key = (chunk.document_id, chunk.page_number, p_end)
        if page_key not in seen_pages:
            seen_pages.add(page_key)
            selected.append(item)
            if len(selected) >= limit:
                break
        else:
            overflow.append(item)

    if len(selected) < limit and overflow:
        for item in overflow:
            selected.append(item)
            if len(selected) >= limit:
                break
        # Keep strict descending order after filling overflow
        selected.sort(key=lambda item: (item[0], item[2], item[1]), reverse=True)

    direct_roots, synonym_roots = extract_related_roots(clean_query)

    results: list[SearchResult] = []
    for idx, (final_pct, raw_cos, lex_pct, chunk) in enumerate(selected, start=1):
        # Run sentence-level semantic fallback only on top-3 results when zero words match
        # to keep total search latency fast (< 400ms on CPU).
        hl = highlight_passage(
            chunk.content,
            direct_roots=direct_roots,
            synonym_roots=synonym_roots,
            query_vector=query_vector_np if idx <= 3 else None,
            embedder=embedder if idx <= 3 else None,
        )
        p_end = chunk.page_end if chunk.page_end >= chunk.page_number else chunk.page_number
        results.append(
            SearchResult(
                rank=idx,
                document_id=chunk.document_id,
                filename=chunk.document.original_filename,
                title=chunk.document.title,
                page_number=chunk.page_number,
                page_end=p_end,
                chunk_id=chunk.id,
                snippet=chunk.content,
                highlighted_snippet=hl.highlighted_html,
                matched_terms=hl.matched_terms,
                similarity_percent=final_pct,
                raw_cosine=round(raw_cos, 4),
                lexical_score=lex_pct,
                rerank_score=rerank_scores_by_id.get(chunk.id),
            )
        )

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return SearchResponse(
        query=clean_query,
        mode=search_mode,
        results=results,
        elapsed_ms=elapsed_ms,
        searched_documents=searched_docs,
        searched_chunks=searched_chunks,
        reranked=did_rerank,
    )
