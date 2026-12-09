"""Semantic and hybrid vector search over indexed PDF chunks using pgvector."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from django.conf import settings
from django.db.models import Q

if settings.DB_BACKEND == "postgres":
    from django.contrib.postgres.search import TrigramWordSimilarity
    from pgvector.django import CosineDistance
else:
    TrigramWordSimilarity = None
    CosineDistance = None

from search_app.models import Document, DocumentChunk
from search_app.services.embeddings import (
    EmbeddingService,
    calibrate_similarity_percentage,
)
from search_app.services.highlighter import (
    extract_related_roots,
    highlight_passage,
)
from search_app.services.text_processing import (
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
    chunk_id: int
    snippet: str
    highlighted_snippet: str
    matched_terms: list[str]
    similarity_percent: float
    raw_cosine: float
    lexical_score: float


@dataclass(frozen=True)
class SearchResponse:
    """Complete search response including timing and metadata."""

    query: str
    mode: str
    results: list[SearchResult]
    elapsed_ms: int
    searched_documents: int
    searched_chunks: int


def _token_overlap_score(query_norm: str, chunk_norm: str) -> float:
    """Compute stem-tolerant prefix overlap between query and chunk words.

    Uzbek is agglutinative (e.g., 'soliq' -> 'soliqlar', 'soliqqa', 'soliqdan').
    Matching shared 4+ char word prefixes catches inflected forms cleanly.
    """
    q_tokens = [tok for tok in query_norm.split() if len(tok) >= 3]
    if not q_tokens:
        return 0.0

    c_tokens = chunk_norm.split()
    if not c_tokens:
        return 0.0

    matched = 0
    for q_tok in q_tokens:
        stem = q_tok[: max(4, len(q_tok) - 2)] if len(q_tok) >= 5 else q_tok
        if any(
            c_tok == q_tok or (len(stem) >= 4 and c_tok.startswith(stem))
            for c_tok in c_tokens
        ):
            matched += 1
    return matched / len(q_tokens)


def search_documents(
    query: str,
    *,
    top_k: int | None = None,
    document_id: int | None = None,
    mode: str = "semantic",
    session_key: str | None = None,
    hidden_sample_ids: set[int] | None = None,
) -> SearchResponse:
    """Find the top-K most semantically similar passages across ready PDFs.

    Modes:
      - "semantic" (default): Pure dense vector cosine similarity via pgvector.
      - "hybrid": 80% calibrated semantic score + 20% Uzbek lexical/trigram
        similarity, helpful when queries include exact article numbers or
        rare acronyms alongside natural language.
    """
    started = time.perf_counter()
    clean_query = normalize_uzbek_text(query)
    limit = top_k or settings.TOP_K_RESULTS
    search_mode = "hybrid" if mode == "hybrid" else "semantic"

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

    # Fetch generous candidate pool so page deduplication and hybrid reranking
    # can pick the best non-redundant top-K results.
    candidate_pool = max(limit * 6, 60)
    scored_candidates: list[tuple[float, float, float, DocumentChunk]] = []

    if settings.DB_BACKEND == "postgres":
        candidates_qs = chunks_qs.select_related("document").annotate(
            cosine_distance=CosineDistance("embedding", query_vector)
        )

        if search_mode == "hybrid" and query_lexical:
            candidates_qs = candidates_qs.annotate(
                trigram_sim=TrigramWordSimilarity(
                    query_lexical, "normalized_content"
                )
            )

        candidates = list(
            candidates_qs.order_by("cosine_distance")[:candidate_pool]
        )

        for chunk in candidates:
            raw_cos = max(-1.0, min(1.0, 1.0 - float(chunk.cosine_distance)))
            sem_pct = calibrate_similarity_percentage(raw_cos)

            if search_mode == "hybrid":
                trigram = float(getattr(chunk, "trigram_sim", 0.0) or 0.0)
                overlap = _token_overlap_score(
                    query_lexical, chunk.normalized_content
                )
                lex_pct = round(max(trigram, overlap) * 100.0, 1)
                final_pct = round(min(100.0, 0.80 * sem_pct + 0.20 * lex_pct), 1)
            else:
                lex_pct = 0.0
                final_pct = sem_pct

            scored_candidates.append((final_pct, raw_cos, lex_pct, chunk))
    else:
        # Exact vectorized NumPy cosine similarity for SQLite serverless mode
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

            for idx in top_indices:
                chunk = all_chunks[int(idx)]
                raw_cos = max(-1.0, min(1.0, float(cosines[int(idx)])))
                sem_pct = calibrate_similarity_percentage(raw_cos)

                if search_mode == "hybrid":
                    overlap = _token_overlap_score(
                        query_lexical, chunk.normalized_content
                    )
                    lex_pct = round(overlap * 100.0, 1)
                    final_pct = round(
                        min(100.0, 0.80 * sem_pct + 0.20 * lex_pct), 1
                    )
                else:
                    lex_pct = 0.0
                    final_pct = sem_pct

                scored_candidates.append((final_pct, raw_cos, lex_pct, chunk))

    # Strict descending sort by final similarity percentage, tie-broken by raw cosine
    scored_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

    # Prefer distinct (document_id, page_number) hits first so overlapping chunks
    # on the same page don't crowd out other relevant pages. If the corpus has
    # fewer than `limit` distinct pages, fill remaining slots with secondary chunks.
    selected: list[tuple[float, float, float, DocumentChunk]] = []
    overflow: list[tuple[float, float, float, DocumentChunk]] = []
    seen_pages: set[tuple[int, int]] = set()

    for item in scored_candidates:
        chunk = item[3]
        page_key = (chunk.document_id, chunk.page_number)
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
        selected.sort(key=lambda item: (item[0], item[1]), reverse=True)

    direct_roots, synonym_roots = extract_related_roots(clean_query)

    results: list[SearchResult] = []
    for idx, (final_pct, raw_cos, lex_pct, chunk) in enumerate(selected, start=1):
        hl = highlight_passage(
            chunk.content,
            direct_roots=direct_roots,
            synonym_roots=synonym_roots,
            query_vector=query_vector_np,
            embedder=embedder,
        )
        results.append(
            SearchResult(
                rank=idx,
                document_id=chunk.document_id,
                filename=chunk.document.original_filename,
                title=chunk.document.title,
                page_number=chunk.page_number,
                chunk_id=chunk.id,
                snippet=chunk.content,
                highlighted_snippet=hl.highlighted_html,
                matched_terms=hl.matched_terms,
                similarity_percent=final_pct,
                raw_cosine=round(raw_cos, 4),
                lexical_score=lex_pct,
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
    )
