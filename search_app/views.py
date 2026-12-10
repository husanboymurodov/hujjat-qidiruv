"""Web views and JSON API endpoints for HujjatQidiruv."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from urllib.parse import quote

from django.conf import settings
from django.db.models import Q, QuerySet, Sum
from django.http import FileResponse, Http404, HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from search_app.models import Document, DocumentPage
from search_app.services.embeddings import EmbeddingService
from search_app.services.highlighter import extract_related_roots, highlight_passage
from search_app.services.indexer import dispatch_document_indexing
from search_app.services.search import search_documents


def _ensure_session_key(request: HttpRequest) -> str:
    """Guarantee every browser visitor has a unique isolated Django session key."""
    if not request.session.session_key:
        request.session.create()
    return request.session.session_key or ""


def _hidden_sample_ids(request: HttpRequest) -> set[int]:
    raw = request.session.get("hidden_sample_ids", [])
    return {int(x) for x in raw if str(x).isdigit()}


def _visible_documents_qs(request: HttpRequest) -> QuerySet[Document]:
    """Return only this session's private documents plus non-hidden demo samples."""
    session_key = _ensure_session_key(request)
    hidden = _hidden_sample_ids(request)
    return Document.objects.filter(
        Q(session_key=session_key, is_sample=False)
        | (Q(is_sample=True) & ~Q(pk__in=hidden))
    )


def _corpus_stats(docs_qs: QuerySet[Document] | None = None) -> dict:
    docs = docs_qs if docs_qs is not None else Document.objects.all()
    ready_docs = docs.filter(status=Document.Status.READY)
    agg = ready_docs.aggregate(
        total_pages=Sum("page_count"),
        total_chunks=Sum("chunk_count"),
    )
    return {
        "total_documents": docs.count(),
        "ready_documents": ready_docs.count(),
        "processing_documents": docs.filter(
            status__in=[Document.Status.PENDING, Document.Status.PROCESSING]
        ).count(),
        "total_pages": agg["total_pages"] or 0,
        "total_chunks": agg["total_chunks"] or 0,
    }


def _parse_doc_filter(raw_value: str | None) -> int | None:
    if not raw_value:
        return None
    try:
        parsed = int(raw_value)
        return parsed if parsed > 0 else None
    except (TypeError, ValueError):
        return None


def _parse_bool_flag(raw_value: str | None) -> bool:
    return (raw_value or "").strip().lower() in {"1", "true", "yes", "on"}


@require_GET
def index_view(request: HttpRequest) -> HttpResponse:
    """Main Uzbek interface with centered search and per-session document manager."""
    session_key = _ensure_session_key(request)
    hidden_samples = _hidden_sample_ids(request)
    visible_qs = _visible_documents_qs(request)

    query = request.GET.get("q", "").strip()
    mode = request.GET.get("mode", "hybrid")
    rerank = _parse_bool_flag(request.GET.get("rerank"))
    doc_filter = _parse_doc_filter(request.GET.get("doc"))

    documents = list(visible_qs)
    stats = _corpus_stats(visible_qs)
    search_response = None

    if query:
        search_response = search_documents(
            query,
            document_id=doc_filter,
            mode=mode,
            rerank=rerank,
            session_key=session_key,
            hidden_sample_ids=hidden_samples,
        )

    context = {
        "documents": documents,
        "stats": stats,
        "query": query,
        "mode": "semantic" if mode == "semantic" else "hybrid",
        "rerank": rerank,
        "reranker_available": getattr(settings, "RERANKER_ENABLED", True),
        "selected_doc_id": doc_filter,
        "search_response": search_response,
        "max_pdf_size_mb": settings.MAX_PDF_SIZE_MB,
        "model_name": settings.EMBEDDING_MODEL_NAME,
        "embedding_backend": EmbeddingService.get_instance().active_backend
        if EmbeddingService.get_instance().is_loaded
        else getattr(settings, "EMBEDDING_BACKEND", "onnx"),
        "db_backend_label": (
            "PostgreSQL + pgvector"
            if settings.DB_BACKEND == "postgres"
            else "SQLite + NumPy"
        ),
    }
    return render(request, "search_app/index.html", context)


@require_GET
def health_api(request: HttpRequest) -> JsonResponse:
    """Health endpoint for Docker / Linux monitoring."""
    stats = _corpus_stats()
    embedder = EmbeddingService.get_instance()
    return JsonResponse(
        {
            "status": "ok",
            "model_name": settings.EMBEDDING_MODEL_NAME,
            "model_loaded": embedder.is_loaded,
            "embedding_backend": embedder.active_backend
            if embedder.is_loaded
            else getattr(settings, "EMBEDDING_BACKEND", "onnx"),
            "ocr_enabled": getattr(settings, "OCR_ENABLED", True),
            "reranker_enabled": getattr(settings, "RERANKER_ENABLED", True),
            "use_celery": getattr(settings, "USE_CELERY", False),
            "stats": stats,
        }
    )


@require_GET
def documents_list_api(request: HttpRequest) -> JsonResponse:
    """Return this session's documents with live readiness and progress info."""
    visible_qs = _visible_documents_qs(request)
    docs = [doc.to_dict() for doc in visible_qs]
    return JsonResponse(
        {
            "documents": docs,
            "stats": _corpus_stats(visible_qs),
        }
    )


@require_POST
def document_upload_api(request: HttpRequest) -> JsonResponse:
    """Upload one or more PDF files into the current private session."""
    session_key = _ensure_session_key(request)
    visible_qs = _visible_documents_qs(request)
    uploaded_files = request.FILES.getlist("files") or request.FILES.getlist("file")
    if not uploaded_files:
        return JsonResponse(
            {"error": "Iltimos, kamida bitta PDF fayl tanlang."},
            status=400,
        )

    max_bytes = settings.MAX_PDF_SIZE_MB * 1024 * 1024
    created_docs: list[dict] = []
    errors: list[str] = []

    for uploaded in uploaded_files:
        filename = Path(uploaded.name).name
        if not filename.lower().endswith(".pdf"):
            errors.append(f"'{filename}': faqat PDF formatidagi fayllar qabul qilinadi.")
            continue

        if uploaded.size <= 0:
            errors.append(f"'{filename}': fayl bo'sh.")
            continue

        if uploaded.size > max_bytes:
            errors.append(
                f"'{filename}': fayl hajmi {settings.MAX_PDF_SIZE_MB} MB dan oshmasligi kerak."
            )
            continue

        # Validate PDF magic header and compute SHA-256 content hash
        hasher = hashlib.sha256()
        first_chunk = b""
        for idx, chunk in enumerate(uploaded.chunks()):
            if idx == 0:
                first_chunk = chunk[:16]
            hasher.update(chunk)
        uploaded.seek(0)

        if b"%PDF-" not in first_chunk:
            errors.append(
                f"'{filename}': haqiqiy PDF fayl emas (sarlavha noto'g'ri)."
            )
            continue

        digest = hasher.hexdigest()
        existing = visible_qs.filter(file_hash=digest).first()
        if existing is not None:
            errors.append(
                f"'{filename}': bu hujjat avval yuklangan ('{existing.original_filename}')."
            )
            continue

        title = Path(filename).stem.replace("_", " ").replace("-", " ").strip() or filename
        doc = Document.objects.create(
            title=title[:255],
            original_filename=filename[:255],
            file=uploaded,
            file_size=uploaded.size,
            file_hash=digest,
            session_key=session_key,
            is_sample=False,
            status=Document.Status.PENDING,
        )
        created_docs.append(doc.to_dict())

    if created_docs:
        dispatch_document_indexing([d["id"] for d in created_docs])

    status_code = 201 if created_docs else 400
    return JsonResponse(
        {
            "uploaded": created_docs,
            "errors": errors,
            "stats": _corpus_stats(_visible_documents_qs(request)),
        },
        status=status_code,
    )


@require_http_methods(["DELETE", "POST"])
def document_delete_api(request: HttpRequest, doc_id: int) -> JsonResponse:
    """Delete a private session document, or hide a shared sample for this session only."""
    visible_qs = _visible_documents_qs(request)
    doc = get_object_or_404(visible_qs, pk=doc_id)
    filename = doc.original_filename

    if doc.is_sample:
        # Hide sample document for this visitor's session without affecting others
        hidden = _hidden_sample_ids(request)
        hidden.add(doc.id)
        request.session["hidden_sample_ids"] = sorted(hidden)
        request.session.modified = True
    else:
        file_path = doc.file.path if doc.file else None
        doc.delete()
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass

    return JsonResponse(
        {
            "deleted": True,
            "id": doc_id,
            "filename": filename,
            "stats": _corpus_stats(_visible_documents_qs(request)),
        }
    )


@require_POST
def document_reindex_api(request: HttpRequest, doc_id: int) -> JsonResponse:
    """Re-queue an errored or existing private session document for indexing."""
    session_key = _ensure_session_key(request)
    doc = get_object_or_404(
        Document, pk=doc_id, session_key=session_key, is_sample=False
    )
    doc.status = Document.Status.PENDING
    doc.indexed_pages = 0
    doc.error_message = ""
    doc.save(update_fields=["status", "indexed_pages", "error_message", "updated_at"])
    dispatch_document_indexing([doc.id])
    return JsonResponse(
        {
            "document": doc.to_dict(),
            "stats": _corpus_stats(_visible_documents_qs(request)),
        }
    )


@require_GET
def document_page_detail_api(
    request: HttpRequest, doc_id: int, page_number: int
) -> JsonResponse:
    """Return full extracted text of a specific page for context preview."""
    visible_qs = _visible_documents_qs(request)
    doc = get_object_or_404(visible_qs, pk=doc_id)
    page = get_object_or_404(
        DocumentPage.objects.select_related("document"),
        document=doc,
        page_number=page_number,
    )
    query = request.GET.get("q", "").strip()
    highlighted_html = ""
    if query and page.raw_text:
        direct_roots, synonym_roots = extract_related_roots(query)
        highlighted_html = highlight_passage(
            page.raw_text,
            direct_roots=direct_roots,
            synonym_roots=synonym_roots,
        ).highlighted_html

    return JsonResponse(
        {
            "document_id": page.document_id,
            "filename": page.document.original_filename,
            "title": page.document.title,
            "page_number": page.page_number,
            "page_count": page.document.page_count,
            "word_count": page.word_count,
            "text": page.raw_text,
            "highlighted_text": highlighted_html,
            "pdf_url": f"/documents/{page.document_id}/file/#page={page.page_number}",
        }
    )


@require_GET
def document_file_view(request: HttpRequest, doc_id: int) -> FileResponse:
    """Serve the uploaded PDF inline so browsers can jump straight to #page=N."""
    visible_qs = _visible_documents_qs(request)
    doc = get_object_or_404(visible_qs, pk=doc_id)
    if not doc.file or not os.path.exists(doc.file.path):
        raise Http404("PDF fayl serverda topilmadi.")

    response = FileResponse(
        open(doc.file.path, "rb"),
        content_type="application/pdf",
    )
    encoded_name = quote(doc.original_filename)
    response["Content-Disposition"] = (
        f"inline; filename*=UTF-8''{encoded_name}"
    )
    return response


@require_GET
def search_api(request: HttpRequest) -> JsonResponse:
    """JSON semantic/hybrid search endpoint returning up to 10 closest results."""
    session_key = _ensure_session_key(request)
    hidden_samples = _hidden_sample_ids(request)
    query = request.GET.get("q", "").strip()
    if not query:
        return JsonResponse(
            {"error": "Qidiruv so'rovini kiriting."},
            status=400,
        )

    mode = request.GET.get("mode", "hybrid")
    rerank = _parse_bool_flag(request.GET.get("rerank"))
    doc_filter = _parse_doc_filter(request.GET.get("doc"))

    response = search_documents(
        query,
        document_id=doc_filter,
        mode=mode,
        rerank=rerank,
        session_key=session_key,
        hidden_sample_ids=hidden_samples,
    )

    return JsonResponse(
        {
            "query": response.query,
            "mode": response.mode,
            "reranked": response.reranked,
            "elapsed_ms": response.elapsed_ms,
            "searched_documents": response.searched_documents,
            "searched_chunks": response.searched_chunks,
            "results": [
                {
                    "rank": r.rank,
                    "document_id": r.document_id,
                    "filename": r.filename,
                    "title": r.title,
                    "page_number": r.page_number,
                    "page_end": r.page_end,
                    "page_label": r.page_label,
                    "chunk_id": r.chunk_id,
                    "snippet": r.snippet,
                    "highlighted_snippet": r.highlighted_snippet,
                    "matched_terms": r.matched_terms,
                    "similarity_percent": r.similarity_percent,
                    "raw_cosine": r.raw_cosine,
                    "lexical_score": r.lexical_score,
                    "rerank_score": r.rerank_score,
                    "pdf_url": f"/documents/{r.document_id}/file/#page={r.page_number}",
                }
                for r in response.results
            ],
        }
    )
