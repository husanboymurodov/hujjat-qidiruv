"""Web views and JSON API endpoints for HujjatQidiruv."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from urllib.parse import quote

from django.conf import settings
from django.db.models import Sum
from django.http import FileResponse, Http404, HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from search_app.models import Document, DocumentPage
from search_app.services.embeddings import EmbeddingService
from search_app.services.highlighter import extract_related_roots, highlight_passage
from search_app.services.indexer import BackgroundIndexer
from search_app.services.search import search_documents


def _corpus_stats() -> dict:
    docs = Document.objects.all()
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


@require_GET
def index_view(request: HttpRequest) -> HttpResponse:
    """Main Uzbek interface with centered search and document manager."""
    query = request.GET.get("q", "").strip()
    mode = request.GET.get("mode", "semantic")
    doc_filter = _parse_doc_filter(request.GET.get("doc"))

    documents = list(Document.objects.all())
    stats = _corpus_stats()
    search_response = None

    if query:
        search_response = search_documents(
            query,
            document_id=doc_filter,
            mode=mode,
        )

    context = {
        "documents": documents,
        "stats": stats,
        "query": query,
        "mode": "hybrid" if mode == "hybrid" else "semantic",
        "selected_doc_id": doc_filter,
        "search_response": search_response,
        "max_pdf_size_mb": settings.MAX_PDF_SIZE_MB,
        "model_name": settings.EMBEDDING_MODEL_NAME,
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
    return JsonResponse(
        {
            "status": "ok",
            "model_name": settings.EMBEDDING_MODEL_NAME,
            "model_loaded": EmbeddingService.get_instance().is_loaded,
            "stats": stats,
        }
    )


@require_GET
def documents_list_api(request: HttpRequest) -> JsonResponse:
    """Return all uploaded documents with live readiness and progress info."""
    docs = [doc.to_dict() for doc in Document.objects.all()]
    return JsonResponse(
        {
            "documents": docs,
            "stats": _corpus_stats(),
        }
    )


@require_POST
def document_upload_api(request: HttpRequest) -> JsonResponse:
    """Upload one or more PDF files and queue them for background indexing."""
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
        existing = Document.objects.filter(file_hash=digest).first()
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
            status=Document.Status.PENDING,
        )
        created_docs.append(doc.to_dict())

    if created_docs:
        BackgroundIndexer.get_instance().notify()

    status_code = 201 if created_docs else 400
    return JsonResponse(
        {
            "uploaded": created_docs,
            "errors": errors,
            "stats": _corpus_stats(),
        },
        status=status_code,
    )


@require_http_methods(["DELETE", "POST"])
def document_delete_api(request: HttpRequest, doc_id: int) -> JsonResponse:
    """Delete a document, its database chunks/pages, and its PDF file on disk."""
    doc = get_object_or_404(Document, pk=doc_id)
    file_path = doc.file.path if doc.file else None
    filename = doc.original_filename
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
            "stats": _corpus_stats(),
        }
    )


@require_POST
def document_reindex_api(request: HttpRequest, doc_id: int) -> JsonResponse:
    """Re-queue an errored or existing document for indexing."""
    doc = get_object_or_404(Document, pk=doc_id)
    doc.status = Document.Status.PENDING
    doc.indexed_pages = 0
    doc.error_message = ""
    doc.save(update_fields=["status", "indexed_pages", "error_message", "updated_at"])
    BackgroundIndexer.get_instance().notify()
    return JsonResponse({"document": doc.to_dict(), "stats": _corpus_stats()})


@require_GET
def document_page_detail_api(
    request: HttpRequest, doc_id: int, page_number: int
) -> JsonResponse:
    """Return full extracted text of a specific page for context preview."""
    page = get_object_or_404(
        DocumentPage.objects.select_related("document"),
        document_id=doc_id,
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
    doc = get_object_or_404(Document, pk=doc_id)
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
    query = request.GET.get("q", "").strip()
    if not query:
        return JsonResponse(
            {"error": "Qidiruv so'rovini kiriting."},
            status=400,
        )

    mode = request.GET.get("mode", "semantic")
    doc_filter = _parse_doc_filter(request.GET.get("doc"))

    response = search_documents(
        query,
        document_id=doc_filter,
        mode=mode,
    )

    return JsonResponse(
        {
            "query": response.query,
            "mode": response.mode,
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
                    "chunk_id": r.chunk_id,
                    "snippet": r.snippet,
                    "highlighted_snippet": r.highlighted_snippet,
                    "matched_terms": r.matched_terms,
                    "similarity_percent": r.similarity_percent,
                    "raw_cosine": r.raw_cosine,
                    "lexical_score": r.lexical_score,
                    "pdf_url": f"/documents/{r.document_id}/file/#page={r.page_number}",
                }
                for r in response.results
            ],
        }
    )
