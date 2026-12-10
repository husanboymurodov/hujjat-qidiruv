"""Document indexing pipeline and lightweight PostgreSQL-backed worker thread.

Runs inside the web process so the loaded multilingual embedding model is
shared in memory (keeping container RAM low) while PDF indexing remains fully
asynchronous and non-blocking for HTTP requests.
"""
from __future__ import annotations

import logging
import threading
import time

import numpy as np
from django.conf import settings
from django.db import close_old_connections, transaction

from search_app.models import Document, DocumentChunk, DocumentPage
from search_app.services.embeddings import EmbeddingService
from search_app.services.pdf_extractor import extract_pdf_pages
from search_app.services.text_processing import (
    build_cross_page_bridge_chunk,
    chunk_page_text,
)

logger = logging.getLogger(__name__)


def index_document(document_id: int) -> bool:
    """Extract, chunk, embed, and persist a single Document by ID.

    Returns True on success, False if the document was deleted or failed.
    """
    try:
        doc = Document.objects.get(pk=document_id)
    except Document.DoesNotExist:
        return False

    logger.info("Hujjat indekslanmoqda: [%d] %s", doc.id, doc.original_filename)
    Document.objects.filter(pk=doc.id).update(
        status=Document.Status.PROCESSING,
        indexed_pages=0,
        error_message="",
    )

    try:
        extracted = extract_pdf_pages(doc.file.path)
        Document.objects.filter(pk=doc.id).update(
            page_count=extracted.page_count,
            empty_pages_count=extracted.empty_pages_count,
            ocr_pages_count=extracted.ocr_pages_count,
            tables_count=extracted.tables_count,
        )

        embedder = EmbeddingService.get_instance()

        # Clear any partial previous index data before rebuilding
        with transaction.atomic():
            DocumentChunk.objects.filter(document_id=doc.id).delete()
            DocumentPage.objects.filter(document_id=doc.id).delete()

        total_chunks = 0
        # Process in page batches so progress updates smoothly in the UI
        batch_pages: list[tuple[DocumentPage, list]] = []
        prev_page_obj: DocumentPage | None = None
        prev_page_data = None
        bridge_words = getattr(settings, "CROSS_PAGE_BRIDGE_WORDS", 35)

        for page_data in extracted.pages:
            # Verify document hasn't been deleted mid-indexing
            if not Document.objects.filter(pk=doc.id).exists():
                logger.info(
                    "Hujjat [%d] indekslash jarayonida o'chirildi, to'xtatildi.",
                    doc.id,
                )
                return False

            page_obj = DocumentPage.objects.create(
                document_id=doc.id,
                page_number=page_data.page_number,
                raw_text=page_data.text,
                word_count=page_data.word_count,
            )
            page_chunks = chunk_page_text(
                page_number=page_data.page_number,
                page_text=page_data.text,
                target_words=settings.CHUNK_TARGET_WORDS,
                overlap_words=settings.CHUNK_OVERLAP_WORDS,
                min_words=settings.CHUNK_MIN_WORDS,
            )

            # Create cross-page bridge chunk connecting end of previous page & start of this page
            if (
                prev_page_obj is not None
                and prev_page_data is not None
                and bridge_words > 0
            ):
                bridge = build_cross_page_bridge_chunk(
                    prev_page_data.page_number,
                    prev_page_data.text,
                    page_data.page_number,
                    page_data.text,
                    bridge_words=bridge_words,
                )
                if bridge is not None:
                    batch_pages.append((prev_page_obj, [bridge]))

            batch_pages.append((page_obj, page_chunks))
            prev_page_obj = page_obj
            prev_page_data = page_data

            # Flush every 8 pages (or at end of document) for fast batched encoding
            if (
                len(batch_pages) >= 8
                or page_data.page_number == extracted.page_count
            ):
                chunk_pairs = [
                    (p_obj, chunk)
                    for p_obj, chunks in batch_pages
                    for chunk in chunks
                ]
                if chunk_pairs:
                    texts = [c.content for _, c in chunk_pairs]
                    vectors = embedder.encode_passages(texts)

                    use_binary = settings.DB_BACKEND == "sqlite"
                    chunk_models = [
                        DocumentChunk(
                            document_id=doc.id,
                            page=p_obj,
                            page_number=chunk.page_number,
                            page_end=chunk.effective_page_end,
                            chunk_index=chunk.chunk_index,
                            content=chunk.content,
                            normalized_content=chunk.normalized_content,
                            embedding=(
                                np.asarray(vec, dtype=np.float32).tobytes()
                                if use_binary
                                else vec
                            ),
                        )
                        for (p_obj, chunk), vec in zip(chunk_pairs, vectors)
                    ]
                    DocumentChunk.objects.bulk_create(chunk_models, batch_size=200)
                    total_chunks += len(chunk_models)

                Document.objects.filter(pk=doc.id).update(
                    indexed_pages=page_data.page_number,
                    chunk_count=total_chunks,
                )
                batch_pages.clear()

        if total_chunks == 0:
            Document.objects.filter(pk=doc.id).update(
                status=Document.Status.ERROR,
                error_message=(
                    "Hujjatdan o'qiladigan matn ajratib bo'lmadi. "
                    "Ehtimol, PDF skanerlangan rasmlardan iborat (OCR talab etiladi)."
                ),
            )
            logger.warning(
                "Hujjat [%d] %s bo'sh (matn topilmadi).",
                doc.id,
                doc.original_filename,
            )
            return False

        updated = Document.objects.filter(pk=doc.id).update(
            status=Document.Status.READY,
            indexed_pages=extracted.page_count,
            chunk_count=total_chunks,
            error_message="",
        )
        if updated:
            logger.info(
                "Hujjat tayyor: [%d] %s (%d sahifa, %d bo'lak)",
                doc.id,
                doc.original_filename,
                extracted.page_count,
                total_chunks,
            )
        return bool(updated)

    except Exception as exc:  # noqa: BLE001
        logger.exception("Hujjat [%d] indekslashda xatolik: %s", doc.id, exc)
        Document.objects.filter(pk=doc.id).update(
            status=Document.Status.ERROR,
            error_message=str(exc)[:500],
        )
        return False


class BackgroundIndexer:
    """Single background daemon thread that claims pending documents from DB."""

    _instance: "BackgroundIndexer | None" = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @classmethod
    def get_instance(cls) -> "BackgroundIndexer":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run_loop,
            name="pdf-indexer-worker",
            daemon=True,
        )
        self._thread.start()
        logger.info("Fon indekslash ishchisi (background indexer) ishga tushdi.")

    def notify(self) -> None:
        """Wake the worker immediately when a new PDF is uploaded."""
        self._wake_event.set()

    def _recover_stale_jobs(self) -> None:
        """Reset interrupted PROCESSING documents to PENDING after restart."""
        try:
            close_old_connections()
            recovered = Document.objects.filter(
                status=Document.Status.PROCESSING
            ).update(status=Document.Status.PENDING)
            if recovered:
                logger.info(
                    "%d ta uzilib qolgan hujjat qayta navbatga qo'yildi.",
                    recovered,
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Recover skipped (DB may not be migrated yet): %s", exc)

    def _claim_next_pending_id(self) -> int | None:
        close_old_connections()
        try:
            with transaction.atomic():
                qs = Document.objects.filter(status=Document.Status.PENDING).order_by(
                    "created_at"
                )
                if settings.DB_BACKEND == "postgres":
                    qs = qs.select_for_update(skip_locked=True)
                next_doc = qs.first()
                if next_doc is None:
                    return None
                next_doc.status = Document.Status.PROCESSING
                next_doc.save(update_fields=["status", "updated_at"])
                return next_doc.id
        except Exception as exc:  # noqa: BLE001
            logger.debug("Navbatni tekshirishda kutilgan xato: %s", exc)
            return None

    def _run_loop(self) -> None:
        # Short initial delay so Django startup & migrations finish cleanly
        time.sleep(1.0)
        if settings.PRELOAD_MODEL:
            try:
                EmbeddingService.get_instance().load_model()
            except Exception as exc:  # noqa: BLE001
                logger.error("Modelni oldindan yuklashda xatolik: %s", exc)

        self._recover_stale_jobs()

        while not self._stop_event.is_set():
            doc_id = self._claim_next_pending_id()
            if doc_id is not None:
                try:
                    index_document(doc_id)
                finally:
                    close_old_connections()
                continue

            self._wake_event.wait(timeout=2.0)
            self._wake_event.clear()


def dispatch_document_indexing(document_ids: list[int]) -> None:
    """Queue indexing via Celery when CELERY_BROKER_URL is set, else wake local thread."""
    if not document_ids:
        return
    if getattr(settings, "USE_CELERY", False):
        from search_app.tasks import index_document_task

        for doc_id in document_ids:
            index_document_task.delay(doc_id)
    else:
        BackgroundIndexer.get_instance().notify()
