"""Celery background tasks for distributed PDF indexing."""
from __future__ import annotations

from celery import shared_task

from search_app.services.indexer import index_document


@shared_task(name="search_app.index_document", bind=True, max_retries=2)
def index_document_task(self, document_id: int) -> bool:
    """Index an uploaded PDF document inside a dedicated Celery worker."""
    return index_document(document_id)
