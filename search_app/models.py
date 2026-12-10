"""Database models for documents, extracted pages, and vector chunks."""
from __future__ import annotations

from django.conf import settings
from django.db import models

if settings.DB_BACKEND == "postgres":
    from pgvector.django import HnswIndex, VectorField
else:
    HnswIndex = None
    VectorField = None


class Document(models.Model):
    """An uploaded PDF document indexed for semantic search."""

    class Status(models.TextChoices):
        PENDING = "pending", "Kutilmoqda"
        PROCESSING = "processing", "Qayta ishlanmoqda"
        READY = "ready", "Qidiruvga tayyor"
        ERROR = "error", "Xatolik"

    title = models.CharField(max_length=255)
    original_filename = models.CharField(max_length=255)
    file = models.FileField(upload_to="documents/")
    file_size = models.PositiveBigIntegerField(default=0)
    file_hash = models.CharField(max_length=64, db_index=True, blank=True)
    session_key = models.CharField(max_length=64, db_index=True, blank=True, default="")
    is_sample = models.BooleanField(default=False, db_index=True)

    page_count = models.PositiveIntegerField(default=0)
    indexed_pages = models.PositiveIntegerField(default=0)
    empty_pages_count = models.PositiveIntegerField(default=0)
    ocr_pages_count = models.PositiveIntegerField(default=0)
    tables_count = models.PositiveIntegerField(default=0)
    chunk_count = models.PositiveIntegerField(default=0)

    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
        db_index=True,
    )
    error_message = models.TextField(blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.original_filename} ({self.get_status_display()})"

    @property
    def progress_percent(self) -> int:
        if self.status == self.Status.READY:
            return 100
        if self.status != self.Status.PROCESSING or self.page_count <= 0:
            return 0
        return min(99, int((self.indexed_pages / self.page_count) * 100))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "original_filename": self.original_filename,
            "file_size": self.file_size,
            "page_count": self.page_count,
            "indexed_pages": self.indexed_pages,
            "empty_pages_count": self.empty_pages_count,
            "ocr_pages_count": self.ocr_pages_count,
            "tables_count": self.tables_count,
            "chunk_count": self.chunk_count,
            "status": self.status,
            "status_label": self.get_status_display(),
            "is_ready": self.status == self.Status.READY,
            "progress_percent": self.progress_percent,
            "error_message": self.error_message,
            "is_sample": self.is_sample,
            "created_at": self.created_at.isoformat(),
        }


class DocumentPage(models.Model):
    """Full cleaned text of a single PDF page (for page-context preview)."""

    document = models.ForeignKey(
        Document,
        on_delete=models.CASCADE,
        related_name="pages",
    )
    page_number = models.PositiveIntegerField()
    raw_text = models.TextField(blank=True)
    word_count = models.PositiveIntegerField(default=0)

    class Meta:
        ordering = ["page_number"]
        constraints = [
            models.UniqueConstraint(
                fields=["document", "page_number"],
                name="unique_document_page_number",
            )
        ]

    def __str__(self) -> str:
        return f"{self.document.original_filename} — {self.page_number}-sahifa"


class DocumentChunk(models.Model):
    """Page-attributed passage chunk paired with its dense vector embedding."""

    document = models.ForeignKey(
        Document,
        on_delete=models.CASCADE,
        related_name="chunks",
    )
    page = models.ForeignKey(
        DocumentPage,
        on_delete=models.CASCADE,
        related_name="chunks",
    )
    page_number = models.PositiveIntegerField(db_index=True)
    page_end = models.PositiveIntegerField(default=0)
    chunk_index = models.PositiveIntegerField()
    content = models.TextField()
    normalized_content = models.TextField()
    embedding = (
        VectorField(dimensions=settings.EMBEDDING_DIMENSIONS)
        if settings.DB_BACKEND == "postgres"
        else models.BinaryField()
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["document_id", "page_number", "chunk_index"]
        indexes = (
            [
                HnswIndex(
                    name="chunk_embedding_hnsw_idx",
                    fields=["embedding"],
                    m=16,
                    ef_construction=64,
                    opclasses=["vector_cosine_ops"],
                ),
            ]
            if settings.DB_BACKEND == "postgres"
            else []
        )

    def __str__(self) -> str:
        return f"Doc {self.document_id} p.{self.page_number} #{self.chunk_index}"
