"""Django admin registrations for inspecting documents and chunks."""
from django.contrib import admin

from search_app.models import Document, DocumentChunk, DocumentPage


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = (
        "original_filename",
        "status",
        "page_count",
        "chunk_count",
        "created_at",
    )
    list_filter = ("status",)
    search_fields = ("title", "original_filename")


@admin.register(DocumentPage)
class DocumentPageAdmin(admin.ModelAdmin):
    list_display = ("document", "page_number", "word_count")
    list_filter = ("document",)


@admin.register(DocumentChunk)
class DocumentChunkAdmin(admin.ModelAdmin):
    list_display = ("document", "page_number", "chunk_index")
    list_filter = ("document",)
