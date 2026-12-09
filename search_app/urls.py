"""URL routes for HujjatQidiruv web interface and JSON API."""
from django.urls import path

from search_app import views

app_name = "search_app"

urlpatterns = [
    path("", views.index_view, name="index"),
    path("documents/<int:doc_id>/file/", views.document_file_view, name="document_file"),
    path("api/health/", views.health_api, name="api_health"),
    path("api/documents/", views.documents_list_api, name="api_documents"),
    path("api/documents/upload/", views.document_upload_api, name="api_upload"),
    path(
        "api/documents/<int:doc_id>/",
        views.document_delete_api,
        name="api_document_delete",
    ),
    path(
        "api/documents/<int:doc_id>/reindex/",
        views.document_reindex_api,
        name="api_document_reindex",
    ),
    path(
        "api/documents/<int:doc_id>/pages/<int:page_number>/",
        views.document_page_detail_api,
        name="api_page_detail",
    ),
    path("api/search/", views.search_api, name="api_search"),
]
