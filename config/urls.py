"""Root URL configuration for HujjatQidiruv."""
from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("search_app.urls")),
]
