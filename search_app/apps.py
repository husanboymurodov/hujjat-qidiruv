"""AppConfig for search_app — starts the background PDF indexer on server boot."""
from __future__ import annotations

import os
import sys

from django.apps import AppConfig
from django.conf import settings

# Management commands where starting a background worker thread is undesirable
_SKIP_WORKER_COMMANDS = {
    "migrate",
    "makemigrations",
    "collectstatic",
    "test",
    "check",
    "shell",
    "dbshell",
    "load_samples",
    "createsuperuser",
    "showmigrations",
}


class SearchAppConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "search_app"
    verbose_name = "Hujjatlar bo'yicha ma'no qidiruvi"

    def ready(self) -> None:
        if not settings.START_INDEXER_WORKER or getattr(settings, "USE_CELERY", False):
            return

        # Skip during non-server management commands
        if len(sys.argv) >= 2 and sys.argv[1] in _SKIP_WORKER_COMMANDS:
            return

        # Avoid spawning twice under Django's runserver autoreloader
        if "runserver" in sys.argv and os.environ.get("RUN_MAIN") != "true":
            return

        from search_app.services.indexer import BackgroundIndexer

        BackgroundIndexer.get_instance().start()
