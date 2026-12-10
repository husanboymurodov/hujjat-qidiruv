"""Celery application config for horizontal worker scaling (docker-compose.scale.yml)."""
from __future__ import annotations

import os

from celery import Celery

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

app = Celery("hujjat_qidiruv")
app.config_from_object("django.conf:settings", namespace="CELERY")
app.autodiscover_tasks()
