"""Django settings for HujjatQidiruv (Uzbek Semantic PDF Search)."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = os.environ.get(
    "DJANGO_SECRET_KEY",
    "django-insecure-local-dev-key-change-in-production",
)

DEBUG = os.environ.get("DJANGO_DEBUG", "False").lower() in {"1", "true", "yes"}

ALLOWED_HOSTS = [
    host.strip()
    for host in os.environ.get("DJANGO_ALLOWED_HOSTS", "*").split(",")
    if host.strip()
]

CSRF_TRUSTED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "DJANGO_CSRF_TRUSTED_ORIGINS",
        "https://*.run.app,https://*.boymurodov.com,http://localhost:8000,http://127.0.0.1:8000",
    ).split(",")
    if origin.strip()
]
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")

DB_BACKEND = os.environ.get("DB_BACKEND", "postgres").strip().lower()

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    *(["pgvector.django"] if DB_BACKEND == "postgres" else []),
    "search_app.apps.SearchAppConfig",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"

# Default: PostgreSQL with pgvector (used by docker-compose.yml).
# Optional: SQLite + NumPy exact cosine mode (DB_BACKEND=sqlite) for
# single-container serverless deployments like Google Cloud Run.
if DB_BACKEND == "sqlite":
    SQLITE_PATH = Path(
        os.environ.get("SQLITE_PATH", str(BASE_DIR / "data" / "db.sqlite3"))
    )
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": str(SQLITE_PATH),
            "OPTIONS": {"timeout": 30},
        }
    }
    MIGRATION_MODULES = {
        "search_app": "search_app.migrations_sqlite",
    }
else:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": os.environ.get("POSTGRES_DB", "hujjat_qidiruv"),
            "USER": os.environ.get("POSTGRES_USER", "postgres"),
            "PASSWORD": os.environ.get("POSTGRES_PASSWORD", "postgres"),
            "HOST": os.environ.get("POSTGRES_HOST", "localhost"),
            "PORT": os.environ.get("POSTGRES_PORT", "5432"),
            "CONN_MAX_AGE": 60,
        }
    }

AUTH_PASSWORD_VALIDATORS = []

LANGUAGE_CODE = "uz"
TIME_ZONE = "Asia/Tashkent"
USE_I18N = True
USE_TZ = True

STATIC_URL = "/static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
_HAS_STATIC_MANIFEST = (STATIC_ROOT / "staticfiles.json").exists()
STORAGES = {
    "default": {
        "BACKEND": "django.core.files.storage.FileSystemStorage",
    },
    "staticfiles": {
        "BACKEND": (
            "whitenoise.storage.CompressedManifestStaticFilesStorage"
            if (not DEBUG and _HAS_STATIC_MANIFEST)
            else "django.contrib.staticfiles.storage.StaticFilesStorage"
        ),
    },
}
WHITENOISE_USE_FINDERS = DEBUG or not _HAS_STATIC_MANIFEST

MEDIA_URL = "/media/"
MEDIA_ROOT = BASE_DIR / "media"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
X_FRAME_OPTIONS = "SAMEORIGIN"

# Upload limits (allow up to 50 MB per request / PDF)
DATA_UPLOAD_MAX_MEMORY_SIZE = 52_428_800
FILE_UPLOAD_MAX_MEMORY_SIZE = 52_428_800
MAX_PDF_SIZE_MB = int(os.environ.get("MAX_PDF_SIZE_MB", "50"))

# Semantic search, ONNX INT8 acceleration, OCR, and Cross-Encoder reranking
EMBEDDING_MODEL_NAME = os.environ.get(
    "EMBEDDING_MODEL", "intfloat/multilingual-e5-base"
)
EMBEDDING_BACKEND = os.environ.get("EMBEDDING_BACKEND", "onnx").strip().lower()
EMBEDDING_DIMENSIONS = int(os.environ.get("EMBEDDING_DIMENSIONS", "768"))
EMBEDDING_BATCH_SIZE = int(os.environ.get("EMBEDDING_BATCH_SIZE", "32"))
PRELOAD_MODEL = os.environ.get("PRELOAD_MODEL", "False").lower() in {
    "1",
    "true",
    "yes",
}
START_INDEXER_WORKER = os.environ.get("START_INDEXER_WORKER", "True").lower() in {
    "1",
    "true",
    "yes",
}

# Optional Celery + Redis distributed worker mode (enabled via docker-compose.scale.yml)
CELERY_BROKER_URL = os.environ.get("CELERY_BROKER_URL", "").strip()
USE_CELERY = bool(CELERY_BROKER_URL)
CELERY_RESULT_BACKEND = os.environ.get("CELERY_RESULT_BACKEND", CELERY_BROKER_URL)
CELERY_TASK_SERIALIZER = "json"
CELERY_ACCEPT_CONTENT = ["json"]

# Automatic Tesseract OCR fallback for scanned PDF pages
OCR_ENABLED = os.environ.get("OCR_ENABLED", "True").lower() in {"1", "true", "yes"}
OCR_DPI = int(os.environ.get("OCR_DPI", "220"))

# Two-stage Cross-Encoder reranker (opt-in per query or enabled via env)
RERANKER_ENABLED = os.environ.get("RERANKER_ENABLED", "True").lower() in {
    "1",
    "true",
    "yes",
}
RERANKER_MODEL_NAME = os.environ.get(
    "RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)
RERANKER_TOP_N = int(os.environ.get("RERANKER_TOP_N", "20"))

# Chunking & cross-page context bridging configuration
CHUNK_TARGET_WORDS = int(os.environ.get("CHUNK_TARGET_WORDS", "135"))
CHUNK_OVERLAP_WORDS = int(os.environ.get("CHUNK_OVERLAP_WORDS", "30"))
CHUNK_MIN_WORDS = int(os.environ.get("CHUNK_MIN_WORDS", "15"))
CROSS_PAGE_BRIDGE_WORDS = int(os.environ.get("CROSS_PAGE_BRIDGE_WORDS", "35"))

# Cosine similarity calibration for multilingual-e5-base on Uzbek text.
# Empirically measured on Uzbek corpora: unrelated passages cluster <= 0.73,
# while strong semantic matches fall in 0.81..0.87. Linear rescaling into
# [0%, 100%] preserves exact cosine ordering with intuitive percentages.
SIMILARITY_FLOOR = float(os.environ.get("SIMILARITY_FLOOR", "0.73"))
SIMILARITY_CEILING = float(os.environ.get("SIMILARITY_CEILING", "0.87"))
TOP_K_RESULTS = int(os.environ.get("TOP_K_RESULTS", "10"))

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "standard",
        },
    },
    "root": {
        "handlers": ["console"],
        "level": os.environ.get("LOG_LEVEL", "INFO"),
    },
}
