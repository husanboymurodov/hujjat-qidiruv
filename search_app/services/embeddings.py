"""Multilingual dense embedding service and similarity calibration.

Uses open-source `intfloat/multilingual-e5-base` (or configured model) locally
with zero paid API keys. Applies asymmetric `query:` / `passage:` prefixes as
specified by the E5 paper for retrieval quality.
"""
from __future__ import annotations

import logging
import threading
from typing import Iterable

import numpy as np
from django.conf import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Thread-safe lazy singleton wrapper around SentenceTransformer."""

    _instance: "EmbeddingService | None" = None
    _init_lock = threading.Lock()

    def __init__(self) -> None:
        self._model = None
        self._model_lock = threading.Lock()
        self.model_name: str = settings.EMBEDDING_MODEL_NAME
        self.batch_size: int = settings.EMBEDDING_BATCH_SIZE

    @classmethod
    def get_instance(cls) -> "EmbeddingService":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _uses_e5_prefixes(self) -> bool:
        return "e5" in self.model_name.lower()

    def load_model(self):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    logger.info(
                        "Embedding modeli yuklanmoqda: %s", self.model_name
                    )
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(
                        self.model_name,
                        device="cpu",
                    )
                    logger.info(
                        "Embedding modeli tayyor: %s (dim=%d)",
                        self.model_name,
                        self._model.get_sentence_embedding_dimension(),
                    )
        return self._model

    def encode_query(self, query: str) -> list[float]:
        """Encode a search query into a unit-normalized float vector."""
        model = self.load_model()
        prefix = "query: " if self._uses_e5_prefixes() else ""
        vector = model.encode(
            f"{prefix}{query.strip()}",
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vector, dtype=np.float32).tolist()

    def encode_passages(self, passages: Iterable[str]) -> list[list[float]]:
        """Encode document passages in batches into unit-normalized vectors."""
        passage_list = list(passages)
        if not passage_list:
            return []

        model = self.load_model()
        prefix = "passage: " if self._uses_e5_prefixes() else ""
        formatted = [f"{prefix}{text}" for text in passage_list]
        vectors = model.encode(
            formatted,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [np.asarray(vec, dtype=np.float32).tolist() for vec in vectors]


def calibrate_similarity_percentage(
    cosine_similarity: float,
    floor: float | None = None,
    ceiling: float | None = None,
) -> float:
    """Convert raw cosine similarity to an interpretable 0..100% score.

    Why calibration is needed:
    Contrastively trained E5 models exhibit embedding anisotropy: unrelated
    query-passage pairs cluster around cos ≈ 0.70-0.75 while strong semantic
    matches fall in cos ≈ 0.85-0.92. Linearly rescaling [floor, ceiling] ->
    [0, 100] preserves the exact cosine ranking while giving users an intuitive
    percentage (unrelated passages don't appear as '74% similar').
    """
    c_min = settings.SIMILARITY_FLOOR if floor is None else floor
    c_max = settings.SIMILARITY_CEILING if ceiling is None else ceiling

    if c_max <= c_min:
        return round(max(0.0, min(100.0, cosine_similarity * 100.0)), 1)

    normalized = (cosine_similarity - c_min) / (c_max - c_min)
    clamped = max(0.0, min(1.0, normalized))
    return round(clamped * 100.0, 1)
