"""Multilingual dense embedding service with ONNX INT8 CPU acceleration.

Uses open-source `intfloat/multilingual-e5-base` locally with zero paid API keys.
Prefers ONNX INT8 quantized weights (~278 MB, 2-3x faster on CPU, faster cold start)
with automatic fallback to FP32 ONNX or PyTorch (and CUDA GPU when available).
"""
from __future__ import annotations

import logging
import threading
from typing import Iterable

import numpy as np
from django.conf import settings

logger = logging.getLogger(__name__)


def _preferred_onnx_file(model_name: str) -> str | None:
    """Return known pre-quantized INT8 ONNX weight path for supported HF models."""
    if model_name == "intfloat/multilingual-e5-base":
        return "onnx/model_qint8_avx512_vnni.onnx"
    return None


class EmbeddingService:
    """Thread-safe lazy singleton wrapper around SentenceTransformer."""

    _instance: "EmbeddingService | None" = None
    _init_lock = threading.Lock()

    def __init__(self) -> None:
        self._model = None
        self._model_lock = threading.Lock()
        self.model_name: str = settings.EMBEDDING_MODEL_NAME
        self.backend: str = getattr(settings, "EMBEDDING_BACKEND", "onnx")
        self.active_backend: str = "unloaded"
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

    def _load_onnx_or_torch(self):
        from sentence_transformers import SentenceTransformer

        # Use GPU via PyTorch if a CUDA GPU is present
        try:
            import torch

            if torch.cuda.is_available():
                logger.info("CUDA GPU aniqlandi — PyTorch GPU rejimida yuklanmoqda: %s", self.model_name)
                self.active_backend = "torch-cuda"
                return SentenceTransformer(self.model_name, device="cuda")
        except Exception:  # noqa: BLE001
            pass

        if self.backend == "onnx":
            onnx_file = _preferred_onnx_file(self.model_name)
            attempts = []
            if onnx_file:
                attempts.append(("onnx-int8", {"backend": "onnx", "model_kwargs": {"file_name": onnx_file}}))
            attempts.append(("onnx-fp32", {"backend": "onnx", "model_kwargs": {"file_name": "onnx/model.onnx"}}))

            for label, kwargs in attempts:
                try:
                    logger.info("Embedding modeli (%s) yuklanmoqda: %s", label, self.model_name)
                    model = SentenceTransformer(self.model_name, device="cpu", **kwargs)
                    self.active_backend = label
                    return model
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "ONNX (%s) yuklanmadi (%s), keyingi usulga o'tilmoqda...",
                        label,
                        exc,
                    )

        logger.info("Embedding modeli (torch-cpu) yuklanmoqda: %s", self.model_name)
        self.active_backend = "torch-cpu"
        return SentenceTransformer(self.model_name, device="cpu")

    def load_model(self):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    self._model = self._load_onnx_or_torch()
                    logger.info(
                        "Embedding modeli tayyor: %s (backend=%s, dim=%d)",
                        self.model_name,
                        self.active_backend,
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
    """Convert raw cosine similarity to an interpretable 0..100% score."""
    c_min = settings.SIMILARITY_FLOOR if floor is None else floor
    c_max = settings.SIMILARITY_CEILING if ceiling is None else ceiling

    if c_max <= c_min:
        return round(max(0.0, min(100.0, cosine_similarity * 100.0)), 1)

    normalized = (cosine_similarity - c_min) / (c_max - c_min)
    clamped = max(0.0, min(1.0, normalized))
    return round(clamped * 100.0, 1)
