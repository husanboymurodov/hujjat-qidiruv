"""Two-stage multilingual Cross-Encoder reranker with ONNX INT8 acceleration.

Evaluates (query, passage) pairs jointly with full cross-attention to refine
top candidates from stage-1 retrieval on nuanced Uzbek paraphrases and complex
multi-clause questions.
"""
from __future__ import annotations

import logging
import math
import platform
import threading

import numpy as np
from django.conf import settings

logger = logging.getLogger(__name__)


def _preferred_reranker_onnx_file(model_name: str) -> str | None:
    if model_name != "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1":
        return None
    arch = platform.machine().lower()
    if "arm" in arch or "aarch64" in arch:
        return "onnx/model_qint8_arm64.onnx"
    return "onnx/model_quint8_avx2.onnx"


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class RerankerService:
    """Thread-safe lazy singleton wrapper around SentenceTransformers CrossEncoder."""

    _instance: "RerankerService | None" = None
    _init_lock = threading.Lock()

    def __init__(self) -> None:
        self._model = None
        self._model_lock = threading.Lock()
        self.model_name: str = getattr(
            settings,
            "RERANKER_MODEL_NAME",
            "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        )
        self.backend: str = getattr(settings, "EMBEDDING_BACKEND", "onnx")
        self.active_backend: str = "unloaded"

    @classmethod
    def get_instance(cls) -> "RerankerService":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load_onnx_or_torch(self):
        from sentence_transformers import CrossEncoder

        if self.backend == "onnx":
            onnx_file = _preferred_reranker_onnx_file(self.model_name)
            attempts = []
            if onnx_file:
                attempts.append(
                    ("onnx-int8", {"backend": "onnx", "model_kwargs": {"file_name": onnx_file}})
                )
            attempts.append(
                ("onnx-fp32", {"backend": "onnx", "model_kwargs": {"file_name": "onnx/model.onnx"}})
            )
            for label, kwargs in attempts:
                try:
                    logger.info("Cross-Encoder reranker (%s) yuklanmoqda: %s", label, self.model_name)
                    model = CrossEncoder(self.model_name, device="cpu", **kwargs)
                    self.active_backend = label
                    return model
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Reranker ONNX (%s) yuklanmadi (%s), keyingi usulga o'tilmoqda...",
                        label,
                        exc,
                    )

        logger.info("Cross-Encoder reranker (torch-cpu) yuklanmoqda: %s", self.model_name)
        self.active_backend = "torch-cpu"
        return CrossEncoder(self.model_name, device="cpu")

    def load_model(self):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    self._model = self._load_onnx_or_torch()
                    logger.info(
                        "Cross-Encoder reranker tayyor: %s (backend=%s)",
                        self.model_name,
                        self.active_backend,
                    )
        return self._model

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        """Return calibrated [0.0, 100.0] Cross-Encoder relevance percentages."""
        if not passages:
            return []

        model = self.load_model()
        pairs = [(query, p) for p in passages]
        raw_scores = model.predict(pairs, show_progress_bar=False)
        logits = np.asarray(raw_scores, dtype=np.float32).reshape(-1)
        return [round(_sigmoid(float(val)) * 100.0, 1) for val in logits]
