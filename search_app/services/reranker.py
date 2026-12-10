"""Two-stage multilingual Cross-Encoder reranker with direct ONNX INT8 acceleration.

Evaluates (query, passage) pairs jointly with full cross-attention to refine
top candidates from stage-1 retrieval on nuanced multilingual paraphrases and
complex multi-clause questions. Runs directly on `onnxruntime` (zero optimum
coupling) with automatic PyTorch `CrossEncoder` fallback.
"""
from __future__ import annotations

import logging
import math
import os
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


class _DirectOnnxCrossEncoder:
    """Lightweight Cross-Encoder backed directly by onnxruntime."""

    def __init__(self, model_name: str, onnx_file: str, max_length: int = 512) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        self.model_name = model_name
        self.onnx_file = onnx_file
        self.max_length = max_length

        onnx_path = hf_hub_download(repo_id=model_name, filename=onnx_file)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cpu_threads = max(1, min(os.cpu_count() or 2, 4))
        sess_options.intra_op_num_threads = cpu_threads
        sess_options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            onnx_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {inp.name for inp in self.session.get_inputs()}

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = 16,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        del show_progress_bar
        if not pairs:
            return np.zeros((0,), dtype=np.float32)

        scores: list[np.ndarray] = []
        for start in range(0, len(pairs), max(1, batch_size)):
            batch = pairs[start : start + max(1, batch_size)]
            queries = [q for q, _ in batch]
            passages = [p for _, p in batch]
            encoded = self.tokenizer(
                queries,
                passages,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            feeds = {
                name: np.asarray(val, dtype=np.int64)
                for name, val in encoded.items()
                if name in self._input_names
            }
            logits = np.asarray(self.session.run(None, feeds)[0], dtype=np.float32)
            if logits.ndim == 2 and logits.shape[1] == 1:
                logits = logits[:, 0]
            elif logits.ndim == 2 and logits.shape[1] >= 2:
                logits = logits[:, 1]
            else:
                logits = logits.reshape(-1)
            scores.append(logits)

        return np.concatenate(scores) if len(scores) > 1 else scores[0]


class RerankerService:
    """Thread-safe lazy singleton wrapper around ONNX Runtime / CrossEncoder."""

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
        if self.backend == "onnx":
            onnx_file = _preferred_reranker_onnx_file(self.model_name)
            attempts: list[tuple[str, str]] = []
            if onnx_file:
                attempts.append(("onnx-int8", onnx_file))
            attempts.append(("onnx-fp32", "onnx/model.onnx"))

            for label, weight_file in attempts:
                try:
                    logger.info(
                        "Cross-Encoder reranker (%s) yuklanmoqda: %s [%s]",
                        label,
                        self.model_name,
                        weight_file,
                    )
                    model = _DirectOnnxCrossEncoder(self.model_name, weight_file)
                    self.active_backend = label
                    return model
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Reranker ONNX (%s) yuklanmadi (%s), keyingi usulga o'tilmoqda...",
                        label,
                        exc,
                    )

        from sentence_transformers import CrossEncoder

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
