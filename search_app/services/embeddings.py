"""Multilingual dense embedding service with direct ONNX Runtime INT8 acceleration.

Uses open-source `intfloat/multilingual-e5-base` locally with zero paid API keys.
Prefers direct `onnxruntime` INT8 quantized inference (~278 MB, 2-3x faster on CPU,
zero optimum/PyTorch version coupling) with automatic fallback to FP32 ONNX or
PyTorch (`SentenceTransformer`, with CUDA GPU auto-detection when available).
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Iterable

import numpy as np
from django.conf import settings

logger = logging.getLogger(__name__)


def _cpu_supports_avx512_vnni() -> bool:
    """Return True only when the Linux host CPU advertises AVX512-VNNI instructions.

    Signed INT8 VNNI ONNX models (`*_qint8_avx512_vnni.onnx`) suffer MatMul
    saturation overflow on AVX2 / ARM64 CPUs, collapsing cosine discrimination.
    """
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
            return "avx512_vnni" in f.read()
    except OSError:
        return False


def _preferred_onnx_file(model_name: str) -> str | None:
    """Return known pre-quantized INT8 ONNX weight path when hardware-safe."""
    if model_name == "intfloat/multilingual-e5-base" and _cpu_supports_avx512_vnni():
        return "onnx/model_qint8_avx512_vnni.onnx"
    return None


def _has_nvidia_device() -> bool:
    """Fast check for an attached NVIDIA GPU without importing PyTorch on CPU hosts."""
    return os.path.exists("/dev/nvidia0") or os.path.exists("/dev/nvidiactl")


class _DirectOnnxEmbedder:
    """Lightweight mean-pooling + L2-normalizing embedder backed by onnxruntime."""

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

        # Determine embedding dimension from ONNX output shape (fallback to probe)
        out_shape = self.session.get_outputs()[0].shape
        dim = out_shape[-1] if out_shape and isinstance(out_shape[-1], int) else None
        if dim is None:
            probe = self.encode(["test"], batch_size=1, normalize_embeddings=True)
            dim = int(probe.shape[-1])
        self._dim = int(dim)

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(
        self,
        sentences: str | list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        del show_progress_bar
        single_input = isinstance(sentences, str)
        texts = [sentences] if single_input else list(sentences)
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        batches: list[np.ndarray] = []
        for start in range(0, len(texts), max(1, batch_size)):
            batch_texts = texts[start : start + max(1, batch_size)]
            encoded = self.tokenizer(
                batch_texts,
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
            outputs = self.session.run(None, feeds)
            token_embeddings = np.asarray(outputs[0], dtype=np.float32)

            if token_embeddings.ndim == 3:
                attention_mask = np.asarray(
                    encoded["attention_mask"], dtype=np.float32
                )[..., None]
                summed = (token_embeddings * attention_mask).sum(axis=1)
                counts = np.clip(attention_mask.sum(axis=1), 1e-9, None)
                pooled = summed / counts
            else:
                pooled = token_embeddings

            if normalize_embeddings:
                norms = np.linalg.norm(pooled, axis=1, keepdims=True)
                pooled = pooled / np.clip(norms, 1e-12, None)

            batches.append(pooled.astype(np.float32, copy=False))

        result = np.vstack(batches) if len(batches) > 1 else batches[0]
        return result[0] if single_input else result


class EmbeddingService:
    """Thread-safe lazy singleton wrapper around ONNX Runtime / SentenceTransformer."""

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
        # Use CUDA GPU via PyTorch when an NVIDIA device is attached
        if _has_nvidia_device():
            try:
                import torch
                from sentence_transformers import SentenceTransformer

                if torch.cuda.is_available():
                    logger.info(
                        "CUDA GPU aniqlandi — PyTorch GPU rejimida yuklanmoqda: %s",
                        self.model_name,
                    )
                    self.active_backend = "torch-cuda"
                    return SentenceTransformer(self.model_name, device="cuda")
            except Exception:  # noqa: BLE001
                pass

        if self.backend == "onnx":
            onnx_file = _preferred_onnx_file(self.model_name)
            attempts: list[tuple[str, str]] = []
            if onnx_file:
                attempts.append(("onnx-int8", onnx_file))
            attempts.append(("onnx-fp32", "onnx/model.onnx"))

            for label, weight_file in attempts:
                try:
                    logger.info(
                        "Embedding modeli (%s) yuklanmoqda: %s [%s]",
                        label,
                        self.model_name,
                        weight_file,
                    )
                    model = _DirectOnnxEmbedder(self.model_name, weight_file)
                    self.active_backend = label
                    return model
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "ONNX (%s) yuklanmadi (%s), keyingi usulga o'tilmoqda...",
                        label,
                        exc,
                    )

        from sentence_transformers import SentenceTransformer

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
