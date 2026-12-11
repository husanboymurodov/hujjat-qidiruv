"""Integration tests for PDF upload, indexing, deletion, and pgvector search."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz
import numpy as np
from django.conf import settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings

from search_app.models import Document, DocumentChunk
from search_app.services.indexer import index_document


def _make_pdf_bytes(pages: list[str]) -> bytes:
    """Create a real in-memory multi-page PDF using PyMuPDF."""
    doc = fitz.open()
    for text in pages:
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(fitz.Rect(50, 50, 545, 790), text, fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


class DeterministicFakeEmbedder:
    """Fast topic-aware deterministic embedder for isolated integration tests.

    Maps salary-related words and security-related words to distinct orthogonal
    directions in 768-D unit space so pgvector cosine ranking is tested without
    loading the 1.1 GB model during unit tests.
    """

    def __init__(self, dims: int = 768) -> None:
        self.dims = dims
        self.is_loaded = True

    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        vec = np.zeros(self.dims, dtype=np.float32)
        vec[0] = 0.72  # Base cone component matching E5 anisotropy

        if any(w in lower for w in ("maosh", "ish haqi", "oylik", "tarif")):
            vec[1] = 0.65
        elif any(w in lower for w in ("parol", "xavfsizlik", "kalit", "2fa")):
            vec[2] = 0.65
        elif any(w in lower for w in ("ta'til", "dam olish", "21 kun")):
            vec[3] = 0.65
        else:
            vec[4] = 0.65

        norm = float(np.linalg.norm(vec))
        return (vec / norm).tolist()

    def encode_query(self, query: str) -> list[float]:
        return self._embed(query)

    def encode_passages(self, passages: list[str]) -> list[list[float]]:
        return [self._embed(p) for p in passages]


@override_settings(
    STORAGES={
        "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
        "staticfiles": {
            "BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"
        },
    }
)
class SemanticSearchIntegrationTests(TestCase):
    def setUp(self) -> None:
        self.temp_media = tempfile.mkdtemp(prefix="hujjat_test_media_")
        self.media_override = override_settings(MEDIA_ROOT=Path(self.temp_media))
        self.media_override.enable()
        self.client = Client()
        self.fake_embedder = DeterministicFakeEmbedder(dims=settings.EMBEDDING_DIMENSIONS)

    def tearDown(self) -> None:
        self.media_override.disable()
        shutil.rmtree(self.temp_media, ignore_errors=True)

    @patch("search_app.services.indexer.BackgroundIndexer.notify")
    @patch("search_app.services.indexer.EmbeddingService.get_instance")
    @patch("search_app.services.search.EmbeddingService.get_instance")
    def test_upload_index_search_and_delete_lifecycle(
        self,
        mock_search_embedder,
        mock_index_embedder,
        mock_notify,
    ) -> None:
        mock_search_embedder.return_value = self.fake_embedder
        mock_index_embedder.return_value = self.fake_embedder

        pdf_bytes = _make_pdf_bytes(
            [
                "1-sahifa. Kirish va umumiy korporativ qoidalar haqida ma'lumotlar bayoni.",
                "2-sahifa. Oylik maoshni hisoblash tartibi tarif stavkasi va ustamalar asosida belgilanadi.",
                "3-sahifa. Har yilgi asosiy mehnat ta'tili 21 kun davom etadi va dam olish huquqi saqlanadi.",
                "4-sahifa. Maxfiy kirish kaliti va parol xavfsizligi hamda 2FA talablari.",
            ]
        )
        uploaded = SimpleUploadedFile(
            "mehnat_sinov.pdf", pdf_bytes, content_type="application/pdf"
        )

        # 1. Upload via API
        resp = self.client.post("/api/documents/upload/", {"files": uploaded})
        self.assertEqual(resp.status_code, 201)
        data = resp.json()
        self.assertEqual(len(data["uploaded"]), 1)
        doc_id = data["uploaded"][0]["id"]
        self.assertEqual(data["uploaded"][0]["status"], "pending")
        mock_notify.assert_called_once()

        # Duplicate upload should be rejected cleanly
        uploaded_dup = SimpleUploadedFile(
            "mehnat_sinov_copy.pdf", pdf_bytes, content_type="application/pdf"
        )
        dup_resp = self.client.post("/api/documents/upload/", {"files": uploaded_dup})
        self.assertEqual(dup_resp.status_code, 400)
        self.assertTrue(dup_resp.json()["errors"])

        # 2. Run indexer synchronously
        ok = index_document(doc_id)
        self.assertTrue(ok)
        doc = Document.objects.get(pk=doc_id)
        self.assertEqual(doc.status, Document.Status.READY)
        self.assertEqual(doc.page_count, 4)
        self.assertGreaterEqual(doc.chunk_count, 4)

        # 3. Search using different phrasing ("ish haqi" -> finds page 2 "maoshni hisoblash")
        search_resp = self.client.get(
            "/api/search/", {"q": "ish haqi qanday hisoblanadi"}
        )
        self.assertEqual(search_resp.status_code, 200)
        payload = search_resp.json()
        results = payload["results"]
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0]["filename"], "mehnat_sinov.pdf")
        self.assertEqual(results[0]["page_number"], 2)
        self.assertGreater(results[0]["similarity_percent"], 80.0)
        self.assertIn("<mark", results[0]["highlighted_snippet"])

        # Results must be strictly sorted descending
        scores = [r["similarity_percent"] for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

        # 4. Page detail preview endpoint
        page_resp = self.client.get(f"/api/documents/{doc_id}/pages/2/")
        self.assertEqual(page_resp.status_code, 200)
        self.assertIn("maoshni hisoblash", page_resp.json()["text"].lower())

        # 5. Delete document and verify cascade cleanup
        del_resp = self.client.delete(f"/api/documents/{doc_id}/")
        self.assertEqual(del_resp.status_code, 200)
        self.assertFalse(Document.objects.filter(pk=doc_id).exists())
        self.assertEqual(DocumentChunk.objects.filter(document_id=doc_id).count(), 0)

    def test_rejects_non_pdf_upload(self) -> None:
        fake = SimpleUploadedFile(
            "not_a_pdf.txt", b"Hello world", content_type="text/plain"
        )
        resp = self.client.post("/api/documents/upload/", {"files": fake})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("faqat PDF", resp.json()["errors"][0])

    def test_rejects_spoofed_pdf_extension(self) -> None:
        spoofed = SimpleUploadedFile(
            "spoofed.pdf", b"This is not real PDF content", content_type="application/pdf"
        )
        resp = self.client.post("/api/documents/upload/", {"files": spoofed})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("haqiqiy PDF", resp.json()["errors"][0])

    def test_homepage_and_health_render(self) -> None:
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertContains(home, "HujjatQidiruv")

        health = self.client.get("/api/health/")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

    @patch("search_app.services.indexer.BackgroundIndexer.notify")
    @patch("search_app.services.indexer.EmbeddingService.get_instance")
    @patch("search_app.services.search.EmbeddingService.get_instance")
    def test_session_privacy_isolation(
        self,
        mock_search_embedder,
        mock_index_embedder,
        mock_notify,
    ) -> None:
        mock_search_embedder.return_value = self.fake_embedder
        mock_index_embedder.return_value = self.fake_embedder

        client_a = Client()
        client_b = Client()

        # Create a shared sample document
        sample_pdf = _make_pdf_bytes(["Umumiy namuna hujjat maosh haqida."])
        sample_doc = Document.objects.create(
            title="namuna",
            original_filename="namuna.pdf",
            file=SimpleUploadedFile("namuna.pdf", sample_pdf, content_type="application/pdf"),
            file_size=len(sample_pdf),
            file_hash="samplehash123",
            session_key="",
            is_sample=True,
            status=Document.Status.PENDING,
        )
        self.assertTrue(index_document(sample_doc.id))

        # Session A uploads a private PDF
        private_pdf = _make_pdf_bytes(["Maxfiy shaxsiy hujjat: parol va 2FA talablari."])
        resp_a = client_a.post(
            "/api/documents/upload/",
            {"files": SimpleUploadedFile("maxfiy_a.pdf", private_pdf, content_type="application/pdf")},
        )
        self.assertEqual(resp_a.status_code, 201)
        doc_a_id = resp_a.json()["uploaded"][0]["id"]
        self.assertTrue(index_document(doc_a_id))

        # Session A sees both its private doc and the sample doc
        docs_a = [d["id"] for d in client_a.get("/api/documents/").json()["documents"]]
        self.assertIn(doc_a_id, docs_a)
        self.assertIn(sample_doc.id, docs_a)

        # Session B must NOT see, search, download, preview, or delete Session A's private doc
        docs_b = [d["id"] for d in client_b.get("/api/documents/").json()["documents"]]
        self.assertNotIn(doc_a_id, docs_b)
        self.assertIn(sample_doc.id, docs_b)

        search_b = client_b.get("/api/search/", {"q": "parol 2FA"}).json()["results"]
        self.assertTrue(all(r["document_id"] != doc_a_id for r in search_b))

        self.assertEqual(client_b.get(f"/documents/{doc_a_id}/file/").status_code, 404)
        self.assertEqual(client_b.get(f"/api/documents/{doc_a_id}/pages/1/").status_code, 404)
        self.assertEqual(client_b.delete(f"/api/documents/{doc_a_id}/").status_code, 404)

        # Session A hiding the shared sample must NOT affect Session B
        del_sample = client_a.delete(f"/api/documents/{sample_doc.id}/")
        self.assertEqual(del_sample.status_code, 200)
        docs_a_after = [d["id"] for d in client_a.get("/api/documents/").json()["documents"]]
        docs_b_after = [d["id"] for d in client_b.get("/api/documents/").json()["documents"]]
        self.assertNotIn(sample_doc.id, docs_a_after)
        self.assertIn(sample_doc.id, docs_b_after)

    @patch("search_app.services.indexer.BackgroundIndexer.notify")
    @patch("search_app.services.indexer.EmbeddingService.get_instance")
    @patch("search_app.services.search.EmbeddingService.get_instance")
    def test_default_hybrid_finds_rare_exact_uzbek_keyword(
        self,
        mock_search_embedder,
        mock_index_embedder,
        mock_notify,
    ) -> None:
        mock_search_embedder.return_value = self.fake_embedder
        mock_index_embedder.return_value = self.fake_embedder

        pdf_bytes = _make_pdf_bytes(
            [
                "1-sahifa. Umumiy qoidalar va mehnat intizomi haqida.",
                "2-sahifa. Erkak xodimlarga ish kunlarida soqolni o'stirgan holda ishga kelish mumkin emas.",
                "3-sahifa. Oylik maosh va mukofotlar haqida qo'shimcha ma'lumot.",
            ]
        )
        upload = self.client.post(
            "/api/documents/upload/",
            {"files": SimpleUploadedFile("kiyinish.pdf", pdf_bytes, content_type="application/pdf")},
        )
        self.assertEqual(upload.status_code, 201)
        doc_id = upload.json()["uploaded"][0]["id"]
        self.assertTrue(index_document(doc_id))

        # Default search mode (hybrid) must rank the exact rare keyword page #1
        for query in ("soqolni", "soqol o'stirish", "soqolni o'stirgan holda ishga kelish mumkin emas"):
            resp = self.client.get("/api/search/", {"q": query})
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["mode"], "hybrid")
            self.assertEqual(data["results"][0]["page_number"], 2)
            self.assertIn("<mark", data["results"][0]["highlighted_snippet"])

    @patch("search_app.services.indexer.BackgroundIndexer.notify")
    @patch("search_app.services.indexer.EmbeddingService.get_instance")
    @patch("search_app.services.search.EmbeddingService.get_instance")
    @patch("search_app.services.search.RerankerService.get_instance")
    @patch("search_app.services.pdf_extractor._ocr_pdf_page")
    def test_ocr_fallback_cross_page_and_reranker_pipeline(
        self,
        mock_ocr,
        mock_reranker_get,
        mock_search_embedder,
        mock_index_embedder,
        mock_notify,
    ) -> None:
        mock_search_embedder.return_value = self.fake_embedder
        mock_index_embedder.return_value = self.fake_embedder
        mock_ocr.return_value = (
            "Skanerlangan sahifadan OCR orqali o'qilgan matn: "
            "xizmat safari xarajatlari uch ish kuni ichida qoplanadi."
        )

        class FakeReranker:
            def score_pairs(self, query: str, passages: list[str]) -> list[float]:
                return [96.0 if "xizmat safari" in p.lower() else 18.0 for p in passages]

        mock_reranker_get.return_value = FakeReranker()

        # Page 1 has normal text, Page 2 is blank (triggers OCR fallback!)
        pdf_bytes = _make_pdf_bytes(
            [
                "Umumiy korporativ qoidalar va ichki mehnat tartibi haqida kengaytirilgan matn.",
                "",
            ]
        )
        upload = self.client.post(
            "/api/documents/upload/",
            {"files": SimpleUploadedFile("skaner_sinov.pdf", pdf_bytes, content_type="application/pdf")},
        )
        self.assertEqual(upload.status_code, 201)
        doc_id = upload.json()["uploaded"][0]["id"]
        self.assertTrue(index_document(doc_id))

        doc = Document.objects.get(pk=doc_id)
        self.assertEqual(doc.status, Document.Status.READY)
        self.assertEqual(doc.ocr_pages_count, 1)

        # Cross-page bridge chunk connecting page 1 & page 2 must exist
        self.assertTrue(
            DocumentChunk.objects.filter(document=doc, page_number=1, page_end=2).exists()
        )

        # Stage-2 Cross-Encoder reranking lifts the OCR page #1 with rerank_score
        resp = self.client.get(
            "/api/search/",
            {"q": "komandirovka xarajatlari qachon to'lanadi", "rerank": "1"},
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertTrue(payload["reranked"])
        self.assertIsNotNone(payload["results"][0]["rerank_score"])
        self.assertIn("xizmat safari", payload["results"][0]["snippet"].lower())



