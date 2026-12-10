"""Management command to load and index sample Uzbek PDFs from sample_docs/."""
from __future__ import annotations

import hashlib
from pathlib import Path

from django.conf import settings
from django.core.files import File
from django.core.management.base import BaseCommand

from search_app.models import Document
from search_app.services.indexer import index_document


class Command(BaseCommand):
    help = "sample_docs/ papkasidagi o'zbek tilidagi namuna PDF fayllarni yuklaydi va indekslaydi."

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--dir",
            default=str(settings.BASE_DIR / "sample_docs"),
            help="PDF fayllar joylashgan papka yo'li.",
        )

    def handle(self, *args, **options) -> None:
        samples_dir = Path(options["dir"])
        if not samples_dir.exists():
            self.stdout.write(
                self.style.WARNING(f"Papka topilmadi: {samples_dir}")
            )
            return

        pdf_files = sorted(samples_dir.glob("*.pdf"))
        if not pdf_files:
            self.stdout.write(
                self.style.WARNING(f"PDF fayllar topilmadi: {samples_dir}")
            )
            return

        for pdf_path in pdf_files:
            digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
            if Document.objects.filter(file_hash=digest, is_sample=True).exists():
                self.stdout.write(f"Allaqachon mavjud, o'tkazib yuborildi: {pdf_path.name}")
                continue

            title = pdf_path.stem.replace("_", " ").replace("-", " ").strip()
            with pdf_path.open("rb") as fh:
                doc = Document.objects.create(
                    title=title,
                    original_filename=pdf_path.name,
                    file=File(fh, name=pdf_path.name),
                    file_size=pdf_path.stat().st_size,
                    file_hash=digest,
                    session_key="",
                    is_sample=True,
                    status=Document.Status.PROCESSING,
                )
            self.stdout.write(f"Indekslanmoqda: {pdf_path.name} ...")
            ok = index_document(doc.id)
            if ok:
                doc.refresh_from_db()
                self.stdout.write(
                    self.style.SUCCESS(
                        f"Tayyor: {doc.original_filename} "
                        f"({doc.page_count} sahifa, {doc.chunk_count} bo'lak)"
                    )
                )
            else:
                self.stdout.write(
                    self.style.ERROR(f"Xatolik: {doc.original_filename}")
                )
