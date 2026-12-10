"""Add OCR count, table count, and cross-page page_end fields (PostgreSQL)."""
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("search_app", "0002_document_session_isolation"),
    ]

    operations = [
        migrations.AddField(
            model_name="document",
            name="ocr_pages_count",
            field=models.PositiveIntegerField(default=0),
        ),
        migrations.AddField(
            model_name="document",
            name="tables_count",
            field=models.PositiveIntegerField(default=0),
        ),
        migrations.AddField(
            model_name="documentchunk",
            name="page_end",
            field=models.PositiveIntegerField(default=0),
        ),
    ]
