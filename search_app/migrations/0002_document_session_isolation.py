"""Add per-session privacy isolation fields to Document (PostgreSQL)."""
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("search_app", "0001_initial"),
    ]

    operations = [
        migrations.AddField(
            model_name="document",
            name="session_key",
            field=models.CharField(blank=True, db_index=True, default="", max_length=64),
        ),
        migrations.AddField(
            model_name="document",
            name="is_sample",
            field=models.BooleanField(db_index=True, default=False),
        ),
    ]
