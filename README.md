# HujjatQidiruv — Multilingual Semantic & Hybrid PDF Search

> 🇺🇿 **[O'zbek tilidagi to'liq qo'llanma (Uzbek README) → README.uz.md](README.uz.md)**

**HujjatQidiruv** is an open-source Django web application for **cross-lingual semantic and hybrid search across PDF documents** (books, policies, statutes, and manuals). Query in **Uzbek (Latin or Cyrillic), English, Russian, or 100+ languages**—even when your query uses completely different wording or a different language than the source PDF—and get the top 10 closest passages with exact file name, page number (or cross-page range), highlighted matches, and calibrated similarity percentage.

- **Zero paid API keys:** 100% open-source local models (`ONNX INT8` quantized for fast CPU inference).
- **Private by default:** No login required; each browser session is isolated so uploaded PDFs and deletions remain private to that visitor.
- **One-command deployment:** Runs with PostgreSQL 16 + `pgvector` via Docker Compose, or serverless on Google Cloud Run.

**Live Demo (Google Cloud Run):** https://hujjat-qidiruv-p24olx43ea-as.a.run.app

![Main page and uploaded documents](docs/screenshots/00_asosiy_sahifa_va_hujjatlar.png)

---

## 1. Quick Start, Ports & Shutdown

Frontend (Django templates + static assets) and backend run together in a single service—no separate Node/React server is required.

### Prerequisites
- Docker & Docker Compose (`docker compose version`)
- Recommended: 2+ GB RAM (4 GB ideal) and internet access on first run to download the ONNX INT8 model weights (`~278 MB` embedding + `~118 MB` reranker, persisted in the `model_cache` Docker volume).

### Start the Application
```bash
git clone https://github.com/husanboymurodov/hujjat-qidiruv.git
cd hujjat-qidiruv
docker compose up --build -d
```

### Which Port Does It Open On?
- **Default port:** `8000` → open **`http://localhost:8000`** in your browser.
- **Custom port** (if `8000` is busy):
  ```bash
  APP_PORT=8088 docker compose up --build -d
  ```
  Then open **`http://localhost:8088`**.
- **Follow logs:**
  ```bash
  docker compose logs -f web
  ```

### Load Pre-Packaged Sample PDFs (Optional)
`sample_docs/` includes 7 real official Uzbek PDF documents (189 pages total, 579+ chunks). Upload them via the browser or index them in one command:
```bash
docker compose exec web python manage.py load_samples
```

### Run Automated Tests
```bash
docker compose exec web python manage.py test -v 2
```

### Stop / Shut Down the Project
- **Stop containers** (keeps PostgreSQL data, uploaded PDFs, and cached model weights for fast restart):
  ```bash
  docker compose down
  ```
- **Full cleanup** (stops containers and removes database, media, and model cache volumes):
  ```bash
  docker compose down -v
  ```

---

## 2. Architecture & Engineering Decisions

```text
PDF Upload ──► PyMuPDF (page-by-page text + layout-aware Markdown tables + header/footer stripping)
           ──► Automatic Tesseract OCR fallback (uzb + uzb_cyrl + rus + eng for scanned pages)
           ──► Multilingual & Uzbek normalization (apostrophes, hyphenated line wraps, noise filter)
           ──► Page-level overlapping chunks (135 words, 30 overlap) + cross-page bridges (N–M pages)
           ──► intfloat/multilingual-e5-base (ONNX INT8 278 MB, 100+ languages, 768-D vectors)
           ──► PostgreSQL 16 + pgvector HNSW (Docker Compose)  |  SQLite + NumPy (Cloud Run)
           ──► Default True Hybrid Search (Dense + Cross-Lingual Lexical Noisy-OR)
           ──► Optional Stage-2 Cross-Encoder Reranker (mmarco-mMiniLMv2 ONNX INT8, 118 MB)
```

### 2.1. Embedding Model Selection (Empirical CPU Benchmark)
We benchmarked three open-source multilingual embedding models on CPU using paraphrased Uzbek retrieval queries:

| Model | Weight Size | Encode 39 Chunks (CPU) | Top-1 Accuracy (6 queries) | Verdict |
|---|---:|---:|---:|---|
| `Qwen/Qwen3-Embedding-0.6B` | 1.19 GB | 38.6 s | 2 / 6 | Weaker on Uzbek paraphrases and slow on CPU |
| `intfloat/multilingual-e5-large-instruct` | 1.12 GB | 52.4 s | 4 / 6 | Strong semantics, but too slow on CPU for 100-page PDFs |
| **`intfloat/multilingual-e5-base` (ONNX INT8)** | **278 MB** *(1.11 GB FP32)* | **~2–4 s** | **4 / 6 → 5 / 6\*** | **10× faster on CPU, strong across 100+ languages (UZ/EN/RU/Cyrillic)** |

*\*With cross-lingual concept blending and default hybrid retrieval, both paraphrased queries and rare exact keywords reach #1.*

### 2.2. Cross-Lingual Search & UI (`UZ` | `EN` | `RU`)
- **Cross-lingual retrieval:** Because `intfloat/multilingual-e5-base` and `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` share a 100-language vector space—augmented with a cross-lingual concept bridge (`Uzbek Latin/Cyrillic ↔ English ↔ Russian`)—you can search in **English** (`"how is salary calculated"`, `"beard dress code"`, `"conflict of interest"`) or **Russian** (`"конфиденциальность статистики"`, `"зарплата"`) across **Uzbek PDFs**, and vice versa.
- **UI Language Switcher:** Switch the interface between **UZ** (default), **EN**, and **RU** with one click in the top bar (or via `?lang=en` / `?lang=ru`).

### 2.3. Key Capabilities
- **Default True Hybrid Search (Semantic + Independent Lexical):** Runs two independent retrieval channels (Dense Top-60 + Full-Corpus Multilingual Stem/Keyword Top-60) so rare words like `"soqolni"` or legal article numbers (`"245-modda"`) are never dropped from vector recall.
- **Automatic OCR for Scanned PDFs:** Pages with `< 10` native words automatically fall back to **Tesseract OCR** (`uzb + uzb_cyrl + rus + eng`) and display an OCR page count badge.
- **Structured Table Extraction:** Detects multi-column tables via PyMuPDF (`page.find_tables()`) and indexes them as Markdown tables preserving column-to-cell relationships.
- **Cross-Page Context Bridging:** Generates 35+35-word bridge chunks across consecutive page boundaries so sentences split across page breaks are never missed, displaying exact page ranges (`16–17-sahifa`).
- **Two-Stage Cross-Encoder Reranking:** Optional UI toggle (`Chuqur qayta saralash / Deep Reranking`) refines top-20 candidates using an ONNX INT8 multilingual Cross-Encoder (`118 MB`).
- **Per-Session Privacy Isolation:** Every visitor gets an automatic Django `session_key`. Uploaded PDFs are visible, searchable, downloadable, and deletable **only** within that session (cross-session requests return `404`, missing CSRF returns `403`). Deleting a shared demo PDF hides it only for that session.
- **Smart Highlighting:** Highlights direct query stems (yellow), semantically related / cross-lingual terms (green), and falls back to highlighting the single closest semantic sentence (blue) when zero words match.
- **Horizontal Scaling (`Celery + Redis`):** Default deployment uses 2 lean containers (`db` + `web`). For high-volume corpora, scale workers horizontally with the included overlay:
  ```bash
  docker compose -f docker-compose.yml -f docker-compose.scale.yml up --build -d --scale worker=3
  ```

---

## 3. How Similarity Percentage Is Calculated

1. **Cosine Similarity:** Query vector $\mathbf{q}$ and chunk vector $\mathbf{d}$ are L2-normalized ($\|\mathbf{q}\| = \|\mathbf{d}\| = 1$):
   $$\cos(\mathbf{q}, \mathbf{d}) = \mathbf{q} \cdot \mathbf{d} = 1 - \text{cosine\_distance}$$
2. **Anisotropy Calibration (Contrast Rescaling):** Because contrastively trained E5 embeddings sit in a narrow cone (unrelated Uzbek passages cluster $\le 0.73$; strong matches fall in $[0.81, 0.87]$), raw cosine is linearly mapped into $[0\%, 100\%]$ without altering rank order:
   $$s = \text{clamp}\!\left(\frac{\cos(\mathbf{q}, \mathbf{d}) - 0.73}{0.87 - 0.73},\ 0,\ 1\right)$$
   The raw `cos` value is always displayed alongside the percentage for full transparency.
3. **Hybrid Probabilistic Noisy-OR Fusion (Default):** Combines semantic score $s \in [0, 1]$ and IDF-weighted multilingual lexical score $l \in [0, 1]$:
   $$\text{Similarity (\%)} = \left(1 - (1 - s)(1 - 0.72 \cdot l)\right) \times 100$$
   - When $l = 0$ (pure paraphrase), $s$ is preserved with **zero penalty**.
   - When an exact/rare keyword matches ($l \approx 1$), the passage is strongly promoted; when both semantic and lexical signals agree, scores reach 90–97%.
4. **Optional Cross-Encoder Blending:** When enabled, top-20 scores blend stage-1 hybrid with Cross-Encoder sigmoid probability $\sigma(\text{logit}) \times 100$.

---

## 4. Evaluated Queries & Live Screenshots

Tested across 7 official Uzbek PDF documents in `sample_docs/` (**189 pages**, **579+ chunks**):
`O‘RQ-707 11.08.2021.pdf`, `PF-190 10.09.2026.pdf`, `PF-27 24.02.2025.pdf`, `PQ-75 24.02.2025.pdf`, `jamoa-shartnomasi_p12846.pdf`, `kiyinish-etikasi_p63727.pdf`, and `odob-axloq-qoidalari_p15399.pdf`.

### 4.1. Query: *"ish haqi qanday hisoblanadi"* (How is salary calculated?)
- **#1** `jamoa-shartnomasi_p12846.pdf`, **Page 16** (**95.7%**, `cos: 0.8484`) — employee wage calculation & statutory minimum pay provisions.

![Query 1: salary calculation](docs/screenshots/01_ish_haqi.png)

### 4.2. Query: *"soqolni"* (Rare exact keyword — beard dress code)
- **#1** `kiyinish-etikasi_p63727.pdf`, **Page 2** (**82.2%**, `lex: 100.0%`) — locates *"shuningdek **soqolni** o'stirgan holda ishga kelish mumkin emas"* at #1 out of 579 chunks with direct highlighting.

![Query 2: rare exact keyword soqolni](docs/screenshots/02_soqolni_kiyinish_etikasi.png)

### 4.3. Query: *"rasmiy statistika ma'lumotlari maxfiyligi"* (Statistical confidentiality)
- **#1** `O‘RQ-707 11.08.2021.pdf`, **Page 10** (**96.6%**, `cos: 0.8530`) — statutory rules on confidential statistical data access.

![Query 3: statistical confidentiality](docs/screenshots/03_statistika_maxfiyligi.png)

### 4.4. Query: *"odob axloq qoidalari manfaatlar to'qnashuvi"* (Ethics & conflict of interest)
- **#1** `odob-axloq-qoidalari_p15399.pdf`, **Page 9** (**90.2%**, `cos: 0.8210`) — conflict-of-interest prevention and resolution procedures.

![Query 4: conflict of interest](docs/screenshots/04_odob_axloq_manfaatlar.png)

### 4.5. Query: *"yillik dam olish kunlari muddati"* (Semantic paraphrase → *"mehnat ta'tili"*)
- **#1** `jamoa-shartnomasi_p12846.pdf`, **Page 13** (**89.8%**, `cos: 0.8374`) — highlights both *"dam olish kuni"* (yellow) and semantic synonym *"mehnat ta'tili / ta'tillar — 27 calendar days"* (green).

![Query 5: annual leave paraphrase](docs/screenshots/05_dam_olish_tatili.png)

---

## 5. Remaining Limitations & Future Roadmap

All five initial limitations have been addressed in code (**Tesseract Uzbek/Russian/English OCR**, **Markdown table extraction**, **Cross-Encoder reranking**, **cross-page context bridging**, **ONNX INT8 acceleration**, and **Celery + Redis scaling**). Remaining edge cases and next improvements:

| Limitation | Cause | How to Improve |
|---|---|---|
| **Low-quality / skewed scans & handwriting** | Tesseract works well on clean scans but degrades on skewed, noisy, or handwritten pages. | Add OpenCV pre-processing (deskew + adaptive thresholding) or a VLM OCR engine (`PaddleOCR` / `Surya`). |
| **Charts, diagrams & math formulas** | Table extraction captures text tables, while embedded chart images/equations carry visual semantics. | Integrate layout/formula parsers (`Docling`) or generate captions for figure blocks with a local VLM. |
| **Highly specialized domain jargon** | General multilingual bi-encoders and rerankers are not fine-tuned on niche local legal/medical corpora. | Fine-tune embeddings/reranker via LoRA contrastive learning on domain-specific Q&A pairs, or run `BAAI/bge-reranker-v2-m3` on GPU. |
| **Serverless cold start & persistence on free Cloud Run** | `min-instances=0` scales to zero when idle; container disk is ephemeral. | Enable `--min-instances=1` and connect Cloud SQL (`pgvector`) + Google Cloud Storage (GCS) for permanent production persistence. |

---

## Project Structure

```text
hujjat-qidiruv/
├── docker-compose.yml              # PostgreSQL 16 (pgvector) + Django web app
├── docker-compose.scale.yml        # Optional Redis + horizontal Celery workers
├── Dockerfile                      # Python 3.12-slim + Tesseract OCR (uzb/uzb_cyrl/rus/eng) + ONNX
├── Dockerfile.cloudrun             # Google Cloud Run image (ONNX INT8 + pre-indexed sample PDFs)
├── cloudbuild.yaml                 # GCP Cloud Build CI/CD auto-deploy pipeline
├── entrypoint.sh                   # Migrations, collectstatic, and Gunicorn startup
├── requirements.txt                # Python dependencies
├── config/                         # Django settings, URLs, and Celery config
├── search_app/
│   ├── models.py                   # Document (session isolation, OCR/tables), DocumentPage, DocumentChunk (page_end)
│   ├── migrations/                 # PostgreSQL + pgvector HNSW migrations (0001–0003)
│   ├── migrations_sqlite/          # Cloud Run SQLite migrations (0001–0003)
│   ├── tasks.py                    # Celery async indexing task
│   ├── services/
│   │   ├── pdf_extractor.py        # PyMuPDF + Markdown table extractor + Tesseract OCR fallback
│   │   ├── text_processing.py      # Normalization, header/noise filtering, chunking, cross-page bridges, concepts
│   │   ├── embeddings.py           # Local multilingual-e5-base (ONNX INT8 / PyTorch / CUDA)
│   │   ├── reranker.py             # Two-stage Cross-Encoder reranker (ONNX INT8)
│   │   ├── indexer.py              # Indexing pipeline, background worker, and Celery dispatcher
│   │   ├── search.py               # Default Hybrid (Dense + Multilingual Lexical Noisy-OR) + Cross-Encoder
│   │   └── highlighter.py          # Direct stems, cross-lingual synonyms, and semantic sentence highlighting
│   ├── views.py                    # Web UI, per-session privacy, and JSON API endpoints
│   ├── templates/ & static/        # Multilingual UI (UZ / EN / RU), Light/Dark/System themes, drag-and-drop upload, page modal
│   ├── management/commands/        # load_samples.py — indexes PDFs from sample_docs/
│   └── tests/                      # 21 unit & integration tests (OCR, tables, cross-page, reranker, cross-lingual)
├── sample_docs/                    # 7 official Uzbek PDF documents
├── docs/screenshots/               # Live browser screenshots
├── README.md                       # English documentation
└── README.uz.md                    # Full Uzbek documentation
```
