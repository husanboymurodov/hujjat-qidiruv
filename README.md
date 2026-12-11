# HujjatQidiruv

> 🇺🇿 **[O'zbek tilidagi qo'llanma → README.uz.md](README.uz.md)**

**Search inside PDFs by meaning — in any language.**

Upload PDF books, policies, or manuals and search them using everyday words, questions, or even a different language (Uzbek, English, Russian, and 100+ others). HujjatQidiruv finds the **top 10 closest passages** with the exact file name, page number, highlighted matches, and similarity score.

- **No paid API keys** — runs 100% locally with open-source models.
- **Works across languages** — search in English or Russian across Uzbek PDFs (and vice versa), with a built-in **UZ / EN / RU** interface.
- **Handles real PDFs** — built-in OCR for scanned pages, table extraction, and cross-page matching.
- **Private & comfortable** — no login needed (every browser session is isolated), plus **Light / Dark / System** themes.
- **One-command setup** — runs via Docker Compose with PostgreSQL + `pgvector`.

**Live Demo:** https://hujjat-qidiruv-p24olx43ea-as.a.run.app

![Main page in Light Mode (English)](docs/screenshots/00_asosiy_sahifa_va_hujjatlar.png)

![Dark Mode with English-to-Uzbek cross-lingual search](docs/screenshots/00_dark_mode.png)

---

## 1. Quick Start, Ports & Shutdown

Frontend and backend run together inside a single Django app — no separate Node/React server needed.

### Start
```bash
git clone https://github.com/husanboymurodov/hujjat-qidiruv.git
cd hujjat-qidiruv
docker compose up --build -d
```

- **Default URL:** **`http://localhost:8000`**
- **Custom ports** (if `8000` or `5432` is already in use):
  ```bash
  APP_PORT=8090 POSTGRES_HOST_PORT=5433 docker compose up --build -d
  ```
- **View logs:** `docker compose logs -f web`
- **Load the 7 sample Uzbek PDFs (optional):**
  ```bash
  docker compose exec web python manage.py load_samples
  ```
- **Run tests:**
  ```bash
  docker compose exec web python manage.py test -v 2
  ```
- **Inspect PostgreSQL** (DBeaver, Antigravity IDE / VS Code SQLTools, or `psql`):
  - Host: `localhost`, Port: `5432`, DB: `hujjat_qidiruv`, User/Pass: `postgres` / `postgres`
  - Terminal: `docker compose exec db psql -U postgres -d hujjat_qidiruv`

### Local Python Setup (Without Docker)
Requires **Python 3.12** (recommended — `onnxruntime` and `psycopg-binary` wheels may not yet exist for Python 3.15+):
```bash
uv venv --python 3.12 .venv    # or: python3.12 -m venv .venv
source .venv/bin/activate
pip install torch
pip install -r requirements.txt

export DB_BACKEND=sqlite
export DJANGO_DEBUG=True
export HF_HUB_DISABLE_XET=1    # prevents Hugging Face download stalls at 0%

python manage.py migrate
python manage.py load_samples  # optional: downloads model (~1.1 GB) once & indexes 7 sample PDFs
python manage.py runserver 8090
```
- Local SQLite file lives at `data/db.sqlite3` (inspect with `sqlite3 data/db.sqlite3`, DBeaver, or SQLite Viewer).

### Stop / Shut Down
```bash
docker compose down      # Stop containers (keeps database, PDFs, and cached models)
docker compose down -v   # Stop and delete all data & cached models
```

---

## 2. How It Works (Simple Overview)

```text
PDF Upload ──► Extract text & Markdown tables (PyMuPDF) + OCR fallback for scans (Tesseract)
           ──► Split into overlapping page chunks + cross-page bridges (Pages N–M)
           ──► Convert text to vectors locally (multilingual-e5-base via ONNX Runtime)
           ──► Store in PostgreSQL + pgvector (Docker) or SQLite + NumPy (Cloud Run)
           ──► Hybrid Search (Semantic Vectors + Keyword/Stem Match)
           ──► Optional Cross-Encoder Reranking for extra precision on complex queries
```

### Why We Chose This Stack
- **Embedding model (`intfloat/multilingual-e5-base` via ONNX Runtime):** Benchmarked against `Qwen3-Embedding-0.6B` (slower, 2/6 top-1) and `multilingual-e5-large-instruct` (52s on CPU). `e5-base` runs ~10× faster on CPU while supporting 100+ languages (Uzbek Latin/Cyrillic, English, Russian, etc.).
- **Default Hybrid Search:** Pure vector search can miss rare exact words or article numbers (`"soqolni"`, `"245-modda"`), while pure keyword search misses paraphrases. Running both channels together handles both cleanly.
- **Optional Cross-Encoder (`mmarco-mMiniLMv2` ONNX INT8):** Quickly re-scores the top 20 candidates by reading the query and passage together when you want higher accuracy on tricky or cross-lingual questions.
- **Per-Session Privacy:** Each visitor automatically gets an isolated Django session. Uploaded files are visible and deletable only in that browser session.
- **Optional Horizontal Scaling:** For large document libraries, run with Redis + Celery workers:
  ```bash
  docker compose -f docker-compose.yml -f docker-compose.scale.yml up --build -d --scale worker=3
  ```

---

## 3. How Similarity % Is Calculated

1. **Vector similarity:** Normalized query and passage vectors are compared with cosine similarity: $\cos(\mathbf{q}, \mathbf{d}) = \mathbf{q} \cdot \mathbf{d}$.
2. **Calibration (`0–100%`):** Because E5 cosine scores cluster tightly (unrelated $\le 0.73$, strong matches $0.81\text{–}0.87$), raw cosine is linearly scaled into an intuitive `0–100%` score:
   $$s = \text{clamp}\!\left(\frac{\cos(\mathbf{q}, \mathbf{d}) - 0.73}{0.87 - 0.73},\ 0,\ 1\right)$$
3. **Hybrid fusion (Noisy-OR):** Semantic score $s$ and keyword score $l$ combine as:
   $$\text{Score (\%)} = \left(1 - (1 - s)(1 - 0.72 \cdot l)\right) \times 100$$
   Pure paraphrases ($l = 0$) keep their full semantic score with zero penalty; exact rare keywords ($l \approx 1$) get boosted to the top. Raw `cos`, `lexical`, and `rerank` scores are shown on every card.

---

## 4. Example Searches & Live Screenshots

Tested on 7 real official Uzbek PDFs in `sample_docs/` (**189 pages**, **799 chunks**):
`O‘RQ-707 11.08.2021.pdf`, `PF-190 10.09.2026.pdf`, `PF-27 24.02.2025.pdf`, `PQ-75 24.02.2025.pdf`, `jamoa-shartnomasi_p12846.pdf`, `kiyinish-etikasi_p63727.pdf`, and `odob-axloq-qoidalari_p15399.pdf`.

### 1. Uzbek Semantic Query: *"ish haqi qanday hisoblanadi"*
- **#1** `jamoa-shartnomasi_p12846.pdf` — **Page 16** (**95.5%**)

![Uzbek query: salary calculation](docs/screenshots/01_ish_haqi.png)

### 2. Rare Exact Keyword: *"soqolni"*
- **#1** `kiyinish-etikasi_p63727.pdf` — **Page 2** (**83.0%**, `lexical: 100%`)

![Rare exact keyword: soqolni](docs/screenshots/02_soqolni_kiyinish_etikasi.png)

### 3. Russian → Uzbek Cross-Lingual Search (RU Dark Mode): *"конфиденциальность статистики"*
- **#1** `O‘RQ-707 11.08.2021.pdf` — **Page 10** (**87.7%**, `273 ms`) — finds and highlights Uzbek *"maxfiy statistika"* from a Russian query.

![Russian to Uzbek search in Dark Mode](docs/screenshots/03_statistika_maxfiyligi.png)

### 4. English → Uzbek + Cross-Encoder Reranking: *"conflict of interest ethics"*
- **#1** `odob-axloq-qoidalari_p15399.pdf` — **Page 9** (**64.1%**, `Cross-Encoder enabled`) — highlights Uzbek *"Manfaatlar to'qnashuvi"* and *"Odob-axloq"*.

![English to Uzbek search with Cross-Encoder](docs/screenshots/04_odob_axloq_manfaatlar.png)

### 5. Uzbek Paraphrase: *"yillik dam olish kunlari muddati"*
- **#1** `jamoa-shartnomasi_p12846.pdf` — **Page 27** (**94.5%**) — matches *"dam olish"* and *"mehnat ta'tili"*.

![Uzbek paraphrase: annual leave](docs/screenshots/05_dam_olish_tatili.png)

---

## 5. Known Limitations & Next Improvements

| Limitation | Why | How to Improve |
|---|---|---|
| **Skewed scans & handwriting** | Tesseract OCR works best on clean printed scans. | Add OpenCV deskew/denoise pre-processing or a VLM OCR engine (`PaddleOCR` / `Surya`). |
| **Charts & complex formulas** | Tables are extracted as Markdown, but image charts/equations are not parsed. | Add a layout/formula parser (`Docling`) or local vision-language captioning. |
| **Niche domain jargon** | General multilingual models aren't specialized for narrow legal/medical terms. | LoRA fine-tuning on domain Q&A pairs, or GPU-hosted `bge-reranker-v2-m3`. |
| **Free serverless demo storage** | Cloud Run scales to zero when idle and uses ephemeral container disk. | Connect Cloud SQL (`pgvector`) + Cloud Storage (GCS) and set `--min-instances=1` for production. |

---

## Project Structure

```text
hujjat-qidiruv/
├── docker-compose.yml              # PostgreSQL 16 (pgvector) + Django web app
├── docker-compose.scale.yml        # Optional Redis + Celery workers
├── Dockerfile                      # Local/Docker image (Tesseract OCR + ONNX Runtime)
├── Dockerfile.cloudrun             # Google Cloud Run image (pre-indexed sample PDFs)
├── cloudbuild.yaml                 # GCP Cloud Build auto-deploy config
├── search_app/
│   ├── models.py                   # Document, DocumentPage, DocumentChunk
│   ├── services/
│   │   ├── pdf_extractor.py        # PyMuPDF text, Markdown tables & Tesseract OCR
│   │   ├── text_processing.py      # Normalization, chunking, cross-page bridges, concepts
│   │   ├── embeddings.py           # Local multilingual-e5-base (ONNX Runtime / PyTorch)
│   │   ├── reranker.py             # Cross-Encoder reranker (ONNX INT8)
│   │   ├── indexer.py              # Background & Celery indexing pipeline
│   │   ├── search.py               # Hybrid search (Dense + Lexical) + Cross-Encoder
│   │   └── highlighter.py          # Direct, cross-lingual synonym & sentence highlights
│   ├── templates/ & static/        # UZ/EN/RU UI, Light/Dark/System themes, upload & modal
│   └── tests/                      # 21 unit & integration tests
├── sample_docs/                    # 7 official Uzbek PDFs
├── docs/screenshots/               # Live UI screenshots
├── README.md                       # English guide
└── README.uz.md                    # Uzbek guide
```
