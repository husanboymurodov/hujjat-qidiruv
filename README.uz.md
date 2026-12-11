# HujjatQidiruv — O'zbek tilidagi PDF hujjatlar ichidan ma'no va kalit so'z bo'yicha qidiruv

**HujjatQidiruv** — o'zbek tilida yozilgan PDF qonun, qaror, nizom va qo'llanmalar ichidan **ham ma'no (semantika), ham kalit so'zlar** bo'yicha eng yaqin 10 ta joyni (fayl nomi, sahifa raqami, ajratib ko'rsatilgan matn parchasi va o'xshashlik foizi bilan) topib beruvchi Django veb-ilovasi.

Ilova **to'liq ochiq manbali (open-source)** model va kutubxonalarga tayanadi — **hech qanday pullik API kaliti talab qilinmaydi** va barcha hujjatlar serverning o'zida lokal qayta ishlanadi.

**Jonli demo (Google Cloud Run):** https://hujjat-qidiruv-p24olx43ea-as.a.run.app

![Asosiy sahifa va yuklangan hujjatlar ro'yxati](docs/screenshots/00_asosiy_sahifa_va_hujjatlar.png)

![Qorong'i rejim va inglizchadan o'zbekchaga qidiruv](docs/screenshots/00_dark_mode.png)

---

## 1. Ishga tushirish, portlar va loyihani yopish yo'riqnomasi

Loyihada frontend (Django `templates/` va `static/`) va backend bitta serverda ishlaydi — alohida Node/React serverini ishga tushirish shart emas. Linux serverda (shuningdek macOS/Windows'da) Python kutubxonalari yoki PostgreSQL'ni qo'lda o'rnatmasdan, **Docker Compose** orqali bir buyruq bilan ishga tushadi.

### Talablar
- Docker va Docker Compose (`docker compose version`)
- Tavsiya etilgan resurslar: kamida 2 GB RAM (4 GB maqsadga muvofiq) va birinchi ishga tushirishda embedding modelini (`~1.1 GB`) yuklab olish uchun internet aloqasi. Model Docker volume (`model_cache`) ichida saqlanadi, shuning uchun keyingi ishga tushirishlarda qayta yuklanmaydi.

### 1.1. Loyihani ishga tushirish

```bash
git clone https://github.com/husanboymurodov/hujjat-qidiruv.git
cd hujjat-qidiruv
docker compose up --build -d
```

### 1.2. Qaysi portda ochiladi?

- **Standart port:** `8000` → brauzerda **`http://localhost:8000`** manzilini oching.
- **Agar 8000-port (yoki 5432) band bo'lsa**, `APP_PORT` / `POSTGRES_HOST_PORT` orqali boshqa port belgilashingiz mumkin:
  ```bash
  APP_PORT=8090 POSTGRES_HOST_PORT=5433 docker compose up --build -d
  ```
- **PostgreSQL bazasini ko'rish** (DBeaver, Antigravity IDE / VS Code SQLTools yoki `psql`):
  - Host: `localhost`, Port: `5432`, DB: `hujjat_qidiruv`, User/Parol: `postgres` / `postgres`
  - Terminalda: `docker compose exec db psql -U postgres -d hujjat_qidiruv`
- Server loglarini real vaqtda kuzatish uchun:
  ```bash
  docker compose logs -f web
  ```

### 1.2.1. Docker'siz lokal Python'da ishga tushirish
**Python 3.12** tavsiya etiladi (`onnxruntime` va `psycopg-binary` wheel'lari Python 3.15+ uchun hali chiqmagan bo'lishi mumkin):
```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
pip install torch
pip install -r requirements.txt

export DB_BACKEND=sqlite
export DJANGO_DEBUG=True
export HF_HUB_DISABLE_XET=1    # Hugging Face 0% da to'xtab qolishini oldini oladi

python manage.py migrate
python manage.py load_samples
python manage.py runserver 8090
```
- Lokal SQLite baza `data/db.sqlite3` faylida saqlanadi (`sqlite3 data/db.sqlite3` yoki DBeaver / SQLite Viewer bilan ko'rish mumkin).

### 1.3. Tayyor 7 ta o'zbekcha namuna hujjatlarni yuklash (ixtiyoriy)

Loyihaning `sample_docs/` papkasida 7 ta rasmiy o'zbek tilidagi PDF hujjat (jami **189 sahifa**, **579 ta matn bo'lagi**) mavjud. Ularni brauzerdan yuklashingiz yoki bitta buyruq bilan avtomatik indekslashingiz mumkin:

```bash
docker compose exec web python manage.py load_samples
```

### 1.4. Avtomatik testlarni ishga tushirish

```bash
docker compose exec web python manage.py test -v 2
```

### 1.5. Loyihani to'xtatish va yopish

- **Oddiy yopish** (konteynerlarni to'xtatadi va o'chiradi, lekin ma'lumotlar bazasi, yuklangan PDF'lar va yuklab olingan model keshi saqlanib qoladi — keyingi safar tez yonadi):
  ```bash
  docker compose down
  ```
- **To'liq tozalab yopish** (konteynerlar bilan birga PostgreSQL bazasi, yuklangan fayllar va model keshini ham o'chiradi):
  ```bash
  docker compose down -v
  ```

---

## 2. Tanlangan yondashuv va arxitektura (nima uchun aynan shu yechim?)

```
PDF fayl ──► PyMuPDF (sahifama-sahifa matn + Markdown jadval ajratish + kolontitullarni tozalash)
         ──► Avtomatik Tesseract OCR (skanerlangan sahifalar uchun uzb + uzb_cyrl + rus + eng)
         ──► O'zbekcha matn normalizatsiyasi (apostrof, bo'g'in ko'chirish, shovqin filtri)
         ──► Sahifa kesimida bo'laklash (135 so'z, 30 so'z overlap) + sahifalararo ko'prik bo'laklar (N–M-sahifa)
         ──► intfloat/multilingual-e5-base (ONNX INT8 278 MB, 2–3x tezroq CPU vektorlashtirish)
         ──► PostgreSQL 16 + pgvector (HNSW) [Cloud Run'da SQLite + NumPy]
         ──► Standart Gibrid Qidiruv (Semantik + Leksik Noisy-OR) + ixtiyoriy Cross-Encoder qayta saralash
```

### 2.1. Embedding modeli tanlovi (empirik taqqoslash)

O'zbek tilidagi parafrazali so'rovlarda eng yaxshi sifat/tezlik muvozanatini topish uchun uchta ochiq manbali ko'p tilli modelni CPU muhitida sinab ko'rdik:

| Model | Og'irligi | 39 bo'lakni kodlash (CPU) | Top-1 aniqlik (6 so'rov) | Xulosa |
|---|---:|---:|---:|---|
| `Qwen/Qwen3-Embedding-0.6B` | 1.19 GB | 38.6 s | 2 / 6 | O'zbek tilida aniqligi pastroq va CPU'da sekin |
| `intfloat/multilingual-e5-large-instruct` | 1.12 GB | 52.4 s | 4 / 6 | Sifati yaxshi, ammo katta PDF'da CPU'da ancha sekin |
| **`intfloat/multilingual-e5-base`** | **1.11 GB** | **~4.5 s** | **4 / 6 → 5 / 6\*** | **CPU'da 10 baravar tez, o'zbekcha lotin va kirillni qo'llaydi** |

*\*O'zbekcha umumiy sinonim-boyitish qatlami va gibrid qidiruv qo'shilgandan so'ng ham parafrazali so'rovlarda, ham kam uchraydigan aniq so'zlarda yuqori Top-1 natija olindi.*

### 2.2. Standart Gibrid qidiruv (Ma'no + kalit so'z)

Faqat vektor (semantik) qidiruv *"ish haqi"* ↔ *"maosh"* kabi parafrazalarda a'lo ishlaydi, biroq katta huquqiy korpusda kam uchraydigan aniq so'zlarni (masalan, *"soqolni"*, *"245-modda"*, *"QQS"*) vektorning top-60 ligidan tushirib qoldirishi mumkin. Shu sababli tizim standart rejimda **ikki mustaqil qidiruv kanalini** birlashtiradi:
1. **Semantik kanal:** `pgvector` HNSW (yoki Cloud Run'da `NumPy`) orqali ma'no bo'yicha eng yaqin 60 ta nomzod.
2. **Mustaqil leksik (kalit so'z) kanal:** butun baza bo'ylab o'zbekcha o'zak/qo'shimcha (`soqolni` ↔ `soqol`, `o'stirgan` ↔ `o'stirish`, `q→g'` almashinuvi) va lotin↔kirill variantlari asosida top-60 nomzod.

Foydalanuvchi istasa interfeysdan *"Faqat ma'no bo'yicha (Semantik)"* rejimiga ham o'tishi mumkin.

### 2.3. O'zbek tili uchun maxsus ishlov berish

1. **Apostrof va PDF artefaktlarini normalizatsiya qilish:** O'zbek tilidagi PDF'lardagi 8 xil apostrof belgisi (`` ` ´ ’ ‘ ʼ ʻ ʹ ′ ``) yagona shaklga keltiriladi, qator oxirida bo'g'in ko'chirish chiziqchalari (`hisob-\nlanadi` → `hisoblanadi`) tiklanadi, 4 so'zdan kam shovqinli bo'laklar (`"1."`, `"6."`) indeksga kiritilmaydi.
2. **Takrorlanuvchi sarlavha/kolontitullarni tozalash:** 40%+ sahifada takrorlanuvchi yuqori/pastki kolontitullar avtomatik olib tashlanadi.
3. **Umumiy o'zbekcha sinonim-boyitish qatlami:** So'rovda umumiy o'zbekcha rasmiy/so'zlashuv sinonimlari (*ish haqi ↔ maosh/oylik to'lov*, *dam olish ↔ ta'til*, *parol ↔ maxfiy kalit*, *shartnoma ↔ bitim/kelishuv* va h.k.) uchrasa, asl so'rov vektori (55%) va sinonim-boyitilgan vektor (45%) birlashtirilib birlik vektorga keltiriladi.

### 2.4. Ma'lumotlar bazasi, ONNX INT8 tezlashtirish va kengaytiriluvchi workerlar

- **ONNX INT8 kvantizatsiya (`EMBEDDING_BACKEND=onnx`):** `intfloat/multilingual-e5-base` ning rasmiy 278 MB INT8 ONNX modeli (oddiy 1.11 GB PyTorch'dan 4 baravar kichik, CPU'da 2–3x tezroq yuklanish va qidiruv; CUDA GPU topilsa avtomatik GPU'ga o'tadi).
- **Linux / Docker Compose (default, `DB_BACKEND=postgres`):** **PostgreSQL 16 + `pgvector` (`HNSW` kosinus indeksi) + `pg_trgm`**.
- **Google Cloud Run jonli demo (`DB_BACKEND=sqlite`):** **SQLite + NumPy** aniq kosinus hisoblash (tashqi DB serverisiz, `0$/oy` bo'sh turganda, 7 ta rasmiy PDF oldindan indekslangan holda ishga tushadi).
- **Katta yuklama uchun gorizontal masshtablash (`Celery + Redis`):**
  Oddiy ishga tushirishda 2 ta konteyner (`db` + `web`, ichki fon ishchisi) kifoya. Yuzlab kitoblar va parallel yuklama uchun tayyor `docker-compose.scale.yml` qo'shimcha fayli mavjud:
  ```bash
  docker compose -f docker-compose.yml -f docker-compose.scale.yml up --build -d --scale worker=3
  ```

### 2.5. Qo'shimcha imkoniyatlar
- **Skanerlangan PDF'lar uchun avtomatik OCR:** Matn qatlami bo'sh (< 10 so'z) sahifa aniqlanganda `Tesseract OCR` (`uzb` + `uzb_cyrl` + `rus` + `eng`) avtomatik ishga tushadi va hujjat kartasida `N sahifa OCR` ko'rsatiladi.
- **Jadvallarni Markdown formatida ajratish:** `PyMuPDF` layout-aware jadval aniqlagichi (`page.find_tables()`) yordamida ko'p ustunli jadvallar ustun sarlavhalari saqlangan holda Markdown ko'rinishida indekslanadi.
- **Sahifalararo kontekst ko'prigi (Cross-Page Bridging):** Ketma-ket sahifalar chegarasida uzilib qolgan uzun jumlalar uchun 35+35 so'zlik bog'lovchi bo'lak yaratiladi va natijada aniq `N–M-sahifa` oralig'i ko'rsatiladi.
- **Ikki bosqichli Cross-Encoder qayta saralash (Reranking):** Qidiruv panelidagi *"Chuqur qayta saralash (Cross-Encoder)"* belgisi yoqilganda top-20 nomzod 118 MB INT8 `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` neyron tarmog'i orqali so'rov+parcha juftligi sifatida qayta baholanadi.
- **Har bir brauzer sessiyasi uchun alohida maxfiylik (Session Isolation):** Login talab qilmagan holda har bir foydalanuvchiga noyob Django `session_key` beriladi. Foydalanuvchi yuklagan PDF'lar faqat uning o'z sessiyasida ko'rinadi va qidiriladi; boshqa tashrif buyuruvchilar ularni ko'ra olmaydi yoki o'chira olmaydi (`404`). Umumiy namuna fayllar o'chirilsa, faqat o'sha sessiyada yashiriladi (`hidden_sample_ids`).
- **Aloqador so'zlar va ma'nodosh iboralarni ajratib ko'rsatish (Highlighting):** Natija parchalarida va to'liq sahifa modalida so'rovdagi so'z o'zaklari (sariq), ma'nodosh o'zbekcha sinonimlar — lotin↔kirill va `q→g'` almashinuvi bilan (yashil), so'z mosligi bo'lmagan sof parafraza holatlarida esa semantik jihatdan eng yaqin jumla (ko'k) ajratib ko'rsatiladi.
- **To'liq sahifani ko'rish modali va PDF'ni aniq sahifada ochish:** `PDF da ochish (N-sahifa) ↗` havolasi faylni brauzerda `#page=N` da ochadi.
- **Hujjat bo'yicha filtr, SHA-256 dublikat himoyasi va JSON API** (`/api/search/`, `/api/documents/`, `/api/documents/upload/`, `/api/health/`).

---

## 3. O'xshashlik foizi qanday hisoblanadi?

1. **Kosinus o'xshashligi (Cosine Similarity):**
   So'rov vektori $\mathbf{q}$ va hujjat bo'lagi vektori $\mathbf{d}$ L2-normalizatsiya qilingan ($\|\mathbf{q}\| = \|\mathbf{d}\| = 1$):
   $$\cos(\mathbf{q}, \mathbf{d}) = \mathbf{q} \cdot \mathbf{d} = 1 - \text{cosine\_distance}$$

2. **Kosinus kalibratsiyasi (Contrast Rescaling):**
   Kontrastiv (InfoNCE) usulda o'qitilgan `multilingual-e5-base` modelida o'zbekcha matnlar tor konus ichida joylashadi: aloqasiz matnlar $\cos \le 0.73$, kuchli mosliklar esa $\cos \in [0.81, 0.87]$ oralig'ida chiqadi. Shu sababli $[0.73, 0.87]$ oralig'i chiziqli ravishda $[0\%, 100\%]$ ga o'tkaziladi:
   $$s = \text{clamp}\!\left(\frac{\cos(\mathbf{q}, \mathbf{d}) - 0.73}{0.87 - 0.73},\ 0,\ 1\right), \quad \text{Semantik (\%)} = 100 \cdot s$$
   Bu monoton almashtirish semantik tartibni o'zgartirmaydi va har bir natijada xom `cos` qiymati ham ochiq ko'rsatiladi.

3. **Standart Gibrid birlashtirish (Probabilistic Noisy-OR):**
   Nomzodning IDF-vaznli o'zbekcha leksik mosligi $l \in [0, 1]$ (aniq ibora mosligi bonusi bilan) semantik ball $s \in [0, 1]$ bilan birlashtiriladi:
   $$\text{O'xshashlik (\%)} = \left(1 - (1 - s)(1 - 0.72 \cdot l)\right) \times 100$$
   - Agar so'z mosligi bo'lmasa ($l = 0$, sof ma'noviy parafraza), semantik ball $s$ **o'zgarishsiz** saqlanadi.
   - Agar kam uchraydigan aniq so'z topilsa ($l = 1.0$, masalan `"soqolni"`), natija yuqori o'ringa ko'tariladi; har ikki kanal mos kelganda eng yuqori foiz (90–97%) chiqadi.

---

## 4. Sinov natijalari (7 ta rasmiy o'zbekcha hujjat, 5 ta so'rov va skrinshotlar)

Sinov uchun `sample_docs/` papkasidagi 7 ta rasmiy o'zbek tilidagi PDF hujjat (jami **189 sahifa**, **799 bo'lak**) indekslangan:
- `O‘RQ-707 11.08.2021.pdf` — *«Rasmiy statistika to'g'risida»gi Qonun* (13 sahifa)
- `PF-190 10.09.2026.pdf` (57 sahifa)
- `PF-27 24.02.2025.pdf` (27 sahifa)
- `PQ-75 24.02.2025.pdf` (35 sahifa)
- `jamoa-shartnomasi_p12846.pdf` — *Jamoa shartnomasi* (43 sahifa)
- `kiyinish-etikasi_p63727.pdf` — *Kiyinish etikasi talablari* (4 sahifa)
- `odob-axloq-qoidalari_p15399.pdf` — *Odob-axloq qoidalari* (10 sahifa)

### 4.1. So'rov: *"ish haqi qanday hisoblanadi"*
- **Natija:** **#1** `jamoa-shartnomasi_p12846.pdf`, **16-sahifa** (**95,5%**, `cos: 0.8476`) — xodimning saqlanib qoladigan ish haqi va mehnatga haq to'lash qoidalari.

![So'rov 1: ish haqi qanday hisoblanadi](docs/screenshots/01_ish_haqi.png)

### 4.2. So'rov: *"soqolni"* (kam uchraydigan aniq kalit so'z)
- **Natija:** **#1** `kiyinish-etikasi_p63727.pdf`, **2-sahifa** (**83,0%**, `leksik: 100%`) — *"shuningdek **soqolni** o'stirgan holda ishga kelish mumkin emas"* jumlasi 799 ta bo'lak ichidan 1-o'rinda topilib, so'z sariq rangda ajratib ko'rsatilgan.

![So'rov 2: soqolni](docs/screenshots/02_soqolni_kiyinish_etikasi.png)

### 4.3. So'rov (RU → UZ, Qorong'i rejim): *"конфиденциальность статистики"*
- **Natija:** **#1** `O‘RQ-707 11.08.2021.pdf`, **10-sahifa** (**87,7%**, `273 ms`) — rus tilidagi so'rov orqali o'zbekcha *"maxfiy statistika"* qoidalari topilib yashil rangda ajratilgan.

![So'rov 3: statistika maxfiyligi (RU -> UZ)](docs/screenshots/03_statistika_maxfiyligi.png)

### 4.4. So'rov (EN → UZ + Cross-Encoder): *"conflict of interest ethics"*
- **Natija:** **#1** `odob-axloq-qoidalari_p15399.pdf`, **9-sahifa** (**64,1%**, `Cross-Encoder`) — inglizcha so'rov orqali o'zbekcha *"Manfaatlar to'qnashuvi"* va *"Odob-axloq"* bandlari topilgan.

![So'rov 4: odob-axloq va manfaatlar to'qnashuvi (EN -> UZ)](docs/screenshots/04_odob_axloq_manfaatlar.png)

### 4.5. So'rov: *"yillik dam olish kunlari muddati"* (ma'noviy parafraza → *"mehnat ta'tili"*)
- **Natija:** **#1** `jamoa-shartnomasi_p12846.pdf`, **27-sahifa** (**94,5%**, `cos: 0.8460`) — *"dam olish"* va ma'nodosh *"mehnat ta'tili"* qoidalari birgalikda ajratib ko'rsatilgan.

![So'rov 5: yillik dam olish kunlari muddati](docs/screenshots/05_dam_olish_tatili.png)

---

## 5. Tizim qaysi holatlarda yaxshi ishlamaydi va uni qanday yaxshilash mumkin?

Dastlabki cheklovlarning 5 tasi tizimga bevosita joriy etildi (**Tesseract `uzb/uzb_cyrl` OCR**, **Markdown jadval ajratish**, **Cross-Encoder qayta saralash**, **sahifalararo `N–M-sahifa` ko'prik bo'laklar**, **ONNX INT8 tezlashtirish** va **Celery + Redis masshtablash**). Qolgan real cheklovlar va keyingi bosqich rejalari:

| Cheklov / muammoli holat | Sababi | Qanday yaxshilash mumkin |
|---|---|---|
| **1. Juda past sifatli / qiyshiq skanerlar va qo'lyozmalar** | `Tesseract OCR` toza skanerlarda yaxshi ishlaydi, lekin qiyshiq, soyali yoki qo'lyozma sahifalarda xatolik qilishi mumkin. | OCR'dan oldin tasvirni tekislash/shovqin tozalash (`OpenCV deskew + adaptive threshold`) yoki VLM-asosli OCR (`PaddleOCR` / `Surya`) qo'shish. |
| **2. Grafiklar, chizmalar va murakkab matematik formulalar** | Jadval ekstraktori matnli jadvallarni Markdown qiladi, ammo rasm ko'rinishidagi diagramma va formulalar ma'nosi to'liq chiqmaydi. | Multimodallik (`Docling` formula parseri yoki lokal Vision-Language model orqali diagrammalarga matnli tavsif yaratish). |
| **3. Tor soha o'zbekcha terminlari (tibbiyot, muhandislik, soliq kodeksi)** | Umumiy ko'p tilli `e5-base` va `mmarco` reranker modellari tor o'zbekcha soha ma'lumotlarida alohida o'qitilmagan. | O'zbek tilidagi soha savol-javob juftliklarida embedding va reranker modellarini **LoRA / contrastive fine-tuning** qilish (yoki GPU serverda `BAAI/bge-reranker-v2-m3` ishlatish). |
| **4. Cloud Run bepul rejimida uzoq tanaffusdan keyingi birinchi so'rov** | `min-instances=0` bo'lgani uchun bo'sh turganda konteyner uxlaydi; ONNX INT8 sovuq startni keskin qisqartirgan bo'lsa-da, birinchi so'rov bir necha soniya olishi mumkin. | Production yuklamada Cloud Run'da `--min-instances=1` yoqish va yuklangan PDF'larni doimiy saqlash uchun **Cloud SQL (pgvector) + Cloud Storage (GCS)** ga ulash. |

---

## Loyiha tuzilmasi

```text
hujjat-qidiruv/
├── docker-compose.yml              # PostgreSQL 16 (pgvector) + Django web servisi
├── docker-compose.scale.yml        # Ixtiyoriy Redis + gorizontal Celery workerlar
├── Dockerfile                      # Python 3.12-slim + Tesseract OCR (uzb/uzb_cyrl) + ONNX/CPU PyTorch
├── Dockerfile.cloudrun             # Google Cloud Run (ONNX INT8 + pre-indexed 7 ta Stat.uz PDF)
├── cloudbuild.yaml                 # GCP Cloud Build avtomatik deploy konfiguratsiyasi
├── entrypoint.sh                   # Migratsiya, collectstatic va serverni ishga tushirish
├── requirements.txt                # Python kutubxonalari
├── config/                         # Django sozlamalari, URL va Celery konfiguratsiyasi
├── search_app/
│   ├── models.py                   # Document (session_key, OCR/jadval), DocumentPage, DocumentChunk (page_end)
│   ├── migrations/                 # PostgreSQL + pgvector HNSW migratsiyalari (0001–0003)
│   ├── migrations_sqlite/          # Cloud Run SQLite migratsiyalari (0001–0003)
│   ├── tasks.py                    # Celery asinxron indekslash vazifasi
│   ├── services/
│   │   ├── pdf_extractor.py        # PyMuPDF + Markdown jadval ajratish + Tesseract OCR fallback
│   │   ├── text_processing.py      # O'zbekcha normalizatsiya, chunking, cross-page ko'prik, sinonimlar
│   │   ├── embeddings.py           # Lokal multilingual-e5-base (ONNX INT8 / PyTorch)
│   │   ├── reranker.py             # Ikki bosqichli Cross-Encoder reranker (ONNX INT8)
│   │   ├── indexer.py              # Indekslash quvuri, fon ishchisi va Celery dispetcheri
│   │   ├── search.py               # Standart Gibrid (Noisy-OR) + ixtiyoriy Cross-Encoder qidiruv
│   │   └── highlighter.py          # O'zbekcha o'zak, ma'nodosh, lotin↔kirill va jumla ajratib ko'rsatish
│   ├── views.py                    # Veb-interfeys, sessiya maxfiyligi va JSON API
│   ├── templates/ & static/        # Ko'p tilli interfeys (UZ/EN/RU), Yorug'/Qorong'i/Tizim mavzulari, Cross-Encoder toggle
│   ├── management/commands/        # load_samples.py — sample_docs/ PDF'larini yuklash
│   └── tests/                      # 21 ta unit va integratsiya testi (OCR, jadval, cross-page, reranker, ko'p tilli)
├── sample_docs/                    # 7 ta rasmiy o'zbek tilidagi PDF hujjat
└── docs/screenshots/               # Haqiqiy brauzer skrinshotlari
```
