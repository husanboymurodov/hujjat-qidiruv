# HujjatQidiruv — O'zbek tilidagi PDF hujjatlar ichidan ma'no va kalit so'z bo'yicha qidiruv

**HujjatQidiruv** — o'zbek tilida yozilgan PDF qonun, qaror, nizom va qo'llanmalar ichidan **ham ma'no (semantika), ham kalit so'zlar** bo'yicha eng yaqin 10 ta joyni (fayl nomi, sahifa raqami, ajratib ko'rsatilgan matn parchasi va o'xshashlik foizi bilan) topib beruvchi Django veb-ilovasi.

Ilova **to'liq ochiq manbali (open-source)** model va kutubxonalarga tayanadi — **hech qanday pullik API kaliti talab qilinmaydi** va barcha hujjatlar serverning o'zida lokal qayta ishlanadi.

**Jonli demo (Google Cloud Run):** https://hujjat-qidiruv-p24olx43ea-as.a.run.app

![Asosiy sahifa va yuklangan hujjatlar ro'yxati](docs/screenshots/00_asosiy_sahifa_va_hujjatlar.png)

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
- **Agar 8000-port band bo'lsa**, `APP_PORT` orqali boshqa port belgilashingiz mumkin (masalan, `8088`):
  ```bash
  APP_PORT=8088 docker compose up --build -d
  ```
  Bu holda ilova **`http://localhost:8088`** manzilida ochiladi.
- Server loglarini real vaqtda kuzatish uchun:
  ```bash
  docker compose logs -f web
  ```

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
PDF fayl ──► PyMuPDF (sahifama-sahifa matn + kolontitullarni tozalash)
         ──► O'zbekcha matn normalizatsiyasi (apostrof, bo'g'in ko'chirish, shovqin filtri)
         ──► Sahifa kesimida ustma-ust tushuvchi bo'laklash (135 so'z, 30 so'z overlap)
         ──► intfloat/multilingual-e5-base (768 o'lchamli lokal vektor)
         ──► PostgreSQL 16 + pgvector (HNSW kosinus indeksi) [Cloud Run'da SQLite + NumPy]
         ──► Standart Gibrid Qidiruv: Semantik kanal + Mustaqil Leksik kanal (Noisy-OR)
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

### 2.4. Ma'lumotlar bazasi va fon indekslash

- **Linux / Docker Compose (default, `DB_BACKEND=postgres`):** **PostgreSQL 16 + `pgvector` (`HNSW` kosinus indeksi) + `pg_trgm`**.
- **Google Cloud Run jonli demo (`DB_BACKEND=sqlite`):** **SQLite + NumPy** aniq kosinus hisoblash (tashqi DB serverisiz, `0$/oy` bo'sh turganda, 7 ta rasmiy PDF oldindan indekslangan holda ishga tushadi).
- **Fon ishchisi (Background Worker):** Gunicorn bitta jarayon (`--workers 1 --threads 4`) sifatida ishlaydi, embedding modeli RAM'ga faqat bir marta yuklanadi, PDF indekslash esa HTTP so'rovini bloklamaydi va UI'da jonli progress (`Kutilmoqda` → `Qayta ishlanmoqda (X/Y sahifa)` → `Qidiruvga tayyor`) ko'rinib turadi.

### 2.5. Qo'shimcha qulayliklar
- **Har bir brauzer sessiyasi uchun alohida maxfiylik (Session Isolation):** Login talab qilmagan holda har bir foydalanuvchiga noyob Django `session_key` beriladi. Foydalanuvchi yuklagan PDF'lar faqat uning o'z sessiyasida ko'rinadi va qidiriladi; boshqa tashrif buyuruvchilar ularni ko'ra olmaydi yoki o'chira olmaydi (`404`). Umumiy namuna fayllar o'chirilsa, faqat o'sha sessiyada yashiriladi (`hidden_sample_ids`).
- **Aloqador so'zlar va ma'nodosh iboralarni ajratib ko'rsatish (Highlighting):** Natija parchalarida va to'liq sahifa modalida so'rovdagi so'z o'zaklari (sariq), ma'nodosh o'zbekcha sinonimlar — lotin↔kirill va `q→g'` almashinuvi bilan (yashil), so'z mosligi bo'lmagan sof parafraza holatlarida esa semantik jihatdan eng yaqin jumla (ko'k) ajratib ko'rsatiladi.
- **To'liq sahifani ko'rish modali va PDF'ni aniq sahifada ochish:** `PDF da ochish (N-sahifa) ↗` havolasi faylni brauzerda `#page=N` da ochadi.
- **Hujjat bo'yicha filtr, skanerlangan sahifa ogohlantirishi, SHA-256 dublikat himoyasi va JSON API** (`/api/search/`, `/api/documents/`, `/api/documents/upload/`, `/api/health/`).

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

Sinov uchun `sample_docs/` papkasidagi 7 ta rasmiy o'zbek tilidagi PDF hujjat (jami **189 sahifa**, **579 bo'lak**) indekslangan:
- `O‘RQ-707 11.08.2021.pdf` — *«Rasmiy statistika to'g'risida»gi Qonun* (13 sahifa)
- `PF-190 10.09.2026.pdf` (57 sahifa)
- `PF-27 24.02.2025.pdf` (27 sahifa)
- `PQ-75 24.02.2025.pdf` (35 sahifa)
- `jamoa-shartnomasi_p12846.pdf` — *Jamoa shartnomasi* (43 sahifa)
- `kiyinish-etikasi_p63727.pdf` — *Kiyinish etikasi talablari* (4 sahifa)
- `odob-axloq-qoidalari_p15399.pdf` — *Odob-axloq qoidalari* (10 sahifa)

### 4.1. So'rov: *"ish haqi qanday hisoblanadi"*
- **Natija:** **#1** `jamoa-shartnomasi_p12846.pdf`, **16-sahifa** (**95,7%**, `cos: 0.8484`) — xodimning saqlanib qoladigan ish haqi va mehnatga haq to'lash qoidalari; **#2** 17-sahifa (**95,2%**).

![So'rov 1: ish haqi qanday hisoblanadi](docs/screenshots/01_ish_haqi.png)

### 4.2. So'rov: *"soqolni"* (kam uchraydigan aniq kalit so'z)
- **Natija:** **#1** `kiyinish-etikasi_p63727.pdf`, **2-sahifa** (**82,2%**, `leksik: 100,0%`) — *"shuningdek **soqolni** o'stirgan holda ishga kelish mumkin emas"* jumlasi 579 ta bo'lak ichidan 1-o'rinda topilib, so'z sariq rangda ajratib ko'rsatilgan.

![So'rov 2: soqolni](docs/screenshots/02_soqolni_kiyinish_etikasi.png)

### 4.3. So'rov: *"rasmiy statistika ma'lumotlari maxfiyligi"*
- **Natija:** **#1** `O‘RQ-707 11.08.2021.pdf`, **10-sahifa** (**96,6%**, `cos: 0.8530`) — maxfiy ma'lumotlardan foydalanish va rasmiy statistika maxfiyligi qoidalari.

![So'rov 3: rasmiy statistika ma'lumotlari maxfiyligi](docs/screenshots/03_statistika_maxfiyligi.png)

### 4.4. So'rov: *"odob axloq qoidalari manfaatlar to'qnashuvi"*
- **Natija:** **#1** `odob-axloq-qoidalari_p15399.pdf`, **9-sahifa** (**90,2%**, `cos: 0.8210`) — manfaatlar to'qnashuvini oldini olish va bartaraf etish tartibi.

![So'rov 4: odob axloq qoidalari manfaatlar to'qnashuvi](docs/screenshots/04_odob_axloq_manfaatlar.png)

### 4.5. So'rov: *"yillik dam olish kunlari muddati"* (ma'noviy parafraza → *"mehnat ta'tili"*)
- **Natija:** **#1** `jamoa-shartnomasi_p12846.pdf`, **13-sahifa** (**89,8%**, `cos: 0.8374`) — *"dam olish kuni"* (sariq) va ma'nodosh *"mehnat ta'tili / ta'tillar — 27 kalendar kundan iborat"* (yashil) birgalikda ajratib ko'rsatilgan.

![So'rov 5: yillik dam olish kunlari muddati](docs/screenshots/05_dam_olish_tatili.png)

---

## 5. Tizim qaysi holatlarda yaxshi ishlamaydi va uni qanday yaxshilash mumkin?

| Cheklov / muammoli holat | Sababi | Qanday yaxshilash mumkin |
|---|---|---|
| **1. Skanerlangan (rasm ko'rinishidagi) PDF fayllar** | `PyMuPDF` faqat matn qatlami (text layer) bor PDF'lardan matn ajratadi; skanerlangan sahifalar bo'sh chiqadi (tizim bu haqda ogohlantirish chiqaradi). | Bo'sh sahifalar aniqlanganda avtomatik OCR (`Tesseract uzb/uzb_cyrl` yoki `PaddleOCR`) quvurini ishga tushirish. |
| **2. Murakkab jadvallar, grafik va formulalar** | Ko'p ustunli jadvallar oddiy matnga o'tganda ustun-qator bog'liqligi qisman buzilishi mumkin. | Layout-aware parserlar (`Docling`, `pdfplumber` jadval ekstraktori) yordamida jadvallarni Markdown formatida ajratib indekslash. |
| **3. Tor soha o'zbekcha parafrazalari va murakkab savollar** | Umumiy ko'p tilli bi-encoder modellari ingliz/rus tillariga nisbatan o'zbek tilida kamroq korpusda o'qitilgan. | 1) Ikki bosqichli qidiruv: top-30 nomzodni **Cross-Encoder reranker** (`BAAI/bge-reranker-v2-m3`) bilan qayta saralash.<br>2) O'zbek tilidagi domen savol-javob juftliklarida modelni **LoRA / contrastive fine-tuning** qilish. |
| **4. Sahifa chegarasida bo'linib qolgan uzun fikrlar** | Aniq sahifa raqamini saqlash uchun bo'laklash sahifa kesimida qilinadi. | Sahifa chegarasida 20–30 so'zlik *cross-page* bog'lovchi bo'lak yaratib, `sahifa_boshi–sahifa_oxiri` oralig'ini ko'rsatish. |
| **5. Juda katta korpuslar (yuzlab kitoblar) va yuqori yuklama** | Hozirgi arxitektura 5–20 ta hujjat uchun yengil bitta jarayonli CPU worker bilan ishlaydi. | Indekslashni `Celery + Redis` workerlarga ajratish, modelni **ONNX INT8** formatiga o'tkazish (2–3x tezroq CPU) yoki GPU server ishlatish. |

---

## Loyiha tuzilmasi

```text
hujjat-qidiruv/
├── docker-compose.yml              # PostgreSQL 16 (pgvector) + Django web servisi
├── Dockerfile                      # Python 3.12-slim + CPU PyTorch + Gunicorn
├── Dockerfile.cloudrun             # Google Cloud Run (SQLite + pre-indexed sample PDFs)
├── cloudbuild.yaml                 # GCP Cloud Build avtomatik deploy konfiguratsiyasi
├── entrypoint.sh                   # Migratsiya, collectstatic va serverni ishga tushirish
├── requirements.txt                # Python kutubxonalari
├── config/                         # Django sozlamalari va URL marshrutlari
├── search_app/
│   ├── models.py                   # Document (session_key + is_sample), DocumentPage, DocumentChunk
│   ├── migrations/                 # PostgreSQL + pgvector HNSW migratsiyalari
│   ├── migrations_sqlite/          # Cloud Run SQLite migratsiyalari
│   ├── services/
│   │   ├── pdf_extractor.py        # PyMuPDF sahifama-sahifa matn ajratish
│   │   ├── text_processing.py      # O'zbekcha normalizatsiya, header/shovqin tozalash, chunking, sinonimlar
│   │   ├── embeddings.py           # Lokal multilingual-e5-base va kosinus kalibratsiyasi
│   │   ├── indexer.py              # Indekslash quvuri va fon ishchisi
│   │   ├── search.py               # Standart Gibrid (Dense + Leksik Noisy-OR) va Semantik qidiruv
│   │   └── highlighter.py          # O'zbekcha o'zak, ma'nodosh, lotin↔kirill va jumla ajratib ko'rsatish
│   ├── views.py                    # Veb-interfeys, sessiya maxfiyligi va JSON API
│   ├── templates/ & static/        # O'zbek tilidagi interfeys (drag-and-drop, jonli progress, modal)
│   ├── management/commands/        # load_samples.py — sample_docs/ PDF'larini yuklash
│   └── tests/                      # 16 ta unit va integratsiya testi (Postgres & SQLite)
├── sample_docs/                    # 7 ta rasmiy o'zbek tilidagi PDF hujjat
└── docs/screenshots/               # Haqiqiy brauzer skrinshotlari
```
