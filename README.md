# HujjatQidiruv — O'zbek tilidagi PDF hujjatlar ichidan ma'no bo'yicha qidiruv

**HujjatQidiruv** — o'zbek tilida yozilgan PDF kitob, nizom va qo'llanmalar ichidan **so'zma-so'z moslikka bog'lanmagan holda, ma'no (semantika) bo'yicha** eng yaqin 10 ta joyni (fayl nomi, sahifa raqami, matn parchasi va o'xshashlik foizi bilan) topib beruvchi Django veb-ilovasi.

Ilova **to'liq ochiq manbali (open-source)** model va kutubxonalarga tayanadi — **hech qanday pullik API kaliti talab qilinmaydi** va barcha hujjatlar serverning o'zida lokal qayta ishlanadi.

**Jonli demo (Google Cloud Run):** https://hujjat-qidiruv-p24olx43ea-as.a.run.app

![Asosiy sahifa va yuklangan hujjatlar ro'yxati](docs/screenshots/00_asosiy_sahifa_va_hujjatlar.png)

---

## 1. Ishga tushirish yo'riqnomasi

Loyiha Linux serverda (shuningdek macOS/Windows'da) Python kutubxonalari yoki PostgreSQL'ni qo'lda o'rnatmasdan, **Docker Compose** orqali bir-ikki buyruq bilan ishga tushadi.

### Talablar
- Docker va Docker Compose (`docker compose version`)
- Tavsiya etilgan resurslar: kamida 2 GB RAM (4 GB maqsadga muvofiq) va birinchi ishga tushirishda embedding modelini (`~1.1 GB`) yuklab olish uchun internet aloqasi. Model Docker volume (`model_cache`) ichida saqlanadi, shuning uchun keyingi ishga tushirishlarda qayta yuklanmaydi.

### Ishga tushirish (1 buyruq)

```bash
git clone https://github.com/husanboymurodov/hujjat-qidiruv.git
cd hujjat-qidiruv
docker compose up --build -d
```

Ilova `http://localhost:8000` manzilida ochiladi.

> **Eslatma:** Agar 8000-port band bo'lsa, boshqa portni ko'rsatish mumkin:
> ```bash
> APP_PORT=8088 docker compose up --build -d
> ```

### Tayyor o'zbekcha namuna hujjatlarni yuklash (ixtiyoriy)

Loyiha tarkibida `sample_docs/` papkasida 6 ta o'zbek tilidagi ko'p sahifali PDF qo'llanma (jami 38 sahifa, lotin va kirill yozuvlarida) mavjud. Ularni veb-interfeys orqali yuklashingiz yoki quyidagi bitta buyruq bilan avtomatik indekslashingiz mumkin:

```bash
docker compose exec web python manage.py load_samples
```

### Avtomatik testlarni ishga tushirish

```bash
docker compose exec web python manage.py test
```

### To'xtatish

```bash
docker compose down
# Ma'lumotlar bazasi va yuklangan fayllarni ham tozalash uchun:
docker compose down -v
```

---

## 2. Tanlangan yondashuv va arxitektura (nima uchun aynan shu yechim?)

```
PDF fayl ──► PyMuPDF (sahifama-sahifa matn + header/footer tozalash)
         ──► O'zbekcha matn normalizatsiyasi (apostrof, bo'g'in ko'chirish)
         ──► Sahifa kesimida ustma-ust tushuvchi bo'laklash (135 so'z, 30 so'z overlap)
         ──► intfloat/multilingual-e5-base (768 o'lchamli lokal vektor)
         ──► PostgreSQL 16 + pgvector (HNSW kosinus indeksi) + pg_trgm
```

### 2.1. Embedding modeli tanlovi (empirik taqqoslash)

O'zbek tilidagi parafrazali so'rovlarda eng yaxshi sifat/tezlik muvozanatini topish uchun uchta ochiq manbali ko'p tilli modelni aynan o'zbekcha hujjatlarimizda CPU muhitida sinab ko'rdik:

| Model | Og'irligi | 39 bo'lakni kodlash (CPU) | Top-1 aniqlik (6 so'rov) | Xulosa |
|---|---:|---:|---:|---|
| `Qwen/Qwen3-Embedding-0.6B` | 1.19 GB | 38.6 s | 2 / 6 | O'zbek tilida aniqligi pastroq va CPU'da sekin |
| `intfloat/multilingual-e5-large-instruct` | 1.12 GB | 52.4 s | 4 / 6 | Sifati yaxshi, ammo 100 sahifali PDF'da CPU'da 3+ daqiqa oladi |
| **`intfloat/multilingual-e5-base`** | **1.11 GB** | **~4.5 s** | **4 / 6 → 5 / 6\*** | **CPU'da 10 baravar tez, o'zbekcha lotin va kirillni qo'llaydi** |

*\*O'zbekcha umumiy sinonim-boyitish qatlami qo'shilgandan keyin (pastga qarang) Top-1 aniqlik 5/6 (kengaytirilgan 8 ta so'rovda 7/8 Top-1 va 8/8 Top-3) ga yetdi.*

**Nima uchun `intfloat/multilingual-e5-base` tanlandi?**
- O'qitilish tarkibida **o'zbek tili (`uz`)** ham lotin, ham kirill yozuvlarida mavjud.
- **Asimmetrik qidiruvni** (`query:` va `passage:` prefikslari) qo'llab-quvvatlaydi — qisqa foydalanuvchi savoli bilan uzun hujjat parchasi o'rtasidagi moslikni aniqroq baholaydi.
- CPU'da juda tez ishlaydi: 38 sahifali 6 ta PDF hujjat ~5 soniyada, 100 sahifali kitob ~15–20 soniyada to'liq indekslanadi.
- Docker ichida faqat CPU-versiyali PyTorch (`--index-url https://download.pytorch.org/whl/cpu`) o'rnatilgani uchun obraz hajmi ortiqcha 2.5 GB CUDA kutubxonalarisiz ixcham saqlanadi.

### 2.2. O'zbek tili uchun maxsus ishlov berish

1. **Apostrof va PDF artefaktlarini normalizatsiya qilish:** O'zbek tilidagi PDF fayllarda `oʻ`, `gʻ`, `maʼlumot` kabi so'zlarda 8 xil apostrof belgisi (`` ` ´ ’ ‘ ʼ ʻ ʹ ′ ``) uchraydi. Ularni yagona shaklga keltirish hamda qator oxirida bo'g'in ko'chirish chiziqchalarini (`hisob-\nlanadi` → `hisoblanadi`) tiklash tokenizer sifatini sezilarli oshiradi.
2. **Takrorlanuvchi sarlavha va kolontitullarni tozalash:** Kitob sahifalarining yuqori/pastki qismida 40%+ sahifada takrorlanuvchi matnlar va alohida sahifa raqamlari avtomatik olib tashlanadi, shunda ular vektor ma'nosini buzmaydi.
3. **Umumiy o'zbekcha sinonim-boyitish qatlami:** Tajriba davomida XLM-RoBERTa asosidagi modellar o'zbekcha *"ish haqi"* iborasini *"ish"* + *"huquq"* subwordlari bilan aralashtirib, *"maosh"* so'zidan uzoqlashtirishini aniqladik. Shuning uchun qidiruv vaqtida umumiy o'zbekcha rasmiy/so'zlashuv sinonimlari (masalan, *ish haqi ↔ maosh/oylik to'lov*, *dam olish ↔ ta'til*, *parol ↔ maxfiy kalit*, *shartnoma ↔ bitim/kelishuv*) mos kelsa, asl so'rov vektori (55%) va sinonim-boyitilgan so'rov vektori (45%) birlashtirilib birlik vektorga keltiriladi. Moslik bo'lmagan so'rovlarda 100% sof asl vektor ishlatiladi.

### 2.3. Sahifa kesimida bo'laklash (Chunking) va dublikatlarni cheklash

- Har bir sahifa alohida bo'laklanadi — bu har bir natija uchun **100% aniq sahifa raqamini** kafolatlaydi.
- Maqsadli bo'lak hajmi: **~135 so'z** (~220–300 token — modelning 512 tokenlik chegarasidan oshmaydi), qo'shni bo'laklar o'rtasida **30 so'zlik ustma-ust tushish (overlap)** bor.
- Top-10 natijalarni shakllantirishda bir xil `(hujjat, sahifa)` juftligidan eng yuqori ball olgan parcha birinchi o'ringa olinadi, natijada bitta sahifaning o'xshash bo'laklari qolgan foydali sahifalarni siqib chiqarmaydi.

### 2.4. Ma'lumotlar bazasi va fon rejimida indekslash

- **PostgreSQL 16 + `pgvector` (`HNSW` kosinus indeksi) + `pg_trgm`:** Hujjat metama'lumotlari, to'liq sahifa matnlari va 768-o'lchamli vektorlar yagona tranzaksion ma'lumotlar bazasida saqlanadi.
- **Xotira tejamkor fon ishchisi (Background Worker):** Gunicorn bitta jarayon (`--workers 1 --threads 4`) sifatida ishlaydi va ichki daemon thread PostgreSQL'dan `SELECT ... FOR UPDATE SKIP LOCKED` orqali navbatdagi PDF'ni olib indekslaydi. Shu tariqa embedding modeli RAM'ga **faqat bir marta** yuklanadi, katta PDF yuklash HTTP so'rovini bloklamaydi, foydalanuvchi esa brauzerda jonli holat (`Kutilmoqda` → `Qayta ishlanmoqda (12/45 sahifa)` → `Qidiruvga tayyor`)ni ko'rib turadi.

### 2.5. Qo'shimcha qulayliklar
- **Aloqador so'zlar va ma'nodosh iboralarni ajratib ko'rsatish (Highlighting):** Natija parchalarida hamda to'liq sahifa modalida so'rovdagi so'z o'zaklari (sariq), ma'nodosh o'zbekcha sinonimlar — jumladan lotin↔kirill va `q→g'` tovush almashinuvi bilan (yashil), so'z mosligi bo'lmagan sof parafraza holatlarida esa semantik jihatdan eng yaqin jumla (ko'k) avtomatik ajratib ko'rsatiladi.
- **To'liq sahifani ko'rish modali:** Har bir natijada topilgan parchani sahifaning to'liq konteksti ichida belgilangan (highlight) holda ko'rish mumkin.
- **PDF'ni to'g'ridan-to'g'ri kerakli sahifada ochish:** `PDF da ochish (N-sahifa) ↗` havolasi faylni brauzerda `#page=N` orqali ochadi.
- **Hujjat bo'yicha filtr va Gibrid rejim:** Barcha hujjatlar yoki bitta PDF ichidan qidirish, shuningdek aniq modda raqamlari / qisqartmalar (`QQS`, `JShDS`, `245-modda`) uchun **Gibrid (Ma'no + kalit so'z)** rejimiga o'tish imkoniyati.
- **Skanerlangan sahifalarni aniqlash va dublikat himoyasi:** Matni bo'sh (skanerlangan) sahifalar haqida ogohlantirish, SHA-256 orqali bir xil faylni qayta yuklashning oldini olish va xatolik yuz berganda *"Qayta urinish"* tugmasi.
- **JSON API:** `/api/search/`, `/api/documents/`, `/api/documents/upload/`, `/api/health/`.

---

## 3. O'xshashlik foizi qanday hisoblanadi?

1. **Kosinus o'xshashligi (Cosine Similarity):**
   So'rov vektori $\mathbf{q}$ va hujjat bo'lagi vektori $\mathbf{d}$ L2-normalizatsiya qilingan ($\|\mathbf{q}\| = \|\mathbf{d}\| = 1$). PostgreSQL `pgvector` kengaytmasi `<=>` operatori orqali kosinus masofasini hisoblaydi:
   $$\text{distance} = 1 - \cos(\mathbf{q}, \mathbf{d}) = 1 - (\mathbf{q} \cdot \mathbf{d})$$
   Bundan xom kosinus o'xshashligi olinadi: $\cos(\mathbf{q}, \mathbf{d}) = 1 - \text{distance}$.

2. **Nima uchun kalibrlash (contrast rescaling) qo'llaniladi?**
   Kontrastiv (InfoNCE, $\tau = 0.01$) usulda o'qitilgan `multilingual-e5` modellarida vektorlar tor konus ichida joylashadi (*embedding anisotropy*):
   - Mutlaqo aloqasiz o'zbekcha matnlar odatda $\cos \approx 0.70\text{–}0.73$ atrofida chiqadi;
   - Kuchli ma'nodosh natijalar esa $\cos \approx 0.81\text{–}0.87$ oralig'ida bo'ladi.

   Agar $\cos \times 100\%$ to'g'ridan-to'g'ri ko'rsatilsa, aloqasiz parcha ham foydalanuvchiga `73%` o'xshashdek tuyulib chalg'itadi. Shu bois biz empirik o'lchangan $[c_{\min}, c_{\max}] = [0.73, 0.87]$ oralig'ini $[0\%, 100\%]$ ga chiziqli o'tkazamiz:

   $$\text{O'xshashlik (\%)} = \text{clamp}\!\left(\frac{\cos(\mathbf{q}, \mathbf{d}) - 0.73}{0.87 - 0.73} \times 100,\ 0,\ 100\right)$$

   - Bu chiziqli almashtirish **natijalar tartibini (ranking) mutlaqo o'zgartirmaydi** (monoton o'suvchi funksiya).
   - Shaffoflik uchun har bir natija kartochkasining o'ng pastki burchagida xom kosinus qiymati (`cos: 0.8530`) ham ko'rsatib turiladi.

3. **Gibrid rejimda (ixtiyoriy):**
   $$\text{Yakuniy ball} = 0.80 \times \text{Semantik (\%)} + 0.20 \times \text{Leksik (\%)}$$
   Bu yerda leksik ball PostgreSQL `pg_trgm` (`TrigramWordSimilarity`) va o'zbekcha o'zak-prefiks mosligi maksimali sifatida hisoblanadi.

---

## 4. Sinov natijalari (6 ta o'zbekcha so'rov va skrinshotlar)

Sinov uchun `sample_docs/` papkasidagi 6 ta o'zbek tilidagi PDF hujjat (jami 38 sahifa, 39 bo'lak) yuklanib indekslangan:
- `mehnat_munosabatlari_qollanmasi.pdf` (8 sahifa)
- `soliq_va_buxgalteriya_asoslari.pdf` (7 sahifa)
- `axborot_xavfsizligi_nizomi.pdf` (6 sahifa)
- `shartnoma_huquqi_qollanma.pdf` (6 sahifa)
- `korporativ_boshqaruv_va_kadrlar.pdf` (6 sahifa)
- `raqamli_xizmatlar_va_elektron_hujjat.pdf` (5 sahifa, 5-sahifa kirill yozuvida)

### 4.1. So'rov: *"ish haqi qanday hisoblanadi"*
> **Maqsad:** Matnda `"ish haqi"` so'zi bo'lmasa ham, mehnatga haq to'lash shartlari va **"Maoshni hisoblash tartibi"** yozilgan sahifalarni topish.
- **Natija:** 1-o'rinda `mehnat_munosabatlari_qollanmasi.pdf` (1-sahifa, **77,2%** — mehnatga haq to'lash shartlari), 2-o'rinda 3-sahifa (**76,5%** — o'rtacha oylik daromad), 3-o'rinda 2-sahifa (**71,2%** — *"2-bob. Maoshni hisoblash tartibi va rag'batlantirish tizimi"*).

![So'rov 1: ish haqi qanday hisoblanadi](docs/screenshots/01_ish_haqi.png)

### 4.2. So'rov: *"yillik dam olish kunlari muddati necha kun"*
> **Maqsad:** *"dam olish kunlari"* deb qidirilganda *"yillik asosiy mehnat ta'tili — 21 kalendar kuni"* yozilgan sahifani topish.
- **Natija:** **#1** `mehnat_munosabatlari_qollanmasi.pdf`, **3-sahifa** (**87,9%**, `cos: 0.8530`) — aniq kerakli bob birinchi o'rinda.

![So'rov 2: yillik dam olish kunlari muddati necha kun](docs/screenshots/02_dam_olish_tatili.png)

### 4.3. So'rov: *"parol xavfsizligi qoidalari"*
> **Maqsad:** Matnda `"parol"` so'zi ishlatilmagan, uning o'rniga *"maxfiy kirish kombinatsiyasi / kirish kaliti / 2FA"* deb yozilgan bo'limni topish.
- **Natija:** **#1** `axborot_xavfsizligi_nizomi.pdf`, **2-sahifa** (**82,1%**, `cos: 0.8450`) — *"2-bob. Kirish kalitlari va ikki bosqichli autentifikatsiya talablari"*.

![So'rov 3: parol xavfsizligi qoidalari](docs/screenshots/03_parol_xavfsizligi.png)

### 4.4. So'rov: *"soliq imtiyozlari kimga beriladi"*
> **Maqsad:** *"imtiyozlar"* so'zi o'rniga matnda *"soliq yengilliklari"* va *"soliqdan ozod etiladi"* deb yozilgan joyni topish.
- **Natija:** **#1** `soliq_va_buxgalteriya_asoslari.pdf`, **2-sahifa** (**76,8%**, `cos: 0.8376`) — *"2-bob. Jismoniy shaxslar daromad solig'i va soliq yengilliklari"*.

![So'rov 4: soliq imtiyozlari kimga beriladi](docs/screenshots/04_soliq_imtiyozlari.png)

### 4.5. So'rov: *"shartnomani bekor qilish tartibi"*
> **Maqsad:** Matnda *"shartnomani bekor qilish"* o'rniga *"Kelishuvni muddatidan oldin tugatish va bir tomonlama rad etish"* deb yozilgan sahifani topish.
- **Natija:** **#1** `shartnoma_huquqi_qollanma.pdf`, **3-sahifa** (**72,6%**, `cos: 0.8317`) — aniq maqsadli bob birinchi o'rinda.

![So'rov 5: shartnomani bekor qilish tartibi](docs/screenshots/05_shartnomani_bekor_qilish.png)

### 4.6. Bonus sinov (Lotin → Kirill yozuvi): *"elektron ariza va shikoyat necha kunda ko'rib chiqiladi"*
> **Maqsad:** O'zbek lotin alifbosida berilgan so'rov orqali kirill alifbosida yozilgan sahifani topish.
- **Natija:** **#1** `raqamli_xizmatlar_va_elektron_hujjat.pdf`, **5-sahifa** (**56,1%**, `cos: 0.8086`) — *"5-боб. Электрон мурожаатларни кўриб чиқиш муддатлари (Кирилл ёзувида)"*.

![So'rov 6: Lotin so'rovi bilan kirill matnini topish](docs/screenshots/06_elektron_murojaat_lotin_kirill.png)

---

## 5. Tizim qaysi holatlarda yaxshi ishlamaydi va uni qanday yaxshilash mumkin?

| Cheklov / muammoli holat | Sababi | Qanday yaxshilash mumkin |
|---|---|---|
| **1. Skanerlangan (rasm ko'rinishidagi) PDF fayllar** | `PyMuPDF` faqat matn qatlami (text layer) mavjud PDF'lardan matn ajratadi; skanerlangan rasm sahifalardan matn chiqmaydi (tizim bu haqda ogohlantirish chiqaradi). | Bo'sh sahifalar aniqlanganda avtomatik OCR (`Tesseract` — `uzb` + `uzb_cyrl` paketlari yoki `PaddleOCR`) quvurini ishga tushirish. |
| **2. Murakkab jadvallar, grafik va formulalar** | Ko'p ustunli moliyaviy jadvallar oddiy matnga aylantirilganda ustun-qator bog'liqligi yo'qolishi mumkin. | Layout-aware parserlar (`Docling`, `pdfplumber` jadval ekstraktori) yordamida jadvallarni Markdown formatida saqlash va alohida indekslash. |
| **3. Kam uchraydigan o'zbekcha tor soha terminlari va parafrazalar** | Umumiy ko'p tilli bi-encoder modellari (XLM-RoBERTa asosli) ingliz/rus tillariga qaraganda o'zbek tilida kamroq ma'lumotda o'qitilgan; shuning uchun ayrim tor kasbiy sinonimlarda (masalan, *"ish haqi"* ↔ *"maosh"*) noaniqlik bo'lishi mumkin. | 1) Ikki bosqichli qidiruv: `pgvector` orqali top-30 nomzodni olib, ko'p tilli **Cross-Encoder reranker** (`BAAI/bge-reranker-v2-m3`) bilan qayta saralash.<br>2) O'zbek tilidagi domen savol-javob juftliklarida embedding modelini **LoRA / contrastive fine-tuning** qilish. |
| **4. Sahifa chegarasida bo'linib qolgan uzun fikrlar** | Aniq sahifa raqamini saqlash uchun bo'laklash har bir sahifa ichida amalga oshiriladi; bitta xatboshi sahifa oxirida boshlanib keyingi sahifada tugasa, kontekst qisman uziladi. | Sahifa chegarasida 20–30 so'zlik *cross-page* bog'lovchi bo'lak yaratib, `sahifa_boshi–sahifa_oxiri` oralig'ini ko'rsatish. |
| **5. Juda katta korpuslar (yuzlab kitoblar) va yuqori yuklama** | Hozirgi arxitektura 6–20 ta hujjat (1000–5000 bo'lak) uchun ixcham va tezkor (bitta jarayonli CPU worker). | Yuklama oshganda indekslashni alohida `Celery + Redis` workerlarga ajratish, modelni **ONNX INT8** formatiga o'tkazish (2–3x tezroq CPU inference) yoki GPU serverdan foydalanish. |

---

## Loyiha tuzilmasi

```text
hujjat-qidiruv/
├── docker-compose.yml              # PostgreSQL 16 (pgvector) + Django web servisi
├── Dockerfile                      # Python 3.12-slim + CPU PyTorch + Gunicorn
├── entrypoint.sh                   # Migratsiya, collectstatic va serverni ishga tushirish
├── requirements.txt                # Python kutubxonalari
├── config/                         # Django sozlamalari va URL marshrutlari
├── search_app/
│   ├── models.py                   # Document, DocumentPage, DocumentChunk (VectorField + HNSW)
│   ├── services/
│   │   ├── pdf_extractor.py        # PyMuPDF sahifama-sahifa matn ajratish
│   │   ├── text_processing.py      # O'zbekcha normalizatsiya, header tozalash, chunking, sinonimlar
│   │   ├── embeddings.py           # Lokal multilingual-e5-base va o'xshashlik kalibratsiyasi
│   │   ├── indexer.py              # Indekslash quvuri va PostgreSQL-asosli fon ishchisi
│   │   └── search.py               # pgvector semantik va gibrid qidiruv
│   ├── views.py                    # Veb-interfeys va JSON API endpointlari
│   ├── templates/ & static/        # O'zbek tilidagi zamonaviy interfeys
│   ├── management/commands/        # load_samples.py — namuna hujjatlarni yuklash buyrug'i
│   └── tests/                      # Unit va integratsiya testlari
├── scripts/generate_sample_pdfs.py # O'zbekcha namuna PDF hujjatlar generatori
├── sample_docs/                    # 6 ta tayyor o'zbek tilidagi PDF qo'llanma
└── docs/screenshots/               # Haqiqiy brauzer skrinshotlari
```
