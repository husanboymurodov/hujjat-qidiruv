(() => {
    const searchForm = document.getElementById("searchForm");
    const searchInput = document.getElementById("searchInput");
    const searchBtn = document.getElementById("searchBtn");
    const docFilter = document.getElementById("docFilter");
    const modeSelect = document.getElementById("modeSelect");
    const rerankToggle = document.getElementById("rerankToggle");

    const resultsSection = document.getElementById("resultsSection");
    const resultsMeta = document.getElementById("resultsMeta");
    const resultsList = document.getElementById("resultsList");

    const uploadZone = document.getElementById("uploadZone");
    const pdfFileInput = document.getElementById("pdfFileInput");
    const documentsList = document.getElementById("documentsList");
    const alertBox = document.getElementById("alertBox");

    const statReadyDocs = document.getElementById("statReadyDocs");
    const statTotalDocs = document.getElementById("statTotalDocs");
    const statTotalPages = document.getElementById("statTotalPages");
    const statTotalChunks = document.getElementById("statTotalChunks");

    const pageModal = document.getElementById("pageModal");
    const modalBackdrop = document.getElementById("modalBackdrop");
    const modalTitle = document.getElementById("modalTitle");
    const modalSubtitle = document.getElementById("modalSubtitle");
    const modalBody = document.getElementById("modalBody");
    const modalPdfLink = document.getElementById("modalPdfLink");
    const closeModalBtn = document.getElementById("closeModalBtn");
    const closeModalFooterBtn = document.getElementById("closeModalFooterBtn");

    let pollTimer = null;
    let currentLang = "uz";
    let lastSearchData = null;

    // Complete UI localization table (UZ default, EN, RU)
    const UI_STRINGS = {
        uz: {
            pageTitle: "HujjatQidiruv — Hujjatlar ichidan ma'no bo'yicha qidiruv",
            brandSub: "Ko'p tilli PDF semantik qidiruv",
            themeLight: "Yorug' rejim",
            themeSystem: "Tizim rejimi (avto)",
            themeDark: "Qorong'i rejim",
            statDocs: "hujjat",
            statDocsTitle: "Qidiruvga tayyor hujjatlar soni",
            statPages: "sahifa",
            statChunks: "bo'lak",
            heroTitle: "Hujjatlar ichidan ma'no bo'yicha qidiring",
            heroSubtitle: "Istalgan tilda (o'zbek, ingliz, rus va b.) so'z, ibora yoki savol yozing — tizim matnda aynan shu so'zlar bo'lmasa ham, ma'no va kalit so'z jihatidan eng yaqin 10 ta joyni topadi.",
            placeholder: "Masalan: ish haqi qanday hisoblanadi / how is salary calculated...",
            searchBtn: "Qidirish",
            searchingBtn: "Qidirilmoqda...",
            docFilterLabel: "Hujjat bo'yicha filtr:",
            allDocsOption: "Barcha tayyor hujjatlar",
            modeLabel: "Qidiruv rejimi:",
            modeHybrid: "Gibrid (Ma'no + kalit so'z)",
            modeSemantic: "Faqat ma'no bo'yicha (Semantik)",
            modeHybridShort: "Gibrid rejim",
            modeSemanticShort: "Semantik rejim",
            rerankLabel: "Chuqur qayta saralash (Cross-Encoder)",
            examplesLabel: "Namuna so'rovlar:",
            resultsTitle: "Qidiruv natijalari",
            legendDirect: "So'rovdagi so'z",
            legendRelated: "Ma'nodosh so'z",
            legendSentence: "Eng yaqin jumla",
            simLabel: "O'xshashlik",
            rawCosTooltip: "Xom kosinus o'xshashligi",
            lexicalLabel: "leksik",
            viewFullPage: "To'liq sahifani ko'rish",
            openInPdf: (p) => `PDF da ochish (${p}-sahifa) ↗`,
            pageLabel: (start, end) => (end > start ? `${start}–${end}-sahifa` : `${start}-sahifa`),
            resultsMeta: (q, n, docs, chunks, ms, mode, reranked) =>
                `"${escapeHtml(q)}" so'rovi bo'yicha <strong>${n}</strong> ta eng yaqin natija · ${docs} ta hujjat (${chunks} bo'lak) ichidan ${ms} ms da topildi (${mode}${reranked ? " + Cross-Encoder" : ""})`,
            emptyResults: 'Natija topilmadi. Avval kamida bitta PDF hujjat yuklang va uning "Qidiruvga tayyor" holatiga o\'tishini kuting.',
            docsTitle: "Yuklangan hujjatlar",
            docsSubtitle: "PDF formatidagi kitob va qo'llanmalarni yuklang (maksimal 50 MB). Har bir brauzer sessiyasi alohida — yuklagan fayllaringiz faqat sizga ko'rinadi.",
            uploadDrop: "PDF fayllarni shu yerga tashlang",
            uploadOr: "yoki",
            uploadPick: "kompyuterdan tanlang",
            uploadHint: "Bir vaqtning o'zida bir nechta PDF fayl yuklash mumkin (skanerlangan PDF'lar avtomatik OCR qilinadi)",
            emptyDocs: "Hozircha birorta ham PDF hujjat yuklanmagan. Qidiruvni boshlash uchun yuqoridan PDF fayl yuklang.",
            deleteBtn: "O'chirish",
            retryBtn: "Qayta urinish",
            docPagesOpt: (n) => `${n} sahifa`,
            metaPages: (n) => `· ${n} sahifa`,
            metaChunks: (n) => `· ${n} bo'lak`,
            metaTables: (n) => `· ${n} ta jadval`,
            metaOcr: (n) => `· ${n} sahifa OCR`,
            metaEmpty: (n) => `· ${n} ta matnsiz sahifa`,
            progressPages: (idx, total) => `${idx} / ${total} sahifa`,
            statuses: {
                ready: "Qidiruvga tayyor",
                processing: "Indekslanmoqda...",
                pending: "Navbatda",
                error: "Xatolik",
            },
            modalDefaultTitle: "Sahifa matni",
            modalPageTitle: (fn, p) => `${fn} — ${p}-sahifa`,
            modalPageSub: (pages, words) => `Jami ${pages} sahifa · ${words} ta so'z`,
            modalOpenPdf: "PDF faylda ochish ↗",
            modalClose: "Yopish",
            loading: "Yuklanmoqda...",
            loadingPage: "Sahifa matni yuklanmoqda...",
            pageLoadFailed: "Sahifa matnini yuklab bo'lmadi.",
            pageNetworkError: "Sahifani yuklashda tarmoq xatoligi yuz berdi.",
            pageEmptyText: "(Sahifada matn topilmadi)",
            footerTagline: "HujjatQidiruv · Ochiq manbali lokal semantik qidiruv tizimi",
            footerModel: "Model",
            errEmptyQuery: "Qidiruv so'rovini kiriting.",
            errSearchFailed: "Qidiruvda xatolik yuz berdi.",
            errConnection: "Server bilan aloqa uzildi. Qayta urinib ko'ring.",
            alertUploading: (n) => `${n} ta fayl yuklanmoqda...`,
            alertUploadServerErr: (status) => `Yuklashda server xatoligi (${status}). Sahifani yangilab qayta urinib ko'ring.`,
            alertUploaded: (n) => `${n} ta PDF yuklandi va indekslash navbatiga qo'yildi.`,
            alertWarningPrefix: "Ogohlantirish",
            alertUploadHttpErr: (status) => `Yuklash amalga oshmadi (HTTP ${status}).`,
            alertUploadNetErr: "Faylni yuklashda tarmoq xatoligi yuz berdi.",
            confirmDelete: (fn) => `"${fn}" hujjatini va uning barcha indeks ma'lumotlarini o'chirishni tasdiqlaysizmi?`,
            alertDeleteErr: "Hujjatni o'chirishda xatolik yuz berdi.",
            alertDeleted: (fn) => `"${fn}" o'chirildi.`,
            alertDeleteNetErr: "O'chirishda tarmoq xatoligi yuz berdi.",
            alertReindexed: "Hujjat qayta indekslash navbatiga qo'yildi.",
            alertReindexErr: "Qayta urinishda xatolik yuz berdi.",
        },
        en: {
            pageTitle: "HujjatQidiruv — Multilingual Semantic PDF Search",
            brandSub: "Multilingual PDF semantic search",
            themeLight: "Light mode",
            themeSystem: "System theme (auto)",
            themeDark: "Dark mode",
            statDocs: "docs",
            statDocsTitle: "Ready documents indexed for search",
            statPages: "pages",
            statChunks: "chunks",
            heroTitle: "Search inside documents by meaning — in any language",
            heroSubtitle: "Type a word, phrase, or question in Uzbek, English, Russian, or 100+ languages — the system finds the 10 closest passages across your PDFs even without exact word overlap.",
            placeholder: "e.g., how is salary calculated / ish haqi qanday hisoblanadi...",
            searchBtn: "Search",
            searchingBtn: "Searching...",
            docFilterLabel: "Document:",
            allDocsOption: "All ready documents",
            modeLabel: "Mode:",
            modeHybrid: "Hybrid (Semantic + Keyword)",
            modeSemantic: "Pure Semantic (Vectors only)",
            modeHybridShort: "Hybrid mode",
            modeSemanticShort: "Semantic mode",
            rerankLabel: "Deep Reranking (Cross-Encoder)",
            examplesLabel: "Try examples:",
            resultsTitle: "Search Results",
            legendDirect: "Query match",
            legendRelated: "Related / cross-lingual",
            legendSentence: "Closest sentence",
            simLabel: "Similarity",
            rawCosTooltip: "Raw cosine similarity",
            lexicalLabel: "lexical",
            viewFullPage: "View full page",
            openInPdf: (p) => `Open in PDF (p. ${p}) ↗`,
            pageLabel: (start, end) => (end > start ? `Pages ${start}–${end}` : `Page ${start}`),
            resultsMeta: (q, n, docs, chunks, ms, mode, reranked) =>
                `Top <strong>${n}</strong> results for "${escapeHtml(q)}" · searched ${docs} docs (${chunks} chunks) in ${ms} ms (${mode}${reranked ? " + Cross-Encoder" : ""})`,
            emptyResults: 'No results found. Upload at least one PDF document and wait until its status becomes "Ready".',
            docsTitle: "Uploaded Documents",
            docsSubtitle: "Upload PDF manuals or books (max 50 MB). Each browser session is private — your uploaded files are visible only to you.",
            uploadDrop: "Drop PDF files here",
            uploadOr: "or",
            uploadPick: "browse computer",
            uploadHint: "Upload multiple PDFs at once (scanned PDFs are automatically processed via OCR)",
            emptyDocs: "No PDF documents uploaded yet. Drop or select a PDF file above to start searching.",
            deleteBtn: "Delete",
            retryBtn: "Retry",
            docPagesOpt: (n) => `${n} pages`,
            metaPages: (n) => `· ${n} pages`,
            metaChunks: (n) => `· ${n} chunks`,
            metaTables: (n) => `· ${n} tables`,
            metaOcr: (n) => `· ${n} OCR pages`,
            metaEmpty: (n) => `· ${n} empty pages`,
            progressPages: (idx, total) => `${idx} / ${total} pages`,
            statuses: {
                ready: "Ready",
                processing: "Indexing...",
                pending: "Queued",
                error: "Error",
            },
            modalDefaultTitle: "Page Content",
            modalPageTitle: (fn, p) => `${fn} — Page ${p}`,
            modalPageSub: (pages, words) => `${pages} pages total · ${words} words`,
            modalOpenPdf: "Open in PDF ↗",
            modalClose: "Close",
            loading: "Loading...",
            loadingPage: "Loading page text...",
            pageLoadFailed: "Failed to load page text.",
            pageNetworkError: "Network error while loading page.",
            pageEmptyText: "(No text found on this page)",
            footerTagline: "HujjatQidiruv · Open-source local semantic search engine",
            footerModel: "Model",
            errEmptyQuery: "Please enter a search query.",
            errSearchFailed: "An error occurred while searching.",
            errConnection: "Connection to server failed. Please try again.",
            alertUploading: (n) => `Uploading ${n} file(s)...`,
            alertUploadServerErr: (status) => `Server error during upload (${status}). Refresh the page and try again.`,
            alertUploaded: (n) => `${n} PDF(s) uploaded and queued for indexing.`,
            alertWarningPrefix: "Warning",
            alertUploadHttpErr: (status) => `Upload failed (HTTP ${status}).`,
            alertUploadNetErr: "Network error while uploading file.",
            confirmDelete: (fn) => `Delete "${fn}" and all of its indexed search data?`,
            alertDeleteErr: "Failed to delete the document.",
            alertDeleted: (fn) => `Deleted "${fn}".`,
            alertDeleteNetErr: "Network error while deleting.",
            alertReindexed: "Document queued for re-indexing.",
            alertReindexErr: "Failed to retry indexing.",
        },
        ru: {
            pageTitle: "HujjatQidiruv — Мультиязычный поиск по смыслу в PDF",
            brandSub: "Поиск по смыслу в PDF",
            themeLight: "Светлая тема",
            themeSystem: "Системная тема (авто)",
            themeDark: "Тёмная тема",
            statDocs: "док.",
            statDocsTitle: "Документов готово к поиску",
            statPages: "стр.",
            statChunks: "фрагм.",
            heroTitle: "Поиск по смыслу в документах на любом языке",
            heroSubtitle: "Введите слово, фразу или вопрос на узбекском, русском, английском или другом языке — система найдёт 10 наиболее близких по смыслу фрагментов.",
            placeholder: "Например: как рассчитывается зарплата / ish haqi qanday hisoblanadi...",
            searchBtn: "Найти",
            searchingBtn: "Поиск...",
            docFilterLabel: "Документ:",
            allDocsOption: "Все готовые документы",
            modeLabel: "Режим:",
            modeHybrid: "Гибридный (Смысл + слова)",
            modeSemantic: "Только по смыслу (Векторы)",
            modeHybridShort: "Гибридный режим",
            modeSemanticShort: "Семантический режим",
            rerankLabel: "Переранжирование (Cross-Encoder)",
            examplesLabel: "Примеры запросов:",
            resultsTitle: "Результаты поиска",
            legendDirect: "Слово запроса",
            legendRelated: "Синоним / перевод",
            legendSentence: "Ближайшее предложение",
            simLabel: "Сходство",
            rawCosTooltip: "Косинусное сходство",
            lexicalLabel: "лексика",
            viewFullPage: "Открыть страницу целиком",
            openInPdf: (p) => `Открыть PDF (стр. ${p}) ↗`,
            pageLabel: (start, end) => (end > start ? `Стр. ${start}–${end}` : `Стр. ${start}`),
            resultsMeta: (q, n, docs, chunks, ms, mode, reranked) =>
                `Найдено <strong>${n}</strong> ближайших фрагментов по запросу «${escapeHtml(q)}» · ${docs} док. (${chunks} фрагм.) за ${ms} мс (${mode}${reranked ? " + Cross-Encoder" : ""})`,
            emptyResults: 'Ничего не найдено. Загрузите хотя бы один PDF-файл и дождитесь статуса «Готов».',
            docsTitle: "Загруженные документы",
            docsSubtitle: "Загрузите PDF-документы (до 50 МБ). Каждая сессия браузера изолирована — ваши файлы видите только вы.",
            uploadDrop: "Перетащите PDF-файлы сюда",
            uploadOr: "или",
            uploadPick: "выберите на компьютере",
            uploadHint: "Можно загрузить несколько PDF сразу (сканы автоматически распознаются через OCR)",
            emptyDocs: "PDF-документы ещё не загружены. Перетащите или выберите файл выше, чтобы начать поиск.",
            deleteBtn: "Удалить",
            retryBtn: "Повторить",
            docPagesOpt: (n) => `${n} стр.`,
            metaPages: (n) => `· ${n} стр.`,
            metaChunks: (n) => `· ${n} фрагм.`,
            metaTables: (n) => `· ${n} табл.`,
            metaOcr: (n) => `· ${n} стр. OCR`,
            metaEmpty: (n) => `· ${n} пустых стр.`,
            progressPages: (idx, total) => `${idx} / ${total} стр.`,
            statuses: {
                ready: "Готов",
                processing: "Индексация...",
                pending: "В очереди",
                error: "Ошибка",
            },
            modalDefaultTitle: "Текст страницы",
            modalPageTitle: (fn, p) => `${fn} — стр. ${p}`,
            modalPageSub: (pages, words) => `Всего ${pages} стр. · ${words} слов`,
            modalOpenPdf: "Открыть PDF ↗",
            modalClose: "Закрыть",
            loading: "Загрузка...",
            loadingPage: "Загрузка текста страницы...",
            pageLoadFailed: "Не удалось загрузить текст страницы.",
            pageNetworkError: "Ошибка сети при загрузке страницы.",
            pageEmptyText: "(На этой странице нет текста)",
            footerTagline: "HujjatQidiruv · Открытая локальная система смыслового поиска",
            footerModel: "Модель",
            errEmptyQuery: "Введите поисковый запрос.",
            errSearchFailed: "Произошла ошибка при поиске.",
            errConnection: "Нет связи с сервером. Попробуйте ещё раз.",
            alertUploading: (n) => `Загрузка файлов (${n})...`,
            alertUploadServerErr: (status) => `Ошибка сервера при загрузке (${status}). Обновите страницу и повторите.`,
            alertUploaded: (n) => `Загружено PDF: ${n}. Поставлено в очередь индексации.`,
            alertWarningPrefix: "Внимание",
            alertUploadHttpErr: (status) => `Не удалось загрузить (HTTP ${status}).`,
            alertUploadNetErr: "Ошибка сети при загрузке файла.",
            confirmDelete: (fn) => `Удалить документ «${fn}» и все его индексные данные?`,
            alertDeleteErr: "Не удалось удалить документ.",
            alertDeleted: (fn) => `Документ «${fn}» удалён.`,
            alertDeleteNetErr: "Ошибка сети при удалении.",
            alertReindexed: "Документ поставлен в очередь на переиндексацию.",
            alertReindexErr: "Не удалось повторить индексацию.",
        },
    };

    function t() {
        return UI_STRINGS[currentLang] || UI_STRINGS.uz;
    }

    function getCookie(name) {
        const value = `; ${document.cookie}`;
        const parts = value.split(`; ${name}=`);
        if (parts.length === 2) {
            return parts.pop().split(";").shift();
        }
        return window.CSRF_TOKEN || "";
    }

    function escapeHtml(str) {
        return String(str)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function formatBytes(bytes) {
        if (!bytes || bytes <= 0) return "0 B";
        const units = ["B", "KB", "MB", "GB"];
        let idx = 0;
        let val = bytes;
        while (val >= 1024 && idx < units.length - 1) {
            val /= 1024;
            idx += 1;
        }
        return `${val.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
    }

    function showAlert(message, type = "info") {
        alertBox.textContent = message;
        alertBox.className = `alert-box alert-${type}`;
        alertBox.classList.remove("hidden");
    }

    function hideAlert() {
        alertBox.classList.add("hidden");
    }

    function updateStats(stats) {
        if (!stats) return;
        statReadyDocs.textContent = stats.ready_documents;
        statTotalDocs.textContent = stats.total_documents;
        statTotalPages.textContent = stats.total_pages;
        statTotalChunks.textContent = stats.total_chunks;
    }

    function localizeExistingDom() {
        const dict = t();

        // Localize document filter dropdown options
        if (docFilter) {
            Array.from(docFilter.options).forEach((opt) => {
                if (!opt.value) {
                    opt.textContent = dict.allDocsOption;
                } else if (opt.dataset.filename && opt.dataset.pages) {
                    opt.textContent = `${opt.dataset.filename} (${dict.docPagesOpt(opt.dataset.pages)})`;
                }
            });
        }

        // Localize document rows (works for both server-rendered and API-rendered rows)
        documentsList.querySelectorAll(".doc-meta-line [data-meta-kind]").forEach((el) => {
            const kind = el.dataset.metaKind;
            const count = el.dataset.count;
            if (kind === "pages") el.textContent = dict.metaPages(count);
            else if (kind === "chunks") el.textContent = dict.metaChunks(count);
            else if (kind === "tables") el.textContent = dict.metaTables(count);
            else if (kind === "ocr") el.textContent = dict.metaOcr(count);
            else if (kind === "empty") el.textContent = dict.metaEmpty(count);
        });

        documentsList.querySelectorAll(".doc-progress-text[data-indexed]").forEach((el) => {
            el.textContent = dict.progressPages(el.dataset.indexed, el.dataset.total || "?");
        });

        documentsList.querySelectorAll(".status-badge[data-status]").forEach((el) => {
            const st = el.dataset.status;
            if (dict.statuses[st]) {
                el.textContent = dict.statuses[st];
            }
        });

        // Localize server-rendered search result badges & links
        resultsList.querySelectorAll(".page-badge[data-page-start]").forEach((el) => {
            const start = Number(el.dataset.pageStart);
            const end = Number(el.dataset.pageEnd || start);
            el.textContent = dict.pageLabel(start, end);
        });

        resultsList.querySelectorAll(".open-pdf-link[data-page]").forEach((el) => {
            el.textContent = dict.openInPdf(el.dataset.page);
        });
    }

    function updateDocFilterOptions(documents) {
        const dict = t();
        const prevValue = docFilter.value;
        const readyDocs = documents.filter((d) => d.status === "ready");
        let html = `<option value="">${escapeHtml(dict.allDocsOption)}</option>`;
        for (const doc of readyDocs) {
            const selected = String(doc.id) === String(prevValue) ? " selected" : "";
            html += `<option value="${doc.id}" data-filename="${escapeHtml(doc.original_filename)}" data-pages="${doc.page_count}"${selected}>${escapeHtml(doc.original_filename)} (${escapeHtml(dict.docPagesOpt(doc.page_count))})</option>`;
        }
        docFilter.innerHTML = html;
    }

    function renderDocuments(documents) {
        const dict = t();
        updateDocFilterOptions(documents);

        if (!documents.length) {
            documentsList.innerHTML = `
                <div class="empty-state">
                    <p data-i18n="emptyDocs">${escapeHtml(dict.emptyDocs)}</p>
                </div>
            `;
            return;
        }

        const rows = documents.map((doc) => {
            const metaParts = [`<span>${formatBytes(doc.file_size)}</span>`];
            if (doc.page_count > 0) {
                metaParts.push(`<span data-meta-kind="pages" data-count="${doc.page_count}">${escapeHtml(dict.metaPages(doc.page_count))}</span>`);
            }
            if (doc.chunk_count > 0) {
                metaParts.push(`<span data-meta-kind="chunks" data-count="${doc.chunk_count}">${escapeHtml(dict.metaChunks(doc.chunk_count))}</span>`);
            }
            if (doc.tables_count > 0 && doc.status === "ready") {
                metaParts.push(`<span data-meta-kind="tables" data-count="${doc.tables_count}">${escapeHtml(dict.metaTables(doc.tables_count))}</span>`);
            }
            if (doc.ocr_pages_count > 0 && doc.status === "ready") {
                metaParts.push(`<span class="ocr-note" data-meta-kind="ocr" data-count="${doc.ocr_pages_count}">${escapeHtml(dict.metaOcr(doc.ocr_pages_count))}</span>`);
            }
            if (doc.empty_pages_count > 0 && doc.status === "ready") {
                metaParts.push(`<span class="warn-note" data-meta-kind="empty" data-count="${doc.empty_pages_count}">${escapeHtml(dict.metaEmpty(doc.empty_pages_count))}</span>`);
            }

            const progressHtml = doc.status === "processing"
                ? `
                <div class="doc-progress-wrap">
                    <div class="doc-progress-bar">
                        <div class="doc-progress-fill" style="width: ${doc.progress_percent}%"></div>
                    </div>
                    <span class="doc-progress-text" data-indexed="${doc.indexed_pages}" data-total="${doc.page_count || "?"}">${escapeHtml(dict.progressPages(doc.indexed_pages, doc.page_count || "?"))}</span>
                </div>`
                : "";

            const errorHtml = doc.error_message
                ? `<div class="doc-error-msg">${escapeHtml(doc.error_message)}</div>`
                : "";

            const retryBtn = doc.status === "error"
                ? `<button type="button" class="btn btn-sm btn-secondary reindex-btn" data-doc-id="${doc.id}" data-i18n="retryBtn">${escapeHtml(dict.retryBtn)}</button>`
                : "";

            const statusLabel = dict.statuses[doc.status] || doc.status_label;

            return `
                <div class="doc-row" data-doc-id="${doc.id}" data-status="${doc.status}">
                    <div class="doc-info">
                        <div class="doc-title-line">
                            <span class="pdf-tag">PDF</span>
                            <a href="/documents/${doc.id}/file/" target="_blank" rel="noopener" class="doc-filename" title="${escapeHtml(doc.original_filename)}">
                                ${escapeHtml(doc.original_filename)}
                            </a>
                        </div>
                        <div class="doc-meta-line">${metaParts.join("")}</div>
                        ${progressHtml}
                        ${errorHtml}
                    </div>
                    <div class="doc-right">
                        <span class="status-badge status-${doc.status}" data-status="${doc.status}">${escapeHtml(statusLabel)}</span>
                        ${retryBtn}
                        <button type="button" class="btn btn-sm btn-danger delete-btn" data-doc-id="${doc.id}" data-filename="${escapeHtml(doc.original_filename)}" data-i18n="deleteBtn">
                            ${escapeHtml(dict.deleteBtn)}
                        </button>
                    </div>
                </div>
            `;
        });

        documentsList.innerHTML = rows.join("");
    }

    function simClass(pct) {
        if (pct >= 70) return "sim-high";
        if (pct >= 45) return "sim-mid";
        return "sim-low";
    }

    function renderSearchResults(data) {
        lastSearchData = data;
        const dict = t();
        resultsSection.classList.remove("hidden");
        const modeLabel = data.mode === "hybrid" ? dict.modeHybridShort : dict.modeSemanticShort;
        resultsMeta.innerHTML = dict.resultsMeta(
            data.query,
            data.results.length,
            data.searched_documents,
            data.searched_chunks,
            data.elapsed_ms,
            modeLabel,
            Boolean(data.reranked)
        );

        if (!data.results.length) {
            resultsList.innerHTML = `
                <div class="empty-state">
                    <p data-i18n="emptyResults">${escapeHtml(dict.emptyResults)}</p>
                </div>
            `;
            return;
        }

        resultsList.innerHTML = data.results.map((item) => {
            const cls = simClass(item.similarity_percent);
            const parts = [`cos: ${item.raw_cosine}`];
            if (data.mode === "hybrid") {
                parts.push(`${dict.lexicalLabel}: ${item.lexical_score}%`);
            }
            if (item.rerank_score !== null && item.rerank_score !== undefined) {
                parts.push(`rerank: ${item.rerank_score}%`);
            }
            const scoreDetail = parts.join(" · ");
            const pStart = Number(item.page_number);
            const pEnd = Number(item.page_end || pStart);
            const pageLabel = dict.pageLabel(pStart, pEnd);

            return `
                <article class="result-card">
                    <div class="result-top">
                        <div class="result-source">
                            <span class="rank-badge">#${item.rank}</span>
                            <span class="doc-name" title="${escapeHtml(item.filename)}">${escapeHtml(item.filename)}</span>
                            <span class="page-badge" data-page-start="${pStart}" data-page-end="${pEnd}">${escapeHtml(pageLabel)}</span>
                        </div>
                        <div class="similarity-box" title="${escapeHtml(dict.rawCosTooltip)}: ${item.raw_cosine}">
                            <div class="sim-label-row">
                                <span class="sim-text" data-i18n="simLabel">${escapeHtml(dict.simLabel)}</span>
                                <strong class="sim-pct ${cls}">${item.similarity_percent}%</strong>
                            </div>
                            <div class="sim-bar">
                                <div class="sim-bar-fill ${cls}" style="width: ${item.similarity_percent}%"></div>
                            </div>
                        </div>
                    </div>

                    <p class="result-snippet">${item.highlighted_snippet || escapeHtml(item.snippet)}</p>

                    <div class="result-actions">
                        <button
                            type="button"
                            class="btn-link view-page-btn"
                            data-doc-id="${item.document_id}"
                            data-page="${item.page_number}"
                            data-snippet="${escapeHtml(item.snippet)}"
                            data-i18n="viewFullPage"
                        >
                            ${escapeHtml(dict.viewFullPage)}
                        </button>
                        <a href="${item.pdf_url}" target="_blank" rel="noopener" class="btn-link open-pdf-link" data-page="${item.page_number}">
                            ${escapeHtml(dict.openInPdf(item.page_number))}
                        </a>
                        <span class="raw-score">${escapeHtml(scoreDetail)}</span>
                    </div>
                </article>
            `;
        }).join("");
    }

    async function performSearch(query) {
        const dict = t();
        const trimmed = query.trim();
        if (!trimmed) {
            showAlert(dict.errEmptyQuery, "error");
            return;
        }
        hideAlert();
        searchBtn.disabled = true;
        searchBtn.textContent = dict.searchingBtn;

        const params = new URLSearchParams({
            q: trimmed,
            mode: modeSelect.value,
        });
        if (docFilter.value) {
            params.set("doc", docFilter.value);
        }
        if (rerankToggle && rerankToggle.checked) {
            params.set("rerank", "1");
        }

        // Update browser URL so results can be shared/reloaded
        const pageUrl = `/?${params.toString()}`;
        window.history.replaceState({}, "", pageUrl);

        try {
            const resp = await fetch(`/api/search/?${params.toString()}`);
            const data = await resp.json();
            if (!resp.ok) {
                showAlert(data.error || t().errSearchFailed, "error");
                return;
            }
            renderSearchResults(data);
        } catch (err) {
            showAlert(t().errConnection, "error");
        } finally {
            searchBtn.disabled = false;
            searchBtn.textContent = t().searchBtn;
        }
    }

    async function refreshDocuments() {
        try {
            const resp = await fetch("/api/documents/");
            if (!resp.ok) return;
            const data = await resp.json();
            renderDocuments(data.documents);
            updateStats(data.stats);

            const hasActive = data.documents.some(
                (d) => d.status === "pending" || d.status === "processing"
            );
            if (hasActive) {
                schedulePoll();
            } else {
                stopPoll();
            }
        } catch (err) {
            // Silently retry on next interaction
        }
    }

    function schedulePoll() {
        if (pollTimer !== null) return;
        pollTimer = window.setInterval(refreshDocuments, 2000);
    }

    function stopPoll() {
        if (pollTimer !== null) {
            window.clearInterval(pollTimer);
            pollTimer = null;
        }
    }

    async function uploadFiles(fileList) {
        if (!fileList || !fileList.length) return;
        hideAlert();

        const formData = new FormData();
        for (const file of fileList) {
            formData.append("files", file);
        }

        showAlert(t().alertUploading(fileList.length), "info");

        try {
            const resp = await fetch("/api/documents/upload/", {
                method: "POST",
                credentials: "same-origin",
                headers: {
                    "X-CSRFToken": getCookie("csrftoken") || window.CSRF_TOKEN || "",
                },
                body: formData,
            });

            const rawText = await resp.text();
            let data = {};
            try {
                data = rawText ? JSON.parse(rawText) : {};
            } catch (_) {
                showAlert(t().alertUploadServerErr(resp.status), "error");
                return;
            }

            if (data.uploaded && data.uploaded.length) {
                const msg = t().alertUploaded(data.uploaded.length);
                if (data.errors && data.errors.length) {
                    showAlert(`${msg} ${t().alertWarningPrefix}: ${data.errors.join(" | ")}`, "info");
                } else {
                    showAlert(msg, "success");
                }
                await refreshDocuments();
                schedulePoll();
            } else if (data.errors && data.errors.length) {
                showAlert(data.errors.join(" | "), "error");
            } else if (data.error) {
                showAlert(data.error, "error");
            } else if (!resp.ok) {
                showAlert(t().alertUploadHttpErr(resp.status), "error");
            }
        } catch (err) {
            showAlert(t().alertUploadNetErr, "error");
        } finally {
            pdfFileInput.value = "";
        }
    }

    async function deleteDocument(docId, filename) {
        const confirmed = window.confirm(t().confirmDelete(filename));
        if (!confirmed) return;

        try {
            const resp = await fetch(`/api/documents/${docId}/`, {
                method: "DELETE",
                credentials: "same-origin",
                headers: {
                    "X-CSRFToken": getCookie("csrftoken") || window.CSRF_TOKEN || "",
                },
            });
            if (!resp.ok) {
                showAlert(t().alertDeleteErr, "error");
                return;
            }
            showAlert(t().alertDeleted(filename), "success");
            await refreshDocuments();
        } catch (err) {
            showAlert(t().alertDeleteNetErr, "error");
        }
    }

    async function reindexDocument(docId) {
        try {
            const resp = await fetch(`/api/documents/${docId}/reindex/`, {
                method: "POST",
                credentials: "same-origin",
                headers: {
                    "X-CSRFToken": getCookie("csrftoken") || window.CSRF_TOKEN || "",
                },
            });
            if (resp.ok) {
                showAlert(t().alertReindexed, "info");
                await refreshDocuments();
                schedulePoll();
            }
        } catch (err) {
            showAlert(t().alertReindexErr, "error");
        }
    }

    async function openPageModal(docId, pageNumber, snippet) {
        const dict = t();
        modalTitle.textContent = dict.loading;
        modalSubtitle.textContent = "";
        modalBody.textContent = dict.loadingPage;
        modalPdfLink.href = `/documents/${docId}/file/#page=${pageNumber}`;
        pageModal.classList.remove("hidden");

        try {
            const currentQuery = (searchInput.value || "").trim();
            const qParam = currentQuery ? `?q=${encodeURIComponent(currentQuery)}` : "";
            const resp = await fetch(`/api/documents/${docId}/pages/${pageNumber}/${qParam}`);
            if (!resp.ok) {
                modalBody.textContent = t().pageLoadFailed;
                return;
            }
            const data = await resp.json();
            modalTitle.textContent = t().modalPageTitle(data.filename, data.page_number);
            modalSubtitle.textContent = t().modalPageSub(data.page_count, data.word_count);
            modalPdfLink.href = data.pdf_url;

            if (data.highlighted_text) {
                modalBody.innerHTML = data.highlighted_text;
                return;
            }

            const safeText = escapeHtml(data.text || t().pageEmptyText);
            const probe = (snippet || "").trim().slice(0, 90);
            if (probe.length >= 20) {
                const safeProbe = escapeHtml(probe);
                const idx = safeText.indexOf(safeProbe);
                if (idx !== -1) {
                    const safeSnippet = escapeHtml(snippet.trim());
                    if (safeText.includes(safeSnippet)) {
                        modalBody.innerHTML = safeText.replace(
                            safeSnippet,
                            `<mark class="hl-sentence">${safeSnippet}</mark>`
                        );
                        return;
                    }
                }
            }
            modalBody.textContent = data.text || t().pageEmptyText;
        } catch (err) {
            modalBody.textContent = t().pageNetworkError;
        }
    }

    function closePageModal() {
        pageModal.classList.add("hidden");
    }

    function applyUiLang(lang) {
        currentLang = UI_STRINGS[lang] ? lang : "uz";
        const dict = t();
        document.documentElement.lang = currentLang;
        if (dict.pageTitle) {
            document.title = dict.pageTitle;
        }
        document.querySelectorAll("[data-i18n]").forEach((el) => {
            const key = el.getAttribute("data-i18n");
            if (key && typeof dict[key] === "string") {
                el.textContent = dict[key];
            }
        });
        document.querySelectorAll("[data-i18n-title]").forEach((el) => {
            const key = el.getAttribute("data-i18n-title");
            if (key && typeof dict[key] === "string") {
                el.title = dict[key];
            }
        });
        if (searchInput && dict.placeholder) {
            searchInput.placeholder = dict.placeholder;
        }
        document.querySelectorAll(".lang-btn").forEach((btn) => {
            btn.classList.toggle("active", btn.dataset.lang === currentLang);
        });

        localizeExistingDom();
        if (lastSearchData) {
            renderSearchResults(lastSearchData);
        }

        try {
            window.localStorage.setItem("hq_ui_lang", currentLang);
        } catch (_) {}
    }

    // Event listeners
    searchForm.addEventListener("submit", (e) => {
        e.preventDefault();
        performSearch(searchInput.value);
    });

    document.querySelectorAll(".chip").forEach((chip) => {
        chip.addEventListener("click", () => {
            const q = chip.dataset.query || "";
            searchInput.value = q;
            performSearch(q);
        });
    });

    pdfFileInput.addEventListener("change", (e) => {
        if (e.target.files && e.target.files.length) {
            uploadFiles(e.target.files);
        }
    });

    uploadZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        uploadZone.classList.add("drag-over");
    });

    uploadZone.addEventListener("dragleave", () => {
        uploadZone.classList.remove("drag-over");
    });

    uploadZone.addEventListener("drop", (e) => {
        e.preventDefault();
        uploadZone.classList.remove("drag-over");
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
            uploadFiles(e.dataTransfer.files);
        }
    });

    documentsList.addEventListener("click", (e) => {
        const delBtn = e.target.closest(".delete-btn");
        if (delBtn) {
            deleteDocument(delBtn.dataset.docId, delBtn.dataset.filename);
            return;
        }
        const reindexBtn = e.target.closest(".reindex-btn");
        if (reindexBtn) {
            reindexDocument(reindexBtn.dataset.docId);
        }
    });

    resultsList.addEventListener("click", (e) => {
        const viewBtn = e.target.closest(".view-page-btn");
        if (viewBtn) {
            openPageModal(
                viewBtn.dataset.docId,
                viewBtn.dataset.page,
                viewBtn.dataset.snippet
            );
        }
    });

    closeModalBtn.addEventListener("click", closePageModal);
    closeModalFooterBtn.addEventListener("click", closePageModal);
    modalBackdrop.addEventListener("click", closePageModal);
    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && !pageModal.classList.contains("hidden")) {
            closePageModal();
        }
    });

    // Light / Dark / System theme switcher with live OS preference tracking
    const systemDarkQuery = window.matchMedia
        ? window.matchMedia("(prefers-color-scheme: dark)")
        : null;
    let currentThemePref = "system";

    function resolveTheme(pref) {
        if (pref === "dark") return "dark";
        if (pref === "light") return "light";
        return systemDarkQuery && systemDarkQuery.matches ? "dark" : "light";
    }

    function applyTheme(pref) {
        currentThemePref = ["light", "dark", "system"].includes(pref) ? pref : "system";
        const effective = resolveTheme(currentThemePref);
        document.documentElement.dataset.theme = effective;
        document.documentElement.dataset.themePreference = currentThemePref;

        document.querySelectorAll(".theme-btn").forEach((btn) => {
            const isActive = btn.dataset.themeValue === currentThemePref;
            btn.classList.toggle("active", isActive);
            btn.setAttribute("aria-pressed", String(isActive));
        });

        try {
            window.localStorage.setItem("hq_theme", currentThemePref);
        } catch (_) {}
    }

    document.querySelectorAll(".theme-btn").forEach((btn) => {
        btn.addEventListener("click", () => applyTheme(btn.dataset.themeValue));
    });

    if (systemDarkQuery) {
        const handleSystemThemeChange = () => {
            if (currentThemePref === "system") {
                applyTheme("system");
            }
        };
        if (typeof systemDarkQuery.addEventListener === "function") {
            systemDarkQuery.addEventListener("change", handleSystemThemeChange);
        } else if (typeof systemDarkQuery.addListener === "function") {
            systemDarkQuery.addListener(handleSystemThemeChange);
        }
    }

    let savedTheme = "system";
    try {
        savedTheme = window.localStorage.getItem("hq_theme") || "system";
    } catch (_) {}
    applyTheme(savedTheme);

    document.querySelectorAll(".lang-btn").forEach((btn) => {
        btn.addEventListener("click", () => applyUiLang(btn.dataset.lang));
    });

    const urlLang = new URLSearchParams(window.location.search).get("lang");
    let savedLang = "uz";
    try {
        savedLang = window.localStorage.getItem("hq_ui_lang") || "uz";
    } catch (_) {}
    applyUiLang(urlLang || savedLang);

    // Auto-start polling if any server-rendered doc is still pending/processing
    const initialActive = document.querySelector(
        '.doc-row[data-status="pending"], .doc-row[data-status="processing"]'
    );
    if (initialActive) {
        schedulePoll();
    }
})();
