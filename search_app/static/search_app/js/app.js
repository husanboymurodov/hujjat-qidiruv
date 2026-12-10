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

    function updateDocFilterOptions(documents) {
        const prevValue = docFilter.value;
        const readyDocs = documents.filter((d) => d.status === "ready");
        let html = '<option value="">Barcha tayyor hujjatlar</option>';
        for (const doc of readyDocs) {
            const selected = String(doc.id) === String(prevValue) ? " selected" : "";
            html += `<option value="${doc.id}"${selected}>${escapeHtml(doc.original_filename)} (${doc.page_count} sahifa)</option>`;
        }
        docFilter.innerHTML = html;
    }

    function renderDocuments(documents) {
        updateDocFilterOptions(documents);

        if (!documents.length) {
            documentsList.innerHTML = `
                <div class="empty-state">
                    <p>Hozircha birorta ham PDF hujjat yuklanmagan. Qidiruvni boshlash uchun yuqoridan PDF fayl yuklang.</p>
                </div>
            `;
            return;
        }

        const rows = documents.map((doc) => {
            const metaParts = [`<span>${formatBytes(doc.file_size)}</span>`];
            if (doc.page_count > 0) {
                metaParts.push(`<span>· ${doc.page_count} sahifa</span>`);
            }
            if (doc.chunk_count > 0) {
                metaParts.push(`<span>· ${doc.chunk_count} bo'lak</span>`);
            }
            if (doc.tables_count > 0 && doc.status === "ready") {
                metaParts.push(`<span>· ${doc.tables_count} ta jadval</span>`);
            }
            if (doc.ocr_pages_count > 0 && doc.status === "ready") {
                metaParts.push(`<span class="ocr-note">· ${doc.ocr_pages_count} sahifa OCR</span>`);
            }
            if (doc.empty_pages_count > 0 && doc.status === "ready") {
                metaParts.push(`<span class="warn-note">· ${doc.empty_pages_count} ta matnsiz sahifa</span>`);
            }

            const progressHtml = doc.status === "processing"
                ? `
                <div class="doc-progress-wrap">
                    <div class="doc-progress-bar">
                        <div class="doc-progress-fill" style="width: ${doc.progress_percent}%"></div>
                    </div>
                    <span class="doc-progress-text">${doc.indexed_pages} / ${doc.page_count || "?"} sahifa</span>
                </div>`
                : "";

            const errorHtml = doc.error_message
                ? `<div class="doc-error-msg">${escapeHtml(doc.error_message)}</div>`
                : "";

            const retryBtn = doc.status === "error"
                ? `<button type="button" class="btn btn-sm btn-secondary reindex-btn" data-doc-id="${doc.id}">Qayta urinish</button>`
                : "";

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
                        <span class="status-badge status-${doc.status}">${escapeHtml(doc.status_label)}</span>
                        ${retryBtn}
                        <button type="button" class="btn btn-sm btn-danger delete-btn" data-doc-id="${doc.id}" data-filename="${escapeHtml(doc.original_filename)}">
                            O'chirish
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
        resultsSection.classList.remove("hidden");
        const modeLabel = data.mode === "hybrid" ? "Gibrid rejim" : "Semantik rejim";
        const rerankTag = data.reranked ? " + Cross-Encoder" : "";
        resultsMeta.innerHTML = `"${escapeHtml(data.query)}" so'rovi bo'yicha <strong>${data.results.length}</strong> ta eng yaqin natija · ${data.searched_documents} ta hujjat (${data.searched_chunks} bo'lak) ichidan ${data.elapsed_ms} ms da topildi (${modeLabel}${rerankTag})`;

        if (!data.results.length) {
            resultsList.innerHTML = `
                <div class="empty-state">
                    <p>Natija topilmadi. Avval kamida bitta PDF hujjat yuklang va uning "Qidiruvga tayyor" holatiga o'tishini kuting.</p>
                </div>
            `;
            return;
        }

        resultsList.innerHTML = data.results.map((item) => {
            const cls = simClass(item.similarity_percent);
            const parts = [`cos: ${item.raw_cosine}`];
            if (data.mode === "hybrid") {
                parts.push(`leksik: ${item.lexical_score}%`);
            }
            if (item.rerank_score !== null && item.rerank_score !== undefined) {
                parts.push(`rerank: ${item.rerank_score}%`);
            }
            const scoreDetail = parts.join(" · ");
            const pageLabel = item.page_label || `${item.page_number}-sahifa`;

            return `
                <article class="result-card">
                    <div class="result-top">
                        <div class="result-source">
                            <span class="rank-badge">#${item.rank}</span>
                            <span class="doc-name" title="${escapeHtml(item.filename)}">${escapeHtml(item.filename)}</span>
                            <span class="page-badge">${escapeHtml(pageLabel)}</span>
                        </div>
                        <div class="similarity-box" title="Xom kosinus o'xshashligi: ${item.raw_cosine}">
                            <div class="sim-label-row">
                                <span class="sim-text">O'xshashlik</span>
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
                        >
                            To'liq sahifani ko'rish
                        </button>
                        <a href="${item.pdf_url}" target="_blank" rel="noopener" class="btn-link">
                            PDF da ochish (${item.page_number}-sahifa) ↗
                        </a>
                        <span class="raw-score">${scoreDetail}</span>
                    </div>
                </article>
            `;
        }).join("");
    }

    async function performSearch(query) {
        const trimmed = query.trim();
        if (!trimmed) {
            showAlert("Qidiruv so'rovini kiriting.", "error");
            return;
        }
        hideAlert();
        searchBtn.disabled = true;
        searchBtn.textContent = "Qidirilmoqda...";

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
                showAlert(data.error || "Qidiruvda xatolik yuz berdi.", "error");
                return;
            }
            renderSearchResults(data);
        } catch (err) {
            showAlert("Server bilan aloqa uzildi. Qayta urinib ko'ring.", "error");
        } finally {
            searchBtn.disabled = false;
            searchBtn.textContent = "Qidirish";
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

        showAlert(`${fileList.length} ta fayl yuklanmoqda...`, "info");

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
                showAlert(`Yuklashda server xatoligi (${resp.status}). Sahifani yangilab qayta urinib ko'ring.`, "error");
                return;
            }

            if (data.uploaded && data.uploaded.length) {
                const msg = `${data.uploaded.length} ta PDF yuklandi va indekslash navbatiga qo'yildi.`;
                if (data.errors && data.errors.length) {
                    showAlert(`${msg} Ogohlantirish: ${data.errors.join(" | ")}`, "info");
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
                showAlert(`Yuklash amalga oshmadi (HTTP ${resp.status}).`, "error");
            }
        } catch (err) {
            showAlert("Faylni yuklashda tarmoq xatoligi yuz berdi.", "error");
        } finally {
            pdfFileInput.value = "";
        }
    }

    async function deleteDocument(docId, filename) {
        const confirmed = window.confirm(
            `"${filename}" hujjatini va uning barcha indeks ma'lumotlarini o'chirishni tasdiqlaysizmi?`
        );
        if (!confirmed) return;

        try {
            const resp = await fetch(`/api/documents/${docId}/`, {
                method: "DELETE",
                headers: {
                    "X-CSRFToken": getCookie("csrftoken"),
                },
            });
            if (!resp.ok) {
                showAlert("Hujjatni o'chirishda xatolik yuz berdi.", "error");
                return;
            }
            showAlert(`"${filename}" o'chirildi.`, "success");
            await refreshDocuments();
        } catch (err) {
            showAlert("O'chirishda tarmoq xatoligi yuz berdi.", "error");
        }
    }

    async function reindexDocument(docId) {
        try {
            const resp = await fetch(`/api/documents/${docId}/reindex/`, {
                method: "POST",
                headers: {
                    "X-CSRFToken": getCookie("csrftoken"),
                },
            });
            if (resp.ok) {
                showAlert("Hujjat qayta indekslash navbatiga qo'yildi.", "info");
                await refreshDocuments();
                schedulePoll();
            }
        } catch (err) {
            showAlert("Qayta urinishda xatolik yuz berdi.", "error");
        }
    }

    async function openPageModal(docId, pageNumber, snippet) {
        modalTitle.textContent = "Yuklanmoqda...";
        modalSubtitle.textContent = "";
        modalBody.textContent = "Sahifa matni yuklanmoqda...";
        modalPdfLink.href = `/documents/${docId}/file/#page=${pageNumber}`;
        pageModal.classList.remove("hidden");

        try {
            const currentQuery = (searchInput.value || "").trim();
            const qParam = currentQuery ? `?q=${encodeURIComponent(currentQuery)}` : "";
            const resp = await fetch(`/api/documents/${docId}/pages/${pageNumber}/${qParam}`);
            if (!resp.ok) {
                modalBody.textContent = "Sahifa matnini yuklab bo'lmadi.";
                return;
            }
            const data = await resp.json();
            modalTitle.textContent = `${data.filename} — ${data.page_number}-sahifa`;
            modalSubtitle.textContent = `Jami ${data.page_count} sahifa · ${data.word_count} ta so'z`;
            modalPdfLink.href = data.pdf_url;

            if (data.highlighted_text) {
                modalBody.innerHTML = data.highlighted_text;
                return;
            }

            const safeText = escapeHtml(data.text || "(Sahifada matn topilmadi)");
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
            modalBody.textContent = data.text || "(Sahifada matn topilmadi)";
        } catch (err) {
            modalBody.textContent = "Sahifani yuklashda tarmoq xatoligi yuz berdi.";
        }
    }

    function closePageModal() {
        pageModal.classList.add("hidden");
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

    // Lightweight UI language switcher (UZ default, EN, RU)
    const UI_STRINGS = {
        uz: {
            brandSub: "Ko'p tilli PDF hujjatlardan ma'no va kalit so'z bo'yicha qidiruv",
            statDocs: "hujjat tayyor",
            statPages: "sahifa",
            statChunks: "matn bo'lagi",
            heroTitle: "Hujjatlar ichidan ma'no bo'yicha qidiring",
            heroSubtitle: "Istalgan tilda (o'zbek, ingliz, rus va b.) so'z, ibora yoki savol yozing — tizim matnda aynan shu so'zlar bo'lmasa ham, ma'no va kalit so'z jihatidan eng yaqin 10 ta joyni topadi.",
            placeholder: "Masalan: ish haqi qanday hisoblanadi / how is salary calculated...",
            searchBtn: "Qidirish",
            docFilterLabel: "Hujjat bo'yicha filtr:",
            allDocsOption: "Barcha tayyor hujjatlar",
            modeLabel: "Qidiruv rejimi:",
            modeHybrid: "Gibrid (Ma'no + kalit so'z)",
            modeSemantic: "Faqat ma'no bo'yicha (Semantik)",
            rerankLabel: "Chuqur qayta saralash (Cross-Encoder)",
            examplesLabel: "Namuna so'rovlar:",
            resultsTitle: "Qidiruv natijalari",
            legendDirect: "So'rovdagi so'z",
            legendRelated: "Ma'nodosh so'z",
            legendSentence: "Eng yaqin jumla",
            docsTitle: "Yuklangan hujjatlar",
            docsSubtitle: "PDF formatidagi kitob va qo'llanmalarni yuklang (maksimal 50 MB). Har bir brauzer sessiyasi alohida — yuklagan fayllaringiz faqat sizga ko'rinadi.",
            uploadDrop: "PDF fayllarni shu yerga tashlang",
            uploadOr: "yoki",
            uploadPick: "kompyuterdan tanlang",
            uploadHint: "Bir vaqtning o'zida bir nechta PDF fayl yuklash mumkin (skanerlangan PDF'lar avtomatik OCR qilinadi)",
        },
        en: {
            brandSub: "Multilingual semantic & hybrid search across PDF documents",
            statDocs: "docs ready",
            statPages: "pages",
            statChunks: "chunks",
            heroTitle: "Search inside documents by meaning — in any language",
            heroSubtitle: "Type a word, phrase, or question in Uzbek, English, Russian, or 100+ languages — the system finds the 10 closest passages across your PDFs even without exact word overlap.",
            placeholder: "e.g., how is salary calculated / ish haqi qanday hisoblanadi...",
            searchBtn: "Search",
            docFilterLabel: "Filter by document:",
            allDocsOption: "All ready documents",
            modeLabel: "Search mode:",
            modeHybrid: "Hybrid (Semantic + Keyword)",
            modeSemantic: "Pure Semantic (Vectors only)",
            rerankLabel: "Deep Reranking (Cross-Encoder)",
            examplesLabel: "Try examples:",
            resultsTitle: "Search Results",
            legendDirect: "Query match",
            legendRelated: "Related / cross-lingual term",
            legendSentence: "Closest sentence",
            docsTitle: "Uploaded Documents",
            docsSubtitle: "Upload PDF manuals or books (max 50 MB). Each browser session is private — your uploaded files are visible only to you.",
            uploadDrop: "Drop PDF files here",
            uploadOr: "or",
            uploadPick: "browse computer",
            uploadHint: "Upload multiple PDFs at once (scanned PDFs are automatically processed via OCR)",
        },
        ru: {
            brandSub: "Мультиязычный смысловой и гибридный поиск по PDF-документам",
            statDocs: "документов готово",
            statPages: "стр.",
            statChunks: "фрагментов",
            heroTitle: "Поиск по смыслу в документах на любом языке",
            heroSubtitle: "Введите слово, фразу или вопрос на узбекском, русском, английском или другом языке — система найдёт 10 наиболее близких по смыслу фрагментов.",
            placeholder: "Например: как рассчитывается зарплата / ish haqi qanday hisoblanadi...",
            searchBtn: "Найти",
            docFilterLabel: "Фильтр по документу:",
            allDocsOption: "Все готовые документы",
            modeLabel: "Режим поиска:",
            modeHybrid: "Гибридный (Смысл + ключевые слова)",
            modeSemantic: "Только по смыслу (Семантика)",
            rerankLabel: "Глубокое переранжирование (Cross-Encoder)",
            examplesLabel: "Примеры запросов:",
            resultsTitle: "Результаты поиска",
            legendDirect: "Слово запроса",
            legendRelated: "Синоним / перевод",
            legendSentence: "Ближайшее предложение",
            docsTitle: "Загруженные документы",
            docsSubtitle: "Загрузите PDF-документы (до 50 МБ). Каждая сессия браузера изолирована — ваши файлы видите только вы.",
            uploadDrop: "Перетащите PDF-файлы сюда",
            uploadOr: "или",
            uploadPick: "выберите на компьютере",
            uploadHint: "Можно загрузить несколько PDF сразу (сканы автоматически распознаются через OCR)",
        },
    };

    function applyUiLang(lang) {
        const chosen = UI_STRINGS[lang] ? lang : "uz";
        const dict = UI_STRINGS[chosen];
        document.documentElement.lang = chosen;
        document.querySelectorAll("[data-i18n]").forEach((el) => {
            const key = el.getAttribute("data-i18n");
            if (key && dict[key]) {
                el.textContent = dict[key];
            }
        });
        if (searchInput && dict.placeholder) {
            searchInput.placeholder = dict.placeholder;
        }
        document.querySelectorAll(".lang-btn").forEach((btn) => {
            btn.classList.toggle("active", btn.dataset.lang === chosen);
        });
        try {
            window.localStorage.setItem("hq_ui_lang", chosen);
        } catch (_) {}
    }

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
