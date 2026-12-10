"""Unit tests for Uzbek text normalization, header stripping, chunking, and calibration."""
from django.test import SimpleTestCase

from search_app.services.embeddings import calibrate_similarity_percentage
from search_app.services.highlighter import (
    extract_related_roots,
    highlight_passage,
)
from search_app.services.pdf_extractor import _format_table_as_markdown
from search_app.services.text_processing import (
    build_cross_page_bridge_chunk,
    build_uzbek_synonym_rewrite,
    chunk_page_text,
    normalize_for_lexical,
    normalize_uzbek_text,
    strip_repeated_headers_footers,
)


class UzbekTextProcessingTests(SimpleTestCase):
    def test_normalizes_uzbek_apostrophes_and_line_wrap_hyphens(self) -> None:
        raw = "Oʻzbekiston maʼlumotlari bo‘yicha maoshni hisob-\nlanishi va g`oliblik."
        cleaned = normalize_uzbek_text(raw)
        self.assertEqual(
            cleaned,
            "O'zbekiston ma'lumotlari bo'yicha maoshni hisoblanishi va g'oliblik.",
        )

    def test_lexical_normalization_preserves_cyrillic_and_latin(self) -> None:
        text = "245-modda: Электрон мурожаатлар (15 kun)!"
        norm = normalize_for_lexical(text)
        self.assertIn("245", norm)
        self.assertIn("modda", norm)
        self.assertIn("электрон", norm)
        self.assertIn("мурожаатлар", norm)

    def test_strips_repeated_headers_and_footers(self) -> None:
        pages = [
            f"Mehnat qo'llanmasi\n\n{i}-bob mazmuni va qoidalar.\n\nMehnat qo'llanmasi — {i}-sahifa"
            for i in range(1, 6)
        ]
        cleaned = strip_repeated_headers_footers(pages)
        self.assertEqual(len(cleaned), 5)
        for idx, page in enumerate(cleaned, start=1):
            self.assertNotIn("Mehnat qo'llanmasi", page)
            self.assertIn(f"{idx}-bob mazmuni va qoidalar.", page)

    def test_chunk_page_text_respects_page_number_and_overlap(self) -> None:
        # 260 words on page 7 should split into overlapping chunks all attributed to page 7
        paragraph = " ".join(f"soz{i}" for i in range(1, 261))
        chunks = chunk_page_text(
            page_number=7,
            page_text=paragraph,
            target_words=100,
            overlap_words=20,
            min_words=15,
        )
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(c.page_number == 7 for c in chunks))
        # Verify overlap between chunk 0 and chunk 1
        words_0 = set(chunks[0].content.split())
        words_1 = set(chunks[1].content.split())
        self.assertGreater(len(words_0 & words_1), 0)


    def test_uzbek_synonym_rewrite_handles_common_registers(self) -> None:
        rewritten = build_uzbek_synonym_rewrite("ish haqi qanday hisoblanadi")
        self.assertIsNotNone(rewritten)
        self.assertIn("maosh", rewritten)
        self.assertIsNone(build_uzbek_synonym_rewrite("bulutli texnologiyalar"))

    def test_cross_page_bridge_chunk_connects_boundary_text(self) -> None:
        p1 = "Birinchi sahifa matni davom etadi va oxirida muhim qoida boshlanadi oylik maoshni hisoblash tartibi"
        p2 = "ikkinchi sahifa boshida tarif stavkasi va ustamalar asosida amalga oshirilishi haqida yakunlanadi."
        bridge = build_cross_page_bridge_chunk(1, p1, 2, p2, bridge_words=10)
        self.assertIsNotNone(bridge)
        self.assertEqual(bridge.page_number, 1)
        self.assertEqual(bridge.effective_page_end, 2)
        self.assertIn("maoshni hisoblash", bridge.content)
        self.assertIn("tarif stavkasi", bridge.content)

    def test_formats_structured_table_as_markdown(self) -> None:
        rows = [
            ["Soliq turi", "Stavka", "Izoh"],
            ["JShDS", "12%", "Jismoniy shaxslar daromad solig'i"],
            ["QQS", "12%", "Qo'shilgan qiymat solig'i"],
        ]
        md = _format_table_as_markdown(rows)
        self.assertIn("| Soliq turi | Stavka | Izoh |", md)
        self.assertIn("| --- | --- | --- |", md)
        self.assertIn("| QQS | 12% | Qo'shilgan qiymat solig'i |", md)


class SimilarityCalibrationTests(SimpleTestCase):
    def test_calibration_maps_range_and_preserves_monotonicity(self) -> None:
        low = calibrate_similarity_percentage(0.70, floor=0.70, ceiling=0.92)
        mid = calibrate_similarity_percentage(0.81, floor=0.70, ceiling=0.92)
        high = calibrate_similarity_percentage(0.92, floor=0.70, ceiling=0.92)

        self.assertEqual(low, 0.0)
        self.assertEqual(mid, 50.0)
        self.assertEqual(high, 100.0)
        self.assertLess(low, mid)
        self.assertLess(mid, high)

    def test_calibration_clamps_out_of_bounds(self) -> None:
        self.assertEqual(calibrate_similarity_percentage(0.20, floor=0.70, ceiling=0.92), 0.0)
        self.assertEqual(calibrate_similarity_percentage(0.99, floor=0.70, ceiling=0.92), 100.0)


class UzbekHighlighterTests(SimpleTestCase):
    def test_highlights_direct_stems_and_uzbek_synonyms(self) -> None:
        direct, related = extract_related_roots("ish haqi qanday hisoblanadi")
        text = "Maoshni hisoblash tartibi va oylik to'lovlarni aniqlash."
        res = highlight_passage(text, direct_roots=direct, synonym_roots=related)

        self.assertIn('<mark class="hl-related">Maoshni</mark>', res.highlighted_html)
        self.assertIn('<mark class="hl-direct">hisoblash</mark>', res.highlighted_html)
        self.assertIn('<mark class="hl-related">oylik</mark>', res.highlighted_html)

    def test_highlights_uzbek_consonant_alternation_and_cross_script(self) -> None:
        # soliq -> solig'i (q -> g' alternation)
        direct, related = extract_related_roots("soliq imtiyozlari")
        res = highlight_passage(
            "Daromad solig'i bo'yicha yengilliklari.",
            direct_roots=direct,
            synonym_roots=related,
        )
        self.assertIn('<mark class="hl-direct">solig&#x27;i</mark>', res.highlighted_html)
        self.assertIn('<mark class="hl-related">yengilliklari</mark>', res.highlighted_html)

        # Latin query -> highlights Cyrillic Uzbek words
        direct_c, related_c = extract_related_roots("elektron ariza va shikoyat")
        res_c = highlight_passage(
            "Электрон мурожаатларни ва шикоятлари кўриб чиқиш.",
            direct_roots=direct_c,
            synonym_roots=related_c,
        )
        self.assertIn('<mark class="hl-direct">Электрон</mark>', res_c.highlighted_html)
        self.assertIn('<mark class="hl-related">мурожаатларни</mark>', res_c.highlighted_html)
        self.assertIn('<mark class="hl-direct">шикоятлари</mark>', res_c.highlighted_html)

    def test_cross_lingual_highlighting_english_and_russian_on_uzbek(self) -> None:
        d_en, r_en = extract_related_roots("beard dress code")
        res_en = highlight_passage(
            "Erkak xodimlarga soqolni o'stirgan holda ishga kelish mumkin emas.",
            direct_roots=d_en,
            synonym_roots=r_en,
        )
        self.assertIn('<mark class="hl-related">soqolni</mark>', res_en.highlighted_html)

        d_ru, r_ru = extract_related_roots("как рассчитывается зарплата")
        res_ru = highlight_passage(
            "Oylik maoshni hisoblash tartibi va tarif stavkasi.",
            direct_roots=d_ru,
            synonym_roots=r_ru,
        )
        self.assertIn('<mark class="hl-related">maoshni</mark>', res_ru.highlighted_html)

    def test_cross_lingual_expansion_does_not_corrupt_uzbek_stems(self) -> None:
        direct, related = extract_related_roots("soqolni")
        self.assertIn("soqol", direct)
        self.assertNotIn("boro", related)
        self.assertIsNone(build_uzbek_synonym_rewrite("soqolni"))

        en_rewrite = build_uzbek_synonym_rewrite("beard dress code")
        self.assertIsNotNone(en_rewrite)
        self.assertIn("soqol", en_rewrite)
        self.assertIn("kiyinish", en_rewrite)

    def test_escapes_html_to_prevent_xss(self) -> None:
        direct, related = extract_related_roots("maosh")
        res = highlight_passage(
            '<script>alert("maosh")</script>',
            direct_roots=direct,
            synonym_roots=related,
        )
        self.assertNotIn("<script>", res.highlighted_html)
        self.assertIn("&lt;script&gt;", res.highlighted_html)

