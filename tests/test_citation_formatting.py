import hashlib
import json
import re
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app import cloud_search
from app.schemas import PassageResult, SearchResponse
from app.short_answer import format_short_answer_excerpt


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class CitationFormattingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.formatting = json.loads((DATA_DIR / "citation-formatting.json").read_text(encoding="utf-8"))
        passages = json.loads((DATA_DIR / "passages.json").read_text(encoding="utf-8"))
        cls.passages = {p["passage_id"]: p for p in passages if not p.get("is_bibliography")}

    def test_map_matches_indexed_evidence(self):
        self.assertTrue(self.formatting)
        for passage_id, entry in self.formatting.items():
            with self.subTest(passage_id=passage_id):
                text = self.passages[passage_id]["text"]
                self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(), entry["sha256"])
                utf16 = text.encode("utf-16-le")
                previous_end = 0
                for start, end in entry["ranges"]:
                    self.assertLessEqual(previous_end, start)
                    self.assertLess(start, end)
                    self.assertLessEqual(end * 2, len(utf16))
                    self.assertRegex(utf16[2 * start:2 * end].decode("utf-16-le"),
                                     re.compile(r"\A[0-9]+(?:\s*[,\u2013-]\s*[0-9]+)*\Z"))
                    previous_end = end

    def test_search_returns_ranges_only_for_matching_id_and_text(self):
        passage_id = "rssdi-2024-glucose-monitoring-p1-008"
        evidence = self.passages[passage_id]
        passage = PassageResult(
            **evidence,
            read_article_link=f"READ the full article LINK: {evidence['official_url']}",
            rerank_score=8.0,
        )
        stale = passage.model_copy(update={"text": passage.text + " "})
        unmapped = passage.model_copy(update={"passage_id": "unmapped"})
        original = [item.model_dump(mode="json") for item in (unmapped, passage, stale)]
        response = SearchResponse(
            query="HbA1c", total_results=3, results=[unmapped, passage, stale],
            semantic_retrieval_executed=True, reranking_executed=True,
            reranker_fallback_used=False, latency_ms=2.0,
        )
        engine = Mock()
        engine.search.return_value = response
        client = TestClient(cloud_search.app)
        with (
            patch.object(cloud_search, "engine", engine),
            patch.object(cloud_search, "citation_formatting", self.formatting),
            patch.dict("os.environ", {"KNOWLEDGE_SERVICE_API_KEY": "test-key"}),
        ):
            result = client.post("/search", json={"query": "HbA1c"}, headers={"X-API-Key": "test-key"})

        self.assertEqual(result.status_code, 200, result.text)
        engine.search.assert_called_once_with(
            query="HbA1c", limit=5, threshold=None, include_debug=True, mode="hybrid_rerank",
        )
        payload = result.json()
        self.assertEqual(payload["total_results"], 3)
        unmatched, matched, changed = payload["results"]
        ranges = matched.pop("citation_superscripts")
        self.assertEqual(ranges, self.formatting[passage_id]["ranges"])
        utf16 = matched["text"].encode("utf-16-le")
        self.assertIn("21,22", [utf16[2 * start:2 * end].decode("utf-16-le") for start, end in ranges])
        self.assertIn(".21,22", unmatched.pop("short_answer_text"))
        self.assertNotIn(".21,22", matched.pop("short_answer_text"))
        self.assertIn(".21,22", changed.pop("short_answer_text"))
        self.assertEqual([unmatched, matched, changed], original)

    def test_clean_tir_extract_from_both_overlapping_passages(self):
        expected = (
            "Time in Range (TIR) is the percentage of time the glucose level is within "
            "the preferred glycemic range. Reduced TIR can be a predictor of microvascular "
            "complications. Time-above-range (TAR) and time-below-range (TBR) can help "
            "in assessing treatment efficacy. A higher level of TIR is associated "
            "with a lower level of HbA1c."
        )
        for suffix in ("013", "014"):
            passage_id = f"rssdi-2024-glucose-monitoring-p1-{suffix}"
            passage = self.passages[passage_id]
            result = format_short_answer_excerpt(
                passage["text"], passage["doc_id"], self.formatting[passage_id]["ranges"],
            )
            self.assertIn(expected, result)
            self.assertIn("more than 70% of the time per day (>16 hours)", result)
            self.assertIn("63-140 mg/dL", result)
            self.assertIn("complications. The target range", result)

    def test_drops_mapped_word_suffix_in_ada_extract(self):
        passage_id = "ada-2026-cardiovascular-disease-p16-187"
        passage = self.passages[passage_id]
        result = format_short_answer_excerpt(
            passage["text"], passage["doc_id"], self.formatting[passage_id]["ranges"],
        )
        self.assertIn("statin SGLT2i", result)
        self.assertIn("high ASCVD risk? Nutrition", result)

    def test_joins_wrapped_prose_and_preserves_paragraphs_and_clinical_values(self):
        text = (
            "In 2026, HbA1c was 6.5%.⁸The range was\r\n"
            "70–180 mg/dL.  \r\n\r\n"
            "The dose was 0.5 mg².\r\n"
            "eGFR was measured in mL/min/1.73 m²."
        )
        self.assertEqual(
            format_short_answer_excerpt(text, None, []),
            "In 2026, HbA1c was 6.5%. The range was 70–180 mg/dL.\n\n"
            "The dose was 0.5 mg. eGFR was measured in mL/min/1.73 m².",
        )

    def test_handles_standalone_reference_and_long_prose(self):
        first_sentence = "Patient example 😀.\n22\nFollow-up is every 3 months."
        start = len("Patient example 😀.\n".encode("utf-16-le")) // 2
        long_paragraph = "Clinical indicators were reviewed. " * 150
        self.assertEqual(
            format_short_answer_excerpt(
                f"{first_sentence}\n\n{long_paragraph}", None, [(start, start + 2)],
            ),
            "Patient example 😀. Follow-up is every 3 months.\n\n" + long_paragraph.rstrip(),
        )
