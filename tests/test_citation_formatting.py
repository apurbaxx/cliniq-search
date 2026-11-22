import hashlib
import json
import re
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app import cloud_search
from app.schemas import PassageResult, SearchResponse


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
        self.assertEqual([unmatched, matched, changed], original)
