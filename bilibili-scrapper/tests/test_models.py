from __future__ import annotations

import unittest

from bilibili_scraper.models import KeywordSpec, SearchHit, VideoRecord
from bilibili_scraper.utils import canonical_video_url, extract_bvid


class KeywordSpecTests(unittest.TestCase):
    def test_plain_keyword_is_sent_unchanged(self) -> None:
        spec = KeywordSpec.parse("OpenClaw")
        self.assertEqual(spec.query_keyword, "OpenClaw")
        self.assertFalse(spec.is_combo)
        self.assertTrue(spec.matches_title("An OpenClaw overview"))

    def test_combo_keyword_filters_title(self) -> None:
        spec = KeywordSpec.parse("OpenClaw + Docker")
        self.assertEqual(spec.query_keyword, "OpenClaw Docker")
        self.assertTrue(spec.matches_title("Deploy OpenClaw with Docker"))
        self.assertFalse(spec.matches_title("OpenClaw on Windows"))

    def test_structured_keyword_supports_custom_query(self) -> None:
        spec = KeywordSpec.parse(
            {
                "keyword": "custom",
                "query": "agent tutorial",
                "required_title_terms": ["Agent", "RAG"],
            }
        )
        self.assertEqual(spec.query_keyword, "agent tutorial")
        self.assertTrue(spec.matches_title("agent and rag explained"))


class UrlTests(unittest.TestCase):
    def test_video_url_is_canonicalized(self) -> None:
        self.assertEqual(
            canonical_video_url("//www.bilibili.com/video/BV1abc123/?spm_id_from=x"),
            "https://www.bilibili.com/video/BV1abc123/",
        )
        self.assertEqual(extract_bvid("https://www.bilibili.com/video/BV1abc123/"), "BV1abc123")


class VideoRecordTests(unittest.TestCase):
    def test_hits_are_deduped_into_video_record(self) -> None:
        first = SearchHit(
            title="Title",
            video_url="https://www.bilibili.com/video/BV1abc123/",
            bvid="BV1abc123",
            raw_keyword="OpenClaw",
            query_keyword="OpenClaw",
            order_label="comprehensive",
        )
        second = SearchHit(
            title="Title",
            video_url="https://www.bilibili.com/video/BV1abc123/",
            bvid="BV1abc123",
            raw_keyword="OpenClaw + Docker",
            query_keyword="OpenClaw Docker",
            order_label="most_views",
        )
        record = VideoRecord.from_hits([first, second])
        self.assertEqual(record.search_hit_count, 2)
        self.assertEqual(record.search_keywords, ("OpenClaw", "OpenClaw + Docker"))
        self.assertIn('"order_label":"most_views"', record.search_sources_json)


if __name__ == "__main__":
    unittest.main()

