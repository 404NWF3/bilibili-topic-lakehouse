from __future__ import annotations

import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bilibili_scraper.config import CrawlConfig, DanmakuConfig, DetailConfig, HttpConfig, OutputConfig
from bilibili_scraper.danmaku import (
    CircuitBreaker,
    DanmakuBatchWriter,
    DanmakuCrawler,
    DanmakuTask,
    decode_body,
    parse_xml,
    round_robin_tasks,
)
from bilibili_scraper.detail import detail_from_view_data, enrich_details, pending_detail_records
from bilibili_scraper.models import KeywordSpec, VideoDetail, VideoPage, VideoRecord
from bilibili_scraper.storage import DANMAKU_TASK_FIELDS, OutputPaths, ensure_csv_schema, read_rows


class DetailTests(unittest.TestCase):
    def test_view_api_data_is_mapped_to_detail(self) -> None:
        detail = detail_from_view_data(
            "BV1abc123",
            {
                "aid": 42,
                "cid": 99,
                "title": "A title",
                "desc": "Description",
                "pubdate": 0,
                "owner": {"mid": 7, "name": "UP"},
                "stat": {"view": 10, "danmaku": 2, "reply": 3, "like": 4, "coin": 5, "favorite": 6, "share": 7},
                "pages": [{"cid": 99, "page": 1, "part": "P1"}],
            },
            provider="api",
        )
        self.assertEqual(detail.aid, 42)
        self.assertEqual(detail.favorite_count, 6)
        self.assertEqual(detail.pages, [VideoPage(cid=99, page=1, part="P1")])

    def test_resume_skips_terminal_records_and_can_retry_failures_explicitly(self) -> None:
        records = [
            self._record("BV1success", "success"),
            self._record("BV1skipped", "skipped"),
            self._record("BV1failed", "failed"),
            self._record("BV1pending", ""),
        ]
        config = self._config()
        self.assertEqual([record.bvid for record in pending_detail_records(config, records)], ["BV1pending"])
        config.detail.retry_failed = True
        self.assertEqual(
            [record.bvid for record in pending_detail_records(config, records)],
            ["BV1failed", "BV1pending"],
        )

    def test_nul_description_is_skipped_without_blocking_next_video(self) -> None:
        records = [self._record("BV1dirty"), self._record("BV1clean")]
        provider = FakeDetailProvider(
            [
                VideoDetail(bvid="BV1dirty", description="bad\x00description", provider="api"),
                VideoDetail(bvid="BV1clean", description="clean", provider="api"),
            ]
        )
        saved_statuses: list[tuple[str, ...]] = []
        with patch("bilibili_scraper.detail.ApiDetailProvider", return_value=provider):
            enrich_details(
                self._config(),
                records,
                lambda: saved_statuses.append(tuple(record.detail_status for record in records)),
            )
        self.assertEqual(records[0].detail_status, "skipped")
        self.assertIn("description", records[0].detail_error)
        self.assertEqual(records[1].detail_status, "success")
        self.assertEqual(len(saved_statuses), 2)

    @staticmethod
    def _config() -> CrawlConfig:
        return CrawlConfig(
            keywords=(KeywordSpec.parse("test"),),
            http=HttpConfig(retries=0),
            detail=DetailConfig(delay_seconds=0, delay_jitter_seconds=0),
        )

    @staticmethod
    def _record(bvid: str, status: str = "") -> VideoRecord:
        return VideoRecord(
            bvid=bvid,
            title=bvid,
            video_url=f"https://www.bilibili.com/video/{bvid}/",
            detail_status=status,
        )


class DanmakuTests(unittest.TestCase):
    XML = '<i><d p="1.5,1,25,16777215,1710000000,0,hash,123,11">hello</d></i>'

    def test_decode_body_accepts_gzip(self) -> None:
        self.assertEqual(decode_body(gzip.compress(self.XML.encode("utf-8"))), self.XML)

    def test_parse_xml_returns_flat_row(self) -> None:
        rows = parse_xml(self.XML, "BV1abc123", 42, VideoPage(cid=99, page=1, part="P1"))
        self.assertEqual(rows[0]["content"], "hello")
        self.assertEqual(rows[0]["dmid"], "123")
        self.assertEqual(rows[0]["weight"], "11")

    def test_round_robin_tasks_does_not_let_long_video_block_others(self) -> None:
        first = self._record("BV1first", 3)
        second = self._record("BV1second", 2)
        groups = [
            [DanmakuTask(first, page, 1, 2) for page in first.pages()],
            [DanmakuTask(second, page, 2, 2) for page in second.pages()],
        ]
        tasks = round_robin_tasks(groups)
        self.assertEqual(
            [(task.record.bvid, task.page.page) for task in tasks],
            [
                ("BV1first", 1),
                ("BV1second", 1),
                ("BV1first", 2),
                ("BV1second", 2),
                ("BV1first", 3),
            ],
        )

    def test_primary_failure_falls_back_without_primary_retry(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            crawler = self._crawler(Path(temp_dir), primary_retries=0, fallback_retries=0)
            client = FakeHttpClient([RuntimeError("primary unavailable"), self.XML.encode("utf-8")])
            crawler._thread_local.client = client
            result = crawler.download_xml("BV1abc123", 99)
            self.assertEqual(result.endpoint, "fallback")
            self.assertTrue(result.fallback_used)
            self.assertEqual(result.attempt_count, 2)
            self.assertEqual(len(client.urls), 2)

    def test_circuit_breaker_opens_after_threshold(self) -> None:
        breaker = CircuitBreaker(threshold=2, cooldown_seconds=60)
        self.assertTrue(breaker.is_available("primary"))
        breaker.record_failure("primary")
        self.assertTrue(breaker.is_available("primary"))
        breaker.record_failure("primary")
        self.assertFalse(breaker.is_available("primary"))

    def test_open_primary_circuit_skips_directly_to_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            crawler = self._crawler(Path(temp_dir), circuit_breaker_threshold=1)
            crawler.circuit_breaker.record_failure("primary")
            client = FakeHttpClient([self.XML.encode("utf-8")])
            crawler._thread_local.client = client
            result = crawler.download_xml("BV1abc123", 99)
            self.assertEqual(result.endpoint, "fallback")
            self.assertEqual(result.attempt_count, 1)
            self.assertEqual(client.urls, ["https://comment.bilibili.com/99.xml"])

    def test_task_builder_skips_zero_danmaku_and_limits_pages(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            crawler = self._crawler(Path(temp_dir), max_pages_per_video=1)
            paths = crawler.paths
            writer = DanmakuBatchWriter(crawler.config, paths)
            zero = self._record("BV1zero", 2, danmaku_count=0)
            active = self._record("BV1active", 3, danmaku_count=5)
            tasks, stats = crawler._build_tasks([zero, active], lambda: None, writer, set(), set())
            writer.flush()
            self.assertEqual([(task.record.bvid, task.page.page) for task in tasks], [("BV1active", 1)])
            self.assertEqual(stats, {"skipped_zero_videos": 1, "skipped_detail_videos": 0, "excluded_pages": 2})
            logs = read_rows(paths.danmaku_tasks)
            self.assertEqual(logs[0]["status"], "skipped_zero_danmaku")

    def test_task_builder_skips_nul_detail_without_blocking_save(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            crawler = self._crawler(Path(temp_dir))
            crawler.detail_provider = FakeDetailProvider(
                [VideoDetail(bvid="BV1dirty", description="bad\x00description", provider="api")]
            )
            writer = DanmakuBatchWriter(crawler.config, crawler.paths)
            dirty = self._record("BV1dirty", 0)
            saved_rows: list[dict] = []
            tasks, stats = crawler._build_tasks(
                [dirty],
                lambda: saved_rows.append(dirty.row()),
                writer,
                set(),
                set(),
            )
            writer.flush()
            self.assertEqual(tasks, [])
            self.assertEqual(dirty.detail_status, "skipped")
            self.assertEqual(dirty.description, "")
            self.assertEqual(stats["skipped_detail_videos"], 1)
            self.assertEqual(len(saved_rows), 1)
            logs = read_rows(crawler.paths.danmaku_tasks)
            self.assertEqual(logs[0]["status"], "skipped_unsafe_detail")

    def test_old_task_log_schema_is_upgraded(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "danmaku_tasks.csv"
            path.write_text(
                "bvid,cid,page,part,status,danmaku_count,error,crawled_at\n"
                "BV1abc123,99,1,P1,success,1,,2026-01-01T00:00:00+00:00\n",
                encoding="utf-8-sig",
            )
            ensure_csv_schema(path, DANMAKU_TASK_FIELDS)
            rows = read_rows(path)
            self.assertEqual(rows[0]["status"], "success")
            self.assertEqual(rows[0]["endpoint"], "")
            self.assertEqual(tuple(rows[0]), DANMAKU_TASK_FIELDS)

    @staticmethod
    def _record(bvid: str, page_count: int, danmaku_count: int | None = None) -> VideoRecord:
        pages = [
            {"cid": index, "page": index, "part": f"P{index}"}
            for index in range(1, page_count + 1)
        ]
        return VideoRecord(
            bvid=bvid,
            title=bvid,
            video_url=f"https://www.bilibili.com/video/{bvid}/",
            pages_json=json.dumps(pages),
            danmaku_count=danmaku_count,
        )

    @staticmethod
    def _crawler(directory: Path, **overrides) -> DanmakuCrawler:
        values = {
            "workers": 2,
            "max_requests_per_second": 10_000,
            "batch_size": 2,
            "circuit_breaker_threshold": 2,
            "delay_seconds": 0,
            "delay_jitter_seconds": 0,
        }
        values.update(overrides)
        danmaku = DanmakuConfig(**values)
        config = CrawlConfig(
            keywords=(KeywordSpec.parse("test"),),
            http=HttpConfig(retries=0),
            danmaku=danmaku,
            output=OutputConfig(directory=directory),
        )
        paths = OutputPaths(directory)
        paths.ensure()
        return DanmakuCrawler(config, paths)


class FakeHttpClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.urls: list[str] = []

    def get_bytes(self, url, params=None, headers=None):
        self.urls.append(url)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class FakeDetailProvider:
    def __init__(self, responses):
        self.responses = iter(responses)

    def fetch(self, bvid):
        return next(self.responses)


if __name__ == "__main__":
    unittest.main()
