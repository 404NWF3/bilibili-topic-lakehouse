from __future__ import annotations

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

from bilibili_scraper.config import CrawlConfig, OutputConfig
from bilibili_scraper.models import KeywordSpec, SearchHit, VideoRecord
from bilibili_scraper.pipeline import CrawlPipeline
from bilibili_scraper.storage import CsvCacheError, VIDEO_FIELDS, load_videos, write_rows_atomic


class StorageTests(unittest.TestCase):
    def test_large_csv_field_can_be_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "videos.csv"
            record = self._record(description="x" * 200_000)
            write_rows_atomic(path, [record.row()], VIDEO_FIELDS)
            loaded = load_videos(path, "utf-8-sig")
            self.assertEqual(loaded[0].description, record.description)
            self.assertFalse(path.with_name("videos.csv.lock").exists())

    def test_nul_byte_cache_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "videos.csv"
            path.write_bytes(b"\xef\xbb\xbfbvid,title\r\n" + b"\x00" * 1024)
            with self.assertRaisesRegex(CsvCacheError, "invalid bvid"):
                load_videos(path, "utf-8-sig")

    def test_nul_byte_in_cached_text_field_is_removed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "videos.csv"
            record = self._record(description="badvalue")
            write_rows_atomic(path, [record.row()], VIDEO_FIELDS)
            path.write_bytes(path.read_bytes().replace(b"badvalue", b"bad\x00value"))
            output = io.StringIO()
            with redirect_stdout(output):
                loaded = load_videos(path, "utf-8-sig")
            self.assertEqual(loaded[0].description, "badvalue")
            self.assertIn("warning=csv_nul_bytes_removed", output.getvalue())

    def test_invalid_rows_do_not_replace_existing_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "videos.csv"
            record = self._record()
            write_rows_atomic(path, [record.row()], VIDEO_FIELDS)
            original = path.read_bytes()
            bad_row = record.row()
            bad_row["description"] = "bad\x00value"
            with self.assertRaisesRegex(CsvCacheError, "NUL byte"):
                write_rows_atomic(path, [bad_row], VIDEO_FIELDS)
            self.assertEqual(path.read_bytes(), original)

    def test_pipeline_quarantines_corrupt_video_cache_and_rebuilds_from_hits(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            path = directory / "videos.csv"
            path.write_bytes(b"\xef\xbb\xbfbvid,title\r\n" + b"\x00" * 1024)
            pipeline = CrawlPipeline(
                CrawlConfig(
                    keywords=(KeywordSpec.parse("test"),),
                    output=OutputConfig(directory=directory),
                )
            )
            hit = SearchHit(
                title="Title",
                video_url="https://www.bilibili.com/video/BV1abc123/",
                bvid="BV1abc123",
                raw_keyword="test",
                query_keyword="test",
            )
            output = io.StringIO()
            with redirect_stdout(output):
                videos = pipeline._merge_videos([hit])
            self.assertEqual([video.bvid for video in videos], ["BV1abc123"])
            self.assertFalse(path.exists())
            self.assertEqual(len(list(directory.glob("videos.csv.corrupt-*"))), 1)
            self.assertIn("warning=corrupt_videos_cache", output.getvalue())

    @staticmethod
    def _record(description: str = "") -> VideoRecord:
        return VideoRecord(
            bvid="BV1abc123",
            title="Title",
            video_url="https://www.bilibili.com/video/BV1abc123/",
            description=description,
        )


if __name__ == "__main__":
    unittest.main()
