from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Iterable

from .config import CrawlConfig
from .danmaku import DanmakuCrawler
from .detail import enrich_details
from .models import SearchHit, VideoRecord
from .search import crawl_search
from .storage import (
    CsvCacheError,
    OutputPaths,
    VIDEO_FIELDS,
    load_search_hits,
    load_videos,
    quarantine_corrupt_csv,
    write_rows_atomic,
)
from .utils import utc_now_iso


class CrawlPipeline:
    def __init__(self, config: CrawlConfig):
        self.config = config
        self.paths = OutputPaths(config.output.directory)
        self.paths.ensure()

    def run(self, stage: str = "all") -> dict[str, int | str]:
        if stage not in {"all", "search", "detail", "danmaku"}:
            raise ValueError(f"unsupported stage: {stage}")

        hits = self._load_hits()
        if stage in {"all", "search"} and self.config.search.enabled:
            hits = crawl_search(self.config, self.paths)

        videos = self._merge_videos(hits)
        self._save_videos(videos)
        active = videos[: self.config.max_videos] if self.config.max_videos is not None else videos

        if stage in {"all", "detail"} and self.config.detail.enabled:
            enrich_details(self.config, active, lambda: self._save_videos(videos))

        if stage in {"all", "danmaku"} and self.config.danmaku.enabled:
            DanmakuCrawler(self.config, self.paths).crawl(active, lambda: self._save_videos(videos))

        summary: dict[str, int | str] = {
            "stage": stage,
            "search_hits": len(hits),
            "videos": len(videos),
            "active_videos": len(active),
            "output_directory": str(self.paths.directory),
            "finished_at": utc_now_iso(),
        }
        self.paths.manifest.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return summary

    def _load_hits(self) -> list[SearchHit]:
        return load_search_hits(self.paths.search_hits, self.config.output.encoding)

    def _merge_videos(self, hits: Iterable[SearchHit]) -> list[VideoRecord]:
        grouped: dict[str, list[SearchHit]] = {}
        for hit in hits:
            grouped.setdefault(hit.bvid, []).append(hit)
        try:
            cached = {
                video.bvid: video
                for video in load_videos(self.paths.videos, self.config.output.encoding)
            }
        except CsvCacheError as exc:
            backup = quarantine_corrupt_csv(self.paths.videos)
            print(f"warning=corrupt_videos_cache backup={backup} reason={exc}")
            cached = {}
        videos: list[VideoRecord] = []
        for bvid, group in grouped.items():
            incoming = VideoRecord.from_hits(group)
            existing = cached.pop(bvid, None)
            if existing is None:
                videos.append(incoming)
                continue
            existing.title = incoming.title or existing.title
            existing.video_url = incoming.video_url
            existing.publish_date_text = incoming.publish_date_text or existing.publish_date_text
            existing.up_name = incoming.up_name or existing.up_name
            existing.up_space_url = incoming.up_space_url or existing.up_space_url
            existing.search_hit_count = incoming.search_hit_count
            existing.search_keywords = incoming.search_keywords
            existing.query_keywords = incoming.query_keywords
            existing.search_orders = incoming.search_orders
            existing.search_sources_json = incoming.search_sources_json
            videos.append(existing)
        videos.extend(cached.values())
        return videos

    def _save_videos(self, videos: Iterable[VideoRecord]) -> None:
        write_rows_atomic(
            self.paths.videos,
            (video.row() for video in videos),
            VIDEO_FIELDS,
            self.config.output.encoding,
        )
