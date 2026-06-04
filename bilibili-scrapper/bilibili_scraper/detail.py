from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import random
import time
from typing import Any, Callable, Iterable

from .config import CrawlConfig
from .http import HttpClient
from .models import VideoDetail, VideoPage, VideoRecord
from .storage import CsvCacheError
from .utils import playwright_cookies, utc_now_iso


VIEW_API = "https://api.bilibili.com/x/web-interface/view"
CN_TZ = timezone(timedelta(hours=8))
SaveCallback = Callable[[], None]


class ApiDetailProvider:
    def __init__(self, client: HttpClient):
        self.client = client

    def fetch(self, bvid: str) -> VideoDetail:
        payload = self.client.get_json(
            VIEW_API,
            params={"bvid": bvid},
            headers={"Referer": f"https://www.bilibili.com/video/{bvid}/"},
        )
        if payload.get("code") != 0:
            raise RuntimeError(f"Bilibili view API error for {bvid}: {payload}")
        return detail_from_view_data(bvid, payload["data"], provider="api")


def detail_from_view_data(bvid: str, data: dict[str, Any], provider: str) -> VideoDetail:
    stat = data.get("stat") or {}
    owner = data.get("owner") or {}
    pages = [
        VideoPage(cid=int(row["cid"]), page=int(row.get("page", 1)), part=str(row.get("part") or ""))
        for row in (data.get("pages") or [])
        if row.get("cid")
    ]
    cid = _optional_int(data.get("cid"))
    if not pages and cid is not None:
        pages = [VideoPage(cid=cid, page=1, part=str(data.get("title") or "P1"))]
    return VideoDetail(
        bvid=bvid,
        aid=_optional_int(data.get("aid")),
        cid=cid,
        title=str(data.get("title") or ""),
        description=str(data.get("desc") or ""),
        published_at=_timestamp_text(data.get("pubdate")),
        up_name=str(owner.get("name") or ""),
        up_space_url=f"https://space.bilibili.com/{owner['mid']}" if owner.get("mid") else "",
        view_count=_optional_int(stat.get("view")),
        danmaku_count=_optional_int(stat.get("danmaku")),
        reply_count=_optional_int(stat.get("reply")),
        like_count=_optional_int(stat.get("like")),
        coin_count=_optional_int(stat.get("coin")),
        favorite_count=_optional_int(stat.get("favorite")),
        share_count=_optional_int(stat.get("share")),
        pages=pages,
        provider=provider,
    )


def enrich_details(config: CrawlConfig, records: list[VideoRecord], save: SaveCallback) -> None:
    active = pending_detail_records(config, records)
    print(f"detail_videos_pending={len(active)} provider={config.detail.provider}")
    if not active:
        return
    if config.detail.provider == "playwright":
        asyncio.run(_enrich_with_playwright(config, active, save))
        return
    if config.detail.provider != "api":
        raise ValueError(f"unsupported detail provider: {config.detail.provider}")

    provider = ApiDetailProvider(HttpClient(config.http))
    failed: list[VideoRecord] = []
    for index, record in enumerate(active, start=1):
        try:
            detail = provider.fetch(record.bvid)
        except Exception as exc:  # noqa: BLE001 - persist failures and continue the batch
            detail = VideoDetail(
                bvid=record.bvid,
                status="failed",
                error=f"{type(exc).__name__}: {str(exc).strip()}",
                provider="api",
            )
            failed.append(record)
        detail = _apply_and_save_detail(record, detail, save)
        print(f"detail_video={index}/{len(active)} bvid={record.bvid} status={detail.status} provider=api")
        time.sleep(_delay(config.detail.delay_seconds, config.detail.delay_jitter_seconds))

    if failed and config.detail.fallback_provider == "playwright":
        print(f"detail_fallback_pending={len(failed)} provider=playwright")
        asyncio.run(_enrich_with_playwright(config, failed, save))


async def _enrich_with_playwright(config: CrawlConfig, records: Iterable[VideoRecord], save: SaveCallback) -> None:
    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright detail fallback requires `pip install playwright` and "
            "`playwright install chromium`."
        ) from exc

    values = list(records)
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=config.search.headless)
        context = await browser.new_context(user_agent=config.http.user_agent, locale="zh-CN")
        cookies = playwright_cookies(config.http.cookie_file)
        if cookies:
            await context.add_cookies(cookies)
        page = await context.new_page()
        for index, record in enumerate(values, start=1):
            detail = await _fetch_page_detail(page, record.bvid, config.detail.wait_ms)
            detail = _apply_and_save_detail(record, detail, save)
            print(f"detail_video={index}/{len(values)} bvid={record.bvid} status={detail.status} provider=playwright")
            await asyncio.sleep(_delay(config.detail.delay_seconds, config.detail.delay_jitter_seconds))
        await context.close()
        await browser.close()


async def _fetch_page_detail(page: Any, bvid: str, wait_ms: int) -> VideoDetail:
    video_url = f"https://www.bilibili.com/video/{bvid}/"
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            await page.goto(video_url, wait_until="domcontentloaded", timeout=45000)
            await page.wait_for_selector(
                "div.pubdate-ip-text, #v_desc, div.video-toolbar-left-main, #arc_toolbar_report, #viewbox_report",
                timeout=18000,
            )
            await page.wait_for_timeout(wait_ms)
            data = await page.evaluate(
                """
                () => {
                  const root = window.__INITIAL_STATE__ || {};
                  return root.videoData || root.videoInfo || root.aidData || {};
                }
                """
            )
            if not data:
                raise RuntimeError("window.__INITIAL_STATE__ does not contain video data")
            return detail_from_view_data(bvid, data, provider="playwright")
        except Exception as exc:  # noqa: BLE001 - retry the page once
            last_error = exc
            if attempt == 0:
                await page.wait_for_timeout(900)
    return VideoDetail(
        bvid=bvid,
        status="failed",
        error=f"{type(last_error).__name__}: {str(last_error).strip()}" if last_error else "unknown page failure",
        provider="playwright",
    )


def _timestamp_text(value: Any) -> str:
    try:
        timestamp = int(value)
    except (TypeError, ValueError):
        return ""
    return datetime.fromtimestamp(timestamp, tz=CN_TZ).strftime("%Y-%m-%d %H:%M:%S") if timestamp > 0 else ""


def _optional_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _delay(base: float, jitter: float) -> float:
    return max(0.0, base) + random.random() * max(0.0, jitter)


def pending_detail_records(config: CrawlConfig, records: Iterable[VideoRecord]) -> list[VideoRecord]:
    if not config.detail.resume:
        return list(records)
    completed = {"success", "skipped"}
    if not config.detail.retry_failed:
        completed.add("failed")
    return [record for record in records if record.detail_status not in completed]


def _apply_and_save_detail(record: VideoRecord, detail: VideoDetail, save: SaveCallback) -> VideoDetail:
    detail = skip_unsafe_detail(detail)
    record.apply_detail(detail, utc_now_iso())
    try:
        save()
    except CsvCacheError as exc:
        detail = VideoDetail(
            bvid=record.bvid,
            status="skipped",
            error=f"unsafe CSV detail skipped: {exc}",
            provider=_clean_text(detail.provider),
        )
        record.apply_detail(detail, utc_now_iso())
        save()
    return detail


def skip_unsafe_detail(detail: VideoDetail) -> VideoDetail:
    fields = _nul_detail_fields(detail)
    if not fields:
        return detail
    return VideoDetail(
        bvid=detail.bvid,
        status="skipped",
        error=f"NUL byte in detail fields: {','.join(fields)}",
        provider=_clean_text(detail.provider),
    )


def _nul_detail_fields(detail: VideoDetail) -> list[str]:
    result = [
        field
        for field in ("title", "description", "published_at", "up_name", "up_space_url", "error", "provider")
        if "\x00" in str(getattr(detail, field) or "")
    ]
    result.extend(
        f"pages[{index}].part"
        for index, page in enumerate(detail.pages, start=1)
        if "\x00" in page.part
    )
    return result


def _clean_text(value: Any) -> str:
    return str(value or "").replace("\x00", "")
