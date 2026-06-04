from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import html
import random
import re
import time
from typing import Any, Iterable
from urllib.parse import urlencode

from .config import CrawlConfig
from .http import HttpClient
from .models import KeywordSpec, SearchHit, SearchMode, join_values
from .storage import (
    SEARCH_HIT_FIELDS,
    SEARCH_TASK_FIELDS,
    OutputPaths,
    append_rows,
    load_search_hits,
    read_rows,
    write_rows_atomic,
)
from .utils import canonical_video_url, normalize_bili_url, playwright_cookies, utc_now_iso


SEARCH_PAGE_URL = "https://search.bilibili.com/all"
SEARCH_API_URL = "https://api.bilibili.com/x/web-interface/search/type"


def crawl_search(config: CrawlConfig, paths: OutputPaths) -> list[SearchHit]:
    if config.search.provider == "playwright":
        return asyncio.run(_crawl_search_playwright(config, paths))
    if config.search.provider == "api":
        return _crawl_search_api(config, paths)
    raise ValueError(f"unsupported search provider: {config.search.provider}")


def make_search_page_url(keyword: str, order: str, page: int) -> str:
    params: dict[str, Any] = {
        "keyword": keyword,
        "from_source": "webtop_search",
        "spm_id_from": "333.1007",
        "search_source": "3",
    }
    if order:
        params["order"] = order
    if page > 1:
        params["page"] = page
        params["o"] = (page - 1) * 30
    return f"{SEARCH_PAGE_URL}?{urlencode(params)}"


def _load_resume_state(config: CrawlConfig, paths: OutputPaths) -> tuple[list[SearchHit], set[tuple[str, str, str, int, int]], set[tuple[str, str, int]]]:
    encoding = config.output.encoding
    if not config.search.resume:
        write_rows_atomic(paths.search_hits, [], SEARCH_HIT_FIELDS, encoding)
        write_rows_atomic(paths.search_tasks, [], SEARCH_TASK_FIELDS, encoding)
    hits = load_search_hits(paths.search_hits, encoding) if config.search.resume else []
    seen_hits = {hit.key() for hit in hits}
    finished_tasks: set[tuple[str, str, int]] = set()
    if config.search.resume:
        for row in read_rows(paths.search_tasks, encoding):
            if row.get("status") in {"success", "empty", "filtered_empty"}:
                finished_tasks.add((row.get("raw_keyword", ""), row.get("order", ""), int(row.get("page") or 1)))
    return hits, seen_hits, finished_tasks


def _tasks(config: CrawlConfig, finished: set[tuple[str, str, int]]) -> list[tuple[KeywordSpec, SearchMode, int]]:
    tasks = [
        (keyword, mode, page)
        for keyword in config.keywords
        for mode in config.search.modes
        for page in range(config.search.start_page, config.search.end_page + 1)
        if (keyword.raw_keyword, mode.order, page) not in finished
    ]
    return tasks[: config.search.max_tasks] if config.search.max_tasks is not None else tasks


async def _crawl_search_playwright(config: CrawlConfig, paths: OutputPaths) -> list[SearchHit]:
    try:
        from playwright.async_api import TimeoutError as PlaywrightTimeoutError
        from playwright.async_api import async_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright is required for search. Install requirements and run "
            "`playwright install chromium`, or set search.provider to `api`."
        ) from exc

    hits, seen_hits, finished = _load_resume_state(config, paths)
    tasks = _tasks(config, finished)
    print(f"search_tasks_pending={len(tasks)} provider=playwright")
    if not tasks:
        return hits

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=config.search.headless)
        context = await browser.new_context(user_agent=config.http.user_agent, locale="zh-CN")
        cookies = playwright_cookies(config.http.cookie_file)
        if cookies:
            await context.add_cookies(cookies)
        page = await context.new_page()

        for index, (keyword, mode, page_number) in enumerate(tasks, start=1):
            search_url = make_search_page_url(keyword.query_keyword, mode.order, page_number)
            crawled_at = utc_now_iso()
            status = "success"
            error = ""
            raw_count = 0
            new_hits: list[SearchHit] = []
            try:
                await page.goto(search_url, wait_until="domcontentloaded", timeout=45000)
                await page.wait_for_selector(
                    "div.bili-video-card, div.video-list, div.video-list-item",
                    timeout=15000,
                )
                for _ in range(config.search.scroll_steps):
                    await page.mouse.wheel(0, 1400)
                    await page.wait_for_timeout(max(250, config.search.wait_ms // 3))
                raw_rows = await _parse_video_items(page)
                raw_count = len(raw_rows)
                new_hits = _decorate_hits(raw_rows, keyword, mode, page_number, search_url, crawled_at)
                status = _empty_status(raw_count, new_hits, keyword)
            except PlaywrightTimeoutError as exc:
                status = "timeout"
                error = f"{type(exc).__name__}: {str(exc).strip()}"
            except Exception as exc:  # noqa: BLE001 - each task should be logged and isolated
                status = "failed"
                error = f"{type(exc).__name__}: {str(exc).strip()}"

            saved = _save_task(config, paths, hits, seen_hits, new_hits, keyword, mode, page_number, search_url, crawled_at, status, raw_count, error)
            print(
                f"search_task={index}/{len(tasks)} keyword={keyword.raw_keyword!r} "
                f"order={mode.label} page={page_number} status={status} saved={saved}"
            )
            await asyncio.sleep(_delay(config.search.delay_seconds, config.search.delay_jitter_seconds))

        await context.close()
        await browser.close()
    return hits


def _crawl_search_api(config: CrawlConfig, paths: OutputPaths) -> list[SearchHit]:
    hits, seen_hits, finished = _load_resume_state(config, paths)
    tasks = _tasks(config, finished)
    print(f"search_tasks_pending={len(tasks)} provider=api")
    client = HttpClient(config.http)
    for index, (keyword, mode, page_number) in enumerate(tasks, start=1):
        search_url = make_search_page_url(keyword.query_keyword, mode.order, page_number)
        crawled_at = utc_now_iso()
        status = "success"
        error = ""
        raw_rows: list[dict[str, Any]] = []
        try:
            payload = client.get_json(
                SEARCH_API_URL,
                params={
                    "search_type": "video",
                    "keyword": keyword.query_keyword,
                    "order": mode.order or "totalrank",
                    "page": page_number,
                },
                headers={"Referer": search_url},
            )
            if payload.get("code") != 0:
                raise RuntimeError(f"Bilibili search API error: {payload}")
            raw_rows = [_api_result_to_raw(row) for row in (payload.get("data", {}).get("result") or [])]
        except Exception as exc:  # noqa: BLE001 - each task should be logged and isolated
            status = "failed"
            error = f"{type(exc).__name__}: {str(exc).strip()}"
        new_hits = _decorate_hits(raw_rows, keyword, mode, page_number, search_url, crawled_at)
        if status == "success":
            status = _empty_status(len(raw_rows), new_hits, keyword)
        saved = _save_task(config, paths, hits, seen_hits, new_hits, keyword, mode, page_number, search_url, crawled_at, status, len(raw_rows), error)
        print(
            f"search_task={index}/{len(tasks)} keyword={keyword.raw_keyword!r} "
            f"order={mode.label} page={page_number} status={status} saved={saved}"
        )
        time.sleep(_delay(config.search.delay_seconds, config.search.delay_jitter_seconds))
    return hits


async def _parse_video_items(page: Any) -> list[dict[str, Any]]:
    return await page.eval_on_selector_all(
        "div.bili-video-card, div.video-list-item, div.video-item",
        """
        (cards) => cards.map((card) => {
          const info = card.querySelector('div.bili-video-card__info--right') || card;
          const titleLink = info.querySelector("a[href*='/video/']") || card.querySelector("a[href*='/video/']");
          const titleNode = info.querySelector('h3.bili-video-card__info--tit')
            || info.querySelector('.bili-video-card__info--tit')
            || titleLink;
          const bottom = info.querySelector('div.bili-video-card__info--bottom') || info;
          const ownerLink = bottom.querySelector('a.bili-video-card__info--owner')
            || bottom.querySelector("a[href*='space.bilibili.com']")
            || card.querySelector("a[href*='space.bilibili.com']");
          const upNameNode = ownerLink ? (
            ownerLink.querySelector('span.bili-video-card__info--author')
            || ownerLink.querySelector('.up-name')
            || ownerLink
          ) : null;
          const dateNode = bottom.querySelector('span.bili-video-card__info--date')
            || bottom.querySelector('.bili-video-card__info--date')
            || card.querySelector('.so-imgTag_rb')
            || null;
          return {
            title: titleNode ? (titleNode.getAttribute('title') || titleNode.textContent || '').trim() : '',
            video_url: titleLink ? titleLink.getAttribute('href') : '',
            up_name: upNameNode ? (upNameNode.textContent || '').trim() : '',
            up_space_url: ownerLink ? ownerLink.getAttribute('href') : '',
            publish_date_text: dateNode ? (dateNode.textContent || '').replace('·', '').trim() : ''
          };
        }).filter(Boolean)
        """,
    )


def _api_result_to_raw(row: dict[str, Any]) -> dict[str, Any]:
    timestamp = row.get("pubdate")
    published = ""
    if timestamp:
        published = datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat(timespec="seconds")
    title = html.unescape(re.sub(r"<[^>]+>", "", str(row.get("title") or "")))
    return {
        "title": title,
        "video_url": row.get("arcurl") or f"https://www.bilibili.com/video/{row.get('bvid', '')}/",
        "up_name": row.get("author") or "",
        "up_space_url": f"https://space.bilibili.com/{row.get('mid')}" if row.get("mid") else "",
        "publish_date_text": published,
    }


def _decorate_hits(
    raw_rows: Iterable[dict[str, Any]],
    keyword: KeywordSpec,
    mode: SearchMode,
    page_number: int,
    search_url: str,
    crawled_at: str,
) -> list[SearchHit]:
    hits: list[SearchHit] = []
    for raw in raw_rows:
        hit = SearchHit.from_raw(raw)
        if hit is None or not keyword.matches_title(hit.title):
            continue
        hit.up_space_url = normalize_bili_url(hit.up_space_url)
        hit.raw_keyword = keyword.raw_keyword
        hit.query_keyword = keyword.query_keyword
        hit.required_title_terms = keyword.required_title_terms
        hit.is_combo = keyword.is_combo
        hit.order_label = mode.label
        hit.order = mode.order
        hit.page = page_number
        hit.rank = len(hits) + 1
        hit.search_url = search_url
        hit.crawled_at = crawled_at
        hits.append(hit)
    return hits


def _empty_status(raw_count: int, hits: list[SearchHit], keyword: KeywordSpec) -> str:
    if hits:
        return "success"
    return "filtered_empty" if raw_count and keyword.is_combo else "empty"


def _save_task(
    config: CrawlConfig,
    paths: OutputPaths,
    hits: list[SearchHit],
    seen_hits: set[tuple[str, str, str, int, int]],
    new_hits: list[SearchHit],
    keyword: KeywordSpec,
    mode: SearchMode,
    page_number: int,
    search_url: str,
    crawled_at: str,
    status: str,
    raw_count: int,
    error: str,
) -> int:
    unique_hits = [hit for hit in new_hits if hit.key() not in seen_hits]
    for hit in unique_hits:
        seen_hits.add(hit.key())
        hits.append(hit)
    append_rows(paths.search_hits, (hit.row() for hit in unique_hits), SEARCH_HIT_FIELDS, config.output.encoding)
    append_rows(
        paths.search_tasks,
        [
            {
                "raw_keyword": keyword.raw_keyword,
                "query_keyword": keyword.query_keyword,
                "required_title_terms": join_values(keyword.required_title_terms),
                "is_combo": keyword.is_combo,
                "order_label": mode.label,
                "order": mode.order,
                "page": page_number,
                "search_url": search_url,
                "status": status,
                "raw_hit_count": raw_count,
                "saved_hit_count": len(unique_hits),
                "error": error,
                "crawled_at": crawled_at,
            }
        ],
        SEARCH_TASK_FIELDS,
        config.output.encoding,
    )
    return len(unique_hits)


def _delay(base: float, jitter: float) -> float:
    return max(0.0, base) + random.random() * max(0.0, jitter)
