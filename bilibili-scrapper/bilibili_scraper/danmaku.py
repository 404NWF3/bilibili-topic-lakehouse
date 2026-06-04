from __future__ import annotations

from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import gzip
import random
from threading import Lock, local
import time
from typing import Any, Callable
import xml.etree.ElementTree as ET
import zlib

from .config import CrawlConfig
from .detail import ApiDetailProvider, skip_unsafe_detail
from .http import HttpClient
from .models import VideoPage, VideoRecord
from .storage import (
    DANMAKU_FIELDS,
    DANMAKU_TASK_FIELDS,
    OutputPaths,
    append_rows,
    ensure_csv_schema,
    read_rows,
    write_rows_atomic,
)
from .utils import safe_filename, utc_now_iso


DM_API = "https://api.bilibili.com/x/v1/dm/list.so"
DM_FALLBACK_API = "https://comment.bilibili.com/{cid}.xml"
CN_TZ = timezone(timedelta(hours=8))
SaveCallback = Callable[[], None]


@dataclass(frozen=True)
class DanmakuTask:
    record: VideoRecord
    page: VideoPage
    video_index: int
    video_total: int


@dataclass(frozen=True)
class DownloadResult:
    xml_text: str
    endpoint: str
    attempt_count: int
    elapsed_ms: int
    fallback_used: bool


@dataclass(frozen=True)
class DanmakuTaskResult:
    task: DanmakuTask
    status: str
    rows: list[dict[str, Any]]
    xml_text: str
    endpoint: str
    attempt_count: int
    elapsed_ms: int
    fallback_used: bool
    error: str

    def log_row(self) -> dict[str, Any]:
        return {
            "bvid": self.task.record.bvid,
            "cid": self.task.page.cid,
            "page": self.task.page.page,
            "part": self.task.page.part,
            "status": self.status,
            "danmaku_count": len(self.rows),
            "endpoint": self.endpoint,
            "attempt_count": self.attempt_count,
            "elapsed_ms": self.elapsed_ms,
            "fallback_used": self.fallback_used,
            "error": self.error,
            "crawled_at": utc_now_iso(),
        }


@dataclass
class EndpointState:
    consecutive_failures: int = 0
    opened_until: float = 0.0


class CircuitBreaker:
    def __init__(self, threshold: int, cooldown_seconds: float):
        self.threshold = threshold
        self.cooldown_seconds = cooldown_seconds
        self._states: dict[str, EndpointState] = {}
        self._lock = Lock()

    def is_available(self, endpoint: str) -> bool:
        with self._lock:
            state = self._states.setdefault(endpoint, EndpointState())
            return time.monotonic() >= state.opened_until

    def record_success(self, endpoint: str) -> None:
        with self._lock:
            self._states[endpoint] = EndpointState()

    def record_failure(self, endpoint: str) -> None:
        with self._lock:
            state = self._states.setdefault(endpoint, EndpointState())
            state.consecutive_failures += 1
            if state.consecutive_failures >= self.threshold:
                state.opened_until = time.monotonic() + self.cooldown_seconds


class RateLimiter:
    def __init__(self, max_requests_per_second: float):
        self.interval_seconds = 1.0 / max_requests_per_second
        self._next_request_at = 0.0
        self._lock = Lock()

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait_seconds = max(0.0, self._next_request_at - now)
            if wait_seconds:
                time.sleep(wait_seconds)
            self._next_request_at = max(time.monotonic(), self._next_request_at) + self.interval_seconds


class DanmakuDownloadError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        attempt_count: int,
        elapsed_ms: int,
        fallback_used: bool,
    ):
        super().__init__(message)
        self.attempt_count = attempt_count
        self.elapsed_ms = elapsed_ms
        self.fallback_used = fallback_used


class DanmakuBatchWriter:
    def __init__(self, config: CrawlConfig, paths: OutputPaths):
        self.config = config
        self.paths = paths
        self.pending_rows: list[dict[str, Any]] = []
        self.pending_logs: list[dict[str, Any]] = []

    def add_result(self, result: DanmakuTaskResult) -> None:
        self.pending_rows.extend(result.rows)
        self.pending_logs.append(result.log_row())
        self.flush_if_needed()

    def add_log(self, row: dict[str, Any]) -> None:
        self.pending_logs.append(row)
        self.flush_if_needed()

    def flush_if_needed(self) -> None:
        if len(self.pending_logs) >= self.config.danmaku.batch_size:
            self.flush()

    def flush(self) -> None:
        append_rows(
            self.paths.danmaku,
            self.pending_rows,
            DANMAKU_FIELDS,
            self.config.output.encoding,
        )
        append_rows(
            self.paths.danmaku_tasks,
            self.pending_logs,
            DANMAKU_TASK_FIELDS,
            self.config.output.encoding,
        )
        self.pending_rows.clear()
        self.pending_logs.clear()


class DanmakuCrawler:
    def __init__(self, config: CrawlConfig, paths: OutputPaths):
        self.config = config
        self.paths = paths
        self.detail_provider = ApiDetailProvider(HttpClient(config.http))
        self.rate_limiter = RateLimiter(config.danmaku.max_requests_per_second)
        self.circuit_breaker = CircuitBreaker(
            config.danmaku.circuit_breaker_threshold,
            config.danmaku.circuit_breaker_cooldown_seconds,
        )
        self._thread_local = local()

    def crawl(self, records: list[VideoRecord], save_videos: SaveCallback) -> None:
        if not self.config.danmaku.resume:
            write_rows_atomic(self.paths.danmaku, [], DANMAKU_FIELDS, self.config.output.encoding)
            write_rows_atomic(self.paths.danmaku_tasks, [], DANMAKU_TASK_FIELDS, self.config.output.encoding)
        ensure_csv_schema(self.paths.danmaku_tasks, DANMAKU_TASK_FIELDS, self.config.output.encoding)

        writer = DanmakuBatchWriter(self.config, self.paths)
        finished = self._finished_tasks() if self.config.danmaku.resume else set()
        skipped_zero_videos = self._skipped_zero_videos() if self.config.danmaku.resume else set()
        skipped_detail_videos = self._skipped_detail_videos() if self.config.danmaku.resume else set()
        tasks, stats = self._build_tasks(
            records,
            save_videos,
            writer,
            finished,
            skipped_zero_videos,
            skipped_detail_videos,
        )
        writer.flush()

        print(
            f"danmaku_tasks_pending={len(tasks)} workers={self.config.danmaku.workers} "
            f"max_rps={self.config.danmaku.max_requests_per_second:g} "
            f"skipped_zero_videos={stats['skipped_zero_videos']} "
            f"skipped_detail_videos={stats['skipped_detail_videos']} "
            f"excluded_pages={stats['excluded_pages']}"
        )
        if not tasks:
            print("danmaku_rows_saved=0")
            return

        completed = 0
        total_rows = 0
        executor = ThreadPoolExecutor(
            max_workers=self.config.danmaku.workers,
            thread_name_prefix="danmaku",
        )
        task_iterator = iter(tasks)
        pending: dict[Future[DanmakuTaskResult], DanmakuTask] = {}
        try:
            self._fill_pending(executor, task_iterator, pending)
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    task = pending.pop(future)
                    result = future.result()
                    if result.status == "success" and self.config.danmaku.save_xml:
                        self._save_xml(task.record, task.page, result.xml_text)
                    writer.add_result(result)
                    completed += 1
                    total_rows += len(result.rows)
                    print(
                        f"danmaku_task={completed}/{len(tasks)} video={task.video_index}/{task.video_total} "
                        f"bvid={task.record.bvid} page={task.page.page} status={result.status} "
                        f"rows={len(result.rows)} endpoint={result.endpoint or '-'} "
                        f"attempts={result.attempt_count} elapsed_ms={result.elapsed_ms} "
                        f"fallback={str(result.fallback_used).lower()}"
                    )
                self._fill_pending(executor, task_iterator, pending)
        except KeyboardInterrupt:
            for future in pending:
                future.cancel()
            raise
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
            writer.flush()
        print(f"danmaku_rows_saved={total_rows}")

    def download_xml(self, bvid: str, cid: int) -> DownloadResult:
        headers = {"Referer": f"https://www.bilibili.com/video/{bvid}/"}
        started_at = time.perf_counter()
        errors: list[str] = []
        total_attempts = 0
        fallback_used = False
        endpoints = (
            ("primary", DM_API, {"oid": cid}, self.config.danmaku.primary_retries),
            ("fallback", DM_FALLBACK_API.format(cid=cid), None, self.config.danmaku.fallback_retries),
        )
        for endpoint, url, params, retries in endpoints:
            if endpoint == "fallback":
                fallback_used = True
            if not self.circuit_breaker.is_available(endpoint):
                errors.append(f"{endpoint} circuit open")
                continue

            endpoint_errors: list[str] = []
            for attempt in range(retries + 1):
                self.rate_limiter.acquire()
                total_attempts += 1
                try:
                    xml_text = decode_body(self._client().get_bytes(url, params=params, headers=headers))
                    if "<d " not in xml_text and "<i>" not in xml_text:
                        raise RuntimeError(f"unexpected content: {xml_text[:200]}")
                    self.circuit_breaker.record_success(endpoint)
                    return DownloadResult(
                        xml_text=xml_text,
                        endpoint=endpoint,
                        attempt_count=total_attempts,
                        elapsed_ms=_elapsed_ms(started_at),
                        fallback_used=fallback_used,
                    )
                except Exception as exc:  # noqa: BLE001 - endpoint fallback handles request failures
                    endpoint_errors.append(f"{type(exc).__name__}: {str(exc).strip()}")
                    if attempt < retries:
                        time.sleep(self.config.http.backoff_seconds * (2**attempt))

            self.circuit_breaker.record_failure(endpoint)
            errors.append(f"{endpoint} failed: {' | '.join(endpoint_errors)}")

        elapsed_ms = _elapsed_ms(started_at)
        raise DanmakuDownloadError(
            "\n".join(errors),
            attempt_count=total_attempts,
            elapsed_ms=elapsed_ms,
            fallback_used=fallback_used,
        )

    def _build_tasks(
        self,
        records: list[VideoRecord],
        save_videos: SaveCallback,
        writer: DanmakuBatchWriter,
        finished: set[tuple[str, int]],
        skipped_zero_videos: set[str],
        skipped_detail_videos: set[str] | None = None,
    ) -> tuple[list[DanmakuTask], dict[str, int]]:
        skipped_detail_videos = skipped_detail_videos if skipped_detail_videos is not None else set()
        tasks_by_video: list[list[DanmakuTask]] = []
        stats = {"skipped_zero_videos": 0, "skipped_detail_videos": 0, "excluded_pages": 0}
        video_total = len(records)
        changed_detail_count = 0
        for video_index, record in enumerate(records, start=1):
            if record.detail_status == "skipped":
                self._skip_unsafe_detail(record, writer, skipped_detail_videos)
                stats["skipped_detail_videos"] += 1
                continue
            if self._skip_zero_danmaku(record, writer, skipped_zero_videos):
                stats["skipped_zero_videos"] += 1
                continue
            pages = record.pages()
            if not pages:
                try:
                    self.rate_limiter.acquire()
                    detail = skip_unsafe_detail(self.detail_provider.fetch(record.bvid))
                    record.apply_detail(detail, utc_now_iso())
                    changed_detail_count += 1
                    if changed_detail_count % self.config.danmaku.batch_size == 0:
                        save_videos()
                    pages = detail.pages
                except Exception as exc:  # noqa: BLE001 - log this video and continue
                    writer.add_log(self._log_row(record, None, "failed", error=f"{type(exc).__name__}: {str(exc).strip()}"))
                    if not self.config.continue_on_error:
                        raise
                    continue
                if detail.status == "skipped":
                    self._skip_unsafe_detail(record, writer, skipped_detail_videos)
                    stats["skipped_detail_videos"] += 1
                    continue
                if self._skip_zero_danmaku(record, writer, skipped_zero_videos):
                    stats["skipped_zero_videos"] += 1
                    continue

            page_limit = self.config.danmaku.max_pages_per_video
            if page_limit is not None and len(pages) > page_limit:
                stats["excluded_pages"] += len(pages) - page_limit
                pages = pages[:page_limit]
            video_tasks = [
                DanmakuTask(record=record, page=page, video_index=video_index, video_total=video_total)
                for page in pages
                if (record.bvid, page.cid) not in finished
            ]
            if video_tasks:
                tasks_by_video.append(video_tasks)

        if changed_detail_count % self.config.danmaku.batch_size:
            save_videos()
        tasks = round_robin_tasks(tasks_by_video)
        if self.config.danmaku.max_tasks is not None:
            tasks = tasks[: self.config.danmaku.max_tasks]
        return tasks, stats

    def _skip_zero_danmaku(
        self,
        record: VideoRecord,
        writer: DanmakuBatchWriter,
        already_skipped: set[str],
    ) -> bool:
        if not self.config.danmaku.skip_zero_danmaku or record.danmaku_count != 0:
            return False
        if record.bvid not in already_skipped:
            writer.add_log(self._log_row(record, None, "skipped_zero_danmaku"))
            already_skipped.add(record.bvid)
        return True

    def _skip_unsafe_detail(
        self,
        record: VideoRecord,
        writer: DanmakuBatchWriter,
        already_skipped: set[str],
    ) -> None:
        if record.bvid not in already_skipped:
            writer.add_log(self._log_row(record, None, "skipped_unsafe_detail", error=record.detail_error))
            already_skipped.add(record.bvid)

    def _run_task(self, task: DanmakuTask) -> DanmakuTaskResult:
        try:
            download = self.download_xml(task.record.bvid, task.page.cid)
            rows = parse_xml(download.xml_text, task.record.bvid, task.record.aid, task.page)
            return DanmakuTaskResult(
                task=task,
                status="success",
                rows=rows,
                xml_text=download.xml_text,
                endpoint=download.endpoint,
                attempt_count=download.attempt_count,
                elapsed_ms=download.elapsed_ms,
                fallback_used=download.fallback_used,
                error="",
            )
        except DanmakuDownloadError as exc:
            return DanmakuTaskResult(
                task=task,
                status="failed",
                rows=[],
                xml_text="",
                endpoint="",
                attempt_count=exc.attempt_count,
                elapsed_ms=exc.elapsed_ms,
                fallback_used=exc.fallback_used,
                error=str(exc),
            )
        except Exception as exc:  # noqa: BLE001 - persist parse failures and continue the batch
            return DanmakuTaskResult(
                task=task,
                status="failed",
                rows=[],
                xml_text="",
                endpoint="",
                attempt_count=0,
                elapsed_ms=0,
                fallback_used=False,
                error=f"{type(exc).__name__}: {str(exc).strip()}",
            )
        finally:
            time.sleep(_delay(self.config.danmaku.delay_seconds, self.config.danmaku.delay_jitter_seconds))

    def _fill_pending(
        self,
        executor: ThreadPoolExecutor,
        tasks: Iterator[DanmakuTask],
        pending: dict[Future[DanmakuTaskResult], DanmakuTask],
    ) -> None:
        max_pending = self.config.danmaku.workers * 2
        while len(pending) < max_pending:
            try:
                task = next(tasks)
            except StopIteration:
                return
            pending[executor.submit(self._run_task, task)] = task

    def _client(self) -> HttpClient:
        client = getattr(self._thread_local, "client", None)
        if client is None:
            client = HttpClient(replace(self.config.http, retries=0))
            self._thread_local.client = client
        return client

    def _finished_tasks(self) -> set[tuple[str, int]]:
        return {
            (row.get("bvid", ""), int(row.get("cid") or 0))
            for row in read_rows(self.paths.danmaku_tasks, self.config.output.encoding)
            if row.get("status") == "success"
        }

    def _skipped_zero_videos(self) -> set[str]:
        return {
            row.get("bvid", "")
            for row in read_rows(self.paths.danmaku_tasks, self.config.output.encoding)
            if row.get("status") == "skipped_zero_danmaku"
        }

    def _skipped_detail_videos(self) -> set[str]:
        return {
            row.get("bvid", "")
            for row in read_rows(self.paths.danmaku_tasks, self.config.output.encoding)
            if row.get("status") == "skipped_unsafe_detail"
        }

    def _save_xml(self, record: VideoRecord, page: VideoPage, xml_text: str) -> None:
        folder = self.paths.xml / f"{record.bvid}_{safe_filename(record.title)}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"P{page.page:02d}_{page.cid}.xml").write_text(xml_text, encoding="utf-8")

    @staticmethod
    def _log_row(
        record: VideoRecord,
        page: VideoPage | None,
        status: str,
        *,
        error: str = "",
    ) -> dict[str, Any]:
        return {
            "bvid": record.bvid,
            "cid": page.cid if page else "",
            "page": page.page if page else "",
            "part": page.part if page else "",
            "status": status,
            "danmaku_count": 0,
            "endpoint": "",
            "attempt_count": 0,
            "elapsed_ms": 0,
            "fallback_used": False,
            "error": error,
            "crawled_at": utc_now_iso(),
        }


def round_robin_tasks(tasks_by_video: Iterable[list[DanmakuTask]]) -> list[DanmakuTask]:
    groups = [tasks for tasks in tasks_by_video if tasks]
    max_pages = max((len(tasks) for tasks in groups), default=0)
    return [
        tasks[page_index]
        for page_index in range(max_pages)
        for tasks in groups
        if page_index < len(tasks)
    ]


def decode_body(raw: bytes) -> str:
    decoders = (
        lambda data: data.decode("utf-8"),
        lambda data: zlib.decompress(data).decode("utf-8"),
        lambda data: zlib.decompress(data, -zlib.MAX_WBITS).decode("utf-8"),
        lambda data: gzip.decompress(data).decode("utf-8"),
    )
    last_error: Exception | None = None
    for decoder in decoders:
        try:
            return decoder(raw)
        except Exception as exc:  # noqa: BLE001 - probe all supported encodings
            last_error = exc
    raise RuntimeError(f"cannot decode danmaku body: {last_error}")


def parse_xml(xml_text: str, bvid: str, aid: int | None, page: VideoPage) -> list[dict[str, Any]]:
    root = ET.fromstring(xml_text)
    rows: list[dict[str, Any]] = []
    for node in root.findall("d"):
        values = node.attrib.get("p", "").split(",")
        values += [""] * max(0, 9 - len(values))
        rows.append(
            {
                "bvid": bvid,
                "aid": aid or "",
                "cid": page.cid,
                "page": page.page,
                "part": page.part,
                "progress_sec": values[0],
                "mode": values[1],
                "font_size": values[2],
                "color": values[3],
                "ctime": values[4],
                "send_time": _send_time(values[4]),
                "pool": values[5],
                "mid_hash": values[6],
                "dmid": values[7],
                "weight": values[8],
                "content": node.text or "",
            }
        )
    return rows


def _send_time(value: str) -> str:
    try:
        return datetime.fromtimestamp(int(value), tz=CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError):
        return ""


def _elapsed_ms(started_at: float) -> int:
    return round((time.perf_counter() - started_at) * 1000)


def _delay(base: float, jitter: float) -> float:
    return max(0.0, base) + random.random() * max(0.0, jitter)
