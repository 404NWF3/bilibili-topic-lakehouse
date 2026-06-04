from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import fields
from datetime import datetime
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Iterable, Sequence

from .models import SearchHit, VideoRecord


CSV_FIELD_SIZE_LIMIT = 2_147_483_647
LOCK_TIMEOUT_SECONDS = 30.0
STALE_LOCK_SECONDS = 300.0
BVID_PATTERN = re.compile(r"BV[0-9A-Za-z]+")

csv.field_size_limit(CSV_FIELD_SIZE_LIMIT)

SEARCH_HIT_FIELDS = tuple(field.name for field in fields(SearchHit))
VIDEO_FIELDS = tuple(field.name for field in fields(VideoRecord))
SEARCH_TASK_FIELDS = (
    "raw_keyword",
    "query_keyword",
    "required_title_terms",
    "is_combo",
    "order_label",
    "order",
    "page",
    "search_url",
    "status",
    "raw_hit_count",
    "saved_hit_count",
    "error",
    "crawled_at",
)
DANMAKU_FIELDS = (
    "bvid",
    "aid",
    "cid",
    "page",
    "part",
    "progress_sec",
    "mode",
    "font_size",
    "color",
    "ctime",
    "send_time",
    "pool",
    "mid_hash",
    "dmid",
    "weight",
    "content",
)
DANMAKU_TASK_FIELDS = (
    "bvid",
    "cid",
    "page",
    "part",
    "status",
    "danmaku_count",
    "endpoint",
    "attempt_count",
    "elapsed_ms",
    "fallback_used",
    "error",
    "crawled_at",
)


class CsvCacheError(RuntimeError):
    """Raised when an existing CSV cache cannot be loaded safely."""


class OutputPaths:
    def __init__(self, directory: Path):
        self.directory = directory
        self.search_hits = directory / "search_hits.csv"
        self.search_tasks = directory / "search_tasks.csv"
        self.videos = directory / "videos.csv"
        self.danmaku = directory / "danmaku.csv"
        self.danmaku_tasks = directory / "danmaku_tasks.csv"
        self.xml = directory / "xml"
        self.manifest = directory / "manifest.json"

    def ensure(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)


@contextmanager
def _path_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f"{path.name}.lock")
    token = f"{os.getpid()}-{time.time_ns()}"
    deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
    while True:
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                is_stale = time.time() - lock_path.stat().st_mtime > STALE_LOCK_SECONDS
            except FileNotFoundError:
                continue
            if is_stale:
                try:
                    lock_path.unlink()
                except FileNotFoundError:
                    pass
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for CSV lock: {lock_path}")
            time.sleep(0.1)
            continue
        with os.fdopen(descriptor, "w", encoding="ascii") as handle:
            handle.write(token)
        break
    try:
        yield
    finally:
        try:
            if lock_path.read_text(encoding="ascii") == token:
                lock_path.unlink()
        except FileNotFoundError:
            pass


def _validate_rows(path: Path, rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    values = list(rows)
    for row_number, row in enumerate(values, start=2):
        for field, value in row.items():
            cells = value if isinstance(value, list) else [value]
            if any("\x00" in str(cell or "") for cell in cells):
                raise CsvCacheError(f"{path} contains a NUL byte at row {row_number}, field {field!r}")
    return values


def _sanitize_read_rows(path: Path, rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    cleaned_cells = 0
    for row in rows:
        cleaned: dict[str, Any] = {}
        for field, value in row.items():
            if isinstance(value, list):
                cleaned_value = [str(cell or "").replace("\x00", "") for cell in value]
            else:
                cleaned_value = str(value or "").replace("\x00", "")
            if cleaned_value != value:
                cleaned_cells += 1
            cleaned[field] = cleaned_value
        values.append(cleaned)
    if cleaned_cells:
        print(f"warning=csv_nul_bytes_removed path={path} cells={cleaned_cells}")
    return values


def _read_rows_unlocked(path: Path, encoding: str) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        with path.open("r", encoding=encoding, newline="") as handle:
            return _sanitize_read_rows(path, csv.DictReader(handle))
    except (csv.Error, UnicodeError) as exc:
        raise CsvCacheError(f"cannot read CSV cache {path}: {exc}") from exc


def read_rows(path: Path, encoding: str = "utf-8-sig") -> list[dict[str, str]]:
    with _path_lock(path):
        return _read_rows_unlocked(path, encoding)


def append_rows(
    path: Path,
    rows: Iterable[dict[str, Any]],
    fieldnames: Sequence[str],
    encoding: str = "utf-8-sig",
) -> int:
    values = list(rows)
    if not values:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    _validate_rows(path, values)
    with _path_lock(path):
        write_header = not path.exists() or path.stat().st_size == 0
        with path.open("a", encoding=encoding, newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerows(values)
            handle.flush()
            os.fsync(handle.fileno())
    return len(values)


def _write_rows_atomic_unlocked(
    path: Path,
    rows: Iterable[dict[str, Any]],
    fieldnames: Sequence[str],
    encoding: str = "utf-8-sig",
) -> None:
    values = _validate_rows(path, rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding=encoding,
            newline="",
            dir=path.parent,
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(values)
            handle.flush()
            os.fsync(handle.fileno())
        temp_path.replace(path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def write_rows_atomic(
    path: Path,
    rows: Iterable[dict[str, Any]],
    fieldnames: Sequence[str],
    encoding: str = "utf-8-sig",
) -> None:
    with _path_lock(path):
        _write_rows_atomic_unlocked(path, rows, fieldnames, encoding)


def ensure_csv_schema(
    path: Path,
    fieldnames: Sequence[str],
    encoding: str = "utf-8-sig",
) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    with _path_lock(path):
        with path.open("r", encoding=encoding, newline="") as handle:
            existing = next(csv.reader(handle), [])
        if tuple(existing) == tuple(fieldnames):
            return
        rows = _read_rows_unlocked(path, encoding)
        _write_rows_atomic_unlocked(
            path,
            ({field: row.get(field, "") for field in fieldnames} for row in rows),
            fieldnames,
            encoding,
        )


def quarantine_corrupt_csv(path: Path) -> Path | None:
    if not path.exists():
        return None
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(f"{path.name}.corrupt-{timestamp}")
    suffix = 1
    while backup.exists():
        backup = path.with_name(f"{path.name}.corrupt-{timestamp}-{suffix}")
        suffix += 1
    with _path_lock(path):
        if not path.exists():
            return None
        path.replace(backup)
    return backup


def load_search_hits(path: Path, encoding: str) -> list[SearchHit]:
    return [
        SearchHit.from_row(row)
        for row in _validated_bvid_rows(path, read_rows(path, encoding))
    ]


def load_videos(path: Path, encoding: str) -> list[VideoRecord]:
    return [
        VideoRecord.from_row(row)
        for row in _validated_bvid_rows(path, read_rows(path, encoding))
    ]


def _validated_bvid_rows(path: Path, rows: Iterable[dict[str, str]]) -> Iterable[dict[str, str]]:
    for row_number, row in enumerate(rows, start=2):
        bvid = row.get("bvid", "")
        if not BVID_PATTERN.fullmatch(bvid):
            raise CsvCacheError(f"{path} contains an invalid bvid at row {row_number}: {bvid!r}")
        yield row


def dedupe_rows(rows: Iterable[dict[str, Any]], key_fields: Sequence[str]) -> list[dict[str, Any]]:
    result: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        result[tuple(row.get(field) for field in key_fields)] = row
    return list(result.values())
