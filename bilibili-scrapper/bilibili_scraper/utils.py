from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse


USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/123.0.0.0 Safari/537.36"
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_bili_url(raw_url: Any) -> str:
    value = str(raw_url or "").strip()
    if value.startswith("//"):
        return f"https:{value}"
    if value.startswith("/"):
        return f"https://www.bilibili.com{value}"
    return value


def extract_bvid(video_url: Any) -> str:
    value = str(video_url or "")
    match = re.search(r"(BV[0-9A-Za-z]+)", value)
    if match:
        return match.group(1)
    for segment in urlparse(value).path.split("/"):
        if segment.startswith("BV") and len(segment) >= 4:
            return segment
    return ""


def canonical_video_url(raw_url: Any) -> str:
    bvid = extract_bvid(normalize_bili_url(raw_url))
    return f"https://www.bilibili.com/video/{bvid}/" if bvid else ""


def safe_filename(value: str, max_length: int = 80) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", str(value))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return (cleaned[:max_length] or "untitled").rstrip(". ")


def parse_cookie_header(path: Path | None) -> str:
    if path is None or not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def playwright_cookies(path: Path | None) -> list[dict[str, str]]:
    header = parse_cookie_header(path)
    result: list[dict[str, str]] = []
    for item in header.split(";"):
        if "=" not in item:
            continue
        name, value = item.split("=", 1)
        if name.strip():
            result.append(
                {
                    "name": name.strip(),
                    "value": value.strip(),
                    "domain": ".bilibili.com",
                    "path": "/",
                }
            )
    return result


def parse_bool(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}

