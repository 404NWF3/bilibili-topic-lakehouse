from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

from .models import KeywordSpec, SearchMode
from .utils import USER_AGENT


DEFAULT_SEARCH_MODES = (
    SearchMode(order="", label="comprehensive"),
    SearchMode(order="click", label="most_views"),
    SearchMode(order="pubdate", label="latest"),
    SearchMode(order="dm", label="most_danmaku"),
    SearchMode(order="stow", label="most_favorites"),
)


@dataclass
class HttpConfig:
    timeout_seconds: float = 25.0
    retries: int = 3
    backoff_seconds: float = 1.0
    proxy: str = ""
    cookie_file: Path | None = None
    user_agent: str = USER_AGENT


@dataclass
class SearchConfig:
    enabled: bool = True
    provider: str = "playwright"
    modes: tuple[SearchMode, ...] = DEFAULT_SEARCH_MODES
    start_page: int = 1
    end_page: int = 1
    headless: bool = True
    wait_ms: int = 1500
    scroll_steps: int = 3
    delay_seconds: float = 1.0
    delay_jitter_seconds: float = 0.6
    max_tasks: int | None = None
    resume: bool = True


@dataclass
class DetailConfig:
    enabled: bool = True
    provider: str = "api"
    fallback_provider: str = ""
    delay_seconds: float = 0.8
    delay_jitter_seconds: float = 0.6
    wait_ms: int = 1200
    resume: bool = True
    retry_failed: bool = False


@dataclass
class DanmakuConfig:
    enabled: bool = True
    save_xml: bool = True
    workers: int = 4
    max_requests_per_second: float = 2.0
    batch_size: int = 50
    primary_retries: int = 0
    fallback_retries: int = 1
    circuit_breaker_threshold: int = 3
    circuit_breaker_cooldown_seconds: float = 300.0
    skip_zero_danmaku: bool = True
    max_pages_per_video: int | None = None
    max_tasks: int | None = None
    delay_seconds: float = 0.0
    delay_jitter_seconds: float = 0.0
    resume: bool = True


@dataclass
class OutputConfig:
    directory: Path = Path("bilibili_output")
    encoding: str = "utf-8-sig"


@dataclass
class CrawlConfig:
    keywords: tuple[KeywordSpec, ...]
    http: HttpConfig = field(default_factory=HttpConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    detail: DetailConfig = field(default_factory=DetailConfig)
    danmaku: DanmakuConfig = field(default_factory=DanmakuConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    max_videos: int | None = None
    continue_on_error: bool = True


def load_config(path: Path) -> CrawlConfig:
    config_path = path.resolve()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    base_dir = config_path.parent
    keywords = tuple(KeywordSpec.parse(value) for value in raw.get("keywords", []))
    if not keywords:
        raise ValueError("config requires at least one keyword")

    http_raw = raw.get("http", {})
    cookie_value = http_raw.get("cookie_file")
    cookie_file = _resolve_optional_path(base_dir, cookie_value)
    http = HttpConfig(
        timeout_seconds=float(http_raw.get("timeout_seconds", 25.0)),
        retries=int(http_raw.get("retries", 3)),
        backoff_seconds=float(http_raw.get("backoff_seconds", 1.0)),
        proxy=str(http_raw.get("proxy", "")),
        cookie_file=cookie_file,
        user_agent=str(http_raw.get("user_agent", USER_AGENT)),
    )

    search_raw = raw.get("search", {})
    mode_rows = search_raw.get("modes")
    modes = (
        tuple(
            SearchMode(order=str(item.get("order", "")), label=str(item.get("label") or item.get("order") or "comprehensive"))
            for item in mode_rows
        )
        if mode_rows
        else DEFAULT_SEARCH_MODES
    )
    search = SearchConfig(
        enabled=bool(search_raw.get("enabled", True)),
        provider=str(search_raw.get("provider", "playwright")),
        modes=modes,
        start_page=int(search_raw.get("start_page", 1)),
        end_page=int(search_raw.get("end_page", 1)),
        headless=bool(search_raw.get("headless", True)),
        wait_ms=int(search_raw.get("wait_ms", 1500)),
        scroll_steps=int(search_raw.get("scroll_steps", 3)),
        delay_seconds=float(search_raw.get("delay_seconds", 1.0)),
        delay_jitter_seconds=float(search_raw.get("delay_jitter_seconds", 0.6)),
        max_tasks=_optional_int(search_raw.get("max_tasks")),
        resume=bool(search_raw.get("resume", True)),
    )
    if search.start_page <= 0 or search.end_page < search.start_page:
        raise ValueError("search page range is invalid")

    detail_raw = raw.get("detail", {})
    detail = DetailConfig(
        enabled=bool(detail_raw.get("enabled", True)),
        provider=str(detail_raw.get("provider", "api")),
        fallback_provider=str(detail_raw.get("fallback_provider", "")),
        delay_seconds=float(detail_raw.get("delay_seconds", 0.8)),
        delay_jitter_seconds=float(detail_raw.get("delay_jitter_seconds", 0.6)),
        wait_ms=int(detail_raw.get("wait_ms", 1200)),
        resume=bool(detail_raw.get("resume", True)),
        retry_failed=bool(detail_raw.get("retry_failed", False)),
    )

    danmaku_raw = raw.get("danmaku", {})
    danmaku = DanmakuConfig(
        enabled=bool(danmaku_raw.get("enabled", True)),
        save_xml=bool(danmaku_raw.get("save_xml", True)),
        workers=int(danmaku_raw.get("workers", 4)),
        max_requests_per_second=float(danmaku_raw.get("max_requests_per_second", 2.0)),
        batch_size=int(danmaku_raw.get("batch_size", 50)),
        primary_retries=int(danmaku_raw.get("primary_retries", 0)),
        fallback_retries=int(danmaku_raw.get("fallback_retries", 1)),
        circuit_breaker_threshold=int(danmaku_raw.get("circuit_breaker_threshold", 3)),
        circuit_breaker_cooldown_seconds=float(danmaku_raw.get("circuit_breaker_cooldown_seconds", 300.0)),
        skip_zero_danmaku=bool(danmaku_raw.get("skip_zero_danmaku", True)),
        max_pages_per_video=_optional_int(danmaku_raw.get("max_pages_per_video")),
        max_tasks=_optional_int(danmaku_raw.get("max_tasks")),
        delay_seconds=float(danmaku_raw.get("delay_seconds", 0.0)),
        delay_jitter_seconds=float(danmaku_raw.get("delay_jitter_seconds", 0.0)),
        resume=bool(danmaku_raw.get("resume", True)),
    )
    if danmaku.workers <= 0:
        raise ValueError("danmaku.workers must be greater than zero")
    if danmaku.max_requests_per_second <= 0:
        raise ValueError("danmaku.max_requests_per_second must be greater than zero")
    if danmaku.batch_size <= 0:
        raise ValueError("danmaku.batch_size must be greater than zero")
    if danmaku.primary_retries < 0 or danmaku.fallback_retries < 0:
        raise ValueError("danmaku endpoint retries must not be negative")
    if danmaku.circuit_breaker_threshold <= 0:
        raise ValueError("danmaku.circuit_breaker_threshold must be greater than zero")
    if danmaku.circuit_breaker_cooldown_seconds < 0:
        raise ValueError("danmaku.circuit_breaker_cooldown_seconds must not be negative")

    output_raw = raw.get("output", {})
    output_dir = Path(output_raw.get("directory", "bilibili_output"))
    if not output_dir.is_absolute():
        output_dir = base_dir / output_dir
    output = OutputConfig(
        directory=output_dir.resolve(),
        encoding=str(output_raw.get("encoding", "utf-8-sig")),
    )

    return CrawlConfig(
        keywords=keywords,
        http=http,
        search=search,
        detail=detail,
        danmaku=danmaku,
        output=output,
        max_videos=_optional_int(raw.get("max_videos")),
        continue_on_error=bool(raw.get("continue_on_error", True)),
    )


def write_example_config(path: Path) -> None:
    content = {
        "keywords": [
            "OpenClaw",
            "OpenClaw + Docker",
            {
                "keyword": "AI Agent tutorial",
                "query": "AI Agent tutorial",
                "required_title_terms": ["AI", "Agent"],
            },
        ],
        "max_videos": 20,
        "continue_on_error": True,
        "http": {
            "timeout_seconds": 25,
            "retries": 3,
            "backoff_seconds": 1,
            "proxy": "",
            "cookie_file": "bilibili_cookies.txt",
        },
        "search": {
            "enabled": True,
            "provider": "playwright",
            "start_page": 1,
            "end_page": 1,
            "headless": True,
            "wait_ms": 1500,
            "scroll_steps": 3,
            "delay_seconds": 1,
            "delay_jitter_seconds": 0.6,
            "max_tasks": None,
        },
        "detail": {
            "enabled": True,
            "provider": "api",
            "fallback_provider": "",
            "delay_seconds": 0.8,
            "delay_jitter_seconds": 0.6,
            "retry_failed": False,
        },
        "danmaku": {
            "enabled": True,
            "save_xml": True,
            "workers": 4,
            "max_requests_per_second": 2,
            "batch_size": 50,
            "primary_retries": 0,
            "fallback_retries": 1,
            "circuit_breaker_threshold": 3,
            "circuit_breaker_cooldown_seconds": 300,
            "skip_zero_danmaku": True,
            "max_pages_per_video": None,
            "max_tasks": None,
            "delay_seconds": 0,
            "delay_jitter_seconds": 0,
        },
        "output": {"directory": "bilibili_output", "encoding": "utf-8-sig"},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def config_to_dict(config: CrawlConfig) -> dict[str, Any]:
    return asdict(config)


def _optional_int(value: Any) -> int | None:
    return None if value in (None, "") else int(value)


def _resolve_optional_path(base_dir: Path, value: Any) -> Path | None:
    if not value:
        return None
    path = Path(str(value))
    return (base_dir / path).resolve() if not path.is_absolute() else path.resolve()
