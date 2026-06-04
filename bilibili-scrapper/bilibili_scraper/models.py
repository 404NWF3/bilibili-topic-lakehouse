from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any, Iterable, Sequence

from .utils import canonical_video_url, extract_bvid, parse_bool


@dataclass(frozen=True)
class KeywordSpec:
    raw_keyword: str
    query_keyword: str
    required_title_terms: tuple[str, ...] = ()

    @property
    def is_combo(self) -> bool:
        return bool(self.required_title_terms)

    @classmethod
    def parse(cls, value: str | dict[str, Any]) -> "KeywordSpec":
        if isinstance(value, dict):
            raw = str(value.get("keyword") or value.get("raw_keyword") or "").strip()
            query = str(value.get("query") or value.get("query_keyword") or raw).strip()
            terms = tuple(
                str(term).strip()
                for term in value.get("required_title_terms", [])
                if str(term).strip()
            )
            if not raw or not query:
                raise ValueError("keyword objects require non-empty keyword and query values")
            return cls(raw_keyword=raw, query_keyword=query, required_title_terms=terms)

        raw = str(value).strip()
        if not raw:
            raise ValueError("keywords must not be empty")
        if "+" not in raw:
            return cls(raw_keyword=raw, query_keyword=raw)

        terms = tuple(part.strip() for part in re.split(r"\s*\+\s*", raw) if part.strip())
        if not terms:
            raise ValueError(f"invalid combo keyword: {value!r}")
        return cls(raw_keyword=raw, query_keyword=" ".join(terms), required_title_terms=terms)

    def matches_title(self, title: str | None) -> bool:
        if not self.required_title_terms:
            return True
        normalized = normalize_title(title)
        return all(normalize_title(term) in normalized for term in self.required_title_terms)


def normalize_title(value: str | None) -> str:
    return re.sub(r"\s+", " ", str(value or "")).casefold()


@dataclass(frozen=True)
class SearchMode:
    order: str
    label: str


@dataclass
class SearchHit:
    title: str
    video_url: str
    bvid: str
    publish_date_text: str = ""
    up_name: str = ""
    up_space_url: str = ""
    raw_keyword: str = ""
    query_keyword: str = ""
    required_title_terms: tuple[str, ...] = ()
    is_combo: bool = False
    order_label: str = ""
    order: str = ""
    page: int = 1
    rank: int = 1
    search_url: str = ""
    crawled_at: str = ""

    @classmethod
    def from_raw(cls, row: dict[str, Any]) -> "SearchHit | None":
        video_url = canonical_video_url(row.get("video_url"))
        bvid = extract_bvid(video_url)
        if not video_url or not bvid:
            return None
        return cls(
            title=str(row.get("title") or "").strip(),
            video_url=video_url,
            bvid=bvid,
            publish_date_text=str(row.get("publish_date_text") or "").strip(),
            up_name=str(row.get("up_name") or "").strip(),
            up_space_url=str(row.get("up_space_url") or "").strip(),
        )

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "SearchHit":
        return cls(
            title=row.get("title", ""),
            video_url=row.get("video_url", ""),
            bvid=row.get("bvid", ""),
            publish_date_text=row.get("publish_date_text", ""),
            up_name=row.get("up_name", ""),
            up_space_url=row.get("up_space_url", ""),
            raw_keyword=row.get("raw_keyword", ""),
            query_keyword=row.get("query_keyword", ""),
            required_title_terms=split_joined(row.get("required_title_terms", "")),
            is_combo=parse_bool(row.get("is_combo")),
            order_label=row.get("order_label", ""),
            order=row.get("order", ""),
            page=int(row.get("page") or 1),
            rank=int(row.get("rank") or 1),
            search_url=row.get("search_url", ""),
            crawled_at=row.get("crawled_at", ""),
        )

    def row(self) -> dict[str, Any]:
        result = asdict(self)
        result["required_title_terms"] = join_values(self.required_title_terms)
        return result

    def key(self) -> tuple[str, str, str, int, int]:
        return self.bvid, self.raw_keyword, self.order, self.page, self.rank


@dataclass(frozen=True)
class VideoPage:
    cid: int
    page: int
    part: str


@dataclass
class VideoDetail:
    bvid: str
    aid: int | None = None
    cid: int | None = None
    title: str = ""
    description: str = ""
    published_at: str = ""
    up_name: str = ""
    up_space_url: str = ""
    view_count: int | None = None
    danmaku_count: int | None = None
    reply_count: int | None = None
    like_count: int | None = None
    coin_count: int | None = None
    favorite_count: int | None = None
    share_count: int | None = None
    pages: list[VideoPage] = field(default_factory=list)
    status: str = "success"
    error: str = ""
    provider: str = ""


@dataclass
class VideoRecord:
    bvid: str
    title: str
    video_url: str
    publish_date_text: str = ""
    up_name: str = ""
    up_space_url: str = ""
    search_hit_count: int = 0
    search_keywords: tuple[str, ...] = ()
    query_keywords: tuple[str, ...] = ()
    search_orders: tuple[str, ...] = ()
    search_sources_json: str = "[]"
    aid: int | None = None
    cid: int | None = None
    pages_json: str = "[]"
    published_at: str = ""
    description: str = ""
    view_count: int | None = None
    danmaku_count: int | None = None
    reply_count: int | None = None
    like_count: int | None = None
    coin_count: int | None = None
    favorite_count: int | None = None
    share_count: int | None = None
    detail_status: str = ""
    detail_error: str = ""
    detail_provider: str = ""
    detailed_at: str = ""

    @classmethod
    def from_hits(cls, hits: Sequence[SearchHit]) -> "VideoRecord":
        if not hits:
            raise ValueError("cannot build a video record without search hits")
        first = hits[0]
        sources = [
            {
                "raw_keyword": hit.raw_keyword,
                "query_keyword": hit.query_keyword,
                "required_title_terms": list(hit.required_title_terms),
                "order_label": hit.order_label,
                "order": hit.order,
                "page": hit.page,
                "rank": hit.rank,
                "search_url": hit.search_url,
                "crawled_at": hit.crawled_at,
            }
            for hit in hits
        ]
        return cls(
            bvid=first.bvid,
            title=first.title,
            video_url=first.video_url,
            publish_date_text=first.publish_date_text,
            up_name=first.up_name,
            up_space_url=first.up_space_url,
            search_hit_count=len(hits),
            search_keywords=unique_values(hit.raw_keyword for hit in hits),
            query_keywords=unique_values(hit.query_keyword for hit in hits),
            search_orders=unique_values(hit.order_label for hit in hits),
            search_sources_json=json.dumps(sources, ensure_ascii=False, separators=(",", ":")),
        )

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "VideoRecord":
        integer_fields = {
            "aid",
            "cid",
            "view_count",
            "danmaku_count",
            "reply_count",
            "like_count",
            "coin_count",
            "favorite_count",
            "share_count",
        }
        values: dict[str, Any] = dict(row)
        for name in integer_fields:
            values[name] = parse_optional_int(values.get(name))
        values["search_hit_count"] = int(values.get("search_hit_count") or 0)
        for name in ("search_keywords", "query_keywords", "search_orders"):
            values[name] = split_joined(values.get(name, ""))
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{key: values[key] for key in allowed if key in values})

    def apply_detail(self, detail: VideoDetail, detailed_at: str) -> None:
        self.aid = detail.aid
        self.cid = detail.cid
        self.title = detail.title or self.title
        self.description = detail.description
        self.published_at = detail.published_at
        self.up_name = detail.up_name or self.up_name
        self.up_space_url = detail.up_space_url or self.up_space_url
        self.view_count = detail.view_count
        self.danmaku_count = detail.danmaku_count
        self.reply_count = detail.reply_count
        self.like_count = detail.like_count
        self.coin_count = detail.coin_count
        self.favorite_count = detail.favorite_count
        self.share_count = detail.share_count
        self.pages_json = json.dumps(
            [asdict(page) for page in detail.pages],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self.detail_status = detail.status
        self.detail_error = detail.error
        self.detail_provider = detail.provider
        self.detailed_at = detailed_at

    def pages(self) -> list[VideoPage]:
        try:
            rows = json.loads(self.pages_json)
        except json.JSONDecodeError:
            return []
        return [
            VideoPage(cid=int(row["cid"]), page=int(row.get("page", 1)), part=str(row.get("part") or ""))
            for row in rows
            if row.get("cid")
        ]

    def row(self) -> dict[str, Any]:
        result = asdict(self)
        for name in ("search_keywords", "query_keywords", "search_orders"):
            result[name] = join_values(result[name])
        return result


def parse_optional_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def unique_values(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = str(value or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return tuple(result)


def join_values(values: Iterable[str]) -> str:
    return ";".join(str(value).strip() for value in values if str(value).strip())


def split_joined(value: str) -> tuple[str, ...]:
    return unique_values(str(value or "").split(";"))

