from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from .config import CrawlConfig, DanmakuConfig, HttpConfig, OutputConfig, load_config, write_example_config
from .danmaku import DanmakuCrawler
from .models import KeywordSpec, VideoRecord
from .pipeline import CrawlPipeline
from .storage import OutputPaths, VIDEO_FIELDS, write_rows_atomic


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "init-config":
            write_example_config(args.path)
            print(f"example_config={args.path.resolve()}")
            return 0
        if args.command == "run":
            config = _apply_run_overrides(load_config(args.config), args)
            summary = CrawlPipeline(config).run(stage=args.stage)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
        if args.command == "danmaku":
            return _run_single_danmaku(args)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"error={type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    parser.error("missing command")
    return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Configurable Bilibili crawler")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init-config", help="write an example JSON configuration file")
    init_parser.add_argument("path", type=Path, nargs="?", default=Path("bilibili-crawler.json"))

    run_parser = subparsers.add_parser("run", help="run one or all crawler stages")
    run_parser.add_argument("--config", type=Path, default=Path("bilibili-crawler.json"))
    run_parser.add_argument("--stage", choices=("all", "search", "detail", "danmaku"), default="all")
    run_parser.add_argument("--keyword", action="append", help="override config keywords; repeat for more than one")
    run_parser.add_argument("--max-videos", type=_positive_int, help="limit detail and danmaku work for a smoke test")
    run_parser.add_argument("--no-resume", action="store_true", help="do not skip successful cached tasks")
    run_parser.add_argument(
        "--retry-failed-details",
        action="store_true",
        help="retry cached detail failures while resuming; skipped unsafe rows stay skipped",
    )

    danmaku_parser = subparsers.add_parser("danmaku", help="download danmaku for one BV id")
    danmaku_parser.add_argument("--bvid", required=True)
    danmaku_parser.add_argument("--out", type=Path, default=Path("bili_danmaku_output"))
    danmaku_parser.add_argument("--proxy", default="")
    danmaku_parser.add_argument("--cookie-file", type=Path)
    danmaku_parser.add_argument("--no-xml", action="store_true")
    danmaku_parser.add_argument("--no-resume", action="store_true")
    danmaku_parser.add_argument("--workers", type=_positive_int, default=4)
    danmaku_parser.add_argument("--max-rps", type=_positive_float, default=2.0)
    danmaku_parser.add_argument("--max-pages", type=_positive_int)
    danmaku_parser.add_argument("--max-tasks", type=_positive_int)
    return parser


def _apply_run_overrides(config: CrawlConfig, args: argparse.Namespace) -> CrawlConfig:
    if args.keyword:
        config.keywords = tuple(KeywordSpec.parse(value) for value in args.keyword)
    if args.max_videos is not None:
        config.max_videos = args.max_videos
    if args.no_resume:
        config.search = replace(config.search, resume=False)
        config.detail = replace(config.detail, resume=False)
        config.danmaku = replace(config.danmaku, resume=False)
    if args.retry_failed_details:
        config.detail = replace(config.detail, retry_failed=True)
    return config


def _run_single_danmaku(args: argparse.Namespace) -> int:
    output = OutputConfig(directory=args.out.resolve())
    config = CrawlConfig(
        keywords=(KeywordSpec.parse("single-video"),),
        http=HttpConfig(proxy=args.proxy, cookie_file=args.cookie_file),
        danmaku=DanmakuConfig(
            save_xml=not args.no_xml,
            resume=not args.no_resume,
            workers=args.workers,
            max_requests_per_second=args.max_rps,
            max_pages_per_video=args.max_pages,
            max_tasks=args.max_tasks,
        ),
        output=output,
        max_videos=1,
    )
    paths = OutputPaths(output.directory)
    paths.ensure()
    record = VideoRecord(
        bvid=args.bvid,
        title=args.bvid,
        video_url=f"https://www.bilibili.com/video/{args.bvid}/",
    )
    crawler = DanmakuCrawler(config, paths)
    crawler.crawl(
        [record],
        lambda: write_rows_atomic(paths.videos, [record.row()], VIDEO_FIELDS, output.encoding),
    )
    write_rows_atomic(paths.videos, [record.row()], VIDEO_FIELDS, output.encoding)
    print(f"output_directory={paths.directory}")
    return 0


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed
