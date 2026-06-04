#!/usr/bin/env python3
"""Publish Bilibili video detail CSV rows to Kafka as JSON messages."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_DROPZONE = Path("data/dropzone/bilibili/video_details")
DEFAULT_TOPIC = "bili_video_raw"
DEFAULT_BOOTSTRAP = "localhost:29092"
BVID_COLUMN = "视频Bv号"
TIMESTAMPED_CSV_RE = re.compile(r"^(?P<timestamp>\d{8}_\d{6})_.*\.csv$")

EXPECTED_COLUMNS = (
    "视频名称",
    "视频URL",
    "视频Bv号",
    "视频发布日期",
    "视频up主名称",
    "视频up主space的url",
    "搜索词",
    "B站查询词",
    "标题必须包含",
    "是否组合检索",
    "搜索排序",
    "搜索排序参数",
    "搜索页码",
    "搜索页内序号",
    "搜索URL",
    "抓取时间",
    "视频详细发布时间",
    "视频简介",
    "视频播放数",
    "视频弹幕数",
    "视频评论数",
    "视频点赞数",
    "视频投币数",
    "视频收藏数",
    "视频转发数",
    "详情抓取状态",
    "详情抓取错误",
)


@dataclass
class DeliveryStats:
    sent_rows: int = 0
    failed_rows: int = 0
    errors: list[str] = field(default_factory=list)

    def callback(self, error: Any, message: Any) -> None:
        if error is None:
            self.sent_rows += 1
            return

        self.failed_rows += 1
        if len(self.errors) < 5:
            self.errors.append(str(error))


@dataclass
class RunStats:
    total_rows: int = 0
    valid_rows: int = 0
    skipped_rows: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Publish Bilibili video detail CSV rows to Kafka.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="CSV file to publish. Defaults to the latest file in --dropzone.",
    )
    parser.add_argument(
        "--dropzone",
        type=Path,
        default=DEFAULT_DROPZONE,
        help=f"CSV dropzone directory. Default: {DEFAULT_DROPZONE}",
    )
    parser.add_argument(
        "--topic",
        default=DEFAULT_TOPIC,
        help=f"Kafka topic. Default: {DEFAULT_TOPIC}",
    )
    parser.add_argument(
        "--bootstrap",
        default=DEFAULT_BOOTSTRAP,
        help=f"Kafka bootstrap servers. Default: {DEFAULT_BOOTSTRAP}",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and count CSV rows without publishing to Kafka.",
    )
    parser.add_argument(
        "--limit",
        type=positive_int,
        help="Process only the first N CSV rows for debugging.",
    )
    parser.add_argument(
        "--flush-timeout",
        type=float,
        default=60.0,
        help="Seconds to wait for Kafka delivery before exiting. Default: 60",
    )
    return parser.parse_args()


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def csv_sort_key(path: Path) -> tuple[datetime, int, str]:
    match = TIMESTAMPED_CSV_RE.match(path.name)
    timestamp = (
        datetime.strptime(match.group("timestamp"), "%Y%m%d_%H%M%S")
        if match
        else datetime.min
    )
    return timestamp, path.stat().st_mtime_ns, path.name


def select_input_file(input_path: Path | None, dropzone: Path) -> Path:
    if input_path is not None:
        if not input_path.is_file():
            raise FileNotFoundError(f"input CSV does not exist: {input_path}")
        return input_path

    csv_files = [path for path in dropzone.glob("*.csv") if path.is_file()]
    if not csv_files:
        raise FileNotFoundError(f"no CSV files found in dropzone: {dropzone}")
    return max(csv_files, key=csv_sort_key)


def validate_headers(fieldnames: list[str] | None) -> None:
    if not fieldnames:
        raise ValueError("CSV header is missing")
    if BVID_COLUMN not in fieldnames:
        raise ValueError(f"required CSV column is missing: {BVID_COLUMN}")

    missing_columns = [name for name in EXPECTED_COLUMNS if name not in fieldnames]
    if missing_columns:
        print(
            "warning_missing_columns=" + json.dumps(missing_columns, ensure_ascii=False),
            file=sys.stderr,
        )


def iter_messages(
    csv_path: Path,
    ingest_time: str,
    limit: int | None,
    stats: RunStats,
):
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        validate_headers(reader.fieldnames)

        for row_number, raw_row in enumerate(reader, start=1):
            if limit is not None and stats.total_rows >= limit:
                break

            stats.total_rows += 1
            bvid = (raw_row.get(BVID_COLUMN) or "").strip()
            if not bvid:
                stats.skipped_rows += 1
                continue

            stats.valid_rows += 1
            payload = {
                "source_file": csv_path.name,
                "ingest_time": ingest_time,
                "row_number": row_number,
                "raw": raw_row,
            }
            yield bvid, json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def create_producer(bootstrap_servers: str):
    try:
        from confluent_kafka import Producer
    except ImportError as exc:
        raise RuntimeError(
            "confluent-kafka is not installed; run `uv sync` or "
            "`pip install -r jobs/producer/requirements.txt`"
        ) from exc

    return Producer(
        {
            "bootstrap.servers": bootstrap_servers,
            "client.id": "bilibili-csv-to-kafka",
            "enable.idempotence": True,
            "acks": "all",
        }
    )


def print_summary(
    csv_path: Path,
    args: argparse.Namespace,
    ingest_time: str,
    run_stats: RunStats,
    delivery_stats: DeliveryStats,
    pending_rows: int,
) -> None:
    print(f"selected_file={csv_path}")
    print(f"topic={args.topic}")
    print(f"bootstrap={args.bootstrap}")
    print(f"ingest_time={ingest_time}")
    print(f"dry_run={str(args.dry_run).lower()}")
    print(f"total_rows={run_stats.total_rows}")
    print(f"valid_rows={run_stats.valid_rows}")
    print(f"sent_rows={delivery_stats.sent_rows}")
    print(f"skipped_rows={run_stats.skipped_rows}")
    print(f"failed_rows={delivery_stats.failed_rows}")
    print(f"pending_rows={pending_rows}")
    for error in delivery_stats.errors:
        print(f"delivery_error={error}", file=sys.stderr)


def main() -> int:
    args = parse_args()
    ingest_time = datetime.now().astimezone().isoformat(timespec="seconds")
    run_stats = RunStats()
    delivery_stats = DeliveryStats()

    try:
        csv_path = select_input_file(args.input, args.dropzone)
        messages = iter_messages(csv_path, ingest_time, args.limit, run_stats)

        if args.dry_run:
            for _ in messages:
                pass
            pending_rows = 0
        else:
            producer = create_producer(args.bootstrap)
            for bvid, payload in messages:
                while True:
                    try:
                        producer.produce(
                            topic=args.topic,
                            key=bvid.encode("utf-8"),
                            value=payload.encode("utf-8"),
                            on_delivery=delivery_stats.callback,
                        )
                        producer.poll(0)
                        break
                    except BufferError:
                        producer.poll(1)

            pending_rows = producer.flush(args.flush_timeout)

        print_summary(
            csv_path,
            args,
            ingest_time,
            run_stats,
            delivery_stats,
            pending_rows,
        )
        return 0 if delivery_stats.failed_rows == 0 and pending_rows == 0 else 1
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error={exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
