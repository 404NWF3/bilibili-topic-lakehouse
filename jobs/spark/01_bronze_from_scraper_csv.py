#!/usr/bin/env python3
"""Load the new Bilibili scraper CSV outputs into Bronze Iceberg raw tables."""

from __future__ import annotations

import argparse
from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

from common.spark_session import DEFAULT_CATALOG, build_lakehouse_spark_session


DEFAULT_INPUT_DIR = "/workspace/bilibili-scrapper/bilibili_output/ai-topic"
DEFAULT_BRONZE_NAMESPACE = "bronze"

RAW_TABLES = {
    "search_hits": {
        "file_name": "search_hits.csv",
        "table": "bili_search_hit_raw",
        "multiline": False,
        "fields": (
            "title",
            "video_url",
            "bvid",
            "publish_date_text",
            "up_name",
            "up_space_url",
            "raw_keyword",
            "query_keyword",
            "required_title_terms",
            "is_combo",
            "order_label",
            "order",
            "page",
            "rank",
            "search_url",
            "crawled_at",
        ),
    },
    "videos": {
        "file_name": "videos.csv",
        "table": "bili_video_raw",
        "multiline": True,
        "fields": (
            "bvid",
            "title",
            "video_url",
            "publish_date_text",
            "up_name",
            "up_space_url",
            "search_hit_count",
            "search_keywords",
            "query_keywords",
            "search_orders",
            "search_sources_json",
            "aid",
            "cid",
            "pages_json",
            "published_at",
            "description",
            "view_count",
            "danmaku_count",
            "reply_count",
            "like_count",
            "coin_count",
            "favorite_count",
            "share_count",
            "detail_status",
            "detail_error",
            "detail_provider",
            "detailed_at",
        ),
    },
    "danmaku": {
        "file_name": "danmaku.csv",
        "table": "bili_danmaku_raw",
        "multiline": False,
        "fields": (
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
        ),
    },
    "danmaku_tasks": {
        "file_name": "danmaku_tasks.csv",
        "table": "bili_danmaku_task_raw",
        "multiline": True,
        "fields": (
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
        ),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--bronze-namespace", default=DEFAULT_BRONZE_NAMESPACE)
    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR)
    parser.add_argument("--only", choices=tuple(RAW_TABLES), action="append")
    return parser.parse_args()


def quote_identifier(identifier: str) -> str:
    if not identifier.replace("_", "").isalnum():
        raise ValueError(f"unsupported SQL identifier: {identifier!r}")
    return f"`{identifier}`"


def qualified_name(*parts: str) -> str:
    return ".".join(quote_identifier(part) for part in parts)


def csv_schema(fields: tuple[str, ...]) -> StructType:
    return StructType([StructField(field, StringType(), True) for field in fields])


def read_csv(spark, path: Path, fields: tuple[str, ...], multiline: bool) -> DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"required scraper output CSV not found: {path}")
    return (
        spark.read.option("header", "true")
        .option("encoding", "UTF-8")
        .option("multiLine", "true" if multiline else "false")
        .option("quote", '"')
        .option("escape", '"')
        .option("mode", "PERMISSIVE")
        .schema(csv_schema(fields))
        .csv(str(path))
        .select(
            *fields,
            F.lit(path.name).alias("_source_file"),
            F.current_timestamp().alias("_loaded_at"),
            F.monotonically_increasing_id().alias("_source_row_id"),
        )
    )


def replace_iceberg_table(spark, table_name: str, rows: DataFrame, view_name: str) -> None:
    rows.createOrReplaceTempView(view_name)
    spark.sql(f"DROP TABLE IF EXISTS {table_name}")
    spark.sql(
        f"""
        CREATE TABLE {table_name}
        USING iceberg
        AS SELECT * FROM {quote_identifier(view_name)}
        """
    )


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input_dir)
    selected = args.only or list(RAW_TABLES)

    spark = build_lakehouse_spark_session(
        "bilibili-bronze-from-scraper-csv",
        catalog=args.catalog,
    )
    spark.sparkContext.setLogLevel("WARN")

    bronze_namespace = qualified_name(args.catalog, args.bronze_namespace)
    spark.sql(f"CREATE NAMESPACE IF NOT EXISTS {bronze_namespace}")

    for name in selected:
        spec = RAW_TABLES[name]
        rows = read_csv(
            spark,
            input_dir / str(spec["file_name"]),
            tuple(spec["fields"]),
            bool(spec["multiline"]),
        ).cache()
        row_count = rows.count()
        table_name = qualified_name(args.catalog, args.bronze_namespace, str(spec["table"]))
        replace_iceberg_table(spark, table_name, rows, f"incoming_{spec['table']}")
        print(f"bronze_{spec['table']}_rows={row_count}")
        rows.unpersist()

    spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
