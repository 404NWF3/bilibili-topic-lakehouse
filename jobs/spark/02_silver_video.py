#!/usr/bin/env python3
"""Normalize the new scraper Bronze CSV tables into Silver video and danmaku tables."""

from __future__ import annotations

import argparse

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

from common.normalize import clean_text, parse_boolean, parse_integer, parse_timestamp
from common.spark_session import DEFAULT_CATALOG, build_lakehouse_spark_session


DEFAULT_BRONZE_NAMESPACE = "bronze"
DEFAULT_SILVER_NAMESPACE = "silver"
DEFAULT_VIDEO_RAW_TABLE = "bili_video_raw"
DEFAULT_SEARCH_HIT_RAW_TABLE = "bili_search_hit_raw"
DEFAULT_DANMAKU_RAW_TABLE = "bili_danmaku_raw"
DEFAULT_DANMAKU_TASK_RAW_TABLE = "bili_danmaku_task_raw"
DEFAULT_VIDEO_TABLE = "bili_video"
DEFAULT_VIDEO_PAGE_TABLE = "bili_video_page"
DEFAULT_SEARCH_HIT_TABLE = "bili_search_hit"
DEFAULT_METRIC_SNAPSHOT_TABLE = "bili_video_metric_snapshot"
DEFAULT_DANMAKU_TABLE = "bili_danmaku"
DEFAULT_DANMAKU_TASK_TABLE = "bili_danmaku_task"

METRIC_COLUMNS = [
    "view_count",
    "danmaku_count",
    "reply_count",
    "like_count",
    "coin_count",
    "favorite_count",
    "share_count",
]

VIDEO_PAGE_SCHEMA = "array<struct<cid:bigint,page:int,part:string>>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--bronze-namespace", default=DEFAULT_BRONZE_NAMESPACE)
    parser.add_argument("--silver-namespace", default=DEFAULT_SILVER_NAMESPACE)
    parser.add_argument("--video-raw-table", default=DEFAULT_VIDEO_RAW_TABLE)
    parser.add_argument("--search-hit-raw-table", default=DEFAULT_SEARCH_HIT_RAW_TABLE)
    parser.add_argument("--danmaku-raw-table", default=DEFAULT_DANMAKU_RAW_TABLE)
    parser.add_argument("--danmaku-task-raw-table", default=DEFAULT_DANMAKU_TASK_RAW_TABLE)
    parser.add_argument("--video-table", default=DEFAULT_VIDEO_TABLE)
    parser.add_argument("--video-page-table", default=DEFAULT_VIDEO_PAGE_TABLE)
    parser.add_argument("--search-hit-table", default=DEFAULT_SEARCH_HIT_TABLE)
    parser.add_argument("--metric-snapshot-table", default=DEFAULT_METRIC_SNAPSHOT_TABLE)
    parser.add_argument("--danmaku-table", default=DEFAULT_DANMAKU_TABLE)
    parser.add_argument("--danmaku-task-table", default=DEFAULT_DANMAKU_TASK_TABLE)
    return parser.parse_args()


def quote_identifier(identifier: str) -> str:
    if not identifier.replace("_", "").isalnum():
        raise ValueError(f"unsupported SQL identifier: {identifier!r}")
    return f"`{identifier}`"


def qualified_name(*parts: str) -> str:
    return ".".join(quote_identifier(part) for part in parts)


def parse_long(column: str | Column) -> Column:
    normalized = clean_text(column)
    numeric_text = F.regexp_extract(normalized, r"^-?[0-9]+$", 0)
    return (
        F.when(numeric_text != "", numeric_text)
        .otherwise(F.lit(None).cast("string"))
        .cast("bigint")
    )


def parse_double(column: str | Column) -> Column:
    normalized = clean_text(column)
    numeric_text = F.regexp_extract(normalized, r"^-?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)$", 0)
    return (
        F.when(numeric_text != "", numeric_text)
        .otherwise(F.lit(None).cast("string"))
        .cast("double")
    )


def stable_md5(*columns: str | Column) -> Column:
    normalized = [
        F.coalesce(
            (F.col(column) if isinstance(column, str) else column).cast("string"),
            F.lit("<null>"),
        )
        for column in columns
    ]
    return F.md5(F.concat_ws("\u001f", *normalized))


def csv_list_to_array(column: str | Column) -> Column:
    source = clean_text(column)
    return F.when(
        source.isNull(),
        F.from_json(F.lit("[]"), "array<string>"),
    ).otherwise(F.split(source, ";"))


def read_bronze_table(spark, args: argparse.Namespace, table: str) -> DataFrame:
    return spark.table(qualified_name(args.catalog, args.bronze_namespace, table))


def normalized_video_raw(video_raw: DataFrame) -> DataFrame:
    return video_raw.select(
        clean_text("bvid").alias("bvid"),
        clean_text("title").alias("title"),
        clean_text("video_url").alias("video_url"),
        clean_text("publish_date_text").alias("publish_date_text"),
        clean_text("up_name").alias("up_name"),
        clean_text("up_space_url").alias("up_space_url"),
        parse_integer("search_hit_count").alias("search_hit_count"),
        clean_text("search_keywords").alias("search_keywords"),
        clean_text("query_keywords").alias("query_keywords"),
        clean_text("search_orders").alias("search_orders"),
        clean_text("search_sources_json").alias("search_sources_json"),
        parse_long("aid").alias("aid"),
        parse_long("cid").alias("cid"),
        clean_text("pages_json").alias("pages_json"),
        parse_timestamp("published_at").alias("pub_time"),
        clean_text("description").alias("description"),
        parse_long("view_count").alias("view_count"),
        parse_long("danmaku_count").alias("danmaku_count"),
        parse_long("reply_count").alias("reply_count"),
        parse_long("like_count").alias("like_count"),
        parse_long("coin_count").alias("coin_count"),
        parse_long("favorite_count").alias("favorite_count"),
        parse_long("share_count").alias("share_count"),
        clean_text("detail_status").alias("detail_status"),
        clean_text("detail_error").alias("detail_error"),
        clean_text("detail_provider").alias("detail_provider"),
        parse_timestamp("detailed_at").alias("detailed_at"),
        F.col("_loaded_at").alias("_loaded_at"),
        F.col("_source_row_id").alias("_source_row_id"),
    )


def build_video_entities(video_raw: DataFrame) -> DataFrame:
    valid_rows = normalized_video_raw(video_raw).filter(F.col("bvid").rlike("^BV"))
    representative_window = Window.partitionBy("bvid").orderBy(
        F.when(F.col("detail_status") == "success", F.lit(0)).otherwise(F.lit(1)),
        F.col("detailed_at").desc_nulls_last(),
        F.col("_loaded_at").desc_nulls_last(),
        F.col("_source_row_id").asc(),
    )
    return (
        valid_rows.withColumn("_video_rank", F.row_number().over(representative_window))
        .filter(F.col("_video_rank") == 1)
        .select(
            "bvid",
            "aid",
            "cid",
            "video_url",
            "title",
            "description",
            "pub_time",
            "publish_date_text",
            "up_name",
            "up_space_url",
            "search_hit_count",
            csv_list_to_array("search_keywords").alias("search_keywords"),
            csv_list_to_array("query_keywords").alias("query_keywords"),
            csv_list_to_array("search_orders").alias("search_orders"),
            "search_sources_json",
            "pages_json",
            F.coalesce(F.size(F.from_json("pages_json", VIDEO_PAGE_SCHEMA)), F.lit(0)).alias(
                "page_count"
            ),
            "detail_status",
            "detail_error",
            "detail_provider",
            "detailed_at",
            F.coalesce("detailed_at", "_loaded_at").alias("first_seen_time"),
            F.coalesce(F.length("title"), F.lit(0)).alias("title_len"),
            F.coalesce(F.length("description"), F.lit(0)).alias("description_len"),
            F.col("description").isNull().alias("is_description_missing"),
        )
    )


def build_video_pages(videos: DataFrame) -> DataFrame:
    with_pages = videos.withColumn("_pages", F.from_json("pages_json", VIDEO_PAGE_SCHEMA))
    exploded = (
        with_pages.select(
            "bvid",
            "aid",
            F.explode_outer("_pages").alias("_page"),
        )
        .filter(F.col("_page.cid").isNotNull())
        .select(
            "bvid",
            "aid",
            F.col("_page.cid").cast("bigint").alias("cid"),
            F.col("_page.page").cast("int").alias("page"),
            clean_text(F.col("_page.part")).alias("part"),
        )
    )
    fallback = (
        with_pages.filter(
            (F.col("cid").isNotNull())
            & (F.col("_pages").isNull() | (F.size("_pages") == 0))
        )
        .select(
            "bvid",
            "aid",
            F.col("cid").cast("bigint").alias("cid"),
            F.lit(1).cast("int").alias("page"),
            F.col("title").alias("part"),
        )
    )
    return (
        exploded.unionByName(fallback)
        .filter(F.col("bvid").isNotNull() & F.col("cid").isNotNull())
        .withColumn("page_key", stable_md5("bvid", "cid"))
        .dropDuplicates(["page_key"])
        .select("page_key", "bvid", "aid", "cid", "page", "part")
    )


def build_search_hits(search_hit_raw: DataFrame) -> DataFrame:
    rows = search_hit_raw.select(
        clean_text("bvid").alias("bvid"),
        clean_text("title").alias("title"),
        clean_text("video_url").alias("video_url"),
        clean_text("publish_date_text").alias("publish_date_text"),
        clean_text("up_name").alias("up_name"),
        clean_text("up_space_url").alias("up_space_url"),
        clean_text("raw_keyword").alias("source_keyword"),
        clean_text("query_keyword").alias("query_keyword"),
        clean_text("required_title_terms").alias("required_title_terms"),
        parse_boolean("is_combo").alias("is_combo_search"),
        clean_text("order_label").alias("search_order"),
        clean_text("order").alias("search_order_param"),
        parse_integer("page").alias("search_page"),
        parse_integer("rank").alias("estimated_rank"),
        clean_text("search_url").alias("search_url"),
        parse_timestamp("crawled_at").alias("crawl_time"),
        F.col("_source_row_id").alias("_source_row_id"),
    ).filter(
        F.col("bvid").rlike("^BV")
        & F.col("source_keyword").isNotNull()
        & F.col("query_keyword").isNotNull()
        & F.col("search_order").isNotNull()
        & F.col("search_page").isNotNull()
        & F.col("estimated_rank").isNotNull()
    )
    dedupe_window = Window.partitionBy(
        "bvid",
        "source_keyword",
        "query_keyword",
        "search_order",
        "search_page",
        "estimated_rank",
    ).orderBy(
        F.col("crawl_time").asc_nulls_last(),
        F.col("_source_row_id").asc(),
    )
    return (
        rows.withColumn("_search_hit_rank", F.row_number().over(dedupe_window))
        .filter(F.col("_search_hit_rank") == 1)
        .select(
            "bvid",
            "title",
            "video_url",
            "publish_date_text",
            "up_name",
            "up_space_url",
            "source_keyword",
            "query_keyword",
            "required_title_terms",
            "is_combo_search",
            "search_order",
            "search_order_param",
            "search_page",
            F.col("estimated_rank").alias("search_index"),
            "estimated_rank",
            "search_url",
            "crawl_time",
        )
    )


def build_metric_snapshots(videos: DataFrame) -> DataFrame:
    base = videos.filter(F.col("bvid").isNotNull() & F.col("detailed_at").isNotNull())
    total_interaction_count = (
        F.col("like_count")
        + F.col("coin_count")
        + F.col("favorite_count")
        + F.col("share_count")
        + F.col("reply_count")
        + F.col("danmaku_count")
    )
    safe_view_count = F.greatest(F.col("view_count"), F.lit(1))
    return base.select(
        "bvid",
        F.col("detailed_at").alias("crawl_time"),
        *METRIC_COLUMNS,
        total_interaction_count.alias("total_interaction_count"),
        (
            total_interaction_count.cast("double")
            / safe_view_count.cast("double")
            * F.lit(10_000.0)
        ).alias("interaction_per_10k_views"),
        (F.col("like_count").cast("double") / safe_view_count.cast("double")).alias(
            "like_rate"
        ),
        (F.col("coin_count").cast("double") / safe_view_count.cast("double")).alias(
            "coin_rate"
        ),
        (
            F.col("favorite_count").cast("double") / safe_view_count.cast("double")
        ).alias("favorite_rate"),
        (F.col("reply_count").cast("double") / safe_view_count.cast("double")).alias(
            "reply_rate"
        ),
        F.datediff(F.to_date("detailed_at"), F.to_date("pub_time")).alias(
            "video_age_days"
        ),
    )


def build_danmaku(danmaku_raw: DataFrame) -> DataFrame:
    rows = danmaku_raw.select(
        clean_text("bvid").alias("bvid"),
        parse_long("aid").alias("aid"),
        parse_long("cid").alias("cid"),
        parse_integer("page").alias("page"),
        clean_text("part").alias("part"),
        parse_double("progress_sec").alias("progress_sec"),
        parse_integer("mode").alias("mode"),
        parse_integer("font_size").alias("font_size"),
        parse_integer("color").alias("color"),
        parse_long("ctime").alias("ctime"),
        parse_timestamp("send_time").alias("_send_time_text"),
        parse_integer("pool").alias("pool"),
        clean_text("mid_hash").alias("mid_hash"),
        clean_text("dmid").alias("dmid"),
        parse_integer("weight").alias("weight"),
        clean_text("content").alias("content"),
        F.col("_source_row_id").alias("_source_row_id"),
    ).filter(F.col("bvid").rlike("^BV") & F.col("cid").isNotNull())
    with_time = rows.withColumn(
        "send_time",
        F.coalesce(
            F.col("_send_time_text"),
            F.to_timestamp(F.from_unixtime(F.col("ctime"))),
        ),
    ).withColumn(
        "danmaku_key",
        F.when(
            F.col("dmid").isNotNull(),
            F.concat_ws(":", F.col("bvid"), F.col("cid").cast("string"), F.col("dmid")),
        ).otherwise(
            stable_md5("bvid", "cid", "page", "progress_sec", "mid_hash", "content")
        ),
    )
    dedupe_window = Window.partitionBy("danmaku_key").orderBy(F.col("_source_row_id").asc())
    return (
        with_time.withColumn("_danmaku_rank", F.row_number().over(dedupe_window))
        .filter(F.col("_danmaku_rank") == 1)
        .select(
            "danmaku_key",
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
            F.coalesce(F.length("content"), F.lit(0)).alias("content_len"),
        )
    )


def build_danmaku_tasks(danmaku_task_raw: DataFrame) -> DataFrame:
    return (
        danmaku_task_raw.select(
            clean_text("bvid").alias("bvid"),
            parse_long("cid").alias("cid"),
            parse_integer("page").alias("page"),
            clean_text("part").alias("part"),
            clean_text("status").alias("status"),
            parse_long("danmaku_count").alias("danmaku_count"),
            clean_text("endpoint").alias("endpoint"),
            parse_integer("attempt_count").alias("attempt_count"),
            parse_long("elapsed_ms").alias("elapsed_ms"),
            parse_boolean("fallback_used").alias("fallback_used"),
            clean_text("error").alias("error"),
            parse_timestamp("crawled_at").alias("crawled_at"),
        )
        .filter(
            F.col("bvid").rlike("^BV")
            & F.col("status").isNotNull()
            & F.col("crawled_at").isNotNull()
        )
        .dropDuplicates(["bvid", "cid", "page", "status", "crawled_at"])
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
    spark = build_lakehouse_spark_session(
        "bilibili-silver-video-danmaku",
        catalog=args.catalog,
    )
    spark.sparkContext.setLogLevel("WARN")

    video_raw = read_bronze_table(spark, args, args.video_raw_table).cache()
    search_hit_raw = read_bronze_table(spark, args, args.search_hit_raw_table).cache()
    danmaku_raw = read_bronze_table(spark, args, args.danmaku_raw_table).cache()
    danmaku_task_raw = read_bronze_table(spark, args, args.danmaku_task_raw_table).cache()

    videos = build_video_entities(video_raw).cache()
    video_pages = build_video_pages(videos).cache()
    search_hits = build_search_hits(search_hit_raw).cache()
    metric_snapshots = build_metric_snapshots(normalized_video_raw(video_raw)).cache()
    danmaku = build_danmaku(danmaku_raw).cache()
    danmaku_tasks = build_danmaku_tasks(danmaku_task_raw).cache()

    outputs = [
        (args.video_table, videos),
        (args.video_page_table, video_pages),
        (args.search_hit_table, search_hits),
        (args.metric_snapshot_table, metric_snapshots),
        (args.danmaku_table, danmaku),
        (args.danmaku_task_table, danmaku_tasks),
    ]
    counts = {name: rows.count() for name, rows in outputs}
    incomplete_metric_count = metric_snapshots.filter(
        F.col("view_count").isNull()
        | F.col("danmaku_count").isNull()
        | F.col("reply_count").isNull()
        | F.col("like_count").isNull()
        | F.col("coin_count").isNull()
        | F.col("favorite_count").isNull()
        | F.col("share_count").isNull()
    ).count()

    silver_namespace = qualified_name(args.catalog, args.silver_namespace)
    spark.sql(f"CREATE NAMESPACE IF NOT EXISTS {silver_namespace}")
    for name, rows in outputs:
        replace_iceberg_table(
            spark,
            qualified_name(args.catalog, args.silver_namespace, name),
            rows,
            f"incoming_{name}",
        )

    print(f"bronze_video_raw_rows={video_raw.count()}")
    print(f"bronze_search_hit_raw_rows={search_hit_raw.count()}")
    print(f"bronze_danmaku_raw_rows={danmaku_raw.count()}")
    print(f"bronze_danmaku_task_raw_rows={danmaku_task_raw.count()}")
    for name, _ in outputs:
        print(f"silver_{name}_rows={counts[name]}")
    print(f"incomplete_metric_snapshot_rows={incomplete_metric_count}")

    for _, rows in outputs:
        rows.unpersist()
    danmaku_task_raw.unpersist()
    danmaku_raw.unpersist()
    search_hit_raw.unpersist()
    video_raw.unpersist()
    spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
