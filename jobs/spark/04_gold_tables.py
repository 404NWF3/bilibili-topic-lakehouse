#!/usr/bin/env python3
"""Build the Gold constellation schema from normalized video and danmaku Silver tables."""

from __future__ import annotations

import argparse

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

from common.spark_session import DEFAULT_CATALOG, build_lakehouse_spark_session


DEFAULT_SILVER_NAMESPACE = "silver"
DEFAULT_GOLD_NAMESPACE = "gold"
DEFAULT_VIDEO_TABLE = "bili_video"
DEFAULT_VIDEO_PAGE_TABLE = "bili_video_page"
DEFAULT_SEARCH_HIT_TABLE = "bili_search_hit"
DEFAULT_METRIC_SNAPSHOT_TABLE = "bili_video_metric_snapshot"
DEFAULT_DANMAKU_TABLE = "bili_danmaku"
DEFAULT_DANMAKU_TASK_TABLE = "bili_danmaku_task"
DEFAULT_SENTIMENT_TABLE = "bili_video_sentiment"
DEFAULT_DANMAKU_SENTIMENT_TABLE = "bili_danmaku_sentiment"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--silver-namespace", default=DEFAULT_SILVER_NAMESPACE)
    parser.add_argument("--gold-namespace", default=DEFAULT_GOLD_NAMESPACE)
    parser.add_argument("--video-table", default=DEFAULT_VIDEO_TABLE)
    parser.add_argument("--video-page-table", default=DEFAULT_VIDEO_PAGE_TABLE)
    parser.add_argument("--search-hit-table", default=DEFAULT_SEARCH_HIT_TABLE)
    parser.add_argument("--metric-snapshot-table", default=DEFAULT_METRIC_SNAPSHOT_TABLE)
    parser.add_argument("--danmaku-table", default=DEFAULT_DANMAKU_TABLE)
    parser.add_argument("--danmaku-task-table", default=DEFAULT_DANMAKU_TASK_TABLE)
    parser.add_argument("--sentiment-table", default=DEFAULT_SENTIMENT_TABLE)
    parser.add_argument("--danmaku-sentiment-table", default=DEFAULT_DANMAKU_SENTIMENT_TABLE)
    return parser.parse_args()


def quote_identifier(identifier: str) -> str:
    if not identifier.replace("_", "").isalnum():
        raise ValueError(f"unsupported SQL identifier: {identifier!r}")
    return f"`{identifier}`"


def qualified_name(*parts: str) -> str:
    return ".".join(quote_identifier(part) for part in parts)


def stable_md5(*columns: str | Column) -> Column:
    normalized = [
        F.coalesce(
            (F.col(column) if isinstance(column, str) else column).cast("string"),
            F.lit("<null>"),
        )
        for column in columns
    ]
    return F.md5(F.concat_ws("\u001f", *normalized))


def with_up_key(rows: DataFrame) -> DataFrame:
    return rows.withColumn(
        "up_key",
        F.when(F.col("up_space_url").isNotNull(), F.md5(F.col("up_space_url")))
        .when(F.col("up_name").isNotNull(), F.md5(F.col("up_name")))
        .otherwise(F.lit(None).cast("string")),
    )


def with_topic_key(rows: DataFrame) -> DataFrame:
    return rows.withColumn(
        "topic_key",
        stable_md5("source_keyword", "query_keyword", "is_combo_search"),
    )


def with_page_key(rows: DataFrame) -> DataFrame:
    return rows.withColumn("page_key", stable_md5("bvid", "cid"))


def build_dim_video(videos: DataFrame) -> DataFrame:
    return videos.select(
        F.col("bvid").alias("video_key"),
        "bvid",
        "aid",
        "cid",
        "title",
        "video_url",
        "pub_time",
        "publish_date_text",
        "page_count",
        "title_len",
        "description_len",
        "is_description_missing",
        "detail_status",
    )


def build_dim_video_page(video_pages: DataFrame) -> DataFrame:
    return video_pages.select(
        "page_key",
        F.col("bvid").alias("video_key"),
        "bvid",
        "aid",
        "cid",
        "page",
        "part",
    )


def build_dim_up(videos: DataFrame) -> DataFrame:
    keyed_rows = with_up_key(videos).filter(F.col("up_key").isNotNull())
    representative_window = Window.partitionBy("up_key").orderBy(
        F.col("up_space_url").asc_nulls_last(),
        F.col("up_name").asc_nulls_last(),
        F.col("bvid").asc(),
    )
    return (
        keyed_rows.withColumn("_up_rank", F.row_number().over(representative_window))
        .filter(F.col("_up_rank") == 1)
        .select("up_key", "up_name", "up_space_url")
    )


def build_dim_topic(search_hits: DataFrame) -> DataFrame:
    return (
        with_topic_key(search_hits)
        .select(
            "topic_key",
            "source_keyword",
            "query_keyword",
            "required_title_terms",
            "is_combo_search",
        )
        .dropDuplicates(["topic_key"])
    )


def timestamp_keys(rows: DataFrame, column: str) -> DataFrame:
    return rows.select(F.col(column).alias("time_key")).filter(F.col("time_key").isNotNull())


def build_dim_time(
    metric_snapshots: DataFrame,
    search_hits: DataFrame,
    danmaku: DataFrame,
    danmaku_tasks: DataFrame,
) -> DataFrame:
    time_keys = (
        timestamp_keys(metric_snapshots, "crawl_time")
        .unionByName(timestamp_keys(search_hits, "crawl_time"))
        .unionByName(timestamp_keys(danmaku, "send_time"))
        .unionByName(timestamp_keys(danmaku_tasks, "crawled_at"))
        .dropDuplicates(["time_key"])
    )
    return time_keys.select(
        "time_key",
        F.year("time_key").alias("year"),
        F.month("time_key").alias("month"),
        F.dayofmonth("time_key").alias("day"),
        F.hour("time_key").alias("hour"),
        F.dayofweek("time_key").alias("day_of_week"),
        F.date_format("time_key", "yyyy-MM-dd").alias("date"),
    )


def latest_sentiment_by_video(spark, sentiment_table: str) -> DataFrame | None:
    if not spark.catalog.tableExists(sentiment_table):
        return None

    sentiment_rows = spark.table(sentiment_table)
    if "sentiment_label" not in sentiment_rows.columns:
        raise ValueError(f"{sentiment_table} is missing required column sentiment_label")

    ordering_columns = [
        column
        for column in ("inference_time", "analyzed_at", "created_at", "crawl_time")
        if column in sentiment_rows.columns
    ]
    ordering = [F.col(column).desc_nulls_last() for column in ordering_columns]
    ordering.append(F.col("sentiment_label").asc_nulls_last())
    latest_window = Window.partitionBy("bvid").orderBy(*ordering)
    select_columns = ["bvid", "sentiment_label"]
    if "sentiment_score" in sentiment_rows.columns:
        select_columns.append("sentiment_score")
    if "sentiment_method" in sentiment_rows.columns:
        select_columns.append("sentiment_method")
    return (
        sentiment_rows.withColumn("_sentiment_rank", F.row_number().over(latest_window))
        .filter(F.col("_sentiment_rank") == 1)
        .select(*select_columns)
    )


def build_fact_video_snapshot(
    spark,
    videos: DataFrame,
    metric_snapshots: DataFrame,
    sentiment_table: str,
) -> tuple[DataFrame, bool]:
    video_ups = with_up_key(videos).select("bvid", "up_key")
    snapshots = metric_snapshots.join(video_ups, on="bvid", how="left")
    sentiments = latest_sentiment_by_video(spark, sentiment_table)
    has_sentiment_table = sentiments is not None
    if sentiments is None:
        snapshots = (
            snapshots.withColumn("sentiment_label", F.lit(None).cast("string"))
            .withColumn("sentiment_score", F.lit(None).cast("double"))
            .withColumn("sentiment_method", F.lit(None).cast("string"))
        )
    else:
        if "sentiment_score" not in sentiments.columns:
            sentiments = sentiments.withColumn("sentiment_score", F.lit(None).cast("double"))
        if "sentiment_method" not in sentiments.columns:
            sentiments = sentiments.withColumn("sentiment_method", F.lit(None).cast("string"))
        snapshots = snapshots.join(sentiments, on="bvid", how="left")

    return (
        snapshots.select(
            stable_md5("bvid", "crawl_time").alias("fact_id"),
            F.col("bvid").alias("video_key"),
            "up_key",
            F.col("crawl_time").alias("time_key"),
            "sentiment_label",
            "sentiment_score",
            "sentiment_method",
            "view_count",
            "danmaku_count",
            "reply_count",
            "like_count",
            "coin_count",
            "favorite_count",
            "share_count",
            "total_interaction_count",
            "interaction_per_10k_views",
            "like_rate",
            "coin_rate",
            "favorite_rate",
            "reply_rate",
            "video_age_days",
        ),
        has_sentiment_table,
    )


def build_fact_topic_video(search_hits: DataFrame) -> DataFrame:
    return with_topic_key(search_hits).select(
        stable_md5(
            "bvid",
            "source_keyword",
            "query_keyword",
            "search_order",
            "search_page",
            "search_index",
        ).alias("fact_id"),
        "topic_key",
        F.col("bvid").alias("video_key"),
        F.col("crawl_time").alias("time_key"),
        "search_order",
        "search_order_param",
        "search_page",
        "search_index",
        "estimated_rank",
    )


def build_fact_danmaku_event(
    danmaku: DataFrame,
    danmaku_sentiments: DataFrame | None,
) -> DataFrame:
    events = with_page_key(danmaku)
    if danmaku_sentiments is None:
        events = (
            events.withColumn("content_hash", F.lit(None).cast("string"))
            .withColumn("sentiment_label", F.lit("unknown"))
            .withColumn("sentiment_score", F.lit(None).cast("double"))
            .withColumn("sentiment_method", F.lit(None).cast("string"))
            .withColumn("sentiment_inference_time", F.lit(None).cast("timestamp"))
        )
    else:
        events = (
            events.join(
                danmaku_sentiments.select(
                    "danmaku_key",
                    "content_hash",
                    "sentiment_label",
                    "sentiment_score",
                    "sentiment_method",
                    F.col("inference_time").alias("sentiment_inference_time"),
                ),
                on="danmaku_key",
                how="left",
            )
            .withColumn(
                "sentiment_label",
                F.coalesce(F.col("sentiment_label"), F.lit("unknown")),
            )
        )

    return events.select(
        F.col("danmaku_key").alias("fact_id"),
        F.col("bvid").alias("video_key"),
        "page_key",
        F.col("send_time").alias("time_key"),
        "send_time",
        "bvid",
        "cid",
        "page",
        "progress_sec",
        "mode",
        "font_size",
        "color",
        "pool",
        "mid_hash",
        "dmid",
        "weight",
        "content",
        "content_len",
        "content_hash",
        "sentiment_label",
        "sentiment_score",
        "sentiment_method",
        "sentiment_inference_time",
    )


def build_dm_danmaku_video_profile(danmaku_events: DataFrame) -> DataFrame:
    profile = (
        danmaku_events.groupBy("bvid")
        .agg(
            F.count("*").alias("danmaku_event_count"),
            F.approx_count_distinct("mid_hash").alias("unique_sender_count"),
            F.approx_count_distinct("cid").alias("danmaku_page_count"),
            F.avg("content_len").alias("avg_content_len"),
            F.expr("percentile_approx(content_len, 0.5)").alias("median_content_len"),
            F.avg("progress_sec").alias("avg_progress_sec"),
            F.min("send_time").alias("first_danmaku_time"),
            F.max("send_time").alias("last_danmaku_time"),
            F.sum(
                F.when(F.col("sentiment_label") == "positive", F.lit(1)).otherwise(
                    F.lit(0)
                )
            ).alias("positive_danmaku_count"),
            F.sum(
                F.when(F.col("sentiment_label") == "neutral", F.lit(1)).otherwise(
                    F.lit(0)
                )
            ).alias("neutral_danmaku_count"),
            F.sum(
                F.when(F.col("sentiment_label") == "negative", F.lit(1)).otherwise(
                    F.lit(0)
                )
            ).alias("negative_danmaku_count"),
            F.sum(
                F.when(F.col("sentiment_label") == "unknown", F.lit(1)).otherwise(
                    F.lit(0)
                )
            ).alias("unknown_danmaku_count"),
            F.sum(
                F.when(F.col("sentiment_score").isNotNull(), F.lit(1)).otherwise(
                    F.lit(0)
                )
            ).alias("sentiment_analyzed_count"),
            F.sum(F.coalesce(F.col("sentiment_score"), F.lit(0.0))).alias(
                "sentiment_score_sum"
            ),
        )
    )
    safe_event_count = F.greatest(F.col("danmaku_event_count").cast("double"), F.lit(1.0))
    return profile.select(
        F.col("bvid").alias("video_key"),
        "bvid",
        "danmaku_event_count",
        "unique_sender_count",
        "danmaku_page_count",
        "avg_content_len",
        "median_content_len",
        "avg_progress_sec",
        "first_danmaku_time",
        "last_danmaku_time",
        "positive_danmaku_count",
        "neutral_danmaku_count",
        "negative_danmaku_count",
        "unknown_danmaku_count",
        "sentiment_analyzed_count",
        "sentiment_score_sum",
        (F.col("positive_danmaku_count").cast("double") / safe_event_count).alias(
            "positive_danmaku_rate"
        ),
        (F.col("neutral_danmaku_count").cast("double") / safe_event_count).alias(
            "neutral_danmaku_rate"
        ),
        (F.col("negative_danmaku_count").cast("double") / safe_event_count).alias(
            "negative_danmaku_rate"
        ),
        (F.col("unknown_danmaku_count").cast("double") / safe_event_count).alias(
            "unknown_danmaku_rate"
        ),
        F.when(
            F.col("sentiment_analyzed_count") > 0,
            F.col("sentiment_score_sum") / F.col("sentiment_analyzed_count"),
        ).alias("avg_sentiment_score"),
    )


def build_dm_danmaku_topic_profile(
    search_hits: DataFrame,
    danmaku_video_profile: DataFrame,
) -> DataFrame:
    video_topics = (
        with_topic_key(search_hits)
        .select("topic_key", "bvid")
        .dropDuplicates(["topic_key", "bvid"])
    )
    joined = video_topics.join(
        danmaku_video_profile.select(
            "bvid",
            "danmaku_event_count",
            "unique_sender_count",
            "danmaku_page_count",
            "positive_danmaku_count",
            "neutral_danmaku_count",
            "negative_danmaku_count",
            "unknown_danmaku_count",
            "sentiment_analyzed_count",
            "sentiment_score_sum",
        ),
        on="bvid",
        how="left",
    )
    return (
        joined.groupBy("topic_key")
        .agg(
            F.countDistinct("bvid").alias("topic_video_count"),
            F.countDistinct(F.when(F.col("danmaku_event_count").isNotNull(), F.col("bvid"))).alias(
                "topic_danmaku_video_count"
            ),
            F.sum(F.coalesce(F.col("danmaku_event_count"), F.lit(0))).alias(
                "total_danmaku_count"
            ),
            F.avg("danmaku_event_count").alias("avg_danmaku_per_danmaku_video"),
            F.sum(F.coalesce(F.col("unique_sender_count"), F.lit(0))).alias(
                "sum_video_unique_sender_count"
            ),
            F.avg("danmaku_page_count").alias("avg_danmaku_page_count"),
            F.sum(F.coalesce(F.col("positive_danmaku_count"), F.lit(0))).alias(
                "positive_danmaku_count"
            ),
            F.sum(F.coalesce(F.col("neutral_danmaku_count"), F.lit(0))).alias(
                "neutral_danmaku_count"
            ),
            F.sum(F.coalesce(F.col("negative_danmaku_count"), F.lit(0))).alias(
                "negative_danmaku_count"
            ),
            F.sum(F.coalesce(F.col("unknown_danmaku_count"), F.lit(0))).alias(
                "unknown_danmaku_count"
            ),
            F.sum(F.coalesce(F.col("sentiment_analyzed_count"), F.lit(0))).alias(
                "sentiment_analyzed_count"
            ),
            F.sum(F.coalesce(F.col("sentiment_score_sum"), F.lit(0.0))).alias(
                "sentiment_score_sum"
            ),
        )
        .select(
            "topic_key",
            "topic_video_count",
            "topic_danmaku_video_count",
            "total_danmaku_count",
            "avg_danmaku_per_danmaku_video",
            "sum_video_unique_sender_count",
            "avg_danmaku_page_count",
            "positive_danmaku_count",
            "neutral_danmaku_count",
            "negative_danmaku_count",
            "unknown_danmaku_count",
            "sentiment_analyzed_count",
            F.when(
                F.col("sentiment_analyzed_count") > 0,
                F.col("sentiment_score_sum") / F.col("sentiment_analyzed_count"),
            ).alias("avg_sentiment_score"),
        )
    )


def build_dm_danmaku_time_profile(danmaku_events: DataFrame) -> DataFrame:
    profile = (
        danmaku_events.filter(F.col("send_time").isNotNull())
        .groupBy(
            F.date_format("send_time", "yyyy-MM-dd").alias("date"),
            F.hour("send_time").alias("hour"),
        )
        .agg(
            F.count("*").alias("danmaku_event_count"),
            F.approx_count_distinct("bvid").alias("video_count"),
            F.approx_count_distinct("mid_hash").alias("unique_sender_count"),
            F.avg("content_len").alias("avg_content_len"),
            F.sum(
                F.when(F.col("sentiment_label") == "positive", F.lit(1)).otherwise(
                    F.lit(0)
                )
            ).alias("positive_danmaku_count"),
            F.sum(
                F.when(F.col("sentiment_label") == "neutral", F.lit(1)).otherwise(
                    F.lit(0)
                )
            ).alias("neutral_danmaku_count"),
            F.sum(
                F.when(F.col("sentiment_label") == "negative", F.lit(1)).otherwise(
                    F.lit(0)
                )
            ).alias("negative_danmaku_count"),
            F.sum(
                F.when(F.col("sentiment_score").isNotNull(), F.lit(1)).otherwise(
                    F.lit(0)
                )
            ).alias("sentiment_analyzed_count"),
            F.sum(F.coalesce(F.col("sentiment_score"), F.lit(0.0))).alias(
                "sentiment_score_sum"
            ),
        )
    )
    return profile.select(
        "date",
        "hour",
        "danmaku_event_count",
        "video_count",
        "unique_sender_count",
        "avg_content_len",
        "positive_danmaku_count",
        "neutral_danmaku_count",
        "negative_danmaku_count",
        "sentiment_analyzed_count",
        F.when(
            F.col("sentiment_analyzed_count") > 0,
            F.col("sentiment_score_sum") / F.col("sentiment_analyzed_count"),
        ).alias("avg_sentiment_score"),
    )


def build_dm_danmaku_task_quality(danmaku_tasks: DataFrame) -> DataFrame:
    return (
        danmaku_tasks.groupBy("status", "endpoint", "fallback_used")
        .agg(
            F.count("*").alias("task_count"),
            F.sum(F.coalesce(F.col("danmaku_count"), F.lit(0))).alias(
                "reported_danmaku_count"
            ),
            F.avg("attempt_count").alias("avg_attempt_count"),
            F.avg("elapsed_ms").alias("avg_elapsed_ms"),
        )
        .select(
            "status",
            "endpoint",
            "fallback_used",
            "task_count",
            "reported_danmaku_count",
            "avg_attempt_count",
            "avg_elapsed_ms",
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
    spark = build_lakehouse_spark_session(
        "bilibili-gold-constellation-schema",
        catalog=args.catalog,
    )
    spark.sparkContext.setLogLevel("WARN")

    silver_video_table = qualified_name(args.catalog, args.silver_namespace, args.video_table)
    silver_video_page_table = qualified_name(
        args.catalog,
        args.silver_namespace,
        args.video_page_table,
    )
    silver_search_hit_table = qualified_name(
        args.catalog,
        args.silver_namespace,
        args.search_hit_table,
    )
    silver_metric_snapshot_table = qualified_name(
        args.catalog,
        args.silver_namespace,
        args.metric_snapshot_table,
    )
    silver_danmaku_table = qualified_name(args.catalog, args.silver_namespace, args.danmaku_table)
    silver_danmaku_task_table = qualified_name(
        args.catalog,
        args.silver_namespace,
        args.danmaku_task_table,
    )
    silver_sentiment_table = qualified_name(
        args.catalog,
        args.silver_namespace,
        args.sentiment_table,
    )
    silver_danmaku_sentiment_table = qualified_name(
        args.catalog,
        args.silver_namespace,
        args.danmaku_sentiment_table,
    )
    gold_namespace = qualified_name(args.catalog, args.gold_namespace)

    videos = spark.table(silver_video_table).cache()
    video_pages = spark.table(silver_video_page_table).cache()
    search_hits = spark.table(silver_search_hit_table).cache()
    metric_snapshots = spark.table(silver_metric_snapshot_table).cache()
    danmaku = spark.table(silver_danmaku_table).cache()
    danmaku_tasks = spark.table(silver_danmaku_task_table).cache()
    danmaku_sentiments = (
        spark.table(silver_danmaku_sentiment_table).cache()
        if spark.catalog.tableExists(silver_danmaku_sentiment_table)
        else None
    )
    has_danmaku_sentiment_table = danmaku_sentiments is not None

    dim_video = build_dim_video(videos).cache()
    dim_video_page = build_dim_video_page(video_pages).cache()
    dim_up = build_dim_up(videos).cache()
    dim_topic = build_dim_topic(search_hits).cache()
    dim_time = build_dim_time(metric_snapshots, search_hits, danmaku, danmaku_tasks).cache()
    fact_video_snapshot, has_sentiment_table = build_fact_video_snapshot(
        spark,
        videos,
        metric_snapshots,
        silver_sentiment_table,
    )
    fact_video_snapshot = fact_video_snapshot.cache()
    fact_topic_video = build_fact_topic_video(search_hits).cache()
    fact_danmaku_event = build_fact_danmaku_event(danmaku, danmaku_sentiments).cache()
    dm_danmaku_video_profile = build_dm_danmaku_video_profile(fact_danmaku_event).cache()
    dm_danmaku_topic_profile = build_dm_danmaku_topic_profile(
        search_hits,
        dm_danmaku_video_profile,
    ).cache()
    dm_danmaku_time_profile = build_dm_danmaku_time_profile(fact_danmaku_event).cache()
    dm_danmaku_task_quality = build_dm_danmaku_task_quality(danmaku_tasks).cache()

    outputs = [
        ("dim_video", dim_video),
        ("dim_video_page", dim_video_page),
        ("dim_up", dim_up),
        ("dim_topic", dim_topic),
        ("dim_time", dim_time),
        ("fact_video_snapshot", fact_video_snapshot),
        ("fact_topic_video", fact_topic_video),
        ("fact_danmaku_event", fact_danmaku_event),
        ("dm_danmaku_video_profile", dm_danmaku_video_profile),
        ("dm_danmaku_topic_profile", dm_danmaku_topic_profile),
        ("dm_danmaku_time_profile", dm_danmaku_time_profile),
        ("dm_danmaku_task_quality", dm_danmaku_task_quality),
    ]
    counts = {name: rows.count() for name, rows in outputs}

    spark.sql(f"CREATE NAMESPACE IF NOT EXISTS {gold_namespace}")
    for name, rows in outputs:
        replace_iceberg_table(
            spark,
            qualified_name(args.catalog, args.gold_namespace, name),
            rows,
            f"incoming_{name}",
        )

    print(f"silver_video_rows={videos.count()}")
    print(f"silver_video_page_rows={video_pages.count()}")
    print(f"silver_search_hit_rows={search_hits.count()}")
    print(f"silver_metric_snapshot_rows={metric_snapshots.count()}")
    print(f"silver_danmaku_rows={danmaku.count()}")
    print(f"silver_danmaku_task_rows={danmaku_tasks.count()}")
    print(f"silver_sentiment_table_exists={str(has_sentiment_table).lower()}")
    print(
        "silver_danmaku_sentiment_table_exists="
        f"{str(has_danmaku_sentiment_table).lower()}"
    )
    if danmaku_sentiments is not None:
        print(f"silver_danmaku_sentiment_rows={danmaku_sentiments.count()}")
    for name, _ in outputs:
        print(f"gold_{name}_rows={counts[name]}")

    for _, rows in outputs:
        rows.unpersist()
    if danmaku_sentiments is not None:
        danmaku_sentiments.unpersist()
    danmaku_tasks.unpersist()
    danmaku.unpersist()
    metric_snapshots.unpersist()
    search_hits.unpersist()
    video_pages.unpersist()
    videos.unpersist()
    spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
