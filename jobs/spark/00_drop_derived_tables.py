#!/usr/bin/env python3
"""Drop derived Silver and Gold Iceberg tables before rebuilding the model."""

from __future__ import annotations

import argparse

from common.spark_session import DEFAULT_CATALOG, build_lakehouse_spark_session


DEFAULT_SILVER_NAMESPACE = "silver"
DEFAULT_GOLD_NAMESPACE = "gold"

SILVER_TABLES = (
    "bili_danmaku_sentiment",
    "bili_danmaku_text_sentiment",
    "bili_video_sentiment",
    "bili_video_metric_snapshot",
    "bili_search_hit",
    "bili_video_page",
    "bili_danmaku",
    "bili_danmaku_task",
    "bili_video",
)

GOLD_TABLES = (
    "dm_danmaku_task_quality",
    "dm_danmaku_time_profile",
    "dm_danmaku_topic_profile",
    "dm_danmaku_video_profile",
    "fact_danmaku_event",
    "fact_topic_video",
    "fact_video_snapshot",
    "dim_time",
    "dim_topic",
    "dim_up",
    "dim_video_page",
    "dim_video",
    # Older pre-danmaku model outputs that should not remain visible.
    "dm_topic_profile",
    "dm_topic_overlap",
    "dm_topic_uniqueness",
    "dm_search_order_effect",
    "dm_danmaku_repetition_profile",
    "dm_up_influence_score",
    "ml_potential_video_score",
    "ml_sentiment_engagement_profile",
    "ml_topic_cluster_mix",
    "ml_up_cluster",
    "ml_cluster_profile",
    "ml_video_feature_matrix",
    "ml_hot_video_score",
    "ml_video_anomaly",
    "ml_video_cluster",
)

GOLD_ANALYTICS_TABLES = (
    "dm_topic_profile",
    "dm_topic_overlap",
    "dm_topic_uniqueness",
    "dm_search_order_effect",
    "dm_danmaku_repetition_profile",
    "dm_up_influence_score",
    "ml_potential_video_score",
    "ml_sentiment_engagement_profile",
    "ml_topic_cluster_mix",
    "ml_up_cluster",
    "ml_cluster_profile",
    "ml_video_feature_matrix",
    "ml_hot_video_score",
    "ml_video_anomaly",
    "ml_video_cluster",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--silver-namespace", default=DEFAULT_SILVER_NAMESPACE)
    parser.add_argument("--gold-namespace", default=DEFAULT_GOLD_NAMESPACE)
    parser.add_argument("--silver-only", action="store_true")
    parser.add_argument("--gold-only", action="store_true")
    parser.add_argument(
        "--gold-analytics-only",
        action="store_true",
        help="Only drop Gold DM/ML derived tables; keep dim/fact tables.",
    )
    return parser.parse_args()


def quote_identifier(identifier: str) -> str:
    if not identifier.replace("_", "").isalnum():
        raise ValueError(f"unsupported SQL identifier: {identifier!r}")
    return f"`{identifier}`"


def qualified_name(*parts: str) -> str:
    return ".".join(quote_identifier(part) for part in parts)


def drop_tables(spark, catalog: str, namespace: str, tables: tuple[str, ...]) -> None:
    for table in tables:
        table_name = qualified_name(catalog, namespace, table)
        spark.sql(f"DROP TABLE IF EXISTS {table_name}")
        print(f"dropped_if_exists={catalog}.{namespace}.{table}")


def main() -> int:
    args = parse_args()
    selected_modes = [args.silver_only, args.gold_only, args.gold_analytics_only]
    if sum(1 for selected in selected_modes if selected) > 1:
        raise ValueError(
            "--silver-only, --gold-only and --gold-analytics-only cannot be used together"
        )

    spark = build_lakehouse_spark_session(
        "bilibili-drop-derived-tables",
        catalog=args.catalog,
    )
    spark.sparkContext.setLogLevel("WARN")

    if args.gold_analytics_only:
        drop_tables(spark, args.catalog, args.gold_namespace, GOLD_ANALYTICS_TABLES)
    elif not args.gold_only:
        drop_tables(spark, args.catalog, args.silver_namespace, SILVER_TABLES)

    if not args.silver_only and not args.gold_analytics_only:
        drop_tables(spark, args.catalog, args.gold_namespace, GOLD_TABLES)

    spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
