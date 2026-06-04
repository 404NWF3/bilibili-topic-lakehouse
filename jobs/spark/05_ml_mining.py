#!/usr/bin/env python3
"""Build explainable Gold ML and data-mining tables from the Gold star model."""

from __future__ import annotations

import argparse

from pyspark.ml.clustering import KMeans
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

from common.spark_session import DEFAULT_CATALOG, build_lakehouse_spark_session


DEFAULT_GOLD_NAMESPACE = "gold"
DEFAULT_FEATURE_VERSION = "v2_danmaku_gold"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--gold-namespace", default=DEFAULT_GOLD_NAMESPACE)
    parser.add_argument("--feature-version", default=DEFAULT_FEATURE_VERSION)
    parser.add_argument("--cluster-k", type=int, default=4)
    parser.add_argument("--up-cluster-k", type=int, default=4)
    parser.add_argument("--top-repeated-per-video", type=int, default=20)
    parser.add_argument("--cluster-seed", type=int, default=20260603)
    return parser.parse_args()


def quote_identifier(identifier: str) -> str:
    if not identifier.replace("_", "").isalnum():
        raise ValueError(f"unsupported SQL identifier: {identifier!r}")
    return f"`{identifier}`"


def qualified_name(*parts: str) -> str:
    return ".".join(quote_identifier(part) for part in parts)


def safe_ratio(numerator: Column, denominator: Column) -> Column:
    denominator_as_double = denominator.cast("double")
    return F.when(
        denominator_as_double > F.lit(0.0),
        numerator.cast("double") / denominator_as_double,
    ).otherwise(F.lit(0.0))


def safe_log1p(column: str) -> Column:
    return F.log1p(F.greatest(F.coalesce(F.col(column).cast("double"), F.lit(0.0)), F.lit(0.0)))


def add_percentile_rank(rows: DataFrame, source_col: str, rank_col: str) -> DataFrame:
    ranking_window = Window.orderBy(F.coalesce(F.col(source_col).cast("double"), F.lit(0.0)))
    return rows.withColumn(rank_col, F.percent_rank().over(ranking_window))


def add_rank_columns(rows: DataFrame, rank_specs: tuple[tuple[str, str], ...]) -> DataFrame:
    ranked = rows
    for source_col, rank_col in rank_specs:
        ranked = add_percentile_rank(ranked, source_col, rank_col)
    return ranked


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


def latest_video_snapshot(fact_video_snapshot: DataFrame) -> DataFrame:
    snapshot_window = Window.partitionBy("video_key").orderBy(
        F.col("time_key").desc_nulls_last(),
        F.col("fact_id").asc_nulls_last(),
    )
    return (
        fact_video_snapshot.withColumn("_snapshot_rank", F.row_number().over(snapshot_window))
        .filter(F.col("_snapshot_rank") == 1)
        .drop("_snapshot_rank")
    )


def build_topic_features(fact_topic_video: DataFrame) -> DataFrame:
    return fact_topic_video.groupBy("video_key").agg(
        F.count("*").alias("search_hit_count"),
        F.countDistinct("topic_key").alias("topic_count"),
        F.countDistinct("search_order").alias("search_order_count"),
        F.min("estimated_rank").alias("best_estimated_rank"),
        F.avg("estimated_rank").alias("avg_estimated_rank"),
        F.expr("percentile_approx(estimated_rank, 0.5)").alias("median_estimated_rank"),
    )


def build_feature_matrix(
    fact_video_snapshot: DataFrame,
    dim_video: DataFrame,
    dim_up: DataFrame,
    fact_topic_video: DataFrame,
    dm_danmaku_video_profile: DataFrame,
    feature_version: str,
) -> DataFrame:
    latest_snapshot = latest_video_snapshot(fact_video_snapshot)
    topic_features = build_topic_features(fact_topic_video)
    danmaku_features = dm_danmaku_video_profile.select(
        "video_key",
        F.col("danmaku_event_count").alias("danmaku_event_count"),
        F.col("unique_sender_count").alias("danmaku_unique_sender_count"),
        F.col("danmaku_page_count").alias("danmaku_page_count"),
        F.col("avg_content_len").alias("avg_danmaku_content_len"),
        F.col("median_content_len").alias("median_danmaku_content_len"),
        F.col("avg_progress_sec").alias("avg_danmaku_progress_sec"),
        "first_danmaku_time",
        "last_danmaku_time",
        "positive_danmaku_count",
        "neutral_danmaku_count",
        "negative_danmaku_count",
        "unknown_danmaku_count",
        "positive_danmaku_rate",
        "neutral_danmaku_rate",
        "negative_danmaku_rate",
        "unknown_danmaku_rate",
        F.col("avg_sentiment_score").alias("avg_danmaku_sentiment_score"),
    )

    base = (
        latest_snapshot.alias("f")
        .join(dim_video.alias("v"), on="video_key", how="left")
        .join(dim_up.alias("u"), on="up_key", how="left")
        .join(topic_features.alias("tf"), on="video_key", how="left")
        .join(danmaku_features.alias("df"), on="video_key", how="left")
    )

    features = base.select(
        F.lit(feature_version).alias("feature_version"),
        "video_key",
        F.col("v.bvid").alias("bvid"),
        "up_key",
        "up_name",
        "title",
        "pub_time",
        F.col("time_key").alias("snapshot_time"),
        F.coalesce(F.col("view_count"), F.lit(0)).cast("long").alias("view_count"),
        F.coalesce(F.col("danmaku_count"), F.lit(0)).cast("long").alias("legacy_danmaku_count"),
        F.coalesce(F.col("reply_count"), F.lit(0)).cast("long").alias("reply_count"),
        F.coalesce(F.col("like_count"), F.lit(0)).cast("long").alias("like_count"),
        F.coalesce(F.col("coin_count"), F.lit(0)).cast("long").alias("coin_count"),
        F.coalesce(F.col("favorite_count"), F.lit(0)).cast("long").alias("favorite_count"),
        F.coalesce(F.col("share_count"), F.lit(0)).cast("long").alias("share_count"),
        F.coalesce(F.col("total_interaction_count"), F.lit(0))
        .cast("long")
        .alias("total_interaction_count"),
        F.coalesce(F.col("interaction_per_10k_views"), F.lit(0.0))
        .cast("double")
        .alias("interaction_per_10k_views"),
        F.coalesce(F.col("like_rate"), F.lit(0.0)).cast("double").alias("like_rate"),
        F.coalesce(F.col("coin_rate"), F.lit(0.0)).cast("double").alias("coin_rate"),
        F.coalesce(F.col("favorite_rate"), F.lit(0.0)).cast("double").alias("favorite_rate"),
        F.coalesce(F.col("reply_rate"), F.lit(0.0)).cast("double").alias("reply_rate"),
        F.coalesce(F.col("video_age_days"), F.lit(0)).cast("long").alias("video_age_days"),
        F.coalesce(F.col("sentiment_label"), F.lit("unknown")).alias("video_sentiment_label"),
        F.coalesce(F.col("sentiment_score"), F.lit(0.5)).cast("double").alias(
            "video_sentiment_score"
        ),
        F.coalesce(F.col("sentiment_method"), F.lit("missing")).alias("video_sentiment_method"),
        F.coalesce(F.col("page_count"), F.lit(0)).cast("int").alias("page_count"),
        F.coalesce(F.col("title_len"), F.lit(0)).cast("int").alias("title_len"),
        F.coalesce(F.col("description_len"), F.lit(0)).cast("int").alias("description_len"),
        F.coalesce(F.col("search_hit_count"), F.lit(0)).cast("long").alias("search_hit_count"),
        F.coalesce(F.col("topic_count"), F.lit(0)).cast("long").alias("topic_count"),
        F.coalesce(F.col("search_order_count"), F.lit(0)).cast("long").alias(
            "search_order_count"
        ),
        F.col("best_estimated_rank").cast("double").alias("best_estimated_rank"),
        F.col("avg_estimated_rank").cast("double").alias("avg_estimated_rank"),
        F.col("median_estimated_rank").cast("double").alias("median_estimated_rank"),
        F.coalesce(F.col("danmaku_event_count"), F.lit(0)).cast("long").alias(
            "danmaku_event_count"
        ),
        F.coalesce(F.col("danmaku_unique_sender_count"), F.lit(0)).cast("long").alias(
            "danmaku_unique_sender_count"
        ),
        F.coalesce(F.col("danmaku_page_count"), F.lit(0)).cast("long").alias("danmaku_page_count"),
        F.coalesce(F.col("avg_danmaku_content_len"), F.lit(0.0))
        .cast("double")
        .alias("avg_danmaku_content_len"),
        F.coalesce(F.col("median_danmaku_content_len"), F.lit(0.0))
        .cast("double")
        .alias("median_danmaku_content_len"),
        F.coalesce(F.col("avg_danmaku_progress_sec"), F.lit(0.0))
        .cast("double")
        .alias("avg_danmaku_progress_sec"),
        "first_danmaku_time",
        "last_danmaku_time",
        F.coalesce(F.col("positive_danmaku_count"), F.lit(0)).cast("long").alias(
            "positive_danmaku_count"
        ),
        F.coalesce(F.col("neutral_danmaku_count"), F.lit(0)).cast("long").alias(
            "neutral_danmaku_count"
        ),
        F.coalesce(F.col("negative_danmaku_count"), F.lit(0)).cast("long").alias(
            "negative_danmaku_count"
        ),
        F.coalesce(F.col("unknown_danmaku_count"), F.lit(0)).cast("long").alias(
            "unknown_danmaku_count"
        ),
        F.coalesce(F.col("positive_danmaku_rate"), F.lit(0.0)).cast("double").alias(
            "positive_danmaku_rate"
        ),
        F.coalesce(F.col("neutral_danmaku_rate"), F.lit(0.0)).cast("double").alias(
            "neutral_danmaku_rate"
        ),
        F.coalesce(F.col("negative_danmaku_rate"), F.lit(0.0)).cast("double").alias(
            "negative_danmaku_rate"
        ),
        F.coalesce(F.col("unknown_danmaku_rate"), F.lit(0.0)).cast("double").alias(
            "unknown_danmaku_rate"
        ),
        F.coalesce(F.col("avg_danmaku_sentiment_score"), F.lit(0.5))
        .cast("double")
        .alias("avg_danmaku_sentiment_score"),
    )

    enriched = (
        features.withColumn("log_view_count", safe_log1p("view_count"))
        .withColumn("log_like_count", safe_log1p("like_count"))
        .withColumn("log_coin_count", safe_log1p("coin_count"))
        .withColumn("log_favorite_count", safe_log1p("favorite_count"))
        .withColumn("log_reply_count", safe_log1p("reply_count"))
        .withColumn("log_total_interaction_count", safe_log1p("total_interaction_count"))
        .withColumn("log_danmaku_event_count", safe_log1p("danmaku_event_count"))
        .withColumn(
            "search_rank_score_raw",
            F.when(
                F.col("best_estimated_rank") > F.lit(0.0),
                F.lit(1.0) / F.col("best_estimated_rank"),
            ).otherwise(F.lit(0.0)),
        )
    )

    return add_rank_columns(
        enriched,
        (
            ("log_view_count", "view_rank"),
            ("log_total_interaction_count", "total_interaction_rank"),
            ("interaction_per_10k_views", "interaction_rank"),
            ("log_danmaku_event_count", "danmaku_rank"),
            ("video_sentiment_score", "video_sentiment_rank"),
            ("avg_danmaku_sentiment_score", "danmaku_sentiment_rank"),
            ("negative_danmaku_rate", "negative_danmaku_rate_rank"),
            ("search_rank_score_raw", "search_rank_score"),
        ),
    ).withColumn("generated_at", F.current_timestamp())


def build_hot_video_score(feature_matrix: DataFrame) -> DataFrame:
    scored = feature_matrix.withColumn(
        "hot_score",
        F.round(
            F.lit(100.0)
            * (
                F.lit(0.30) * F.col("view_rank")
                + F.lit(0.20) * F.col("total_interaction_rank")
                + F.lit(0.15) * F.col("interaction_rank")
                + F.lit(0.15) * F.col("danmaku_rank")
                + F.lit(0.10) * F.col("danmaku_sentiment_rank")
                + F.lit(0.10) * F.col("search_rank_score")
            ),
            4,
        ),
    )
    scored = add_percentile_rank(scored, "hot_score", "hot_percentile")
    return scored.select(
        "feature_version",
        "video_key",
        "bvid",
        "title",
        "up_key",
        "up_name",
        "hot_score",
        "hot_percentile",
        F.when(F.col("hot_percentile") >= F.lit(0.95), F.lit("viral"))
        .when(F.col("hot_percentile") >= F.lit(0.80), F.lit("hot"))
        .when(F.col("hot_percentile") >= F.lit(0.50), F.lit("warm"))
        .otherwise(F.lit("normal"))
        .alias("hot_level"),
        "view_count",
        "total_interaction_count",
        "interaction_per_10k_views",
        "danmaku_event_count",
        "positive_danmaku_rate",
        "negative_danmaku_rate",
        "avg_danmaku_sentiment_score",
        "view_rank",
        "total_interaction_rank",
        "interaction_rank",
        "danmaku_rank",
        "danmaku_sentiment_rank",
        "search_rank_score",
        F.current_timestamp().alias("generated_at"),
    )


def anomaly_frame(
    source: DataFrame,
    condition: Column,
    anomaly_type: str,
    score: Column,
    reason: str,
) -> DataFrame:
    return source.filter(condition).select(
        "feature_version",
        "video_key",
        "bvid",
        "title",
        F.lit(anomaly_type).alias("anomaly_type"),
        F.round(score, 4).alias("anomaly_score"),
        F.lit(reason).alias("reason"),
        "hot_score",
        "hot_percentile",
        "hot_level",
        "view_count",
        "interaction_per_10k_views",
        "danmaku_event_count",
        "negative_danmaku_rate",
        "avg_danmaku_sentiment_score",
        F.current_timestamp().alias("generated_at"),
    )


def build_video_anomaly(feature_matrix: DataFrame, hot_scores: DataFrame) -> DataFrame:
    source = feature_matrix.join(
        hot_scores.select(
            "video_key",
            "hot_score",
            "hot_percentile",
            "hot_level",
        ),
        on="video_key",
        how="left",
    )
    anomalies = [
        anomaly_frame(
            source,
            F.col("hot_percentile") >= F.lit(0.95),
            "viral_hot_video",
            F.lit(100.0) * F.col("hot_percentile"),
            "overall hot score is in the top 5 percent",
        ),
        anomaly_frame(
            source,
            (F.col("view_rank") <= F.lit(0.30)) & (F.col("interaction_rank") >= F.lit(0.85)),
            "low_view_high_interaction",
            F.lit(100.0) * (F.col("interaction_rank") - F.col("view_rank")),
            "low exposure but unusually strong interaction quality",
        ),
        anomaly_frame(
            source,
            (F.col("view_rank") >= F.lit(0.80)) & (F.col("interaction_rank") <= F.lit(0.25)),
            "high_view_low_interaction",
            F.lit(100.0) * (F.col("view_rank") - F.col("interaction_rank")),
            "high exposure but weak normalized interaction",
        ),
        anomaly_frame(
            source,
            (F.col("danmaku_rank") >= F.lit(0.70))
            & (F.col("negative_danmaku_rate") >= F.lit(0.45))
            & (F.col("negative_danmaku_count") >= F.lit(10)),
            "high_danmaku_negative_sentiment",
            F.lit(100.0)
            * (
                F.lit(0.50) * F.col("danmaku_rank")
                + F.lit(0.50) * F.col("negative_danmaku_rate")
            ),
            "many danmaku events and a high negative sentiment ratio",
        ),
        anomaly_frame(
            source,
            (F.col("hot_percentile") >= F.lit(0.80))
            & (F.col("avg_danmaku_sentiment_score") <= F.lit(0.35)),
            "hot_but_negative_audience",
            F.lit(100.0)
            * (
                F.lit(0.60) * F.col("hot_percentile")
                + F.lit(0.40) * (F.lit(1.0) - F.col("avg_danmaku_sentiment_score"))
            ),
            "high heat but low average danmaku positive probability",
        ),
    ]

    output = anomalies[0]
    for frame in anomalies[1:]:
        output = output.unionByName(frame)
    return output


def cluster_name_for_stats(row) -> str:
    if row["avg_hot_score"] is not None and row["avg_hot_score"] >= 70:
        if row["avg_negative_danmaku_rate"] is not None and row["avg_negative_danmaku_rate"] >= 0.45:
            return "hot_but_controversial"
        return "high_heat_high_interaction"
    if (
        row["avg_view_rank"] is not None
        and row["avg_view_rank"] >= 0.65
        and row["avg_interaction_rank"] is not None
        and row["avg_interaction_rank"] <= 0.40
    ):
        return "high_view_low_interaction"
    if (
        row["avg_view_rank"] is not None
        and row["avg_view_rank"] <= 0.45
        and row["avg_interaction_rank"] is not None
        and row["avg_interaction_rank"] >= 0.60
    ):
        return "niche_but_sticky"
    if row["avg_danmaku_rank"] is not None and row["avg_danmaku_rank"] >= 0.65:
        return "danmaku_active"
    return "long_tail_regular"


def build_video_cluster(
    spark,
    feature_matrix: DataFrame,
    hot_scores: DataFrame,
    cluster_k: int,
    seed: int,
) -> DataFrame:
    cluster_input = feature_matrix.join(
        hot_scores.select("video_key", "hot_score", "hot_level", "hot_percentile"),
        on="video_key",
        how="left",
    )
    feature_cols = [
        "log_view_count",
        "log_like_count",
        "log_favorite_count",
        "log_coin_count",
        "log_reply_count",
        "log_danmaku_event_count",
        "interaction_per_10k_views",
        "positive_danmaku_rate",
        "negative_danmaku_rate",
        "video_sentiment_score",
        "avg_danmaku_sentiment_score",
        "title_len",
        "description_len",
        "video_age_days",
    ]
    rows_for_training = cluster_input
    for col_name in feature_cols:
        rows_for_training = rows_for_training.withColumn(
            col_name,
            F.coalesce(F.col(col_name).cast("double"), F.lit(0.0)),
        )

    video_count = rows_for_training.count()
    effective_k = max(1, min(cluster_k, video_count))
    if effective_k == 1:
        return rows_for_training.select(
            "feature_version",
            "video_key",
            "bvid",
            "title",
            F.lit(0).alias("cluster_id"),
            F.lit("single_cluster").alias("cluster_name"),
            F.lit(video_count).cast("long").alias("cluster_size"),
            "hot_score",
            "hot_level",
            "view_count",
            "interaction_per_10k_views",
            "danmaku_event_count",
            "negative_danmaku_rate",
            F.current_timestamp().alias("generated_at"),
        )

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features", handleInvalid="keep")
    assembled = assembler.transform(rows_for_training)
    scaler = StandardScaler(inputCol="raw_features", outputCol="scaled_features", withMean=True, withStd=True)
    scaler_model = scaler.fit(assembled)
    scaled = scaler_model.transform(assembled)
    kmeans = KMeans(
        k=effective_k,
        seed=seed,
        featuresCol="scaled_features",
        predictionCol="cluster_id",
    )
    model = kmeans.fit(scaled)
    predictions = model.transform(scaled).select(
        "feature_version",
        "video_key",
        "bvid",
        "title",
        "cluster_id",
        "hot_score",
        "hot_level",
        "view_count",
        "view_rank",
        "interaction_rank",
        "interaction_per_10k_views",
        "danmaku_rank",
        "danmaku_event_count",
        "negative_danmaku_rate",
    )
    cluster_stats = predictions.groupBy("cluster_id").agg(
        F.count("*").alias("cluster_size"),
        F.avg("hot_score").alias("avg_hot_score"),
        F.avg("view_rank").alias("avg_view_rank"),
        F.avg("interaction_rank").alias("avg_interaction_rank"),
        F.avg("danmaku_rank").alias("avg_danmaku_rank"),
        F.avg("negative_danmaku_rate").alias("avg_negative_danmaku_rate"),
    )
    mapping_rows = [
        (int(row["cluster_id"]), cluster_name_for_stats(row))
        for row in cluster_stats.collect()
    ]
    mapping = spark.createDataFrame(mapping_rows, "cluster_id int, cluster_name string")
    return (
        predictions.join(cluster_stats, on="cluster_id", how="left")
        .join(mapping, on="cluster_id", how="left")
        .select(
            "feature_version",
            "video_key",
            "bvid",
            "title",
            "cluster_id",
            "cluster_name",
            "cluster_size",
            "avg_hot_score",
            "hot_score",
            "hot_level",
            "view_count",
            "interaction_per_10k_views",
            "danmaku_event_count",
            "negative_danmaku_rate",
            F.current_timestamp().alias("generated_at"),
        )
    )


def build_cluster_profile(video_cluster: DataFrame, feature_matrix: DataFrame) -> DataFrame:
    source = video_cluster.join(
        feature_matrix.select(
            "video_key",
            "video_sentiment_label",
            "video_sentiment_score",
            "avg_danmaku_sentiment_score",
            "positive_danmaku_rate",
        ),
        on="video_key",
        how="left",
    )
    grouped = source.groupBy("feature_version", "cluster_id", "cluster_name").agg(
        F.max("cluster_size").alias("cluster_size"),
        F.countDistinct("video_key").alias("video_count"),
        F.avg("hot_score").alias("avg_hot_score"),
        F.expr("percentile_approx(view_count, 0.5)").alias("median_view_count"),
        F.avg("view_count").alias("avg_view_count"),
        F.avg("interaction_per_10k_views").alias("avg_interaction_per_10k_views"),
        F.avg("danmaku_event_count").alias("avg_danmaku_event_count"),
        F.avg("negative_danmaku_rate").alias("avg_negative_danmaku_rate"),
        F.avg("positive_danmaku_rate").alias("avg_positive_danmaku_rate"),
        F.avg("video_sentiment_score").alias("avg_video_sentiment_score"),
        F.avg("avg_danmaku_sentiment_score").alias("avg_danmaku_sentiment_score"),
        F.sum(F.when(F.col("hot_level") == "viral", F.lit(1)).otherwise(F.lit(0))).alias(
            "viral_video_count"
        ),
        F.sum(F.when(F.col("hot_level") == "hot", F.lit(1)).otherwise(F.lit(0))).alias(
            "hot_video_count"
        ),
        F.sum(F.when(F.col("video_sentiment_label") == "positive", F.lit(1)).otherwise(F.lit(0))).alias(
            "positive_video_count"
        ),
        F.sum(F.when(F.col("video_sentiment_label") == "neutral", F.lit(1)).otherwise(F.lit(0))).alias(
            "neutral_video_count"
        ),
        F.sum(F.when(F.col("video_sentiment_label") == "negative", F.lit(1)).otherwise(F.lit(0))).alias(
            "negative_video_count"
        ),
    )
    ranked = add_rank_columns(
        grouped,
        (
            ("avg_hot_score", "hot_score_rank"),
            ("avg_view_count", "view_rank"),
            ("avg_interaction_per_10k_views", "interaction_rank"),
            ("avg_danmaku_event_count", "danmaku_rank"),
        ),
    )
    return ranked.select(
        "feature_version",
        "cluster_id",
        "cluster_name",
        "cluster_size",
        "video_count",
        "avg_hot_score",
        "median_view_count",
        "avg_view_count",
        "avg_interaction_per_10k_views",
        "avg_danmaku_event_count",
        "avg_positive_danmaku_rate",
        "avg_negative_danmaku_rate",
        "avg_video_sentiment_score",
        "avg_danmaku_sentiment_score",
        "viral_video_count",
        "hot_video_count",
        "positive_video_count",
        "neutral_video_count",
        "negative_video_count",
        F.round(
            F.lit(100.0)
            * (
                F.lit(0.35) * F.col("hot_score_rank")
                + F.lit(0.25) * F.col("view_rank")
                + F.lit(0.25) * F.col("interaction_rank")
                + F.lit(0.15) * F.col("danmaku_rank")
            ),
            4,
        ).alias("cluster_heat_score"),
        F.current_timestamp().alias("generated_at"),
    )


def build_up_influence_score(feature_matrix: DataFrame, hot_scores: DataFrame) -> DataFrame:
    source = feature_matrix.join(
        hot_scores.select("video_key", "hot_score", "hot_percentile", "hot_level"),
        on="video_key",
        how="left",
    ).filter(F.col("up_key").isNotNull())
    grouped = source.groupBy("up_key", "up_name").agg(
        F.countDistinct("video_key").alias("video_count"),
        F.sum("view_count").alias("total_view_count"),
        F.sum("total_interaction_count").alias("total_interaction_count"),
        F.avg("interaction_per_10k_views").alias("avg_interaction_per_10k_views"),
        F.avg("hot_score").alias("avg_hot_score"),
        F.sum(F.when(F.col("hot_percentile") >= F.lit(0.95), F.lit(1)).otherwise(F.lit(0))).alias(
            "viral_video_count"
        ),
        F.avg("avg_danmaku_sentiment_score").alias("avg_danmaku_sentiment_score"),
        F.avg("negative_danmaku_rate").alias("avg_negative_danmaku_rate"),
    )
    ranked = add_rank_columns(
        grouped,
        (
            ("total_view_count", "total_view_rank"),
            ("total_interaction_count", "total_interaction_rank"),
            ("avg_interaction_per_10k_views", "avg_interaction_rank"),
            ("viral_video_count", "viral_video_rank"),
        ),
    )
    scored = ranked.withColumn(
        "influence_score",
        F.round(
            F.lit(100.0)
            * (
                F.lit(0.30) * F.col("total_view_rank")
                + F.lit(0.25) * F.col("total_interaction_rank")
                + F.lit(0.25) * F.col("avg_interaction_rank")
                + F.lit(0.20) * F.col("viral_video_rank")
            ),
            4,
        ),
    )
    scored = add_percentile_rank(scored, "influence_score", "influence_percentile")
    return scored.select(
        "up_key",
        "up_name",
        "video_count",
        "total_view_count",
        "total_interaction_count",
        "avg_interaction_per_10k_views",
        "avg_hot_score",
        "viral_video_count",
        "avg_danmaku_sentiment_score",
        "avg_negative_danmaku_rate",
        "influence_score",
        "influence_percentile",
        F.when(F.col("influence_percentile") >= F.lit(0.95), F.lit("leading_up"))
        .when(F.col("influence_percentile") >= F.lit(0.80), F.lit("strong_up"))
        .when(F.col("influence_percentile") >= F.lit(0.50), F.lit("normal_up"))
        .otherwise(F.lit("long_tail_up"))
        .alias("influence_level"),
        F.current_timestamp().alias("generated_at"),
    )


def build_topic_profile(
    fact_topic_video: DataFrame,
    dim_topic: DataFrame,
    feature_matrix: DataFrame,
    hot_scores: DataFrame,
) -> DataFrame:
    topic_video = fact_topic_video.select("topic_key", "video_key").dropDuplicates(
        ["topic_key", "video_key"]
    )
    source = (
        topic_video.join(dim_topic, on="topic_key", how="left")
        .join(feature_matrix, on="video_key", how="left")
        .join(hot_scores.select("video_key", "hot_score", "hot_percentile"), on="video_key", how="left")
    )
    grouped = source.groupBy(
        "topic_key",
        "source_keyword",
        "query_keyword",
        "required_title_terms",
        "is_combo_search",
    ).agg(
        F.countDistinct("video_key").alias("video_count"),
        F.countDistinct("up_key").alias("up_count"),
        F.expr("percentile_approx(view_count, 0.5)").alias("median_view_count"),
        F.avg("view_count").alias("avg_view_count"),
        F.expr("percentile_approx(interaction_per_10k_views, 0.5)").alias(
            "median_interaction_per_10k_views"
        ),
        F.avg("interaction_per_10k_views").alias("avg_interaction_per_10k_views"),
        safe_ratio(
            F.sum(F.when(F.col("video_sentiment_label") == "positive", F.lit(1)).otherwise(F.lit(0))),
            F.countDistinct("video_key"),
        ).alias("positive_ratio"),
        safe_ratio(
            F.sum(F.when(F.col("video_sentiment_label") == "negative", F.lit(1)).otherwise(F.lit(0))),
            F.countDistinct("video_key"),
        ).alias("negative_ratio"),
        F.avg("positive_danmaku_rate").alias("avg_positive_danmaku_rate"),
        F.avg("negative_danmaku_rate").alias("avg_negative_danmaku_rate"),
        F.sum(F.when(F.col("hot_percentile") >= F.lit(0.95), F.lit(1)).otherwise(F.lit(0))).alias(
            "viral_video_count"
        ),
        F.avg("hot_score").alias("avg_hot_score"),
        F.sum("danmaku_event_count").alias("total_danmaku_count"),
    )
    ranked = add_rank_columns(
        grouped,
        (
            ("video_count", "video_count_rank"),
            ("median_view_count", "median_view_rank"),
            ("median_interaction_per_10k_views", "median_interaction_rank"),
            ("viral_video_count", "viral_video_rank"),
        ),
    )
    return ranked.select(
        "topic_key",
        "source_keyword",
        "query_keyword",
        "required_title_terms",
        "is_combo_search",
        "video_count",
        "up_count",
        "median_view_count",
        "avg_view_count",
        "median_interaction_per_10k_views",
        "avg_interaction_per_10k_views",
        "positive_ratio",
        "negative_ratio",
        "avg_positive_danmaku_rate",
        "avg_negative_danmaku_rate",
        "viral_video_count",
        "avg_hot_score",
        "total_danmaku_count",
        F.round(
            F.lit(100.0)
            * (
                F.lit(0.35) * F.col("video_count_rank")
                + F.lit(0.25) * F.col("median_view_rank")
                + F.lit(0.25) * F.col("median_interaction_rank")
                + F.lit(0.15) * F.col("viral_video_rank")
            ),
            4,
        ).alias("topic_heat_score"),
        F.current_timestamp().alias("generated_at"),
    )


def build_search_order_effect(
    fact_topic_video: DataFrame,
    feature_matrix: DataFrame,
    hot_scores: DataFrame,
) -> DataFrame:
    source = (
        fact_topic_video.join(feature_matrix, on="video_key", how="left")
        .join(hot_scores.select("video_key", "hot_percentile"), on="video_key", how="left")
    )
    grouped = source.groupBy("search_order").agg(
        F.count("*").alias("hit_count"),
        F.countDistinct("video_key").alias("video_count"),
        F.expr("percentile_approx(estimated_rank, 0.5)").alias("median_estimated_rank"),
        F.expr("percentile_approx(view_count, 0.5)").alias("median_view_count"),
        F.expr("percentile_approx(interaction_per_10k_views, 0.5)").alias(
            "median_interaction_per_10k_views"
        ),
        F.avg("view_count").alias("avg_view_count"),
        F.avg("interaction_per_10k_views").alias("avg_interaction_per_10k_views"),
        F.countDistinct(F.when(F.col("hot_percentile") >= F.lit(0.90), F.col("video_key"))).alias(
            "top_10pct_video_count"
        ),
    )
    ranked = add_rank_columns(
        grouped,
        (
            ("video_count", "video_count_rank"),
            ("median_view_count", "median_view_rank"),
            ("median_interaction_per_10k_views", "median_interaction_rank"),
            ("top_10pct_video_count", "top_10pct_rank"),
        ),
    )
    return ranked.select(
        "search_order",
        "hit_count",
        "video_count",
        "median_estimated_rank",
        "median_view_count",
        "median_interaction_per_10k_views",
        "avg_view_count",
        "avg_interaction_per_10k_views",
        "top_10pct_video_count",
        F.round(
            F.lit(100.0)
            * (
                F.lit(0.30) * F.col("video_count_rank")
                + F.lit(0.30) * F.col("median_view_rank")
                + F.lit(0.25) * F.col("median_interaction_rank")
                + F.lit(0.15) * F.col("top_10pct_rank")
            ),
            4,
        ).alias("effectiveness_score"),
        F.current_timestamp().alias("generated_at"),
    )


def build_topic_cluster_mix(
    fact_topic_video: DataFrame,
    dim_topic: DataFrame,
    video_cluster: DataFrame,
) -> DataFrame:
    topic_video = fact_topic_video.select("topic_key", "video_key").dropDuplicates(
        ["topic_key", "video_key"]
    )
    source = (
        topic_video.join(dim_topic, on="topic_key", how="left")
        .join(video_cluster, on="video_key", how="left")
        .filter(F.col("cluster_id").isNotNull())
    )
    grouped = source.groupBy(
        "feature_version",
        "topic_key",
        "source_keyword",
        "query_keyword",
        "cluster_id",
        "cluster_name",
    ).agg(
        F.countDistinct("video_key").alias("video_count"),
        F.avg("hot_score").alias("avg_hot_score"),
        F.avg("interaction_per_10k_views").alias("avg_interaction_per_10k_views"),
        F.avg("danmaku_event_count").alias("avg_danmaku_event_count"),
        F.avg("negative_danmaku_rate").alias("avg_negative_danmaku_rate"),
    )
    topic_window = Window.partitionBy("topic_key")
    rank_window = Window.partitionBy("topic_key").orderBy(
        F.col("video_count").desc(),
        F.col("avg_hot_score").desc_nulls_last(),
        F.col("cluster_id").asc(),
    )
    return (
        grouped.withColumn("topic_video_count", F.sum("video_count").over(topic_window))
        .withColumn(
            "cluster_video_share",
            safe_ratio(F.col("video_count"), F.col("topic_video_count")),
        )
        .withColumn("topic_cluster_rank", F.row_number().over(rank_window))
        .select(
            "feature_version",
            "topic_key",
            "source_keyword",
            "query_keyword",
            "cluster_id",
            "cluster_name",
            "video_count",
            "topic_video_count",
            "cluster_video_share",
            "topic_cluster_rank",
            (F.col("topic_cluster_rank") == F.lit(1)).alias("is_dominant_cluster"),
            "avg_hot_score",
            "avg_interaction_per_10k_views",
            "avg_danmaku_event_count",
            "avg_negative_danmaku_rate",
            F.current_timestamp().alias("generated_at"),
        )
    )


def up_cluster_name_for_stats(row) -> str:
    avg_influence = row["cluster_avg_influence_score"] or 0.0
    avg_hot_score = row["cluster_avg_hot_score"] or 0.0
    avg_negative_rate = row["cluster_avg_negative_danmaku_rate"] or 0.0
    avg_video_count = row["cluster_avg_video_count"] or 0.0
    avg_interaction = row["cluster_avg_interaction_per_10k_views"] or 0.0

    if avg_influence >= 70.0:
        return "top_influence_up"
    if avg_hot_score >= 55.0 and avg_negative_rate >= 0.40:
        return "controversial_traffic_up"
    if avg_video_count <= 2.0 and avg_interaction >= 250.0:
        return "niche_high_sticky_up"
    if avg_video_count >= 5.0 and avg_hot_score >= 40.0:
        return "steady_multi_video_up"
    return "long_tail_creator"


def build_up_cluster(
    spark,
    up_influence_score: DataFrame,
    cluster_k: int,
    seed: int,
) -> DataFrame:
    feature_cols = [
        "log_video_count",
        "log_total_view_count",
        "log_total_interaction_count",
        "avg_interaction_per_10k_views",
        "avg_hot_score",
        "viral_video_count",
        "avg_danmaku_sentiment_score",
        "avg_negative_danmaku_rate",
        "influence_score",
    ]
    rows_for_training = (
        up_influence_score.withColumn("log_video_count", safe_log1p("video_count"))
        .withColumn("log_total_view_count", safe_log1p("total_view_count"))
        .withColumn("log_total_interaction_count", safe_log1p("total_interaction_count"))
    )
    for col_name in feature_cols:
        rows_for_training = rows_for_training.withColumn(
            col_name,
            F.coalesce(F.col(col_name).cast("double"), F.lit(0.0)),
        )

    up_count = rows_for_training.count()
    effective_k = max(1, min(cluster_k, up_count))
    if effective_k == 1:
        return rows_for_training.select(
            "up_key",
            "up_name",
            F.lit(0).alias("cluster_id"),
            F.lit("single_cluster").alias("cluster_name"),
            F.lit(up_count).cast("long").alias("cluster_size"),
            "video_count",
            "total_view_count",
            "total_interaction_count",
            "avg_interaction_per_10k_views",
            "avg_hot_score",
            "viral_video_count",
            "avg_danmaku_sentiment_score",
            "avg_negative_danmaku_rate",
            "influence_score",
            "influence_level",
            F.current_timestamp().alias("generated_at"),
        )

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features", handleInvalid="keep")
    assembled = assembler.transform(rows_for_training)
    scaler = StandardScaler(inputCol="raw_features", outputCol="scaled_features", withMean=True, withStd=True)
    scaler_model = scaler.fit(assembled)
    scaled = scaler_model.transform(assembled)
    kmeans = KMeans(
        k=effective_k,
        seed=seed,
        featuresCol="scaled_features",
        predictionCol="cluster_id",
    )
    model = kmeans.fit(scaled)
    predictions = model.transform(scaled).select(
        "up_key",
        "up_name",
        "cluster_id",
        "video_count",
        "total_view_count",
        "total_interaction_count",
        "avg_interaction_per_10k_views",
        "avg_hot_score",
        "viral_video_count",
        "avg_danmaku_sentiment_score",
        "avg_negative_danmaku_rate",
        "influence_score",
        "influence_level",
    )
    cluster_stats = predictions.groupBy("cluster_id").agg(
        F.count("*").alias("cluster_size"),
        F.avg("video_count").alias("cluster_avg_video_count"),
        F.avg("avg_interaction_per_10k_views").alias("cluster_avg_interaction_per_10k_views"),
        F.avg("avg_hot_score").alias("cluster_avg_hot_score"),
        F.avg("avg_negative_danmaku_rate").alias("cluster_avg_negative_danmaku_rate"),
        F.avg("influence_score").alias("cluster_avg_influence_score"),
    )
    mapping_rows = [
        (int(row["cluster_id"]), up_cluster_name_for_stats(row))
        for row in cluster_stats.collect()
    ]
    mapping = spark.createDataFrame(mapping_rows, "cluster_id int, cluster_name string")
    return (
        predictions.join(cluster_stats, on="cluster_id", how="left")
        .join(mapping, on="cluster_id", how="left")
        .select(
            "up_key",
            "up_name",
            "cluster_id",
            "cluster_name",
            "cluster_size",
            "cluster_avg_video_count",
            "cluster_avg_interaction_per_10k_views",
            "cluster_avg_hot_score",
            "cluster_avg_negative_danmaku_rate",
            "cluster_avg_influence_score",
            "video_count",
            "total_view_count",
            "total_interaction_count",
            "avg_interaction_per_10k_views",
            "avg_hot_score",
            "viral_video_count",
            "avg_danmaku_sentiment_score",
            "avg_negative_danmaku_rate",
            "influence_score",
            "influence_level",
            F.current_timestamp().alias("generated_at"),
        )
    )


def build_topic_overlap(
    fact_topic_video: DataFrame,
    dim_topic: DataFrame,
) -> DataFrame:
    topic_video = fact_topic_video.select("topic_key", "video_key").dropDuplicates(
        ["topic_key", "video_key"]
    )
    topic_counts = topic_video.groupBy("topic_key").agg(
        F.countDistinct("video_key").alias("topic_video_count")
    )
    left_topics = topic_video.select(
        F.col("topic_key").alias("left_topic_key"),
        "video_key",
    )
    right_topics = topic_video.select(
        F.col("topic_key").alias("right_topic_key"),
        "video_key",
    )
    intersections = (
        left_topics.join(right_topics, on="video_key", how="inner")
        .filter(F.col("left_topic_key") < F.col("right_topic_key"))
        .groupBy("left_topic_key", "right_topic_key")
        .agg(F.countDistinct("video_key").alias("shared_video_count"))
    )
    left_counts = topic_counts.select(
        F.col("topic_key").alias("left_topic_key"),
        F.col("topic_video_count").alias("left_video_count"),
    )
    right_counts = topic_counts.select(
        F.col("topic_key").alias("right_topic_key"),
        F.col("topic_video_count").alias("right_video_count"),
    )
    left_dim = dim_topic.select(
        F.col("topic_key").alias("left_topic_key"),
        F.col("source_keyword").alias("left_source_keyword"),
        F.col("query_keyword").alias("left_query_keyword"),
    )
    right_dim = dim_topic.select(
        F.col("topic_key").alias("right_topic_key"),
        F.col("source_keyword").alias("right_source_keyword"),
        F.col("query_keyword").alias("right_query_keyword"),
    )
    enriched = (
        intersections.join(left_counts, on="left_topic_key", how="left")
        .join(right_counts, on="right_topic_key", how="left")
        .join(left_dim, on="left_topic_key", how="left")
        .join(right_dim, on="right_topic_key", how="left")
    )
    union_count = (
        F.col("left_video_count") + F.col("right_video_count") - F.col("shared_video_count")
    )
    min_topic_count = F.least(F.col("left_video_count"), F.col("right_video_count"))
    return enriched.select(
        "left_topic_key",
        "left_source_keyword",
        "left_query_keyword",
        "right_topic_key",
        "right_source_keyword",
        "right_query_keyword",
        "left_video_count",
        "right_video_count",
        "shared_video_count",
        safe_ratio(F.col("shared_video_count"), union_count).alias("jaccard_similarity"),
        safe_ratio(F.col("shared_video_count"), min_topic_count).alias("overlap_coefficient"),
        F.current_timestamp().alias("generated_at"),
    )


def build_topic_uniqueness(
    fact_topic_video: DataFrame,
    dim_topic: DataFrame,
) -> DataFrame:
    topic_video = fact_topic_video.select("topic_key", "video_key").dropDuplicates(
        ["topic_key", "video_key"]
    )
    video_topic_count = topic_video.groupBy("video_key").agg(
        F.countDistinct("topic_key").alias("video_topic_count")
    )
    joined = topic_video.join(video_topic_count, on="video_key", how="left")
    grouped = joined.groupBy("topic_key").agg(
        F.countDistinct("video_key").alias("video_count"),
        F.countDistinct(F.when(F.col("video_topic_count") == 1, F.col("video_key"))).alias(
            "unique_video_count"
        ),
        F.countDistinct(F.when(F.col("video_topic_count") > 1, F.col("video_key"))).alias(
            "shared_video_count"
        ),
        F.avg("video_topic_count").alias("avg_topic_count_per_video"),
    )
    return (
        grouped.join(dim_topic, on="topic_key", how="left")
        .select(
            "topic_key",
            "source_keyword",
            "query_keyword",
            "required_title_terms",
            "is_combo_search",
            "video_count",
            "unique_video_count",
            "shared_video_count",
            safe_ratio(F.col("unique_video_count"), F.col("video_count")).alias("unique_ratio"),
            safe_ratio(F.col("shared_video_count"), F.col("video_count")).alias("shared_ratio"),
            "avg_topic_count_per_video",
            F.current_timestamp().alias("generated_at"),
        )
    )


def build_danmaku_repetition_profile(
    fact_danmaku_event: DataFrame,
    top_repeated_per_video: int,
) -> DataFrame:
    content_profile = (
        fact_danmaku_event.filter(F.col("content_hash").isNotNull())
        .groupBy("video_key", "bvid", "content_hash")
        .agg(
            F.first("content", ignorenulls=True).alias("content"),
            F.count("*").alias("repeat_count"),
            F.approx_count_distinct("mid_hash").alias("unique_sender_count"),
            F.min("send_time").alias("first_seen_time"),
            F.max("send_time").alias("last_seen_time"),
            F.sum(F.when(F.col("sentiment_label") == "positive", F.lit(1)).otherwise(F.lit(0))).alias(
                "positive_count"
            ),
            F.sum(F.when(F.col("sentiment_label") == "neutral", F.lit(1)).otherwise(F.lit(0))).alias(
                "neutral_count"
            ),
            F.sum(F.when(F.col("sentiment_label") == "negative", F.lit(1)).otherwise(F.lit(0))).alias(
                "negative_count"
            ),
            F.avg("sentiment_score").alias("avg_sentiment_score"),
        )
        .filter(F.col("repeat_count") >= F.lit(2))
    )
    ranked = content_profile.withColumn(
        "repetition_rank_in_video",
        F.row_number().over(
            Window.partitionBy("video_key").orderBy(
                F.col("repeat_count").desc(),
                F.col("unique_sender_count").desc(),
                F.col("content_hash").asc(),
            )
        ),
    )
    return ranked.filter(F.col("repetition_rank_in_video") <= F.lit(top_repeated_per_video)).select(
        "video_key",
        "bvid",
        "content_hash",
        F.substring(F.col("content"), 1, 120).alias("content_sample"),
        "repeat_count",
        "unique_sender_count",
        "repetition_rank_in_video",
        "first_seen_time",
        "last_seen_time",
        "positive_count",
        "neutral_count",
        "negative_count",
        F.when(
            (F.col("positive_count") >= F.col("neutral_count"))
            & (F.col("positive_count") >= F.col("negative_count")),
            F.lit("positive"),
        )
        .when(
            (F.col("negative_count") >= F.col("positive_count"))
            & (F.col("negative_count") >= F.col("neutral_count")),
            F.lit("negative"),
        )
        .otherwise(F.lit("neutral"))
        .alias("dominant_sentiment_label"),
        "avg_sentiment_score",
        F.current_timestamp().alias("generated_at"),
    )


def build_potential_video_score(
    feature_matrix: DataFrame,
    hot_scores: DataFrame,
) -> DataFrame:
    scored = feature_matrix.join(
        hot_scores.select("video_key", "hot_score", "hot_percentile", "hot_level"),
        on="video_key",
        how="left",
    ).withColumn(
        "exposure_gap",
        F.greatest(F.col("interaction_rank") - F.col("view_rank"), F.lit(0.0)),
    )
    scored = scored.withColumn(
        "potential_score",
        F.round(
            F.lit(100.0)
            * (
                F.lit(0.35) * F.col("exposure_gap")
                + F.lit(0.20) * F.col("interaction_rank")
                + F.lit(0.15) * F.col("danmaku_rank")
                + F.lit(0.15) * F.col("danmaku_sentiment_rank")
                + F.lit(0.15) * F.col("search_rank_score")
            ),
            4,
        ),
    )
    scored = add_percentile_rank(scored, "potential_score", "potential_percentile")
    return scored.select(
        "feature_version",
        "video_key",
        "bvid",
        "title",
        "up_key",
        "up_name",
        "potential_score",
        "potential_percentile",
        F.when(F.col("potential_percentile") >= F.lit(0.95), F.lit("high_potential"))
        .when(F.col("potential_percentile") >= F.lit(0.80), F.lit("medium_potential"))
        .when(F.col("potential_percentile") >= F.lit(0.50), F.lit("watchlist"))
        .otherwise(F.lit("low_potential"))
        .alias("potential_level"),
        "exposure_gap",
        "hot_score",
        "hot_level",
        "view_count",
        "view_rank",
        "interaction_per_10k_views",
        "interaction_rank",
        "danmaku_event_count",
        "danmaku_rank",
        "avg_danmaku_sentiment_score",
        "negative_danmaku_rate",
        "best_estimated_rank",
        "search_rank_score",
        F.current_timestamp().alias("generated_at"),
    )


def build_sentiment_engagement_profile(
    feature_matrix: DataFrame,
    hot_scores: DataFrame,
) -> DataFrame:
    source = (
        feature_matrix.join(
            hot_scores.select("video_key", "hot_score", "hot_level", "hot_percentile"),
            on="video_key",
            how="left",
        )
        .withColumn(
            "sentiment_label",
            F.coalesce(F.col("video_sentiment_label"), F.lit("unknown")),
        )
        .withColumn(
            "danmaku_sentiment_band",
            F.when(F.col("avg_danmaku_sentiment_score") >= F.lit(0.65), F.lit("positive_danmaku"))
            .when(F.col("avg_danmaku_sentiment_score") <= F.lit(0.35), F.lit("negative_danmaku"))
            .otherwise(F.lit("neutral_danmaku")),
        )
    )
    grouped = source.groupBy("feature_version", "sentiment_label", "danmaku_sentiment_band").agg(
        F.countDistinct("video_key").alias("video_count"),
        F.avg("view_count").alias("avg_view_count"),
        F.expr("percentile_approx(view_count, 0.5)").alias("median_view_count"),
        F.avg("total_interaction_count").alias("avg_total_interaction_count"),
        F.avg("interaction_per_10k_views").alias("avg_interaction_per_10k_views"),
        F.avg("danmaku_event_count").alias("avg_danmaku_event_count"),
        F.avg("positive_danmaku_rate").alias("avg_positive_danmaku_rate"),
        F.avg("negative_danmaku_rate").alias("avg_negative_danmaku_rate"),
        F.avg("video_sentiment_score").alias("avg_video_sentiment_score"),
        F.avg("avg_danmaku_sentiment_score").alias("avg_danmaku_sentiment_score"),
        F.avg("hot_score").alias("avg_hot_score"),
        F.sum(F.when(F.col("hot_level") == "viral", F.lit(1)).otherwise(F.lit(0))).alias(
            "viral_video_count"
        ),
        F.sum(F.when(F.col("hot_level") == "hot", F.lit(1)).otherwise(F.lit(0))).alias(
            "hot_video_count"
        ),
    )
    ranked = add_rank_columns(
        grouped,
        (
            ("avg_interaction_per_10k_views", "interaction_rank"),
            ("avg_danmaku_event_count", "danmaku_rank"),
            ("avg_hot_score", "hot_rank"),
        ),
    )
    return ranked.select(
        "feature_version",
        "sentiment_label",
        "danmaku_sentiment_band",
        "video_count",
        "avg_view_count",
        "median_view_count",
        "avg_total_interaction_count",
        "avg_interaction_per_10k_views",
        "avg_danmaku_event_count",
        "avg_positive_danmaku_rate",
        "avg_negative_danmaku_rate",
        "avg_video_sentiment_score",
        "avg_danmaku_sentiment_score",
        "avg_hot_score",
        "viral_video_count",
        "hot_video_count",
        F.round(
            F.lit(100.0)
            * (
                F.lit(0.40) * F.col("interaction_rank")
                + F.lit(0.30) * F.col("danmaku_rank")
                + F.lit(0.30) * F.col("hot_rank")
            ),
            4,
        ).alias("engagement_score"),
        F.current_timestamp().alias("generated_at"),
    )


def main() -> int:
    args = parse_args()
    if args.cluster_k < 1:
        raise ValueError("--cluster-k must be positive")
    if args.up_cluster_k < 1:
        raise ValueError("--up-cluster-k must be positive")
    if args.top_repeated_per_video < 1:
        raise ValueError("--top-repeated-per-video must be positive")

    spark = build_lakehouse_spark_session(
        "bilibili-ml-mining",
        catalog=args.catalog,
    )
    spark.sparkContext.setLogLevel("WARN")

    gold_namespace = qualified_name(args.catalog, args.gold_namespace)
    fact_video_snapshot = spark.table(
        qualified_name(args.catalog, args.gold_namespace, "fact_video_snapshot")
    ).cache()
    dim_video = spark.table(qualified_name(args.catalog, args.gold_namespace, "dim_video")).cache()
    dim_up = spark.table(qualified_name(args.catalog, args.gold_namespace, "dim_up")).cache()
    dim_topic = spark.table(qualified_name(args.catalog, args.gold_namespace, "dim_topic")).cache()
    fact_topic_video = spark.table(
        qualified_name(args.catalog, args.gold_namespace, "fact_topic_video")
    ).cache()
    dm_danmaku_video_profile = spark.table(
        qualified_name(args.catalog, args.gold_namespace, "dm_danmaku_video_profile")
    ).cache()
    fact_danmaku_event = spark.table(
        qualified_name(args.catalog, args.gold_namespace, "fact_danmaku_event")
    ).cache()

    feature_matrix = build_feature_matrix(
        fact_video_snapshot,
        dim_video,
        dim_up,
        fact_topic_video,
        dm_danmaku_video_profile,
        args.feature_version,
    ).cache()
    hot_video_score = build_hot_video_score(feature_matrix).cache()
    video_anomaly = build_video_anomaly(feature_matrix, hot_video_score).cache()
    video_cluster = build_video_cluster(
        spark,
        feature_matrix,
        hot_video_score,
        args.cluster_k,
        args.cluster_seed,
    ).cache()
    cluster_profile = build_cluster_profile(video_cluster, feature_matrix).cache()
    up_influence_score = build_up_influence_score(feature_matrix, hot_video_score).cache()
    topic_profile = build_topic_profile(
        fact_topic_video,
        dim_topic,
        feature_matrix,
        hot_video_score,
    ).cache()
    search_order_effect = build_search_order_effect(
        fact_topic_video,
        feature_matrix,
        hot_video_score,
    ).cache()
    topic_cluster_mix = build_topic_cluster_mix(
        fact_topic_video,
        dim_topic,
        video_cluster,
    ).cache()
    up_cluster = build_up_cluster(
        spark,
        up_influence_score,
        args.up_cluster_k,
        args.cluster_seed,
    ).cache()
    topic_overlap = build_topic_overlap(fact_topic_video, dim_topic).cache()
    topic_uniqueness = build_topic_uniqueness(fact_topic_video, dim_topic).cache()
    danmaku_repetition_profile = build_danmaku_repetition_profile(
        fact_danmaku_event,
        args.top_repeated_per_video,
    ).cache()
    potential_video_score = build_potential_video_score(feature_matrix, hot_video_score).cache()
    sentiment_engagement_profile = build_sentiment_engagement_profile(
        feature_matrix,
        hot_video_score,
    ).cache()

    outputs = [
        ("ml_video_feature_matrix", feature_matrix),
        ("ml_hot_video_score", hot_video_score),
        ("ml_video_anomaly", video_anomaly),
        ("ml_video_cluster", video_cluster),
        ("ml_cluster_profile", cluster_profile),
        ("ml_up_cluster", up_cluster),
        ("ml_potential_video_score", potential_video_score),
        ("ml_topic_cluster_mix", topic_cluster_mix),
        ("ml_sentiment_engagement_profile", sentiment_engagement_profile),
        ("dm_up_influence_score", up_influence_score),
        ("dm_topic_profile", topic_profile),
        ("dm_search_order_effect", search_order_effect),
        ("dm_topic_overlap", topic_overlap),
        ("dm_topic_uniqueness", topic_uniqueness),
        ("dm_danmaku_repetition_profile", danmaku_repetition_profile),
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

    print(f"feature_version={args.feature_version}")
    print(f"cluster_k_requested={args.cluster_k}")
    print(f"up_cluster_k_requested={args.up_cluster_k}")
    print(f"top_repeated_per_video={args.top_repeated_per_video}")
    for name, _ in outputs:
        print(f"gold_{name}_rows={counts[name]}")

    for _, rows in outputs:
        rows.unpersist()
    fact_danmaku_event.unpersist()
    dm_danmaku_video_profile.unpersist()
    fact_topic_video.unpersist()
    dim_topic.unpersist()
    dim_up.unpersist()
    dim_video.unpersist()
    fact_video_snapshot.unpersist()
    spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
