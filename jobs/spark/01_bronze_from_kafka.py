#!/usr/bin/env python3
"""Load raw Bilibili Kafka messages into the Iceberg Bronze table."""

from __future__ import annotations

import argparse

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from common.schema import BRONZE_ENVELOPE_SCHEMA
from common.spark_session import DEFAULT_CATALOG, build_lakehouse_spark_session


DEFAULT_BOOTSTRAP = "kafka:9092"
DEFAULT_TOPIC = "bili_video_raw"
DEFAULT_NAMESPACE = "bronze"
DEFAULT_TABLE = "bili_video_raw"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    parser.add_argument("--table", default=DEFAULT_TABLE)
    return parser.parse_args()


def quote_identifier(identifier: str) -> str:
    """Return a Spark SQL identifier after rejecting unsupported characters."""
    if not identifier.replace("_", "").isalnum():
        raise ValueError(f"unsupported SQL identifier: {identifier!r}")
    return f"`{identifier}`"


def qualified_table(args: argparse.Namespace) -> str:
    return ".".join(
        quote_identifier(part)
        for part in (args.catalog, args.namespace, args.table)
    )


def qualified_namespace(args: argparse.Namespace) -> str:
    return ".".join(
        quote_identifier(part) for part in (args.catalog, args.namespace)
    )


def read_kafka_batch(spark, args: argparse.Namespace) -> DataFrame:
    """Read a bounded snapshot of the Kafka topic from earliest to latest."""
    return (
        spark.read.format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap)
        .option("subscribe", args.topic)
        .option("startingOffsets", "earliest")
        .option("endingOffsets", "latest")
        .option("failOnDataLoss", "true")
        .load()
        .select(
            F.col("key").cast("string").alias("message_key"),
            F.col("value").cast("string").alias("raw_json"),
            "partition",
            "offset",
        )
    )


def parse_bronze_rows(kafka_rows: DataFrame) -> DataFrame:
    """Extract envelope metadata while retaining the original Kafka value."""
    return (
        kafka_rows.withColumn(
            "_envelope",
            F.from_json("raw_json", BRONZE_ENVELOPE_SCHEMA),
        )
        .select(
            F.col("_envelope.source_file").alias("source_file"),
            F.to_timestamp("_envelope.ingest_time").alias("ingest_time"),
            F.col("_envelope.row_number").alias("row_number"),
            "message_key",
            "raw_json",
            "partition",
            "offset",
        )
    )


def count_rows(frame: DataFrame) -> int:
    return frame.count()


def main() -> int:
    args = parse_args()
    target_table = qualified_table(args)
    namespace = qualified_namespace(args)
    spark = build_lakehouse_spark_session(
        "bilibili-bronze-from-kafka",
        catalog=args.catalog,
    )
    spark.sparkContext.setLogLevel("WARN")

    parsed_rows = parse_bronze_rows(read_kafka_batch(spark, args)).cache()
    input_rows = count_rows(parsed_rows)

    invalid_rows = parsed_rows.filter(
        F.col("source_file").isNull()
        | F.col("ingest_time").isNull()
        | F.col("row_number").isNull()
        | F.col("message_key").isNull()
        | F.col("raw_json").isNull()
    ).cache()
    invalid_count = count_rows(invalid_rows)

    print(f"kafka_bootstrap={args.bootstrap}")
    print(f"kafka_topic={args.topic}")
    print(f"kafka_input_rows={input_rows}")
    print(f"invalid_rows={invalid_count}")

    if invalid_count:
        invalid_rows.select("partition", "offset", "raw_json").show(
            n=min(invalid_count, 5),
            truncate=200,
        )
        raise RuntimeError("invalid Kafka envelopes found; Bronze write aborted")

    # Replaying the same source CSV must not duplicate Bronze records.
    bronze_rows = (
        parsed_rows.select(
            "source_file",
            "ingest_time",
            "row_number",
            "message_key",
            "raw_json",
        )
        .dropDuplicates(["source_file", "row_number", "message_key"])
        .cache()
    )
    unique_rows = count_rows(bronze_rows)

    spark.sql(f"CREATE NAMESPACE IF NOT EXISTS {namespace}")
    spark.sql(
        f"""
        CREATE TABLE IF NOT EXISTS {target_table} (
          source_file STRING,
          ingest_time TIMESTAMP,
          row_number INT,
          message_key STRING,
          raw_json STRING
        ) USING iceberg
        """
    )

    before_count = spark.table(target_table).count()
    bronze_rows.createOrReplaceTempView("incoming_bili_video_raw")
    spark.sql(
        f"""
        MERGE INTO {target_table} AS target
        USING incoming_bili_video_raw AS source
        ON target.source_file = source.source_file
          AND target.row_number = source.row_number
          AND target.message_key = source.message_key
        WHEN NOT MATCHED THEN INSERT (
          source_file,
          ingest_time,
          row_number,
          message_key,
          raw_json
        ) VALUES (
          source.source_file,
          source.ingest_time,
          source.row_number,
          source.message_key,
          source.raw_json
        )
        """
    )
    after_count = spark.table(target_table).count()

    print(f"unique_source_rows={unique_rows}")
    print(f"bronze_table={args.catalog}.{args.namespace}.{args.table}")
    print(f"bronze_rows_before={before_count}")
    print(f"bronze_rows_after={after_count}")
    print(f"bronze_rows_inserted={after_count - before_count}")

    invalid_rows.unpersist()
    bronze_rows.unpersist()
    parsed_rows.unpersist()
    spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
