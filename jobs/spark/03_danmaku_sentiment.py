#!/usr/bin/env python3
"""Classify Silver danmaku texts into sentiment labels with a local CUDA model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Iterator, NamedTuple

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

from common.spark_session import DEFAULT_CATALOG, build_lakehouse_spark_session


DEFAULT_SILVER_NAMESPACE = "silver"
DEFAULT_DANMAKU_TABLE = "bili_danmaku"
DEFAULT_TEXT_SENTIMENT_TABLE = "bili_danmaku_text_sentiment"
DEFAULT_DANMAKU_SENTIMENT_TABLE = "bili_danmaku_sentiment"
DEFAULT_MODEL_PATH = "/workspace/models/sentiment/erlangshen-roberta-110m"
DEFAULT_BATCH_SIZE = 128
DEFAULT_WRITE_CHUNK_SIZE = 50_000
DEFAULT_MAX_LENGTH = 96
DEFAULT_NEGATIVE_THRESHOLD = 0.35
DEFAULT_POSITIVE_THRESHOLD = 0.65
DEFAULT_PROGRESS_EVERY = 10_000
DEFAULT_TORCH_THREADS = 2
DEFAULT_DEVICE = "cuda:0"
DEFAULT_MIN_CONTENT_LENGTH = 1

TEXT_SENTIMENT_SCHEMA = StructType(
    [
        StructField("content_hash", StringType(), False),
        StructField("content", StringType(), True),
        StructField("sentiment_label", StringType(), False),
        StructField("sentiment_score", DoubleType(), True),
        StructField("sentiment_method", StringType(), False),
    ]
)


class DanmakuText(NamedTuple):
    content_hash: str
    content: str | None


class TextSentimentResult(NamedTuple):
    content_hash: str
    content: str | None
    sentiment_label: str
    sentiment_score: float | None
    sentiment_method: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--silver-namespace", default=DEFAULT_SILVER_NAMESPACE)
    parser.add_argument("--danmaku-table", default=DEFAULT_DANMAKU_TABLE)
    parser.add_argument("--text-sentiment-table", default=DEFAULT_TEXT_SENTIMENT_TABLE)
    parser.add_argument("--danmaku-sentiment-table", default=DEFAULT_DANMAKU_SENTIMENT_TABLE)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--write-chunk-size", type=int, default=DEFAULT_WRITE_CHUNK_SIZE)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--min-content-length", type=int, default=DEFAULT_MIN_CONTENT_LENGTH)
    parser.add_argument(
        "--negative-threshold",
        type=float,
        default=DEFAULT_NEGATIVE_THRESHOLD,
    )
    parser.add_argument(
        "--positive-threshold",
        type=float,
        default=DEFAULT_POSITIVE_THRESHOLD,
    )
    parser.add_argument("--progress-every", type=int, default=DEFAULT_PROGRESS_EVERY)
    parser.add_argument("--torch-threads", type=int, default=DEFAULT_TORCH_THREADS)
    parser.add_argument("--max-unique-texts", type=int, default=None)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than 0")
    if args.write_chunk_size <= 0:
        raise ValueError("--write-chunk-size must be greater than 0")
    if args.max_length <= 0:
        raise ValueError("--max-length must be greater than 0")
    if args.min_content_length <= 0:
        raise ValueError("--min-content-length must be greater than 0")
    if args.progress_every <= 0:
        raise ValueError("--progress-every must be greater than 0")
    if args.torch_threads <= 0:
        raise ValueError("--torch-threads must be greater than 0")
    if args.max_unique_texts is not None and args.max_unique_texts <= 0:
        raise ValueError("--max-unique-texts must be greater than 0")
    if not args.device.startswith("cuda"):
        raise ValueError("--device must select a CUDA device, such as cuda:0")
    if not 0.0 <= args.negative_threshold < args.positive_threshold <= 1.0:
        raise ValueError(
            "sentiment thresholds must satisfy "
            "0 <= negative < positive <= 1"
        )


def quote_identifier(identifier: str) -> str:
    if not identifier.replace("_", "").isalnum():
        raise ValueError(f"unsupported SQL identifier: {identifier!r}")
    return f"`{identifier}`"


def qualified_name(*parts: str) -> str:
    return ".".join(quote_identifier(part) for part in parts)


def build_unique_danmaku_texts(danmaku: DataFrame, args: argparse.Namespace) -> DataFrame:
    normalized = (
        danmaku.select(F.trim(F.col("content").cast("string")).alias("content"))
        .filter(F.col("content").isNotNull())
        .filter(F.length("content") >= F.lit(args.min_content_length))
    )
    unique_texts = (
        normalized.select(
            F.md5(F.col("content")).alias("content_hash"),
            "content",
        )
        .dropDuplicates(["content_hash"])
        .select("content_hash", "content")
    )
    if args.max_unique_texts is not None:
        unique_texts = unique_texts.orderBy("content_hash").limit(args.max_unique_texts)
    return unique_texts


def iter_danmaku_texts(rows: DataFrame) -> Iterator[DanmakuText]:
    for row in rows.orderBy("content_hash").toLocalIterator():
        yield DanmakuText(
            content_hash=row["content_hash"],
            content=row["content"],
        )


def batched(rows: Iterable[DanmakuText], batch_size: int) -> Iterator[list[DanmakuText]]:
    batch: list[DanmakuText] = []
    for row in rows:
        batch.append(row)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def label_from_positive_probability(
    positive_probability: float,
    args: argparse.Namespace,
) -> str:
    if positive_probability >= args.positive_threshold:
        return "positive"
    if positive_probability <= args.negative_threshold:
        return "negative"
    return "neutral"


def model_sentiments(
    rows: Iterable[DanmakuText],
    args: argparse.Namespace,
) -> Iterator[TextSentimentResult]:
    model_path = Path(args.model_path)
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"model config not found: {model_path / 'config.json'}")
    if not (model_path / "pytorch_model.bin").is_file():
        raise FileNotFoundError(
            f"model weights not found: {model_path / 'pytorch_model.bin'}"
        )

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "model inference requires torch and transformers; "
            "install jobs/spark/requirements-day07.txt first"
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available inside spark-client; "
            "check Docker Desktop WSL2 GPU support and Compose GPU reservation"
        )
    device = torch.device(args.device)
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise RuntimeError(
            f"requested CUDA device does not exist: {device}; "
            f"available devices={torch.cuda.device_count()}"
        )

    torch.set_num_threads(args.torch_threads)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        local_files_only=True,
    )
    model.to(device)
    model.eval()

    print(f"torch_version={torch.__version__}", flush=True)
    print(f"torch_cuda_build={torch.version.cuda}", flush=True)
    print(f"cuda_available={str(torch.cuda.is_available()).lower()}", flush=True)
    print(f"cuda_device_count={torch.cuda.device_count()}", flush=True)
    print(f"cuda_device_name={torch.cuda.get_device_name(device)}", flush=True)
    print(f"danmaku_sentiment_device={device}", flush=True)

    id2label = {
        int(index): str(label).lower()
        for index, label in model.config.id2label.items()
    }
    positive_indexes = [
        index for index, label in id2label.items() if "positive" in label
    ]
    if len(positive_indexes) != 1:
        raise ValueError(f"unable to identify positive model label: {id2label}")
    positive_index = positive_indexes[0]
    sentiment_method = "model:IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment:cuda:danmaku"

    processed = 0
    for batch in batched(rows, args.batch_size):
        nonempty_rows = [row for row in batch if row.content]
        probabilities_by_hash: dict[str, float] = {}
        if nonempty_rows:
            encoded = tokenizer(
                [row.content for row in nonempty_rows],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            encoded = {
                name: tensor.to(device)
                for name, tensor in encoded.items()
            }
            with torch.inference_mode():
                logits = model(**encoded).logits
                positive_probabilities = torch.softmax(logits, dim=-1)[
                    :, positive_index
                ].cpu().tolist()
            probabilities_by_hash = {
                row.content_hash: float(probability)
                for row, probability in zip(
                    nonempty_rows,
                    positive_probabilities,
                    strict=True,
                )
            }

        for row in batch:
            positive_probability = probabilities_by_hash.get(row.content_hash)
            if positive_probability is None:
                yield TextSentimentResult(
                    content_hash=row.content_hash,
                    content=row.content,
                    sentiment_label="unknown",
                    sentiment_score=None,
                    sentiment_method=sentiment_method,
                )
            else:
                yield TextSentimentResult(
                    content_hash=row.content_hash,
                    content=row.content,
                    sentiment_label=label_from_positive_probability(
                        positive_probability,
                        args,
                    ),
                    sentiment_score=positive_probability,
                    sentiment_method=sentiment_method,
                )

        processed += len(batch)
        if processed % args.progress_every < len(batch):
            print(f"danmaku_sentiment_inference_processed={processed}", flush=True)


def create_empty_text_sentiment_table(spark, table_name: str) -> None:
    spark.sql(f"DROP TABLE IF EXISTS {table_name}")
    spark.sql(
        f"""
        CREATE TABLE {table_name} (
            content_hash STRING,
            content STRING,
            sentiment_label STRING,
            sentiment_score DOUBLE,
            sentiment_method STRING,
            inference_time TIMESTAMP
        )
        USING iceberg
        """
    )


def append_text_sentiment_chunk(
    spark,
    table_name: str,
    chunk: list[TextSentimentResult],
    view_name: str,
) -> int:
    if not chunk:
        return 0
    rows = spark.createDataFrame(chunk, TEXT_SENTIMENT_SCHEMA).withColumn(
        "inference_time",
        F.current_timestamp(),
    )
    rows.createOrReplaceTempView(view_name)
    spark.sql(
        f"""
        INSERT INTO {table_name}
        SELECT
            content_hash,
            content,
            sentiment_label,
            sentiment_score,
            sentiment_method,
            inference_time
        FROM {quote_identifier(view_name)}
        """
    )
    return len(chunk)


def write_text_sentiments(
    spark,
    table_name: str,
    unique_texts: DataFrame,
    args: argparse.Namespace,
) -> int:
    create_empty_text_sentiment_table(spark, table_name)
    pending: list[TextSentimentResult] = []
    written = 0
    for result in model_sentiments(iter_danmaku_texts(unique_texts), args):
        pending.append(result)
        if len(pending) >= args.write_chunk_size:
            written += append_text_sentiment_chunk(
                spark,
                table_name,
                pending,
                "incoming_bili_danmaku_text_sentiment_chunk",
            )
            print(f"danmaku_text_sentiment_rows_written={written}", flush=True)
            pending = []
    written += append_text_sentiment_chunk(
        spark,
        table_name,
        pending,
        "incoming_bili_danmaku_text_sentiment_chunk",
    )
    print(f"danmaku_text_sentiment_rows_written={written}", flush=True)
    return written


def build_danmaku_sentiment_rows(
    danmaku: DataFrame,
    text_sentiments: DataFrame,
) -> DataFrame:
    danmaku_with_hash = danmaku.select(
        "danmaku_key",
        "bvid",
        "cid",
        "page",
        "send_time",
        F.when(
            F.col("content").isNotNull(),
            F.md5(F.trim(F.col("content").cast("string"))),
        ).alias("content_hash"),
    )
    return (
        danmaku_with_hash.join(
            text_sentiments.select(
                "content_hash",
                "sentiment_label",
                "sentiment_score",
                "sentiment_method",
                "inference_time",
            ),
            on="content_hash",
            how="left",
        )
        .select(
            "danmaku_key",
            "bvid",
            "cid",
            "page",
            "send_time",
            "content_hash",
            F.coalesce(F.col("sentiment_label"), F.lit("unknown")).alias(
                "sentiment_label"
            ),
            "sentiment_score",
            "sentiment_method",
            "inference_time",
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
    validate_args(args)
    spark = build_lakehouse_spark_session(
        "bilibili-danmaku-sentiment",
        catalog=args.catalog,
    )
    spark.sparkContext.setLogLevel("WARN")

    danmaku_table = qualified_name(
        args.catalog,
        args.silver_namespace,
        args.danmaku_table,
    )
    text_sentiment_table = qualified_name(
        args.catalog,
        args.silver_namespace,
        args.text_sentiment_table,
    )
    danmaku_sentiment_table = qualified_name(
        args.catalog,
        args.silver_namespace,
        args.danmaku_sentiment_table,
    )

    danmaku = spark.table(danmaku_table).cache()
    unique_texts = build_unique_danmaku_texts(danmaku, args).cache()
    danmaku_rows = danmaku.count()
    unique_text_rows = unique_texts.count()

    text_sentiment_rows = write_text_sentiments(
        spark,
        text_sentiment_table,
        unique_texts,
        args,
    )
    if text_sentiment_rows != unique_text_rows:
        raise RuntimeError(
            f"text sentiment row count mismatch: unique_texts={unique_text_rows}, "
            f"text_sentiments={text_sentiment_rows}"
        )

    text_sentiments = spark.table(text_sentiment_table).cache()
    danmaku_sentiments = build_danmaku_sentiment_rows(
        danmaku,
        text_sentiments,
    ).cache()
    danmaku_sentiment_rows = danmaku_sentiments.count()
    label_counts = {
        row["sentiment_label"]: row["count"]
        for row in danmaku_sentiments.groupBy("sentiment_label").count().collect()
    }
    if danmaku_sentiment_rows != danmaku_rows:
        raise RuntimeError(
            f"danmaku sentiment row count mismatch: danmaku={danmaku_rows}, "
            f"danmaku_sentiments={danmaku_sentiment_rows}"
        )

    replace_iceberg_table(
        spark,
        danmaku_sentiment_table,
        danmaku_sentiments,
        "incoming_bili_danmaku_sentiment",
    )

    print(f"silver_danmaku_rows={danmaku_rows}")
    print(f"unique_danmaku_text_rows={unique_text_rows}")
    print("danmaku_sentiment_effective_method=model")
    print(
        "danmaku_text_sentiment_table="
        f"{args.catalog}.{args.silver_namespace}.{args.text_sentiment_table}"
    )
    print(
        "danmaku_sentiment_table="
        f"{args.catalog}.{args.silver_namespace}.{args.danmaku_sentiment_table}"
    )
    print(f"danmaku_sentiment_rows={danmaku_sentiment_rows}")
    for label in ("positive", "neutral", "negative", "unknown"):
        print(f"danmaku_sentiment_{label}_rows={label_counts.get(label, 0)}")

    danmaku_sentiments.unpersist()
    text_sentiments.unpersist()
    unique_texts.unpersist()
    danmaku.unpersist()
    spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
