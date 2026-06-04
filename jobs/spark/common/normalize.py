"""Reusable Spark expressions for Silver-layer normalization."""

from __future__ import annotations

from pyspark.sql import Column
from pyspark.sql import functions as F


MISSING_TEXT_VALUES = ("", "--", "-", "\u672a\u77e5")


def clean_text(column: str | Column) -> Column:
    """Trim text and convert known missing-value markers to SQL null."""
    source = F.col(column) if isinstance(column, str) else column
    normalized = F.trim(source.cast("string"))
    return F.when(
        normalized.isNull() | normalized.isin(*MISSING_TEXT_VALUES),
        F.lit(None).cast("string"),
    ).otherwise(normalized)


def parse_boolean(column: str | Column) -> Column:
    """Parse common textual boolean values without guessing unknown inputs."""
    normalized = F.lower(clean_text(column))
    return (
        F.when(normalized.isin("true", "1", "yes", "y"), F.lit(True))
        .when(normalized.isin("false", "0", "no", "n"), F.lit(False))
        .otherwise(F.lit(None).cast("boolean"))
    )


def parse_integer(column: str | Column) -> Column:
    """Parse an integer after applying Silver missing-value normalization."""
    normalized = clean_text(column)
    numeric_text = F.regexp_extract(normalized, r"^-?[0-9]+$", 0)
    return (
        F.when(numeric_text != "", numeric_text)
        .otherwise(F.lit(None).cast("string"))
        .cast("int")
    )


def parse_metric_count(column: str | Column) -> Column:
    """Parse webpage metric text such as 1,234, 1.2 wan, or 3 yi as bigint."""
    normalized = F.regexp_replace(clean_text(column), ",", "")
    valid_number = normalized.rlike(r"^[0-9]+(?:\.[0-9]+)?(?:\u4e07|\u4ebf)?$")
    numeric_text = F.regexp_replace(normalized, r"(?:\u4e07|\u4ebf)$", "")
    numeric_part = (
        F.when(valid_number, numeric_text)
        .otherwise(F.lit(None).cast("string"))
        .cast("decimal(38, 4)")
    )
    multiplier = (
        F.when(normalized.endswith("\u4e07"), F.lit(10_000))
        .when(normalized.endswith("\u4ebf"), F.lit(100_000_000))
        .otherwise(F.lit(1))
    )
    return (
        F.when(valid_number, F.round(numeric_part * multiplier).cast("bigint"))
        .otherwise(F.lit(None).cast("bigint"))
    )


def parse_timestamp(column: str | Column) -> Column:
    """Parse either local timestamps or ISO-8601 timestamps with offsets."""
    return F.try_to_timestamp(clean_text(column))
