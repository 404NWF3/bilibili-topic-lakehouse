"""Create Spark sessions configured for the local Iceberg lakehouse."""

from __future__ import annotations

from pyspark.sql import SparkSession


DEFAULT_CATALOG = "iceberg"
DEFAULT_METASTORE_URI = "thrift://hive-metastore:9083"
DEFAULT_WAREHOUSE = "s3a://warehouse/iceberg"
DEFAULT_S3_ENDPOINT = "http://minio:9000"
DEFAULT_S3_ACCESS_KEY = "minioadmin"
DEFAULT_S3_SECRET_KEY = "minioadmin"


def build_lakehouse_spark_session(
    app_name: str,
    catalog: str = DEFAULT_CATALOG,
) -> SparkSession:
    """Return a Spark session configured for Iceberg, Hive Metastore, and MinIO."""
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.session.timeZone", "Asia/Shanghai")
        .config(
            "spark.sql.extensions",
            "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions",
        )
        .config(
            f"spark.sql.catalog.{catalog}",
            "org.apache.iceberg.spark.SparkCatalog",
        )
        .config(f"spark.sql.catalog.{catalog}.type", "hive")
        .config(
            f"spark.sql.catalog.{catalog}.uri",
            DEFAULT_METASTORE_URI,
        )
        .config(
            f"spark.sql.catalog.{catalog}.warehouse",
            DEFAULT_WAREHOUSE,
        )
        .config("spark.hadoop.fs.s3a.endpoint", DEFAULT_S3_ENDPOINT)
        .config("spark.hadoop.fs.s3a.access.key", DEFAULT_S3_ACCESS_KEY)
        .config("spark.hadoop.fs.s3a.secret.key", DEFAULT_S3_SECRET_KEY)
        .config("spark.hadoop.fs.s3a.path.style.access", "true")
        .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
        .config(
            "spark.hadoop.fs.s3a.impl",
            "org.apache.hadoop.fs.s3a.S3AFileSystem",
        )
        .config(
            "spark.hadoop.fs.s3a.aws.credentials.provider",
            "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider",
        )
        .getOrCreate()
    )
