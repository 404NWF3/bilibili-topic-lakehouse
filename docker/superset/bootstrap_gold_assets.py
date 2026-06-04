import json
import os

from superset.app import create_app
from superset.extensions import db
from superset.models.core import Database
from superset.models.dashboard import Dashboard
from superset.models.slice import Slice
from superset.connectors.sqla.models import SqlaTable


DATABASE_NAME = os.environ.get("SUPERSET_TRINO_DATABASE_NAME", "Trino")
SQLALCHEMY_URI = os.environ.get(
    "SUPERSET_TRINO_SQLALCHEMY_URI",
    "trino://superset@trino:8080/iceberg",
)
DASHBOARD_TITLE = "Bilibili Gold Lakehouse Dashboard"
DASHBOARD_SLUG = "bilibili-gold-lakehouse"

GOLD_DATASETS = [
    "fact_video_snapshot",
    "fact_topic_video",
    "fact_danmaku_event",
    "dim_video",
    "dim_video_page",
    "dim_up",
    "dim_topic",
    "dim_time",
    "dm_danmaku_video_profile",
    "dm_danmaku_topic_profile",
    "dm_danmaku_time_profile",
    "dm_danmaku_task_quality",
    "dm_up_influence_score",
    "dm_topic_profile",
    "dm_topic_overlap",
    "dm_search_order_effect",
    "dm_danmaku_repetition_profile",
    "ml_video_feature_matrix",
    "ml_hot_video_score",
    "ml_potential_video_score",
    "ml_video_anomaly",
    "ml_video_cluster",
    "ml_cluster_profile",
    "ml_up_cluster",
    "ml_topic_cluster_mix",
    "ml_sentiment_engagement_profile",
]

CHART_SPECS = [
    {
        "slice_name": "Top Hot Videos",
        "dataset": "ml_hot_video_score",
        "description": "按综合热度分展示热门视频。",
        "columns": ["bvid", "title", "up_name", "hot_score", "view_count", "danmaku_event_count"],
        "order_by": "hot_score",
    },
    {
        "slice_name": "Potential Videos",
        "dataset": "ml_potential_video_score",
        "description": "展示互动效率高、播放规模仍有提升空间的潜力视频。",
        "columns": ["bvid", "title", "up_name", "potential_score", "interaction_per_10k_views"],
        "order_by": "potential_score",
    },
    {
        "slice_name": "Video Anomalies",
        "dataset": "ml_video_anomaly",
        "description": "展示在互动、弹幕或情感特征上偏离整体分布的视频。",
        "columns": ["bvid", "title", "up_name", "anomaly_score", "anomaly_reason"],
        "order_by": "anomaly_score",
    },
    {
        "slice_name": "Cluster Result",
        "dataset": "ml_video_cluster",
        "description": "展示每个视频所属的内容互动聚类。",
        "columns": ["bvid", "title", "up_name", "cluster_id", "cluster_name"],
        "order_by": "cluster_id",
    },
    {
        "slice_name": "Cluster Profile",
        "dataset": "ml_cluster_profile",
        "description": "汇总每个视频聚类簇的热度、互动、弹幕和情感特征。",
        "columns": ["cluster_id", "cluster_name", "video_count", "cluster_heat_score", "avg_hot_score"],
        "order_by": "cluster_heat_score",
    },
    {
        "slice_name": "UP Cluster",
        "dataset": "ml_up_cluster",
        "description": "展示 UP 主基于影响力、互动和情感特征的聚类结果。",
        "columns": ["up_name", "cluster_id", "cluster_name", "influence_score", "video_count"],
        "order_by": "influence_score",
    },
    {
        "slice_name": "Topic Cluster Mix",
        "dataset": "ml_topic_cluster_mix",
        "description": "展示每个主题下不同视频聚类类型的构成。",
        "columns": ["source_keyword", "query_keyword", "cluster_name", "video_count", "cluster_video_share"],
        "order_by": "video_count",
    },
    {
        "slice_name": "Sentiment Engagement",
        "dataset": "ml_sentiment_engagement_profile",
        "description": "展示标题简介情感、弹幕情感与互动表现之间的关系。",
        "columns": ["sentiment_label", "danmaku_sentiment_band", "video_count", "engagement_score"],
        "order_by": "engagement_score",
    },
    {
        "slice_name": "UP Influence",
        "dataset": "dm_up_influence_score",
        "description": "从播放、互动、弹幕和情感综合衡量 UP 主影响力。",
        "columns": ["up_name", "video_count", "total_view_count", "avg_sentiment_score", "influence_score"],
        "order_by": "influence_score",
    },
    {
        "slice_name": "Topic Profile",
        "dataset": "dm_topic_profile",
        "description": "按主题观察视频规模、互动水平和情感表现。",
        "columns": ["source_keyword", "video_count", "avg_view_count", "avg_sentiment_score", "topic_heat_score"],
        "order_by": "topic_heat_score",
    },
    {
        "slice_name": "Danmaku Topic Profile",
        "dataset": "dm_danmaku_topic_profile",
        "description": "按主题观察弹幕量、弹幕情感和弹幕覆盖情况。",
        "columns": ["topic_key", "topic_video_count", "total_danmaku_count", "avg_sentiment_score"],
        "order_by": "total_danmaku_count",
    },
    {
        "slice_name": "Danmaku Repetition",
        "dataset": "dm_danmaku_repetition_profile",
        "description": "识别重复度较高的弹幕文本与潜在刷屏现象。",
        "columns": ["content", "repeat_count", "video_count", "avg_sentiment_score"],
        "order_by": "repeat_count",
    },
]


def get_or_create_database():
    database = db.session.query(Database).filter_by(database_name=DATABASE_NAME).one_or_none()
    if database is None:
        database = Database(database_name=DATABASE_NAME, expose_in_sqllab=True)
        db.session.add(database)

    database.sqlalchemy_uri = SQLALCHEMY_URI
    database.allow_run_async = False
    database.expose_in_sqllab = True
    db.session.commit()
    return database


def get_or_create_dataset(database, table_name):
    dataset = (
        db.session.query(SqlaTable)
        .filter_by(database_id=database.id, schema="gold", table_name=table_name)
        .one_or_none()
    )
    if dataset is None:
        dataset = SqlaTable(
            database=database,
            database_id=database.id,
            schema="gold",
            table_name=table_name,
        )
        db.session.add(dataset)
        db.session.commit()

    try:
        dataset.fetch_metadata()
    except Exception as exc:
        print(f"dataset_metadata_warning={table_name}:{exc}")

    db.session.add(dataset)
    db.session.commit()
    return dataset


def table_chart_params(spec):
    return {
        "query_mode": "raw",
        "all_columns": spec["columns"],
        "row_limit": 20,
        "order_by_cols": json.dumps([[spec["order_by"], False]]),
        "server_page_length": 20,
    }


def get_or_create_chart(datasets, spec):
    dataset = datasets[spec["dataset"]]
    chart = db.session.query(Slice).filter_by(slice_name=spec["slice_name"]).one_or_none()
    if chart is None:
        chart = Slice(slice_name=spec["slice_name"], viz_type="table")
        db.session.add(chart)

    chart.datasource_id = dataset.id
    chart.datasource_type = "table"
    chart.viz_type = "table"
    chart.params = json.dumps(table_chart_params(spec), ensure_ascii=False)
    chart.description = spec["description"]
    db.session.commit()
    return chart


def get_or_create_dashboard(charts):
    dashboard = db.session.query(Dashboard).filter_by(slug=DASHBOARD_SLUG).one_or_none()
    if dashboard is None:
        dashboard = Dashboard(dashboard_title=DASHBOARD_TITLE, slug=DASHBOARD_SLUG)
        db.session.add(dashboard)

    dashboard.dashboard_title = DASHBOARD_TITLE
    dashboard.slices = charts
    db.session.commit()
    return dashboard


def main():
    app = create_app()
    with app.app_context():
        database = get_or_create_database()
        datasets = {table: get_or_create_dataset(database, table) for table in GOLD_DATASETS}
        charts = [get_or_create_chart(datasets, spec) for spec in CHART_SPECS]
        dashboard = get_or_create_dashboard(charts)
        print(f"superset_database={DATABASE_NAME}")
        print(f"superset_gold_dataset_count={len(datasets)}")
        print(f"superset_chart_count={len(charts)}")
        print(f"superset_dashboard={dashboard.dashboard_title}")


if __name__ == "__main__":
    main()
