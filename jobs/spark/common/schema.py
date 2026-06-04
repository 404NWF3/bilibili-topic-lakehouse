"""Shared JSON schemas and raw-to-Silver field mappings."""

from __future__ import annotations

from pyspark.sql import Column
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, MapType, StringType, StructField, StructType


BRONZE_ENVELOPE_SCHEMA = StructType(
    [
        StructField("source_file", StringType(), True),
        StructField("ingest_time", StringType(), True),
        StructField("row_number", IntegerType(), True),
        StructField("raw", MapType(StringType(), StringType(), True), True),
    ]
)

RAW_FIELD_MAPPING = {
    "bvid": "视频Bv号",
    "video_url": "视频URL",
    "title": "视频名称",
    "description": "视频简介",
    "pub_time": "视频详细发布时间",
    "up_name": "视频up主名称",
    "up_space_url": "视频up主space的url",
    "source_keyword": "搜索词",
    "query_keyword": "B站查询词",
    "required_title_terms": "标题必须包含",
    "is_combo_search": "是否组合检索",
    "search_order": "搜索排序",
    "search_order_param": "搜索排序参数",
    "search_page": "搜索页码",
    "search_index": "搜索页内序号",
    "search_url": "搜索URL",
    "crawl_time": "抓取时间",
    "view_count": "视频播放数",
    "danmaku_count": "视频弹幕数",
    "reply_count": "视频评论数",
    "like_count": "视频点赞数",
    "coin_count": "视频投币数",
    "favorite_count": "视频收藏数",
    "share_count": "视频转发数",
    "detail_status": "详情抓取状态",
    "detail_error": "详情抓取错误",
}


def raw_field(raw_column: str | Column, field_name: str) -> Column:
    """Return a Chinese raw CSV field using its stable English mapping name."""
    return F.element_at(raw_column, F.lit(RAW_FIELD_MAPPING[field_name]))
