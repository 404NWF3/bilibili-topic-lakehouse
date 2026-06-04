from __future__ import annotations

import json
import textwrap
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "bilibili_data_science_final_project.ipynb"


def lines(text: str) -> list[str]:
    text = textwrap.dedent(text).strip("\n")
    return [line + "\n" for line in text.splitlines()]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": lines(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines(text),
    }


cells: list[dict] = [
    md(
        """
        # Bilibili AI 主题视频湖仓分析项目

        **课程定位：数据科学与数据分析基础期末项目**

        本 Notebook 将本仓库中的 Bilibili 主题视频采集、数据预处理、湖仓存储、分析可视化和机器学习建模流程整理成一个可阅读、可验收、可局部运行的项目版 Notebook。

        > 说明：原项目是 Docker + Spark + Iceberg + Trino + Superset 的湖仓项目，完整复现需要启动整套服务。为了适配“数据科学与数据分析基础”课程的期末提交，本 Notebook 不要求重新爬取和重跑全部湖仓任务，而是把核心代码、关键命令、轻量示例分析和最终结果说明串联起来。
        """
    ),
    md(
        """
        ## 0. 作业要求与本项目对应关系

        | 作业要求 | 本项目对应内容 | 主要文件或产物 |
        | --- | --- | --- |
        | 数据爬取：自选网站并爬取不少于 5000 条数据 | 以 Bilibili 为数据源，围绕 AI/大模型等主题爬取搜索结果、视频详情与弹幕 | `bilibili-scrapper/`、`bilibili-scrapper/bilibili_output/ai-topic/*.csv` |
        | 数据预处理：去重、缺失填补等 | 对视频、搜索命中、弹幕进行字段规范化、类型转换、重复删除、空值处理和指标派生 | `jobs/spark/02_silver_video.py`，本 Notebook 的 Pandas 示例 |
        | 数据存储：数据库存储与 SQL 文件 | 实际项目采用 Iceberg 表格式存储在 MinIO，Hive Metastore 管理元数据，Trino 查询；Notebook 中附带 SQLite/SQL 演示 | `jobs/spark/01_bronze_from_scraper_csv.py`、`04_gold_tables.py`、`outputs/data_science_course/*.sql` |
        | 数据分析：整理分析结果 | 建立 Gold 维表、事实表、数据集市与 ML 表，分析主题热度、UP 主影响力、弹幕情感、内容潜力等 | `gold.*` 表、`jobs/spark/05_ml_mining.py` |
        | 结果可视化 | 实际展示使用 Superset Dashboard；Notebook 也提供 Python 可视化等价示例 | `docs/SUPERSET_GOLD_DASHBOARD.md`、`实验截图/` |
        | 期末报告 | 将上述流程整理成完整实验报告与本 Notebook | `report/main.tex`、本 Notebook |
        """
    ),
    code(
        """
        from pathlib import Path
        import json
        import os
        import sys

        def find_project_root(start: Path) -> Path:
            start = start.resolve()
            for candidate in [start, *start.parents]:
                if (candidate / "bilibili-scrapper").exists() and (candidate / "jobs" / "spark").exists():
                    return candidate
            return start

        PROJECT_ROOT = find_project_root(Path.cwd())
        SCRAPER_ROOT = PROJECT_ROOT / "bilibili-scrapper"
        OUTPUT_ROOT = SCRAPER_ROOT / "bilibili_output" / "ai-topic"
        COURSE_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "data_science_course"
        COURSE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        VIDEOS_CSV = OUTPUT_ROOT / "videos.csv"
        SEARCH_HITS_CSV = OUTPUT_ROOT / "search_hits.csv"
        DANMAKU_CSV = OUTPUT_ROOT / "danmaku.csv"
        DANMAKU_TASKS_CSV = OUTPUT_ROOT / "danmaku_tasks.csv"
        MANIFEST_JSON = OUTPUT_ROOT / "manifest.json"

        # 重型流程默认关闭，避免误触发完整爬虫、Spark 作业或 Trino 查询。
        RUN_CRAWLER_SMOKE = False
        RUN_LOCAL_STORAGE_DEMO = True
        RUN_LOCAL_ML_DEMO = True
        RUN_TRINO_QUERY = False

        print("项目根目录:", PROJECT_ROOT)
        print("爬虫输出目录:", OUTPUT_ROOT)
        print("课程演示输出目录:", COURSE_OUTPUT_DIR)
        """
    ),
    code(
        """
        # 检查本项目已经产出的原始数据规模。
        files = [VIDEOS_CSV, SEARCH_HITS_CSV, DANMAKU_CSV, DANMAKU_TASKS_CSV, MANIFEST_JSON]
        for path in files:
            if path.exists():
                print(f"{path.name:20s} {path.stat().st_size / 1024 / 1024:10.2f} MB")
            else:
                print(f"缺失: {path}")

        if MANIFEST_JSON.exists():
            manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
            print("\\n爬虫 manifest:")
            for key, value in manifest.items():
                print(f"  {key}: {value}")
        """
    ),
    md(
        """
        ## 1. 数据爬取：Bilibili 主题视频、详情与弹幕

        本项目的数据爬取目标是：围绕 AI、大模型、Agent、DeepSeek、Qwen、Claude、Cursor 等关键词，在 Bilibili 搜索页中采集视频列表，并进一步补全视频详情和弹幕数据。

        爬虫分三层：

        1. **Search 搜索层**：按关键词、搜索排序、页码抓取视频搜索命中记录。
        2. **Detail 详情层**：根据 `bvid` 请求 Bilibili 详情接口，补全 `aid`、`cid`、发布时间、简介、播放量、点赞数、投币数、收藏数等字段。
        3. **Danmaku 弹幕层**：根据视频分 P 的 `cid` 下载弹幕 XML，解析成弹幕事件表。

        爬虫入口文件：`bilibili-scrapper/run.py`。核心流程由 `bilibili_scraper.pipeline.CrawlPipeline` 调度。
        """
    ),
    code(
        """
        crawler_commands = r'''
        # 1. 快速抽样测试：只抓少量视频，验证登录状态、网络和字段结构
        python bilibili-scrapper\\run.py run --config bilibili-scrapper\\bilibili-crawler.ai-topic.json --max-videos 5

        # 2. 分阶段运行：搜索 -> 详情 -> 弹幕
        python bilibili-scrapper\\run.py run --config bilibili-scrapper\\bilibili-crawler.ai-topic.json --stage search
        python bilibili-scrapper\\run.py run --config bilibili-scrapper\\bilibili-crawler.ai-topic.json --stage detail
        python bilibili-scrapper\\run.py run --config bilibili-scrapper\\bilibili-crawler.ai-topic.json --stage danmaku
        '''
        print(crawler_commands)

        if RUN_CRAWLER_SMOKE:
            import subprocess
            subprocess.run([
                sys.executable,
                str(SCRAPER_ROOT / "run.py"),
                "run",
                "--config",
                str(SCRAPER_ROOT / "bilibili-crawler.ai-topic.json"),
                "--max-videos",
                "5",
            ], check=True)
        """
    ),
    md(
        """
        ### 1.1 爬虫核心代码摘录

        下方单元直接读取本项目真实源码，展示爬虫和 CSV 入湖的核心逻辑，而不是重新写一个玩具爬虫。

        - `CrawlPipeline.run(stage)`：按阶段调度搜索、详情补全、弹幕抓取。
        - `detail_from_view_data`：从 Bilibili 详情接口 JSON 中抽取视频实体字段。
        - `DanmakuCrawler.crawl`：支持限速、断点续跑、批量写入和异常隔离。
        - `RAW_TABLES`：定义 Bronze 层如何映射新爬虫 CSV。
        """
    ),
    code(
        """
        def show_source_excerpt(path: Path, start: int, end: int) -> None:
            print(f"\\n===== {path.relative_to(PROJECT_ROOT)}:{start}-{end} =====")
            if not path.exists():
                print("文件不存在")
                return
            lines = path.read_text(encoding="utf-8").splitlines()
            for lineno in range(start, min(end, len(lines)) + 1):
                print(f"{lineno:4d}: {lines[lineno - 1]}")

        show_source_excerpt(SCRAPER_ROOT / "bilibili_scraper" / "pipeline.py", 31, 92)
        show_source_excerpt(SCRAPER_ROOT / "bilibili_scraper" / "detail.py", 45, 118)
        show_source_excerpt(SCRAPER_ROOT / "bilibili_scraper" / "danmaku.py", 130, 189)
        show_source_excerpt(PROJECT_ROOT / "jobs" / "spark" / "01_bronze_from_scraper_csv.py", 22, 82)
        """
    ),
    md(
        """
        ## 2. 原始数据读取与轻量预览

        实际项目中，爬虫输出会进入 Spark Bronze 表。本节先用 Pandas 做课程级别的轻量预览，方便展示“原始数据是什么样的”。

        由于弹幕 CSV 很大，Notebook 默认只读取弹幕样本；完整弹幕数据仍以湖仓表为准。
        """
    ),
    code(
        """
        import pandas as pd
        import numpy as np
        import hashlib

        MAX_DANMAKU_SAMPLE = 200_000

        videos_raw = pd.read_csv(VIDEOS_CSV, encoding="utf-8") if VIDEOS_CSV.exists() else pd.DataFrame()
        search_raw = pd.read_csv(SEARCH_HITS_CSV, encoding="utf-8") if SEARCH_HITS_CSV.exists() else pd.DataFrame()
        danmu_sample = (
            pd.read_csv(DANMAKU_CSV, encoding="utf-8", nrows=MAX_DANMAKU_SAMPLE)
            if DANMAKU_CSV.exists()
            else pd.DataFrame()
        )

        print("videos_raw:", videos_raw.shape)
        print("search_raw:", search_raw.shape)
        print("danmu_sample:", danmu_sample.shape)

        videos_raw.head(3)
        """
    ),
    code(
        """
        print("视频字段:")
        print(videos_raw.columns.tolist())
        print("\\n搜索命中字段:")
        print(search_raw.columns.tolist())
        print("\\n弹幕字段:")
        print(danmu_sample.columns.tolist())
        """
    ),
    md(
        """
        ## 3. 数据预处理：去重、缺失填补、类型转换和指标派生

        本项目采用 **Bronze -> Silver -> Gold** 的分层思路：

        - **Bronze**：保留 CSV 原始字段，尽量不改变数据，只附加 `_source_file`、`_loaded_at`、`_source_row_id` 等装载字段。
        - **Silver**：进行字段清洗、类型转换、重复删除、空值填补和基础指标计算。
        - **Gold**：面向分析建模，形成维表、事实表、数据集市和机器学习结果表。

        预处理核心方法：

        1. 视频表按 `bvid` 去重，优先保留详情成功、更新时间较新的记录。
        2. 搜索命中表按 `bvid + keyword + order + page + rank` 保留唯一记录。
        3. 弹幕表对 `content` 去空白、删除空弹幕，构造 `content_hash`，便于后续按唯一文本做情感分析。
        4. 将播放、点赞、投币、收藏、分享、弹幕、评论等字段转换为数值类型。
        5. 派生互动总量、每万播放互动率、点赞率、投币率、收藏率、评论率等分析指标。
        """
    ),
    code(
        """
        def to_number(series: pd.Series) -> pd.Series:
            return pd.to_numeric(series, errors="coerce")

        videos_clean = videos_raw.copy()
        if not videos_clean.empty:
            videos_clean["bvid"] = videos_clean["bvid"].astype(str).str.strip()
            videos_clean = videos_clean[videos_clean["bvid"].str.startswith("BV", na=False)]

            for col in ["title", "description", "up_name", "up_space_url", "video_url", "detail_status"]:
                if col in videos_clean.columns:
                    videos_clean[col] = videos_clean[col].fillna("").astype(str).str.strip()

            metric_cols = [
                "view_count", "danmaku_count", "reply_count", "like_count",
                "coin_count", "favorite_count", "share_count", "page_count"
            ]
            for col in metric_cols:
                if col in videos_clean.columns:
                    videos_clean[col] = to_number(videos_clean[col]).fillna(0).astype("int64")

            if "published_at" in videos_clean.columns:
                videos_clean["published_at"] = pd.to_datetime(videos_clean["published_at"], errors="coerce")
            if "detailed_at" in videos_clean.columns:
                videos_clean["detailed_at"] = pd.to_datetime(videos_clean["detailed_at"], errors="coerce")

            sort_cols = []
            if "detail_status" in videos_clean.columns:
                videos_clean["_detail_priority"] = (videos_clean["detail_status"] != "success").astype(int)
                sort_cols.append("_detail_priority")
            if "detailed_at" in videos_clean.columns:
                sort_cols.append("detailed_at")
            if sort_cols:
                videos_clean = videos_clean.sort_values(sort_cols, ascending=[True] + [False] * (len(sort_cols) - 1))
            videos_clean = videos_clean.drop_duplicates(subset=["bvid"], keep="first")

            for col in ["reply_count", "like_count", "coin_count", "favorite_count", "share_count"]:
                if col not in videos_clean.columns:
                    videos_clean[col] = 0
            videos_clean["total_interaction_count"] = videos_clean[
                ["reply_count", "like_count", "coin_count", "favorite_count", "share_count"]
            ].sum(axis=1)
            videos_clean["interaction_per_10k_views"] = np.where(
                videos_clean["view_count"] > 0,
                videos_clean["total_interaction_count"] / videos_clean["view_count"] * 10_000,
                0,
            )
            for name, source in [
                ("like_rate", "like_count"),
                ("coin_rate", "coin_count"),
                ("favorite_rate", "favorite_count"),
                ("reply_rate", "reply_count"),
            ]:
                videos_clean[name] = np.where(videos_clean["view_count"] > 0, videos_clean[source] / videos_clean["view_count"], 0)

        print("清洗后视频行数:", len(videos_clean))
        videos_clean[["bvid", "title", "up_name", "view_count", "total_interaction_count", "interaction_per_10k_views"]].head(10)
        """
    ),
    code(
        """
        search_clean = search_raw.copy()
        if not search_clean.empty:
            for col in ["title", "bvid", "raw_keyword", "query_keyword", "order", "order_label"]:
                if col in search_clean.columns:
                    search_clean[col] = search_clean[col].fillna("").astype(str).str.strip()
            for col in ["page", "rank"]:
                if col in search_clean.columns:
                    search_clean[col] = to_number(search_clean[col]).astype("Int64")
            if "is_combo" in search_clean.columns:
                search_clean["is_combo"] = search_clean["is_combo"].astype(str).str.lower().isin(["true", "1", "yes"])
            dedup_cols = [col for col in ["bvid", "raw_keyword", "query_keyword", "order", "page", "rank"] if col in search_clean.columns]
            search_clean = search_clean.drop_duplicates(subset=dedup_cols, keep="first")

        print("清洗后搜索命中行数:", len(search_clean))
        search_clean.head(5)
        """
    ),
    code(
        """
        danmu_clean = danmu_sample.copy()
        if not danmu_clean.empty:
            danmu_clean["content"] = danmu_clean["content"].fillna("").astype(str).str.strip()
            danmu_clean = danmu_clean[danmu_clean["content"] != ""]
            for col in ["progress_sec", "mode", "font_size", "color", "pool", "weight", "page"]:
                if col in danmu_clean.columns:
                    danmu_clean[col] = to_number(danmu_clean[col])
            if "send_time" in danmu_clean.columns:
                danmu_clean["send_time"] = pd.to_datetime(danmu_clean["send_time"], errors="coerce")
            danmu_clean["content_len"] = danmu_clean["content"].str.len()
            danmu_clean["content_hash"] = danmu_clean["content"].map(lambda x: hashlib.md5(x.encode("utf-8")).hexdigest())

        print("弹幕样本清洗后行数:", len(danmu_clean))
        danmu_clean.head(5)
        """
    ),
    md(
        """
        ## 4. 数据存储：从 CSV 到 Lakehouse 表

        实际项目不是把数据只存在本地 CSV 中，而是搭建了一套本地湖仓：

        ```text
        Bilibili Scraper CSV
                ↓
        Spark Bronze raw tables
                ↓
        Spark Silver normalized tables
                ↓
        Spark Gold dim/fact/dm/ml tables
                ↓
        Iceberg + MinIO + Hive Metastore
                ↓
        Trino SQL 查询
                ↓
        Superset Dashboard 展示
        ```

        关键技术选择：

        - **MinIO**：模拟对象存储，存放 Iceberg 数据文件。
        - **Hive Metastore**：管理 Iceberg 表元数据。
        - **Spark**：执行 CSV 入湖、ETL、情感分析、Gold 建模和机器学习。
        - **Trino**：提供交互式 SQL 查询入口。
        - **Superset**：连接 Trino，创建可视化图表和 Dashboard。
        """
    ),
    code(
        """
        lakehouse_commands = r'''
        # 启动湖仓基础设施
        docker compose up -d minio hive-metastore trino spark-master spark-worker spark-client

        # Bronze：新爬虫 CSV 入 Iceberg raw 表
        docker compose exec spark-client bash -lc '
        /opt/spark/bin/spark-submit \\
          --master spark://spark-master:7077 \\
          --packages "$SPARK_ICEBERG_PACKAGES" \\
          --conf spark.jars.ivy=/tmp/.ivy2 \\
          jobs/spark/01_bronze_from_scraper_csv.py \\
          --input-dir /workspace/bilibili-scrapper/bilibili_output/ai-topic
        '

        # Silver：字段解析、数值清洗、弹幕规范化
        docker compose exec spark-client bash -lc '
        /opt/spark/bin/spark-submit \\
          --master spark://spark-master:7077 \\
          --packages "$SPARK_ICEBERG_PACKAGES" \\
          --conf spark.jars.ivy=/tmp/.ivy2 \\
          jobs/spark/02_silver_video.py
        '

        # 情感分析：标题/简介与弹幕文本
        docker compose exec spark-client bash -lc '
        export PYTHONPATH=/opt/day07-python${PYTHONPATH:+:$PYTHONPATH}
        /opt/spark/bin/spark-submit --master spark://spark-master:7077 --packages "$SPARK_ICEBERG_PACKAGES" --conf spark.jars.ivy=/tmp/.ivy2 jobs/spark/03_sentiment_baseline.py --device cuda:0
        /opt/spark/bin/spark-submit --master spark://spark-master:7077 --packages "$SPARK_ICEBERG_PACKAGES" --conf spark.jars.ivy=/tmp/.ivy2 jobs/spark/03_danmaku_sentiment.py --device cuda:0
        '

        # Gold + ML
        docker compose exec spark-client bash -lc '
        /opt/spark/bin/spark-submit --master spark://spark-master:7077 --packages "$SPARK_ICEBERG_PACKAGES" --conf spark.jars.ivy=/tmp/.ivy2 jobs/spark/04_gold_tables.py
        /opt/spark/bin/spark-submit --master spark://spark-master:7077 --packages "$SPARK_ICEBERG_PACKAGES" --conf spark.jars.ivy=/tmp/.ivy2 jobs/spark/05_ml_mining.py --cluster-k 4 --up-cluster-k 4
        '
        '''
        print(lakehouse_commands)
        """
    ),
    md(
        """
        ### 4.1 课程要求中的“数据库存储代码与 SQL 文件”

        完整项目使用 Iceberg/Trino。为了让 Notebook 在没有 Docker 的情况下也能展示“数据库存储”的课程要求，下方额外提供一个轻量 SQLite 演示：将清洗后的视频、搜索命中、弹幕样本写入本地数据库，并生成 SQL 文件。

        这不是替代湖仓，而是给课程提交中“数据库存储代码、对应 SQL 文件”提供一个易检查版本。
        """
    ),
    code(
        """
        import sqlite3

        sqlite_path = COURSE_OUTPUT_DIR / "bilibili_course_demo.sqlite"
        sql_path = COURSE_OUTPUT_DIR / "bilibili_course_schema.sql"

        schema_sql = '''
        DROP TABLE IF EXISTS bili_video_preprocessed;
        DROP TABLE IF EXISTS bili_search_hit_preprocessed;
        DROP TABLE IF EXISTS bili_danmaku_sample_preprocessed;

        CREATE TABLE bili_video_preprocessed (
            bvid TEXT PRIMARY KEY,
            title TEXT,
            up_name TEXT,
            video_url TEXT,
            view_count INTEGER,
            danmaku_count INTEGER,
            reply_count INTEGER,
            like_count INTEGER,
            coin_count INTEGER,
            favorite_count INTEGER,
            share_count INTEGER,
            total_interaction_count INTEGER,
            interaction_per_10k_views REAL
        );

        CREATE TABLE bili_search_hit_preprocessed (
            bvid TEXT,
            raw_keyword TEXT,
            query_keyword TEXT,
            order_label TEXT,
            page INTEGER,
            rank INTEGER
        );

        CREATE TABLE bili_danmaku_sample_preprocessed (
            bvid TEXT,
            cid INTEGER,
            page INTEGER,
            progress_sec REAL,
            send_time TEXT,
            mid_hash TEXT,
            content TEXT,
            content_len INTEGER,
            content_hash TEXT
        );
        '''.strip()

        sql_path.write_text(schema_sql, encoding="utf-8")

        if RUN_LOCAL_STORAGE_DEMO:
            with sqlite3.connect(sqlite_path) as conn:
                video_cols = [
                    "bvid", "title", "up_name", "video_url", "view_count", "danmaku_count",
                    "reply_count", "like_count", "coin_count", "favorite_count", "share_count",
                    "total_interaction_count", "interaction_per_10k_views"
                ]
                videos_clean[[c for c in video_cols if c in videos_clean.columns]].head(10_000).to_sql(
                    "bili_video_preprocessed", conn, if_exists="replace", index=False
                )

                search_cols = ["bvid", "raw_keyword", "query_keyword", "order_label", "page", "rank"]
                search_clean[[c for c in search_cols if c in search_clean.columns]].head(50_000).to_sql(
                    "bili_search_hit_preprocessed", conn, if_exists="replace", index=False
                )

                danmu_cols = ["bvid", "cid", "page", "progress_sec", "send_time", "mid_hash", "content", "content_len", "content_hash"]
                danmu_clean[[c for c in danmu_cols if c in danmu_clean.columns]].head(50_000).to_sql(
                    "bili_danmaku_sample_preprocessed", conn, if_exists="replace", index=False
                )

            print("SQLite 数据库:", sqlite_path)
            print("SQL 文件:", sql_path)
        else:
            print("已跳过 SQLite 写入；SQL 文件仍已生成:", sql_path)
        """
    ),
    code(
        """
        if sqlite_path.exists():
            with sqlite3.connect(sqlite_path) as conn:
                display(pd.read_sql_query("SELECT COUNT(*) AS video_rows FROM bili_video_preprocessed", conn))
                display(pd.read_sql_query('''
                    SELECT bvid, title, up_name, view_count, interaction_per_10k_views
                    FROM bili_video_preprocessed
                    ORDER BY interaction_per_10k_views DESC
                    LIMIT 10
                ''', conn))
        """
    ),
    md(
        """
        ## 5. 数据仓库建模：Gold 层模型

        Gold 层采用“**星型模型 + 弹幕数据集市 + ML 分析表**”的组合。

        ### 维表

        - `dim_video`：视频维度，包含 `video_key/bvid/title/pub_time/page_count/detail_status` 等。
        - `dim_video_page`：分 P 维度，支持弹幕按视频分 P 关联。
        - `dim_up`：UP 主维度。
        - `dim_topic`：搜索主题维度。
        - `dim_time`：时间维度。

        ### 事实表

        - `fact_video_snapshot`：视频播放、互动、情感快照事实表。
        - `fact_topic_video`：主题搜索命中事实表。
        - `fact_danmaku_event`：弹幕事件事实表。

        ### 数据集市表

        - `dm_danmaku_video_profile`：视频粒度弹幕画像。
        - `dm_danmaku_topic_profile`：主题粒度弹幕画像。
        - `dm_danmaku_time_profile`：时间粒度弹幕画像。
        - `dm_danmaku_task_quality`：弹幕采集质量概览。

        这些表既满足 OLAP 多维分析，也给后续机器学习提供特征输入。
        """
    ),
    code(
        """
        trino_sql = r'''
        -- 查看 Gold 表
        SELECT table_schema, table_name
        FROM iceberg.information_schema.tables
        WHERE table_schema = 'gold'
        ORDER BY table_name;

        -- 热门视频示例
        SELECT bvid, title, up_name, hot_score, view_count
        FROM iceberg.gold.ml_hot_video_score
        ORDER BY hot_score DESC
        LIMIT 20;

        -- 弹幕情感画像示例
        SELECT video_key, danmaku_event_count, avg_sentiment_score, negative_danmaku_rate
        FROM iceberg.gold.dm_danmaku_video_profile
        ORDER BY danmaku_event_count DESC
        LIMIT 20;
        '''
        print(trino_sql)

        if RUN_TRINO_QUERY:
            import trino
            conn = trino.dbapi.connect(host="localhost", port=8080, user="superset", catalog="iceberg", schema="gold")
            result = pd.read_sql_query("SELECT COUNT(*) AS gold_tables FROM information_schema.tables WHERE table_schema='gold'", conn)
            display(result)
        """
    ),
    md(
        """
        ## 6. 数据分析与 Python 可视化示例

        实际项目中的可视化主要在 Superset 中完成。本节提供 Python 等价分析代码，用于说明如果只用 Notebook，也可以完成部分基础图表。

        分析主题包括：

        1. 播放量最高的视频。
        2. 每万播放互动率最高的视频。
        3. UP 主总播放量排行。
        4. 搜索主题覆盖情况。
        5. 弹幕长度与弹幕发送时间分布。
        """
    ),
    code(
        """
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        if not videos_clean.empty:
            top_view = videos_clean.sort_values("view_count", ascending=False).head(15)
            plt.figure(figsize=(10, 5))
            plt.barh(top_view["title"].str.slice(0, 24), top_view["view_count"])
            plt.gca().invert_yaxis()
            plt.title("播放量 Top 15 视频")
            plt.xlabel("播放量")
            plt.tight_layout()
            plt.show()
        """
    ),
    code(
        """
        if not videos_clean.empty:
            plot_rows = videos_clean[(videos_clean["view_count"] > 0) & (videos_clean["interaction_per_10k_views"] > 0)].copy()
            plot_rows = plot_rows.sort_values("view_count", ascending=False).head(3000)
            plt.figure(figsize=(8, 5))
            plt.scatter(plot_rows["view_count"], plot_rows["interaction_per_10k_views"], alpha=0.35, s=15)
            plt.xscale("log")
            plt.yscale("log")
            plt.title("播放量与每万播放互动率关系")
            plt.xlabel("播放量，对数坐标")
            plt.ylabel("每万播放互动率，对数坐标")
            plt.tight_layout()
            plt.show()
        """
    ),
    code(
        """
        if not videos_clean.empty and "up_name" in videos_clean.columns:
            up_rank = (
                videos_clean.groupby("up_name", as_index=False)
                .agg(video_count=("bvid", "count"), total_view_count=("view_count", "sum"), avg_interaction=("interaction_per_10k_views", "mean"))
                .sort_values("total_view_count", ascending=False)
                .head(15)
            )
            display(up_rank)

            plt.figure(figsize=(10, 5))
            plt.barh(up_rank["up_name"].str.slice(0, 16), up_rank["total_view_count"])
            plt.gca().invert_yaxis()
            plt.title("UP 主总播放量 Top 15")
            plt.xlabel("总播放量")
            plt.tight_layout()
            plt.show()
        """
    ),
    code(
        """
        if not search_clean.empty:
            topic_col = "raw_keyword" if "raw_keyword" in search_clean.columns else "query_keyword"
            topic_count = search_clean.groupby(topic_col, as_index=False).agg(hit_count=("bvid", "count"))
            topic_count = topic_count.sort_values("hit_count", ascending=False).head(20)
            display(topic_count)

            plt.figure(figsize=(10, 5))
            plt.barh(topic_count[topic_col].astype(str), topic_count["hit_count"])
            plt.gca().invert_yaxis()
            plt.title("搜索主题命中数量 Top 20")
            plt.xlabel("搜索命中数")
            plt.tight_layout()
            plt.show()
        """
    ),
    md(
        """
        ## 7. Superset 可视化展示

        本项目最终展示层使用 Superset，连接 Trino 后基于 Gold 表创建 Dataset 和 Dashboard。

        Superset 主要承担两类工作：

        1. **业务分析展示**：总览指标、热门视频、主题热度、UP 主影响力、弹幕画像、情感画像。
        2. **数据挖掘结果展示**：热门评分、潜力评分、视频聚类、异常视频、主题聚类构成等。

        下面直接引用实验截图，说明本项目已经完成可视化验收。
        """
    ),
    md(
        """
        ### 7.1 Superset Dashboard 截图

        ![Superset 总览指标](../实验截图/18-dashboard-总览指标.jpg)

        ![Superset 内容表现](../实验截图/20-dashboard-内容表现.jpg)

        ![Superset 主题分析](../实验截图/22-dashboard-主题分析.jpg)

        ![Superset 弹幕分析](../实验截图/24-dashboard-弹幕分析jpg.jpg)

        ![Superset 情感分析](../实验截图/25-dashboard-情感分析.jpg)

        ![Superset 数据挖掘](../实验截图/26-dashboard-数据挖掘.jpg)
        """
    ),
    md(
        """
        ## 8. 机器学习与数据挖掘方案

        项目的数据挖掘不是单一模型，而是一组可解释分析表。核心输入是 `gold.ml_video_feature_matrix`，它把视频指标、搜索主题特征、弹幕画像和情感特征合并为机器学习特征矩阵。

        ### 8.1 特征工程

        | 特征组 | 代表字段 | 处理方式 |
        | --- | --- | --- |
        | 基础规模特征 | `view_count`、`like_count`、`favorite_count`、`danmaku_event_count` | 缺失填 0，长尾计数取 `log1p`，减少极端值影响 |
        | 互动率特征 | `interaction_per_10k_views`、`like_rate`、`coin_rate`、`reply_rate` | 用播放量作分母，避免只看绝对播放量 |
        | 搜索曝光特征 | `search_hit_count`、`topic_count`、`best_estimated_rank` | 从主题搜索命中事实表聚合而来 |
        | 弹幕行为特征 | `unique_sender_count`、`avg_content_len`、`avg_progress_sec` | 从弹幕事件表聚合成视频画像 |
        | 情感特征 | `video_sentiment_score`、`avg_danmaku_sentiment_score`、`negative_danmaku_rate` | 使用本地 RoBERTa 情感模型推断标题/简介与弹幕情感 |
        | 排名归一特征 | `view_rank`、`interaction_rank`、`danmaku_rank` | 用 `percent_rank` 转成 0-1 排名分数，便于综合评分 |

        ### 8.2 模型与结果表

        | 表名 | 方法 | 作用 |
        | --- | --- | --- |
        | `ml_video_feature_matrix` | 特征汇总 | 所有视频级建模的特征输入 |
        | `ml_hot_video_score` | 加权评分 + 百分位排名 | 识别热门视频，区分 `viral/hot/warm/normal` |
        | `ml_potential_video_score` | 互动率、搜索曝光、情感和弹幕活跃度综合评分 | 识别播放量未必最高但增长潜力较高的视频 |
        | `ml_video_anomaly` | 规则型异常检测 | 标记高热负面、播放互动不匹配、弹幕异常集中等视频 |
        | `ml_video_cluster` | Spark MLlib KMeans | 将视频聚成内容表现类型，例如热门争议型、长尾普通型等 |
        | `ml_cluster_profile` | 聚类簇画像 | 解释每个聚类簇的规模、均值、热度和情感特征 |
        | `ml_up_cluster` | Spark MLlib KMeans | 按 UP 主产出、互动、情感、影响力做聚类 |
        | `ml_topic_cluster_mix` | 主题 × 聚类交叉分析 | 查看不同主题中哪类视频占主导 |
        | `ml_sentiment_engagement_profile` | 分组画像 | 分析情感标签与互动表现之间的关系 |
        """
    ),
    code(
        """
        if RUN_LOCAL_ML_DEMO and not videos_clean.empty:
            try:
                from sklearn.cluster import KMeans
                from sklearn.preprocessing import StandardScaler
            except Exception as exc:
                print("未安装 scikit-learn，跳过本地 ML 演示。可执行: pip install scikit-learn")
                print("原因:", repr(exc))
            else:
                feature_cols = [
                    "view_count", "total_interaction_count", "interaction_per_10k_views",
                    "like_rate", "coin_rate", "favorite_rate", "reply_rate"
                ]
                feature_cols = [c for c in feature_cols if c in videos_clean.columns]
                ml_rows = videos_clean[["bvid", "title", "up_name"] + feature_cols].copy()
                for col in feature_cols:
                    ml_rows[col] = to_number(ml_rows[col]).fillna(0)
                for col in ["view_count", "total_interaction_count"]:
                    if col in ml_rows.columns:
                        ml_rows[f"log_{col}"] = np.log1p(ml_rows[col].clip(lower=0))
                model_features = [c for c in ml_rows.columns if c.startswith("log_")] + [
                    c for c in ["interaction_per_10k_views", "like_rate", "coin_rate", "favorite_rate", "reply_rate"] if c in ml_rows.columns
                ]
                x = StandardScaler().fit_transform(ml_rows[model_features])
                kmeans = KMeans(n_clusters=4, random_state=20260603, n_init=10)
                ml_rows["cluster_id"] = kmeans.fit_predict(x)
                display(ml_rows.groupby("cluster_id")[model_features].mean().round(4))
                display(ml_rows[["bvid", "title", "up_name", "cluster_id"] + feature_cols].head(20))
        else:
            print("本地 ML 演示已关闭或缺少视频数据。")
        """
    ),
    code(
        """
        ml_command = r'''
        docker compose exec spark-client bash -lc '
        /opt/spark/bin/spark-submit \\
          --master spark://spark-master:7077 \\
          --packages "$SPARK_ICEBERG_PACKAGES" \\
          --conf spark.jars.ivy=/tmp/.ivy2 \\
          jobs/spark/05_ml_mining.py \\
          --cluster-k 4 \\
          --up-cluster-k 4
        ' 2>&1 | tee logs/v2/05_ml_mining.log
        '''
        print(ml_command)
        """
    ),
    md(
        """
        ## 9. 项目结论摘要

        从课程项目角度看，本项目完成了一个端到端数据科学流程：

        1. **爬虫**：从 Bilibili 搜索、详情接口和弹幕接口采集数据，数据规模超过 5000 条，且覆盖视频、搜索主题、UP 主、弹幕等多个实体。
        2. **预处理**：对原始 CSV 进行去重、缺失处理、数值清洗、时间解析、文本规范化和指标派生。
        3. **存储**：使用 Iceberg + MinIO + Hive Metastore 建立湖仓存储，并通过 Trino 暴露 SQL 查询入口；Notebook 额外生成 SQLite 和 SQL 文件用于课程验收。
        4. **分析与可视化**：通过 Gold 层数据集市和 Superset Dashboard 展示主题热度、内容表现、弹幕画像和情感分析。
        5. **机器学习与数据挖掘**：构建视频级特征矩阵，完成热门评分、潜力评分、异常识别、视频聚类、UP 主聚类和情感-互动关系分析。

        因此，该项目既满足“数据爬取、预处理、存储、分析、可视化”的基础要求，也进一步体现了湖仓建模和数据挖掘能力。
        """
    ),
    md(
        """
        ## 10. 期末提交清单

        | 类别 | 建议提交物 |
        | --- | --- |
        | 原始代码 | `bilibili-scrapper/`、`jobs/spark/`、本 Notebook |
        | 原始数据 | `bilibili-scrapper/bilibili_output/ai-topic/search_hits.csv`、`videos.csv`、`danmaku.csv`、`danmaku_tasks.csv` |
        | 预处理代码与数据 | `jobs/spark/02_silver_video.py`、Silver 表截图或导出样本、本 Notebook 预处理单元 |
        | 数据库存储代码与 SQL | `jobs/spark/01_bronze_from_scraper_csv.py`、`04_gold_tables.py`、`outputs/data_science_course/bilibili_course_schema.sql` |
        | 数据分析代码 | `jobs/spark/05_ml_mining.py`、Trino SQL 查询、Notebook 分析单元 |
        | 可视化代码或结果 | `docs/SUPERSET_GOLD_DASHBOARD.md`、`实验截图/`、Notebook Python 可视化单元 |
        | 完整报告 | `report/main.tex`、`report/main.pdf`、本 Notebook |
        """
    ),
    code(
        """
        summary = {
            "project": "Bilibili AI 主题视频湖仓分析项目",
            "course": "数据科学与数据分析基础",
            "data_source": "Bilibili 搜索页、视频详情接口、弹幕接口",
            "scraper_output_dir": str(OUTPUT_ROOT),
            "manifest": json.loads(MANIFEST_JSON.read_text(encoding="utf-8")) if MANIFEST_JSON.exists() else {},
            "course_sql_file": str(sql_path),
            "course_sqlite_file": str(sqlite_path),
            "core_scripts": [
                "bilibili-scrapper/run.py",
                "bilibili-scrapper/bilibili_scraper/pipeline.py",
                "jobs/spark/01_bronze_from_scraper_csv.py",
                "jobs/spark/02_silver_video.py",
                "jobs/spark/03_sentiment_baseline.py",
                "jobs/spark/03_danmaku_sentiment.py",
                "jobs/spark/04_gold_tables.py",
                "jobs/spark/05_ml_mining.py",
            ],
        }
        summary_path = COURSE_OUTPUT_DIR / "final_project_summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("项目概要已写入:", summary_path)
        summary
        """
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.10",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


NOTEBOOK_PATH.write_text(
    json.dumps(notebook, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(f"wrote {NOTEBOOK_PATH}")
print(f"cells={len(cells)}")
