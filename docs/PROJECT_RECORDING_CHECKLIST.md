# Bilibili Topic Lakehouse 项目过程记录清单

本清单用于在实现 `BILIBILI_LAKEHOUSE_2WEEK_PLAN.md` 的同时持续收集实验报告证据。每完成一个任务，应立即记录配置、命令、结果、截图和问题修复过程，避免在项目结束时依靠回忆补材料。

## 1. 每日固定记录模板

每天至少记录以下内容：

- [ ] 日期、Day 编号、当天目标。
- [ ] 新增或修改的文件路径。
- [ ] 使用的镜像、依赖和关键版本。
- [ ] 执行过的核心命令。
- [ ] 输入数据、输出表或消息 topic。
- [ ] 验收 SQL、终端输出和行数。
- [ ] 耗时、失败原因、排查过程和最终修复。
- [ ] 截图文件名及截图说明。
- [ ] 当天遗留问题和次日计划。

建议将终端日志放在：

```text
logs/day01/
logs/day02/
...
logs/day14/
```

建议将报告截图放在：

```text
report/assets/day01_*.png
report/assets/day02_*.png
...
report/assets/day14_*.png
```

## 2. 基础信息与范围

- [ ] 项目名称、课程方案选择和业务主题。
- [ ] 分析目标、服务面向和拟回答的业务问题。
- [ ] 明确 MVP 范围与不做事项。
- [ ] 记录项目目录结构及其演化。
- [ ] 记录开发环境：Windows、WSL、Docker Desktop、Python、Java。
- [ ] 记录最终运行方式和最低资源需求。

## 3. 数据源与数据质量

- [ ] 数据采集方式：Playwright notebook 离线采集，不依赖 Bilibili OpenAPI。
- [ ] 源文件名、生成时间、文件大小、编码和表头。
- [ ] CSV 放入 dropzone 后的文件名和时间戳。
- [ ] 总行数、唯一 BV 数、UP 主数、主题词数、抓取时间范围。
- [ ] 字段列表和字段含义。
- [ ] 空值、异常值、失败抓取、重复 BV 和重复搜索命中的数量。
- [ ] 数值清洗规则：空字符串、`--`、万、亿、逗号等。
- [ ] 时间清洗规则和无法补全年份时的处理策略。
- [ ] 每次重跑使用的数据版本。

当前首批 CSV 已知统计：

```text
文件：bilibili_openclaw_combo_search_hits_dedup_with_details.csv
大小：8,323,977 bytes
编码：UTF-8-SIG
行数：11,339
字段数：27
唯一 BV：11,337
唯一 UP 主空间 URL：5,059
搜索词：19
查询词：19
详情抓取成功：11,324
详情抓取失败：15
抓取时间范围：2026-05-20T08:16:38+00:00 至 2026-05-21T02:23:25+00:00
```

## 4. 环境与容器

- [x] 保存 `docker-compose.yml`。
- [x] 记录 Kafka、MinIO、Hive Metastore、Spark、Trino 的镜像版本。
- [x] 记录服务端口、容器网络、volume 和 bucket。
- [x] 记录 MinIO bucket：`warehouse`、`lakehouse`、`checkpoint`。
- [x] 记录 Hive Metastore 的 S3A 依赖补充方式。
- [x] 保存 `docker compose ps -a` 输出。
- [ ] 为最终环境补充 Airflow、Superset 及其数据库服务。
- [ ] 保存 Docker Desktop 容器列表截图。
- [ ] 保存 Spark Master UI、MinIO Console 和 Trino 查询截图。

## 5. Kafka Ingestion

- [ ] 创建 `bili_video_raw` topic，记录分区数和副本数。
- [ ] 记录 Producer 使用的 Python 依赖。
- [ ] 记录 CSV 自动选择规则和 `UTF-8-SIG` 支持。
- [ ] 记录消息 key：`视频Bv号`。
- [ ] 保存一条完整消息 value 示例。
- [ ] 记录 `sent_rows`、`skipped_rows`、`failed_rows`。
- [ ] 保存 topic offset 输出和前三条消费结果。
- [ ] 说明重复发送时由后续 Silver/Gold 层按业务键去重。

## 6. Bronze、Silver、Gold 分层

- [ ] Bronze：记录 `bronze.bili_video_raw` 建表 SQL、字段和行数。
- [ ] Silver：记录字段映射、清洗规则、去重键和派生指标。
- [ ] Silver：记录 `silver.bili_video` 行数与样例。
- [ ] Silver：记录 `silver.bili_video_metric_snapshot` 行数与样例。
- [ ] Silver：记录 `silver.bili_search_hit` 行数与聚合结果。
- [ ] Silver：记录 `silver.bili_video_sentiment` 标签分布。
- [ ] Gold：记录维度表和事实表的粒度、主键和关联关系。
- [ ] Gold：记录 `dim_video`、`dim_up`、`dim_topic`、`dim_time` 行数。
- [ ] Gold：记录 `fact_video_snapshot`、`fact_topic_video` 行数。
- [ ] 保存 Trino smoke test SQL 及其结果。

## 7. 指标与数据挖掘

- [ ] 记录互动总数、每万播放互动数和各类互动率公式。
- [ ] 记录搜索结果估算排名公式。
- [ ] 记录情感分析方法、关键词或模型版本。
- [ ] 记录特征矩阵字段、缺失值处理和版本号。
- [ ] 记录热门视频评分公式和等级划分。
- [ ] 记录异常检测类型、阈值和样例。
- [ ] 记录 KMeans 特征、标准化方式、K 值和聚类解释。
- [ ] 记录 UP 主影响力评分公式。
- [ ] 记录主题画像评分公式。
- [ ] 记录搜索排序策略效果评分公式。
- [ ] 保存每张结果表的行数、Top N 查询和截图。

## 8. 多维展示与调度

- [ ] 记录 Superset 连接 Trino 的配置。
- [ ] 记录每个 dataset 的来源表或 SQL。
- [ ] 保存 dashboard 总览截图。
- [ ] 保存 KPI、热门视频、主题分布、互动率、情感分布截图。
- [ ] 保存聚类散点图、异常榜、UP 主排行、主题画像、搜索策略截图。
- [ ] 记录 dashboard 筛选器。
- [ ] 记录 Airflow DAG 名称、任务依赖关系和调度方式。
- [ ] 保存 DAG Graph、成功运行状态和关键任务日志截图。

## 9. 问题与决策日志

每个重要问题至少记录：

```text
现象：
报错原文：
影响范围：
原因：
尝试过的方法：
最终修复：
是否需要后续优化：
```

Day 1 已出现并应写入报告的问题：

- [x] Docker Hub 拉取镜像时出现 EOF 和 TLS handshake timeout。
- [x] Bitnami Spark 与 Kafka 历史 tag 不可用，切换到 Apache 官方镜像。
- [x] Spark Master 已启动但健康检查访问 `localhost:7077`，导致误报 unhealthy。
- [x] Kafka named volume 权限导致 `bootstrap.checkpoint.tmp` 写入失败。
- [x] Hive Metastore 缺少 `S3AFileSystem`，通过派生镜像补充依赖。

## 10. 两周执行检查

### Day 1：项目骨架与环境

- [x] 启动 Kafka、MinIO、Hive Metastore、Spark、Trino。
- [x] 创建 MinIO bucket。
- [x] Spark 成功写入 Iceberg 测试表。
- [x] Trino 成功查询测试表。
- [ ] 补齐 Day 1 截图。

### Day 2：CSV 契约与 Kafka Producer

- [x] 放入带时间戳的 CSV。
- [x] 创建 `bili_video_raw`。
- [x] 完成 `csv_to_kafka.py`。
- [x] 保存 Producer 日志和 Kafka 消费结果。

Day 2 验收结果：

```text
dropzone 文件：20260530_201330_bili_video_details.csv
topic：bili_video_raw
分区数：3
total_rows：11,339
valid_rows：11,339
sent_rows：11,339
skipped_rows：0
failed_rows：0
pending_rows：0
分区 offset：3,747 / 3,765 / 3,827
Kafka 消息总数：11,339
```

### Day 3 至 Day 8：分层建模与分析

- [ ] Day 3：Bronze 入湖。
- [ ] Day 4：Silver 基础信息与搜索命中。
- [ ] Day 5：Silver 指标快照。
- [ ] Day 6：Gold 星型模型。
- [ ] Day 7：情感分析 MVP。
- [ ] Day 8：数据挖掘结果表。

### Day 9 至 Day 14：调度、展示和交付

- [ ] Day 9：Airflow DAG。
- [ ] Day 10：Superset 核心数据集和图表。
- [ ] Day 11：完善 dashboard。
- [ ] Day 12：README、数据字典、演示 SQL 和 demo script。
- [ ] Day 13：端到端重跑和截图。
- [ ] Day 14：限制说明、答辩材料和最终打磨。

## 11. 最终提交前检查

- [ ] 报告采用宋体、小四、单倍行距。
- [ ] 所有截图清晰，图题完整，正文有引用。
- [ ] 报告中的 SQL、命令、行数与最终环境一致。
- [ ] README 能让他人复现主链路。
- [ ] 演示数据固定，演示顺序经过完整预演。
- [ ] 已知限制和未来工作单独列出。
- [ ] 项目目录中不提交无关缓存、临时日志和敏感信息。
