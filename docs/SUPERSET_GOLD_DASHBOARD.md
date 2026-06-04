# Superset Gold Dashboard

本文档用于完成课程设计中的 Superset 展示层：连接 Trino、创建 Gold 表 datasets，并设计一个可验收的 dashboard。

## 1. 启动 Superset

在 WSL 项目根目录执行：

```bash
docker compose build superset
docker compose up -d trino superset
docker compose logs -f superset
```

访问：

- Superset: <http://localhost:8088>
- 账号: `admin`
- 密码: `admin`

初始化脚本会自动等待 Trino，执行 Superset 元数据库迁移，创建管理员账号，并尝试创建 Trino 数据库连接、Gold datasets 和 dashboard。

## 2. Trino 连接信息

如果自动创建失败，可在 Superset 界面手工创建数据库连接：

- Database name: `Trino`
- SQLAlchemy URI: `trino://superset@trino:8080/iceberg`
- Display name: `Trino`
- Catalog: `iceberg`
- Schema: `gold`

连接后可在 SQL Lab 中执行：

```sql
SELECT table_schema, table_name
FROM iceberg.information_schema.tables
WHERE table_schema = 'gold'
ORDER BY table_name;
```

## 3. Gold Datasets

建议在 Superset 中为以下 Gold 表创建 dataset：

| 分层 | Dataset | 用途 |
| --- | --- | --- |
| 维表 | `gold.dim_video` | 视频基础属性，连接视频级事实与数据集市 |
| 维表 | `gold.dim_video_page` | 多 P 视频分 P 维度 |
| 维表 | `gold.dim_up` | UP 主维度 |
| 维表 | `gold.dim_topic` | 搜索主题维度 |
| 维表 | `gold.dim_time` | 日期小时维度 |
| 事实表 | `gold.fact_video_snapshot` | 视频指标快照事实表 |
| 事实表 | `gold.fact_topic_video` | 主题搜索命中事实表 |
| 事实表 | `gold.fact_danmaku_event` | 弹幕事件事实表 |
| 数据集市 | `gold.dm_danmaku_video_profile` | 视频粒度弹幕画像 |
| 数据集市 | `gold.dm_danmaku_topic_profile` | 主题粒度弹幕画像 |
| 数据集市 | `gold.dm_danmaku_time_profile` | 时间粒度弹幕画像 |
| 数据集市 | `gold.dm_danmaku_task_quality` | 弹幕采集质量概览 |
| 数据集市 | `gold.dm_up_influence_score` | UP 主影响力评分 |
| 数据集市 | `gold.dm_topic_profile` | 主题热度与情感画像 |
| 数据集市 | `gold.dm_topic_overlap` | 主题交叉关系 |
| 数据集市 | `gold.dm_search_order_effect` | 搜索排序与互动关系 |
| 数据挖掘 | `gold.ml_video_feature_matrix` | 视频挖掘特征矩阵 |
| 数据挖掘 | `gold.ml_hot_video_score` | 热门视频综合评分 |
| 数据挖掘 | `gold.ml_potential_video_score` | 潜力视频评分 |
| 数据挖掘 | `gold.ml_video_anomaly` | 异常视频识别 |
| 数据挖掘 | `gold.ml_video_cluster` | 视频聚类结果 |
| 数据挖掘 | `gold.ml_cluster_profile` | 聚类簇画像 |
| 数据挖掘 | `gold.ml_up_cluster` | UP 主聚类结果 |
| 数据挖掘 | `gold.ml_topic_cluster_mix` | 主题与聚类交叉分析 |
| 数据挖掘 | `gold.ml_sentiment_engagement_profile` | 情感与互动关系画像 |

## 4. Dashboard 设计

Dashboard 名称建议为：`Bilibili Gold Lakehouse Dashboard`。

注意：`dim_time`、`dim_video`、`dim_up`、`dim_topic` 这类维表通常不单独作为核心图表的数据源。它们更适合作为筛选器、明细辅助表，或在 SQL Lab 中和事实表、数据集市表 join 后再创建虚拟 dataset。实际做 dashboard 时，优先选择 `fact_`、`dm_`、`ml_` 开头的表，因为这些表已经包含可直接聚合或排序的业务指标。

### 4.1 推荐 Dashboard 板块与图表类型

| Dashboard 板块 | 图表内容 | Superset 图表类型 | 推荐 Dataset | 配置要点 |
| --- | --- | --- | --- | --- |
| 总览指标 | 视频总数 | `Big Number` | `fact_video_snapshot` | Metric 选择 `COUNT(*)` 或 `COUNT_DISTINCT(video_key)` |
| 总览指标 | UP 主数 | `Big Number` | `dim_up` | Metric 选择 `COUNT(*)` |
| 总览指标 | 主题数 | `Big Number` | `dim_topic` | Metric 选择 `COUNT(*)` |
| 总览指标 | 弹幕总数 | `Big Number` | `fact_danmaku_event` | Metric 选择 `COUNT(*)` |
| 内容表现 | 热门视频 Top 20 | `Table` | `ml_hot_video_score` | 展示 `bvid`、`title`、`up_name`、`hot_score`、`view_count`，按 `hot_score` 降序 |
| 内容表现 | 潜力视频 Top 20 | `Table` | `ml_potential_video_score` | 展示 `potential_score`、`interaction_per_10k_views`，按 `potential_score` 降序 |
| 内容表现 | 播放量与互动率关系 | `Scatter Plot` | `ml_video_feature_matrix` | X 轴 `view_count`，Y 轴 `interaction_per_10k_views`，颜色可选 `sentiment_label` 或 `cluster_id` |
| 内容表现 | 互动指标分布 | `Bar Chart` | `fact_video_snapshot` | X 轴可用分桶字段或 `sentiment_label`，Y 轴用 `AVG(interaction_per_10k_views)` |
| 主题分析 | 主题热度排行 | `Bar Chart` | `dm_topic_profile` | X 轴 `source_keyword`，Y 轴 `topic_heat_score` 或 `video_count` |
| 主题分析 | 主题重叠关系 | `Table` 或 `Pivot Table` | `dm_topic_overlap` | 行列使用两个主题字段，指标用重叠视频数；如果配置复杂，先用 `Table` |
| 主题分析 | 搜索排序影响 | `Scatter Plot` | `dm_search_order_effect` | X 轴 `avg_search_order` 或排序字段，Y 轴互动/播放指标 |
| UP 主分析 | UP 主影响力排行 | `Bar Chart` | `dm_up_influence_score` | X 轴 `up_name`，Y 轴 `influence_score`，限制 Top 20 |
| UP 主分析 | UP 主明细榜单 | `Table` | `dm_up_influence_score` | 展示 `up_name`、`video_count`、`total_view_count`、`avg_sentiment_score`、`influence_score` |
| 弹幕分析 | 视频弹幕画像 | `Table` | `dm_danmaku_video_profile` | 展示弹幕数、发送者数、平均情感分、正/负向弹幕比例 |
| 弹幕分析 | 主题弹幕画像 | `Bar Chart` | `dm_danmaku_topic_profile` | X 轴主题，Y 轴 `total_danmaku_count` 或 `avg_sentiment_score` |
| 弹幕分析 | 弹幕时间分布 | `Line Chart` | `dm_danmaku_time_profile` | X 轴 `date` 或 `hour`，Y 轴 `danmaku_event_count` |
| 弹幕分析 | 重复弹幕排行 | `Table` | `dm_danmaku_repetition_profile` | 展示 `content`、`repeat_count`、`video_count`，按 `repeat_count` 降序 |
| 情感分析 | 情感占比 | `Pie Chart` | `ml_sentiment_engagement_profile` | 维度用 `sentiment_label`，指标用视频数或弹幕数 |
| 情感分析 | 情感与互动关系 | `Bar Chart` | `ml_sentiment_engagement_profile` | X 轴 `sentiment_label`，Y 轴平均互动率、平均播放量或平均弹幕数 |
| 数据挖掘 | 视频聚类分布 | `Bar Chart` | `ml_cluster_profile` | X 轴 `cluster_name`，Y 轴 `video_count` |
| 数据挖掘 | 聚类结果明细 | `Table` | `ml_video_cluster` | 展示 `bvid`、`title`、`cluster_id`、`cluster_name` |
| 数据挖掘 | UP 主聚类结果 | `Table` 或 `Bar Chart` | `ml_up_cluster` | 展示 `up_name`、`cluster_name`、`influence_score`，或按 `cluster_name` 统计 UP 主数 |
| 数据挖掘 | 主题聚类构成 | `Bar Chart` 或 `Pivot Table` | `ml_topic_cluster_mix` | X 轴主题，Series 用 `cluster_name`，Y 轴 `video_count` 或 `cluster_video_share` |
| 数据挖掘 | 异常视频识别 | `Table` | `ml_video_anomaly` | 展示 `anomaly_score`、`anomaly_reason`，按 `anomaly_score` 降序 |

### 4.2 推荐做成多个 Dashboard

如果不想把所有图表塞进一个页面，可以拆成以下 4 个 dashboard：

| Dashboard 名称 | 主要目的 | 推荐图表类型组合 |
| --- | --- | --- |
| `01_总览与内容表现` | 展示项目整体数据规模、热门视频、潜力视频和互动表现 | `Big Number`、`Table`、`Scatter Plot`、`Bar Chart` |
| `02_主题与UP主分析` | 展示不同搜索主题、主题重叠、UP 主影响力 | `Bar Chart`、`Table`、`Pivot Table`、`Scatter Plot` |
| `03_弹幕与情感分析` | 展示弹幕规模、弹幕时间分布、视频/主题弹幕情感 | `Line Chart`、`Bar Chart`、`Pie Chart`、`Table` |
| `04_数据挖掘结果` | 展示聚类、异常识别、热门评分、潜力评分等机器学习结果 | `Table`、`Bar Chart`、`Scatter Plot` |

### 4.3 新建图表时怎么选

在 `Charts -> + Chart` 页面：

1. `Choose a dataset`：优先选择 `dm_`、`ml_`、`fact_` 表。
2. `Choose chart type`：按上方表格选择 `Big Number`、`Table`、`Bar Chart`、`Line Chart`、`Scatter Plot`、`Pie Chart` 等。
3. 不建议用 `dim_time` 直接做主图。`dim_time` 更适合做筛选器，或和事实表 join 成虚拟 dataset 后再画趋势图。
4. 排行榜优先用 `Table` 或 `Bar Chart`；趋势变化优先用 `Line Chart`；两个数值之间的关系优先用 `Scatter Plot`；占比结构优先用 `Pie Chart`；单个核心指标优先用 `Big Number`。

## 5. 验收 SQL

在 Superset SQL Lab 或 Trino CLI 中执行：

```sql
SELECT COUNT(*) AS hot_video_rows
FROM iceberg.gold.ml_hot_video_score;

SELECT COUNT(*) AS potential_video_rows
FROM iceberg.gold.ml_potential_video_score;

SELECT COUNT(*) AS danmaku_event_rows
FROM iceberg.gold.fact_danmaku_event;

SELECT *
FROM iceberg.gold.ml_video_cluster
LIMIT 10;
```

验收截图建议保存：

- Superset 数据库连接成功页面。
- Gold datasets 列表页面。
- Dashboard 首页。
- 至少 3 个核心图表：热门视频、主题画像、弹幕/情感画像。
