# Bilibili 视频信息爬取框架

这个目录把原 notebook 和 `danmu.py` 中的流程整理成了可复用的 Python 包。完整流水线包含：

1. 按用户关键词检索视频，依次覆盖综合、最多播放、最新发布、最多弹幕、最多收藏五种排序。
2. 按 BV 号去重，补全简介、发布时间、播放、弹幕、评论、点赞、投币、收藏、转发等信息。
3. 获取每个视频的分 P 信息，下载弹幕 XML，并解析为 CSV。

每个阶段都可以单独运行，也支持断点续跑。输出使用稳定的英文表头，便于后续接入数据仓库。

## 安装

在仓库根目录执行：

```powershell
uv pip install --python .venv\Scripts\python.exe -r bilibili-scrapper\requirements.txt
.venv\Scripts\playwright.exe install chromium
```

也可以使用普通的 `pip` 和 `playwright install chromium`。只有 Playwright 检索模式和 Playwright 详情兜底需要浏览器依赖；详情 API 与弹幕阶段仅使用 Python 标准库。

## 快速开始

复制示例配置并修改 `keywords`：

```powershell
Copy-Item bilibili-scrapper\bilibili-crawler.example.json bilibili-scrapper\bilibili-crawler.json
.venv\Scripts\python.exe bilibili-scrapper\run.py run --config bilibili-scrapper\bilibili-crawler.json
```

也可以进入 `bilibili-scrapper` 目录后执行 `python -m bilibili_scraper ...`。

框架还可以生成一份新配置：

```powershell
.venv\Scripts\python.exe bilibili-scrapper\run.py init-config bilibili-crawler.json
```

面向 AI、Agent 和大模型主题的预设配置与分阶段执行方案见
[`AI_TOPIC_CRAWL_PLAN.md`](AI_TOPIC_CRAWL_PLAN.md)。

## 关键词

支持三种形式：

```json
[
  "OpenClaw",
  "OpenClaw + Docker",
  {
    "keyword": "AI Agent tutorial",
    "query": "AI Agent tutorial",
    "required_title_terms": ["AI", "Agent"]
  }
]
```

- 普通字符串会直接发送给 B 站搜索。
- `A + B` 会搜索 `A B`，并只保留标题同时包含 `A` 和 `B` 的视频。
- 对象形式允许独立指定实际查询词和标题过滤条件。

## 阶段与断点续跑

```powershell
python bilibili-scrapper\run.py run --config bilibili-crawler.json --stage search
python bilibili-scrapper\run.py run --config bilibili-crawler.json --stage detail
python bilibili-scrapper\run.py run --config bilibili-crawler.json --stage danmaku
```

默认跳过已经成功的任务。调试时可以限制视频数量或强制重跑：

```powershell
python bilibili-scrapper\run.py run --config bilibili-crawler.json --max-videos 5
python bilibili-scrapper\run.py run --config bilibili-crawler.json --no-resume
```

详情阶段会在每个视频完成后立即更新 `videos.csv`。正常续跑会跳过已经成功、
已跳过和已记录失败的视频，继续处理尚未抓取的 BV。简介等文本字段含空字节时，
该视频会记录为 `skipped`，不会阻塞后续任务。主体抓取结束后，可以单独补抓普通失败项：

```powershell
python bilibili-scrapper\run.py run --config bilibili-crawler.json --stage detail --retry-failed-details
```

检索默认使用 `playwright`，与原 notebook 一致。也可将 `search.provider` 改为 `api` 进行轻量尝试；该公开检索端点更容易受到 B 站策略变化影响，可能返回 HTTP 412。详情默认使用更轻量的 `view` API；如需页面兜底，把 `detail.fallback_provider` 设为 `playwright`。

## 输出

默认输出到配置文件旁的 `bilibili_output`：

| 文件 | 内容 |
| --- | --- |
| `search_hits.csv` | 每次检索命中的视频及检索来源 |
| `search_tasks.csv` | 检索任务状态，用于断点续跑 |
| `videos.csv` | 按 BV 去重并补全详情的视频表 |
| `danmaku.csv` | 解析后的弹幕明细 |
| `danmaku_tasks.csv` | 分 P 弹幕抓取状态 |
| `xml/` | 原始弹幕 XML |
| `manifest.json` | 最近一次运行摘要 |

## 弹幕抓取性能

弹幕阶段默认启用受控并发和快速降级：

```json
"danmaku": {
  "workers": 4,
  "max_requests_per_second": 2,
  "batch_size": 50,
  "primary_retries": 0,
  "fallback_retries": 1,
  "circuit_breaker_threshold": 3,
  "circuit_breaker_cooldown_seconds": 300,
  "skip_zero_danmaku": true,
  "max_pages_per_video": null,
  "max_tasks": null
}
```

- `workers` 控制并发 worker 数量。不要用它绕过全局限速。
- `max_requests_per_second` 是所有 worker 共享的访问速率上限。
- `primary_retries=0` 表示首选弹幕端点失败后立即走备用端点。
- 连续失败达到 `circuit_breaker_threshold` 后，端点会暂停
  `circuit_breaker_cooldown_seconds` 秒，避免持续消耗退避时间。
- `skip_zero_danmaku=true` 会跳过详情接口已明确返回弹幕数为 `0` 的视频。
- `max_pages_per_video` 可用于限制长课程的分 P 抓取数量，例如设置为 `10`。
- `max_tasks` 可用于限制本次最多提交多少个分 P 任务，适合烟雾测试。

分 P 任务按视频轮询调度，长课程不会阻塞其他视频。任务日志包含
`endpoint`、`attempt_count`、`elapsed_ms` 和 `fallback_used`，可用于判断端点质量。
历史任务日志会在新版本首次启动时自动补齐新增表头。
弹幕阶段补抓缺失分 P 详情时也会过滤含空字节的响应，并记录为
`skipped_unsafe_detail` 后继续。

同一个输出目录不要同时启动多个弹幕进程。代码更新后，应先停止旧进程，再重新
执行 `--stage danmaku`；默认断点续跑会跳过已经成功的分 P。

Cookie 不是必填项。需要时把浏览器 Cookie 字符串写入配置中的 `cookie_file`，文件格式为：

```text
SESSDATA=...; bili_jct=...; DedeUserID=...
```

请控制页数、请求间隔和抓取规模，并遵守站点条款。

## 单 BV 弹幕兼容入口

原来的调用方式仍可使用：

```powershell
python danmu.py --bvid BV14cwTzXE5m --out bili_danmaku_output
```

单 BV 调试时也可以限制分 P 数量并覆盖并发参数：

```powershell
python danmu.py --bvid BV14cwTzXE5m --out bili_danmaku_output `
  --max-tasks 10 --workers 4 --max-rps 2 --no-xml
```
