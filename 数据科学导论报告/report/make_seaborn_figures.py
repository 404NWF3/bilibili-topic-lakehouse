# -*- coding: utf-8 -*-
"""Generate Seaborn figures used by the Data Science Introduction report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "notebook_demo_output"
OUT = HERE / "figures" / "seaborn"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font="Microsoft YaHei", font_scale=1.05)


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT / name}")


ml = pd.read_csv(SRC / "ml_mining_demo.csv")
dm = pd.read_csv(SRC / "danmaku_preprocessed.csv")

cluster_name = {
    0: "C0 长尾常规",
    1: "C1 高互动小众",
    2: "C2 极端高互动",
    3: "C3 头部高热",
}
anomaly_name = {
    "normal": "常规",
    "high_view_low_interaction": "高播放低互动",
    "low_view_high_interaction": "低播放高互动",
    "viral_hot_video": "综合热视频",
}
ml["cluster_label"] = ml["cluster_id"].map(cluster_name).fillna(ml["cluster_id"].astype(str))
ml["anomaly_label"] = ml["anomaly_type"].map(anomaly_name).fillna(ml["anomaly_type"])

metric_cols = {
    "view_count": "播放量",
    "danmaku_count": "弹幕量",
    "reply_count": "评论量",
    "like_count": "点赞量",
    "coin_count": "投币量",
    "favorite_count": "收藏量",
    "share_count": "分享量",
    "total_interaction_count": "总互动量",
}
corr = ml[list(metric_cols)].rename(columns=metric_cols).corr(method="spearman")
fig, ax = plt.subplots(figsize=(7.2, 6))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(
    corr,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="rocket_r",
    vmin=0,
    vmax=1,
    square=True,
    linewidths=0.5,
    cbar_kws={"label": "Spearman 相关系数"},
    ax=ax,
)
ax.set_title("视频互动指标 Spearman 相关性热力图", fontsize=13, pad=12)
save(fig, "fig1_corr_heatmap.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
sns.histplot(ml["view_count"], bins=20, kde=True, color="#4C72B0", ax=axes[0])
axes[0].set_title("原始播放量分布（强右偏）")
axes[0].set_xlabel("播放量")
axes[0].set_ylabel("视频数")
sns.histplot(ml["log_view_count"], bins=20, kde=True, color="#55A868", ax=axes[1])
axes[1].set_title(r"$\log(1+x)$ 变换后播放量分布")
axes[1].set_xlabel("log(1+播放量)")
axes[1].set_ylabel("视频数")
fig.suptitle("播放量偏态分布与对数变换效果对比", fontsize=13)
fig.tight_layout()
save(fig, "fig2_view_distribution.png")

fig, ax = plt.subplots(figsize=(8.2, 5.2))
sns.scatterplot(
    data=ml,
    x="log_view_count",
    y="interaction_per_10k_views",
    hue="cluster_label",
    size="hot_score",
    sizes=(40, 320),
    palette="viridis",
    alpha=0.85,
    edgecolor="white",
    linewidth=0.6,
    ax=ax,
)
ax.set_title("播放量与每万播放互动数关系", fontsize=12.5, pad=10)
ax.set_xlabel("log(1+播放量)")
ax.set_ylabel("每万播放互动数")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0, fontsize=9)
save(fig, "fig3_scatter_view_interaction.png")

fig, ax = plt.subplots(figsize=(8, 5))
order = [cluster_name[k] for k in sorted(cluster_name) if cluster_name[k] in ml["cluster_label"].unique()]
sns.boxplot(
    data=ml,
    x="cluster_label",
    y="hot_score",
    order=order,
    hue="cluster_label",
    palette="Set2",
    width=0.6,
    fliersize=0,
    legend=False,
    ax=ax,
)
sns.stripplot(
    data=ml,
    x="cluster_label",
    y="hot_score",
    order=order,
    color="0.25",
    size=4,
    jitter=0.18,
    alpha=0.6,
    ax=ax,
)
ax.set_title("各聚类簇综合热度分布", fontsize=12.5, pad=10)
ax.set_xlabel("KMeans 聚类簇")
ax.set_ylabel("综合热度分 hot_score")
save(fig, "fig4_box_hotscore_cluster.png")

fig, ax = plt.subplots(figsize=(7.5, 4.6))
od = ml["anomaly_label"].value_counts().index.tolist()
sns.countplot(data=ml, y="anomaly_label", order=od, hue="anomaly_label", palette="flare", legend=False, ax=ax)
for patch in ax.patches:
    width = patch.get_width()
    ax.text(width + 0.3, patch.get_y() + patch.get_height() / 2, int(width), va="center", fontsize=10)
ax.set_title("规则型异常挖掘命中数量分布", fontsize=12.5, pad=10)
ax.set_xlabel("视频数")
ax.set_ylabel("")
save(fig, "fig5_anomaly_count.png")

fig, ax = plt.subplots(figsize=(8.2, 5.2))
sns.scatterplot(
    data=ml,
    x="hot_score",
    y="potential_score",
    hue="anomaly_label",
    palette="Set1",
    s=90,
    alpha=0.85,
    edgecolor="white",
    linewidth=0.6,
    ax=ax,
)
limit = max(ml["hot_score"].max(), ml["potential_score"].max()) + 5
ax.plot([0, limit], [0, limit], ls="--", color="0.5", lw=1, label="hot = potential")
ax.set_title("综合热度分与潜力分关系", fontsize=12.5, pad=10)
ax.set_xlabel("综合热度分 hot_score")
ax.set_ylabel("潜力分 potential_score")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
save(fig, "fig8_hot_vs_potential.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
sns.histplot(dm["content_len"].clip(upper=50), bins=30, kde=True, color="#C44E52", ax=axes[0])
axes[0].set_title("弹幕文本长度分布")
axes[0].set_xlabel("弹幕字符数")
axes[0].set_ylabel("弹幕条数")
sns.histplot(dm["progress_sec"], bins=40, color="#8172B3", ax=axes[1])
axes[1].set_title("弹幕出现进度分布")
axes[1].set_xlabel("视频进度（秒）")
axes[1].set_ylabel("弹幕条数")
fig.suptitle("弹幕事件文本长度与时间进度分布", fontsize=13)
fig.tight_layout()
save(fig, "fig7_danmaku.png")
