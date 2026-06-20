# -*- coding: utf-8 -*-
"""数据科学导论课程报告——监督学习补充实验。

在湖仓 Gold 层之外，按照课程知识点（线性/正则化回归、逻辑回归、KNN、
决策树、朴素贝叶斯、模型评估与交叉验证）对 B 站 AI 主题视频数据做一套
可复现的有监督学习实验，输出真实指标与图表，供 LaTeX 报告引用。
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

try:  # 让中文与 R² 等字符在 GBK 控制台下也能打印
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split, cross_val_score, KFold, StratifiedKFold, validation_curve,
)
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingClassifier, HistGradientBoostingClassifier,
)
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, silhouette_score,
    calinski_harabasz_score, davies_bouldin_score,
)
from scipy.sparse import hstack

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
VIDEO_CANDIDATES = [
    ROOT / "bilibili-scrapper" / "bilibili_output" / "ai-topic" / "videos.csv",
    ROOT / "data" / "videos.csv",
]
DEMO_VIDEOS = ROOT / "notebook_demo_output" / "ml_mining_demo.csv"

RANDOM_STATE = 42
metrics: dict[str, object] = {}


def load_videos() -> pd.DataFrame:
    source = next((p for p in VIDEO_CANDIDATES if p.exists()), DEMO_VIDEOS)
    print("数据源:", source)
    df = pd.read_csv(source, encoding="utf-8-sig", low_memory=False)
    if "detail_status" in df.columns:
        df = df[df["detail_status"] == "success"].copy()
    count_cols = ["view_count", "danmaku_count", "reply_count", "like_count",
                  "coin_count", "favorite_count", "share_count", "search_hit_count"]
    for c in count_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).clip(lower=0)
    df = df[df["view_count"] > 0].copy()
    # 派生特征
    df["total_interaction_count"] = df[["danmaku_count", "reply_count", "like_count",
                                        "coin_count", "favorite_count", "share_count"]].sum(axis=1)
    safe_view = df["view_count"].clip(lower=1)
    df["interaction_per_10k_views"] = df["total_interaction_count"] / safe_view * 10000
    df["like_rate"] = df["like_count"] / safe_view
    df["coin_rate"] = df["coin_count"] / safe_view
    df["favorite_rate"] = df["favorite_count"] / safe_view
    df["reply_rate"] = df["reply_count"] / safe_view
    df["danmaku_rate"] = df["danmaku_count"] / safe_view
    df["title_len"] = df["title"].fillna("").astype(str).str.len()
    df["description_len"] = df["description"].fillna("").astype(str).str.len()
    # pages
    def n_pages(x):
        try:
            return len(json.loads(x)) if isinstance(x, str) and x.strip() else 1
        except Exception:
            return 1
    df["page_count"] = df.get("pages_json", "").apply(n_pages)
    if "query_keywords" in df.columns:
        query_series = df["query_keywords"]
    elif "query_keyword" in df.columns:
        query_series = df["query_keyword"]
    else:
        query_series = pd.Series("", index=df.index)
    df["query_keyword_count"] = query_series.fillna("").astype(str).apply(
        lambda s: max(1, len([t for t in s.replace("，", ";").split(";") if t.strip()])))
    for c in ["view_count", "danmaku_count", "reply_count", "like_count",
              "coin_count", "favorite_count", "share_count", "total_interaction_count"]:
        df[f"log_{c}"] = np.log1p(df[c])
    return df


# ----------------------------------------------------------------------------
# 描述性统计 / EDA 图
# ----------------------------------------------------------------------------
def eda(df: pd.DataFrame) -> None:
    metrics["n_videos"] = int(len(df))
    desc = df[["view_count", "like_count", "coin_count", "favorite_count",
               "reply_count", "danmaku_count", "share_count",
               "interaction_per_10k_views"]].describe(
        percentiles=[.25, .5, .75, .9, .99]).round(2)
    desc.to_csv(HERE / "describe.csv", encoding="utf-8-sig")
    metrics["view_median"] = float(df["view_count"].median())
    metrics["view_mean"] = float(df["view_count"].mean())
    metrics["view_max"] = float(df["view_count"].max())
    metrics["view_p99"] = float(df["view_count"].quantile(0.99))

    # 播放量分布：原始 vs log
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(df["view_count"], bins=60, color="#fb7299")
    ax[0].set_title("播放量原始分布（右偏长尾）")
    ax[0].set_xlabel("view_count"); ax[0].set_ylabel("视频数")
    ax[0].ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
    ax[1].hist(df["log_view_count"], bins=60, color="#00a1d6")
    ax[1].set_title("播放量 log1p 变换后分布（近似对称）")
    ax[1].set_xlabel("log1p(view_count)"); ax[1].set_ylabel("视频数")
    fig.tight_layout(); fig.savefig(FIG / "view_distribution.png"); plt.close(fig)

    # 箱线图（log 尺度计数特征）
    box_cols = ["log_view_count", "log_like_count", "log_coin_count",
                "log_favorite_count", "log_reply_count", "log_danmaku_count",
                "log_share_count"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.boxplot([df[c] for c in box_cols],
               tick_labels=["播放", "点赞", "投币", "收藏", "评论", "弹幕", "分享"],
               showfliers=True)
    ax.set_title("各计数指标 log1p 后的箱线图")
    ax.set_ylabel("log1p(count)")
    fig.tight_layout(); fig.savefig(FIG / "boxplot.png"); plt.close(fig)

    # 相关系数热力图（Spearman，长尾非正态）
    corr_cols = ["view_count", "like_count", "coin_count", "favorite_count",
                 "reply_count", "danmaku_count", "share_count"]
    corr = df[corr_cols].corr(method="spearman")
    labels = ["播放", "点赞", "投币", "收藏", "评论", "弹幕", "分享"]
    n = len(labels)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        "bili", ["#f3f8fb", "#bfe3f2", "#5ec8e8", "#00a1d6", "#fb7299"])
    cmap.set_bad("white")
    # 仅展示下三角，避免上三角冗余；按数据实际范围着色，让差异更清晰
    mask = np.triu(np.ones_like(corr.values, dtype=bool), k=1)
    masked = np.ma.masked_array(corr.values, mask=mask)
    offdiag = corr.values[~np.eye(n, dtype=bool)]
    vmin = max(0.0, np.floor(offdiag.min() * 20) / 20)
    mid = (vmin + 1.0) / 2
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(masked, cmap=cmap, vmin=vmin, vmax=1.0)
    ax.set_xticks(range(n)); ax.set_xticklabels(labels)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels)
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.5)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(n):
        for j in range(n):
            if not mask[i, j]:
                v = corr.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v >= mid else "#16384a", fontsize=9.5)
    ax.set_title("互动指标 Spearman 相关系数矩阵（下三角）")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(FIG / "corr_heatmap.png"); plt.close(fig)
    metrics["corr_like_coin"] = float(corr.loc["like_count", "coin_count"])
    metrics["corr_view_like"] = float(corr.loc["view_count", "like_count"])


def vif_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """方差膨胀系数：用 R^2 反推 VIF=1/(1-R^2)。"""
    X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(0).values
    rows = []
    for i, c in enumerate(cols):
        y = X[:, i]
        Xo = np.delete(X, i, axis=1)
        r2 = LinearRegression().fit(Xo, y).score(Xo, y)
        vif = np.inf if r2 >= 1 else 1.0 / (1.0 - r2)
        rows.append({"feature": c, "VIF": round(float(vif), 2)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 任务一：回归——用互动指标预测播放量
# ----------------------------------------------------------------------------
def regression(df: pd.DataFrame) -> None:
    feats = ["log_like_count", "log_coin_count", "log_favorite_count",
             "log_reply_count", "log_danmaku_count", "log_share_count",
             "title_len", "page_count"]
    X = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = df["log_view_count"].values

    vif = vif_table(df, ["log_like_count", "log_coin_count", "log_favorite_count",
                         "log_reply_count", "log_danmaku_count", "log_share_count"])
    vif.to_csv(HERE / "vif.csv", index=False, encoding="utf-8-sig")
    metrics["vif_max"] = float(vif["VIF"].max())

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=RANDOM_STATE)
    models = {
        "线性回归": Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]),
        "岭回归(L2)": Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))]),
        "Lasso(L1)": Pipeline([("sc", StandardScaler()), ("m", Lasso(alpha=0.01))]),
        "随机森林": RandomForestRegressor(n_estimators=300, max_depth=14,
                                       random_state=RANDOM_STATE, n_jobs=-1),
    }
    rows = []
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    preds = {}
    for name, model in models.items():
        model.fit(Xtr, ytr)
        yp = model.predict(Xte)
        preds[name] = yp
        cv_r2 = cross_val_score(model, X, y, cv=kf, scoring="r2")
        rows.append({
            "model": name,
            "R2_test": round(r2_score(yte, yp), 4),
            "RMSE_test": round(float(np.sqrt(mean_squared_error(yte, yp))), 4),
            "MAE_test": round(mean_absolute_error(yte, yp), 4),
            "R2_cv_mean": round(cv_r2.mean(), 4),
            "R2_cv_std": round(cv_r2.std(), 4),
        })
    reg = pd.DataFrame(rows)
    reg.to_csv(HERE / "regression_metrics.csv", index=False, encoding="utf-8-sig")
    metrics["regression"] = reg.to_dict("records")
    print("\n=== 回归结果 ===\n", reg.to_string(index=False))
    print("\nVIF:\n", vif.to_string(index=False))

    # 岭回归系数
    ridge = models["岭回归(L2)"]
    coef = ridge.named_steps["m"].coef_
    coef_df = pd.DataFrame({"feature": feats, "coef": coef}).sort_values("coef")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(coef_df["feature"], coef_df["coef"], color="#00a1d6")
    ax.set_title("岭回归标准化系数（对 log 播放量的影响）")
    ax.axvline(0, color="grey", lw=0.8)
    fig.tight_layout(); fig.savefig(FIG / "ridge_coef.png"); plt.close(fig)

    # 预测 vs 实际（岭回归）
    yp = ridge.predict(Xte)
    fig, ax = plt.subplots(figsize=(5.5, 5.2))
    ax.scatter(yte, yp, alpha=0.25, s=10, color="#fb7299")
    lim = [min(yte.min(), yp.min()), max(yte.max(), yp.max())]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("真实 log1p(view_count)")
    ax.set_ylabel("预测 log1p(view_count)")
    ax.set_title(f"岭回归预测 vs 实际（测试集 R²={r2_score(yte, yp):.3f}）")
    fig.tight_layout(); fig.savefig(FIG / "reg_pred_vs_true.png"); plt.close(fig)

    # 岭迹图：不同 alpha 下系数路径
    alphas = np.logspace(-2, 3, 30)
    Xs = StandardScaler().fit_transform(X)
    paths = []
    for a in alphas:
        paths.append(Ridge(alpha=a).fit(Xs, y).coef_)
    paths = np.array(paths)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for j, f in enumerate(feats):
        ax.plot(alphas, paths[:, j], label=f)
    ax.set_xscale("log"); ax.set_xlabel("alpha (正则强度)")
    ax.set_ylabel("标准化系数"); ax.set_title("岭迹图：系数随正则强度的变化")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "ridge_trace.png"); plt.close(fig)


# ----------------------------------------------------------------------------
# 任务二：分类——用归一化质量特征预测视频是否“高播放”
# ----------------------------------------------------------------------------
def classification(df: pd.DataFrame) -> None:
    thr = df["view_count"].quantile(0.75)
    df = df.copy()
    df["is_popular"] = (df["view_count"] >= thr).astype(int)
    metrics["popular_threshold"] = float(thr)
    metrics["popular_ratio"] = float(df["is_popular"].mean())

    feats = ["like_rate", "coin_rate", "favorite_rate", "reply_rate",
             "danmaku_rate", "interaction_per_10k_views",
             "title_len", "description_len", "page_count",
             "query_keyword_count", "search_hit_count"]
    X = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = df["is_popular"].values

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y)

    models = {
        "逻辑回归": Pipeline([("sc", StandardScaler()),
                          ("m", LogisticRegression(max_iter=2000))]),
        "KNN(k=15)": Pipeline([("sc", StandardScaler()),
                              ("m", KNeighborsClassifier(n_neighbors=15))]),
        "决策树": DecisionTreeClassifier(max_depth=6, min_samples_leaf=30,
                                      random_state=RANDOM_STATE),
        "高斯朴素贝叶斯": Pipeline([("sc", StandardScaler()), ("m", GaussianNB())]),
        "随机森林": RandomForestClassifier(n_estimators=400, max_depth=16,
                                       random_state=RANDOM_STATE, n_jobs=-1),
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    roc_data = {}
    for name, model in models.items():
        model.fit(Xtr, ytr)
        yp = model.predict(Xte)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(Xte)[:, 1]
        else:
            proba = model.decision_function(Xte)
        auc = roc_auc_score(yte, proba)
        fpr, tpr, _ = roc_curve(yte, proba)
        roc_data[name] = (fpr, tpr, auc)
        cv_f1 = cross_val_score(model, X, y, cv=skf, scoring="f1")
        rows.append({
            "model": name,
            "accuracy": round(accuracy_score(yte, yp), 4),
            "precision": round(precision_score(yte, yp), 4),
            "recall": round(recall_score(yte, yp), 4),
            "f1": round(f1_score(yte, yp), 4),
            "auc": round(auc, 4),
            "f1_cv_mean": round(cv_f1.mean(), 4),
            "f1_cv_std": round(cv_f1.std(), 4),
        })
    clf = pd.DataFrame(rows)
    clf.to_csv(HERE / "classification_metrics.csv", index=False, encoding="utf-8-sig")
    metrics["classification"] = clf.to_dict("records")
    print("\n=== 分类结果 ===\n", clf.to_string(index=False))

    # ROC 曲线
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name, (fpr, tpr, auc) in roc_data.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="随机猜测")
    ax.set_xlabel("假正率 FPR"); ax.set_ylabel("真正率 TPR")
    ax.set_title("高播放视频识别 ROC 曲线")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "roc_curve.png"); plt.close(fig)

    # 最优模型混淆矩阵（按 AUC 选）
    best = max(roc_data, key=lambda k: roc_data[k][2])
    metrics["best_classifier"] = best
    yp = models[best].predict(Xte)
    cm = confusion_matrix(yte, yp)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["普通", "高播放"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["普通", "高播放"])
    ax.set_xlabel("预测"); ax.set_ylabel("真实")
    ax.set_title(f"混淆矩阵（{best}）")
    fig.tight_layout(); fig.savefig(FIG / "confusion_matrix.png"); plt.close(fig)

    # 随机森林特征重要性
    rf = models["随机森林"]
    imp = pd.DataFrame({"feature": feats, "importance": rf.feature_importances_}
                       ).sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(imp["feature"], imp["importance"], color="#fb7299")
    ax.set_title("随机森林特征重要性（高播放视频识别）")
    fig.tight_layout(); fig.savefig(FIG / "rf_importance.png"); plt.close(fig)


# ----------------------------------------------------------------------------
# 任务三：聚类——KMeans + 肘部法 + 轮廓系数
# ----------------------------------------------------------------------------
def clustering(df: pd.DataFrame) -> None:
    feats = ["log_view_count", "log_like_count", "log_coin_count",
             "log_favorite_count", "log_reply_count", "log_danmaku_count",
             "interaction_per_10k_views", "like_rate", "coin_rate", "favorite_rate"]
    X = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0)
    Xs = StandardScaler().fit_transform(X)

    ks = range(2, 9)
    inertias, sils = [], []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(Xs)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(Xs, km.labels_, sample_size=3000,
                                     random_state=RANDOM_STATE))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(list(ks), inertias, "o-", color="#00a1d6")
    ax[0].set_title("肘部法（簇内平方和）"); ax[0].set_xlabel("k"); ax[0].set_ylabel("inertia")
    ax[1].plot(list(ks), sils, "o-", color="#fb7299")
    ax[1].set_title("轮廓系数"); ax[1].set_xlabel("k"); ax[1].set_ylabel("silhouette")
    fig.tight_layout(); fig.savefig(FIG / "kmeans_select_k.png"); plt.close(fig)

    k = 4
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(Xs)
    df = df.copy(); df["cluster"] = km.labels_
    metrics["kmeans_k"] = k
    metrics["kmeans_silhouette"] = round(float(silhouette_score(
        Xs, km.labels_, sample_size=3000, random_state=RANDOM_STATE)), 4)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=km.labels_, cmap="tab10",
                    s=8, alpha=0.5)
    ax.set_title(f"KMeans 视频聚类（k={k}，PCA 二维投影）")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    fig.colorbar(sc, fraction=0.046, pad=0.04, label="cluster")
    fig.tight_layout(); fig.savefig(FIG / "kmeans_pca.png"); plt.close(fig)

    prof = df.groupby("cluster").agg(
        视频数=("bvid", "count"),
        播放中位数=("view_count", "median"),
        每万播放互动=("interaction_per_10k_views", "median"),
        点赞率=("like_rate", "median"),
        弹幕中位数=("danmaku_count", "median"),
    ).round(2)
    prof.to_csv(HERE / "cluster_profile.csv", encoding="utf-8-sig")
    print("\n=== 聚类画像 ===\n", prof.to_string())


# ----------------------------------------------------------------------------
# 共用特征构造（供交叉验证与灵敏度分析复用）
# ----------------------------------------------------------------------------
REG_FEATS = ["log_like_count", "log_coin_count", "log_favorite_count",
             "log_reply_count", "log_danmaku_count", "log_share_count",
             "title_len", "page_count"]
CLF_FEATS = ["like_rate", "coin_rate", "favorite_rate", "reply_rate",
             "danmaku_rate", "interaction_per_10k_views",
             "title_len", "description_len", "page_count",
             "query_keyword_count", "search_hit_count"]


def reg_xy(df: pd.DataFrame):
    X = df[REG_FEATS].replace([np.inf, -np.inf], np.nan).fillna(0)
    return X, df["log_view_count"].values


def clf_xy(df: pd.DataFrame, q: float = 0.75):
    X = df[CLF_FEATS].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = (df["view_count"] >= df["view_count"].quantile(q)).astype(int).values
    return X, y


def reg_models():
    return {
        "线性回归": Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]),
        "岭回归": Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))]),
        "Lasso": Pipeline([("sc", StandardScaler()), ("m", Lasso(alpha=0.01))]),
        "随机森林": RandomForestRegressor(n_estimators=300, max_depth=14,
                                       random_state=RANDOM_STATE, n_jobs=-1),
    }


def clf_models():
    return {
        "逻辑回归": Pipeline([("sc", StandardScaler()),
                          ("m", LogisticRegression(max_iter=2000))]),
        "KNN": Pipeline([("sc", StandardScaler()),
                        ("m", KNeighborsClassifier(n_neighbors=15))]),
        "决策树": DecisionTreeClassifier(max_depth=6, min_samples_leaf=30,
                                      random_state=RANDOM_STATE),
        "朴素贝叶斯": Pipeline([("sc", StandardScaler()), ("m", GaussianNB())]),
        "随机森林": RandomForestClassifier(n_estimators=400, max_depth=16,
                                       random_state=RANDOM_STATE, n_jobs=-1),
    }


# ----------------------------------------------------------------------------
# K 折交叉验证分析：不同 k、逐折稳定性
# ----------------------------------------------------------------------------
def cv_analysis(df: pd.DataFrame) -> None:
    Xr, yr = reg_xy(df)
    Xc, yc = clf_xy(df)

    # (1) 不同折数 k 的对比（k=3/5/10）
    ks = [3, 5, 10]
    reg_rows, clf_rows = [], []
    for name, model in reg_models().items():
        row = {"model": name}
        for k in ks:
            s = cross_val_score(model, Xr, yr, cv=KFold(k, shuffle=True, random_state=RANDOM_STATE),
                                scoring="r2")
            row[f"k{k}"] = f"{s.mean():.4f}±{s.std():.4f}"
        reg_rows.append(row)
    for name, model in clf_models().items():
        row = {"model": name}
        for k in ks:
            s = cross_val_score(model, Xc, yc, cv=StratifiedKFold(k, shuffle=True, random_state=RANDOM_STATE),
                                scoring="roc_auc")
            row[f"k{k}"] = f"{s.mean():.4f}±{s.std():.4f}"
        clf_rows.append(row)
    pd.DataFrame(reg_rows).to_csv(HERE / "cv_kfold_regression.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(clf_rows).to_csv(HERE / "cv_kfold_classification.csv", index=False, encoding="utf-8-sig")
    metrics["cv_kfold_regression"] = reg_rows
    metrics["cv_kfold_classification"] = clf_rows
    print("\n=== K 折(R²,回归) ===\n", pd.DataFrame(reg_rows).to_string(index=False))
    print("\n=== K 折(AUC,分类) ===\n", pd.DataFrame(clf_rows).to_string(index=False))

    # (2) 10 折逐折得分箱线图（稳定性）
    reg_fold = {name: cross_val_score(m, Xr, yr, cv=KFold(10, shuffle=True, random_state=RANDOM_STATE),
                                      scoring="r2")
                for name, m in reg_models().items()}
    clf_fold = {name: cross_val_score(m, Xc, yc, cv=StratifiedKFold(10, shuffle=True, random_state=RANDOM_STATE),
                                      scoring="roc_auc")
                for name, m in clf_models().items()}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].boxplot(list(reg_fold.values()), tick_labels=list(reg_fold.keys()), showmeans=True)
    ax[0].set_title("回归模型 10 折逐折 R²"); ax[0].set_ylabel("R²")
    ax[0].tick_params(axis="x", rotation=20)
    ax[1].boxplot(list(clf_fold.values()), tick_labels=list(clf_fold.keys()), showmeans=True)
    ax[1].set_title("分类模型 10 折逐折 AUC"); ax[1].set_ylabel("AUC")
    ax[1].tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(FIG / "cv_fold_box.png"); plt.close(fig)


# ----------------------------------------------------------------------------
# 灵敏度分析：超参数验证曲线 + 决策阈值灵敏度
# ----------------------------------------------------------------------------
def sensitivity_analysis(df: pd.DataFrame) -> None:
    Xr, yr = reg_xy(df)
    Xc, yc = clf_xy(df)
    kf = KFold(5, shuffle=True, random_state=RANDOM_STATE)
    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # (a) 岭回归正则强度 alpha 对 R² 的灵敏度
    alphas = np.logspace(-2, 4, 12)
    ridge_pipe = Pipeline([("sc", StandardScaler()), ("m", Ridge())])
    tr, va = validation_curve(ridge_pipe, Xr, yr, param_name="m__alpha",
                              param_range=alphas, cv=kf, scoring="r2", n_jobs=-1)
    ax = axes[0, 0]
    ax.plot(alphas, tr.mean(1), "o-", label="训练集")
    ax.plot(alphas, va.mean(1), "s-", label="交叉验证")
    ax.fill_between(alphas, va.mean(1) - va.std(1), va.mean(1) + va.std(1), alpha=0.15)
    ax.set_xscale("log"); ax.set_xlabel("岭回归 alpha"); ax.set_ylabel("R²")
    ax.set_title("(a) 岭回归正则强度灵敏度"); ax.legend()

    # (b) KNN 邻居数 k 对 F1 / AUC 的灵敏度
    ks = [1, 3, 5, 9, 15, 25, 41, 61, 91]
    knn_pipe = Pipeline([("sc", StandardScaler()), ("m", KNeighborsClassifier())])
    f1_tr, f1_va = validation_curve(knn_pipe, Xc, yc, param_name="m__n_neighbors",
                                    param_range=ks, cv=skf, scoring="f1", n_jobs=-1)
    auc_tr, auc_va = validation_curve(knn_pipe, Xc, yc, param_name="m__n_neighbors",
                                      param_range=ks, cv=skf, scoring="roc_auc", n_jobs=-1)
    ax = axes[0, 1]
    ax.plot(ks, f1_va.mean(1), "o-", label="F1 (CV)")
    ax.plot(ks, auc_va.mean(1), "s-", label="AUC (CV)")
    ax.set_xlabel("KNN 邻居数 k"); ax.set_ylabel("得分")
    ax.set_title("(b) KNN 邻居数灵敏度"); ax.legend()

    # (c) 决策树最大深度：训练 vs 交叉验证（偏差-方差）
    depths = list(range(1, 17))
    tree = DecisionTreeClassifier(min_samples_leaf=30, random_state=RANDOM_STATE)
    dt_tr, dt_va = validation_curve(tree, Xc, yc, param_name="max_depth",
                                    param_range=depths, cv=skf, scoring="f1", n_jobs=-1)
    ax = axes[1, 0]
    ax.plot(depths, dt_tr.mean(1), "o-", label="训练集 F1")
    ax.plot(depths, dt_va.mean(1), "s-", label="交叉验证 F1")
    ax.set_xlabel("决策树最大深度"); ax.set_ylabel("F1")
    ax.set_title("(c) 决策树深度：偏差-方差权衡"); ax.legend()

    # (d) 随机森林树数量对 F1 的灵敏度
    n_trees = [25, 50, 100, 200, 400, 600]
    rf = RandomForestClassifier(max_depth=16, random_state=RANDOM_STATE, n_jobs=-1)
    rf_tr, rf_va = validation_curve(rf, Xc, yc, param_name="n_estimators",
                                    param_range=n_trees, cv=skf, scoring="f1", n_jobs=-1)
    ax = axes[1, 1]
    ax.plot(n_trees, rf_va.mean(1), "o-", color="#fb7299", label="F1 (CV)")
    ax.fill_between(n_trees, rf_va.mean(1) - rf_va.std(1), rf_va.mean(1) + rf_va.std(1),
                    alpha=0.15, color="#fb7299")
    ax.set_xlabel("随机森林树数量"); ax.set_ylabel("F1")
    ax.set_title("(d) 随机森林树数量灵敏度"); ax.legend()

    fig.tight_layout(); fig.savefig(FIG / "sensitivity_curves.png"); plt.close(fig)

    # (e) 决策阈值（正类定义分位数）灵敏度
    qs = [0.70, 0.75, 0.80, 0.85, 0.90]
    rows = []
    for q in qs:
        Xq, yq = clf_xy(df, q)
        Xtr, Xte, ytr, yte = train_test_split(
            Xq, yq, test_size=0.3, random_state=RANDOM_STATE, stratify=yq)
        m = RandomForestClassifier(n_estimators=400, max_depth=16,
                                   random_state=RANDOM_STATE, n_jobs=-1).fit(Xtr, ytr)
        yp = m.predict(Xte); proba = m.predict_proba(Xte)[:, 1]
        rows.append({"quantile": q, "positive_ratio": round(float(yq.mean()), 4),
                     "accuracy": round(accuracy_score(yte, yp), 4),
                     "precision": round(precision_score(yte, yp), 4),
                     "recall": round(recall_score(yte, yp), 4),
                     "f1": round(f1_score(yte, yp), 4),
                     "auc": round(roc_auc_score(yte, proba), 4)})
    thr = pd.DataFrame(rows)
    thr.to_csv(HERE / "threshold_sensitivity.csv", index=False, encoding="utf-8-sig")
    metrics["threshold_sensitivity"] = rows
    print("\n=== 阈值灵敏度(随机森林) ===\n", thr.to_string(index=False))
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for col, mk in [("accuracy", "o"), ("precision", "s"), ("recall", "^"),
                    ("f1", "d"), ("auc", "x")]:
        ax.plot(thr["quantile"], thr[col], mk + "-", label=col)
    ax.set_xlabel("高播放正类阈值（播放量分位数）"); ax.set_ylabel("得分")
    ax.set_title("决策阈值灵敏度（随机森林）"); ax.legend(ncol=3, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "threshold_sensitivity.png"); plt.close(fig)


# ----------------------------------------------------------------------------
# 增强实验一：多重共线性处理与 Elastic Net 对比
# ----------------------------------------------------------------------------
def multicollinearity_protocol(df: pd.DataFrame) -> None:
    X_all = df[REG_FEATS].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = df["log_view_count"].values
    vif = pd.read_csv(HERE / "vif.csv")
    low_vif_count_feats = vif.loc[vif["VIF"] <= 10, "feature"].tolist()
    selected_feats = low_vif_count_feats + ["title_len", "page_count"]
    if len(selected_feats) < 3:
        selected_feats = ["log_reply_count", "log_danmaku_count", "log_share_count",
                          "title_len", "page_count"]
    X_vif = df[selected_feats].replace([np.inf, -np.inf], np.nan).fillna(0)

    Xtr_all, Xte_all, ytr, yte = train_test_split(
        X_all, y, test_size=0.3, random_state=RANDOM_STATE)
    Xtr_vif, Xte_vif, _, _ = train_test_split(
        X_vif, y, test_size=0.3, random_state=RANDOM_STATE)
    kf = KFold(5, shuffle=True, random_state=RANDOM_STATE)
    models = [
        ("线性回归(全特征)", X_all, Xtr_all, Xte_all,
         Pipeline([("sc", StandardScaler()), ("m", LinearRegression())])),
        ("线性回归(VIF<=10)", X_vif, Xtr_vif, Xte_vif,
         Pipeline([("sc", StandardScaler()), ("m", LinearRegression())])),
        ("Ridge(L2)", X_all, Xtr_all, Xte_all,
         Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))])),
        ("Lasso(L1)", X_all, Xtr_all, Xte_all,
         Pipeline([("sc", StandardScaler()), ("m", Lasso(alpha=0.01))])),
        ("Elastic Net", X_all, Xtr_all, Xte_all,
         Pipeline([("sc", StandardScaler()), ("m", ElasticNet(alpha=0.01, l1_ratio=0.5))])),
    ]
    rows = []
    for name, X_src, Xtr, Xte, model in models:
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        cv = cross_val_score(model, X_src, y, cv=kf, scoring="r2")
        rows.append({
            "model": name,
            "features": ",".join(X_src.columns),
            "R2_test": round(r2_score(yte, pred), 4),
            "RMSE_test": round(float(np.sqrt(mean_squared_error(yte, pred))), 4),
            "MAE_test": round(mean_absolute_error(yte, pred), 4),
            "R2_cv_mean": round(cv.mean(), 4),
            "R2_cv_std": round(cv.std(), 4),
        })
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "multicollinearity_protocol.csv", index=False, encoding="utf-8-sig")
    metrics["multicollinearity_protocol"] = out.to_dict("records")

    alphas = np.logspace(-4, 0, 40)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_all)
    coef_rows = []
    for alpha in alphas:
        lasso = Lasso(alpha=alpha, max_iter=5000).fit(Xs, y)
        coef_rows.append(lasso.coef_)
    coef_path = np.array(coef_rows)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for j, feat in enumerate(REG_FEATS):
        ax.plot(alphas, coef_path[:, j], label=feat)
    ax.set_xscale("log")
    ax.set_xlabel("Lasso alpha")
    ax.set_ylabel("标准化系数")
    ax.set_title("Lasso 系数路径：正则化与自动特征选择")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "lasso_coef_path.png"); plt.close(fig)
    print("\n=== 多重共线性处理 ===\n", out.to_string(index=False))


def _classification_row(name: str, y_true, y_pred, proba) -> dict[str, object]:
    return {
        "model": name,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred), 4),
        "auc": round(roc_auc_score(y_true, proba), 4),
    }


def simple_smote(X: np.ndarray, y: np.ndarray, random_state: int = RANDOM_STATE) -> tuple[np.ndarray, np.ndarray]:
    """A small SMOTE implementation for numeric, already-scaled features."""
    rng = np.random.default_rng(random_state)
    minority = 1 if (y == 1).sum() < (y == 0).sum() else 0
    majority = 1 - minority
    X_min = X[y == minority]
    X_maj = X[y == majority]
    n_new = len(X_maj) - len(X_min)
    if n_new <= 0 or len(X_min) < 2:
        return X, y
    k = min(6, len(X_min))
    nn = NearestNeighbors(n_neighbors=k).fit(X_min)
    neigh = nn.kneighbors(X_min, return_distance=False)
    synth = []
    for _ in range(n_new):
        i = rng.integers(0, len(X_min))
        choices = neigh[i][1:] if len(neigh[i]) > 1 else neigh[i]
        j = rng.choice(choices)
        gap = rng.random()
        synth.append(X_min[i] + gap * (X_min[j] - X_min[i]))
    X_syn = np.vstack([X, np.asarray(synth)])
    y_syn = np.concatenate([y, np.full(n_new, minority)])
    return X_syn, y_syn


# ----------------------------------------------------------------------------
# 增强实验二：类别不平衡处理
# ----------------------------------------------------------------------------
def imbalance_protocol(df: pd.DataFrame) -> None:
    X, y = clf_xy(df, q=0.75)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y)
    rows = []
    base = RandomForestClassifier(n_estimators=400, max_depth=16,
                                  random_state=RANDOM_STATE, n_jobs=-1)
    base.fit(Xtr, ytr)
    rows.append(_classification_row("随机森林(基线)", yte, base.predict(Xte),
                                    base.predict_proba(Xte)[:, 1]))

    lr_bal = Pipeline([("sc", StandardScaler()),
                       ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))])
    lr_bal.fit(Xtr, ytr)
    rows.append(_classification_row("逻辑回归(class_weight)", yte, lr_bal.predict(Xte),
                                    lr_bal.predict_proba(Xte)[:, 1]))

    rf_bal = RandomForestClassifier(n_estimators=400, max_depth=16,
                                    class_weight="balanced",
                                    random_state=RANDOM_STATE, n_jobs=-1)
    rf_bal.fit(Xtr, ytr)
    rows.append(_classification_row("随机森林(class_weight)", yte, rf_bal.predict(Xte),
                                    rf_bal.predict_proba(Xte)[:, 1]))

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)
    Xtr_smote, ytr_smote = simple_smote(Xtr_s, ytr)
    lr_smote = LogisticRegression(max_iter=2000)
    lr_smote.fit(Xtr_smote, ytr_smote)
    rows.append(_classification_row("逻辑回归(SMOTE)", yte, lr_smote.predict(Xte_s),
                                    lr_smote.predict_proba(Xte_s)[:, 1]))
    rf_smote = RandomForestClassifier(n_estimators=400, max_depth=16,
                                      random_state=RANDOM_STATE, n_jobs=-1)
    rf_smote.fit(Xtr_smote, ytr_smote)
    rows.append(_classification_row("随机森林(SMOTE)", yte, rf_smote.predict(Xte_s),
                                    rf_smote.predict_proba(Xte_s)[:, 1]))

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "imbalance_strategy_metrics.csv", index=False, encoding="utf-8-sig")
    metrics["imbalance_strategy_metrics"] = out.to_dict("records")
    print("\n=== 类别不平衡处理 ===\n", out.to_string(index=False))


# ----------------------------------------------------------------------------
# 增强实验三：KMeans、DBSCAN、层次聚类客观对比
# ----------------------------------------------------------------------------
def clustering_protocol(df: pd.DataFrame) -> None:
    feats = ["log_view_count", "log_like_count", "log_coin_count",
             "log_favorite_count", "log_reply_count", "log_danmaku_count",
             "interaction_per_10k_views", "like_rate", "coin_rate", "favorite_rate"]
    X = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0)
    Xs = StandardScaler().fit_transform(X)
    if len(Xs) > 4000:
        rng = np.random.default_rng(RANDOM_STATE)
        idx = rng.choice(len(Xs), size=4000, replace=False)
        Xe = Xs[idx]
    else:
        Xe = Xs

    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(Xe)
        rows.append({
            "model": f"KMeans(k={k})",
            "clusters": k,
            "noise_ratio": 0.0,
            "silhouette": round(silhouette_score(Xe, km.labels_), 4),
            "calinski_harabasz": round(calinski_harabasz_score(Xe, km.labels_), 2),
            "davies_bouldin": round(davies_bouldin_score(Xe, km.labels_), 4),
        })
        ag = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Xe)
        rows.append({
            "model": f"层次聚类(k={k})",
            "clusters": k,
            "noise_ratio": 0.0,
            "silhouette": round(silhouette_score(Xe, ag.labels_), 4),
            "calinski_harabasz": round(calinski_harabasz_score(Xe, ag.labels_), 2),
            "davies_bouldin": round(davies_bouldin_score(Xe, ag.labels_), 4),
        })
    for eps in [0.8, 1.0, 1.2, 1.5, 2.0]:
        db = DBSCAN(eps=eps, min_samples=15).fit(Xe)
        labels = db.labels_
        valid = labels != -1
        n_clusters = len(set(labels[valid]))
        if n_clusters >= 2 and valid.sum() > 50:
            sil = silhouette_score(Xe[valid], labels[valid])
            ch = calinski_harabasz_score(Xe[valid], labels[valid])
            dbi = davies_bouldin_score(Xe[valid], labels[valid])
        else:
            sil, ch, dbi = np.nan, np.nan, np.nan
        rows.append({
            "model": f"DBSCAN(eps={eps})",
            "clusters": int(n_clusters),
            "noise_ratio": round(float((labels == -1).mean()), 4),
            "silhouette": round(float(sil), 4) if np.isfinite(sil) else np.nan,
            "calinski_harabasz": round(float(ch), 2) if np.isfinite(ch) else np.nan,
            "davies_bouldin": round(float(dbi), 4) if np.isfinite(dbi) else np.nan,
        })

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "clustering_model_comparison.csv", index=False, encoding="utf-8-sig")
    metrics["clustering_model_comparison"] = out.to_dict("records")

    plot_df = out[out["model"].str.contains("KMeans|层次聚类")].copy()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for prefix, color in [("KMeans", "#00a1d6"), ("层次聚类", "#fb7299")]:
        sub = plot_df[plot_df["model"].str.startswith(prefix)]
        ax.plot(sub["clusters"], sub["silhouette"], "o-", label=prefix, color=color)
    ax.axhline(0.39, ls="--", lw=1, color="grey", label="0.39 参考线")
    ax.set_xlabel("簇数 k")
    ax.set_ylabel("silhouette")
    ax.set_title("KMeans 与层次聚类的轮廓系数对比")
    ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "clustering_model_compare.png"); plt.close(fig)
    print("\n=== 聚类模型对比 ===\n", out.to_string(index=False))


# ----------------------------------------------------------------------------
# 增强实验四：树模型与集成方法、剪枝控制
# ----------------------------------------------------------------------------
def ensemble_protocol(df: pd.DataFrame) -> None:
    X, y = clf_xy(df, q=0.75)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y)
    models = {
        "浅层决策树(max_depth=4)": DecisionTreeClassifier(max_depth=4, min_samples_leaf=50,
                                                     random_state=RANDOM_STATE),
        "剪枝决策树(max_depth=6)": DecisionTreeClassifier(max_depth=6, min_samples_leaf=30,
                                                     random_state=RANDOM_STATE),
        "随机森林": RandomForestClassifier(n_estimators=400, max_depth=16,
                                      min_samples_leaf=2,
                                      random_state=RANDOM_STATE, n_jobs=-1),
        "梯度提升树": GradientBoostingClassifier(n_estimators=180, learning_rate=0.05,
                                            max_depth=3, min_samples_leaf=30,
                                            random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=180,
                                                           learning_rate=0.05,
                                                           max_leaf_nodes=31,
                                                           l2_regularization=0.1,
                                                           random_state=RANDOM_STATE),
    }
    rows = []
    for name, model in models.items():
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(Xte)[:, 1]
        else:
            proba = model.decision_function(Xte)
        rows.append(_classification_row(name, yte, pred, proba))
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "ensemble_model_metrics.csv", index=False, encoding="utf-8-sig")
    metrics["ensemble_model_metrics"] = out.to_dict("records")
    print("\n=== 树模型与集成方法 ===\n", out.to_string(index=False))


# ----------------------------------------------------------------------------
# 增强实验五：文本 TF-IDF 增量
# ----------------------------------------------------------------------------
def text_feature_protocol(df: pd.DataFrame) -> None:
    y = (df["view_count"] >= df["view_count"].quantile(0.75)).astype(int).values
    numeric = df[CLF_FEATS].replace([np.inf, -np.inf], np.nan).fillna(0)
    text = (
        df["title"].fillna("").astype(str)
        + "。"
        + df["description"].fillna("").astype(str)
    )
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx, test_size=0.3, random_state=RANDOM_STATE, stratify=y)

    scaler = StandardScaler()
    Xn_train = scaler.fit_transform(numeric.iloc[train_idx])
    Xn_test = scaler.transform(numeric.iloc[test_idx])
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 4),
                            min_df=3, max_features=1200)
    Xt_train = tfidf.fit_transform(text.iloc[train_idx])
    Xt_test = tfidf.transform(text.iloc[test_idx])
    ytr, yte = y[train_idx], y[test_idx]

    experiments = [
        ("仅数值特征", Xn_train, Xn_test),
        ("仅标题/简介TF-IDF", Xt_train, Xt_test),
        ("数值+文本TF-IDF", hstack([Xn_train, Xt_train]), hstack([Xn_test, Xt_test])),
    ]
    rows = []
    for name, Xtr, Xte in experiments:
        model = LogisticRegression(max_iter=2000, class_weight="balanced", solver="saga", n_jobs=-1)
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        proba = model.predict_proba(Xte)[:, 1]
        rows.append(_classification_row(name, yte, pred, proba))
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "text_feature_metrics.csv", index=False, encoding="utf-8-sig")
    metrics["text_feature_metrics"] = out.to_dict("records")
    print("\n=== 文本特征增量 ===\n", out.to_string(index=False))


def main() -> None:
    df = load_videos()
    print("成功详情视频数:", len(df))
    eda(df)
    regression(df)
    classification(df)
    clustering(df)
    cv_analysis(df)
    sensitivity_analysis(df)
    multicollinearity_protocol(df)
    imbalance_protocol(df)
    clustering_protocol(df)
    ensemble_protocol(df)
    text_feature_protocol(df)
    (HERE / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n图表与指标已写入:", FIG)


if __name__ == "__main__":
    main()
