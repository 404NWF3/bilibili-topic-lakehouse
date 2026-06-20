# -*- coding: utf-8 -*-
"""数据科学导论课程报告——文本特征分析（标题 / 简介 / 关键词）。

基于 B 站 AI 主题视频的文本字段，系统落地课程后半程的文本知识点：
中文预处理、工程文本特征、TF-IDF 词袋、LDA 主题模型、文本分类（逻辑回归 /
朴素贝叶斯 / 线性 SVM）、文本聚类与可解释性。复用 run_experiments.py 的
清洗口径与评估约定，输出真实 CSV 与图供 LaTeX 报告引用。

仅使用 data/videos.csv 的文本字段，并按 bvid 复用 gold 层已聚合的情感分数；
不直接处理 327 万原始弹幕。
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import hstack, csr_matrix

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MaxAbsScaler
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, roc_curve

# 复用主实验脚本的清洗口径与工具
from run_experiments import load_videos, _classification_row, RANDOM_STATE, CLF_FEATS

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIG = HERE / "figures" / "text"
FIG.mkdir(parents=True, exist_ok=True)
FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
BILI = "#fb7299"
BLUE = "#00a1d6"

try:
    import jieba
    jieba.setLogLevel(20)
    HAS_JIEBA = True
except Exception:
    HAS_JIEBA = False
try:
    from wordcloud import WordCloud
    HAS_WC = True
except Exception:
    HAS_WC = False

# 中文停用词 + B 站套路停用词
STOP = set("""的 了 和 与 及 在 是 我 你 他 她 它 们 也 都 就 还 又 而 把 被 让 给 从 对 向 为 以 之 其
这 那 这个 那个 一个 一种 一些 可以 能够 我们 你们 视频 大家 今天 真的 一下 怎么 什么 如何 还有 已经
最 全 最新 教程 up 主 b 站 bilibili 哔哩哔哩 啊 吧 呢 哦 嗯 啦""".split())
STOP |= set("，。！？、；：（）【】《》“”‘’…—~·.,!?;:()[]<>\"'/\\|@#&*+-=_ \t\n".split())

# 营销话术词典 与 模型/工具名词典（命中即 1）
MARKETING = ["教程", "手把手", "白嫖", "免费", "一键", "保姆级", "最新", "2026", "企业级",
             "实战", "落地", "部署", "入门", "零基础", "干货", "避坑", "就业", "薪资", "全套"]
MODELS = ["deepseek", "gpt", "chatgpt", "claude", "qwen", "通义", "llama", "agent", "智能体",
          "rag", "mcp", "coze", "dify", "ollama", "langchain", "大模型", "工作流"]


# ----------------------------------------------------------------------------
# 模块 1：中文文本预处理
# ----------------------------------------------------------------------------
_RE_BRACKET = re.compile(r"[【】\[\]（）()<>《》]")
_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F0FF←-⇿⌀-⏿]")
_RE_SPACE = re.compile(r"\s+")


def clean_text(s: str) -> str:
    s = str(s)
    s = _RE_URL.sub(" ", s)
    s = _RE_EMOJI.sub(" ", s)
    s = _RE_BRACKET.sub(" ", s)
    s = _RE_SPACE.sub(" ", s).strip().lower()
    return s


def jieba_tokens(s: str) -> list[str]:
    if not HAS_JIEBA:
        return [w for w in s.split() if w]
    return [w for w in jieba.lcut(s) if w.strip() and w not in STOP and len(w) > 1
            or (w.isascii() and len(w) >= 2 and w not in STOP)]


def jieba_join(s: str) -> str:
    return " ".join(jieba_tokens(s))


def build_corpus(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    title = df["title"].fillna("").map(clean_text)
    desc = df["description"].fillna("").map(clean_text)
    df["desc_missing"] = (df["description"].fillna("").str.strip() == "").astype(int)
    df["doc_title"] = title
    df["doc_full"] = (title + "。" + desc).str.strip("。 ")
    return df


# ----------------------------------------------------------------------------
# 模块 2：工程文本特征（强可解释）
# ----------------------------------------------------------------------------
def engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    docs = (df["title"].fillna("") + " " + df["description"].fillna("")).str.lower()
    feat = pd.DataFrame(index=df.index)
    feat["title_len"] = df["title"].fillna("").str.len()
    feat["desc_len"] = df["description"].fillna("").str.len()
    feat["desc_missing"] = df["desc_missing"]
    feat["n_digit"] = df["title"].fillna("").str.count(r"\d")
    feat["n_en"] = df["title"].fillna("").str.count(r"[A-Za-z]+")
    feat["is_question"] = df["title"].fillna("").str.contains(r"[?？]").astype(int)
    feat["is_exclaim"] = df["title"].fillna("").str.contains(r"[!！]").astype(int)
    feat["punc_density"] = (df["title"].fillna("").str.count(r"[，,。！!？?、~…|]")
                            / df["title"].fillna("").str.len().clip(lower=1))
    for kw in MARKETING:
        feat[f"mk_{kw}"] = docs.str.contains(re.escape(kw.lower())).astype(int)
    for kw in MODELS:
        feat[f"md_{kw}"] = docs.str.contains(re.escape(kw.lower())).astype(int)
    return feat.fillna(0)


# ----------------------------------------------------------------------------
# 评估工具：在固定划分上评估一个特征矩阵
# ----------------------------------------------------------------------------
def eval_features(name, X, y, tr, te, model=None, cv=True):
    if model is None:
        model = LogisticRegression(max_iter=3000, class_weight="balanced",
                                   solver="saga", n_jobs=-1)
    Xtr, Xte = X[tr], X[te]
    model.fit(Xtr, y[tr])
    pred = model.predict(Xte)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(Xte)[:, 1]
    else:
        proba = model.decision_function(Xte)
    row = _classification_row(name, y[te], pred, proba)
    if cv:
        skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
        try:
            row["auc_cv"] = round(float(cross_val_score(
                model, X, y, cv=skf, scoring="roc_auc", n_jobs=-1).mean()), 4)
        except Exception:
            row["auc_cv"] = np.nan
    return row


def main() -> None:
    df = load_videos()
    df = build_corpus(df)
    y = (df["view_count"] >= df["view_count"].quantile(0.75)).astype(int).values
    n = len(df)
    print("文本分析样本数:", n, "| jieba:", HAS_JIEBA, "| wordcloud:", HAS_WC)

    # 复用 gold 情感（按 bvid 连接）
    fm = pd.read_csv(ROOT / "data" / "gold" / "ml_video_feature_matrix.csv",
                     encoding="utf-8-sig", low_memory=False)
    sent = fm[["bvid", "video_sentiment_score", "avg_danmaku_sentiment_score"]].drop_duplicates("bvid")
    df = df.merge(sent, on="bvid", how="left")
    df["video_sentiment_score"] = df["video_sentiment_score"].fillna(0.5)
    df["avg_danmaku_sentiment_score"] = df["avg_danmaku_sentiment_score"].fillna(0.5)

    tr, te = train_test_split(np.arange(n), test_size=0.3,
                              random_state=RANDOM_STATE, stratify=y)

    # ---- 特征矩阵 ----
    num = MaxAbsScaler().fit_transform(
        df[CLF_FEATS].replace([np.inf, -np.inf], np.nan).fillna(0).values)
    num = csr_matrix(num)
    eng = MaxAbsScaler().fit_transform(engineered_features(df).values)
    eng = csr_matrix(eng)

    char_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=3, max_features=2000)
    Xchar = char_vec.fit_transform(df["doc_full"])

    df["doc_jieba"] = df["doc_full"].map(jieba_join)
    word_vec = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2),
                               min_df=4, max_features=2500)
    Xword = word_vec.fit_transform(df["doc_jieba"])

    # LDA 主题分布（词频）
    cnt_vec = CountVectorizer(token_pattern=r"(?u)\b\w+\b", min_df=5, max_features=2000)
    Xcnt = cnt_vec.fit_transform(df["doc_jieba"])
    K = 8
    lda = LatentDirichletAllocation(n_components=K, random_state=RANDOM_STATE,
                                    learning_method="batch", max_iter=25)
    Xlda = lda.fit_transform(Xcnt)

    # =====================================================================
    # 模块 3：输入特征组对比（统一逻辑回归 + 留出 + 5 折）
    # =====================================================================
    groups = [
        ("仅数值率特征", num),
        ("工程文本特征", eng),
        ("字符 TF-IDF", Xchar),
        ("词级 TF-IDF(jieba)", Xword),
        ("LDA 主题分布", csr_matrix(Xlda)),
        ("数值+字符 TF-IDF", hstack([num, Xchar]).tocsr()),
        ("全部融合", hstack([num, eng, Xchar, csr_matrix(Xlda)]).tocsr()),
    ]
    rows = [eval_features(nm, X, y, tr, te) for nm, X in groups]
    inp = pd.DataFrame(rows)
    inp.to_csv(HERE / "text_input_comparison.csv", index=False, encoding="utf-8-sig")
    print("\n=== 输入特征组对比 ===\n", inp.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    order = inp.sort_values("auc")
    ax.barh(order["model"], order["auc"], color=BLUE)
    for i, (f1, a) in enumerate(zip(order["f1"], order["auc"])):
        ax.text(a + 0.005, i, f"AUC={a:.3f} / F1={f1:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, 1.05); ax.set_xlabel("测试集 AUC")
    ax.set_title("不同文本特征表示对“高播放”识别的贡献")
    fig.tight_layout(); fig.savefig(FIG / "text_input_compare.png"); plt.close(fig)

    # =====================================================================
    # 模块 3b：同一文本特征下三种分类器对比（LR / NB / LinearSVC）
    # =====================================================================
    algo_rows = []
    algos = [
        ("逻辑回归", LogisticRegression(max_iter=3000, class_weight="balanced",
                                     solver="saga", n_jobs=-1)),
        ("多项式朴素贝叶斯", MultinomialNB()),
        ("线性 SVM", LinearSVC(class_weight="balanced")),
    ]
    roc = {}
    for nm, mdl in algos:
        r = eval_features(nm, Xchar, y, tr, te, model=mdl, cv=False)
        algo_rows.append(r)
        m2 = mdl.__class__(**mdl.get_params()); m2.fit(Xchar[tr], y[tr])
        proba = (m2.predict_proba(Xchar[te])[:, 1] if hasattr(m2, "predict_proba")
                 else m2.decision_function(Xchar[te]))
        roc[nm] = roc_curve(y[te], proba)[:2] + (roc_auc_score(y[te], proba),)
    algo = pd.DataFrame(algo_rows)
    algo.to_csv(HERE / "text_model_comparison.csv", index=False, encoding="utf-8-sig")
    print("\n=== 文本分类器对比(字符 TF-IDF) ===\n", algo.to_string(index=False))
    fig, ax = plt.subplots(figsize=(6, 5.2))
    for nm, (fpr, tpr, auc) in roc.items():
        ax.plot(fpr, tpr, label=f"{nm} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="随机猜测")
    ax.set_xlabel("假正率 FPR"); ax.set_ylabel("真正率 TPR")
    ax.set_title("字符 TF-IDF 下三种文本分类器 ROC")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "text_model_roc.png"); plt.close(fig)

    # =====================================================================
    # 模块 4a：LDA 主题画像（Top 词 + 播放/互动/情感）
    # =====================================================================
    terms = np.array(cnt_vec.get_feature_names_out())
    top_words = []
    for k in range(K):
        idx = lda.components_[k].argsort()[::-1][:10]
        top_words.append(" ".join(terms[idx]))
    df["lda_topic"] = Xlda.argmax(axis=1)
    prof = df.groupby("lda_topic").agg(
        视频数=("bvid", "count"),
        播放中位数=("view_count", "median"),
        每万播放互动=("interaction_per_10k_views", "median"),
        视频情感均值=("video_sentiment_score", "mean"),
        弹幕情感均值=("avg_danmaku_sentiment_score", "mean"),
    ).round(3)
    prof["主题Top词"] = [top_words[k] for k in prof.index]
    prof = prof.sort_values("播放中位数", ascending=False)
    prof.to_csv(HERE / "text_topic_lda.csv", encoding="utf-8-sig")
    print("\n=== LDA 主题画像 ===\n", prof[["视频数", "播放中位数", "每万播放互动", "主题Top词"]].to_string())

    fig, ax = plt.subplots(figsize=(9, 4.8))
    pj = prof.sort_values("播放中位数")
    ax.barh([f"主题{k}: {top_words[k][:18]}" for k in pj.index], pj["播放中位数"], color=BILI)
    ax.set_xlabel("播放量中位数"); ax.set_title("LDA 文本主题的热度画像（按播放中位数）")
    fig.tight_layout(); fig.savefig(FIG / "lda_topic_heat.png"); plt.close(fig)

    # =====================================================================
    # 模块 4b：标题营销词的“提升度” lift
    # =====================================================================
    lift_rows = []
    for kw in MARKETING:
        has = df["title"].fillna("").str.lower().str.contains(re.escape(kw.lower()))
        if has.sum() < 30:
            continue
        lift_rows.append({
            "关键词": kw, "覆盖视频数": int(has.sum()),
            "含_播放中位数": int(df.loc[has, "view_count"].median()),
            "不含_播放中位数": int(df.loc[~has, "view_count"].median()),
            "播放提升倍数": round(df.loc[has, "view_count"].median()
                            / max(1, df.loc[~has, "view_count"].median()), 2),
            "收藏提升倍数": round(df.loc[has, "favorite_count"].median()
                            / max(1, df.loc[~has, "favorite_count"].median()), 2),
        })
    lift = pd.DataFrame(lift_rows).sort_values("播放提升倍数", ascending=False)
    lift.to_csv(HERE / "title_keyword_lift.csv", index=False, encoding="utf-8-sig")
    print("\n=== 标题关键词提升度 ===\n", lift.to_string(index=False))
    fig, ax = plt.subplots(figsize=(8.5, 5))
    lp = lift.sort_values("播放提升倍数")
    colors = [BILI if v >= 1 else "#9aa7b1" for v in lp["播放提升倍数"]]
    ax.barh(lp["关键词"], lp["播放提升倍数"], color=colors)
    ax.axvline(1.0, color="grey", ls="--", lw=1)
    ax.set_xlabel("播放中位数提升倍数（含该词 / 不含该词）")
    ax.set_title("标题营销话术对播放量的提升度")
    fig.tight_layout(); fig.savefig(FIG / "keyword_lift.png"); plt.close(fig)

    # =====================================================================
    # 模块 6：可解释性——最能预测“高播放”的词（词级 LR 系数）
    # =====================================================================
    lr = LogisticRegression(max_iter=3000, class_weight="balanced", solver="saga", n_jobs=-1)
    lr.fit(Xword[tr], y[tr])
    wterms = np.array(word_vec.get_feature_names_out())
    coef = lr.coef_[0]
    top_pos = coef.argsort()[::-1][:15]
    top_neg = coef.argsort()[:15]
    pred = pd.concat([
        pd.DataFrame({"词": wterms[top_pos], "系数": coef[top_pos].round(3), "方向": "推高"}),
        pd.DataFrame({"词": wterms[top_neg], "系数": coef[top_neg].round(3), "方向": "拉低"}),
    ])
    pred.to_csv(HERE / "text_predictive_terms.csv", index=False, encoding="utf-8-sig")
    print("\n=== 高播放判别词(词级 LR) ===\n", pred.to_string(index=False))
    fig, ax = plt.subplots(figsize=(8.5, 6))
    sel = pd.concat([pd.DataFrame({"词": wterms[top_pos], "系数": coef[top_pos]}).head(12),
                     pd.DataFrame({"词": wterms[top_neg], "系数": coef[top_neg]}).head(12)])
    sel = sel.sort_values("系数")
    ax.barh(sel["词"], sel["系数"], color=[BILI if c > 0 else BLUE for c in sel["系数"]])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("逻辑回归系数（正=推高“高播放”概率）")
    ax.set_title("最能预测高播放视频的词（词级 TF-IDF + 逻辑回归）")
    fig.tight_layout(); fig.savefig(FIG / "text_predictive_terms.png"); plt.close(fig)

    # 词云：高播放 vs 普通 标题
    if HAS_WC and HAS_JIEBA:
        def freq(mask):
            toks = []
            for s in df.loc[mask, "title"].fillna(""):
                toks += jieba_tokens(clean_text(s))
            return pd.Series(toks).value_counts().to_dict()
        hot = df["view_count"] >= df["view_count"].quantile(0.9)
        low = df["view_count"] <= df["view_count"].quantile(0.5)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, fr, ttl, col in [(axes[0], freq(hot), "高播放(Top10%)标题词云", "spring"),
                                 (axes[1], freq(low), "普通(后50%)标题词云", "winter")]:
            wc = WordCloud(font_path=FONT_PATH, width=620, height=440,
                           background_color="white", colormap=col,
                           max_words=80).generate_from_frequencies(fr)
            ax.imshow(wc); ax.axis("off"); ax.set_title(ttl)
        fig.tight_layout(); fig.savefig(FIG / "wordcloud_hot_vs_normal.png"); plt.close(fig)
        print("词云已生成")

    # =====================================================================
    # 模块 5：文本聚类 vs 互动聚类 交叉表
    # =====================================================================
    svd = TruncatedSVD(n_components=50, random_state=RANDOM_STATE)
    Zt = svd.fit_transform(Xchar)
    tk = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=10).fit(Zt)
    df["text_cluster"] = tk.labels_
    vc = pd.read_csv(ROOT / "data" / "gold" / "ml_video_cluster.csv", encoding="utf-8-sig")
    df = df.merge(vc[["bvid", "cluster_name"]].drop_duplicates("bvid"), on="bvid", how="left")
    cn_map = {"long_tail_regular": "长尾常规", "danmaku_active": "弹幕活跃",
              "niche_but_sticky": "小众高粘"}
    df["互动簇"] = df["cluster_name"].map(cn_map).fillna("其他")
    ct = pd.crosstab(df["text_cluster"].map(lambda i: f"文本簇{i}"), df["互动簇"])
    ct.to_csv(HERE / "text_cluster_vs_interaction.csv", encoding="utf-8-sig")
    print("\n=== 文本聚类 × 互动聚类 ===\n", ct.to_string())
    ctp = ct.div(ct.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    im = ax.imshow(ctp.values, cmap="magma_r", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(ct.shape[1])); ax.set_xticklabels(ct.columns)
    ax.set_yticks(range(ct.shape[0])); ax.set_yticklabels(ct.index)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            ax.text(j, i, f"{ctp.values[i, j]*100:.0f}%", ha="center", va="center",
                    color="white" if ctp.values[i, j] > 0.5 else "black", fontsize=9)
    ax.set_title("文本主题簇 × 互动行为簇（行归一化占比）")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(FIG / "text_vs_interaction_crosstab.png"); plt.close(fig)

    print("\n全部文本分析图表已写入:", FIG)


if __name__ == "__main__":
    main()
