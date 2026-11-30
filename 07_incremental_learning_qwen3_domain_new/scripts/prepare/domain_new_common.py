# -*- coding: utf-8 -*-
"""07_incremental_learning_qwen3_domain_new 公共底座模块。

方法论支撑：
1. 文档级硬隔离 (CrisisCL, LREC 2026)
2. 跨领域词汇重叠度与领域专有度过滤 (DAPT, Gururangan et al., ACL 2020)
3. 数据地图难度分层 Easy/Medium/Hard (Dataset Cartography, EMNLP 2020; Zero-Shot Data Maps, EMNLP 2023)
4. 语义聚类多样性采样 (IDBR, NAACL 2021; Coreset Selection)
5. 异构双强对抗标注一致性评估 (Cohen's Kappa)
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PREPARE_DIR = Path(__file__).resolve().parent
NEW_ROOT = PREPARE_DIR.parents[1]  # 07_incremental_learning_qwen3_domain_new
PROJECT_ROOT = NEW_ROOT.parent

LABELS = ("W", "R", "N")

TRAIN_DOMAINS: dict[int, str] = {
    1: "经济与财税金融",
    2: "教育",
    3: "卫生健康与食药",
    4: "农业与农村",
    5: "自然资源与生态环境",
    6: "公共安全与应急管理",
}

DOMAIN_TO_TASK: dict[str, str] = {
    dom: f"D{k}_{dom}" for k, dom in TRAIN_DOMAINS.items()
}

# 通用高频行政停用片段（计算领域专有度时降噪）
_GENERIC_ADMIN_STOP = {
    "通知", "意见", "办法", "规定", "实施", "工作", "部门", "单位", "人员",
    "管理", "加强", "推进", "落实", "有关", "事项", "要求", "严格", "依法",
    "开展", "进行", "建立", "健全", "完善", "提高", "保障", "支持", "鼓励",
    "组织", "领导", "各级", "地方", "政府", "国家", "全国", "切实", "认真",
    "进一步", "全面", "深入", "积极", "稳妥", "规范", "监督", "检查", "责任",
}


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or (NEW_ROOT / "configs" / "domain_new_pipeline_config.json")
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def text_key_strong(text: str) -> str:
    """强去重键：全半角归一 + 去标点空白 + SHA1。"""
    s = unicodedata.normalize("NFKC", str(text or "")).lower()
    s = re.sub(r"[\s\W_]+", "", s)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def resolve_doc_group_id(r: dict[str, Any]) -> str:
    """文档级隔离键：优先 DocumentID，其次 DocumentKey，最后 Title 哈希。"""
    for k in ("DocumentID", "DocumentKey"):
        v = str(r.get(k) or "").strip()
        if v and v.lower() not in {"none", "nan", "null"}:
            return f"doc:{v}"
    title = str(r.get("Title") or "").strip()
    if title:
        return f"title:{text_key_strong(title)[:16]}"
    return f"text:{text_key_strong(str(r.get('text') or ''))[:16]}"


def resolve_task_name(r: dict[str, Any]) -> str | None:
    """统一解析为 D{1..6}_{domain}，非目标6域返回 None。"""
    task = str(r.get("task") or "").strip()
    if task in DOMAIN_TO_TASK.values():
        return task
    for k in ("domain", "domain_verified", "domain_gold", "api_domain"):
        d = str(r.get(k) or "").strip()
        if d in DOMAIN_TO_TASK:
            return DOMAIN_TO_TASK[d]
    return None


def extract_zh_ngrams(text: str) -> list[str]:
    """轻量级中文 2-gram / 3-gram 分词（零外部 jieba 依赖，稳定可复现）。"""
    cleaned = re.sub(r"[^\u4e00-\u9fff]+", " ", str(text or ""))
    tokens: list[str] = []
    for seg in cleaned.split():
        n = len(seg)
        if n < 2:
            continue
        for i in range(n - 1):
            bg = seg[i : i + 2]
            if bg not in _GENERIC_ADMIN_STOP:
                tokens.append(bg)
        for i in range(n - 2):
            tg = seg[i : i + 3]
            if tg not in _GENERIC_ADMIN_STOP:
                tokens.append(tg)
    return tokens


def compute_domain_specificity_scores(
    rows: list[dict[str, Any]],
    vocab_top_k: int = 2000,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """基于 DAPT (ACL 2020) 思想计算：
    1) 每条样本的领域专有度得分 (text_key -> specificity_score)：
       样本在所属领域质心与最相近其他领域质心之间的 TF-IDF 余弦边际差。
       得分越高说明领域特征越鲜明，得分越低越偏向跨领域通用行政套话。
    2) 6x6 跨领域高频词重叠矩阵 (Vocab Overlap Matrix)。
    """
    domain_term_counts: dict[str, Counter[str]] = defaultdict(Counter)
    doc_freq: Counter[str] = Counter()
    row_terms: list[tuple[str, str, Counter[str]]] = []

    for r in rows:
        tk = r["text_key"]
        task = r["task"]
        tf = Counter(extract_zh_ngrams(r.get("text", "")))
        row_terms.append((tk, task, tf))
        domain_term_counts[task].update(tf)
        for term in tf.keys():
            doc_freq[term] += 1

    n_docs = max(len(rows), 1)
    # 过滤极低频与极高频泛化词
    valid_terms = {
        t for t, df in doc_freq.items()
        if df >= 3 and (df / n_docs) <= 0.45
    }
    idf = {t: math.log((n_docs + 1.0) / (doc_freq[t] + 1.0)) + 1.0 for t in valid_terms}

    # 构建每个领域的归一化 TF-IDF 质心向量
    centroids: dict[str, dict[str, float]] = {}
    top_vocabs: dict[str, set[str]] = {}
    tasks = sorted(domain_term_counts.keys())
    for task in tasks:
        cnt = domain_term_counts[task]
        vec = {t: math.log1p(c) * idf[t] for t, c in cnt.items() if t in idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        centroids[task] = {t: v / norm for t, v in vec.items()}
        top_items = sorted(vec.items(), key=lambda x: x[1], reverse=True)[:vocab_top_k]
        top_vocabs[task] = {t for t, _ in top_items}

    # 6x6 跨领域词汇重叠度矩阵（DAPT 指标：交集 / vocab_top_k）
    overlap_matrix: dict[str, dict[str, float]] = {}
    for t1 in tasks:
        overlap_matrix[t1] = {}
        v1 = top_vocabs[t1]
        for t2 in tasks:
            v2 = top_vocabs[t2]
            denom = max(min(len(v1), len(v2)), 1)
            overlap_matrix[t1][t2] = round(len(v1 & v2) / denom, 4)

    # 计算单条样本的领域专有度边际得分
    scores: dict[str, float] = {}
    for tk, task, tf in row_terms:
        vec = {t: math.log1p(c) * idf[t] for t, c in tf.items() if t in idf}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm == 0.0:
            scores[tk] = -1.0
            continue
        vec = {t: v / norm for t, v in vec.items()}

        def _cos(cent: dict[str, float]) -> float:
            return sum(v * cent.get(t, 0.0) for t, v in vec.items())

        own_sim = _cos(centroids[task])
        other_sims = [_cos(centroids[ot]) for ot in tasks if ot != task]
        max_other = max(other_sims) if other_sims else 0.0
        # 边际差：正值越大说明越专属于本域
        scores[tk] = round(own_sim - max_other, 6)

    return scores, overlap_matrix


def classify_cartography_bucket(
    r: dict[str, Any],
    easy_min_prob: float = 0.85,
    medium_min_prob: float = 0.60,
    medium_agree_mean_prob: float = 0.70,
) -> tuple[str, dict[str, Any]]:
    """Dataset Cartography (EMNLP 2020) 难度分层：
    - gold: 人工金标
    - easy: orig == RoBERTa == Qwen3-4B 且 min(p_rob, p_qwen) >= 0.85
    - medium: orig == RoBERTa == Qwen3-4B 且 0.60 <= min_p < 0.85，或双师一致且 mean_p >= 0.70
    - hard: 双师分歧 (pred_rob != pred_qwen) 或 min_p < 0.60 或双师与原标冲突
    """
    if r.get("is_gold"):
        return "gold", {"p_mean": 1.0, "p_min": 1.0, "p_gap": 0.0, "agree_teachers": True}

    orig = str(r.get("orig_R1") or r.get("label") or "").strip().upper()
    pr = str(r.get("pred_roberta") or "").strip().upper()
    pq = str(r.get("pred_qwen") or "").strip().upper()
    p_r = float(r.get("prob_roberta", 0.0))
    p_q = float(r.get("prob_qwen", 0.0))

    p_mean = round((p_r + p_q) / 2.0, 4)
    p_min = round(min(p_r, p_q), 4)
    p_gap = round(abs(p_r - p_q), 4)
    agree_teachers = bool(pr in LABELS and pr == pq)
    agree_orig = bool(agree_teachers and orig == pr)

    meta = {
        "p_mean": p_mean,
        "p_min": p_min,
        "p_gap": p_gap,
        "agree_teachers": agree_teachers,
        "agree_orig": agree_orig,
    }

    if agree_orig and p_min >= easy_min_prob:
        return "easy", meta
    if agree_orig and p_min >= medium_min_prob:
        return "medium", meta
    if agree_teachers and orig == pr and p_mean >= medium_agree_mean_prob:
        return "medium", meta
    return "hard", meta


def kmeans_diverse_sample(
    items: list[dict[str, Any]],
    k: int,
    n_clusters: int = 15,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """基于 TF-IDF + K-Means 的多样性覆盖采样 (IDBR, NAACL 2021)。
    强制从每个语义子簇均匀轮询抽样，彻底替代旧版“按置信度降序取 Top-K”的模板化采样。
    纯 numpy 实现，不依赖 sklearn/sentence-transformers 也能稳定运行。
    """
    if len(items) <= k:
        return list(items)

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # 1. 构建稀疏词袋 -> 哈希特征投影 (256维随机投影，兼顾速度与语义区分)
    dim = 256
    feats = np.zeros((len(items), dim), dtype=np.float32)
    for idx, r in enumerate(items):
        terms = extract_zh_ngrams(r.get("text", ""))
        if not terms:
            continue
        for t in terms:
            h = int(hashlib.md5(t.encode("utf-8")).hexdigest()[:8], 16)
            col = h % dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            feats[idx, col] += sign
        norm = float(np.linalg.norm(feats[idx]))
        if norm > 1e-8:
            feats[idx] /= norm

    # 2. 轻量 K-Means++ 初始化 + 15 轮 Lloyd 迭代
    c_num = max(1, min(n_clusters, len(items) // 3, k))
    centers = np.zeros((c_num, dim), dtype=np.float32)
    first_idx = int(np_rng.integers(0, len(items)))
    centers[0] = feats[first_idx]
    for ci in range(1, c_num):
        sims = feats @ centers[:ci].T
        max_sim = sims.max(axis=1)
        dists = np.clip(1.0 - max_sim, 0.0, 2.0)
        probs = dists ** 2
        total = float(probs.sum())
        if total <= 1e-12:
            pick = int(np_rng.integers(0, len(items)))
        else:
            pick = int(np_rng.choice(len(items), p=probs / total))
        centers[ci] = feats[pick]

    labels = np.zeros(len(items), dtype=np.int32)
    for _ in range(15):
        sims = feats @ centers.T
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(c_num):
            mask = labels == ci
            if np.any(mask):
                mean_v = feats[mask].mean(axis=0)
                nrm = float(np.linalg.norm(mean_v))
                centers[ci] = mean_v / nrm if nrm > 1e-8 else mean_v

    # 3. 簇内打乱并轮询抽取，保证每个语义子簇均衡覆盖
    clusters: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, cid in enumerate(labels):
        clusters[int(cid)].append(items[idx])
    for cid in clusters:
        rng.shuffle(clusters[cid])

    chosen: list[dict[str, Any]] = []
    cluster_ids = sorted(clusters.keys())
    while len(chosen) < k:
        progressed = False
        for cid in cluster_ids:
            if clusters[cid] and len(chosen) < k:
                chosen.append(clusters[cid].pop())
                progressed = True
        if not progressed:
            break
    return chosen


def cohen_kappa(y1: list[str], y2: list[str], labels: tuple[str, ...] = LABELS) -> float | None:
    """计算两标注者之间的 Cohen's Kappa 一致性系数。"""
    if not y1 or len(y1) != len(y2):
        return None
    n = len(y1)
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    pe = sum((c1[lb] / n) * (c2[lb] / n) for lb in labels)
    if abs(1.0 - pe) < 1e-12:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)


# 6 大目标域标题/发文部门强锚定关键词（用于四道领域纯度防火墙，拦截跨领域错标如《艾滋病防治条例》误入D5）
DOMAIN_TITLE_ANCHORS: dict[str, tuple[str, ...]] = {
    "D1_经济与财税金融": (
        "财政", "预算", "税收", "税务", "税率", "退税", "关税", "国债", "转移支付",
        "银行", "证券", "保险", "金融", "信贷", "外汇", "资本市场", "国企改革", "审计", "统计普查",
    ),
    "D2_教育": (
        "教育", "学校", "高校", "高等学校", "大学", "中小学", "幼儿园", "学前", "义务教育",
        "招生", "高考", "考试", "学位", "教师", "师范", "教材", "课程", "学籍", "校外培训", "留学",
    ),
    "D3_卫生健康与食药": (
        "卫生", "健康", "医疗", "医院", "医师", "护士", "医改", "中医药", "妇幼", "计生", "生育",
        "传染病", "疫情", "艾滋病", "结核病", "疫苗", "疾控", "疾病预防", "临床", "血站", "职业病",
        "药品", "药监", "医疗器械", "食品安全", "保健食品", "化妆品", "食品药品",
    ),
    "D4_农业与农村": (
        "农业", "农村", "农民", "农垦", "种植", "畜牧", "渔业", "兽医", "粮食", "种业", "种子",
        "化肥", "农药", "农机", "农产品", "农田水利", "耕地保护", "农村土地承包", "乡村振兴", "扶贫", "脱贫",
    ),
    "D5_自然资源与生态环境": (
        "自然资源", "国土", "土地管理", "生态环境", "环境保护", "环保", "排污", "污染防治",
        "固体废物", "大气污染", "水污染", "土壤污染", "碳达峰", "碳中和", "气象", "林草", "林业",
        "森林", "湿地", "自然保护区", "海洋", "矿产", "测绘", "地质", "水资源", "流域生态",
    ),
    "D6_公共安全与应急管理": (
        "公共安全", "安全生产", "应急管理", "应急预案", "消防", "救援", "防汛", "抗旱", "防震", "减灾",
        "救灾", "突发事件", "危化品", "危险化学品", "烟花爆竹", "矿山安全", "治安", "反恐", "禁毒", "道路交通安全",
    ),
}


def detect_title_domain_conflict(r: dict[str, Any]) -> tuple[bool, str, str]:
    """检测样本是否被标到了明显错误的领域。
    返回: (has_conflict, suggested_task, reason)
    """
    assigned = str(r.get("task") or "").strip()
    if assigned not in DOMAIN_TITLE_ANCHORS:
        return False, "", ""

    # 规则 1：若存在原始 title_domain 字段且明确指向另一目标域
    td = str(r.get("title_domain") or "").strip()
    if td and td in DOMAIN_TO_TASK and DOMAIN_TO_TASK[td] != assigned:
        return True, DOMAIN_TO_TASK[td], f"title_domain={td}与所标{assigned}冲突"

    # 规则 2：标题 + DocumentKey 中的标题强锚定词互检
    title_blob = f"{r.get('Title') or ''} {r.get('DocumentKey') or ''}"
    if not title_blob.strip():
        return False, "", ""

    hits: dict[str, list[str]] = {}
    for task_k, kws in DOMAIN_TITLE_ANCHORS.items():
        matched = [kw for kw in kws if kw in title_blob]
        if matched:
            hits[task_k] = matched

    # 如果本域 0 命中，但恰好有其他域命中了强锚定词 -> 高度疑似错标（例如《艾滋病防治条例》误入 D5）
    if assigned not in hits and hits:
        best_other = max(hits.items(), key=lambda x: len(x[1]))
        return True, best_other[0], f"标题命中{best_other[0]}强锚词({','.join(best_other[1][:3])})且未命中本域"

    return False, "", ""
