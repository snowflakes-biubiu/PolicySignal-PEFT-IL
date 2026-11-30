# -*- coding: utf-8 -*-
"""Step 3：组装新版 D1–D6 领域增量数据集（K-Means 多样性训练集 + Cartography 分层测试集）。

核心原则：
1. 训练集 (每域 600 条 = 200×3)：
   - 彻底取消旧版“按置信度降序取 Top-K”；
   - 全程采用 K-Means 语义聚类轮询采样 (IDBR, NAACL 2021) 覆盖领域全话语谱系；
   - 按配比融合：人工金标(≤20%) + 经双强对抗/人工定标的干净难样本(15%) + 中等/清晰共识样本(65%)。
2. 测试集 (每域 300 条 = 100×3)：
   - 优先全量纳入 Test 文档池内的纯人工金标；
   - 剩余槽位按 Dataset Cartography 30% Easy : 40% Medium : 30% Hard 严格分层抽样；
   - Hard 槽位仅允许使用“双强共识”或“人工终裁”样本，绝不混入未核验噪声。
3. 零泄露硬校验：
   - 跨拆分 text_key 重叠必须为 0；
   - 跨拆分 DocumentID 重叠必须为 0。
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from domain_new_common import (
    LABELS,
    NEW_ROOT,
    TRAIN_DOMAINS,
    kmeans_diverse_sample,
    load_config,
    read_jsonl,
    resolve_doc_group_id,
    text_key_strong,
    write_csv,
    write_jsonl,
)



_LEADING_NUM_RE = re.compile(
    r"^\s*(?:第[一二三四五六七八九十百千0-9]+[条款章节项]|[一二三四五六七八九十]+、|（[一二三四五六七八九十0-9]+）|\([0-9]+\)|[0-9]+[\.、])\s*"
)


def _template_shingles(text: str, k: int = 4) -> frozenset[str]:
    """去除开头条款编号与标点，提取字符 k-gram 集合用于模板级近重复去重。"""
    body = _LEADING_NUM_RE.sub("", str(text or ""))
    clean = re.sub(r"[^\u4e00-\u9fff0-9]", "", body)
    if len(clean) < k:
        return frozenset({clean}) if clean else frozenset()
    return frozenset(clean[i : i + k] for i in range(len(clean) - k + 1))


def _shingle_jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    # 快速长度上界剪枝
    la, lb = len(a), len(b)
    if min(la, lb) / max(la, lb) < 0.5:
        return 0.0
    inter = len(a & b)
    return inter / (la + lb - inter) if inter else 0.0


def _dedup_near_templates(
    cands: list[dict[str, Any]],
    blocked_shingles: list[frozenset[str]],
    threshold: float = 0.75,
) -> list[dict[str, Any]]:
    """过滤与 blocked_shingles 近重复及候选内部近重复的模板条款（阈值 >= 1.0 时关闭）。"""
    if threshold >= 1.0 or not cands:
        return list(cands)
    kept: list[dict[str, Any]] = []
    local_seen: list[frozenset[str]] = []
    for x in cands:
        sh = x.get("_shingles")
        if sh is None:
            sh = _template_shingles(x.get("text", ""))
            x["_shingles"] = sh
        if any(_shingle_jaccard(sh, b) >= threshold for b in blocked_shingles):
            continue
        if any(_shingle_jaccard(sh, s) >= threshold for s in local_seen):
            continue
        kept.append(x)
        local_seen.append(sh)
    return kept


def _record_shingles(items: list[dict[str, Any]], target: list[frozenset[str]]) -> None:
    for x in items:
        sh = x.get("_shingles")
        if sh is None:
            sh = _template_shingles(x.get("text", ""))
            x["_shingles"] = sh
        if sh:
            target.append(sh)


def _load_adversarial_labels(
    consensus_path: Path,
    human_csv_path: Path,
) -> tuple[dict[str, tuple[str, str]], set[str]]:
    """加载双强共识与人工终裁结果：返回 (tk -> (label, source), dropped_tks)。"""
    label_map: dict[str, tuple[str, str]] = {}
    dropped: set[str] = set()

    for r in read_jsonl(consensus_path):
        tk = str(r.get("text_key") or "").strip()
        lb = str(r.get("adversarial_label") or "").strip().upper()
        if tk and lb in LABELS:
            label_map[tk] = (lb, "adversarial_consensus")

    if human_csv_path.is_file():
        with human_csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                tk = str(row.get("text_key") or "").strip()
                hlb = str(row.get("human_final_label") or "").strip().upper()
                if not tk:
                    continue
                if hlb in {"DROP", "SKIP", "DELETE", "无效", "丢弃"}:
                    dropped.add(tk)
                    label_map.pop(tk, None)
                elif hlb in LABELS:
                    # 人工终裁优先级最高
                    label_map[tk] = (hlb, "adversarial_human")

    return label_map, dropped


def normalize_record(
    r: dict[str, Any],
    task: str,
    domain_name: str,
    split: str,
    label: str,
    label_source: str,
    difficulty_tier: str,
    weight: float,
) -> dict[str, Any]:
    text = str(r.get("text") or "").strip()
    return {
        "text": text,
        "label": label,
        "label_source": label_source,
        "difficulty_tier": difficulty_tier,
        "sample_weight": round(float(weight), 4),
        "level2_auto": str(r.get("level2_auto") or r.get("level2_gold_label") or ""),
        "DocumentID": str(r.get("DocumentID") or ""),
        "DocumentKey": str(r.get("DocumentKey") or ""),
        "doc_group_id": str(r.get("doc_group_id") or resolve_doc_group_id(r)),
        "ParagraphID": str(r.get("ParagraphID") or r.get("gold_id") or ""),
        "year": r.get("year"),
        "era": str(r.get("era") or "T?"),
        "Title": str(r.get("Title") or ""),
        "IssuingDepartment": str(r.get("IssuingDepartment") or ""),
        "Category": str(r.get("Category") or ""),
        "Validity": str(r.get("Validity") or ""),
        "domain": domain_name,
        "domain_confidence": r.get("domain_confidence"),
        "domain_specificity": r.get("domain_specificity"),
        "prob_roberta": r.get("prob_roberta"),
        "prob_qwen": r.get("prob_qwen"),
        "split": split,
        "task": task,
        "text_len": len(text),
        "text_key": r.get("text_key") or text_key_strong(text),
    }


def register_domain_config(cfg_path: Path) -> None:
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        cfg = {}
    streams = cfg.setdefault("streams", {})
    streams["domain"] = {
        "title": "领域增量新版 (D1–D6, Cartography 分层 + 文档硬隔离)",
        "data_dir": "data/domain_clean",
        "tasks": {
            str(k): {"name": f"D{k}_{dom}", "domain": dom}
            for k, dom in sorted(TRAIN_DOMAINS.items())
        },
    }
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = load_config()
    ap = argparse.ArgumentParser(description="Step 3：组装新版 D1–D6 领域增量数据集")
    ap.add_argument("--stage1-dir", type=Path, default=NEW_ROOT / "data" / "stage1_pools")
    ap.add_argument("--stage2-dir", type=Path, default=NEW_ROOT / "data" / "stage2_adversarial")
    ap.add_argument("--out-dir", type=Path, default=NEW_ROOT / "data" / "domain_clean")
    ap.add_argument("--il07-config", type=Path, default=NEW_ROOT / "configs" / "il_07_config.json")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--near-dup-threshold", type=float, default=0.75, help="去条款号后 4-gram Jaccard 模板近重复阈值（>=1.0 关闭）")
    args = ap.parse_args()

    if args.config:
        cfg = load_config(args.config)

    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)
    weights = cfg["sample_weights"]

    train_pool = read_jsonl(args.stage1_dir / "train_pool.jsonl")
    test_pool = read_jsonl(args.stage1_dir / "test_pool.jsonl")
    gold_other = read_jsonl(args.stage1_dir / "gold_other_domains.jsonl")

    adv_map, dropped_tks = _load_adversarial_labels(
        args.stage2_dir / "adversarial_consensus.jsonl",
        args.stage2_dir / "adversarial_disagreement_for_human.csv",
    )
    print(f"[加载] Train池 {len(train_pool):,} | Test池 {len(test_pool):,} | 已定标难样本 {len(adv_map):,} (剔除 {len(dropped_tks)})")

    # 按 (task, tier, final_label) 分桶
    def _bucketize(pool: list[dict[str, Any]]) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
        buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in pool:
            tk = r["text_key"]
            if tk in dropped_tks:
                continue
            tier = r["cartography_tier"]
            if tier == "gold":
                lb = str(r["label"]).upper()
                item = dict(r)
                item["_final_label"] = lb
                item["_final_source"] = "gold_human"
                buckets[(r["task"], "gold", lb)].append(item)
            elif tier in {"easy", "medium"}:
                lb = str(r.get("orig_R1") or r.get("pred_qwen") or "").upper()
                if lb in LABELS:
                    item = dict(r)
                    item["_final_label"] = lb
                    item["_final_source"] = f"tier3_{tier}"
                    buckets[(r["task"], tier, lb)].append(item)
            elif tier == "hard" and tk in adv_map:
                lb, src = adv_map[tk]
                item = dict(r)
                item["_final_label"] = lb
                item["_final_source"] = src
                buckets[(r["task"], "hard", lb)].append(item)
        return buckets

    tr_buckets = _bucketize(train_pool)
    te_buckets = _bucketize(test_pool)

    tr_per_cls = int(cfg["train_quota"]["per_class"])
    tr_max_gold = round(tr_per_cls * float(cfg["train_quota"]["max_gold_ratio"]))
    tr_want_hard = round(tr_per_cls * float(cfg["train_quota"]["hard_verified_ratio"]))
    tr_clusters = int(cfg["train_quota"]["kmeans_clusters"])
    tr_easy_frac = float(cfg["train_quota"]["easy_medium_split"])

    te_per_cls = int(cfg["test_quota"]["per_class"])
    te_easy_r = float(cfg["test_quota"]["easy_ratio"])
    te_med_r = float(cfg["test_quota"]["medium_ratio"])
    te_hard_r = float(cfg["test_quota"]["hard_ratio"])

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    all_train_records: list[dict[str, Any]] = []
    all_test_records: list[dict[str, Any]] = []
    used_gold_tks: set[str] = set()
    shortfalls: list[str] = []

    for k in sorted(TRAIN_DOMAINS.keys()):
        dom = TRAIN_DOMAINS[k]
        task = f"D{k}_{dom}"

        # ---- 组装 Train（含模板近重复去重）----
        nd_th = float(args.near_dup_threshold)
        task_train: list[dict[str, Any]] = []
        train_shingles: list[frozenset[str]] = []
        for lb_idx, lb in enumerate(LABELS):
            s_seed = seed + k * 100 + lb_idx * 10
            picked: list[dict[str, Any]] = []

            # 1) Gold (受 max_gold_ratio 限制，留更多给 Test)
            g_cands = _dedup_near_templates(tr_buckets[(task, "gold", lb)], train_shingles, nd_th)
            g_pick = kmeans_diverse_sample(g_cands, min(len(g_cands), tr_max_gold), n_clusters=tr_clusters, seed=s_seed + 1)
            _record_shingles(g_pick, train_shingles)
            for x in g_pick:
                used_gold_tks.add(x["text_key"])
                picked.append(normalize_record(x, task, dom, "train", lb, "gold_human", "gold", weights["gold_human"]))

            # 2) 已定标的干净 Hard 样本（人工终裁优先，再双强共识）
            h_raw = sorted(
                tr_buckets[(task, "hard", lb)],
                key=lambda x: 0 if x["_final_source"] == "adversarial_human" else 1,
            )
            h_cands = _dedup_near_templates(h_raw, train_shingles, nd_th)
            h_pick = kmeans_diverse_sample(h_cands, min(len(h_cands), tr_want_hard), n_clusters=tr_clusters, seed=s_seed + 2)
            _record_shingles(h_pick, train_shingles)
            for x in h_pick:
                src = x["_final_source"]
                picked.append(normalize_record(x, task, dom, "train", lb, src, "hard", weights[src]))

            # 3) 剩余配额由 Medium + Easy 按 K-Means 多样性采样补齐
            rem = tr_per_cls - len(picked)
            want_easy = round(rem * tr_easy_frac)
            want_med = rem - want_easy

            m_cands = _dedup_near_templates(tr_buckets[(task, "medium", lb)], train_shingles, nd_th)
            m_pick = kmeans_diverse_sample(m_cands, min(len(m_cands), want_med), n_clusters=tr_clusters, seed=s_seed + 3)
            _record_shingles(m_pick, train_shingles)

            e_cands = _dedup_near_templates(tr_buckets[(task, "easy", lb)], train_shingles, nd_th)
            e_pick = kmeans_diverse_sample(e_cands, min(len(e_cands), want_easy), n_clusters=tr_clusters, seed=s_seed + 4)
            _record_shingles(e_pick, train_shingles)

            # 若一方不足，由另一方干净池顺延补齐
            picked_tks = {x["text_key"] for x in m_pick + e_pick}
            if len(m_pick) + len(e_pick) < rem:
                extra_need = rem - (len(m_pick) + len(e_pick))
                left_raw = [x for x in m_cands + e_cands if x["text_key"] not in picked_tks]
                left_clean = _dedup_near_templates(left_raw, train_shingles, nd_th)
                spill = kmeans_diverse_sample(left_clean, min(len(left_clean), extra_need), n_clusters=tr_clusters, seed=s_seed + 5)
                _record_shingles(spill, train_shingles)
                for x in spill:
                    t_tier = x["cartography_tier"]
                    src = x["_final_source"]
                    picked.append(normalize_record(x, task, dom, "train", lb, src, t_tier, weights[src]))

            for x in m_pick:
                picked.append(normalize_record(x, task, dom, "train", lb, "tier3_medium", "medium", weights["tier3_medium"]))
            for x in e_pick:
                picked.append(normalize_record(x, task, dom, "train", lb, "tier3_easy", "easy", weights["tier3_easy"]))

            if len(picked) < tr_per_cls:
                shortfalls.append(f"TRAIN {task} {lb}: {len(picked)}/{tr_per_cls}")
            task_train.extend(picked[:tr_per_cls])

        rng.shuffle(task_train)
        write_jsonl(out_dir / f"{task}_train.jsonl", task_train)
        all_train_records.extend(task_train)

        # ---- 组装 Test（阻止与 Train 跨拆分模板重合 + Test 内去重）----
        task_test: list[dict[str, Any]] = []
        test_blocked: list[frozenset[str]] = list(train_shingles)
        for lb_idx, lb in enumerate(LABELS):
            s_seed = seed + 5000 + k * 100 + lb_idx * 10
            picked: list[dict[str, Any]] = []

            # 1) Test 文档池内纯人工金标优先纳入（排除与 Train 模板近重复项）
            g_cands = _dedup_near_templates(te_buckets[(task, "gold", lb)], test_blocked, nd_th)
            g_pick = kmeans_diverse_sample(g_cands, min(len(g_cands), te_per_cls), n_clusters=10, seed=s_seed + 1)
            _record_shingles(g_pick, test_blocked)
            for x in g_pick:
                used_gold_tks.add(x["text_key"])
                picked.append(normalize_record(x, task, dom, "test", lb, "gold_human", "gold", weights["gold_human"]))

            # 2) 剩余槽位按 30% Easy : 40% Medium : 30% Hard 严格分层
            rem = te_per_cls - len(picked)
            if rem > 0:
                want_h = round(rem * te_hard_r)
                want_m = round(rem * te_med_r)
                want_e = rem - want_h - want_m

                h_raw = sorted(
                    te_buckets[(task, "hard", lb)],
                    key=lambda x: 0 if x["_final_source"] == "adversarial_human" else 1,
                )
                h_cands = _dedup_near_templates(h_raw, test_blocked, nd_th)
                h_pick = kmeans_diverse_sample(h_cands, min(len(h_cands), want_h), n_clusters=10, seed=s_seed + 2)
                _record_shingles(h_pick, test_blocked)

                m_cands = _dedup_near_templates(te_buckets[(task, "medium", lb)], test_blocked, nd_th)
                m_pick = kmeans_diverse_sample(m_cands, min(len(m_cands), want_m), n_clusters=10, seed=s_seed + 3)
                _record_shingles(m_pick, test_blocked)

                e_cands = _dedup_near_templates(te_buckets[(task, "easy", lb)], test_blocked, nd_th)
                e_pick = kmeans_diverse_sample(e_cands, min(len(e_cands), want_e), n_clusters=10, seed=s_seed + 4)
                _record_shingles(e_pick, test_blocked)

                for x in h_pick:
                    src = x["_final_source"]
                    picked.append(normalize_record(x, task, dom, "test", lb, src, "hard", weights[src]))
                for x in m_pick:
                    picked.append(normalize_record(x, task, dom, "test", lb, "tier3_medium", "medium", weights["tier3_medium"]))
                for x in e_pick:
                    picked.append(normalize_record(x, task, dom, "test", lb, "tier3_easy", "easy", weights["tier3_easy"]))

                # 若 Hard/Medium 局部不足，优先从剩余 Medium -> Easy 补齐（绝不补未核验 Hard）
                if len(picked) < te_per_cls:
                    still = te_per_cls - len(picked)
                    used_tks = {x["text_key"] for x in picked}
                    m_left = _dedup_near_templates([x for x in m_cands if x["text_key"] not in used_tks], test_blocked, nd_th)
                    spill = kmeans_diverse_sample(m_left, min(len(m_left), still), n_clusters=8, seed=s_seed + 5)
                    _record_shingles(spill, test_blocked)
                    for x in spill:
                        picked.append(normalize_record(x, task, dom, "test", lb, "tier3_medium", "medium", weights["tier3_medium"]))
                    if len(picked) < te_per_cls:
                        still2 = te_per_cls - len(picked)
                        used_tks2 = {x["text_key"] for x in picked}
                        e_left = _dedup_near_templates([x for x in e_cands if x["text_key"] not in used_tks2], test_blocked, nd_th)
                        spill2 = kmeans_diverse_sample(e_left, min(len(e_left), still2), n_clusters=8, seed=s_seed + 6)
                        _record_shingles(spill2, test_blocked)
                        for x in spill2:
                            picked.append(normalize_record(x, task, dom, "test", lb, "tier3_easy", "easy", weights["tier3_easy"]))

            if len(picked) < te_per_cls:
                shortfalls.append(f"TEST {task} {lb}: {len(picked)}/{te_per_cls}")
            task_test.extend(picked[:te_per_cls])

        rng.shuffle(task_test)
        write_jsonl(out_dir / f"{task}_test.jsonl", task_test)
        all_test_records.extend(task_test)

        # Manifest 统计
        for sp_name, recs in (("train", task_train), ("test", task_test)):
            tc = Counter(r["difficulty_tier"] for r in recs)
            lc = Counter(r["label"] for r in recs)
            avg_w = round(sum(r["sample_weight"] for r in recs) / max(len(recs), 1), 4)
            manifest_rows.append(
                {
                    "task": task,
                    "split": sp_name,
                    "total": len(recs),
                    "W": lc["W"],
                    "R": lc["R"],
                    "N": lc["N"],
                    "gold": tc["gold"],
                    "easy": tc["easy"],
                    "medium": tc["medium"],
                    "hard": tc["hard"],
                    "avg_weight": avg_w,
                }
            )

    # ---- 零泄露硬校验 ----
    tr_tks = {r["text_key"] for r in all_train_records}
    te_tks = {r["text_key"] for r in all_test_records}
    tr_docs = {r["doc_group_id"] for r in all_train_records if r["doc_group_id"]}
    te_docs = {r["doc_group_id"] for r in all_test_records if r["doc_group_id"]}
    assert len(tr_tks & te_tks) == 0, f"发现跨拆分文本泄露: {len(tr_tks & te_tks)}"
    assert len(tr_docs & te_docs) == 0, f"发现跨拆分文档泄露: {len(tr_docs & te_docs)}"

    # ---- 生成 Joint600 与 Global Gold Anchor Test ----
    joint_train: list[dict[str, Any]] = []
    for lb in LABELS:
        per_dom = max(1, 200 // len(TRAIN_DOMAINS))
        lb_rows = []
        for k in sorted(TRAIN_DOMAINS.keys()):
            task = f"D{k}_{TRAIN_DOMAINS[k]}"
            dom_lb = [r for r in all_train_records if r["task"] == task and r["label"] == lb]
            rng.shuffle(dom_lb)
            lb_rows.extend(dom_lb[:per_dom])
        # 补足至 200
        if len(lb_rows) < 200:
            used_j = {r["text_key"] for r in lb_rows}
            rem_pool = [r for r in all_train_records if r["label"] == lb and r["text_key"] not in used_j]
            rng.shuffle(rem_pool)
            lb_rows.extend(rem_pool[: 200 - len(lb_rows)])
        joint_train.extend(lb_rows[:200])
    rng.shuffle(joint_train)
    write_jsonl(out_dir / "joint_joint600_train.jsonl", joint_train)
    write_jsonl(out_dir / "joint_joint600_test.jsonl", all_test_records)

    # 导出所有未入训的纯人工金标作为零教师偏置全局锚定测试集
    global_gold: list[dict[str, Any]] = []
    seen_gg: set[str] = set()
    for r in gold_other + [x for x in train_pool + test_pool if x.get("is_gold")]:
        tk = r["text_key"]
        if tk in tr_tks or tk in seen_gg:
            continue
        seen_gg.add(tk)
        global_gold.append(
            normalize_record(
                r,
                task=str(r.get("task") or "OTHER_GOLD"),
                domain_name=str(r.get("domain") or "域外金标"),
                split="test",
                label=str(r["label"]).upper(),
                label_source="gold_human",
                difficulty_tier="gold",
                weight=1.0,
            )
        )
    write_jsonl(out_dir / "global_gold_anchor_test.jsonl", global_gold)

    write_csv(
        out_dir / "_manifest.csv",
        manifest_rows,
        ["task", "split", "total", "W", "R", "N", "gold", "easy", "medium", "hard", "avg_weight"],
    )
    register_domain_config(args.il07_config)

    print(f"[完成] 已组装 Train {len(all_train_records):,} 条 + Test {len(all_test_records):,} 条 -> {out_dir}")
    print(f"[校验通过] 跨拆分 text_key 重叠=0 | 跨拆分 DocumentID 重叠=0")
    print(f"[全局金标锚定集] {len(global_gold):,} 条 -> global_gold_anchor_test.jsonl")
    if shortfalls:
        print("[注意] 以下桶存在配额不足，请在评估报告中核查：")
        for s in shortfalls:
            print("  -", s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())