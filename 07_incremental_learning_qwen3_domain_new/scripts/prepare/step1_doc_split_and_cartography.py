# -*- coding: utf-8 -*-
"""Step 1：全局 DocumentID 硬隔离 + 领域专有度去套话 + Dataset Cartography 难度分层。

直接复用既有 Step 1A 金标 (`gold_domain_annotated.jsonl`) 与 Step 2A 双师打分池 (`domain_pool_scored.jsonl`)，
无需重复调用 17,226 条领域核验 API 或重新跑双师推理。

核心改进（对照顶会方法论）：
1. 文档级硬隔离 (CrisisCL, LREC 2026)：先按 DocumentID 切分 Train/Test 文档池，实现 0 跨拆分文档泄露；
2. 领域专有度过滤 (DAPT, ACL 2020)：剔除跨领域通用行政套话，保留各领域专属话语分布特征；
3. 数据地图分层 (Dataset Cartography, EMNLP 2020)：将候选池划分为 gold / easy / medium / hard 四层，
   并按精确配额 + 缓冲系数导出待异构双强对抗标注的 hard_adversarial_queue。
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from domain_new_common import (
    LABELS,
    NEW_ROOT,
    PROJECT_ROOT,
    TRAIN_DOMAINS,
    classify_cartography_bucket,
    compute_domain_specificity_scores,
    detect_title_domain_conflict,
    load_config,
    read_jsonl,
    resolve_doc_group_id,
    resolve_task_name,
    text_key_strong,
    write_csv,
    write_jsonl,
)


def _norm_label(v: Any) -> str:
    s = str(v or "").strip().upper()
    return s if s in LABELS else ""


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = load_config()
    old_il07 = PROJECT_ROOT / "07_incremental_learning_qwen3_time"

    ap = argparse.ArgumentParser(description="Step 1：文档硬隔离 + 领域专有度过滤 + Cartography 分层")
    ap.add_argument(
        "--gold-path",
        type=Path,
        default=old_il07 / "data" / "domain_step1" / "gold_domain_annotated.jsonl",
        help="既有人工金标领域标注文件 (gold_domain_annotated.jsonl)",
    )
    ap.add_argument(
        "--scored-pool-path",
        type=Path,
        default=old_il07 / "data" / "domain_step2" / "domain_pool_scored.jsonl",
        help="既有双师打分候选池 (domain_pool_scored.jsonl)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=NEW_ROOT / "data" / "stage1_pools",
        help="Step 1 输出目录",
    )
    ap.add_argument("--config", type=Path, default=None, help="自定义配置文件路径")
    args = ap.parse_args()

    if args.config:
        cfg = load_config(args.config)

    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)
    min_len = int(cfg["domain_specificity"].get("min_text_len", 25))
    drop_ratio = float(cfg["domain_specificity"].get("boilerplate_drop_ratio", 0.15))
    vocab_top_k = int(cfg["domain_specificity"].get("vocab_top_k", 2000))

    if not args.gold_path.is_file():
        raise FileNotFoundError(f"未找到金标文件: {args.gold_path}")
    if not args.scored_pool_path.is_file():
        raise FileNotFoundError(f"未找到双师打分池: {args.scored_pool_path}")

    gold_raw = read_jsonl(args.gold_path)
    pool_raw = read_jsonl(args.scored_pool_path)
    print(f"[加载] 金标 {len(gold_raw):,} 条 | 双师打分池 {len(pool_raw):,} 条")

    # 1. 统一清洗与强文本去重（金标优先）
    by_tk: dict[str, dict[str, Any]] = {}
    gold_other_domains: list[dict[str, Any]] = []

    for r in gold_raw:
        text = str(r.get("text") or "").strip()
        lb = _norm_label(r.get("label") or r.get("gold_label"))
        if len(text) < min_len or not lb:
            continue
        tk = r.get("text_key") or text_key_strong(text)
        task = resolve_task_name(r)
        item = dict(r)
        item["text"] = text
        item["text_key"] = tk
        item["label"] = lb
        item["orig_R1"] = lb
        item["is_gold"] = True
        item["doc_group_id"] = resolve_doc_group_id(item)
        if task is None:
            gold_other_domains.append(item)
            continue
        item["task"] = task
        item["domain"] = task.split("_", 1)[1]
        by_tk[tk] = item

    dup_skipped = 0
    for r in pool_raw:
        text = str(r.get("text") or "").strip()
        if len(text) < min_len:
            continue
        tk = r.get("text_key") or text_key_strong(text)
        if tk in by_tk:
            dup_skipped += 1
            continue
        task = resolve_task_name(r)
        if task is None:
            continue
        item = dict(r)
        item["text"] = text
        item["text_key"] = tk
        item["orig_R1"] = _norm_label(r.get("orig_R1") or r.get("label"))
        item["is_gold"] = False
        item["task"] = task
        item["domain"] = task.split("_", 1)[1]
        item["doc_group_id"] = resolve_doc_group_id(item)
        by_tk[tk] = item

    all_rows = list(by_tk.values())
    print(f"[去重合并] 目标6域有效样本 {len(all_rows):,} 条（过滤跨源重复 {dup_skipped:,} 条），域外金标 {len(gold_other_domains):,} 条")

    # 2. 四道领域纯度防火墙（拦截标题冲突、同文档领域不一致与金标跨领域错标，如《艾滋病防治条例》误入 D5）
    misassigned_audit: list[dict[str, Any]] = []
    # 2a) 标题强锚定 + title_domain 冲突拦截（含金标，一视同仁）
    clean_domain_rows: list[dict[str, Any]] = []
    for r in all_rows:
        conflict, sug_task, reason = detect_title_domain_conflict(r)
        if conflict:
            misassigned_audit.append({
                "text_key": r["text_key"],
                "is_gold": r["is_gold"],
                "assigned_task": r["task"],
                "suggested_task": sug_task,
                "reason": reason,
                "DocumentID": r.get("DocumentID", ""),
                "Title": r.get("Title", "") or r.get("DocumentKey", ""),
                "text_preview": r["text"][:100],
            })
        else:
            clean_domain_rows.append(r)

    # 2b) 同文档 (DocumentID) 多数投票一致性校验：剔除与同文档主域冲突的离群段落
    doc_task_votes: dict[str, Counter[str]] = defaultdict(Counter)
    for r in clean_domain_rows:
        doc_task_votes[r["doc_group_id"]][r["task"]] += 1
    doc_consistent_rows: list[dict[str, Any]] = []
    for r in clean_domain_rows:
        votes = doc_task_votes[r["doc_group_id"]]
        if len(votes) > 1:
            top_task, top_cnt = votes.most_common(1)[0]
            if r["task"] != top_task and top_cnt >= 2:
                misassigned_audit.append({
                    "text_key": r["text_key"],
                    "is_gold": r["is_gold"],
                    "assigned_task": r["task"],
                    "suggested_task": top_task,
                    "reason": f"同文档多数投票主域为{top_task}({top_cnt}段)",
                    "DocumentID": r.get("DocumentID", ""),
                    "Title": r.get("Title", "") or r.get("DocumentKey", ""),
                    "text_preview": r["text"][:100],
                })
                continue
        doc_consistent_rows.append(r)

    all_rows = doc_consistent_rows
    print(f"[领域纯度防火墙] 拦截明显跨领域错标 {len(misassigned_audit):,} 条（剩余 {len(all_rows):,} 条）")

    # 2c) 计算 DAPT 领域专有度与 6x6 词汇重叠矩阵
    spec_scores, overlap_matrix = compute_domain_specificity_scores(all_rows, vocab_top_k=vocab_top_k)
    for r in all_rows:
        r["domain_specificity"] = spec_scores.get(r["text_key"], 0.0)

    # 2d) 对金标也执行强离群预警拦截（若与其他领域相似度明显高于本域，spec < -0.08，拦截进审计表）
    gold_guard_rows: list[dict[str, Any]] = []
    for r in all_rows:
        if r["is_gold"] and float(r["domain_specificity"]) < -0.08:
            misassigned_audit.append({
                "text_key": r["text_key"],
                "is_gold": True,
                "assigned_task": r["task"],
                "suggested_task": "REVIEW",
                "reason": f"金标领域专有度极低({r['domain_specificity']:.4f}<-0.08，疑似跨域错标)",
                "DocumentID": r.get("DocumentID", ""),
                "Title": r.get("Title", "") or r.get("DocumentKey", ""),
                "text_preview": r["text"][:100],
            })
            continue
        gold_guard_rows.append(r)
    all_rows = gold_guard_rows

    # 3. 领域专有度过滤（剔除各域非金标中专有度最低的通用行政套话）
    dropped_boilerplate: Counter[str] = Counter()
    kept_rows: list[dict[str, Any]] = []
    if cfg["domain_specificity"].get("enabled", True) and drop_ratio > 0:
        by_task_nongold: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in all_rows:
            if r["is_gold"]:
                kept_rows.append(r)
            else:
                by_task_nongold[r["task"]].append(r)
        for task, items in sorted(by_task_nongold.items()):
            items.sort(key=lambda x: x["domain_specificity"])
            cut = int(len(items) * drop_ratio)
            dropped_boilerplate[task] = cut
            kept_rows.extend(items[cut:])
    else:
        kept_rows = all_rows

    print(f"[领域专有度去套话] 剔除通用套话 {sum(dropped_boilerplate.values()):,} 条，保留 {len(kept_rows):,} 条")

    # 4. 全局 DocumentID 硬隔离切分（0 跨拆分 DocumentID 重叠）
    doc_to_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in kept_rows:
        doc_to_rows[r["doc_group_id"]].append(r)

    # 每个文档按主领域 + 是否含金标分组，再做确定性切分
    doc_buckets: dict[tuple[str, bool], list[str]] = defaultdict(list)
    for dgid, drows in doc_to_rows.items():
        main_task = Counter(x["task"] for x in drows).most_common(1)[0][0]
        has_gold = any(x["is_gold"] for x in drows)
        doc_buckets[(main_task, has_gold)].append(dgid)

    train_doc_ratio = float(cfg["doc_split"].get("train_doc_ratio", 0.70))
    gold_test_doc_ratio = float(cfg["doc_split"].get("gold_test_doc_ratio", 0.75))

    doc_split_map: dict[str, str] = {}
    for (task, has_gold), dgids in sorted(doc_buckets.items()):
        dgids_sorted = sorted(dgids)
        rng.shuffle(dgids_sorted)
        if has_gold:
            # 含金标的文档优先分配给 test 作为无偏真值锚点
            n_test = max(1, round(len(dgids_sorted) * gold_test_doc_ratio)) if len(dgids_sorted) > 1 else len(dgids_sorted)
            for d in dgids_sorted[:n_test]:
                doc_split_map[d] = "test"
            for d in dgids_sorted[n_test:]:
                doc_split_map[d] = "train"
        else:
            n_train = round(len(dgids_sorted) * train_doc_ratio)
            for d in dgids_sorted[:n_train]:
                doc_split_map[d] = "train"
            for d in dgids_sorted[n_train:]:
                doc_split_map[d] = "test"

    # 5. Dataset Cartography 分层
    c_cfg = cfg["cartography"]
    train_pool: list[dict[str, Any]] = []
    test_pool: list[dict[str, Any]] = []
    tier_stats: dict[str, Counter[str]] = defaultdict(Counter)

    for r in kept_rows:
        sp = doc_split_map[r["doc_group_id"]]
        r["new_split"] = sp
        tier, meta = classify_cartography_bucket(
            r,
            easy_min_prob=float(c_cfg.get("easy_min_prob", 0.85)),
            medium_min_prob=float(c_cfg.get("medium_min_prob", 0.60)),
            medium_agree_mean_prob=float(c_cfg.get("medium_agree_mean_prob", 0.70)),
        )
        r["cartography_tier"] = tier
        r.update(meta)
        # 候选标签（供 Hard 队列按类均衡抽样）
        pr = _norm_label(r.get("pred_roberta"))
        pq = _norm_label(r.get("pred_qwen"))
        p_r = float(r.get("prob_roberta", 0.0))
        p_q = float(r.get("prob_qwen", 0.0))
        if r["is_gold"]:
            cand = r["label"]
        elif pr and pq:
            cand = pr if p_r >= p_q else pq
        else:
            cand = r.get("orig_R1") or pr or pq or "W"
        r["candidate_label"] = cand

        tier_stats[f"{r['task']}|{sp}"][tier] += 1
        if sp == "train":
            train_pool.append(r)
        else:
            test_pool.append(r)

    # 校验文档级隔离
    tr_docs = {r["doc_group_id"] for r in train_pool}
    te_docs = {r["doc_group_id"] for r in test_pool}
    assert len(tr_docs & te_docs) == 0, "DocumentID 硬隔离失败！"

    # 6. 按需导出待异构双强对抗标注的 Hard 队列（控制 API 预算）
    buf = float(cfg["adversarial_queue"].get("buffer_multiplier", 1.35))
    tr_hard_need = math.ceil(cfg["train_quota"]["per_class"] * cfg["train_quota"]["hard_verified_ratio"] * buf)
    te_hard_need = math.ceil(cfg["test_quota"]["per_class"] * cfg["test_quota"]["hard_ratio"] * buf)

    hard_buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in train_pool + test_pool:
        if r["cartography_tier"] == "hard":
            hard_buckets[(r["task"], r["new_split"], r["candidate_label"])].append(r)

    hard_queue: list[dict[str, Any]] = []
    for k in sorted(TRAIN_DOMAINS.keys()):
        task = f"D{k}_{TRAIN_DOMAINS[k]}"
        for sp, quota in (("test", te_hard_need), ("train", tr_hard_need)):
            for lb in LABELS:
                cands = hard_buckets[(task, sp, lb)]
                # 优先挑“双师真分歧 + 高领域专有度”的边界难例，而非纯乱码噪声
                cands.sort(
                    key=lambda x: (
                        0 if not x.get("agree_teachers", False) else 1,
                        -float(x.get("domain_specificity", 0.0)),
                        float(x.get("p_gap", 0.0)),
                    )
                )
                hard_queue.extend(cands[:quota])

    # 写入输出
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "train_pool.jsonl", train_pool)
    write_jsonl(out_dir / "test_pool.jsonl", test_pool)
    write_jsonl(out_dir / "gold_other_domains.jsonl", gold_other_domains)
    write_jsonl(out_dir / "hard_adversarial_queue.jsonl", hard_queue)
    write_csv(
        out_dir / "domain_misassignment_audit.csv",
        misassigned_audit,
        ["text_key", "is_gold", "assigned_task", "suggested_task", "reason", "DocumentID", "Title", "text_preview"],
    )

    queue_csv_rows = []
    for idx, r in enumerate(hard_queue, 1):
        queue_csv_rows.append(
            {
                "queue_id": f"H{idx:04d}",
                "text_key": r["text_key"],
                "task": r["task"],
                "new_split": r["new_split"],
                "candidate_label": r["candidate_label"],
                "orig_R1": r.get("orig_R1", ""),
                "pred_roberta": r.get("pred_roberta", ""),
                "prob_roberta": r.get("prob_roberta", ""),
                "pred_qwen": r.get("pred_qwen", ""),
                "prob_qwen": r.get("prob_qwen", ""),
                "domain_specificity": r.get("domain_specificity", ""),
                "DocumentID": r.get("DocumentID", ""),
                "Title": r.get("Title", ""),
                "text": r["text"],
            }
        )
    write_csv(
        out_dir / "hard_adversarial_queue.csv",
        queue_csv_rows,
        [
            "queue_id", "text_key", "task", "new_split", "candidate_label",
            "orig_R1", "pred_roberta", "prob_roberta", "pred_qwen", "prob_qwen",
            "domain_specificity", "DocumentID", "Title", "text",
        ],
    )

    summary = {
        "total_kept_rows": len(kept_rows),
        "train_pool_rows": len(train_pool),
        "test_pool_rows": len(test_pool),
        "train_unique_docs": len(tr_docs),
        "test_unique_docs": len(te_docs),
        "cross_split_doc_overlap": 0,
        "dropped_misassigned_domain_count": len(misassigned_audit),
        "dropped_boilerplate_by_task": dict(dropped_boilerplate),
        "hard_adversarial_queue_total": len(hard_queue),
        "hard_queue_by_split": dict(Counter(r["new_split"] for r in hard_queue)),
        "cartography_counts": {k: dict(v) for k, v in sorted(tier_stats.items())},
        "vocab_overlap_matrix": overlap_matrix,
    }
    (out_dir / "step1_cartography_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 生成简明 Markdown 报告
    md_lines = [
        "# Step 1 数据地图与文档硬隔离报告",
        "",
        f"- **保留总样本**：{len(kept_rows):,} 条（Train 池 `{len(train_pool):,}` / Test 池 `{len(test_pool):,}`）",
        f"- **文档级硬隔离**：Train 独立文档 `{len(tr_docs):,}` 份，Test 独立文档 `{len(te_docs):,}` 份，跨拆分重叠 **`0`** 份",
        f"- **领域纯度防火墙**：拦截跨领域错标 `{len(misassigned_audit):,}` 条（明细见 `domain_misassignment_audit.csv`）",
        f"- **领域专有度过滤**：共剔除通用行政套话 `{sum(dropped_boilerplate.values()):,}` 条",
        f"- **导出双强对抗标注队列**：共 **`{len(hard_queue):,}`** 条（`test={summary['hard_queue_by_split'].get('test', 0)}`, `train={summary['hard_queue_by_split'].get('train', 0)}`）",
        "",
        "## 各领域 Cartography 难度分布",
        "",
        "| 领域 | 拆分 | Gold | Easy | Medium | Hard | 合计 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in sorted(TRAIN_DOMAINS.keys()):
        task = f"D{k}_{TRAIN_DOMAINS[k]}"
        for sp in ("train", "test"):
            c = tier_stats[f"{task}|{sp}"]
            tot = sum(c.values())
            md_lines.append(
                f"| {task} | {sp} | {c['gold']} | {c['easy']} | {c['medium']} | {c['hard']} | {tot} |"
            )
    (out_dir / "step1_cartography_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"[完成] Step 1 输出已写入 {out_dir}")
    print(f"[待对抗标注队列] {len(hard_queue):,} 条 -> {out_dir / 'hard_adversarial_queue.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
