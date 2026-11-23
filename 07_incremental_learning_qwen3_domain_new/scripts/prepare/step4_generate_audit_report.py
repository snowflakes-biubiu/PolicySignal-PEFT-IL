# -*- coding: utf-8 -*-
"""Step 4：新版 D1–D6 领域增量数据集全量质量审计与评估报告生成器。

输出：
1. reports/DOMAIN_NEW_AUDIT_REPORT.md（论文级数据构建审计报告）
2. reports/domain_new_audit_metrics.json（完整结构化指标，便于画图/入表）

审计维度：
1. 零泄露校验：文本去重重叠、DocumentID 跨拆分重叠；
2. 领域专属分布特征：6×6 跨领域词汇重叠矩阵 (DAPT) 与领域专有度均值/中位数；
3. Cartography 难度分层与标签来源分布（Gold / Easy / Medium / Hard）；
4. 样本权重对齐与文本长度分布（含 ≥768 长文本占比）；
5. 异构双强对抗标注一致性（Gemini vs Claude Cohen's κ）与人工抽检一致性（Human vs Consensus κ）。
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from domain_new_common import (
    LABELS,
    NEW_ROOT,
    TRAIN_DOMAINS,
    cohen_kappa,
    compute_domain_specificity_scores,
    read_jsonl,
)


def _pct(part: int, whole: int) -> str:
    return f"{(part / whole * 100):.1f}%" if whole > 0 else "0.0%"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Step 4：生成新版 D1–D6 数据集质量审计与评估报告")
    ap.add_argument("--data-dir", type=Path, default=NEW_ROOT / "data" / "domain_clean")
    ap.add_argument("--stage1-dir", type=Path, default=NEW_ROOT / "data" / "stage1_pools")
    ap.add_argument("--stage2-dir", type=Path, default=NEW_ROOT / "data" / "stage2_adversarial")
    ap.add_argument("--report-dir", type=Path, default=NEW_ROOT / "reports")
    args = ap.parse_args()

    data_dir = args.data_dir
    report_dir = args.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)

    train_by_task: dict[str, list[dict[str, Any]]] = {}
    test_by_task: dict[str, list[dict[str, Any]]] = {}
    all_train: list[dict[str, Any]] = []
    all_test: list[dict[str, Any]] = []

    for k in sorted(TRAIN_DOMAINS.keys()):
        task = f"D{k}_{TRAIN_DOMAINS[k]}"
        tr = read_jsonl(data_dir / f"{task}_train.jsonl")
        te = read_jsonl(data_dir / f"{task}_test.jsonl")
        train_by_task[task] = tr
        test_by_task[task] = te
        all_train.extend(tr)
        all_test.extend(te)

    # 1. 零泄露校验
    tr_tks = {r["text_key"] for r in all_train}
    te_tks = {r["text_key"] for r in all_test}
    tr_docs = {r["doc_group_id"] for r in all_train if r.get("doc_group_id")}
    te_docs = {r["doc_group_id"] for r in all_test if r.get("doc_group_id")}
    text_overlap = len(tr_tks & te_tks)
    doc_overlap = len(tr_docs & te_docs)

    # 2. 基于最终组装好的数据集重算 6x6 跨领域词汇重叠矩阵 (DAPT)
    _, overlap_matrix = compute_domain_specificity_scores(all_train + all_test, vocab_top_k=1500)
    tasks = sorted(overlap_matrix.keys())
    off_diag = [
        overlap_matrix[t1][t2]
        for t1 in tasks
        for t2 in tasks
        if t1 != t2
    ]
    mean_off_diag = round(sum(off_diag) / max(len(off_diag), 1), 4)

    # 3. 汇总 Stage 2 对抗标注指标 + 人工抽检 Cohen's Kappa
    s2_summary_path = args.stage2_dir / "step2_adversarial_summary.json"
    s2_summary = json.loads(s2_summary_path.read_text(encoding="utf-8")) if s2_summary_path.is_file() else {}

    human_audit_kappa = None
    human_audit_agree = None
    human_audit_n = 0
    audit_csv = args.stage2_dir / "consensus_audit_sample_100.csv"
    if audit_csv.is_file():
        y_llm, y_hum = [], []
        with audit_csv.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                la = str(row.get("adversarial_label") or "").strip().upper()
                lh = str(row.get("human_verify_label") or "").strip().upper()
                if la in LABELS and lh in LABELS:
                    y_llm.append(la)
                    y_hum.append(lh)
        if y_llm:
            human_audit_n = len(y_llm)
            human_audit_agree = round(sum(1 for a, b in zip(y_llm, y_hum) if a == b) / human_audit_n, 4)
            human_audit_kappa = cohen_kappa(y_llm, y_hum)

    # 4. 逐域逐拆分指标
    per_domain_metrics: list[dict[str, Any]] = []
    for task in sorted(train_by_task.keys()):
        for sp_name, recs in (("train", train_by_task[task]), ("test", test_by_task[task])):
            n = len(recs)
            tc = Counter(r.get("difficulty_tier", "unknown") for r in recs)
            lc = Counter(r.get("label", "") for r in recs)
            lens = [int(r.get("text_len", len(r.get("text", "")))) for r in recs] or [0]
            specs = [float(r["domain_specificity"]) for r in recs if r.get("domain_specificity") is not None]
            avg_w = round(sum(float(r.get("sample_weight", 1.0)) for r in recs) / max(n, 1), 4)
            long_cnt = sum(1 for x in lens if x >= 768)
            per_domain_metrics.append(
                {
                    "task": task,
                    "split": sp_name,
                    "total": n,
                    "W": lc["W"],
                    "R": lc["R"],
                    "N": lc["N"],
                    "gold": tc["gold"],
                    "easy": tc["easy"],
                    "medium": tc["medium"],
                    "hard": tc["hard"],
                    "avg_weight": avg_w,
                    "mean_len": round(statistics.mean(lens), 1),
                    "p90_len": sorted(lens)[min(len(lens) - 1, int(len(lens) * 0.9))],
                    "long_768_ratio": round(long_cnt / max(n, 1), 4),
                    "mean_specificity": round(statistics.mean(specs), 4) if specs else None,
                }
            )

    # 保存结构化 JSON
    metrics_json = {
        "totals": {"train": len(all_train), "test": len(all_test)},
        "leakage_audit": {
            "cross_split_text_overlap": text_overlap,
            "cross_split_doc_overlap": doc_overlap,
            "train_unique_docs": len(tr_docs),
            "test_unique_docs": len(te_docs),
            "passed": text_overlap == 0 and doc_overlap == 0,
        },
        "domain_shift_dapt": {
            "mean_off_diagonal_vocab_overlap": mean_off_diag,
            "vocab_overlap_matrix": overlap_matrix,
        },
        "adversarial_annotation": {
            **s2_summary,
            "human_spotcheck_n": human_audit_n,
            "human_spotcheck_agree_rate": human_audit_agree,
            "human_spotcheck_cohen_kappa": human_audit_kappa,
        },
        "per_domain_metrics": per_domain_metrics,
    }
    (report_dir / "domain_new_audit_metrics.json").write_text(
        json.dumps(metrics_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 生成论文级 Markdown 审计报告
    test_tc = Counter(r.get("difficulty_tier", "") for r in all_test)
    train_tc = Counter(r.get("difficulty_tier", "") for r in all_train)
    md = [
        "# 07_incremental_learning_qwen3_domain_new 数据集构建与质量审计报告",
        "",
        "## 1. 核心合规与零泄露校验",
        "",
        f"- **总规模**：Train `{len(all_train):,}` 条（6 域 × 600） | Test `{len(all_test):,}` 条（6 域 × 300）",
        f"- **跨拆分文本重叠 (`text_key`)**：**`{text_overlap}`** 条（{'✅ 通过' if text_overlap == 0 else '❌ 失败'}）",
        f"- **跨拆分文档重叠 (`DocumentID`)**：**`{doc_overlap}`** 份（Train 独立文档 `{len(tr_docs):,}` / Test 独立文档 `{len(te_docs):,}`，{'✅ 严格文档级硬隔离通过' if doc_overlap == 0 else '❌ 存在泄露'}）",
        f"- **跨领域高频词平均重叠度 (DAPT Off-Diagonal Overlap)**：**`{mean_off_diag*100:.2f}%`**（数值越低说明 6 域词汇分布偏移越显著）",
        "",
        "## 2. Dataset Cartography 难度分层总览",
        "",
        f"- **Train 组成**：Gold `{train_tc['gold']}` ({_pct(train_tc['gold'], len(all_train))}) | Easy `{train_tc['easy']}` ({_pct(train_tc['easy'], len(all_train))}) | Medium `{train_tc['medium']}` ({_pct(train_tc['medium'], len(all_train))}) | Hard(已定标) `{train_tc['hard']}` ({_pct(train_tc['hard'], len(all_train))})",
        f"- **Test 组成**：Gold `{test_tc['gold']}` ({_pct(test_tc['gold'], len(all_test))}) | Easy `{test_tc['easy']}` ({_pct(test_tc['easy'], len(all_test))}) | Medium `{test_tc['medium']}` ({_pct(test_tc['medium'], len(all_test))}) | Hard(已定标) `{test_tc['hard']}` ({_pct(test_tc['hard'], len(all_test))})",
        "",
        "| 领域 | 拆分 | 总数 | W/R/N | Gold | Easy | Medium | Hard | 均值权重 | 平均字长 | ≥768占比 | 领域专有度 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in per_domain_metrics:
        spec_s = f"{m['mean_specificity']:.4f}" if m["mean_specificity"] is not None else "—"
        md.append(
            f"| {m['task']} | {m['split']} | {m['total']} | {m['W']}/{m['R']}/{m['N']} | "
            f"{m['gold']} | {m['easy']} | {m['medium']} | {m['hard']} | "
            f"{m['avg_weight']:.4f} | {m['mean_len']:.0f} | {m['long_768_ratio']*100:.1f}% | {spec_s} |"
        )

    md.extend(
        [
            "",
            "## 3. 6×6 跨领域高频词重叠矩阵（DAPT 分布偏移体检）",
            "",
            "| 领域 | " + " | ".join(t.split("_")[0] for t in tasks) + " |",
            "| :--- | " + " | ".join(":---:" for _ in tasks) + " |",
        ]
    )
    for t1 in tasks:
        vals = " | ".join(f"{overlap_matrix[t1][t2]*100:.1f}%" for t2 in tasks)
        md.append(f"| {t1} | {vals} |")

    md.extend(
        [
            "",
            "## 4. 异构双强对抗标注与人工核验一致性",
            "",
            f"- **对抗模型**：Model A = `{s2_summary.get('model_a', 'N/A')}` vs Model B = `{s2_summary.get('model_b', 'N/A')}`",
            f"- **总标注量**：`{s2_summary.get('total_annotated', 0)}` 条 | 双强直接共识：`{s2_summary.get('consensus_count', 0)}` 条（原始一致率 `{float(s2_summary.get('raw_agreement_rate', 0))*100:.1f}%`，**Cohen's κ = `{s2_summary.get('cohen_kappa_model_a_vs_b', 'N/A')}`**）",
            f"- **对抗分歧量**：`{s2_summary.get('disagreement_count', 0)}` 条（导出至 `adversarial_disagreement_for_human.csv` 供人工终裁）",
            f"- **共识人工抽检 (`consensus_audit_sample_100.csv`)**：已核验 `{human_audit_n}` 条 | 人机一致率 `{f'{human_audit_agree*100:.1f}%' if human_audit_agree is not None else '待填写'}` | **Human-vs-LLM Cohen's κ = `{human_audit_kappa if human_audit_kappa is not None else '待填写'}`**",
        ]
    )

    report_path = report_dir / "DOMAIN_NEW_AUDIT_REPORT.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[完成] 评估报告已生成 -> {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
