# -*- coding: utf-8 -*-
"""Step 2A：领域增量双师本地打分与五级分层分流（GPU 端执行）。

复用时间增量阶段已训练好的 Level-1 双师模型（RoBERTa-large len=512 + Qwen3-4B len=1024），
对 Step 1C 通过领域核验的候选池（domain_pool_verified.jsonl）执行一次性打分与缓存，
并严格按五级体系分流：
  - Tier 1 (human_gold): 金标段落按 D1–D6 短板效应统一上限，多余金标导出全局锚定池
  - Tier 3 (triple_consensus): orig_R1 == pred_roberta == pred_qwen 且双师均 >= 0.75
  - Tier 4 候选纠偏队列: pred_roberta == pred_qwen != orig_R1 且 min_p1>=0.85, mean_p1>=0.88 -> 导出交 Gemini 校验
  - Tier 5 难样本池: 其余分歧/低置信样本 -> 仅对仍有缺口的桶导出交 Claude+Gemini 联合判别 (Tier 2)

用法示例：
    python 07_incremental_learning_qwen3_time/scripts/prepare/domain_step2/step2a_dual_teacher_score_and_split.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

STEP2_DIR = Path(__file__).resolve().parent
PREPARE_DIR = STEP2_DIR.parent
SCRIPTS_DIR = PREPARE_DIR.parent
IL07_ROOT = SCRIPTS_DIR.parent
PROJECT_ROOT = IL07_ROOT.parent

for _p in (str(PREPARE_DIR), str(SCRIPTS_DIR), str(STEP2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import il_07_common as I  # noqa: E402
from build_07_gold_clean_datasets import (  # noqa: E402
    ensure_l1_teachers,
    score_records_with_dual_teachers,
)

TRAIN_DOMAINS = I.TRAIN_DOMAINS
DOM_TO_TASK = {dom: f"D{k}_{dom}" for k, dom in TRAIN_DOMAINS.items()}
LABELS = ("W", "R", "N")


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
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Step 2A：领域候选池双师打分与五级分层导出")
    ap.add_argument(
        "--step1-dir",
        type=Path,
        default=IL07_ROOT / "data" / "domain_step1",
        help="Step 1 输出目录（含 gold_domain_annotated.jsonl 与 domain_pool_verified.jsonl）",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=IL07_ROOT / "data" / "domain_step2",
        help="Step 2 输出目录",
    )
    ap.add_argument("--config", type=Path, default=I.IL07_CONFIG)
    ap.add_argument("--train-quota", type=int, default=200, help="每域训练集每类配额（默认 200）")
    ap.add_argument("--test-quota", type=int, default=100, help="每域测试集每类配额（默认 100）")
    ap.add_argument("--triple-min-prob", type=float, default=0.75, help="三方共识双师最低置信度")
    ap.add_argument("--relabel-min-p1", type=float, default=0.85, help="双师纠偏单师最低置信度")
    ap.add_argument("--relabel-min-mean", type=float, default=0.88, help="双师纠偏均值最低置信度")
    ap.add_argument("--rescore", action="store_true", help="忽略已有打分缓存，强制重新 GPU 推理")
    ap.add_argument("--smoke", action="store_true", help="使用 smoke 教师路径（仅调试）")
    args = ap.parse_args()

    cfg = I.read_json(args.config)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gold_path = args.step1_dir / "gold_domain_annotated.jsonl"
    pool_path = args.step1_dir / "domain_pool_verified.jsonl"
    if not gold_path.is_file() or not pool_path.is_file():
        raise FileNotFoundError(f"未找到 Step 1 输出文件，请检查 {args.step1_dir}")

    gold_rows = read_jsonl(gold_path)
    pool_rows = read_jsonl(pool_path)
    print(f"[加载完成] 金标 {len(gold_rows):,} 条，已核验候选池 {len(pool_rows):,} 条")

    # 1. 处理 Tier 1 金标短板效应对齐
    gold_buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    gold_other: list[dict[str, Any]] = []
    for r in gold_rows:
        dom = r.get("para_domain", "")
        if dom in DOM_TO_TASK:
            sp = "test" if r.get("gold_split") == "validation" else "train"
            lb = str(r.get("label") or "").strip().upper()
            if lb in LABELS:
                item = dict(r)
                item["task"] = DOM_TO_TASK[dom]
                item["split"] = sp
                item["tier"] = "tier1_human_gold"
                item["sample_weight"] = 1.00
                gold_buckets[(item["task"], sp, lb)].append(item)
                continue
        gold_other.append(r)

    shortboard_caps: dict[tuple[str, str], int] = {}
    for sp in ("train", "test"):
        for lb in LABELS:
            vals = [len(gold_buckets[(f"D{k}_{dom}", sp, lb)]) for k, dom in TRAIN_DOMAINS.items()]
            shortboard_caps[(sp, lb)] = min(vals) if vals else 0

    tier1_anchored: list[dict[str, Any]] = []
    tier1_excess: list[dict[str, Any]] = list(gold_other)
    tier1_cnt: Counter[tuple[str, str, str]] = Counter()
    for k, dom in sorted(TRAIN_DOMAINS.items()):
        task = f"D{k}_{dom}"
        for sp in ("train", "test"):
            for lb in LABELS:
                cap = shortboard_caps[(sp, lb)]
                items = sorted(
                    gold_buckets[(task, sp, lb)],
                    key=lambda x: (-float(x.get("domain_confidence", 0.0)), x.get("text_key", "")),
                )
                tier1_anchored.extend(items[:cap])
                tier1_excess.extend(items[cap:])
                tier1_cnt[(task, sp, lb)] = min(len(items), cap)

    write_jsonl(args.out_dir / "tier1_gold_anchored.jsonl", tier1_anchored)
    write_jsonl(args.out_dir / "tier1_gold_excess_pool.jsonl", tier1_excess)
    print(f"[Tier 1 短板对齐] 锚定 {len(tier1_anchored)} 条，溢出转全局锚定/其他域 {len(tier1_excess)} 条")

    # 2. 双师 GPU 打分（带缓存）
    scored_cache_path = args.out_dir / "domain_pool_scored.jsonl"
    cached_by_tk: dict[str, dict[str, Any]] = {}
    if not args.rescore and scored_cache_path.is_file():
        for r in read_jsonl(scored_cache_path):
            if r.get("text_key") and r.get("pred_roberta") and r.get("pred_qwen"):
                cached_by_tk[r["text_key"]] = r
        print(f"[打分缓存] 已加载 {len(cached_by_tk):,} 条历史双师打分")

    to_score = [r for r in pool_rows if r["text_key"] not in cached_by_tk]
    if to_score:
        # 云主机已缓存训练好的 RoBERTa-large + Qwen3-4B 双师，传空 gold 列表直接复用缓存；
        # 若缓存缺失，回退用 L1 金标训练（ensure_l1_teachers 会自行构建）。
        import build_07_gold_clean_datasets as B
        gold_train = B.build_combined_gold_pools(cfg)[0]
        teacher_dirs = ensure_l1_teachers(cfg, gold_train, smoke=args.smoke)
        newly_scored = score_records_with_dual_teachers(to_score, teacher_dirs, cfg)
        for r in newly_scored:
            cached_by_tk[r["text_key"]] = r
        all_scored = [cached_by_tk[r["text_key"]] for r in pool_rows if r["text_key"] in cached_by_tk]
        write_jsonl(scored_cache_path, all_scored)
    else:
        all_scored = [cached_by_tk[r["text_key"]] for r in pool_rows]

    # 3. 按五级规则分流
    tier3_rows: list[dict[str, Any]] = []
    tier4_queue: list[dict[str, Any]] = []
    tier5_pool: list[dict[str, Any]] = []

    tier3_cnt: Counter[tuple[str, str, str]] = Counter()
    tier4_cnt: Counter[tuple[str, str, str]] = Counter()
    tier5_cnt: Counter[tuple[str, str, str]] = Counter()

    for r in all_scored:
        orig = str(r.get("orig_R1") or "").strip().upper()
        pr = str(r.get("pred_roberta") or "").strip().upper()
        pq = str(r.get("pred_qwen") or "").strip().upper()
        p_r = float(r.get("prob_roberta", 0.0))
        p_q = float(r.get("prob_qwen", 0.0))
        task, sp = r["task"], r["split"]

        item = dict(r)
        if orig in LABELS and pr == orig and pq == orig and p_r >= args.triple_min_prob and p_q >= args.triple_min_prob:
            item["tier"] = "tier3_triple_consensus"
            item["label"] = orig
            item["sample_weight"] = 0.90
            tier3_rows.append(item)
            tier3_cnt[(task, sp, orig)] += 1
        elif pr in LABELS and pr == pq and pr != orig and min(p_r, p_q) >= args.relabel_min_p1 and (p_r + p_q) / 2.0 >= args.relabel_min_mean:
            item["tier"] = "tier4_gemini_verify_queue"
            item["pred_dual"] = pr
            item["label"] = pr
            tier4_queue.append(item)
            tier4_cnt[(task, sp, pr)] += 1
        else:
            item["tier"] = "tier5_hard_ambiguous"
            tier5_pool.append(item)
            tier5_cnt[(task, sp, orig if orig in LABELS else "W")] += 1

    write_jsonl(args.out_dir / "tier3_triple_consensus.jsonl", tier3_rows)
    write_jsonl(args.out_dir / "tier4_gemini_verify_queue.jsonl", tier4_queue)
    write_jsonl(args.out_dir / "tier5_hard_ambiguous_pool.jsonl", tier5_pool)

    # 导出轻量 CSV 供 Gemini 校验 Tier 4 纠偏队列
    t4_csv_rows = []
    for idx, r in enumerate(tier4_queue, 1):
        t4_csv_rows.append({
            "item_id": f"DT4_{idx:04d}",
            "text_key": r["text_key"],
            "task": r["task"],
            "split": r["split"],
            "era": r["era"],
            "orig_R1": r["orig_R1"],
            "pred_dual": r["pred_dual"],
            "prob_roberta": r["prob_roberta"],
            "prob_qwen": r["prob_qwen"],
            "Title": r.get("Title", ""),
            "text": r["text"],
        })
    write_csv(
        args.out_dir / "domain_tier4_gemini_verify_queue.csv",
        t4_csv_rows,
        ["item_id", "text_key", "task", "split", "era", "orig_R1", "pred_dual", "prob_roberta", "prob_qwen", "Title", "text"],
    )

    # 4. 核算缺口，仅为仍有缺口的桶导出 Tier 2 (Claude+Gemini联合判别) 候选
    tier5_by_bucket: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in tier5_pool:
        # 优先按双师中较高置信指向归桶，方便定向补缺
        pr, pq = r.get("pred_roberta", ""), r.get("pred_qwen", "")
        p_r, p_q = float(r.get("prob_roberta", 0.0)), float(r.get("prob_qwen", 0.0))
        cand_lb = pr if p_r >= p_q else pq
        if cand_lb not in LABELS:
            cand_lb = r.get("orig_R1", "W")
        tier5_by_bucket[(r["task"], r["split"], cand_lb)].append(r)

    t2_csv_rows = []
    t2_idx = 1
    lines = [
        "# 领域增量 Step 2A：双师打分与五级分层路由汇总报告",
        "",
        f"- 核验候选池总数：{len(all_scored):,} | Tier 1 锚定金标：{len(tier1_anchored):,}（短板上限：`train={shortboard_caps}`）",
        f"- Tier 3 三方共识：**{len(tier3_rows):,}** | Tier 4 待 Gemini 校验纠偏队列：**{len(tier4_queue):,}** | Tier 5 难样本池：**{len(tier5_pool):,}**",
        "",
        "| 域 | split | 类 | 目标 | Tier1金标 | Tier3共识 | T1+T3合计 | Tier4纠偏候选 | Tier5池 | 是否需Tier2补缺 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for k, dom in sorted(TRAIN_DOMAINS.items()):
        task = f"D{k}_{dom}"
        for sp in ("train", "test"):
            quota = args.train_quota if sp == "train" else args.test_quota
            for lb in LABELS:
                c1 = tier1_cnt[(task, sp, lb)]
                c3 = tier3_cnt[(task, sp, lb)]
                c4 = tier4_cnt[(task, sp, lb)]
                c5 = len(tier5_by_bucket[(task, sp, lb)])
                base_have = c1 + c3
                deficit_after_t4 = max(0, quota - (base_have + c4))
                need_note = "充足" if base_have >= quota else (
                    f"靠Tier4可补(缺{quota - base_have})" if deficit_after_t4 == 0 else f"需Tier2补 {deficit_after_t4}+"
                )
                lines.append(
                    f"| {task} | {sp} | {lb} | {quota} | {c1} | {c3} | {base_have} | {c4} | {c5} | {need_note} |"
                )
                if base_have < quota:
                    # 导出 (quota - base_have) * 2 倍的 Tier5 候选供联合判别（含少量冗余防淘汰）
                    want_export = min(c5, max(20, (quota - base_have) * 2))
                    cands = sorted(
                        tier5_by_bucket[(task, sp, lb)],
                        key=lambda x: -max(float(x.get("prob_roberta", 0.0)), float(x.get("prob_qwen", 0.0))),
                    )[:want_export]
                    for r in cands:
                        t2_csv_rows.append({
                            "item_id": f"DT2_{t2_idx:04d}",
                            "text_key": r["text_key"],
                            "task": r["task"],
                            "split": r["split"],
                            "era": r["era"],
                            "orig_R1": r.get("orig_R1", ""),
                            "pred_roberta": r.get("pred_roberta", ""),
                            "prob_roberta": r.get("prob_roberta", ""),
                            "pred_qwen": r.get("pred_qwen", ""),
                            "prob_qwen": r.get("prob_qwen", ""),
                            "Title": r.get("Title", ""),
                            "text": r["text"],
                        })
                        t2_idx += 1

    write_csv(
        args.out_dir / "domain_tier2_llm_joint_queue.csv",
        t2_csv_rows,
        ["item_id", "text_key", "task", "split", "era", "orig_R1", "pred_roberta", "prob_roberta", "pred_qwen", "prob_qwen", "Title", "text"],
    )
    summary_md = args.out_dir / "domain_step2a_routing_summary.md"
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[导出完成] Tier 4 校验队列：{len(t4_csv_rows)} 条 -> domain_tier4_gemini_verify_queue.csv")
    print(f"[导出完成] Tier 2 联合判别队列：{len(t2_csv_rows)} 条 -> domain_tier2_llm_joint_queue.csv")
    print(f"[汇总报告] {summary_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
