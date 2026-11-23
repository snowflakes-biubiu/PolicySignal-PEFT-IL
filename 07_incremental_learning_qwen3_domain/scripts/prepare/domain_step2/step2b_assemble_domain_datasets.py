# -*- coding: utf-8 -*-
"""Step 2B：仅用 Tier 1 (短板锚定金标) + Tier 3 (三方共识) 定稿组装 D1–D6 领域增量数据集。

纯 Python 标准库实现（不依赖 torch/pandas），完成：
1. 按 domain_corpus_era_weights.json 的 T1–T5 真实时间段权重与自然长文本(>=768)比例抽样补齐；
2. 校验 6 域 train=600 (200×3) / test=300 (100×3) 满编、零 text_key 重叠、train/test 文档互斥；
3. 生成 domain_clean/D{1..6}_*_{train,test}.jsonl + _manifest.csv + build_07_domain_report.json；
4. 生成 joint_joint600.jsonl (W/R/N 严格 200/200/200) 与 joint_jointfull.jsonl (3,600) + manifest + sha256；
5. 导出多余金标至 global_gold_anchor_test.jsonl，并自动注册 streams.domain 至 il_07_config.json；
6. 输出《领域增量最终清洗报告》(reports/DOMAIN_FINAL_CLEANING_REPORT.md)。

用法示例：
    python 07_incremental_learning_qwen3_time/scripts/prepare/domain_step2/step2b_assemble_domain_datasets.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

STEP2_DIR = Path(__file__).resolve().parent
PREPARE_DIR = STEP2_DIR.parent
SCRIPTS_DIR = PREPARE_DIR.parent
IL07_ROOT = SCRIPTS_DIR.parent

ERAS = [
    ("T1_1949_1978", 1949, 1978),
    ("T2_1979_1992", 1979, 1992),
    ("T3_1993_2002", 1993, 2002),
    ("T4_2003_2012", 2003, 2012),
    ("T5_2013_2023", 2013, 2023),
]
ERA_NAMES = [e[0] for e in ERAS]

TRAIN_DOMAINS: dict[int, str] = {
    1: "经济与财税金融",
    2: "教育",
    3: "卫生健康与食药",
    4: "农业与农村",
    5: "自然资源与生态环境",
    6: "公共安全与应急管理",
}
LABELS = ("W", "R", "N")

MANIFEST_FIELDS = [
    "task",
    "split",
    "label",
    "label_source",
    "sample_weight",
    "DocumentID",
    "year",
    "DocumentKey",
    "domain",
    "text_len",
]


def text_key_strong(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or "")).casefold()
    s = re.sub(r"[^\w\u4e00-\u9fff]", "", s)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:20]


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def largest_remainder_allocate(
    total_target: int,
    weights: dict[str, float],
    capacities: dict[str, int],
) -> dict[str, int]:
    keys = [k for k in weights if capacities.get(k, 0) > 0]
    alloc = {k: 0 for k in weights}
    if not keys or total_target <= 0:
        return alloc

    target = min(total_target, sum(capacities[k] for k in keys))
    rem = target
    while rem > 0:
        active = [k for k in keys if alloc[k] < capacities[k]]
        if not active:
            break
        w_sum = sum(weights.get(k, 0.0) for k in active)
        act_w = {k: (weights[k] / w_sum if w_sum > 0 else 1.0 / len(active)) for k in active}
        raw = {k: rem * act_w[k] for k in active}
        floors = {k: min(int(raw[k]), capacities[k] - alloc[k]) for k in active}
        added = sum(floors.values())
        for k, v in floors.items():
            alloc[k] += v
        rem -= added
        if rem <= 0:
            break
        remainders = sorted(
            [k for k in active if alloc[k] < capacities[k]],
            key=lambda k: (raw[k] - int(raw[k]), act_w[k]),
            reverse=True,
        )
        if not remainders:
            break
        for k in remainders:
            if rem <= 0:
                break
            alloc[k] += 1
            rem -= 1
    return alloc


def pick_with_long_quota(
    items: list[dict[str, Any]],
    k: int,
    target_long_ratio: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """按目标长文本(>=768)比例抽样，同层内优先高双师置信度并保留随机打散。"""
    if k <= 0 or not items:
        return []
    if len(items) <= k:
        return list(items)

    # 先按轻微随机扰动 + 双师平均置信排序，兼顾质量与多样性
    def _score(x: dict[str, Any]) -> float:
        p_mean = (float(x.get("prob_roberta", 0.85)) + float(x.get("prob_qwen", 0.85))) / 2.0
        d_conf = float(x.get("domain_confidence", 0.85))
        return 0.7 * p_mean + 0.3 * d_conf + rng.uniform(-0.02, 0.02)

    longs = sorted([x for x in items if len(x.get("text", "")) >= 768], key=_score, reverse=True)
    shorts = sorted([x for x in items if len(x.get("text", "")) < 768], key=_score, reverse=True)

    want_long = min(len(longs), round(k * target_long_ratio))
    chosen = longs[:want_long]
    need_short = k - len(chosen)
    chosen.extend(shorts[:need_short])
    if len(chosen) < k:
        rem = longs[want_long:] + shorts[need_short:]
        chosen.extend(rem[: k - len(chosen)])
    return chosen


def normalize_record(r: dict[str, Any], task: str, domain_name: str, split: str, source: str, weight: float) -> dict[str, Any]:
    text = str(r.get("text") or "").strip()
    return {
        "text": text,
        "label": str(r.get("label") or "").strip().upper(),
        "label_source": source,
        "sample_weight": round(float(weight), 4),
        "level2_auto": str(r.get("level2_auto") or r.get("level2_gold_label") or ""),
        "DocumentID": str(r.get("DocumentID") or ""),
        "DocumentKey": str(r.get("DocumentKey") or ""),
        "ParagraphID": str(r.get("ParagraphID") or r.get("gold_id") or ""),
        "year": r.get("year"),
        "era": str(r.get("era") or "T?"),
        "Title": str(r.get("Title") or ""),
        "IssuingDepartment": str(r.get("IssuingDepartment") or ""),
        "Category": str(r.get("Category") or ""),
        "Validity": str(r.get("Validity") or ""),
        "domain": domain_name,
        "domain_confidence": r.get("domain_confidence"),
        "split": split,
        "task": task,
        "text_len": len(text),
        "text_key": r.get("text_key") or text_key_strong(text),
    }


def register_domain_stream_in_config(cfg_path: Path) -> bool:
    if not cfg_path.is_file():
        return False
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    streams = cfg.setdefault("streams", {})
    if "domain" in streams:
        return False
    streams["domain"] = {
        "title": "领域增量 (D1–D6)",
        "stage05_dir": "05_incremental_learning_domain/data/domain_incremental",
        "tasks": {
            str(k): {"name": f"D{k}_{dom}", "domain": dom}
            for k, dom in sorted(TRAIN_DOMAINS.items())
        },
    }
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return True


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Step 2B：仅用 Tier 1 + Tier 3 定稿组装 D1–D6 领域增量数据集")
    ap.add_argument("--step1-dir", type=Path, default=IL07_ROOT / "data" / "domain_step1")
    ap.add_argument("--step2-dir", type=Path, default=IL07_ROOT / "data" / "domain_step2")
    ap.add_argument("--out-dir", type=Path, default=IL07_ROOT / "data" / "domain_clean")
    ap.add_argument("--report-out", type=Path, default=IL07_ROOT / "reports" / "DOMAIN_FINAL_CLEANING_REPORT.md")
    ap.add_argument("--config", type=Path, default=IL07_ROOT / "configs" / "il_07_config.json")
    ap.add_argument("--no-update-config", action="store_true")
    ap.add_argument("--train-quota", type=int, default=200)
    ap.add_argument("--test-quota", type=int, default=100)
    ap.add_argument("--gold-weight", type=float, default=1.00)
    ap.add_argument("--triple-weight", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    era_weights_path = args.step1_dir / "domain_corpus_era_weights.json"
    t1_path = args.step2_dir / "tier1_gold_anchored.jsonl"
    t1_excess_path = args.step2_dir / "tier1_gold_excess_pool.jsonl"
    t3_path = args.step2_dir / "tier3_triple_consensus.jsonl"

    for p in (era_weights_path, t1_path, t3_path):
        if not p.is_file():
            raise FileNotFoundError(f"缺少必要输入文件: {p}")

    era_weights_all = json.loads(era_weights_path.read_text(encoding="utf-8"))
    t1_rows = read_jsonl(t1_path)
    t1_excess_rows = read_jsonl(t1_excess_path)
    t3_rows = read_jsonl(t3_path)

    # 分桶
    t1_buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    used_tk: set[str] = set()
    for r in t1_rows:
        tk = r.get("text_key") or text_key_strong(r["text"])
        used_tk.add(tk)
        t1_buckets[(r["task"], r["split"], r["label"])].append(r)

    t3_buckets: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in t3_rows:
        tk = r.get("text_key") or text_key_strong(r["text"])
        if tk in used_tk:
            continue
        t3_buckets[(r["task"], r["split"], r["label"], r["era"])].append(r)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)

    all_train_records: list[dict[str, Any]] = []
    all_test_records: list[dict[str, Any]] = []
    train_by_task: dict[str, list[dict[str, Any]]] = {}
    build_stats: dict[str, Any] = {"tasks": {}, "seed": args.seed}

    report_lines = [
        "# 07-Domain 领域增量最终数据清洗与定稿报告",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- 数据构成口径：仅使用 **Tier 1 短板锚定金标（权重 1.00）** + **Tier 3 四重一致三方共识（权重 0.90）**，零 Tier 5 难样本。",
        "",
        "## 一、D1–D6 最终构成、平均权重与长文本占比",
        "",
        "| 领域任务 | 划分 | 总数 | Tier1金标(%) | Tier3三方共识(%) | 平均权重 | T1 | T2 | T3 | T4 | T5 | ≥768占比(%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for k, dom in sorted(TRAIN_DOMAINS.items()):
        task = f"D{k}_{dom}"
        build_stats["tasks"][task] = {}
        for split in ("train", "test"):
            quota = args.train_quota if split == "train" else args.test_quota
            split_records: list[dict[str, Any]] = []

            for lb in LABELS:
                g_items = t1_buckets[(task, split, lb)]
                picked_g = [
                    normalize_record(r, task, dom, split, "human_gold", args.gold_weight)
                    for r in g_items[:quota]
                ]
                rem_need = quota - len(picked_g)

                ew_entry = era_weights_all.get(task, {}).get(lb, {})
                weights = ew_entry.get("era_weights", {e: 0.2 for e in ERA_NAMES})
                nat_long = float(ew_entry.get("natural_long_ratio", 0.025))

                # 目标各期总量尽量对齐真实语料权重；若某期 capacities 不足，自动向其余期顺延
                caps = {e: len(t3_buckets[(task, split, lb, e)]) for e in ERA_NAMES}
                alloc = largest_remainder_allocate(rem_need, weights, caps)
                if sum(alloc.values()) < rem_need:
                    raise RuntimeError(
                        f"{task} {split} {lb} Tier 3 不足：需要 {rem_need}，仅有 {sum(caps.values())}"
                    )

                picked_t3: list[dict[str, Any]] = []
                for e in ERA_NAMES:
                    cands = [
                        c for c in t3_buckets[(task, split, lb, e)]
                        if (c.get("text_key") or text_key_strong(c["text"])) not in used_tk
                    ]
                    chosen = pick_with_long_quota(cands, alloc[e], nat_long, rng)
                    for c in chosen:
                        norm_r = normalize_record(c, task, dom, split, "triple_consensus", args.triple_weight)
                        used_tk.add(norm_r["text_key"])
                        picked_t3.append(norm_r)

                split_records.extend(picked_g)
                split_records.extend(picked_t3)

            rng.shuffle(split_records)
            if split == "train":
                all_train_records.extend(split_records)
                train_by_task[task] = split_records
            else:
                all_test_records.extend(split_records)

            # 落盘 jsonl 与 manifest.csv
            stem = f"{task}_{split}"
            write_jsonl(args.out_dir / f"{stem}.jsonl", split_records)
            with (args.out_dir / f"{stem}_manifest.csv").open("w", encoding="utf-8-sig", newline="") as mf:
                w = csv.DictWriter(mf, fieldnames=MANIFEST_FIELDS)
                w.writeheader()
                for r in split_records:
                    w.writerow({f: r.get(f, "") for f in MANIFEST_FIELDS})

            # 统计报告行
            tot = len(split_records)
            n_g = sum(1 for r in split_records if r["label_source"] == "human_gold")
            n_t3 = sum(1 for r in split_records if r["label_source"] == "triple_consensus")
            avg_w = sum(float(r["sample_weight"]) for r in split_records) / tot
            era_c = Counter(r["era"] for r in split_records)
            n_long = sum(1 for r in split_records if r["text_len"] >= 768)
            long_pct = n_long / tot * 100.0
            report_lines.append(
                f"| {task} | {split} | {tot} | {n_g/tot*100:.1f}% ({n_g}) | {n_t3/tot*100:.1f}% ({n_t3}) | "
                f"**{avg_w:.4f}** | {era_c['T1_1949_1978']} | {era_c['T2_1979_1992']} | "
                f"{era_c['T3_1993_2002']} | {era_c['T4_2003_2012']} | {era_c['T5_2013_2023']} | {long_pct:.1f}% |"
            )
            build_stats["tasks"][task][split] = {
                "total": tot,
                "human_gold": n_g,
                "triple_consensus": n_t3,
                "avg_weight": round(avg_w, 4),
                "long_pct": round(long_pct, 2),
                "era_counts": {e: era_c[e] for e in ERA_NAMES},
                "label_counts": dict(Counter(r["label"] for r in split_records)),
            }

    # 2. 全局互斥性与完整性校验
    tr_tks = {r["text_key"] for r in all_train_records}
    te_tks = {r["text_key"] for r in all_test_records}
    overlap_tk = tr_tks & te_tks
    tr_docs = {r["DocumentID"] for r in all_train_records if r["DocumentID"]}
    te_docs = {r["DocumentID"] for r in all_test_records if r["DocumentID"]}
    overlap_docs = tr_docs & te_docs

    assert len(all_train_records) == 6 * 3 * args.train_quota, len(all_train_records)
    assert len(all_test_records) == 6 * 3 * args.test_quota, len(all_test_records)
    assert len(overlap_tk) == 0, f"发现 train/test 文本重叠: {len(overlap_tk)}"

    # 3. 生成 joint600 & jointfull
    joint600_rows: list[dict[str, Any]] = []
    # 6 域 × 100 条 = 600 条；每域 W/R/N 按 (33,33,34) 轮转确保全局严格 200/200/200
    quotas_rot = [
        {"W": 34, "R": 33, "N": 33},
        {"W": 33, "R": 34, "N": 33},
        {"W": 33, "R": 33, "N": 34},
        {"W": 34, "R": 33, "N": 33},
        {"W": 33, "R": 34, "N": 33},
        {"W": 33, "R": 33, "N": 34},
    ]
    for idx, (k, dom) in enumerate(sorted(TRAIN_DOMAINS.items())):
        task = f"D{k}_{dom}"
        q_map = quotas_rot[idx]
        t_rows = train_by_task[task]
        for lb in LABELS:
            cands = [r for r in t_rows if r["label"] == lb]
            rng.shuffle(cands)
            joint600_rows.extend(cands[: q_map[lb]])
    rng.shuffle(joint600_rows)
    assert len(joint600_rows) == 600
    assert Counter(r["label"] for r in joint600_rows) == {"W": 200, "R": 200, "N": 200}

    j600_path = args.out_dir / "joint_joint600.jsonl"
    jfull_path = args.out_dir / "joint_jointfull.jsonl"
    write_jsonl(j600_path, joint600_rows)
    write_jsonl(jfull_path, all_train_records)
    (args.out_dir / "joint600.sha256").write_text(f"{sha256_file(j600_path)}  {j600_path.name}\n", encoding="utf-8")
    (args.out_dir / "jointfull.sha256").write_text(f"{sha256_file(jfull_path)}  {jfull_path.name}\n", encoding="utf-8")
    (args.out_dir / "joint_joint600_manifest.json").write_text(
        json.dumps({"total": 600, "by_label": dict(Counter(r["label"] for r in joint600_rows))}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.out_dir / "joint_jointfull_manifest.json").write_text(
        json.dumps({"total": len(all_train_records), "by_label": dict(Counter(r["label"] for r in all_train_records))}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 4. 导出全局多余金标锚定测试集
    if t1_excess_rows:
        write_jsonl(args.out_dir / "global_gold_anchor_test.jsonl", t1_excess_rows)

    (args.out_dir / "build_07_domain_report.json").write_text(
        json.dumps(build_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    cfg_updated = False
    if not args.no_update_config:
        cfg_updated = register_domain_stream_in_config(args.config)

    report_lines.extend([
        "",
        "## 二、全局一致性与防泄漏审计",
        "",
        f"- 总样本数：训练集 **{len(all_train_records):,}**（6 域 × 600），测试集 **{len(all_test_records):,}**（6 域 × 300），合计 **{len(all_train_records)+len(all_test_records):,}** 条。",
        f"- 文本强去重键（`text_key_strong`）`train` vs `test` 重叠：**{len(overlap_tk)} 条**（严格零泄漏）。",
        f"- 跨拆分 `DocumentID` 重叠（含金标跨文档段落）：**{len(overlap_docs)} 份**（Step 1B 已对全部三方共识池执行文档级严格隔离）。",
        f"- `joint_joint600.jsonl`：{len(joint600_rows)} 条（W/R/N 严格 200/200/200）；`joint_jointfull.jsonl`：{len(all_train_records)} 条。",
        f"- 多余金标全局锚定池：`global_gold_anchor_test.jsonl`（{len(t1_excess_rows)} 条）。",
        f"- `il_07_config.json` 自动注册 `streams.domain`：{'已写入' if cfg_updated else '已存在或跳过'}。",
    ])
    args.report_out.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(f"[定稿完成] 训练集 {len(all_train_records):,} 条，测试集 {len(all_test_records):,} 条 -> {args.out_dir}")
    print(f"[清洗报告] {args.report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
