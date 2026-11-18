# -*- coding: utf-8 -*-
"""07-1 零 GPU 阶段权重秒级重算与噪声统计工具：
在清洗落盘后，允许随时修改各数据来源权重（human_gold / triple_consensus / dual_teacher_relabeled / human_adjudicated）
或各阶段独立权重系数（如降低早期 T1 噪声阶段或某领域权重），1 秒内原地重算 .jsonl / manifest.csv 并刷新五类占比与平均权重报告。

用法（仓库根目录）：
  python 07_incremental_learning_qwen3/scripts/prepare/recompute_07_weights.py \
    --source-weights human_gold=1.0 triple_consensus=0.95 dual_teacher_relabeled=0.65 \
    --stage-multipliers T1_1949_1978=0.85 T2_1979_1992=0.95
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

import il_07_common as I  # noqa: E402


def parse_kv(items: list[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items or []:
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = float(v.strip())
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="07-1 零 GPU 秒级重算各阶段样本权重与五类占比")
    parser.add_argument("--config", default=str(I.IL07_CONFIG))
    parser.add_argument("--source-weights", nargs="*", default=None, help="覆盖来源权重，如 triple_consensus=0.95")
    parser.add_argument("--stage-multipliers", nargs="*", default=None, help="阶段乘子，如 T1_1949_1978=0.85")
    args = parser.parse_args()

    cfg = I.read_json(args.config)
    c_cfg = cfg["cleaning"]
    src_weights = {
        "human_gold": float(c_cfg["gold_sample_weight"]),
        "human_adjudicated": float(c_cfg["manual_adjudicated_weight"]),
        "triple_consensus": float(c_cfg["triple_consensus_weight"]),
        "dual_teacher_relabeled": float(c_cfg["relabeled_sample_weight"]),
        "qwen4b_verified": 0.6,
    }
    src_weights.update(parse_kv(args.source_weights))
    stage_mults = parse_kv(args.stage_multipliers)

    summary_rows: list[dict[str, Any]] = []
    for stream in ("temporal", "domain"):
        clean_dir = I.IL07_DATA_ROOT / f"{stream}_clean"
        if not clean_dir.is_dir():
            continue
        for jp in sorted(clean_dir.glob("*.jsonl")):
            name = jp.stem
            split = "train" if name.endswith("_train") else "test"
            stem = name[: -(len(split) + 1)]
            mult = stage_mults.get(stem, 1.0)
            rows = I.read_jsonl(jp)
            cnt: Counter[str] = Counter()
            w_sum = 0.0
            for r in rows:
                ls = r.get("label_source", "qwen4b_verified")
                base_w = src_weights.get(ls, 0.6)
                new_w = round(base_w * mult, 4)
                r["sample_weight"] = new_w
                w_sum += new_w
                cnt[ls] += 1
            I.write_jsonl(jp, rows)

            # 同步刷新 manifest.csv 中的 sample_weight
            mpath = clean_dir / f"{stem}_{split}_manifest.csv"
            if mpath.is_file():
                with mpath.open("r", encoding="utf-8-sig") as f:
                    mrows = list(csv.DictReader(f))
                for mr, rr in zip(mrows, rows):
                    mr["sample_weight"] = rr["sample_weight"]
                if mrows:
                    with mpath.open("w", encoding="utf-8-sig", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(mrows[0].keys()))
                        w.writeheader()
                        w.writerows(mrows)

            tot = max(1, len(rows))
            est_clean_score = (
                cnt["human_gold"] * 1.0
                + cnt["human_adjudicated"] * 1.0
                + cnt["triple_consensus"] * 0.96
                + cnt["dual_teacher_relabeled"] * 0.90
                + cnt["qwen4b_verified"] * 0.85
            ) / tot
            summary_rows.append(
                {
                    "stream": stream,
                    "stage": stem,
                    "split": split,
                    "n": len(rows),
                    "stage_multiplier": mult,
                    "gold_pct": round(cnt["human_gold"] / tot * 100, 2),
                    "triple_pct": round(cnt["triple_consensus"] / tot * 100, 2),
                    "relabel_pct": round(cnt["dual_teacher_relabeled"] / tot * 100, 2),
                    "manual_pct": round(cnt["human_adjudicated"] / tot * 100, 2),
                    "mean_sample_weight": round(w_sum / tot, 4),
                    "est_purity_score": round(est_clean_score, 4),
                }
            )

    if not summary_rows:
        print("未找到已清洗的 *_clean/*.jsonl 文件，请先运行 build_07_gold_clean_datasets.py")
        return 0

    csv_out = I.IL07_DATA_ROOT / "reweighted_noise_summary.csv"
    with csv_out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    md_lines = [
        "# 07-1 权重重算与各阶段噪声纯度评估表",
        f"- 重算时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 来源权重：{src_weights} | 阶段乘子：{stage_mults or '无(全1.0)'}",
        "",
        "| 维度流 | 阶段 | 划分 | 乘子 | 金标(%) | 三方共识(%) | 双师直修(%) | 人工纠偏(%) | 重算平均权重 | 估计纯度 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| {r['stream']} | {r['stage']} | {r['split']} | {r['stage_multiplier']:.2f} | "
            f"{r['gold_pct']:.1f}% | {r['triple_pct']:.1f}% | {r['relabel_pct']:.1f}% | "
            f"{r['manual_pct']:.1f}% | {r['mean_sample_weight']:.4f} | {r['est_purity_score']:.4f} |"
        )
    md_out = I.IL07_DATA_ROOT / "reweighted_noise_summary.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[权重重算完成] 已更新 {len(summary_rows)} 个分片 -> {md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
