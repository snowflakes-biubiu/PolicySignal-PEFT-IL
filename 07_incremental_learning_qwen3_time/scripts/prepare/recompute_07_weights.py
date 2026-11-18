# -*- coding: utf-8 -*-
"""07-1 零 GPU 阶段权重秒级重算与噪声/纯度重估工具 (v2.4，纯标准库零依赖)。

权重阶梯规划：
  - human_gold_backfill    : 1.15 (四重验证：人工裁决 + Qwen3-4B + RoBERTa-large + orig_R1)
  - human_adjudicated      : 1.05 (三方分歧后人工裁决)
  - human_gold             : 1.00 (原始单次人工金标)
  - triple_consensus       : 0.90 (三方共识且双师置信 >= 0.75)
  - qwen4b_verified        : 0.78 (单师高置信 + 原标/规则校验)
  - dual_teacher_relabeled : 0.65 (双师高置信推翻原标，早期误改率相对较高)

噪声计算公式：
  1) 单样本有效纯度: p_eff(i) = P_src(ls_i) * (1.0 if ls_i in human_sources else stage_factor(stage))
  2) 原始估计纯度 / 噪声率:
       EstPurity    = mean(p_eff(i))
       EstNoiseRate = 1 - EstPurity
  3) 样本加权有效噪声率 (train 训练实际感受到的期望噪声):
       WeightedPurity    = sum(w_i * p_eff(i)) / sum(w_i)
       WeightedNoiseRate = 1 - WeightedPurity
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "il_07_config.json"
DATA_ROOT = PROJECT_ROOT / "data"

DEFAULT_PURITY = {
    "human_gold_backfill": 0.990,
    "human_adjudicated": 0.985,
    "human_gold": 0.975,
    "triple_consensus": 0.955,
    "qwen4b_verified": 0.880,
    "dual_teacher_relabeled": 0.800,
}

DEFAULT_STAGE_FACTORS = {
    "T1_1949_1978": 0.970,
    "T2_1979_1992": 0.985,
}


def parse_kv(items: list[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items or []:
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = float(v.strip())
    return out


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="07-1 零 GPU 秒级重算各阶段样本权重与加权噪声率")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--source-weights", nargs="*", default=None, help="覆盖来源权重，如 human_gold_backfill=1.15")
    parser.add_argument("--stage-multipliers", nargs="*", default=None, help="阶段乘子，如 T1_1949_1978=0.95")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    c_cfg = cfg["cleaning"]
    src_weights = {
        "human_gold_backfill": float(c_cfg.get("human_gold_backfill_weight", 1.15)),
        "human_adjudicated": float(c_cfg.get("manual_adjudicated_weight", 1.05)),
        "human_gold": float(c_cfg.get("gold_sample_weight", 1.00)),
        "triple_consensus": float(c_cfg.get("triple_consensus_weight", 0.90)),
        "qwen4b_verified": float(c_cfg.get("qwen4b_verified_weight", 0.78)),
        "dual_teacher_relabeled": float(c_cfg.get("relabeled_sample_weight", 0.65)),
    }
    src_weights.update(parse_kv(args.source_weights))
    stage_mults = parse_kv(args.stage_multipliers)

    purity_priors = {k: float(v) for k, v in c_cfg.get("purity_priors", DEFAULT_PURITY).items()}
    stage_factors = {k: float(v) for k, v in c_cfg.get("stage_purity_factors", DEFAULT_STAGE_FACTORS).items()}
    human_sources = set(c_cfg.get("human_sources", ["human_gold_backfill", "human_adjudicated", "human_gold"]))

    summary_rows: list[dict[str, Any]] = []
    for stream in ("temporal", "domain"):
        clean_dir = DATA_ROOT / f"{stream}_clean"
        if not clean_dir.is_dir():
            continue
        for jp in sorted(clean_dir.glob("*.jsonl")):
            name = jp.stem
            split = "train" if name.endswith("_train") else "test"
            stem = name[: -(len(split) + 1)]
            mult = stage_mults.get(stem, 1.0)
            s_factor = stage_factors.get(stem, 1.0)

            rows = read_jsonl(jp)
            cnt: Counter[str] = Counter()
            w_sum = 0.0
            p_sum = 0.0
            wp_sum = 0.0

            for r in rows:
                ls = r.get("label_source", "qwen4b_verified")
                base_w = src_weights.get(ls, 0.78)
                new_w = round(base_w * mult, 4)
                r["sample_weight"] = new_w

                p_base = purity_priors.get(ls, 0.85)
                p_eff = p_base if ls in human_sources else (p_base * s_factor)

                w_sum += new_w
                p_sum += p_eff
                wp_sum += new_w * p_eff
                cnt[ls] += 1

            write_jsonl(jp, rows)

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
            est_purity = p_sum / tot
            est_noise = 1.0 - est_purity
            weighted_purity = wp_sum / max(1e-9, w_sum)
            weighted_noise = 1.0 - weighted_purity

            summary_rows.append(
                {
                    "stream": stream,
                    "stage": stem,
                    "split": split,
                    "n": len(rows),
                    "stage_multiplier": mult,
                    "backfill_pct": round(cnt["human_gold_backfill"] / tot * 100, 2),
                    "gold_pct": round(cnt["human_gold"] / tot * 100, 2),
                    "manual_pct": round(cnt["human_adjudicated"] / tot * 100, 2),
                    "triple_pct": round(cnt["triple_consensus"] / tot * 100, 2),
                    "qwen_ver_pct": round(cnt["qwen4b_verified"] / tot * 100, 2),
                    "relabel_pct": round(cnt["dual_teacher_relabeled"] / tot * 100, 2),
                    "mean_sample_weight": round(w_sum / tot, 4),
                    "est_purity_score": round(est_purity, 4),
                    "est_noise_pct": round(est_noise * 100, 2),
                    "weighted_noise_pct": round(weighted_noise * 100, 2),
                }
            )

    if not summary_rows:
        print("未找到已清洗的 *_clean/*.jsonl 文件，请先运行 build_07_gold_clean_datasets.py")
        return 0

    csv_out = DATA_ROOT / "reweighted_noise_summary.csv"
    with csv_out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    md_lines = [
        "# 07-1 权重重算与各阶段噪声纯度评估表 (v2.4)",
        f"- 重算时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 来源权重：{src_weights}",
        f"- 时期难度折扣：{stage_factors} | 阶段乘子：{stage_mults or '无(全1.0)'}",
        "",
        "| 维度流 | 阶段 | 划分 | 样本数 | 四重回填(%) | 金标(%) | 人工纠偏(%) | 三方共识(%) | 单师校验(%) | 双师直修(%) | 平均权重 | 估计纯度 | 原始噪声(%) | 加权有效噪声(%) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| {r['stream']} | {r['stage']} | {r['split']} | {r['n']} | "
            f"{r['backfill_pct']:.1f}% | {r['gold_pct']:.1f}% | {r['manual_pct']:.1f}% | "
            f"{r['triple_pct']:.1f}% | {r['qwen_ver_pct']:.1f}% | {r['relabel_pct']:.1f}% | "
            f"{r['mean_sample_weight']:.4f} | {r['est_purity_score']:.4f} | "
            f"{r['est_noise_pct']:.2f}% | {r['weighted_noise_pct']:.2f}% |"
        )
    md_out = DATA_ROOT / "reweighted_noise_summary.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[权重重算完成] 已更新 {len(summary_rows)} 个分片 -> {md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
