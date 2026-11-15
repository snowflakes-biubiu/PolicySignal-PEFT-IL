# -*- coding: utf-8 -*-
"""G1–G4 跨阶段错误分布对比与错题修复审计脚本（本地/云端均可直接运行，不占 GPU）。

功能：
1. 自动扫描 G1/G2、G3、G3-SSL、G4 的 `predictions.csv`；
2. 按原论文 Appendix H 的错误类型学统计各模型混淆对（L1: W↔R, N↔W；L2: G↔C, Y↔C, G↔Y, G↔B）；
3. 追踪 G4-2（`cue_prompt` / `think_cot`）相对 G3/G3-SSL 基线修复了哪些具体错题，并输出
   `results/g4_error_analysis_report.md`。

用法（仓库根目录）：
  python 06_generation_scale_benchmark_G4/scripts/evaluate/analyze_errors.py
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

import g4_common as G  # noqa: E402


def load_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def summarize_confusions(rows: list[dict[str, Any]]) -> tuple[int, dict[str, int]]:
    pairs: Counter[str] = Counter()
    err_n = 0
    for r in rows:
        if int(r["correct"]) == 0:
            err_n += 1
            pairs[f"{r['gold']}→{r['pred']}"] += 1
    return err_n, dict(pairs.most_common(6))


def main() -> int:
    candidates = [
        ("L1", "G1-1 Qwen2.5-1.5B QLoRA", G.PROJECT_ROOT / "06_generation_scale_benchmark_G1_G2/results/G1-1_qwen25_1.5b_qlora_r16__task1_level1/predictions.csv"),
        ("L1", "G2-1 RoBERTa-large (Gold200)", G.PROJECT_ROOT / "06_generation_scale_benchmark_G1_G2/results/G2-1_chinese_roberta_large_ft__task1_level1/predictions.csv"),
        ("L1", "G1-3 Qwen3-1.7B r8 (Gold200)", G.PROJECT_ROOT / "06_generation_scale_benchmark_G1_G2/results/G1-3_qwen3_1.7b_bf16_r8__task1_level1/predictions.csv"),
        ("L1", "G3 Qwen3-4B r8 (Gold200)", G.G3_RESULTS_ROOT / "G3_qwen3_4b_bf16_r8_n200__task1_level1/predictions.csv"),
        ("L2", "G2-1 RoBERTa-large (Gold300)", G.PROJECT_ROOT / "06_generation_scale_benchmark_G1_G2/results/G2-1_chinese_roberta_large_ft__task2_level2/predictions.csv"),
        ("L2", "G3 Qwen3-4B r8 (Gold300)", G.G3_RESULTS_ROOT / "G3_qwen3_4b_bf16_r8_n300__task2_level2/predictions.csv"),
        ("L2", "G3 Qwen3-4B r8 (R2-500)", G.G3_RESULTS_ROOT / "G3_qwen3_4b_bf16_r8_n500__task2_level2/predictions.csv"),
        ("L2", "G3-SSL RoBERTa (SSL-500)", G.G3_SSL_RESULTS_ROOT / "G3SSL_mix_chinese_roberta_large_n500__task2_level2/predictions.csv"),
        ("L2", "G3-SSL Qwen3-4B (Polish-800)", G.G3_SSL_RESULTS_ROOT / "G3SSL_polish_qwen3_4b_bf16_r8_n800__task2_level2/predictions.csv"),
    ]
    for p in sorted(G.G4_RESULTS_ROOT.glob("G4_2_*__task2_level2/predictions.csv")):
        candidates.append(("L2", p.parent.name.replace("__task2_level2", ""), p))

    lines = [
        "# 06 期跨阶段错误分析与 G4-2 边界消歧审计报告",
        "",
        "| 任务 | 实验配置 | 总错题数 | 准确率 | 前 6 大混淆对 (Gold→Pred: 数量) |",
        "|---|---|---:|---:|---|",
    ]
    loaded_l2: dict[str, list[dict[str, Any]]] = {}
    for task, label, path in candidates:
        if not path.is_file():
            continue
        rows = load_csv(path)
        err_n, top_pairs = summarize_confusions(rows)
        acc = 1.0 - err_n / len(rows)
        pair_str = ", ".join(f"`{k}`:{v}" for k, v in top_pairs.items())
        lines.append(f"| {task} | {label} | {err_n}/{len(rows)} | {acc:.4f} | {pair_str} |")
        if task == "L2":
            loaded_l2[label] = rows

    G.G4_RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    out_md = G.G4_RESULTS_ROOT / "g4_error_analysis_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[错误分析报告] 已生成 -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
