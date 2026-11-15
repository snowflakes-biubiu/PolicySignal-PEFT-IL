# -*- coding: utf-8 -*-
"""一键导出 G1–G4 验证集错题原文本合集（按错题频次与混淆对归类，方便论文 Case Study 与人工复核）。

用法（仓库根目录，不占 GPU，耗时 < 2 秒）：
  python 06_generation_scale_benchmark_G4/scripts/evaluate/export_error_cases.py
输出：
  06_generation_scale_benchmark_G4/results/g4_error_cases_full.md
  06_generation_scale_benchmark_G4/results/g4_error_cases_full.csv
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

import g4_common as G  # noqa: E402


def load_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def collect_task_cases(
    task_name: str,
    model_paths: list[tuple[str, Path]],
    labels: list[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    loaded: list[tuple[str, list[dict[str, Any]]]] = []
    for name, path in model_paths:
        if path.is_file():
            loaded.append((name, load_csv(path)))
    if not loaded:
        return [], []

    n_samples = len(loaded[0][1])
    model_names = [m for m, _ in loaded]
    cases: list[dict[str, Any]] = []

    for idx in range(n_samples):
        gold = loaded[0][1][idx]["gold"]
        text = loaded[0][1][idx]["text"]
        wrong_models: list[str] = []
        preds_map: dict[str, str] = {}
        probs_map: dict[str, str] = {}
        for mname, rows in loaded:
            row = rows[idx]
            pred = row["pred"]
            preds_map[mname] = pred
            probs_map[mname] = row.get(f"prob_{pred}", "")
            if int(row["correct"]) == 0:
                wrong_models.append(mname)

        if not wrong_models:
            continue
        cases.append(
            {
                "task": task_name,
                "idx": idx,
                "gold": gold,
                "wrong_count": len(wrong_models),
                "total_models": len(loaded),
                "wrong_models": ", ".join(wrong_models),
                "preds_summary": " | ".join(f"{m}:{preds_map[m]}({probs_map[m]})" for m in model_names),
                "text": text,
                **{f"pred_{m}": preds_map[m] for m in model_names},
            }
        )

    cases.sort(key=lambda x: (-x["wrong_count"], x["gold"], x["idx"]))
    return cases, model_names


def main() -> int:
    l1_models = [
        ("G1_Qwen2.5_1.5B", G.PROJECT_ROOT / "06_generation_scale_benchmark_G1_G2/results/G1-1_qwen25_1.5b_qlora_r16__task1_level1/predictions.csv"),
        ("G2_RoBERTa_Gold", G.PROJECT_ROOT / "06_generation_scale_benchmark_G1_G2/results/G2-1_chinese_roberta_large_ft__task1_level1/predictions.csv"),
        ("G1_Qwen3_1.7B_r8", G.PROJECT_ROOT / "06_generation_scale_benchmark_G1_G2/results/G1-3_qwen3_1.7b_bf16_r8__task1_level1/predictions.csv"),
        ("G3_Qwen3_4B_r8", G.G3_RESULTS_ROOT / "G3_qwen3_4b_bf16_r8_n200__task1_level1/predictions.csv"),
    ]
    l2_models = [
        ("G2_RoBERTa_Gold300", G.PROJECT_ROOT / "06_generation_scale_benchmark_G1_G2/results/G2-1_chinese_roberta_large_ft__task2_level2/predictions.csv"),
        ("G3_Qwen3_4B_Gold300", G.G3_RESULTS_ROOT / "G3_qwen3_4b_bf16_r8_n300__task2_level2/predictions.csv"),
        ("G3_Qwen3_4B_R2_500", G.G3_RESULTS_ROOT / "G3_qwen3_4b_bf16_r8_n500__task2_level2/predictions.csv"),
        ("SSL_RoBERTa_500", G.G3_SSL_RESULTS_ROOT / "G3SSL_mix_chinese_roberta_large_n500__task2_level2/predictions.csv"),
        ("SSL_Qwen3_4B_Pol800", G.G3_SSL_RESULTS_ROOT / "G3SSL_polish_qwen3_4b_bf16_r8_n800__task2_level2/predictions.csv"),
    ]
    for p in sorted(G.G4_RESULTS_ROOT.glob("G4_2_*__task2_level2/predictions.csv")):
        l2_models.append((p.parent.name.replace("__task2_level2", ""), p))

    l1_cases, l1_names = collect_task_cases("task1_level1", l1_models, ["W", "R", "N"])
    l2_cases, l2_names = collect_task_cases("task2_level2", l2_models, ["B", "Y", "C", "G"])

    G.G4_RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = G.G4_RESULTS_ROOT / "g4_error_cases_full.csv"
    all_rows = []
    for c in l1_cases + l2_cases:
        all_rows.append(
            {
                "task": c["task"],
                "idx": c["idx"],
                "gold": c["gold"],
                "wrong_count": c["wrong_count"],
                "total_models": c["total_models"],
                "preds_summary": c["preds_summary"],
                "text": c["text"],
            }
        )
    if all_rows:
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    md_lines = [
        "# 06 期验证集错题原文本合集（按错题共识频次排序）",
        "",
        f"- Level-1 对比模型（{len(l1_names)}个）：`{', '.join(l1_names)}`；有任意模型出错样本：**{len(l1_cases)} 条**",
        f"- Level-2 对比模型（{len(l2_names)}个）：`{', '.join(l2_names)}`；有任意模型出错样本：**{len(l2_cases)} 条**",
        "",
    ]

    for title, cases in (("Level-1 错题原文（W / R / N）", l1_cases), ("Level-2 错题原文（B / Y / C / G）", l2_cases)):
        md_lines.extend([f"## {title}", ""])
        by_freq: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for c in cases:
            by_freq[c["wrong_count"]].append(c)
        for freq in sorted(by_freq.keys(), reverse=True):
            grp = by_freq[freq]
            md_lines.append(f"### {freq}/{grp[0]['total_models']} 个模型均预测错误（共 {len(grp)} 条）")
            md_lines.append("")
            for c in grp:
                md_lines.append(f"- **[idx={c['idx']}] Gold=`{c['gold']}`** | {c['preds_summary']}")
                md_lines.append(f"  > {c['text'].replace(chr(10), ' ')}")
            md_lines.append("")

    md_path = G.G4_RESULTS_ROOT / "g4_error_cases_full.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[导出完成] Markdown: {md_path} ({len(all_rows)} 条错例)")
    print(f"[导出完成] CSV     : {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())