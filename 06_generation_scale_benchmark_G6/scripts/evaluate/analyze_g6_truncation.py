# -*- coding: utf-8 -*-
"""G6 截断影响对比分析：将 G6 (max_length=1024) 与 G5 (max_length=768) 逐样本对齐，
拆解“长文本（原768可能截断）”与“常规长度文本”各自的准确率变化及翻盘统计。

用法（仓库根目录）：
  python 06_generation_scale_benchmark_G6/scripts/evaluate/analyze_g6_truncation.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
G5_RES = PROJECT_ROOT / "06_generation_scale_benchmark_G5" / "results"
G6_RES = PROJECT_ROOT / "06_generation_scale_benchmark_G6" / "results"


def load_preds(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main() -> int:
    if not G6_RES.is_dir():
        print("暂无 G6 结果目录")
        return 0

    lines = [
        "# G6 (max_length=1024) vs G5 (max_length=768) 长文本截断影响对照报告",
        "",
        "| 任务 | 模型 | 提示词 | 损失 | G5(768) Acc | G6(1024) Acc | 净变化 | 长文本(>450字) G5→G6 | 768错→1024对 | 768对→1024错 |",
        "|---|---|---|---|---:|---:|---:|---|---:|---:|",
    ]
    found = 0
    for sp in sorted(G6_RES.glob("G6_*/summary.json")):
        g6_sum = json.loads(sp.read_text(encoding="utf-8"))
        task = g6_sum["task"]
        mid = g6_sum["model_id"]
        pm = g6_sum["prompt_mode"]
        lm = g6_sum["loss_mode"]
        seed = g6_sum["seed"]

        g5_dir = G5_RES / f"G5_1_{mid}_{pm}_{lm}_hp_acl_1e4_bs16_primary_s{seed}__{task}"
        g6_preds = load_preds(sp.parent / "predictions.csv")
        g6_acc = float(g6_sum["accuracy"])

        if not (g5_dir / "predictions.csv").is_file():
            lines.append(
                f"| {task} | {mid} | `{pm}` | `{lm}` | - | {g6_acc:.4f} | - | - | - | - |"
            )
            continue

        found += 1
        g5_sum = json.loads((g5_dir / "summary.json").read_text(encoding="utf-8"))
        g5_preds = load_preds(g5_dir / "predictions.csv")
        g5_acc = float(g5_sum["accuracy"])

        long_g5_ok = long_g6_ok = long_n = 0
        flip_pos = flip_neg = 0
        for r5, r6 in zip(g5_preds, g6_preds):
            c5 = int(r5["correct"])
            c6 = int(r6["correct"])
            if c5 == 0 and c6 == 1:
                flip_pos += 1
            elif c5 == 1 and c6 == 0:
                flip_neg += 1
            if len(r6["text"]) > 450:
                long_n += 1
                long_g5_ok += c5
                long_g6_ok += c6

        long_str = f"{long_g5_ok}/{long_n} → {long_g6_ok}/{long_n}" if long_n else "0/0"
        lines.append(
            f"| {task} | {mid} | `{pm}` | `{lm}` | {g5_acc:.4f} | {g6_acc:.4f} | "
            f"{g6_acc - g5_acc:+.4f} | {long_str} | {flip_pos} | {flip_neg} |"
        )

    out_md = G6_RES / "g6_truncation_impact.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"已生成长文本截断影响对照报告（匹配 {found} 组）: {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
