# -*- coding: utf-8 -*-
"""G5 错题修复率与误伤率审计工具 + 温度校准异构集成 (RoBERTa-large + Qwen3-4B)。

功能：
1. 对比任意两个实验的 predictions.csv（如 G5 新实验 vs G3/G4 基线），精确统计：
   - 修复错题数 (Fixed)、新增误伤数 (Broken)、净增正确数 (Net Gain)
   - Top-2 候选命中率与平均预测置信度（检验过自信缓解程度）
2. 对 RoBERTa-large 与 Qwen3-4B 的预测概率执行温度缩放 (Temperature Scaling) 与软投票集成。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import g5_common as G  # noqa: E402


def load_preds(pred_csv: Path) -> list[dict[str, str]]:
    with pred_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def audit_pair(base_csv: Path, new_csv: Path, labels: list[str]) -> dict[str, Any]:
    base_rows = load_preds(base_csv)
    new_rows = load_preds(new_csv)
    assert len(base_rows) == len(new_rows), "两个 predictions.csv 条数不一致"

    fixed, broken, still_wrong = [], [], []
    top2_hits = 0
    wrong_max_probs = []

    for idx, (br, nr) in enumerate(zip(base_rows, new_rows)):
        b_ok = int(br["correct"]) == 1
        n_ok = int(nr["correct"]) == 1
        probs = sorted([(lb, float(nr[f"prob_{lb}"])) for lb in labels], key=lambda x: x[1], reverse=True)
        if nr["gold"] in (probs[0][0], probs[1][0]):
            top2_hits += 1
        if not n_ok:
            wrong_max_probs.append(probs[0][1])

        if not b_ok and n_ok:
            fixed.append({"idx": idx, "gold": nr["gold"], "old_pred": br["pred"], "text": nr["text"][:80]})
        elif b_ok and not n_ok:
            broken.append({"idx": idx, "gold": nr["gold"], "new_pred": nr["pred"], "text": nr["text"][:80]})
        elif not b_ok and not n_ok:
            still_wrong.append({"idx": idx, "gold": nr["gold"], "new_pred": nr["pred"], "text": nr["text"][:80]})

    n_total = len(new_rows)
    base_acc = sum(int(r["correct"]) for r in base_rows) / n_total
    new_acc = sum(int(r["correct"]) for r in new_rows) / n_total
    return {
        "base_acc": round(base_acc, 4),
        "new_acc": round(new_acc, 4),
        "net_gain_samples": len(fixed) - len(broken),
        "fixed_count": len(fixed),
        "broken_count": len(broken),
        "still_wrong_count": len(still_wrong),
        "new_top2_accuracy": round(top2_hits / n_total, 4),
        "mean_wrong_confidence": round(float(np.mean(wrong_max_probs)), 4) if wrong_max_probs else 0.0,
        "fixed_examples": fixed[:15],
        "broken_examples": broken[:15],
    }


def temp_scaled_probs(rows: list[dict[str, str]], labels: list[str], temp: float) -> np.ndarray:
    out = []
    for r in rows:
        logits = np.array([np.log(max(float(r[f"prob_{lb}"]), 1e-7)) for lb in labels]) / max(temp, 0.1)
        logits -= logits.max()
        p = np.exp(logits) / np.exp(logits).sum()
        out.append(p)
    return np.array(out)


def evaluate_calibrated_ensemble(
    roberta_csv: Path,
    qwen_csv: Path,
    labels: list[str],
    temp_qwen: float = 1.5,
    weight_qwen: float = 0.5,
) -> dict[str, Any]:
    r_rows = load_preds(roberta_csv)
    q_rows = load_preds(qwen_csv)
    assert len(r_rows) == len(q_rows), "预测条数不一致"

    golds = [r["gold"] for r in r_rows]
    p_rob = temp_scaled_probs(r_rows, labels, temp=1.0)
    p_qwen = temp_scaled_probs(q_rows, labels, temp=temp_qwen)
    p_ens = (1.0 - weight_qwen) * p_rob + weight_qwen * p_qwen
    preds = [labels[int(i)] for i in p_ens.argmax(axis=1)]
    return G.M.evaluate(golds, preds, labels)


def main() -> int:
    parser = argparse.ArgumentParser(description="G5 错题修复/误伤审计与异构温度校准集成")
    parser.add_argument("--task", choices=["task1_level1", "task2_level2"], required=True)
    parser.add_argument("--base-csv", type=Path, help="基线 predictions.csv")
    parser.add_argument("--new-csv", type=Path, help="G5 新实验 predictions.csv")
    parser.add_argument("--roberta-csv", type=Path, help="RoBERTa predictions.csv (用于集成)")
    parser.add_argument("--qwen-csv", type=Path, help="Qwen3 predictions.csv (用于集成)")
    parser.add_argument("--temp-qwen", type=float, default=1.5)
    parser.add_argument("--weight-qwen", type=float, default=0.5)
    args = parser.parse_args()

    labels = G.preprocess.TASK_LABELS[args.task]
    if args.base_csv and args.new_csv:
        res = audit_pair(args.base_csv, args.new_csv, labels)
        print("=== 错题修复与误伤审计报告 ===")
        print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.roberta_csv and args.qwen_csv:
        ens = evaluate_calibrated_ensemble(
            args.roberta_csv, args.qwen_csv, labels, args.temp_qwen, args.weight_qwen
        )
        print("=== 异构温度校准集成结果 ===")
        print(json.dumps(ens, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
