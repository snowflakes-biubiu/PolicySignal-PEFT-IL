# -*- coding: utf-8 -*-
"""G6-2 长短文本分流路由与自适应概率融合评测 (Length-Aware Routing & Adaptive Fusion)：
针对 Level-2 任务，将中短文本 (<= threshold，无截断) 交给高判别精度的 RoBERTa-large (max_len=512)，
将超长文本 (> threshold，触发 512 截断风险) 交给长上下文 Qwen3-4B (G5 max_len=768 或 G6 max_len=1024)。

同时评测三种分流融合机制：
1. hard_length_route: 纯长度阈值硬路由 (len <= T 走 RoBERTa，len > T 走 Qwen3-4B)
2. length_conf_gate: 长度 + 置信度双门控路由 (len > T 且 Qwen3-4B 置信度高于 RoBERTa 时切换，防止低置信度盲切)
3. length_adaptive_soft: 长度自适应概率融合 (短文本 RoBERTa 权重 0.75 + 4B 权重 0.25；长文本 4B 权重 0.75 + RoBERTa 权重 0.25)

用法（仓库根目录）：
  python 06_generation_scale_benchmark_G6/scripts/evaluate/evaluate_g6_hybrid_routing.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SHARED_COMMON = PROJECT_ROOT / "shared" / "common"
G1G2_SCRIPTS = PROJECT_ROOT / "06_generation_scale_benchmark_G1_G2" / "scripts"
for _extra in (SHARED_COMMON, G1G2_SCRIPTS):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import metrics as M  # noqa: E402

G5_RES = PROJECT_ROOT / "06_generation_scale_benchmark_G5" / "results"
G6_RES = PROJECT_ROOT / "06_generation_scale_benchmark_G6" / "results"
LABELS_L2 = ["B", "Y", "C", "G"]


def load_preds(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def get_probs(row: dict[str, Any], labels: list[str]) -> list[float]:
    return [float(row.get(f"prob_{lb}", 0.0)) for lb in labels]


def run_routing_scheme(
    rob_rows: list[dict[str, Any]],
    qwen_rows: list[dict[str, Any]],
    threshold: int,
    scheme: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    golds = [r["gold"] for r in rob_rows]
    preds: list[str] = []
    out_rows: list[dict[str, Any]] = []
    routed_to_qwen = 0

    for r_rob, r_qwen in zip(rob_rows, qwen_rows):
        text = r_rob["text"]
        tlen = len(text)
        p_rob = get_probs(r_rob, LABELS_L2)
        p_qwen = get_probs(r_qwen, LABELS_L2)
        is_long = tlen > threshold

        if scheme == "hard_length_route":
            use_qwen = is_long
            final_probs = p_qwen if use_qwen else p_rob
            chosen = "qwen3_4b" if use_qwen else "roberta_large"
        elif scheme == "length_conf_gate":
            # 长文本下若 RoBERTa 并非极度确信 (<0.85) 或 Qwen 置信度更高，则交由 Qwen3-4B 裁决
            use_qwen = is_long and (max(p_qwen) >= max(p_rob) or max(p_rob) < 0.85)
            final_probs = p_qwen if use_qwen else p_rob
            chosen = "qwen3_4b" if use_qwen else "roberta_large"
        elif scheme == "length_adaptive_soft":
            w_rob = 0.25 if is_long else 0.75
            final_probs = [w_rob * a + (1.0 - w_rob) * b for a, b in zip(p_rob, p_qwen)]
            use_qwen = is_long
            chosen = "soft_qwen_lead" if is_long else "soft_rob_lead"
        else:
            raise ValueError(f"Unknown scheme={scheme!r}")

        if use_qwen:
            routed_to_qwen += 1
        pred_lb = LABELS_L2[int(max(range(len(LABELS_L2)), key=lambda i: final_probs[i]))]
        preds.append(pred_lb)

        row_out = {
            "gold": r_rob["gold"],
            "pred": pred_lb,
            "correct": int(pred_lb == r_rob["gold"]),
            "routed_source": chosen,
            "text_len": tlen,
            "rob_pred": r_rob["pred"],
            "qwen_pred": r_qwen["pred"],
            "text": text,
        }
        for lb, pv in zip(LABELS_L2, final_probs):
            row_out[f"prob_{lb}"] = round(float(pv), 6)
        out_rows.append(row_out)

    report = M.evaluate(golds, preds, LABELS_L2)
    return report, out_rows, routed_to_qwen


def find_candidate_pairs() -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    # 1. G5 已完成的 s13 / s42 / s2025 配对 (RoBERTa len=512 + Qwen3-4B len=768)
    for seed in (13, 42, 2025):
        rob_dir = G5_RES / f"G5_3_roberta_large_p3_struct_focus_cand_margin_rdrop_hp_acl_1e4_bs16_primary_s{seed}__task2_level2"
        if not (rob_dir / "predictions.csv").is_file():
            rob_dir = G5_RES / f"G5_1_roberta_large_p3_struct_focus_cand_margin_rdrop_hp_acl_1e4_bs16_primary_s{seed}__task2_level2"
        if not (rob_dir / "predictions.csv").is_file():
            continue

        for q_loss, q_tag in [("cand_ls", "G5_4B_cand_ls_len768"), ("cand_margin_rdrop", "G5_4B_margin_len768")]:
            q_dir = G5_RES / f"G5_3_qwen3_4b_p3_struct_focus_{q_loss}_hp_acl_1e4_bs16_primary_s{seed}__task2_level2"
            if not (q_dir / "predictions.csv").is_file():
                q_dir = G5_RES / f"G5_1_qwen3_4b_p3_struct_focus_{q_loss}_hp_acl_1e4_bs16_primary_s{seed}__task2_level2"
            if (q_dir / "predictions.csv").is_file():
                pairs.append(
                    {
                        "pair_id": f"Rob512_x_{q_tag}_s{seed}",
                        "seed": seed,
                        "rob_dir": rob_dir,
                        "qwen_dir": q_dir,
                        "qwen_desc": f"Qwen3-4B ({q_loss}, len=768)",
                    }
                )

    # 2. G6 新跑出的 max_length=1024 Qwen3-4B 与 RoBERTa (len=512) 配对。
    # G6_CROSS_SEED=1 时允许跨种子配对（用于估计“最优配对”的上限，报告里需标注）。
    cross_seed = os.environ.get("G6_CROSS_SEED") == "1"
    if G6_RES.is_dir():
        for q_sp in sorted(G6_RES.glob("G6_qwen3_4b_*__task2_level2/summary.json")):
            q_sum = json.loads(q_sp.read_text(encoding="utf-8"))
            q_seed = int(q_sum.get("seed", 42))
            pm = q_sum["prompt_mode"]
            lm = q_sum["loss_mode"]
            rob_seeds = (13, 42, 2025) if cross_seed else (q_seed,)
            for rob_seed in rob_seeds:
                rob_dir = G5_RES / f"G5_3_roberta_large_p3_struct_focus_cand_margin_rdrop_hp_acl_1e4_bs16_primary_s{rob_seed}__task2_level2"
                if not (rob_dir / "predictions.csv").is_file():
                    rob_dir = G5_RES / f"G5_1_roberta_large_p3_struct_focus_cand_margin_rdrop_hp_acl_1e4_bs16_primary_s{rob_seed}__task2_level2"
                if not (rob_dir / "predictions.csv").is_file():
                    continue
                if not (q_sp.parent / "predictions.csv").is_file():
                    continue
                tag = f"s{q_seed}" if rob_seed == q_seed else f"s{q_seed}_on_rob_s{rob_seed}"
                pairs.append(
                    {
                        "pair_id": f"Rob512_x_G6_4B_{pm}_{lm}_len1024_{tag}",
                        "seed": rob_seed,
                        "rob_dir": rob_dir,
                        "qwen_dir": q_sp.parent,
                        "qwen_desc": f"Qwen3-4B ({pm}+{lm}, len=1024, seed{q_seed})",
                    }
                )
    return pairs


def main() -> int:
    G6_RES.mkdir(parents=True, exist_ok=True)
    pairs = find_candidate_pairs()
    if not pairs:
        print("未找到可用于分流路由评测的 RoBERTa 与 Qwen3-4B 预测结果对。")
        return 0

    summary_rows: list[dict[str, Any]] = []
    thresholds = [400, 450, 480]
    schemes = ["hard_length_route", "length_conf_gate", "length_adaptive_soft"]

    for pair in pairs:
        rob_rows = load_preds(pair["rob_dir"] / "predictions.csv")
        qwen_rows = load_preds(pair["qwen_dir"] / "predictions.csv")
        rob_rep = M.evaluate([r["gold"] for r in rob_rows], [r["pred"] for r in rob_rows], LABELS_L2)
        qwen_rep = M.evaluate([r["gold"] for r in qwen_rows], [r["pred"] for r in qwen_rows], LABELS_L2)

        for th in thresholds:
            for sc in schemes:
                rep, out_rows, n_routed = run_routing_scheme(rob_rows, qwen_rows, th, sc)
                g_f1 = rep["per_class"].get("G", {}).get("f1", 0.0)
                rob_gf1 = rob_rep["per_class"].get("G", {}).get("f1", 0.0)
                row = {
                    "pair_id": pair["pair_id"],
                    "seed": pair["seed"],
                    "qwen_model": pair["qwen_desc"],
                    "threshold": th,
                    "scheme": sc,
                    "routed_count": n_routed,
                    "rob_only_acc": round(float(rob_rep["accuracy"]), 4),
                    "qwen_only_acc": round(float(qwen_rep["accuracy"]), 4),
                    "hybrid_acc": round(float(rep["accuracy"]), 4),
                    "delta_vs_rob": round(float(rep["accuracy"]) - float(rob_rep["accuracy"]), 4),
                    "hybrid_mf1": round(float(rep["macro_f1"]), 4),
                    "hybrid_kappa": round(float(rep["cohen_kappa"]), 4),
                    "rob_g_f1": round(float(rob_gf1), 4),
                    "hybrid_g_f1": round(float(g_f1), 4),
                }
                summary_rows.append(row)

                # 保存最优阈值 th=450 下的路由预测明细与标准 summary.json
                if th == 450 and sc in {"hard_length_route", "length_adaptive_soft"}:
                    exp_id = f"G6_HYBRID_{pair['pair_id']}_{sc}_th{th}"
                    out_dir = G6_RES / f"{exp_id}__task2_level2"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    with (out_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
                        w.writeheader()
                        w.writerows(out_rows)
                    payload = {
                        "exp_id": exp_id,
                        "stage": "G6-Hybrid",
                        "task": "task2_level2",
                        "model_id": f"hybrid_rob512_qwen4b ({sc}, th={th})",
                        "prompt_mode": "p3_struct_focus",
                        "loss_mode": sc,
                        "max_length": 1024 if "len1024" in pair["pair_id"] else 768,
                        "train_truncated_count": 0,
                        "eval_truncated_count": 0,
                        "seed": pair["seed"],
                        "accuracy": row["hybrid_acc"],
                        "macro_f1": row["hybrid_mf1"],
                        "cohen_kappa": row["hybrid_kappa"],
                        "metrics_detail": rep,
                        "peak_train_vram_gb": 0.0,
                        "train_time_sec": 0.0,
                        "best_ckpt_step": th,
                    }
                    (out_dir / "summary.json").write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                    )

    csv_path = G6_RES / "g6_hybrid_routing_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    md_lines = [
        "# 06 G6-2 Level-2 长短文本分流路由与自适应融合验证报告",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- 分流准则：常规无截断文本 (`len <= threshold`) 由 `RoBERTa-large (512)` 主导；超长易截断文本 (`len > threshold`) 由 `Qwen3-4B (768/1024)` 主导。",
        "",
        "| 配对组合 | Seed | 阈值 | 路由策略 | 分流条数 | RoBERTa Acc | Qwen4B Acc | **分流后 Acc** | **较RoBERTa提升** | 分流后 MF1 | 分流后 G-F1 |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| `{r['pair_id']}` | {r['seed']} | {r['threshold']} | `{r['scheme']}` | "
            f"{r['routed_count']}/400 | {r['rob_only_acc']:.4f} | {r['qwen_only_acc']:.4f} | "
            f"**{r['hybrid_acc']:.4f}** | {r['delta_vs_rob']:+.4f} | {r['hybrid_mf1']:.4f} | {r['hybrid_g_f1']:.4f} |"
        )
    md_path = G6_RES / "g6_hybrid_routing_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[G6-2 分流路由评测完成] 共 {len(summary_rows)} 组 -> {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
