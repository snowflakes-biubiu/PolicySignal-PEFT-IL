# -*- coding: utf-8 -*-
"""导出 T1/T2 的 R 类外部评定表：已插入的兜底 R_1 样本 + 队列里的 R 分歧样本。

输出 review/temporal_R_audit_T1.csv 与 _T2.csv，列含 R_1、双师预测与概率，
ext_ai_label / ext_ai_reason 留空给外部 AI 填写。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "prepare"))

import il_07_common as I  # noqa: E402
import build_07_gold_clean_datasets as B  # noqa: E402

STAGES = ("T1_1949_1978", "T2_1979_1992")
FIELDS = [
    "audit_id", "stage", "split", "source", "R_1", "DocumentID", "year", "Title",
    "pred_roberta", "rob_p1", "rob_p2", "pred_qwen", "qwen_p1", "qwen_p2",
    "text", "ext_ai_label", "ext_ai_reason",
]


def main() -> int:
    cfg = I.read_json(I.IL07_CONFIG)
    clean = I.IL07_DATA_ROOT / "temporal_clean"
    queue_path = I.IL07_DATA_ROOT / "manual_review_queue_temporal.csv"
    out_dir = SCRIPTS.parent / "review"
    out_dir.mkdir(parents=True, exist_ok=True)

    gold_train_raw, _ = B.build_combined_gold_pools(cfg)
    l1_train = [r for r in gold_train_raw if r.get("gold_origin") == "level1"]
    teacher_dirs = B.ensure_l1_teachers(cfg, l1_train, smoke=False)

    queue_rows = list(csv.DictReader(queue_path.open(encoding="utf-8-sig")))

    for stage in STAGES:
        inserted = [
            r for r in I.read_jsonl(clean / f"{stage}_test.jsonl")
            if r.get("gold_origin") == "r_refill_full"
        ]
        scored = B.score_records_with_dual_teachers(inserted, teacher_dirs, cfg) if inserted else []
        by_text = {B.I.text_key_strong(r["text"]): r for r in scored}

        rows: list[dict] = []
        for i, r in enumerate(inserted, 1):
            s = by_text.get(B.I.text_key_strong(r["text"]), {})
            rows.append(
                {
                    "audit_id": f"{stage[:2]}_INS_{i:03d}",
                    "stage": stage,
                    "split": "test",
                    "source": "inserted_orig_R1",
                    "R_1": "R",
                    "DocumentID": r.get("DocumentID", ""),
                    "year": r.get("year", ""),
                    "Title": r.get("Title", "")[:80],
                    "pred_roberta": s.get("pred_roberta", ""),
                    "rob_p1": s.get("prob_roberta") or r.get("prob_roberta") or r.get("rob_p1") or "",
                    "rob_p2": s.get("rob_p2") or r.get("rob_p2") or "",
                    "pred_qwen": s.get("pred_qwen") or r.get("pred_qwen") or "",
                    "qwen_p1": s.get("prob_qwen") or r.get("prob_qwen") or r.get("qwen_p1") or "",
                    "qwen_p2": s.get("qwen_p2", ""),
                    "text": r["text"],
                    "ext_ai_label": "",
                    "ext_ai_reason": "",
                }
            )
        for j, r in enumerate([q for q in queue_rows if q["task"] == stage and q["split"] == "test" and q["orig_R1"] == "R"], 1):
            rows.append(
                {
                    "audit_id": f"{stage[:2]}_QUE_{j:03d}",
                    "stage": stage,
                    "split": "test",
                    "source": "review_queue",
                    "R_1": r["orig_R1"],
                    "DocumentID": r.get("DocumentID", ""),
                    "year": r.get("year", ""),
                    "Title": (r.get("Title") or "")[:80],
                    "pred_roberta": r.get("pred_roberta", ""),
                    "rob_p1": r.get("rob_p1", ""),
                    "rob_p2": r.get("rob_p2", ""),
                    "pred_qwen": r.get("pred_qwen", ""),
                    "qwen_p1": r.get("qwen_p1", ""),
                    "qwen_p2": r.get("qwen_p2", ""),
                    "text": r["text"],
                    "ext_ai_label": "",
                    "ext_ai_reason": "",
                }
            )

        out = out_dir / f"temporal_R_audit_{stage[:2]}.csv"
        with out.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"[{stage}] inserted={len(inserted)} queue={len(rows)-len(inserted)} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
