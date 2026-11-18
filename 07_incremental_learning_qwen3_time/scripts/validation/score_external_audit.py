# -*- coding: utf-8 -*-
"""外部 AI 盲测对账与锚点校准噪声评估脚本 (v2，纯标准库)。"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=str(PROJECT_ROOT / "review" / "external_ai_audit_blind.csv"))
    ap.add_argument("--key", default=str(PROJECT_ROOT / "review" / "external_ai_audit_answer_key.csv"))
    ap.add_argument("--out-diff", default=str(PROJECT_ROOT / "reports" / "external_ai_audit_disagreements.csv"))
    args = ap.parse_args()

    with open(args.key, "r", encoding="utf-8-sig") as f:
        key_map = {r["audit_id"]: r for r in csv.DictReader(f)}
    with open(args.pred, "r", encoding="utf-8-sig") as f:
        pred_rows = list(csv.DictReader(f))

    by_src = defaultdict(lambda: [0, 0])
    by_stage = defaultdict(lambda: [0, 0])
    diffs = []
    tot_valid, tot_agree = 0, 0

    for r in pred_rows:
        aid = r["audit_id"]
        ext = (r.get("ext_ai_label") or "").strip().upper()
        if ext not in ("W", "R", "N"):
            continue
        k = key_map.get(aid)
        if not k:
            continue
        tot_valid += 1
        src, st = k["label_source"], k["stage"]
        by_src[src][1] += 1
        by_stage[st][1] += 1
        if ext == k["label"]:
            tot_agree += 1
            by_src[src][0] += 1
            by_stage[st][0] += 1
        else:
            diffs.append({
                "audit_id": aid, "stage": st, "split": k["split"],
                "label_source": src, "current_label": k["label"],
                "ext_ai_label": ext, "ext_ai_reason": r.get("ext_ai_reason", ""),
                "text": k["text"],
            })

    if tot_valid == 0:
        print("[WARN] 未检测到有效 ext_ai_label")
        return 0

    gold_hit, gold_n = by_src.get("human_gold", [0, 0])
    anchor_acc = (gold_hit / gold_n) if gold_n > 0 else 1.0

    print(f"=== 外部 AI 盲测对账与锚点校准汇总 ({tot_valid} 条) ===")
    print(f"原始总一致率: {tot_agree}/{tot_valid} ({tot_agree / tot_valid:.2%})")
    print(f"金标锚点校准基准 (human_gold): {gold_hit}/{gold_n} ({anchor_acc:.2%})")
    print("\n按来源 (原始一致率 -> 相对锚点校准一致率 / 校准后超额分歧):")
    for src, (hit, n) in sorted(by_src.items(), key=lambda x: -x[1][0] / x[1][1]):
        raw_acc = hit / n
        cal_acc = min(1.0, raw_acc / max(1e-6, anchor_acc))
        print(f"  {src:24s}: {hit:2d}/{n:2d} (原始 {raw_acc:6.2%} | 锚点校准 {cal_acc:6.2%} | 超额分歧 {1-cal_acc:6.2%})")

    Path(args.out_diff).parent.mkdir(parents=True, exist_ok=True)
    if diffs:
        with open(args.out_diff, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(diffs[0].keys()))
            w.writeheader()
            w.writerows(diffs)
        print(f"\n[分歧明细] {len(diffs)} 条 -> {args.out_diff}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
