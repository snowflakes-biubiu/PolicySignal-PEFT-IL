# -*- coding: utf-8 -*-
"""云端一键补齐 T1/T2 test 集 R 类配额（T1 79->100, T2 80->100）脚本。

原理：
  复用 build_07_gold_clean_datasets.py 的语料扫描与双师打分缓存，
  仅针对 T1_1949_1978_test（需补 21 条 R）与 T2_1979_1992_test（需补 20 条 R），
  在不碰 train、不跨阶段借样本、严格排除所有现有 train/test 文本的前提下：
    1) 第一梯队：从本时期未使用的 triple_consensus (R, min_prob>=0.75) 中补充；
    2) 第二梯队：若仍不足，从本时期 triple_consensus (R, min_prob>=0.65) 中补充；
    3) 第三梯队：若仍不足，从本时期 qwen4b_verified (pred_qwen==R, qwen_p1>=0.80) 中补充。
  补齐后自动同步更新 *_test.jsonl、*_test_manifest.csv，并运行 finalize_temporal_report.py 刷新终版报告。
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "prepare"))

import il_07_common as I  # noqa: E402
import build_07_gold_clean_datasets as B  # noqa: E402


def main() -> int:
    cfg = I.read_json(I.IL07_CONFIG)
    c_cfg = cfg["cleaning"]
    clean_dir = I.IL07_DATA_ROOT / "temporal_clean"

    # 1. 收集现有所有 temporal_clean 文本键，严格防泄露/防重复
    existing_tkeys: set[str] = set()
    for jp in sorted(clean_dir.glob("*.jsonl")):
        for r in I.read_jsonl(jp):
            existing_tkeys.add(B.I.text_key_strong(r["text"]))

    corpus_path = B.find_corpus()
    title_domain_map = B.load_title_domain_map()
    _, _, _, refill_era_raw, _ = B.scan_corpus_length_and_pools(
        corpus_path=corpus_path,
        title_domain_map=title_domain_map,
        exclude_tkeys=existing_tkeys,
        cfg=cfg,
        max_long_per_bucket=120,
        max_refill_per_bucket=600,
    )

    # 双师 teacher 只准备一次（缓存存在时直接复用，不重训）
    gold_train_raw, _ = B.build_combined_gold_pools(cfg)
    l1_only_train = [r for r in gold_train_raw if r.get("gold_origin") == "level1"]
    teacher_dirs = B.ensure_l1_teachers(cfg, l1_only_train, smoke=False)

    targets = [("T1_1949_1978", 100), ("T2_1979_1992", 100)]
    for stage, target_r in targets:
        test_jp = clean_dir / f"{stage}_test.jsonl"
        rows = I.read_jsonl(test_jp)
        cur_r = sum(1 for r in rows if r.get("label") == "R")
        need = max(0, target_r - cur_r)
        print(f"[{stage}_test] 当前 R={cur_r}，目标={target_r}，需补={need}")
        if need == 0:
            continue

        era_cands = [r for r in refill_era_raw.get(stage, []) if B.I.text_key_strong(r["text"]) not in existing_tkeys]
        if not era_cands:
            print(f"[WARN] {stage} 无可用替补候选")
            continue

        scored = B.score_records_with_dual_teachers(era_cands, teacher_dirs, cfg)
        tier1, tier2, tier3 = [], [], []
        for r in scored:
            if B.I.text_key_strong(r["text"]) in existing_tkeys:
                continue
            pq = r.get("pred_qwen")
            pr = r.get("pred_roberta")
            orig = r.get("label")
            qp = float(r.get("qwen_p1", 0.0))
            rp = float(r.get("rob_p1", 0.0))
            if pq == "R" and pr == "R" and orig == "R":
                if min(qp, rp) >= 0.75:
                    tier1.append((min(qp, rp), "triple_consensus", float(c_cfg["triple_consensus_weight"]), r))
                elif min(qp, rp) >= 0.65:
                    tier2.append((min(qp, rp), "triple_consensus", float(c_cfg["triple_consensus_weight"]), r))
            elif pq == "R" and qp >= 0.80 and (orig == "R" or pr == "R"):
                tier3.append((qp, "qwen4b_verified", float(c_cfg.get("qwen4b_verified_weight", 0.78)), r))

        tier1.sort(key=lambda x: -x[0])
        tier2.sort(key=lambda x: -x[0])
        tier3.sort(key=lambda x: -x[0])

        added = 0
        for _, src, w, r in (tier1 + tier2 + tier3):
            if added >= need:
                break
            tk = B.I.text_key_strong(r["text"])
            if tk in existing_tkeys:
                continue
            existing_tkeys.add(tk)
            new_rec = {
                **r,
                "label": "R",
                "label_source": src,
                "sample_weight": w,
                "orig_auto_label": r.get("label", "R"),
            }
            rows.append(new_rec)
            added += 1

        I.write_jsonl(test_jp, rows)
        # 同步刷新 manifest.csv
        mpath = clean_dir / f"{stage}_test_manifest.csv"
        if mpath.is_file():
            with mpath.open("r", encoding="utf-8-sig") as f:
                mrows = list(csv.DictReader(f))
            if mrows:
                fields = list(mrows[0].keys())
                for rr in rows[len(mrows):]:
                    mrows.append({k: rr.get(k, "") for k in fields})
                with mpath.open("w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(mrows)
        print(f"[{stage}_test] 实际补齐 +{added} 条 R，当前总数={len(rows)}")

    # 刷新权重与终版报告
    subprocess.run([sys.executable, str(SCRIPTS_DIR / "prepare" / "finalize_temporal_report.py")], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
