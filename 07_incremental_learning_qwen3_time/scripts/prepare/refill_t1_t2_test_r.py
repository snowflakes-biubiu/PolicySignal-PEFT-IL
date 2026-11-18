# -*- coding: utf-8 -*-
"""云端一键修复错标并补齐 T1/T2 test 集 R 类配额（100/100/100）脚本 v2。"""
from __future__ import annotations

import csv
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
    # Step 1: 先应用外部 AI 盲测核实后的 11 条错标修正
    subprocess.run([sys.executable, str(SCRIPTS_DIR / "prepare" / "apply_audit_fixes.py")], check=True)

    cfg = I.read_json(I.IL07_CONFIG)
    c_cfg = cfg["cleaning"]
    clean_dir = I.IL07_DATA_ROOT / "temporal_clean"

    existing_tkeys: set[str] = set()
    for jp in sorted(clean_dir.glob("*.jsonl")):
        for r in I.read_jsonl(jp):
            existing_tkeys.add(B.I.text_key_strong(r["text"]))

    corpus_path = B.find_corpus()
    print(f"[诊断] find_corpus() -> {corpus_path}")
    if corpus_path is None or not Path(corpus_path).is_file():
        print("[ERR] 未找到原始 Parquet 语料，无法从全量库补充 T1/T2 test R。请检查语料路径配置！")
        return 1

    title_domain_map = B.load_title_domain_map()
    _, _, _, refill_era_raw, _ = B.scan_corpus_length_and_pools(
        corpus_path=corpus_path,
        title_domain_map=title_domain_map,
        exclude_tkeys=existing_tkeys,
        cfg=cfg,
        max_long_per_bucket=200,
        max_refill_per_bucket=2000,
    )

    for stage, target_r in [("T1_1949_1978", 100), ("T2_1979_1992", 100)]:
        test_jp = clean_dir / f"{stage}_test.jsonl"
        rows = I.read_jsonl(test_jp)

        # 若 AUD_079 从 R->N 导致 T1 test N=101，移除1条低权重非金标 N 保持 N=100
        n_rows = [r for r in rows if r.get("label") == "N"]
        if len(n_rows) > 100:
            drop_cand = sorted(
                [r for r in n_rows if r.get("label_source") not in ("human_gold", "human_adjudicated")],
                key=lambda x: float(x.get("sample_weight", 1.0)),
            )
            if drop_cand:
                drop_tk = B.I.text_key_strong(drop_cand[0]["text"])
                rows = [r for r in rows if B.I.text_key_strong(r["text"]) != drop_tk]
                print(f"[{stage}_test] 裁剪多余 N 类 1 条，保持 N=100")

        cur_r = sum(1 for r in rows if r.get("label") == "R")
        need = max(0, target_r - cur_r)
        era_cands = [
            r for r in refill_era_raw.get(stage, [])
            if r.get("label") == "R" and B.I.text_key_strong(r["text"]) not in existing_tkeys
        ]
        print(f"[{stage}_test] 当前 R={cur_r}，需补={need}，语料池可用 orig_R1==R 候选={len(era_cands)}")
        if need == 0 or not era_cands:
            I.write_jsonl(test_jp, rows)
            continue

        gold_train_raw, _ = B.build_combined_gold_pools(cfg)
        l1_train = [r for r in gold_train_raw if r.get("gold_origin") == "level1"]
        teacher_dirs = B.ensure_l1_teachers(cfg, l1_train, smoke=False)
        scored = B.score_records_with_dual_teachers(era_cands, teacher_dirs, cfg)
        tier1, tier2, tier3, tier4 = [], [], [], []
        for r in scored:
            if B.I.text_key_strong(r["text"]) in existing_tkeys:
                continue
            pq = r.get("pred_qwen")
            pr = r.get("pred_roberta")
            qp = float(r.get("prob_qwen", r.get("qwen_p1", 0.0)) or 0.0)
            rp = float(r.get("prob_roberta", r.get("rob_p1", 0.0)) or 0.0)
            if pq == "R" and pr == "R":
                if min(qp, rp) >= 0.75:
                    tier1.append((min(qp, rp), "triple_consensus", float(c_cfg["triple_consensus_weight"]), r))
                else:
                    tier2.append((min(qp, rp), "triple_consensus", float(c_cfg["triple_consensus_weight"]), r))
            elif pq == "R" and qp >= 0.75:
                tier3.append((qp, "qwen4b_verified", float(c_cfg.get("qwen4b_verified_weight", 0.78)), r))
            elif pr == "R" and rp >= 0.85:
                tier4.append((rp, "qwen4b_verified", float(c_cfg.get("qwen4b_verified_weight", 0.78)), r))

        for t in (tier1, tier2, tier3, tier4):
            t.sort(key=lambda x: -x[0])
        print(f"[{stage}_test] 候选分档: T1(>=0.75)={len(tier1)}, T2(共识)={len(tier2)}, T3(Qwen>=0.75)={len(tier3)}, T4(Rob>=0.85)={len(tier4)}")

        added = 0
        for _, src, w, r in (tier1 + tier2 + tier3 + tier4):
            if added >= need:
                break
            tk = B.I.text_key_strong(r["text"])
            if tk in existing_tkeys:
                continue
            existing_tkeys.add(tk)
            rows.append({
                **r,
                "label": "R",
                "label_source": src,
                "sample_weight": w,
                "orig_auto_label": r.get("label", "R"),
            })
            added += 1

        I.write_jsonl(test_jp, rows)
        mpath = clean_dir / f"{stage}_test_manifest.csv"
        if mpath.is_file():
            with mpath.open("r", encoding="utf-8-sig") as f:
                mrows = list(csv.DictReader(f))
            if mrows:
                fields = list(mrows[0].keys())
                new_mrows = [{k: rr.get(k, "") for k in fields} for rr in rows]
                with mpath.open("w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(new_mrows)
        print(f"[{stage}_test] 实际补齐 +{added} 条 R，当前总数={len(rows)}")

    subprocess.run([sys.executable, str(SCRIPTS_DIR / "prepare" / "finalize_temporal_report.py")], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
