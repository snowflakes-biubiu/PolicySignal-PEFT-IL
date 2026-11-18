# -*- coding: utf-8 -*-
"""从 full parquet 扩充 T1/T2 的 R 替补池，双师筛选后补足 test。

与 refill_t1_t2_test_r.py 的区别：后者只用 scan_corpus_length_and_pools 的常规替补池
（每 era 上限 600，R 极稀疏），这里直接流式扫全量 parquet，按 R 关键词预筛后取 6000/阶段。
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "prepare"))

import il_07_common as I  # noqa: E402
import build_07_gold_clean_datasets as B  # noqa: E402

R_PAT = re.compile(
    r"禁止|严禁|不准|不得|取缔|吊销|撤销|处罚|追究|停止|限制|查封|没收|禁止性|不得违反|不予"
)
PER_ERA_CAP = 6000
TARGETS = {"T1_1949_1978": 100, "T2_1979_1992": 100}
ERA_RANGE = {"T1_1949_1978": (1949, 1978), "T2_1979_1992": (1979, 1992)}


def main() -> int:
    cfg = I.read_json(I.IL07_CONFIG)
    clean = I.IL07_DATA_ROOT / "temporal_clean"
    corpus = B.find_corpus()
    if corpus is None:
        print("[ERR] 找不到 parquet")
        return 1

    existing = {
        B.I.text_key_strong(r["text"])
        for jp in clean.glob("*.jsonl")
        for r in I.read_jsonl(jp)
    }
    need = {}
    for st, tgt in TARGETS.items():
        rows = I.read_jsonl(clean / f"{st}_test.jsonl")
        need[st] = max(0, tgt - sum(1 for r in rows if r["label"] == "R"))
    print("[need]", need, flush=True)

    pools: dict[str, list[dict]] = {k: [] for k in TARGETS}
    cols = ["DocumentID", "ID", "Paragraph_content", "Title", "IssueDate"]
    pf = pq.ParquetFile(corpus)
    scanned = 0
    for batch in pf.iter_batches(batch_size=200_000, columns=cols):
        d = batch.to_pydict()
        for i in range(len(d["Paragraph_content"])):
            text = (d["Paragraph_content"][i] or "").strip()
            if len(text) < 20 or len(text) > 2400:
                continue
            yr = str(d["IssueDate"][i] or "")[:4]
            if not yr.isdigit():
                continue
            y = int(yr)
            era = next((e for e, (lo, hi) in ERA_RANGE.items() if lo <= y <= hi), None)
            if era is None or len(pools[era]) >= PER_ERA_CAP:
                continue
            key = B.I.text_key_strong(text)
            if key in existing or not R_PAT.search(text):
                continue
            existing.add(key)
            pools[era].append(
                {
                    "text": text,
                    "user_raw": f"待判断政策段落：\n{text}",
                    "label": "R",
                    "label_source": "pool_candidate",
                    "sample_weight": 1.0,
                    "level2_auto": "",
                    "DocumentID": str(d["DocumentID"][i] or ""),
                    "DocumentKey": f"{d['DocumentID'][i]}|{d['IssueDate'][i]}|{d['Title'][i]}",
                    "ParagraphID": str(d["ID"][i] or ""),
                    "year": y,
                    "era": era,
                    "Title": str(d["Title"][i] or ""),
                    "IssuingDepartment": "",
                    "Category": "",
                    "Validity": "",
                    "period": era,
                    "domain": None,
                    "split": "test",
                    "task": era,
                }
            )
        scanned += len(d["Paragraph_content"])
        sizes = {k: len(v) for k, v in pools.items()}
        print(f"[scan] rows={scanned} pools={sizes}", flush=True)
        if all(len(v) >= PER_ERA_CAP for v in pools.values()):
            break

    gold_train_raw, _ = B.build_combined_gold_pools(cfg)
    l1_train = [r for r in gold_train_raw if r.get("gold_origin") == "level1"]
    teacher_dirs = B.ensure_l1_teachers(cfg, l1_train, smoke=False)

    total_added = {}
    for era, rows in pools.items():
        if need[era] <= 0 or not rows:
            total_added[era] = 0
            continue
        scored = B.score_records_with_dual_teachers(rows, teacher_dirs, cfg)
        tier1 = [
            r for r in scored
            if r.get("pred_qwen") == "R" and r.get("pred_roberta") == "R"
            and min(float(r.get("qwen_p1", 0)), float(r.get("rob_p1", 0))) >= 0.75
        ]
        tier2 = [
            r for r in scored
            if r.get("pred_qwen") == "R" and float(r.get("qwen_p1", 0)) >= 0.85
            and r not in tier1
        ]
        tier3 = [
            r for r in scored
            if r.get("pred_roberta") == "R" and float(r.get("rob_p1", 0)) >= 0.85
            and r not in tier1 and r not in tier2
        ]
        print(f"[{era}] 候选={len(scored)} tier1={len(tier1)} tier2={len(tier2)} tier3={len(tier3)} need={need[era]}", flush=True)

        picked: list[dict] = []
        for tier, src in ((tier1, "triple_consensus"), (tier2, "qwen4b_verified"), (tier3, "roberta_verified")):
            for r in sorted(tier, key=lambda x: -min(float(x.get("qwen_p1", 0)), float(x.get("rob_p1", 0)))):
                if len(picked) >= need[era]:
                    break
                rec = dict(r)
                rec["label"] = "R"
                rec["label_source"] = src
                rec["sample_weight"] = float(cfg["cleaning"].get(
                    "triple_consensus_weight" if src == "triple_consensus" else "qwen4b_verified_weight", 0.9))
                rec["gold_origin"] = "r_refill"
                picked.append(rec)
            if len(picked) >= need[era]:
                break

        test_jp = clean / f"{era}_test.jsonl"
        with test_jp.open("a", encoding="utf-8") as f:
            for r in picked:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        total_added[era] = len(picked)
        print(f"[{era}] 实际补入 +{len(picked)} 条 R", flush=True)

    print("[added]", total_added, flush=True)

    finalize = SCRIPTS / "prepare" / "finalize_temporal_report.py"
    if finalize.is_file():
        subprocess.run([sys.executable, str(finalize)], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
