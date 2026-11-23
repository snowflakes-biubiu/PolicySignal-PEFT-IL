# -*- coding: utf-8 -*-
"""把 T1 train 恢复为 200/200/200：从同阶段 R_1 候选补缺的 W/R，按权重裁多余的 N。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "prepare"))

import il_07_common as I  # noqa: E402
import build_07_gold_clean_datasets as B  # noqa: E402

STAGE = "T1_1949_1978"
LO, HI = 1949, 1978
TARGET = 200


def main() -> int:
    cfg = I.read_json(I.IL07_CONFIG)
    clean = I.IL07_DATA_ROOT / "temporal_clean"
    jp = clean / f"{STAGE}_train.jsonl"
    rows = I.read_jsonl(jp)

    counts = {lb: sum(1 for r in rows if r["label"] == lb) for lb in ("W", "R", "N")}
    print("[before]", counts, flush=True)
    need = {lb: max(0, TARGET - counts[lb]) for lb in ("W", "R", "N")}
    surplus_n = max(0, counts["N"] - TARGET)
    print("[plan] need", need, "trim N", surplus_n, flush=True)

    existing = {
        B.I.text_key_strong(r["text"])
        for f in clean.glob("*.jsonl")
        for r in I.read_jsonl(f)
    }

    picked: dict[str, list[dict]] = {"W": [], "R": []}
    if need["W"] or need["R"]:
        cols = ["DocumentID", "ID", "Paragraph_content", "Title", "IssueDate", "R_1"]
        pf = pq.ParquetFile(B.find_corpus())
        for batch in pf.iter_batches(batch_size=200_000, columns=cols):
            d = batch.to_pydict()
            for i in range(len(d["Paragraph_content"])):
                lb = str(d["R_1"][i] or "").strip()
                if lb not in picked or len(picked[lb]) >= need[lb]:
                    continue
                text = (d["Paragraph_content"][i] or "").strip()
                if len(text) < 20 or len(text) > 2400:
                    continue
                yr = str(d["IssueDate"][i] or "")[:4]
                if not yr.isdigit() or not (LO <= int(yr) <= HI):
                    continue
                key = B.I.text_key_strong(text)
                if key in existing:
                    continue
                existing.add(key)
                picked[lb].append(
                    {
                        "text": text,
                        "user_raw": f"待判断政策段落：\n{text}",
                        "label": lb,
                        "gold_origin": "train_rebalance",
                        "label_source": "orig_R1",
                        "sample_weight": float(cfg["cleaning"].get("qwen4b_verified_weight", 0.78)),
                        "level2_auto": "",
                        "DocumentID": str(d["DocumentID"][i] or ""),
                        "DocumentKey": f"{d['DocumentID'][i]}|{d['IssueDate'][i]}|{d['Title'][i]}",
                        "ParagraphID": str(d["ID"][i] or ""),
                        "year": int(yr),
                        "era": STAGE,
                        "Title": str(d["Title"][i] or ""),
                        "IssuingDepartment": "",
                        "Category": "",
                        "Validity": "",
                        "period": STAGE,
                        "domain": None,
                        "split": "train",
                        "task": STAGE,
                    }
                )
            if all(len(picked[lb]) >= need[lb] for lb in picked):
                break

    for lb in ("W", "R"):
        rows.extend(picked[lb])
        print(f"[add] {lb} +{len(picked[lb])}", flush=True)

    if surplus_n:
        cand = [r for r in rows if r["label"] == "N"]
        cand.sort(key=lambda r: (r.get("label_source") in ("human_gold", "human_adjudicated"),
                                 float(r.get("sample_weight") or 0)))
        drop = cand[:surplus_n]
        drop_keys = {B.I.text_key_strong(r["text"]) for r in drop}
        rows = [r for r in rows if B.I.text_key_strong(r["text"]) not in drop_keys]
        print(f"[trim] N -{len(drop)}", flush=True)

    I.write_jsonl(jp, rows)
    after = {lb: sum(1 for r in rows if r["label"] == lb) for lb in ("W", "R", "N")}
    print("[after]", after, "total", len(rows), flush=True)

    finalize = SCRIPTS / "prepare" / "finalize_temporal_report.py"
    if finalize.is_file():
        subprocess.run([sys.executable, str(finalize)], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
