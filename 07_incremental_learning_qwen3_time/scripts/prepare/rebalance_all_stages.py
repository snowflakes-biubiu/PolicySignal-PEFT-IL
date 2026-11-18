# -*- coding: utf-8 -*-
"""对所有阶段做配额均衡：缺的从同阶段 R_1 候选补，多的按权重裁。"""
from __future__ import annotations

import collections
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "prepare"))

import il_07_common as I  # noqa: E402
import build_07_gold_clean_datasets as B  # noqa: E402

STAGES = {
    "T1_1949_1978": (1949, 1978),
    "T2_1979_1992": (1979, 1992),
    "T3_1993_2002": (1993, 2002),
    "T4_2003_2012": (2003, 2012),
    "T5_2013_2023": (2013, 2023),
}
SPLIT_TARGET = {"train": 200, "test": 100}
PER_BUCKET_CAP = 60


def main() -> int:
    cfg = I.read_json(I.IL07_CONFIG)
    clean = I.IL07_DATA_ROOT / "temporal_clean"
    w_default = float(cfg["cleaning"].get("qwen4b_verified_weight", 0.78))

    need_map: dict[tuple[str, str], dict[str, int]] = {}
    for stage, (lo, hi) in STAGES.items():
        for split, target in SPLIT_TARGET.items():
            rows = I.read_jsonl(clean / f"{stage}_{split}.jsonl")
            c = collections.Counter(r["label"] for r in rows)
            need = {lb: max(0, target - c.get(lb, 0)) for lb in "WRN"}
            if any(need.values()):
                need_map[(stage, split)] = need
    print("[need]", need_map, flush=True)
    if not need_map:
        print("[ok] 所有阶段已均衡", flush=True)
        return 0

    existing = {
        B.I.text_key_strong(r["text"])
        for f in clean.glob("*.jsonl")
        for r in I.read_jsonl(f)
    }
    pools: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    cols = ["DocumentID", "ID", "Paragraph_content", "Title", "IssueDate", "R_1"]
    pf = pq.ParquetFile(B.find_corpus())
    for batch in pf.iter_batches(batch_size=200_000, columns=cols):
        d = batch.to_pydict()
        for i in range(len(d["Paragraph_content"])):
            lb = str(d["R_1"][i] or "").strip()
            if lb not in ("W", "R", "N"):
                continue
            yr = str(d["IssueDate"][i] or "")[:4]
            if not yr.isdigit():
                continue
            y = int(yr)
            stage = next((s for s, (lo, hi) in STAGES.items() if lo <= y <= hi), None)
            if stage is None:
                continue
            key = (stage, lb)
            if len(pools[key]) >= PER_BUCKET_CAP:
                continue
            text = (d["Paragraph_content"][i] or "").strip()
            if len(text) < 20 or len(text) > 2400:
                continue
            tk = B.I.text_key_strong(text)
            if tk in existing:
                continue
            existing.add(tk)
            pools[key].append(
                {
                    "text": text,
                    "user_raw": f"待判断政策段落：\n{text}",
                    "label": lb,
                    "gold_origin": "rebalance",
                    "label_source": "orig_R1",
                    "sample_weight": w_default,
                    "level2_auto": "",
                    "DocumentID": str(d["DocumentID"][i] or ""),
                    "DocumentKey": f"{d['DocumentID'][i]}|{d['IssueDate'][i]}|{d['Title'][i]}",
                    "ParagraphID": str(d["ID"][i] or ""),
                    "year": y,
                    "era": stage,
                    "Title": str(d["Title"][i] or ""),
                    "IssuingDepartment": "",
                    "Category": "",
                    "Validity": "",
                    "period": stage,
                    "domain": None,
                }
            )
        if all(len(v) >= PER_BUCKET_CAP for v in pools.values()):
            break

    for (stage, split), need in need_map.items():
        jp = clean / f"{stage}_{split}.jsonl"
        rows = I.read_jsonl(jp)
        target = SPLIT_TARGET[split]
        counts = collections.Counter(r["label"] for r in rows)

        for lb in "WRN":
            surplus = max(0, counts.get(lb, 0) - target)
            if surplus:
                cand = [r for r in rows if r["label"] == lb]
                cand.sort(key=lambda r: (r.get("label_source") in ("human_gold", "human_adjudicated"),
                                         float(r.get("sample_weight") or 0)))
                drop = {B.I.text_key_strong(r["text"]) for r in cand[:surplus]}
                rows = [r for r in rows if B.I.text_key_strong(r["text"]) not in drop]
                print(f"[{stage} {split}] trim {lb} -{len(drop)}", flush=True)

        for lb in "WRN":
            if need.get(lb):
                add = pools.get((stage, lb), [])[: need[lb]]
                for r in add:
                    rows.append(dict(r, split=split, task=stage))
                print(f"[{stage} {split}] add {lb} +{len(add)}", flush=True)

        I.write_jsonl(jp, rows)
        after = collections.Counter(r["label"] for r in rows)
        print(f"[{stage} {split}] -> {dict(after)} total={len(rows)}", flush=True)

    finalize = SCRIPTS / "prepare" / "finalize_temporal_report.py"
    if finalize.is_file():
        subprocess.run([sys.executable, str(finalize)], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
