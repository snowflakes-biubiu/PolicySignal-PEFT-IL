# -*- coding: utf-8 -*-
"""把 07 step2 的 Tier1(金标锚定)+Tier3(三方共识) 组装成 05 domain_incremental 格式。"""
import csv, json, hashlib, random
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(r"c:/Users/snowf/CAPC-CG-Project")
SRC = ROOT / "07_incremental_learning_qwen3_domain/data/domain_step2"
OUT = ROOT / "07_incremental_learning_qwen3_domain/data/domain_incremental"
OUT.mkdir(parents=True, exist_ok=True)

TASKS = {
    "D1": "经济与财税金融", "D2": "教育", "D3": "卫生健康与食药",
    "D4": "农业与农村", "D5": "自然资源与生态环境", "D6": "公共安全与应急管理",
}
STEM2TASK = {f"{k}_{v}": k for k, v in TASKS.items()}
QUOTA = {"train": 200, "test": 100}  # 每 (域, split, 类)
random.seed(20260119)

# 1. 读 tier1 + tier3
pool = []
for fn, tier in [("tier1_gold_anchored.jsonl", 1), ("tier3_triple_consensus.jsonl", 3)]:
    for line in (SRC / fn).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        d["_tier"] = tier
        pool.append(d)
print(f"loaded tier1+tier3 = {len(pool)}")

# 2. 按 (task, split, label) 分桶，Tier1 优先 + Tier3 补足，各桶取满 quota
buckets = defaultdict(lambda: {1: [], 3: []})
for d in pool:
    stem = d.get("task", "")
    task = STEM2TASK.get(stem)
    if not task:
        continue
    label = d.get("label")
    split = d.get("split")
    if label not in ("N", "R", "W") or split not in QUOTA:
        continue
    buckets[(task, split, label)][d["_tier"]].append(d)

def tkey(d):
    return d.get("text_key") or hashlib.md5(d.get("text", "").encode()).hexdigest()

# 全局按 text_key 去重：先收全部已选文本（跨 tier/桶共享），再逐桶配额补足
used_keys = set()
selected_records = []
compose_log = []
for (task, split, label), by_tier in sorted(buckets.items()):
    need = QUOTA[split]
    take_t1, take_t3 = [], []
    for d in by_tier[1]:
        k = tkey(d)
        if k not in used_keys and len(take_t1) < need:
            take_t1.append(d); used_keys.add(k)
    remaining = need - len(take_t1)
    t3_sorted = sorted(by_tier[3], key=lambda x: hashlib.md5(tkey(x).encode()).hexdigest())
    for d in t3_sorted:
        k = tkey(d)
        if k not in used_keys and len(take_t3) < remaining:
            take_t3.append(d); used_keys.add(k)
    if len(take_t1) + len(take_t3) < need:
        print(f"  WARN short: {task}/{split}/{label} need={need} got={len(take_t1)+len(take_t3)}")
    selected_records.extend([(d, task, split, label) for d in (take_t1 + take_t3)])
    compose_log.append((task, split, label, len(take_t1), len(take_t3), need))

print(f"selected total = {len(selected_records)}")

# 3. 转成 05 字段格式
def to_dockey(d):
    dk = d.get("DocumentKey")
    if isinstance(dk, list):
        return dk
    if isinstance(dk, str) and dk:
        return dk.split("|")
    return [str(d.get("DocumentID", "")), str(d.get("year", "")), str(d.get("Title", ""))]

out_rows = defaultdict(list)
for d, task, split, label in selected_records:
    stem = f"{task}_{TASKS[task]}"
    row = {
        "text": d.get("text", ""),
        "label": label,
        "label_source": "auto_R1",
        "level2_auto": d.get("level2_auto") or d.get("level2_gold_label") or "",
        "DocumentID": str(d.get("DocumentID", "")),
        "DocumentKey": to_dockey(d),
        "ParagraphID": str(d.get("ParagraphID", "")),
        "year": int(d.get("year") or 0),
        "era": d.get("era") or "",
        "Title": d.get("Title", ""),
        "IssuingDepartment": d.get("IssuingDepartment", ""),
        "Category": d.get("Category", ""),
        "Validity": d.get("Validity", ""),
        "period": stem,
        "domain": TASKS[task],
        "split": split,
        "task": task,
    }
    out_rows[(stem, split)].append(row)

# 4. 写 12 jsonl + 12 manifest
manifest_rows = defaultdict(list)
for (stem, split), rows in sorted(out_rows.items()):
    jsonl_path = OUT / f"{stem}_{split}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    mf_path = OUT / f"{stem}_{split}_manifest.csv"
    with mf_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["task", "split", "label", "DocumentID", "year", "DocumentKey", "domain", "text_len"])
        for r in rows:
            w.writerow([stem, r["split"], r["label"], r["DocumentID"], r["year"],
                        json.dumps(r["DocumentKey"], ensure_ascii=False), r["domain"], len(r["text"])])
    print(f"wrote {jsonl_path.name}: {len(rows)}")

# 5. build_report.json
build = {
    "version": "domain-incremental-v16-07step2",
    "source": "07 step2a: Tier1金标锚定 + Tier3三方共识 (双师 RoBERTa-large+Qwen3-4B 打分分流)",
    "task_order": TASKS,
    "quotas": {"train": 600, "test": 300},
    "year_range": [1949, 2023],
    "design": {"paragraph_exclusive": True, "document_exclusive": False,
               "note": "段落严格互斥；T1~T5 全覆盖；Tier1优先+Tier3补足"},
    "tasks": {},
}
for task in TASKS:
    stem = f"{task}_{TASKS[task]}"
    entry = {"domain": TASKS[task], "stem": stem}
    for split in ("train", "test"):
        rows = out_rows.get((stem, split), [])
        entry[split] = {
            "n": len(rows),
            "per_class": dict(Counter(r["label"] for r in rows)),
            "docs": len(set(r["DocumentID"] for r in rows)),
            "by_class_era": {c: dict(Counter(r["era"] for r in rows if r["label"] == c)) for c in ("N", "R", "W")},
        }
    build["tasks"][task] = entry
(OUT / "build_report.json").write_text(json.dumps(build, ensure_ascii=False, indent=2), encoding="utf-8")

# 6. validate_report.json
all_rows = [r for rows in out_rows.values() for r in rows]
texts = [r["text"] for r in all_rows]
train_texts = {r["text"] for (stem, split), rows in out_rows.items() if split == "train" for r in rows}
test_texts = {r["text"] for (stem, split), rows in out_rows.items() if split == "test" for r in rows}
validate = {
    "total": len(all_rows),
    "unique_texts": len(set(texts)),
    "train_test_overlap": len(train_texts & test_texts),
    "per_task_split": {f"{stem}_{split}": len(rows) for (stem, split), rows in sorted(out_rows.items())},
    "pass": len(all_rows) == 5400 and len(set(texts)) == len(all_rows) and not (train_texts & test_texts),
}
(OUT / "validate_report.json").write_text(json.dumps(validate, ensure_ascii=False, indent=2), encoding="utf-8")
print("validate:", json.dumps(validate, ensure_ascii=False)[:400])

# 7. compose_log
with (OUT / "compose_log.csv").open("w", encoding="utf-8", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["task", "split", "label", "tier1", "tier3", "quota"])
    w.writerows(compose_log)
print("DONE")
