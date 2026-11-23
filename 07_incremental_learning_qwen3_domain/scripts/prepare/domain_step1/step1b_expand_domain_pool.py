# -*- coding: utf-8 -*-
"""Step 1B：基于全量语料各时间段（T1–T5）真实样本权重，一次性足量扩充 D1–D6 候选池。

核心保证：
1. 统计全量语料中每个 (领域 × W/R/N) 在 T1–T5 五个时间段的实际分布权重，并按此权重分列配额；
2. 排除所有原金标段落及时间增量阶段（temporal）已占用的文档与段落；
3. 严格保证 train 与 test 的 DocumentID 互斥，以及全局 text_key_strong 互斥；
4. 保留自然长文本（>=768 字符）比例，R 类默认按更高倍数放大扩充以防后续清洗缺口。

用法示例：
    python 07_incremental_learning_qwen3_time/scripts/prepare/domain_step1/step1b_expand_domain_pool.py
    python 07_incremental_learning_qwen3_time/scripts/prepare/domain_step1/step1b_expand_domain_pool.py \
        --wn-train-target 700 --r-train-target 1100 --wn-test-target 400 --r-test-target 650
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

STEP1_DIR = Path(__file__).resolve().parent
if str(STEP1_DIR) not in sys.path:
    sys.path.insert(0, str(STEP1_DIR))

import domain_step1_common as D  # noqa: E402


def sample_with_long_ratio(
    items: list[dict[str, Any]],
    k: int,
    natural_long_ratio: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """在单格内尽量按自然长文本比例抽样，不足时用短/中文本补足。"""
    if k <= 0 or not items:
        return []
    if len(items) <= k:
        return list(items)
    longs = [x for x in items if x["text_len"] >= 768]
    shorts = [x for x in items if x["text_len"] < 768]
    rng.shuffle(longs)
    rng.shuffle(shorts)

    want_long = min(len(longs), round(k * natural_long_ratio))
    chosen = longs[:want_long]
    need_short = k - len(chosen)
    chosen.extend(shorts[:need_short])
    if len(chosen) < k:
        rem = longs[want_long:] + shorts[need_short:]
        chosen.extend(rem[: k - len(chosen)])
    return chosen


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="按时间段实际权重一次性足量扩充 D1–D6 候选池")
    ap.add_argument("--corpus", type=str, default=None, help="CN_DOCS_FINAL_complete.parquet 路径")
    ap.add_argument("--hf-snapshot", type=str, default=None, help="HF 金标数据集目录（用于排除金标重合）")
    ap.add_argument("--title-labels", type=str, default=None, help="title_domain_labels_v14.jsonl 路径")
    ap.add_argument("--out-dir", type=Path, default=D.OUT_DATA_DIR)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-len", type=int, default=20)
    ap.add_argument("--max-len", type=int, default=2400)
    ap.add_argument("--max-para-per-doc-bucket", type=int, default=4, help="同文档在同一(域×期×类)格最多取几段")
    ap.add_argument("--wn-train-target", type=int, default=700, help="train 阶段 W/N 类每域扩充候选数")
    ap.add_argument("--r-train-target", type=int, default=1100, help="train 阶段 R 类每域扩充候选数")
    ap.add_argument("--wn-test-target", type=int, default=400, help="test 阶段 W/N 类每域扩充候选数")
    ap.add_argument("--r-test-target", type=int, default=650, help="test 阶段 R 类每域扩充候选数")
    ap.add_argument("--test-doc-ratio", type=float, default=0.35, help="按文档划分给 test 候选池的比例")
    ap.add_argument("--min-per-era", type=int, default=1, help="非空时间段保底抽取数")
    args = ap.parse_args()

    import pyarrow.parquet as pq

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    corpus_path = D.find_corpus(args.corpus)
    title_dom_map = D.load_title_domain_map(args.title_labels)
    train_dom_set = set(D.TRAIN_DOMAINS.values())
    dom_to_id = {v: f"D{k}_{v}" for k, v in D.TRAIN_DOMAINS.items()}

    gold_rows = D.load_gold_splits(args.hf_snapshot, include_level2_as_w=True)
    exclude_texts = {r["text_key"] for r in gold_rows}
    used_temporal_docs, used_temporal_texts = D.load_temporal_used_keys()
    exclude_texts.update(used_temporal_texts)

    print(
        f"[前置排除] 金标+时间增量文本排除 {len(exclude_texts):,} 条，时间增量文档排除 {len(used_temporal_docs):,} 份",
        flush=True,
    )

    # 第一遍：扫描全量语料，统计 D1–D6 × R_1 × T1–T5 真实数量与自然长文本比例，并收集合法候选
    cols = [
        "DocumentID", "ID", "Paragraph_content", "Title", "IssueDate",
        "IssuingDepartment", "Category", "Validity", "R_1", "R_2",
    ]
    pf = pq.ParquetFile(corpus_path)

    corpus_era_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    corpus_long_counts: dict[tuple[str, str], int] = Counter()
    corpus_total_counts: dict[tuple[str, str], int] = Counter()

    # 按文档汇总该文档所属域及所有合法段落，确保全局 text_key_strong 去重与后续 train/test 文档互斥
    seen_tk: set[str] = set(exclude_texts)
    doc_records: dict[str, list[dict[str, Any]]] = defaultdict(list)

    scanned = 0
    kept = 0
    for batch in pf.iter_batches(batch_size=200_000, columns=cols):
        df = batch.to_pandas()
        for rec in df.to_dict("records"):
            scanned += 1
            title = str(rec.get("Title") or "").strip()
            dom = title_dom_map.get(D.title_key(title), "")
            if dom not in train_dom_set:
                continue

            r1 = str(rec.get("R_1") or "").strip().upper()
            if r1 not in {"W", "R", "N"}:
                continue

            yr = D.parse_year(rec.get("IssueDate"))
            era = D.era_of(yr)
            if era == "T?":
                continue

            text = str(rec.get("Paragraph_content") or "").strip()
            tlen = len(text)
            if tlen < args.min_len or tlen > args.max_len or D.is_boilerplate(text):
                continue

            doc_id = str(rec.get("DocumentID") or "").strip()
            if not doc_id or doc_id in used_temporal_docs:
                continue

            # 统计全量真实时间段分布（去重前即可反映真实语料分布；同时对严格去重后的母池统计）
            tk = D.text_key_strong(text)
            if tk in seen_tk:
                continue
            seen_tk.add(tk)

            corpus_era_counts[(dom, r1)][era] += 1
            corpus_total_counts[(dom, r1)] += 1
            if tlen >= 768:
                corpus_long_counts[(dom, r1)] += 1

            doc_records[doc_id].append({
                "text": text,
                "text_key": tk,
                "text_len": tlen,
                "orig_R1": r1,
                "level2_auto": str(rec.get("R_2") or ""),
                "DocumentID": doc_id,
                "ParagraphID": str(rec.get("ID") or ""),
                "year": yr,
                "era": era,
                "Title": title,
                "IssuingDepartment": str(rec.get("IssuingDepartment") or ""),
                "Category": str(rec.get("Category") or ""),
                "Validity": str(rec.get("Validity") or ""),
                "title_domain": dom,
                "task": dom_to_id[dom],
                "DocumentKey": f"{doc_id}|{rec.get('IssueDate') or yr}|{title}",
            })
            kept += 1
        if scanned % 1_000_000 == 0:
            print(f"[语料扫描] 已扫描 {scanned:,} 行，入池去重后 {kept:,} 段", flush=True)

    print(f"[语料扫描完成] 总扫描 {scanned:,} 行，6 域可用去重母池 {kept:,} 段（{len(doc_records):,} 份文档）")

    # 计算每个 (domain, orig_R1) 的真实 T1–T5 权重与自然长文本比例
    era_weights_report: dict[str, Any] = {}
    for k, dom in sorted(D.TRAIN_DOMAINS.items()):
        dkey = f"D{k}_{dom}"
        era_weights_report[dkey] = {}
        for lb in ("W", "R", "N"):
            tot = corpus_total_counts[(dom, lb)]
            ec = corpus_era_counts[(dom, lb)]
            weights = {e: (round(ec[e] / tot, 6) if tot > 0 else 0.0) for e in D.ERA_NAMES}
            long_ratio = round(corpus_long_counts[(dom, lb)] / tot, 6) if tot > 0 else 0.025
            era_weights_report[dkey][lb] = {
                "corpus_total": tot,
                "natural_long_ratio": long_ratio,
                "era_counts": {e: ec[e] for e in D.ERA_NAMES},
                "era_weights": weights,
            }

    (args.out_dir / "domain_corpus_era_weights.json").write_text(
        json.dumps(era_weights_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 按文档主时代分层划分 train 文档与 test 文档（保证 train/test 严格文档互斥）
    doc_ids = sorted(doc_records.keys())
    docs_by_dom_era: dict[tuple[str, str], list[str]] = defaultdict(list)
    for did in doc_ids:
        first = doc_records[did][0]
        docs_by_dom_era[(first["title_domain"], first["era"])].append(did)

    train_docs: set[str] = set()
    test_docs: set[str] = set()
    for (dom, era), dids in sorted(docs_by_dom_era.items()):
        rng.shuffle(dids)
        n_test = max(1, round(len(dids) * args.test_doc_ratio)) if len(dids) >= 2 else 0
        test_docs.update(dids[:n_test])
        train_docs.update(dids[n_test:])

    # 组织各 (domain, split, orig_R1, era) 候选桶，限制同文档在单桶内最多贡献 max_para_per_doc_bucket 段
    buckets: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    per_doc_bucket_cnt: Counter[tuple[str, str, str, str, str]] = Counter()
    for did, recs in doc_records.items():
        split = "test" if did in test_docs else "train"
        rng.shuffle(recs)
        for r in recs:
            bkey = (r["title_domain"], split, r["orig_R1"], r["era"])
            dkey = (did, *bkey)
            if per_doc_bucket_cnt[dkey] < args.max_para_per_doc_bucket:
                per_doc_bucket_cnt[dkey] += 1
                item = dict(r)
                item["split"] = split
                buckets[bkey].append(item)

    # 按真实 T1–T5 权重分列抽取扩充池
    expanded_rows: list[dict[str, Any]] = []
    report_lines = [
        "# 领域增量候选池一次性扩充与时间段权重分列报告",
        "",
        f"- 种子：`{args.seed}`，母池可用去重段落：`{kept:,}`，train/test 文档严格互斥",
        f"- 目标扩充规模：train (W/N={args.wn_train_target}, R={args.r_train_target})；test (W/N={args.wn_test_target}, R={args.r_test_target})",
        "",
        "| 域 | split | R_1 | 目标数 | 实抽数 | T1(目标%/实抽) | T2(目标%/实抽) | T3(目标%/实抽) | T4(目标%/实抽) | T5(目标%/实抽) | ≥768占比 |",
        "|---|---|---|---:|---:|---|---|---|---|---|---:|",
    ]

    for k, dom in sorted(D.TRAIN_DOMAINS.items()):
        dkey = f"D{k}_{dom}"
        for split in ("train", "test"):
            for lb in ("W", "R", "N"):
                target_n = (
                    (args.r_train_target if lb == "R" else args.wn_train_target)
                    if split == "train"
                    else (args.r_test_target if lb == "R" else args.wn_test_target)
                )
                ew_info = era_weights_report[dkey][lb]
                weights = ew_info["era_weights"]
                nat_long = ew_info["natural_long_ratio"]
                caps = {e: len(buckets[(dom, split, lb, e)]) for e in D.ERA_NAMES}

                alloc = D.largest_remainder_allocate(
                    total_target=target_n,
                    weights=weights,
                    capacities=caps,
                    min_per_nonempty=args.min_per_era,
                )

                picked_all: list[dict[str, Any]] = []
                for e in D.ERA_NAMES:
                    picked_e = sample_with_long_ratio(
                        buckets[(dom, split, lb, e)], alloc[e], nat_long, rng
                    )
                    picked_all.extend(picked_e)

                expanded_rows.extend(picked_all)
                n_got = len(picked_all)
                n_long = sum(1 for x in picked_all if x["text_len"] >= 768)
                long_pct = (n_long / n_got * 100.0) if n_got else 0.0
                era_cells = []
                for e in D.ERA_NAMES:
                    w_pct = weights[e] * 100.0
                    c_e = sum(1 for x in picked_all if x["era"] == e)
                    era_cells.append(f"{w_pct:.1f}%/{c_e}")
                report_lines.append(
                    f"| {dkey} | {split} | {lb} | {target_n} | {n_got} | "
                    + " | ".join(era_cells)
                    + f" | {long_pct:.1f}% |"
                )

    pool_out = args.out_dir / "domain_pool_expanded.jsonl"
    D.write_jsonl(pool_out, expanded_rows)
    report_out = args.out_dir / "domain_pool_expand_report.md"
    report_out.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(f"[扩充完成] 共写入 {len(expanded_rows):,} 条候选段落 -> {pool_out}")
    print(f"[权重报告] {report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
