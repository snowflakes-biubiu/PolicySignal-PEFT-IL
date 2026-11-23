# -*- coding: utf-8 -*-
"""Step 1A：对论文原金标（Level-1 + Level-2→W）进行段落级 14 领域标定（支持批量省 Token 模式）。

用法示例：
    python 07_incremental_learning_qwen3_time/scripts/prepare/domain_step1/step1a_annotate_gold_domains.py --dry-run
    python 07_incremental_learning_qwen3_time/scripts/prepare/domain_step1/step1a_annotate_gold_domains.py \
        --model qwen-plus --batch-size 15 --prompt-mode lite --max-chars 400 --workers 8 --resume
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

STEP1_DIR = Path(__file__).resolve().parent
if str(STEP1_DIR) not in sys.path:
    sys.path.insert(0, str(STEP1_DIR))

import domain_step1_common as D  # noqa: E402


def backtrace_gold_metadata(
    gold_rows: list[dict[str, Any]],
    corpus_path: Path,
    title_dom_map: dict[str, str],
) -> None:
    import pyarrow.parquet as pq

    target_keys = {r["text_key"] for r in gold_rows}
    meta_by_tk: dict[str, dict[str, Any]] = {}
    pf = pq.ParquetFile(corpus_path)
    cols = ["DocumentID", "Paragraph_content", "Title", "IssueDate", "IssuingDepartment"]
    for batch in pf.iter_batches(batch_size=200_000, columns=cols):
        df = batch.to_pandas()
        for rec in df.to_dict("records"):
            tk = D.text_key_strong(rec.get("Paragraph_content", ""))
            if tk in target_keys and tk not in meta_by_tk:
                yr = D.parse_year(rec.get("IssueDate"))
                title = str(rec.get("Title") or "")
                meta_by_tk[tk] = {
                    "DocumentID": str(rec.get("DocumentID") or ""),
                    "Title": title,
                    "year": yr,
                    "era": D.era_of(yr),
                    "IssuingDepartment": str(rec.get("IssuingDepartment") or ""),
                    "title_domain": title_dom_map.get(D.title_key(title), ""),
                }
        if len(meta_by_tk) >= len(target_keys):
            break

    hit = 0
    for r in gold_rows:
        m = meta_by_tk.get(r["text_key"])
        if m:
            r.update(m)
            hit += 1
        else:
            r.setdefault("DocumentID", "")
            r.setdefault("Title", "")
            r.setdefault("year", None)
            r.setdefault("era", "T?")
            r.setdefault("IssuingDepartment", "")
            r.setdefault("title_domain", "")
    print(f"[元数据回查] 金标命中全量语料 {hit}/{len(gold_rows)} 条")


def build_batch_system_prompt(domains: list[str], domain_defs: str) -> str:
    dom_list_str = "、".join(domains)
    return (
        "你是中国中央政府政策文本领域分类专家。请按 boundary-v4 定义，结合【标题】与【段落正文】判断每条段落**实际所属的唯一核心领域**。\n"
        "当标题属于宏观综合文件但正文聚焦某一具体领域（如教育、卫生、环保、农业、安全等）时，以**段落正文**实际业务为准。\n"
        f"可选领域（只能选其一，无法归类填“{D.DOMAIN_UNSURE}”）：{dom_list_str}、{D.DOMAIN_UNSURE}\n\n"
        f"【领域边界参考】\n{domain_defs}\n\n"
        "请只输出严格 JSON 数组，数组每个元素对应输入的一条 id，格式：\n"
        '[{"id": 0, "para_domain": "教育", "confidence": 0.95, "reason": "15字内简述"}]'
    )


def build_summary(rows: list[dict[str, Any]], out_dir: Path) -> None:
    counts: dict[tuple[str, str, str], int] = Counter()
    all_dom_counts: Counter[str] = Counter()
    for r in rows:
        dom = r.get("para_domain") or D.DOMAIN_UNSURE
        all_dom_counts[dom] += 1
        counts[(dom, r["gold_split"], r["label"])] += 1

    train_dom_names = [name for _, name in sorted(D.TRAIN_DOMAINS.items())]
    shortboard: dict[str, dict[str, int]] = {"train": {}, "validation": {}}
    for sp in ("train", "validation"):
        for lb in ("W", "R", "N"):
            vals = [counts[(dom, sp, lb)] for dom in train_dom_names]
            shortboard[sp][lb] = min(vals) if vals else 0

    summary = {
        "total_gold_annotated": len(rows),
        "all_domain_counts": dict(all_dom_counts.most_common()),
        "shortboard_min_across_D1_D6": shortboard,
        "matrix": {
            f"D{k}_{dom}": {
                sp: {lb: counts[(dom, sp, lb)] for lb in ("W", "R", "N")}
                for sp in ("train", "validation")
            }
            for k, dom in sorted(D.TRAIN_DOMAINS.items())
        },
    }
    (out_dir / "gold_domain_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# 金标段落级领域标定统计与短板效应报告",
        "",
        f"- 总标注金标数：{len(rows)}",
        "",
        "| 域 | train_W | train_R | train_N | train合计 | val_W | val_R | val_N | val合计 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, dom in sorted(D.TRAIN_DOMAINS.items()):
        tw, tr, tn = counts[(dom, "train", "W")], counts[(dom, "train", "R")], counts[(dom, "train", "N")]
        vw, vr, vn = counts[(dom, "validation", "W")], counts[(dom, "validation", "R")], counts[(dom, "validation", "N")]
        lines.append(
            f"| D{k}_{dom} | {tw} | {tr} | {tn} | {tw+tr+tn} | {vw} | {vr} | {vn} | {vw+vr+vn} |"
        )
    lines.extend([
        f"| **短板最小值 (min D1–D6)** | **{shortboard['train']['W']}** | **{shortboard['train']['R']}** | **{shortboard['train']['N']}** | **{sum(shortboard['train'].values())}** | **{shortboard['validation']['W']}** | **{shortboard['validation']['R']}** | **{shortboard['validation']['N']}** | **{sum(shortboard['validation'].values())}** |",
        "",
        "## 其余领域及未归类分布",
        "",
    ])
    for dom, cnt in all_dom_counts.most_common():
        if dom not in train_dom_names:
            lines.append(f"- {dom}: {cnt}")
    (out_dir / "gold_domain_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[统计完成] 短板最小值 train={shortboard['train']}, validation={shortboard['validation']}")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="批量省 Token 模式：金标段落级 14 领域外部 API 标定")
    ap.add_argument("--hf-snapshot", type=str, default=None)
    ap.add_argument("--corpus", type=str, default=None)
    ap.add_argument("--title-labels", type=str, default=None)
    ap.add_argument("--out-dir", type=Path, default=D.OUT_DATA_DIR)
    ap.add_argument("--no-include-l2", action="store_true")
    ap.add_argument("--model", type=str, default=D.DEFAULT_MODEL)
    ap.add_argument("--base-url", type=str, default=D.DEFAULT_BASE_URL)
    ap.add_argument("--api-key", type=str, default=None)
    ap.add_argument("--batch-size", type=int, default=15, help="每次 API 请求打包条数（默认 15）")
    ap.add_argument("--prompt-mode", choices=("lite", "full"), default="lite", help="提示词精简模式或全量模式")
    ap.add_argument("--max-chars", type=int, default=400, help="单条正文截断字符上限（0 表示不截断）")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gold_rows = D.load_gold_splits(args.hf_snapshot, include_level2_as_w=not args.no_include_l2)
    corpus_path = D.find_corpus(args.corpus)
    try:
        title_dom_map = D.load_title_domain_map(args.title_labels)
    except FileNotFoundError:
        title_dom_map = {}

    backtrace_gold_metadata(gold_rows, corpus_path, title_dom_map)
    domains, domain_defs = D.load_taxonomy(prompt_mode=args.prompt_mode, scope="14")
    sys_prompt = build_batch_system_prompt(domains, domain_defs)

    out_jsonl = args.out_dir / "gold_domain_annotated.jsonl"
    done_map: dict[str, dict[str, Any]] = {}
    if args.resume and out_jsonl.is_file():
        for r in D.read_jsonl(out_jsonl):
            if r.get("text_key") and r.get("para_domain"):
                done_map[r["text_key"]] = r
        print(f"[断点续跑] 已加载历史结果 {len(done_map)} 条")

    todo = [r for r in gold_rows if r["text_key"] not in done_map]
    bs = max(1, args.batch_size)
    batches = [todo[i : i + bs] for i in range(0, len(todo), bs)]
    print(
        f"[待标注] 总金标 {len(gold_rows)} 条，待调 API {len(todo)} 条，"
        f"batch_size={bs}（共 {len(batches)} 次请求），prompt={args.prompt_mode}({len(sys_prompt)}字)"
    )

    if args.dry_run:
        if batches:
            sample_payload = [
                {
                    "id": idx,
                    "title": (r.get("Title") or "")[:60],
                    "dept": (r.get("IssuingDepartment") or "")[:30],
                    "text": D.truncate_snippet(r["text"], args.max_chars),
                }
                for idx, r in enumerate(batches[0][:3])
            ]
            print("\n=== 示例 User Prompt (前3条) ===")
            print(json.dumps(sample_payload, ensure_ascii=False, indent=2))
        return 0

    from openai import OpenAI

    api_key = D.load_api_key(args.api_key)
    client = OpenAI(api_key=api_key, base_url=args.base_url)
    valid_set = set(domains)
    lock = threading.Lock()
    token_stats = {"prompt_tokens": 0, "completion_tokens": 0}

    def _run_batch(batch_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        payload = [
            {
                "id": idx,
                "title": (r.get("Title") or "")[:80],
                "dept": (r.get("IssuingDepartment") or "")[:30],
                "text": D.truncate_snippet(r["text"], args.max_chars),
            }
            for idx, r in enumerate(batch_rows)
        ]
        user_prompt = "请判断以下政策段落所属领域并按 JSON 数组输出：\n" + json.dumps(payload, ensure_ascii=False)
        arr, usage = D.call_chat_json_array(
            client=client,
            model=args.model,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            enable_thinking=args.enable_thinking,
        )
        with lock:
            token_stats["prompt_tokens"] += usage.get("prompt_tokens", 0)
            token_stats["completion_tokens"] += usage.get("completion_tokens", 0)

        by_id: dict[int, dict[str, Any]] = {}
        for item in arr:
            try:
                iid = int(item.get("id"))
                by_id[iid] = item
            except Exception:
                continue

        out_items: list[dict[str, Any]] = []
        missing_rows: list[dict[str, Any]] = []
        for idx, r in enumerate(batch_rows):
            obj = by_id.get(idx)
            if obj is None:
                missing_rows.append(r)
                continue
            raw_dom = str(obj.get("para_domain") or "").strip()
            para_dom = raw_dom if raw_dom in valid_set else D.DOMAIN_UNSURE
            conf = float(obj.get("confidence", 0.0) or 0.0)
            reason = str(obj.get("reason") or "").strip()
            res = dict(r)
            res.update({
                "para_domain": para_dom,
                "domain_confidence": round(conf, 4),
                "domain_reason": reason,
                "domain_model": args.model,
            })
            out_items.append(res)

        # 若偶发漏返回少数 id，自动单条补齐
        if missing_rows and len(batch_rows) > 1:
            for mr in missing_rows:
                out_items.extend(_run_batch([mr]))
        return out_items

    mode = "a" if args.resume and out_jsonl.is_file() else "w"
    completed = 0
    with out_jsonl.open(mode, encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(_run_batch, b): b for b in batches}
            pending = set(futures.keys())
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    results = fut.result()
                    for res in results:
                        done_map[res["text_key"]] = res
                        fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                        completed += 1
                    fout.flush()
                    print(f"[进度] {completed}/{len(todo)} (tokens={token_stats})", flush=True)

    final_rows = [done_map[r["text_key"]] for r in gold_rows if r["text_key"] in done_map]
    build_summary(final_rows, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
