# -*- coding: utf-8 -*-
"""Step 1C：调用外部 API 对扩充候选池进行段落级领域二次核验（批量省 Token 版）。

默认采用 --batch-size 15 + --prompt-mode lite（仅约 1,300 字 6 域边界）+ --max-chars 400，
相比单条全量提示词可节省 90% 以上 token 与请求次数。

用法示例：
    python 07_incremental_learning_qwen3_time/scripts/prepare/domain_step1/step1c_verify_pool_domains_api.py --dry-run
    python 07_incremental_learning_qwen3_time/scripts/prepare/domain_step1/step1c_verify_pool_domains_api.py \
        --model qwen-plus --batch-size 15 --prompt-mode lite --max-chars 400 --workers 10 --resume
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


def build_verify_batch_prompt(domains: list[str], domain_defs: str) -> str:
    dom_list_str = "、".join(domains)
    return (
        "你是中国中央政府政策文本领域核验专家。请结合每条样本的【目标领域(target)】【标题】【段落正文】，"
        "判断段落**正文内容**是否真正属于 target（boundary-v4 标准）：\n"
        "1. 正文核心业务属于 target（含综合性文件里的该域专章专条）→ keep=true, para_domain=target；\n"
        "2. 正文明显属于其他域（如教育文件里讲消防/基建/环保排污）→ keep=false，并给出真实 para_domain；\n"
        "3. 纯程序性套话、签发抄送、无实质内容 → keep=false, para_domain=“无法归类”。\n"
        f"可选领域：{dom_list_str}、{D.DOMAIN_UNSURE}\n\n"
        f"【6 训练域边界参考】\n{domain_defs}\n\n"
        "请只输出严格 JSON 数组，每条对应输入 id：\n"
        '[{"id": 0, "keep": true, "para_domain": "教育", "confidence": 0.92, "reason": "15字内简述"}]'
    )


def write_verify_outputs(
    pool_rows: list[dict[str, Any]],
    verdicts_by_tk: dict[str, dict[str, Any]],
    out_dir: Path,
    min_conf: float,
) -> None:
    verified_rows: list[dict[str, Any]] = []
    tot_cnt: Counter[tuple[str, str, str]] = Counter()
    keep_cnt: Counter[tuple[str, str, str]] = Counter()
    era_keep_cnt: Counter[tuple[str, str, str, str]] = Counter()

    for r in pool_rows:
        tk = r["text_key"]
        v = verdicts_by_tk.get(tk)
        if not v:
            continue
        key = (r["task"], r["split"], r["orig_R1"])
        tot_cnt[key] += 1
        is_ok = (
            bool(v.get("keep"))
            and v.get("para_domain") == r["title_domain"]
            and float(v.get("confidence", 0.0)) >= min_conf
        )
        if is_ok:
            keep_cnt[key] += 1
            era_keep_cnt[(r["task"], r["split"], r["orig_R1"], r["era"])] += 1
            item = dict(r)
            item["domain_verified"] = True
            item["domain_confidence"] = v.get("confidence")
            item["domain_reason"] = v.get("reason")
            item["domain_model"] = v.get("domain_model")
            verified_rows.append(item)

    D.write_jsonl(out_dir / "domain_pool_verified.jsonl", verified_rows)

    lines = [
        "# 领域增量候选池段落级 API 二次核验报告",
        "",
        f"- 已核验候选总数：{sum(tot_cnt.values()):,}，通过核验（`keep=true & 同域 & conf≥{min_conf}`）：**{len(verified_rows):,}**",
        "",
        "| 域 | split | R_1 | 送检数 | 通过数 | 通过率 | T1 | T2 | T3 | T4 | T5 | 达标(train≥200/test≥100) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for k, dom in sorted(D.TRAIN_DOMAINS.items()):
        dkey = f"D{k}_{dom}"
        for split in ("train", "test"):
            need = 200 if split == "train" else 100
            for lb in ("W", "R", "N"):
                t = tot_cnt[(dkey, split, lb)]
                p = keep_cnt[(dkey, split, lb)]
                rate = (p / t * 100.0) if t else 0.0
                eras = [str(era_keep_cnt[(dkey, split, lb, e)]) for e in D.ERA_NAMES]
                ok_flag = "达标" if p >= need else f"缺 {need - p}"
                lines.append(
                    f"| {dkey} | {split} | {lb} | {t} | {p} | {rate:.1f}% | "
                    + " | ".join(eras)
                    + f" | {ok_flag} |"
                )

    rep_path = out_dir / "domain_pool_verify_report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[核验完成] 通过 {len(verified_rows):,} 条 -> {out_dir / 'domain_pool_verified.jsonl'}")
    print(f"[核验报告] {rep_path}")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="批量省 Token 版：外部 API 段落级领域二次核验")
    ap.add_argument("--pool", type=Path, default=D.OUT_DATA_DIR / "domain_pool_expanded.jsonl")
    ap.add_argument("--out-dir", type=Path, default=D.OUT_DATA_DIR)
    ap.add_argument("--model", type=str, default=D.DEFAULT_MODEL)
    ap.add_argument("--base-url", type=str, default=D.DEFAULT_BASE_URL)
    ap.add_argument("--api-key", type=str, default=None)
    ap.add_argument("--batch-size", type=int, default=15, help="每次 API 请求打包条数（默认 15）")
    ap.add_argument("--prompt-mode", choices=("lite", "full"), default="lite", help="提示词精简模式或全量模式")
    ap.add_argument("--max-chars", type=int, default=400, help="单条正文截断字符上限（0 表示不截断）")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--min-conf", type=float, default=0.75)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--only-domain", type=str, default=None, help="只核验指定域，如 D1_经济与财税金融")
    ap.add_argument("--only-label", type=str, default=None, help="只核验指定 R_1 类别，如 R")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.pool.is_file():
        raise FileNotFoundError(f"未找到扩充候选池: {args.pool}，请先运行 step1b_expand_domain_pool.py")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pool_rows = D.read_jsonl(args.pool)
    target_rows = [
        r for r in pool_rows
        if (not args.only_domain or r.get("task") == args.only_domain)
        and (not args.only_label or r.get("orig_R1") == args.only_label.upper())
    ]

    verdicts_path = args.out_dir / "domain_pool_verdicts.jsonl"
    verdicts_by_tk: dict[str, dict[str, Any]] = {}
    if args.resume and verdicts_path.is_file():
        for v in D.read_jsonl(verdicts_path):
            if v.get("text_key"):
                verdicts_by_tk[v["text_key"]] = v
        print(f"[断点续跑] 已加载历史核验结果 {len(verdicts_by_tk):,} 条")

    todo = [r for r in target_rows if r["text_key"] not in verdicts_by_tk]
    # 按 target_domain 分组排序，进一步提升批内语义一致性与前缀缓存命中率
    todo.sort(key=lambda x: (x.get("title_domain", ""), x.get("orig_R1", ""), x.get("era", "")))

    domains, domain_defs = D.load_taxonomy(prompt_mode=args.prompt_mode, scope="6")
    sys_prompt = build_verify_batch_prompt(domains, domain_defs)

    bs = max(1, args.batch_size)
    batches = [todo[i : i + bs] for i in range(0, len(todo), bs)]
    print(
        f"[待核验] 候选池目标 {len(target_rows):,} 条，本次待调 API {len(todo):,} 条，"
        f"batch_size={bs}（共 {len(batches)} 次请求），prompt={args.prompt_mode}({len(sys_prompt)}字)"
    )

    if args.dry_run:
        if batches:
            sample_payload = [
                {
                    "id": idx,
                    "target": r["title_domain"],
                    "title": (r.get("Title") or "")[:60],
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
                "target": r["title_domain"],
                "title": (r.get("Title") or "")[:80],
                "text": D.truncate_snippet(r["text"], args.max_chars),
            }
            for idx, r in enumerate(batch_rows)
        ]
        user_prompt = "请逐条核验以下段落是否真正属于各自 target 领域，返回 JSON 数组：\n" + json.dumps(
            payload, ensure_ascii=False
        )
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
                by_id[int(item.get("id"))] = item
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
            keep = bool(obj.get("keep", False))
            conf = float(obj.get("confidence", 0.0) or 0.0)
            reason = str(obj.get("reason") or "").strip()
            out_items.append({
                "text_key": r["text_key"],
                "task": r["task"],
                "split": r["split"],
                "orig_R1": r["orig_R1"],
                "target_domain": r["title_domain"],
                "keep": keep,
                "para_domain": para_dom,
                "confidence": round(conf, 4),
                "reason": reason,
                "domain_model": args.model,
            })

        if missing_rows and len(batch_rows) > 1:
            for mr in missing_rows:
                out_items.extend(_run_batch([mr]))
        return out_items

    mode = "a" if args.resume and verdicts_path.is_file() else "w"
    completed = 0
    with verdicts_path.open(mode, encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(_run_batch, b): b for b in batches}
            pending = set(futures.keys())
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    results = fut.result()
                    for res in results:
                        verdicts_by_tk[res["text_key"]] = res
                        fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                        completed += 1
                    if completed % 150 == 0 or not pending:
                        fout.flush()
                        print(f"[进度] {completed}/{len(todo)} (tokens={token_stats})", flush=True)

    write_verify_outputs(pool_rows, verdicts_by_tk, args.out_dir, args.min_conf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
