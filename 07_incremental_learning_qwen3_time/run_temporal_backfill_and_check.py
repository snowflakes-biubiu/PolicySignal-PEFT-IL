#!/usr/bin/env python3
"""Stage 07 Temporal (T1~T5) 回填与下一步测试就绪检查脚本。

用法（在 07_incremental_learning_qwen3 项目根目录运行）：
  1) 仅回填已确认的 272 条（保留 27 条待定）：
     python3 run_temporal_backfill_and_check.py --confirmed temporal_test_confirmed_for_T1_T5.csv
  2) 终审完 27 条后全量 299 条回填并检查：
     python3 run_temporal_backfill_and_check.py --confirmed temporal_test_confirmed_for_T1_T5.csv --uncertain temporal_test_uncertain_for_user.csv
"""
import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path


def patch_refill_limit(build_script: Path, target_limit: int = 400) -> None:
    text = build_script.read_text(encoding="utf-8")
    pattern = r"(max_refill_per_bucket:\s*int\s*=\s*)(\d+)"
    m = re.search(pattern, text)
    if not m:
        print(f"[WARN] 未找到 max_refill_per_bucket 定义，跳过自动修改: {build_script}")
        return
    cur = int(m.group(2))
    if cur < target_limit:
        new_text = re.sub(pattern, rf"\g<1>{target_limit}", text, count=1)
        build_script.write_text(new_text, encoding="utf-8")
        print(f"[PATCH] 已将 {build_script.name} 的 max_refill_per_bucket 从 {cur} 提升至 {target_limit}")
    else:
        print(f"[OK] max_refill_per_bucket 当前为 {cur} (>= {target_limit})")


def check_uncertain_filled(uncertain_csv: Path) -> tuple[int, int]:
    with uncertain_csv.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    filled = sum(1 for r in rows if (r.get("manual_label") or "").strip() in ("W", "R", "N"))
    return filled, len(rows)


def check_summary_table(summary_csv: Path) -> bool:
    if not summary_csv.exists():
        print(f"[WARN] 未找到汇总表: {summary_csv}")
        return False
    with summary_csv.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    print("\n=== T1~T5 最新清洗配额检查 ===")
    all_ok = True
    for r in rows:
        task = r.get("task", "") or r.get("dataset", "") or r.get("bucket", "")
        if not any(t in task for t in ("T1", "T2", "T3", "T4", "T5")):
            continue
        split = r.get("split", "")
        total = r.get("total", "") or r.get("final_count", "") or r.get("count", "")
        try:
            n = int(float(total))
        except Exception:
            n = -1
        target = 600 if "train" in split else 300
        status = "OK" if n >= target else f"缺 {target - n}"
        if n < target:
            all_ok = False
        print(f"  {task:16s} | {split:6s} | count={n:4d} (目标 {target}) -> {status}")
    return all_ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirmed", required=True, help="已确认标注 CSV (temporal_test_confirmed_for_T1_T5.csv)")
    ap.add_argument("--uncertain", default=None, help="可选：用户终审后的疑难样本 CSV (temporal_test_uncertain_for_user.csv)")
    ap.add_argument("--build-script", default="scripts/prepare/build_07_gold_clean_datasets.py")
    ap.add_argument("--summary-csv", default="outputs/cleaning/cleaning_summary_table.csv")
    ap.add_argument("--refill-limit", type=int, default=400)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    build_script = Path(args.build_script)
    if not build_script.exists():
        print(f"[ERR] 找不到清洗脚本: {build_script}，请在 07_incremental_learning_qwen3 根目录运行")
        return 1

    review_files = [args.confirmed]
    unfilled_cnt = 0
    if args.uncertain:
        u_path = Path(args.uncertain)
        filled, total = check_uncertain_filled(u_path)
        unfilled_cnt = total - filled
        print(f"[CHECK] 疑难样本文件 {u_path.name}: 已填 {filled}/{total}")
        if filled > 0:
            review_files.append(args.uncertain)

    patch_refill_limit(build_script, target_limit=args.refill_limit)

    cmd = [sys.executable, str(build_script), "--apply-manual-review", *review_files]
    if args.dry_run:
        cmd.append("--dry-run")
    print("[RUN]", " ".join(cmd))
    res = subprocess.run(cmd)
    if res.returncode != 0:
        print(f"[ERR] 清洗回填脚本执行失败 (exit={res.returncode})")
        return res.returncode

    summary_ok = check_summary_table(Path(args.summary_csv))
    print("\n=== 下一步测试就绪判定 ===")
    if summary_ok and unfilled_cnt == 0:
        print("[READY] T1~T5 配额已补齐且时间 test 集疑难样本全部闭环，可以开始 Temporal 下一步训练与评测！")
        return 0
    if not summary_ok:
        print("[BLOCKED] T1~T5 仍有阶段未达到 600/300 配额，请检查语料替补池或进一步放宽 --refill-limit。")
    if unfilled_cnt > 0:
        print(f"[BLOCKED] 仍有 {unfilled_cnt} 条疑难样本未填 manual_label，建议终审补全后再正式评测 test 集。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())