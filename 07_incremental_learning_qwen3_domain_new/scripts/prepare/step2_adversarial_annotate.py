# -*- coding: utf-8 -*-
"""Step 2：无 API 网页对话版——异构双强盲标对抗（Gemini vs Claude）导出与回收合并工具。

无需任何 API Key，采用“盲标分批导出 -> 分别直接发给 Gemini / Claude 对话标注 -> 自动回收合并”流程：

1. 导出盲标包与对话提示词（默认动作）：
   python scripts/prepare/step2_adversarial_annotate.py --action export --chunk-size 150
   产出：
   - data/stage2_adversarial/export_blind/CHAT_ANNOTATION_PROMPT.md （直接复制给 Gemini / Claude 的统一指令）
   - data/stage2_adversarial/export_blind/hard_queue_blind_all.csv   （全量盲标表，已彻底隐藏原标与双师预测）
   - data/stage2_adversarial/export_blind/batches/batch_01_*.csv ... （按每批 150 条切分，方便网页端逐批上传）
   - data/stage2_adversarial/imports/gemini/  （把 Gemini 导出的结果 csv/txt 放入此目录）
   - data/stage2_adversarial/imports/claude/  （把 Claude 导出的结果 csv/txt 放入此目录）

2. 回收双强对话标注结果并生成共识/分歧表：
   python scripts/prepare/step2_adversarial_annotate.py --action merge
   产出（与 Step 3 / Step 4 完全兼容）：
   - data/stage2_adversarial/adversarial_consensus.jsonl             （双强一致，直接采信）
   - data/stage2_adversarial/adversarial_disagreement_for_human.csv  （双强分歧，并列展示双方理由供人工终裁）
   - data/stage2_adversarial/consensus_audit_sample_100.csv          （随机抽检 100 条共识，用于计算人机 Cohen's Kappa）
   - data/stage2_adversarial/step2_adversarial_summary.json
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from domain_new_common import (
    LABELS,
    NEW_ROOT,
    cohen_kappa,
    load_config,
    read_jsonl,
    write_csv,
    write_jsonl,
)

CHAT_PROMPT_MD = """# 中国政府政策段落 W / R / N 三分类盲标指令（Gemini / Claude 通用）

请你作为中国政府政策文本信号分类专家，对附件 CSV 文件中的每一条政策段落独立进行分类标注，归入 **`W`**、**`R`** 或 **`N`** 之一。

## 一、 核心分类定义与边界消歧准则

- **`W`（肯定性行政指令）**：上级对下级政府/部门的任务部署、推进要求、制度规范或执法处罚赋权。
- **`R`（禁止性行政指令）**：明确设定行为禁止、产业准入红线或行政禁令（如“严禁、禁止、不得……”）。
- **`N`（无指令/中性文本）**：背景陈述、既往工作汇报总结、常规办事申报流程，或受众为非政府主体（个人/医师/患者/当事人）的义务说明。

**遇到复合长难句时，严格执行以下三条消歧准则：**
1. **【实质禁令(R) vs 合作共享义务(W)】**：若段落核心设定了产业准入或行政红线（如“禁止新建高硫矿井”“规范性文件不得设定行政许可/处罚”“招标不得违反原则”），即使后文附带配套改造要求，仍判 **`R`**；但若全段旨在提倡推广/合作部署，仅末句重申“成果不得由单一单位独占”等配套共享义务，主旨属积极行政部署，判 **`W`**。
2. **【执法处分授权归 W】**：凡规定“违法/泄密由行政机关处警告/罚款/拘留/追究刑责”或“行政部门不予受理申请”，均属赋予国家机关的法定执法与审查职权，判 **`W`** 而非 `R`。
3. **【非政府受众与既往汇报归 N】**：凡受众为“医师、患者、当事人、企业/个人”的常规办事手续说明，或属于“开展了调查摸底工作”等既往情况回顾，均非上对下政府指令，判 **`N`**。

## 二、 严格输出格式要求

请逐条输出标准 **CSV**（务必包含表头，且覆盖附件中的**全部 `queue_id`**，不要漏行、不要合并行；若 `rationale` 含逗号请用英文双引号包裹）：

```csv
queue_id,label,confidence,rationale
H0001,W,0.92,主旨为部署专项资金规范管理与监督考核
H0002,R,0.95,首句明确禁止新建高耗能违规项目红线
```

- `queue_id`：与输入 CSV 完全一致的编号（如 `H0001`）。
- `label`：仅限单个大写字母 `W`、`R` 或 `N`。
- `confidence`：`0.50`–`1.00` 之间的置信度小数。
- `rationale`：30 字以内的一句话核心判别依据。

请直接生成可下载的 CSV 文件（或放在单个 ```csv 代码块中），不要省略任何行。
"""


def _parse_model_outputs_from_dir(folder: Path) -> dict[str, dict[str, Any]]:
    """容错读取目录下所有 .csv / .txt / .md / .jsonl 文件中的标注结果。
    支持：
    - 标准 CSV（含 UTF-8 BOM）；
    - 直接从网页对话复制保存的含 ```csv ... ``` 代码块的 .txt / .md；
    - JSONL 文件。
    返回映射：key(queue_id 或 text_key) -> {label, confidence, rationale}
    """
    parsed: dict[str, dict[str, Any]] = {}
    if not folder.is_dir():
        return parsed

    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in {".csv", ".txt", ".md", ".jsonl"}
    )
    for fp in files:
        raw = fp.read_text(encoding="utf-8-sig", errors="replace").strip()
        if not raw:
            continue

        if fp.suffix.lower() == ".jsonl":
            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                k = str(obj.get("queue_id") or obj.get("text_key") or "").strip()
                lb = str(obj.get("label") or "").strip().upper()
                if k and lb in LABELS:
                    parsed[k] = {
                        "label": lb,
                        "confidence": float(obj.get("confidence") or 0.85),
                        "rationale": str(obj.get("rationale") or "").strip()[:120],
                    }
            continue

        # 提取所有 ```csv ... ``` 代码块；若无代码块则整体按 CSV 解析
        blocks = re.findall(r"```(?:csv)?\s*\n(.*?)```", raw, flags=re.S | re.I)
        candidates = blocks if blocks else [raw]

        for blk in candidates:
            lines = [ln for ln in blk.splitlines() if ln.strip()]
            # 找到含 queue_id 或 text_key 的表头行
            header_idx = 0
            for idx, ln in enumerate(lines):
                low = ln.lower()
                if ("queue_id" in low or "text_key" in low) and "label" in low:
                    header_idx = idx
                    break
            csv_text = "\n".join(lines[header_idx:])
            reader = csv.DictReader(io.StringIO(csv_text))
            for row in reader:
                if not row:
                    continue
                norm_row = {str(k or "").strip().lower(): str(v or "").strip() for k, v in row.items()}
                k = norm_row.get("queue_id") or norm_row.get("text_key") or ""
                lb = norm_row.get("label", "").upper()
                if k and lb in LABELS:
                    try:
                        conf = float(norm_row.get("confidence") or 0.85)
                    except ValueError:
                        conf = 0.85
                    parsed[k] = {
                        "label": lb,
                        "confidence": round(conf, 4),
                        "rationale": norm_row.get("rationale", "")[:120],
                    }
    return parsed


def do_export(queue: list[dict[str, Any]], out_dir: Path, chunk_size: int) -> int:
    export_dir = out_dir / "export_blind"
    batches_dir = export_dir / "batches"
    gemini_in = out_dir / "imports" / "gemini"
    claude_in = out_dir / "imports" / "claude"
    for d in (export_dir, batches_dir, gemini_in, claude_in):
        d.mkdir(parents=True, exist_ok=True)

    # 严格盲标字段：彻底隐藏 orig_R1 / pred_roberta / pred_qwen，防止锚定偏差
    blind_fields = ["queue_id", "text_key", "task", "Title", "text"]
    blind_rows = []
    for idx, r in enumerate(queue, 1):
        blind_rows.append(
            {
                "queue_id": f"H{idx:04d}",
                "text_key": r["text_key"],
                "task": r["task"],
                "Title": r.get("Title", ""),
                "text": r["text"],
            }
        )

    write_csv(export_dir / "hard_queue_blind_all.csv", blind_rows, blind_fields)
    (export_dir / "CHAT_ANNOTATION_PROMPT.md").write_text(CHAT_PROMPT_MD.strip() + "\n", encoding="utf-8")

    # 按 chunk_size 切分方便网页端上传
    n_batches = 0
    for start in range(0, len(blind_rows), chunk_size):
        chunk = blind_rows[start : start + chunk_size]
        n_batches += 1
        first_id = chunk[0]["queue_id"]
        last_id = chunk[-1]["queue_id"]
        write_csv(batches_dir / f"batch_{n_batches:02d}_{first_id}_{last_id}.csv", chunk, blind_fields)

    print(f"[导出完成] 共导出 {len(blind_rows):,} 条盲标难样本 -> {export_dir / 'hard_queue_blind_all.csv'}")
    print(f"[分批切分] 已按每批 {chunk_size} 条切分为 {n_batches} 个文件 -> {batches_dir}")
    print(f"[对话提示词] 请直接复制发送给 Gemini 和 Claude -> {export_dir / 'CHAT_ANNOTATION_PROMPT.md'}")
    print(f"[回填目录] 请将标注结果分别放入：\n  - Gemini: {gemini_in}\n  - Claude: {claude_in}")
    print(f"[下一步] 放好文件后运行：python scripts/prepare/step2_adversarial_annotate.py --action merge")
    return 0


def do_merge(
    queue: list[dict[str, Any]],
    out_dir: Path,
    gemini_dir: Path,
    claude_dir: Path,
    cfg: dict[str, Any],
) -> int:
    gem_map = _parse_model_outputs_from_dir(gemini_dir)
    cla_map = _parse_model_outputs_from_dir(claude_dir)
    print(f"[解析完成] Gemini 有效标注 {len(gem_map):,} 条 | Claude 有效标注 {len(cla_map):,} 条")

    if not gem_map or not cla_map:
        raise SystemExit(
            f"未检测到完整的双强标注结果！请确认已将对话导出的 CSV/TXT 放入：\n"
            f"  - Gemini 目录: {gemini_dir} (当前解析到 {len(gem_map)} 条)\n"
            f"  - Claude 目录: {claude_dir} (当前解析到 {len(cla_map)} 条)"
        )

    all_done: list[dict[str, Any]] = []
    missing_ids: list[str] = []
    for idx, r in enumerate(queue, 1):
        qid = f"H{idx:04d}"
        tk = r["text_key"]
        ra = gem_map.get(qid) or gem_map.get(tk)
        rb = cla_map.get(qid) or cla_map.get(tk)
        if not ra or not rb:
            missing_ids.append(qid)
            continue

        rec = dict(r)
        rec["queue_id"] = qid
        rec["model_a_name"] = "gemini_chat"
        rec["model_a_label"] = ra["label"]
        rec["model_a_conf"] = ra["confidence"]
        rec["model_a_rationale"] = ra["rationale"]
        rec["model_b_name"] = "claude_chat"
        rec["model_b_label"] = rb["label"]
        rec["model_b_conf"] = rb["confidence"]
        rec["model_b_rationale"] = rb["rationale"]
        rec["adversarial_agree"] = ra["label"] == rb["label"]
        rec["adversarial_label"] = ra["label"] if rec["adversarial_agree"] else ""
        all_done.append(rec)

    consensus = [r for r in all_done if r["adversarial_agree"]]
    disagree = [r for r in all_done if not r["adversarial_agree"]]

    write_jsonl(out_dir / "adversarial_raw_results.jsonl", all_done)
    write_jsonl(out_dir / "adversarial_consensus.jsonl", consensus)

    disagree_rows = [
        {
            "adj_id": f"ADJ{i:04d}",
            "queue_id": r["queue_id"],
            "text_key": r["text_key"],
            "task": r["task"],
            "new_split": r["new_split"],
            "orig_R1": r.get("orig_R1", ""),
            "pred_roberta": r.get("pred_roberta", ""),
            "pred_qwen": r.get("pred_qwen", ""),
            "gemini_label": r["model_a_label"],
            "gemini_rationale": r["model_a_rationale"],
            "claude_label": r["model_b_label"],
            "claude_rationale": r["model_b_rationale"],
            "human_final_label": "",
            "human_note": "",
            "Title": r.get("Title", ""),
            "text": r["text"],
        }
        for i, r in enumerate(disagree, 1)
    ]
    write_csv(
        out_dir / "adversarial_disagreement_for_human.csv",
        disagree_rows,
        [
            "adj_id", "queue_id", "text_key", "task", "new_split", "orig_R1",
            "pred_roberta", "pred_qwen", "gemini_label", "gemini_rationale",
            "claude_label", "claude_rationale", "human_final_label", "human_note",
            "Title", "text",
        ],
    )

    rng = random.Random(int(cfg.get("seed", 42)))
    audit_n = min(int(cfg["adversarial_queue"].get("consensus_audit_sample_size", 100)), len(consensus))
    audit_sample = rng.sample(consensus, audit_n) if audit_n > 0 else []
    audit_rows = [
        {
            "audit_id": f"AUD{i:03d}",
            "queue_id": r["queue_id"],
            "text_key": r["text_key"],
            "task": r["task"],
            "new_split": r["new_split"],
            "adversarial_label": r["adversarial_label"],
            "gemini_rationale": r["model_a_rationale"],
            "claude_rationale": r["model_b_rationale"],
            "human_verify_label": "",
            "text": r["text"],
        }
        for i, r in enumerate(audit_sample, 1)
    ]
    write_csv(
        out_dir / "consensus_audit_sample_100.csv",
        audit_rows,
        [
            "audit_id", "queue_id", "text_key", "task", "new_split", "adversarial_label",
            "gemini_rationale", "claude_rationale", "human_verify_label", "text",
        ],
    )

    y_a = [r["model_a_label"] for r in all_done]
    y_b = [r["model_b_label"] for r in all_done]
    kappa_ab = cohen_kappa(y_a, y_b)
    agree_rate = round(len(consensus) / max(len(all_done), 1), 4)

    summary = {
        "mode": "chat_export_merge_no_api",
        "queue_total": len(queue),
        "total_annotated": len(all_done),
        "missing_count": len(missing_ids),
        "missing_preview": missing_ids[:20],
        "consensus_count": len(consensus),
        "disagreement_count": len(disagree),
        "raw_agreement_rate": agree_rate,
        "cohen_kappa_model_a_vs_b": kappa_ab,
        "model_a": "gemini_chat",
        "model_b": "claude_chat",
        "consensus_audit_sample_exported": len(audit_rows),
    }
    (out_dir / "step2_adversarial_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[合并完成] 匹配双强结果 {len(all_done)}/{len(queue)} 条（缺漏 {len(missing_ids)} 条）\n"
        f"  - 双强直接共识：{len(consensus)} 条 ({agree_rate*100:.1f}%, Cohen's κ={kappa_ab}) -> adversarial_consensus.jsonl\n"
        f"  - 对抗分歧待人工终裁：{len(disagree)} 条 -> adversarial_disagreement_for_human.csv\n"
        f"  - 共识抽检表：{len(audit_rows)} 条 -> consensus_audit_sample_100.csv"
    )
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = load_config()
    ap = argparse.ArgumentParser(description="Step 2：无 API 网页对话版双强盲标对抗（导出 & 合并）")
    ap.add_argument(
        "--action",
        choices=("export", "merge"),
        default="export",
        help="export=导出盲标分批CSV与对话提示词；merge=回收合并Gemini与Claude标注结果",
    )
    ap.add_argument(
        "--queue-path",
        type=Path,
        default=NEW_ROOT / "data" / "stage1_pools" / "hard_adversarial_queue.jsonl",
    )
    ap.add_argument("--out-dir", type=Path, default=NEW_ROOT / "data" / "stage2_adversarial")
    ap.add_argument("--chunk-size", type=int, default=150, help="export 模式下每批 CSV 条数（默认 150）")
    ap.add_argument("--gemini-dir", type=Path, default=None, help="merge 模式下 Gemini 结果目录")
    ap.add_argument("--claude-dir", type=Path, default=None, help="merge 模式下 Claude 结果目录")
    args = ap.parse_args()

    if not args.queue_path.is_file():
        raise FileNotFoundError(f"未找到 Step 1 导出的难样本队列: {args.queue_path}")
    queue = read_jsonl(args.queue_path)

    if args.action == "export":
        return do_export(queue, args.out_dir, args.chunk_size)

    g_dir = args.gemini_dir or (args.out_dir / "imports" / "gemini")
    c_dir = args.claude_dir or (args.out_dir / "imports" / "claude")
    return do_merge(queue, args.out_dir, g_dir, c_dir, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
