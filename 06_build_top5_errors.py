import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOTS = {
    "G1/G2": Path("06_generation_scale_benchmark_G1_G2/results"),
    "G3": Path("06_generation_scale_benchmark_G3/results"),
    "G3-SSL": Path("06_generation_scale_benchmark_G3_SSL/results"),
    "G4": Path("06_generation_scale_benchmark_G4/results"),
}
TASK_NAME = {"task1_level1": "Level-1", "task2_level2": "Level-2"}
MODEL_LABELS = {
    "chinese_roberta_large": "中文 RoBERTa-large",
    "qwen3_1.7b_bf16_r8": "Qwen3-1.7B r8",
    "qwen3_4b_bf16_r8": "Qwen3-4B r8",
}

FONT = "Microsoft YaHei"
HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
HEADER_FONT = Font(name=FONT, bold=True, color="FFFFFF", size=10)
BODY_FONT = Font(name=FONT, size=9)
TITLE_FONT = Font(name=FONT, bold=True, size=12, color="1F4E79")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
ALT_FILL = PatternFill("solid", fgColor="F2F2F2")


def clean_text(text):
    s = str(text or "")
    if "\\u" in s:
        s = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), s)
    return s.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "")


def norm(text):
    return re.sub(r"\s+", "", clean_text(text))


def header(ws, headers, widths, row=1):
    for col, (name, width) in enumerate(zip(headers, widths), start=1):
        cell = ws.cell(row=row, column=col, value=name)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER
        ws.column_dimensions[get_column_letter(col)].width = width
    ws.row_dimensions[row].height = 34


def body(ws, rows, wrap_cols=(), start_row=2):
    for r_idx, row in enumerate(rows, start=start_row):
        for c_idx, value in enumerate(row, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=value)
            cell.font = BODY_FONT
            cell.border = BORDER
            cell.alignment = Alignment(
                vertical="top",
                wrap_text=(c_idx in wrap_cols),
                horizontal="left" if c_idx in wrap_cols else "center",
            )
            if r_idx % 2 == 0:
                cell.fill = ALT_FILL


experiments = []
for stage, root in ROOTS.items():
    for summary_path in sorted(root.glob("*/summary.json")):
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        if str(data.get("source", "")).startswith("reuse:"):
            continue
        task = data.get("task")
        if task not in TASK_NAME:
            continue
        pred_path = summary_path.parent / "predictions.csv"
        if not pred_path.is_file():
            continue
        experiments.append(
            {
                "stage": stage,
                "exp_id": data["exp_id"],
                "task": task,
                "acc": data["accuracy"],
                "per_class": int(data.get("per_class") or (200 if task == "task1_level1" else 300)),
                "seed": int(data.get("seed") or 42),
                "model": MODEL_LABELS.get(data.get("model_id", ""), data.get("model_label", data.get("exp_id"))),
                "pred": pred_path,
            }
        )

selected = []
for task in ("task1_level1", "task2_level2"):
    pool = [e for e in experiments if e["task"] == task]
    pool.sort(key=lambda e: (-e["acc"], e["per_class"], e["model"], e["seed"]))
    selected.extend(pool[:5])

errors_by_exp = {}
for exp in selected:
    rows = []
    with exp["pred"].open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row.get("correct", 0)) == 0:
                rows.append({"gold": row["gold"], "pred": row["pred"], "text": clean_text(row["text"])})
    errors_by_exp[exp["exp_id"]] = rows

by_text = {}
for exp in selected:
    for err in errors_by_exp[exp["exp_id"]]:
        key = norm(err["text"])
        rec = by_text.setdefault(key, {"text": err["text"], "exps": [], "types": [], "count": 0, "tasks": set()})
        rec["count"] += 1
        rec["exps"].append(exp["exp_id"])
        rec["types"].append(f"{err['gold']}→{err['pred']}")
        rec["tasks"].add(TASK_NAME[exp["task"]])

ordered = sorted(by_text.items(), key=lambda kv: (-kv[1]["count"], kv[0]))
text_id = {key: f"E{i:03d}" for i, (key, _) in enumerate(ordered, start=1)}

wb = Workbook()
ws = wb.active
ws.title = "按错误文本"
ws["A1"] = "06 期 L1/L2 各前 5 组实验的错误文本汇总（按文本归类）"
ws["A1"].font = TITLE_FONT
ws.merge_cells("A1:H1")
ws["A2"] = "说明：同一文本在多个实验中出错时合并为一行；出错次数 = 在所选 10 个实验中判错的次数。"
ws["A2"].font = BODY_FONT
ws.merge_cells("A2:H2")
header(ws, ["文本编号", "文本", "总出错次数", "涉及任务", "出错实验数", "出错实验", "错误类型（gold→pred）", "错误类型分布"], [10, 78, 11, 14, 11, 46, 24, 26], row=3)
rows = []
for key, rec in ordered:
    counts = defaultdict(int)
    for t in rec["types"]:
        counts[t] += 1
    dist = "; ".join(f"{t}×{n}" if n > 1 else t for t, n in sorted(counts.items(), key=lambda x: -x[1]))
    rows.append([
        text_id[key], rec["text"], rec["count"], "/".join(sorted(rec["tasks"])),
        len(set(rec["exps"])), "; ".join(rec["exps"]), "; ".join(sorted(set(rec["types"]))), dist,
    ])
body(ws, rows, wrap_cols=(2, 6, 7, 8), start_row=4)
ws.freeze_panes = "B4"
ws.auto_filter.ref = f"A3:H{ws.max_row}"

ws2 = wb.create_sheet("按实验")
ws2["A1"] = "按实验方法归类：每个实验的错误条目、文本编号与错误类型"
ws2["A1"].font = TITLE_FONT
ws2.merge_cells("A1:I1")
header(ws2, ["实验编号", "实验", "任务", "Acc", "错题总数", "错误序号", "文本编号", "错误类型", "错误文本"], [10, 44, 10, 8, 9, 8, 10, 12, 78], row=3)
rows = []
for i, exp in enumerate(selected, start=1):
    errs = errors_by_exp[exp["exp_id"]]
    for j, err in enumerate(errs, start=1):
        rows.append([
            f"X{i:02d}", f"{exp['exp_id']}", TASK_NAME[exp["task"]], exp["acc"], len(errs),
            j, text_id[norm(err["text"])], f"{err['gold']}→{err['pred']}", err["text"],
        ])
body(ws2, rows, wrap_cols=(9,), start_row=4)
for r in range(4, ws2.max_row + 1):
    ws2.cell(row=r, column=4).number_format = "0.0000"
ws2.freeze_panes = "B4"
ws2.auto_filter.ref = f"A3:I{ws2.max_row}"

ws3 = wb.create_sheet("所选实验与汇总")
header(ws3, ["实验编号", "阶段", "实验", "任务", "每类样本", "种子", "Acc", "错题数", "错误类型分布"], [10, 8, 42, 10, 9, 7, 8, 9, 34])
rows = []
for i, exp in enumerate(selected, start=1):
    counts = defaultdict(int)
    for err in errors_by_exp[exp["exp_id"]]:
        counts[f"{err['gold']}→{err['pred']}"] += 1
    dist = "; ".join(f"{t}×{n}" if n > 1 else t for t, n in sorted(counts.items(), key=lambda x: -x[1]))
    rows.append([f"X{i:02d}", exp["stage"], exp["exp_id"], TASK_NAME[exp["task"]], exp["per_class"], exp["seed"], exp["acc"], len(errors_by_exp[exp["exp_id"]]), dist])
body(ws3, rows, wrap_cols=(3, 9))
for r in range(2, ws3.max_row + 1):
    ws3.cell(row=r, column=7).number_format = "0.0000"
ws3.freeze_panes = "A2"

ws3.append([])
total_row = ws3.max_row + 1
ws3.cell(row=total_row, column=1, value="合计").font = HEADER_FONT
ws3.cell(row=total_row, column=1).fill = HEADER_FILL
ws3.cell(row=total_row, column=8, value=f"=SUM(H2:H{total_row-1})").font = BODY_FONT
ws3.cell(row=total_row, column=9, value=f"唯一错误文本数：{len(ordered)}").font = BODY_FONT

wb.save("06_TOP5_ERRORS.xlsx")
print("saved", Path("06_TOP5_ERRORS.xlsx").stat().st_size // 1024, "KB")
print("experiments:")
for i, e in enumerate(selected, start=1):
    print(f"  X{i:02d} {e['stage']:6s} {e['exp_id']:52s} {e['task']} acc={e['acc']:.4f} errors={len(errors_by_exp[e['exp_id']])}")
print("unique texts", len(ordered), "total error rows", sum(len(v) for v in errors_by_exp.values()))
