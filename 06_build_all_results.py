import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(".")
G1G2 = ROOT / "06_generation_scale_benchmark_G1_G2"
G3 = ROOT / "06_generation_scale_benchmark_G3"
SSL = ROOT / "06_generation_scale_benchmark_G3_SSL"
G4 = ROOT / "06_generation_scale_benchmark_G4"

FONT = "Microsoft YaHei"
HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
HEADER_FONT = Font(name=FONT, bold=True, color="FFFFFF", size=10)
BODY_FONT = Font(name=FONT, size=9)
TITLE_FONT = Font(name=FONT, bold=True, size=12, color="1F4E79")
GOLD_FILL = PatternFill("solid", fgColor="E2EFDA")
SILVER_FILL = PatternFill("solid", fgColor="FFF2CC")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

MODEL_LABELS = {
    "chinese_roberta_large": "中文 RoBERTa-large (0.33B)",
    "qwen3_1.7b_bf16_r8": "Qwen3-1.7B r8",
    "qwen3_4b_bf16_r8": "Qwen3-4B r8",
}
STAGE_ORDER = {"G1/G2": 0, "G3": 1, "G3-SSL": 2, "G4": 3}


def header_row(ws, headers, widths, row=1):
    for col, (name, width) in enumerate(zip(headers, widths), start=1):
        cell = ws.cell(row=row, column=col, value=name)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER
        ws.column_dimensions[get_column_letter(col)].width = width
    ws.row_dimensions[row].height = 32


def body(ws, rows, start_row=2, num_cols=None):
    for r_idx, row in enumerate(rows, start=start_row):
        for c_idx, value in enumerate(row, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=value)
            cell.font = BODY_FONT
            cell.border = BORDER
            cell.alignment = Alignment(vertical="center", wrap_text=False)


def acc_format(ws, col_letter, first_row, last_row):
    ws.conditional_formatting.add(
        f"{col_letter}{first_row}:{col_letter}{last_row}",
        ColorScaleRule(
            start_type="num", start_value=0.78, start_color="F8696B",
            mid_type="num", mid_value=0.90, mid_color="FFEB84",
            end_type="num", end_value=0.98, end_color="63BE7B",
        ),
    )


records = []

cfg = json.loads((G1G2 / "configs" / "g1_g2_matrix.json").read_text(encoding="utf-8"))
runs = {r["id"]: r for r in cfg["runs"]}
for path in sorted((G1G2 / "results").glob("*/summary.json")):
    d = json.loads(path.read_text(encoding="utf-8"))
    task = d["task"]
    meta = runs.get(d["exp_id"], {})
    model = Path(str(meta.get("model") or d.get("model", ""))).name
    records.append({
        "stage": "G1/G2", "exp_id": d["exp_id"], "task": task,
        "model": model, "per_class": 200 if task == "task1_level1" else 300,
        "seed": 42, "precision": meta.get("precision", d.get("precision", "")),
        "lora_r": meta.get("lora_r", d.get("lora_r", "")),
        "scope": meta.get("target_scope", d.get("target_scope", "")),
        "train_n": d.get("task_samples", {}).get("train", d.get("train_samples", "")),
        "acc": d.get("accuracy"), "mf1": d.get("macro_f1"), "kappa": d.get("cohen_kappa"),
        "bf1": round(d.get("metrics_detail", {}).get("per_class", {}).get("G" if task == "task2_level2" else "W", {}).get("f1", 0.0), 4),
        "sec": d.get("train_time_sec"), "vram": d.get("peak_train_vram_gb"),
        "src": d.get("source", "run"),
    })

for stage, root in (("G3", G3), ("G3-SSL", SSL), ("G4", G4)):
    for path in sorted((root / "results").glob("*/summary.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        task = d.get("task", "")
        model_id = d.get("model_id", "")
        records.append({
            "stage": stage, "exp_id": d.get("exp_id", path.parent.name), "task": task,
            "model": MODEL_LABELS.get(model_id, d.get("model_label", model_id)),
            "per_class": d.get("per_class", ""), "seed": d.get("seed", 42),
            "precision": d.get("precision", ""), "lora_r": d.get("lora_r", ""),
            "scope": d.get("target_scope", ""), "train_n": d.get("train_samples", ""),
            "acc": d.get("accuracy"), "mf1": d.get("macro_f1"), "kappa": d.get("cohen_kappa"),
            "bf1": round(d.get("metrics_detail", {}).get("per_class", {}).get("G" if task == "task2_level2" else "W", {}).get("f1", 0.0), 4),
            "gp": round(d.get("metrics_detail", {}).get("per_class", {}).get("G", {}).get("precision", 0.0), 4),
            "gr": round(d.get("metrics_detail", {}).get("per_class", {}).get("G", {}).get("recall", 0.0), 4),
            "sec": d.get("train_time_sec"), "vram": d.get("peak_train_vram_gb"),
            "src": d.get("source", "run"),
        })

records.sort(key=lambda r: (STAGE_ORDER.get(r["stage"], 9), r["task"], int(r["per_class"] or 0), r["model"]))

wb = Workbook()

# ---------- 1. 总览 ----------
ws = wb.active
ws.title = "总览"
headers = ["阶段", "实验ID", "任务", "模型", "每类样本", "种子", "精度", "LoRA r", "目标模块", "训练样本", "Acc", "Macro-F1", "Kappa", "瓶颈类F1", "训练秒", "峰值显存GB", "来源"]
widths = [8, 46, 14, 26, 10, 7, 9, 8, 14, 10, 9, 10, 8, 10, 9, 11, 22]
header_row(ws, headers, widths)
body(ws, [[r["stage"], r["exp_id"], r["task"], r["model"], int(r["per_class"] or 0), r["seed"], r["precision"], r["lora_r"], r["scope"], r["train_n"], r["acc"], r["mf1"], r["kappa"], r["bf1"], r["sec"], r["vram"], r["src"]] for r in records])
for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=11, max_col=14):
    for cell in row:
        cell.number_format = "0.0000"
ws.freeze_panes = "A2"
ws.auto_filter.ref = f"A1:Q{ws.max_row}"
acc_format(ws, "K", 2, ws.max_row)


def curve_sheet(name, task, tiers, bottleneck, fill_label):
    ws = wb.create_sheet(name)
    headers = ["每类样本", "数据段", "编码器 Acc", "1.7B Acc", "4B Acc", "编码器 BF1", "1.7B BF1", "4B BF1", "4B ΔAcc"]
    widths = [10, 10, 11, 11, 11, 12, 12, 12, 10]
    header_row(ws, headers, widths)
    lookup = {}
    for r in records:
        if r["stage"] == "G3" and r["task"] == task:
            key = (int(r["per_class"]), r["model"])
            lookup[key] = r
    labels = ["中文 RoBERTa-large (0.33B)", "Qwen3-1.7B r8", "Qwen3-4B r8"]
    rows = []
    for tier in tiers:
        segment = "纯金" if (task == "task1_level1" and tier <= 200) or (task == "task2_level2" and tier <= 300) else "银标"
        vals = [lookup.get((tier, labels[0]), {}), lookup.get((tier, labels[1]), {}), lookup.get((tier, labels[2]), {})]
        rows.append([tier, segment, vals[0].get("acc"), vals[1].get("acc"), vals[2].get("acc"),
                     vals[0].get("bf1"), vals[1].get("bf1"), vals[2].get("bf1"), None])
    body(ws, rows)
    ws.cell(row=2, column=9, value="—")
    for idx in range(3, ws.max_row + 1):
        ws.cell(row=idx, column=9, value=f"=IF(E{idx}=\"\",\"\",E{idx}-E{idx-1})")
        if ws.cell(row=idx, column=2).value == "纯金":
            for c in range(1, 10):
                ws.cell(row=idx, column=c).fill = GOLD_FILL
        else:
            for c in range(1, 10):
                ws.cell(row=idx, column=c).fill = SILVER_FILL
        for c in (3, 4, 5, 6, 7, 8, 9):
            ws.cell(row=idx, column=c).number_format = "0.0000"
    ws.freeze_panes = "A2"
    acc_format(ws, "C", 2, ws.max_row)
    acc_format(ws, "D", 2, ws.max_row)
    acc_format(ws, "E", 2, ws.max_row)


curve_sheet("L1_曲线", "task1_level1", [50, 100, 150, 200, 400, 600, 1000], "W", "W-F1")
curve_sheet("L2_曲线", "task2_level2", [75, 150, 225, 300, 500, 800, 1200], "G", "G-F1")

# ---------- G1G2 对照 ----------
ws = wb.create_sheet("G1G2_对照")
headers = ["实验ID", "模型", "精度", "LoRA r", "目标模块", "L1 Acc", "L2 Acc", "L1 Kappa", "L2 Kappa", "L1 训练s", "L2 训练s", "峰值GB", "可训练%"]
widths = [44, 28, 8, 8, 14, 9, 9, 9, 9, 9, 9, 9, 9]
header_row(ws, headers, widths)
by_exp = {}
for r in records:
    if r["stage"] == "G1/G2":
        by_exp.setdefault(r["exp_id"], {})[r["task"]] = r
rows = []
for exp in sorted(by_exp):
    l1 = by_exp[exp].get("task1_level1", {})
    l2 = by_exp[exp].get("task2_level2", {})
    rows.append([exp, (l1 or l2).get("model"), (l1 or l2).get("precision"), (l1 or l2).get("lora_r"),
                 (l1 or l2).get("scope"), l1.get("acc"), l2.get("acc"), l1.get("kappa"), l2.get("kappa"),
                 l1.get("sec"), l2.get("sec"), max(l1.get("vram") or 0, l2.get("vram") or 0), ""])
body(ws, rows)
for idx in range(2, ws.max_row + 1):
    for c in (6, 7, 8, 9):
        ws.cell(row=idx, column=c).number_format = "0.0000"
ws.freeze_panes = "A2"
ws.auto_filter.ref = f"A1:M{ws.max_row}"

# ---------- G3-SSL 对照 ----------
ws = wb.create_sheet("G3SSL_对照")
headers = ["模型", "每类样本", "策略", "Acc", "Macro-F1", "Kappa", "G-F1", "G-P", "G-R", "训练s"]
widths = [26, 10, 16, 9, 10, 8, 8, 8, 8, 9]
header_row(ws, headers, widths)
ssl_rows = [r for r in records if r["stage"] == "G3-SSL"]
lookup = {(r["model"], int(r["per_class"]), r["exp_id"].split("_")[1] if "_" in r["exp_id"] else ""): r for r in ssl_rows}
rows = []
for r in ssl_rows:
    strat = "mix" if "_mix_" in r["exp_id"] else ("polish" if "_polish_" in r["exp_id"] else "")
    rows.append([r["model"], int(r["per_class"]), strat, r["acc"], r["mf1"], r["kappa"],
                 round(r["bf1"], 4), r.get("gp", 0), r.get("gr", 0), r["sec"]])
base = [r for r in records if r["stage"] == "G3" and r["task"] == "task2_level2" and int(r["per_class"]) in (300, 500)]
for r in sorted(base, key=lambda x: (int(x["per_class"]), x["model"])):
    rows.append([r["model"], int(r["per_class"]), "G3 基线", r["acc"], r["mf1"], r["kappa"], round(r["bf1"], 4), r.get("gp", 0), r.get("gr", 0), r["sec"]])
body(ws, rows)
for idx in range(2, ws.max_row + 1):
    for c in (4, 5, 6, 7):
        ws.cell(row=idx, column=c).number_format = "0.0000"
ws.freeze_panes = "A2"

# ---------- G4 明细 ----------
ws = wb.create_sheet("G4_明细")
headers = ["任务", "模型", "种子", "Acc", "Macro-F1", "Kappa", "瓶颈类F1", "训练s"]
widths = [14, 26, 8, 9, 10, 8, 10, 9]
header_row(ws, headers, widths)
g4_rows = [r for r in records if r["stage"] == "G4" and "G4_1_" in r["exp_id"]]
g4_rows.sort(key=lambda r: (r["task"], r["model"], int(r["seed"])))
g4_span = {}
for i, r in enumerate(g4_rows, start=2):
    g4_span.setdefault((r["task"], r["model"]), []).append(i)
body(ws, [[r["task"], r["model"], r["seed"], r["acc"], r["mf1"], r["kappa"], r["bf1"], r["sec"]] for r in g4_rows])
for idx in range(2, ws.max_row + 1):
    for c in (4, 5, 6, 7):
        ws.cell(row=idx, column=c).number_format = "0.0000"
ws.freeze_panes = "A2"

# ---------- G4 多种子 ----------
ws = wb.create_sheet("G4_多种子")
headers = ["任务", "模型", "每类样本", "种子数", "Acc 均值", "Acc 标准差", "MF1 均值", "MF1 标准差", "瓶颈F1 均值", "瓶颈F1 标准差", "三个种子"]
widths = [14, 26, 10, 8, 10, 11, 10, 11, 11, 12, 22]
header_row(ws, headers, widths)
per_class_map = {}
for r in records:
    if r["stage"] == "G3" and r["task"] in ("task1_level1", "task2_level2"):
        per_class_map.setdefault((r["task"], r["model"]), int(r["per_class"] or 0))
rows = []
for (task, model), idxs in g4_span.items():
    first, last = idxs[0], idxs[-1]
    pc = 200 if task == "task1_level1" else 500
    seeds = "/".join(str(r["seed"]) for r in g4_rows if r["task"] == task and r["model"] == model)
    rows.append([task, model, pc, len(idxs),
                 f"=AVERAGE(G4_明细!D{first}:D{last})", f"=STDEV.P(G4_明细!D{first}:D{last})",
                 f"=AVERAGE(G4_明细!E{first}:E{last})", f"=STDEV.P(G4_明细!E{first}:E{last})",
                 f"=AVERAGE(G4_明细!G{first}:G{last})", f"=STDEV.P(G4_明细!G{first}:G{last})", seeds])
body(ws, rows)
for idx in range(2, ws.max_row + 1):
    for c in (5, 6, 7, 8, 9, 10):
        ws.cell(row=idx, column=c).number_format = "0.0000"
ws.freeze_panes = "A2"

# ---------- G4-2 推理 ----------
ws = wb.create_sheet("G4_2_推理")
headers = ["任务", "模式", "模型", "每类样本", "Acc", "Macro-F1", "Kappa", "G-F1", "训练s", "相对 3 种子均值"]
widths = [14, 16, 20, 10, 9, 10, 8, 8, 9, 16]
header_row(ws, headers, widths)
g4_2 = [r for r in records if "G4_2_" in r["exp_id"]]
g4_2.sort(key=lambda r: r["exp_id"])
std = [
    r for r in records
    if "G4_1_" in r["exp_id"] and r["task"] == "task2_level2"
    and r["model"].startswith("Qwen3-4B") and int(r["per_class"] or 0) == 500 and int(r["seed"] or 0) == 42
]
mode_rows = []
for r in std:
    mode_rows.append([r["task"], "standard (seed42)", r["model"], int(r["per_class"]), r["acc"], r["mf1"], r["kappa"], round(r["bf1"], 4), r["sec"], None])
for r in g4_2:
    mode = "standard" if "standard" in r["exp_id"] else ("cue_prompt" if "cue_prompt" in r["exp_id"] else "think_cot")
    mode_rows.append([r["task"], mode, r["model"], int(r["per_class"]), r["acc"], r["mf1"], r["kappa"], round(r["bf1"], 4), r["sec"], None])
body(ws, mode_rows)
base_mean = 0.8667
for idx in range(2, ws.max_row + 1):
    ws.cell(row=idx, column=10, value=f"=E{idx}-{base_mean}").number_format = "+0.0000;-0.0000"
    for c in (5, 6, 7, 8):
        ws.cell(row=idx, column=c).number_format = "0.0000"
ws.freeze_panes = "A2"

# ---------- 错题分析 ----------
md = (G4 / "results" / "g4_error_analysis_report.md").read_text(encoding="utf-8")
ws = wb.create_sheet("错题分析")
headers = ["任务", "实验配置", "总错题数", "准确率", "前 6 大混淆对 (Gold→Pred: 数量)"]
widths = [8, 44, 11, 9, 70]
header_row(ws, headers, widths)
rows = []
for line in md.splitlines():
    if not line.startswith("| ") or line.startswith("|---") or "实验配置" in line:
        continue
    cells = [c.strip().replace("`", "") for c in line.strip().strip("|").split("|")]
    if len(cells) >= 5:
        total = cells[2].replace("/400", "").replace("/300", "")
        rate = cells[3]
        rows.append([cells[0], cells[1], total, float(rate), cells[4]])
body(ws, rows)
for idx in range(2, ws.max_row + 1):
    ws.cell(row=idx, column=3).number_format = "0"
    ws.cell(row=idx, column=4).number_format = "0.0000"
ws.freeze_panes = "A2"

# ---------- 说明 ----------
ws = wb.create_sheet("说明")
ws.column_dimensions["A"].width = 110
notes = [
    "06 期全阶段结果汇总（G1/G2 → G3 → G3-SSL → G4）",
    "",
    "数据来源：各阶段 results/*/summary.json（共 %d 条记录，其中 G1/G2 16、G3 42、G3-SSL 12、G4 17）" % len(records),
    "口径：单 token 标签、右填充评估、3 epoch、有效 batch 4（编码器 8）；G4-1 补 seed 13/2025，seed 42 复用 G3。",
    "",
    "关键结论：",
    "1. L1 最优 = Qwen3-4B r8 / 200 每类纯金，3 种子 0.9611 ± 0.0042；银标 400/600/1000 均未超过 200/类。",
    "2. L2 为 0.86–0.89 平台：0.33B–8B、400–4800 条均无突破；G↔C 混淆是主因（G-F1 0.78–0.84）。",
    "3. L2 最稳方案 = 中文 RoBERTa-large / 500 每类，3 种子 0.8717 ± 0.0042；4B 为 0.8667 ± 0.0116。",
    "4. G3 的 4B/500（0.8825）是 seed42 高点；G3-SSL 编码器 0.8875 为单种子，未做多种子验证。",
    "5. G4-2：cue_prompt 相对 3 种子均值 −0.42pp（噪声内），think_cot −1.67pp（G-F1 −2.84pp），明确退化。",
    "",
    "注意：金标准 train 与 validation 有文本重叠（L1 19/600、L2 17/1200），01–06 同口径使用。",
    "表中 Acc/Kappa 等为原始观测值；ΔAcc、G4 均值/标准差由 Excel 公式计算（曲线表 I 列、G4_多种子 F–K 列）。",
    "标准差为总体标准差 STDEV.P（n=3），与 g4_report.md 的数值一致；若论文要求样本标准差，将公式改为 STDEV.S。",
]
for i, text in enumerate(notes, start=1):
    cell = ws.cell(row=i, column=1, value=text)
    cell.font = TITLE_FONT if i == 1 else BODY_FONT
    cell.alignment = Alignment(wrap_text=True, vertical="top")

for ws in wb.worksheets:
    while ws.max_row > 1 and all(c.value is None for c in ws[ws.max_row]):
        ws.delete_rows(ws.max_row)

wb.save("06_ALL_RESULTS.xlsx")
print("saved", Path("06_ALL_RESULTS.xlsx").stat().st_size // 1024, "KB", "records", len(records))
