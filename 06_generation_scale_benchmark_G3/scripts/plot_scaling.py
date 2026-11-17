"""G3 样本量-准确率关系：读取 results/*/summary.json，输出折线图与数据表。"""
import glob
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path("06_generation_scale_benchmark_G3")
OUT = ROOT / "results" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

SHORT = {
    "chinese_roberta_large": "编码器 0.33B",
    "qwen3_1.7b_bf16_r8": "Qwen3-1.7B",
    "qwen3_4b_bf16_r8": "Qwen3-4B",
}
COLOR = {"编码器 0.33B": "#2E86AB", "Qwen3-1.7B": "#E67E22", "Qwen3-4B": "#8E44AD"}
MARK = {"编码器 0.33B": "o", "Qwen3-1.7B": "s", "Qwen3-4B": "^"}

rows = []
for p in glob.glob(str(ROOT / "results" / "*" / "summary.json")):
    d = json.load(open(p, encoding="utf-8"))
    per = d.get("metrics_detail", {}).get("per_class", {})
    key = "W" if d["task"] == "task1_level1" else "G"
    rows.append(
        {
            "task": d["task"],
            "regime": d["regime"],
            "per_class": int(d["per_class"]),
            "train_samples": int(d["train_samples"]),
            "gold_samples": int(d.get("gold_samples") or 0),
            "model": SHORT[d["model_id"]],
            "acc": float(d["accuracy"]),
            "mf1": float(d["macro_f1"]),
            "kappa": float(d["cohen_kappa"]),
            "bf1": float(per.get(key, {}).get("f1", 0.0)),
            "sec": float(d["train_time_sec"]),
        }
    )
rows.sort(key=lambda r: (r["task"], r["model"], r["per_class"]))

# 数据表
csv_path = ROOT / "results" / "g3_scale_curve.csv"
with csv_path.open("w", encoding="utf-8-sig") as f:
    f.write("task,regime,per_class,train_samples,gold_samples,model,acc,mf1,kappa,bottleneck_f1,train_sec\n")
    for r in rows:
        f.write(
            f"{r['task']},{r['regime']},{r['per_class']},{r['train_samples']},{r['gold_samples']},"
            f"{r['model']},{r['acc']:.4f},{r['mf1']:.4f},{r['kappa']:.4f},{r['bf1']:.4f},{r['sec']:.1f}\n"
        )

TASKS = [("task1_level1", "Level-1（W/R/N）"), ("task2_level2", "Level-2（B/Y/C/G）")]
MODELS = ["编码器 0.33B", "Qwen3-1.7B", "Qwen3-4B"]


def series(task, model, metric):
    pts = [(r["per_class"], r[metric]) for r in rows if r["task"] == task and r["model"] == model]
    pts.sort()
    return pts


def shade(ax, task):
    span = [(r["per_class"], r["regime"]) for r in rows if r["task"] == task]
    if not span:
        return
    gold_max = max([p for p, g in span if g == "pure_gold"], default=None)
    if gold_max is not None:
        ax.axvspan(0, gold_max + 25, color="#2ECC71", alpha=0.08)
        ax.axvline(gold_max + 25, color="grey", ls=":", lw=1)
        ax.text(gold_max / 2, ax.get_ylim()[0] + 0.003, "纯金档", ha="center", fontsize=9, color="#1E8449")
        ax.text(gold_max + 40, ax.get_ylim()[0] + 0.003, "金+银标档", ha="left", fontsize=9, color="#B7950B")


# 图1/图2：Acc 曲线
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, (task, title) in zip(axes, TASKS):
    for m in MODELS:
        pts = series(task, m, "acc")
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker=MARK[m], color=COLOR[m], lw=2, ms=6, label=m)
        for x, y in pts:
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7)
    ax.set_title(f"{title}：Acc 随每类样本量变化")
    ax.set_xlabel("每类训练样本数（per_class）")
    ax.set_ylabel("Accuracy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    shade(ax, task)
fig.tight_layout()
fig.savefig(OUT / "fig1_acc_vs_samples.png", dpi=160)
plt.close(fig)

# 图2：Macro-F1
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, (task, title) in zip(axes, TASKS):
    for m in MODELS:
        pts = series(task, m, "mf1")
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker=MARK[m], color=COLOR[m], lw=2, ms=6, label=m)
    ax.set_title(f"{title}：Macro-F1 随样本量变化")
    ax.set_xlabel("每类训练样本数")
    ax.set_ylabel("Macro-F1")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    shade(ax, task)
fig.tight_layout()
fig.savefig(OUT / "fig2_mf1_vs_samples.png", dpi=160)
plt.close(fig)

# 图3：瓶颈类 F1
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, (task, title) in zip(axes, TASKS):
    key = "W-F1" if task == "task1_level1" else "G-F1"
    for m in MODELS:
        pts = series(task, m, "bf1")
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker=MARK[m], color=COLOR[m], lw=2, ms=6, label=m)
    ax.set_title(f"{title}：瓶颈类 {key} 随样本量变化")
    ax.set_xlabel("每类训练样本数")
    ax.set_ylabel(key)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    shade(ax, task)
fig.tight_layout()
fig.savefig(OUT / "fig3_bottleneck_f1_vs_samples.png", dpi=160)
plt.close(fig)

# 图4：边际增益（相对最小档）
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, (task, title) in zip(axes, TASKS):
    for m in MODELS:
        pts = series(task, m, "acc")
        if not pts:
            continue
        base = pts[0][1]
        xs = [p for p, _ in pts]
        ys = [(v - base) * 100 for _, v in pts]
        ax.plot(xs, ys, marker=MARK[m], color=COLOR[m], lw=2, ms=6, label=m)
    ax.axhline(0, color="black", lw=1)
    ax.set_title(f"{title}：相对最小档的 Acc 增益（pp）")
    ax.set_xlabel("每类训练样本数")
    ax.set_ylabel("ΔAcc（百分点）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig4_marginal_gain.png", dpi=160)
plt.close(fig)

# 图5：训练成本
fig, ax = plt.subplots(figsize=(7.2, 5))
for m in MODELS:
    pts = sorted((r["per_class"], r["sec"] / 60) for r in rows if r["task"] == "task2_level2" and r["model"] == m)
    if not pts:
        continue
    xs, ys = zip(*pts)
    ax.plot(xs, ys, marker=MARK[m], color=COLOR[m], lw=2, ms=6, label=m)
ax.set_title("Level-2：训练耗时随样本量变化")
ax.set_xlabel("每类训练样本数")
ax.set_ylabel("训练耗时（分钟）")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig5_train_time_vs_samples.png", dpi=160)
plt.close(fig)

print("saved to", OUT)
for r in rows:
    print(f"{r['task'][:4]} {r['per_class']:>5} {r['regime']:>16} {r['model']:<12} acc={r['acc']:.4f} mf1={r['mf1']:.4f} bf1={r['bf1']:.4f}")
