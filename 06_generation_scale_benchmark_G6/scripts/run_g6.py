# -*- coding: utf-8 -*-
"""G6 编排入口：
- G6-1 (单模长上下文验证): 验证 max_length=1024 无截断对 G5 最优 6 个生成式模型配置 (L1x3 + L2x3) 的影响
- G6-2 (Level-2 长短文本分流路由): 短文本 (<=450字) 交由 RoBERTa-large (512)，超长文本 (>450字) 交由 Qwen3-4B (768/1024)

用法（仓库根目录）：
  python 06_generation_scale_benchmark_G6/scripts/run_g6.py --mode plan
  python 06_generation_scale_benchmark_G6/scripts/run_g6.py --mode route          # 零训练耗时：立即评估 G5 已有 + G6 1024 分流路由
  python 06_generation_scale_benchmark_G6/scripts/run_g6.py --mode all            # 跑完 G6-1 (1024) + 自动执行 G6-2 分流路由与截断对比
  python 06_generation_scale_benchmark_G6/scripts/run_g6.py --mode all --task task2_level2
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, TrainerCallback

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import g6_common as G  # noqa: E402
sys.path.insert(0, str(G.G1G2_SCRIPTS))
import gpu_guard  # noqa: E402


def code_version() -> str:
    return G.code_fingerprint(
        [
            Path(__file__).resolve(),
            SCRIPTS_DIR / "g6_common.py",
            SCRIPTS_DIR / "g6_common_core.py",
            G.G1G2_SCRIPTS / "benchmark_common.py",
        ]
    )


class BestMacroF1Callback(TrainerCallback):
    """每 eval_every_steps 步评估验证集 Macro-F1，保留最优可训练权重。"""

    def __init__(self, eval_fn, eval_every_steps: int):
        self.eval_fn = eval_fn
        self.eval_every_steps = max(1, int(eval_every_steps))
        self.best_mf1 = -1.0
        self.best_acc = -1.0
        self.best_step = 0
        self.best_state: dict[str, torch.Tensor] | None = None

    def _snapshot_trainable(self, model) -> dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().clone()
            for k, v in model.named_parameters()
            if v.requires_grad
        }

    def restore_best(self, model) -> None:
        if self.best_state is None:
            return
        param_map = dict(model.named_parameters())
        for k, cpu_t in self.best_state.items():
            if k in param_map:
                param_map[k].data.copy_(cpu_t.to(param_map[k].device))

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is None or state.global_step <= 0:
            return
        if state.global_step % self.eval_every_steps == 0 or state.global_step >= state.max_steps:
            report = self.eval_fn(model)
            mf1 = float(report["macro_f1"])
            acc = float(report["accuracy"])
            if mf1 > self.best_mf1 or (abs(mf1 - self.best_mf1) < 1e-6 and acc > self.best_acc):
                self.best_mf1 = mf1
                self.best_acc = acc
                self.best_step = int(state.global_step)
                self.best_state = self._snapshot_trainable(model)
                print(
                    f"  [CKPT-BEST] step={state.global_step}/{state.max_steps} "
                    f"Acc={acc:.4f} MF1={mf1:.4f}"
                )


def build_jobs(cfg: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    models_by_id = {m["id"]: m for m in cfg["models"]}
    seed = int(cfg["seed"])
    jobs: list[dict[str, Any]] = []
    for task in ("task1_level1", "task2_level2"):
        if args.task and task not in args.task:
            continue
        for item in cfg["g6_runs"][task]:
            mid = item["model_id"]
            if args.only and not any(k in mid for k in args.only):
                continue
            dtag = item.get("data_tag", "primary")
            dspec = cfg["datasets"][task][dtag]
            jobs.append(
                {
                    "substage": "G6-1",
                    "task": task,
                    "model": models_by_id[mid],
                    "data_source": dspec["data_source"],
                    "per_class": int(dspec["per_class"]),
                    "silver_weight": float(dspec.get("silver_weight", 1.0)),
                    "data_tag": dtag,
                    "prompt_mode": item["prompt_mode"],
                    "loss_mode": item["loss_mode"],
                    "hp_id": item["hp_id"],
                    "seed": seed,
                    "g5_baseline_acc": item.get("g5_baseline_acc"),
                }
            )
    return jobs


def run_worker(args: argparse.Namespace) -> int:
    cfg = G.read_json(args.config)
    task = args.worker_task
    labels = G.preprocess.TASK_LABELS[task]
    model_spec = next(m for m in cfg["models"] if m["id"] == args.model_id)
    hp_spec = cfg["hyperparam_profiles"][args.hp_id]
    loss_spec = cfg["loss_modes"][args.loss_mode]
    per_class = int(args.per_class)
    data_source = args.data_source
    silver_weight = float(args.silver_weight)
    data_tag = args.data_tag
    prompt_mode = args.prompt_mode
    loss_mode = args.loss_mode
    hp_id = args.hp_id
    seed = int(args.seed)
    max_len = int(model_spec["max_length"])

    exp_id = f"G6_{model_spec['id']}_{prompt_mode}_{loss_mode}_len{max_len}_s{seed}"
    results_root = (G.G6_SMOKE_ROOT / "results") if args.smoke else G.G6_RESULTS_ROOT
    model_root = (G.G6_SMOKE_ROOT / "models") if args.smoke else G.G6_MODEL_ROOT
    paths = G.run_paths(exp_id, task, results_root, model_root)

    if args.smoke:
        train_records = [
            {**r, "source": "gold"}
            for r in gpu_guard.limit_smoke_samples(G.preprocess.load_split(task, "train"))
        ]
        val_records = gpu_guard.limit_smoke_samples(G.preprocess.load_split(task, "validation"))
        data_sha = "smoke"
    else:
        train_records, data_sha, _ = G.resolve_train_dataset(task, data_source, per_class)
        val_records = G.preprocess.load_split(task, "validation")

    fingerprint = G.experiment_fingerprint(
        {
            "exp_id": exp_id,
            "task": task,
            "model_id": model_spec["id"],
            "max_length": max_len,
            "data_source": data_source,
            "per_class": per_class,
            "prompt_mode": prompt_mode,
            "loss_mode": loss_mode,
            "hp_id": hp_id,
            "seed": seed,
            "hp_spec": hp_spec,
            "loss_spec": loss_spec,
            "data_sha": data_sha,
            "code": code_version(),
        }
    )

    if paths["summary"].is_file() and not args.no_skip_existing:
        stored = G.read_json(paths["summary"])
        if stored.get("fingerprint") == fingerprint:
            print(f"[SKIP] {paths['summary']}")
            return 0

    gpu_guard.assert_cloud_gpu_allowed(f"G6 {exp_id}")
    G.set_global_seed(seed)
    resolved_model = G.resolve_local_model_path(model_spec["model"])

    lr = float(hp_spec["lr_peft"])
    bs = int(hp_spec["batch_size_peft"])
    ga = int(hp_spec["grad_accum_peft"])
    epochs = int(hp_spec["epochs"])

    sys_prompt = G.get_g5_system_prompt(task, prompt_mode)
    tok = AutoTokenizer.from_pretrained(resolved_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    cand_token_ids = []
    for lb in labels:
        ids = tok(lb, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise ValueError(f"标签 {lb!r} 非单 token: {ids}")
        cand_token_ids.append(ids[0])

    train_trunc_count = 0
    encoded_train = []
    for r in train_records:
        r2 = {**r, "user_raw": G.format_g5_user_input(task, r, prompt_mode, is_encoder=False)}
        ex, was_trunc = G.encode_record(r2, tok, sys_prompt, max_len, False)
        if was_trunc:
            train_trunc_count += 1
        ex["sample_weight"] = 1.0 if r.get("source") == "gold" else silver_weight
        encoded_train.append(ex)

    val_prepped = [
        {**r, "user_raw": G.format_g5_user_input(task, r, prompt_mode, is_encoder=False)}
        for r in val_records
    ]

    print(
        f"[START] {exp_id} | {task} | max_len={max_len} (train_trunc={train_trunc_count}/{len(encoded_train)}) "
        f"| prompt={prompt_mode} | loss={loss_mode} | bs={bs}x{ga} | seed={seed}"
    )

    class CausalDS(Dataset):
        def __init__(self, examples):
            self.examples = examples

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, idx):
            return self.examples[idx]

    model, _, _ = G.build_peft_model(
        model_name=resolved_model,
        precision=model_spec["precision"],
        lora_r=int(hp_spec["lora_r"]),
        lora_alpha=int(hp_spec["lora_alpha"]),
        lora_dropout=float(hp_spec["lora_dropout"]),
        target_scope=hp_spec["target_scope"],
        gradient_checkpointing=model_spec["gradient_checkpointing"],
    )

    total_steps = max(1, math.ceil(len(encoded_train) / (bs * ga)) * epochs)
    eval_every = max(1, int(total_steps * float(hp_spec["eval_steps_fraction"]) / epochs))
    if args.smoke:
        eval_every = 1

    warmup = G.compute_warmup_steps(len(encoded_train), bs, ga, epochs, hp_spec["warmup_ratio"])
    targs = G.make_training_args(
        output_dir=paths["checkpoints"],
        epochs=epochs,
        batch_size=bs,
        grad_accum=ga,
        lr=lr,
        precision=model_spec["precision"],
        warmup_steps=warmup,
        seed=seed,
        max_steps=1 if args.smoke else -1,
    )
    targs.weight_decay = float(hp_spec["weight_decay"])

    def eval_causal_fn(cur_model):
        rep, _, _ = G.evaluate_label_scores(
            model=cur_model,
            tokenizer=tok,
            records=val_prepped,
            system_prompt=sys_prompt,
            labels=labels,
            max_length=max_len,
            eval_batch_size=model_spec["eval_batch_size"],
            enable_thinking=False,
        )
        cur_model.train()
        return rep

    cb = BestMacroF1Callback(eval_causal_fn, eval_every)
    trainer = G.CandidateSubspaceTrainer(
        model=model,
        args=targs,
        train_dataset=CausalDS(encoded_train),
        data_collator=G.make_weighted_collate_fn(tok.pad_token_id),
        task_name=task,
        candidate_token_ids=cand_token_ids,
        loss_spec=loss_spec,
        callbacks=[cb],
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    tr_out = trainer.train()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    peak_train = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0

    eval_model = trainer.accelerator.unwrap_model(model)
    cb.restore_best(eval_model)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report, pred_rows, eval_eff = G.evaluate_label_scores(
        model=eval_model,
        tokenizer=tok,
        records=val_prepped,
        system_prompt=sys_prompt,
        labels=labels,
        max_length=max_len,
        eval_batch_size=model_spec["eval_batch_size"],
        enable_thinking=False,
    )
    eval_eff["best_ckpt_step"] = cb.best_step

    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    with paths["predictions"].open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pred_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pred_rows)

    train_loss = getattr(tr_out, "training_loss", 0.0) or 0.0
    summary = {
        "exp_id": exp_id,
        "stage": "G6-1",
        "task": task,
        "model_id": model_spec["id"],
        "model_label": model_spec.get("label", model_spec["id"]),
        "max_length": max_len,
        "train_truncated_count": train_trunc_count,
        "prompt_mode": prompt_mode,
        "loss_mode": loss_mode,
        "hp_id": hp_id,
        "data_tag": data_tag,
        "data_source": data_source,
        "per_class": per_class,
        "seed": seed,
        "lr": lr,
        "effective_batch_size": bs * ga,
        "lora_r": hp_spec["lora_r"],
        "train_time_sec": round(train_sec, 2),
        "peak_train_vram_gb": round(peak_train, 3),
        **eval_eff,
        "accuracy": round(report["accuracy"], 4),
        "macro_f1": round(report["macro_f1"], 4),
        "cohen_kappa": round(report["cohen_kappa"], 4),
        "train_loss": round(float(train_loss), 4),
        "labels": labels,
        "metrics_detail": report,
        "data_sha": data_sha,
        "fingerprint": fingerprint,
        "finished_at": G.now_stamp(),
    }
    G.write_json(paths["summary"], summary)
    b_cls = "G" if task == "task2_level2" else "W"
    b_f1 = report["per_class"].get(b_cls, {}).get("f1", 0.0)
    print(
        f"[DONE] {exp_id} Acc={summary['accuracy']:.4f} MF1={summary['macro_f1']:.4f} "
        f"{b_cls}-F1={b_f1:.4f} val_trunc={eval_eff.get('eval_truncated_count', 0)} best_step={cb.best_step}"
    )
    return 0


def summarize_g6(results_root: Path) -> None:
    rows = []
    for path in sorted(results_root.glob("*/summary.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        task = d["task"]
        b_cls = "G" if task == "task2_level2" else "W"
        pc = d.get("metrics_detail", {}).get("per_class", {})
        rows.append(
            {
                "exp_id": d["exp_id"],
                "stage": d.get("stage", "G6-1"),
                "task": task,
                "model_id": d["model_id"],
                "prompt_mode": d["prompt_mode"],
                "loss_mode": d["loss_mode"],
                "max_length": int(d.get("max_length", 1024)),
                "train_truncated": int(d.get("train_truncated_count", 0)),
                "eval_truncated": int(d.get("eval_truncated_count", 0)),
                "accuracy": float(d["accuracy"]),
                "macro_f1": float(d["macro_f1"]),
                "cohen_kappa": float(d["cohen_kappa"]),
                "bottleneck_f1": round(float(pc.get(b_cls, {}).get("f1", 0.0)), 4),
                "peak_vram_gb": float(d.get("peak_train_vram_gb", 0.0)),
                "train_time_sec": float(d.get("train_time_sec", 0.0)),
                "best_ckpt_step": d.get("best_ckpt_step", 0),
            }
        )
    if not rows:
        print("暂无 G6 结果")
        return

    results_root.mkdir(parents=True, exist_ok=True)
    csv_path = results_root / "g6_runs_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# 06 G6 长上下文无截断 (max_length=1024) 与长短文本分流路由总报告",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 实验单元总数：**{len(rows)}**",
        "",
        "| 子阶段 | 任务 | 模型 / 路由策略 | 提示词 | 损失/融合 | Len | 训练截断 | 验证截断 | Acc | MF1 | Kappa | 瓶颈类F1 | 显存(GB) | 耗时(s) |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['stage']} | {r['task']} | {r['model_id']} | `{r['prompt_mode']}` | `{r['loss_mode']}` | "
            f"{r['max_length']} | {r['train_truncated']} | {r['eval_truncated']} | "
            f"{r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['cohen_kappa']:.4f} | "
            f"{r['bottleneck_f1']:.4f} | {r['peak_vram_gb']:.2f} | {r['train_time_sec']:.1f} |"
        )
    md_path = results_root / "g6_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[汇总] {len(rows)} 条 -> {csv_path}\n[汇总] {md_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="G6 max_length=1024 验证与长短文本分流路由")
    parser.add_argument(
        "--mode",
        choices=["plan", "run", "all", "route", "summarize", "worker"],
        default="plan",
    )
    parser.add_argument("--config", default=str(G.G6_CONFIG))
    parser.add_argument("--task", nargs="*", default=None)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-skip-existing", action="store_true")
    # worker args
    parser.add_argument("--worker-task", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--data-source", default="g3")
    parser.add_argument("--per-class", type=int, default=200)
    parser.add_argument("--silver-weight", type=float, default=1.0)
    parser.add_argument("--data-tag", default="primary")
    parser.add_argument("--prompt-mode", default="p2_boundary_sys")
    parser.add_argument("--loss-mode", default="cand_ls")
    parser.add_argument("--hp-id", default="hp_g6_1024_eff4")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "worker":
        return run_worker(args)

    cfg = G.read_json(args.config)
    jobs = build_jobs(cfg, args)

    if args.mode == "plan":
        print(f"G6-1 计划 {len(jobs)} 个训练单元（max_length=1024 长上下文无截断验证）")
        print("G6-2 计划 自动执行 Level-2 长短文本分流路由 (RoBERTa-large <=450字 + Qwen3-4B >450字)")
        print("-" * 112)
        for j in jobs:
            g5_ref = f"G5(768)={j['g5_baseline_acc']:.4f}" if j["g5_baseline_acc"] else "G5=新增对照"
            print(
                f"  {j['task']:13s} | {j['model']['id']:11s} | prompt={j['prompt_mode']:16s} "
                f"| loss={j['loss_mode']:18s} | {g5_ref}"
            )
        print("-" * 112)
        return 0

    exit_code = 0
    if args.mode in {"run", "all"}:
        failures = []
        for j in jobs:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--mode", "worker",
                "--config", args.config,
                "--worker-task", j["task"],
                "--model-id", j["model"]["id"],
                "--data-source", j["data_source"],
                "--per-class", str(j["per_class"]),
                "--silver-weight", str(j["silver_weight"]),
                "--data-tag", j["data_tag"],
                "--prompt-mode", j["prompt_mode"],
                "--loss-mode", j["loss_mode"],
                "--hp-id", j["hp_id"],
                "--seed", str(j["seed"]),
            ]
            if args.smoke:
                cmd.append("--smoke")
            if args.no_skip_existing:
                cmd.append("--no-skip-existing")
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                failures.append(f"{j['task']}|{j['model']['id']}|{j['prompt_mode']}|{j['loss_mode']}")
        if failures:
            exit_code = 1
            print(f"[FAIL] {len(failures)} 个单元失败: {failures}")

    if args.mode in {"route", "all"} and not args.smoke:
        route_script = SCRIPTS_DIR / "evaluate" / "evaluate_g6_hybrid_routing.py"
        trunc_script = SCRIPTS_DIR / "evaluate" / "analyze_g6_truncation.py"
        subprocess.run([sys.executable, str(route_script)], check=False)
        subprocess.run([sys.executable, str(trunc_script)], check=False)

    if args.mode in {"route", "summarize", "all"}:
        res_root = (G.G6_SMOKE_ROOT / "results") if args.smoke else G.G6_RESULTS_ROOT
        summarize_g6(res_root)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
