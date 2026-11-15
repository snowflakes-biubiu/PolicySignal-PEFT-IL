# -*- coding: utf-8 -*-
"""G4 唯一编排入口：G4-1（三随机种子稳定性检验）+ G4-2（Level-2 政令要素与受限思维链推理增强）。

关键参数修改方式（等 G3-SSL 跑完后二选一即可）：
  方式 A：直接修改 `configs/g4_matrix.json` 顶部的 `best_from_g3.task2_level2`：
          - "data_source": "g3_ssl"（或 "g3"）
          - "per_class": 500 / 800 / 1200
          - "polish": true / false
  方式 B：命令行直接传参覆盖（无需改配置文件）：
          python 06_generation_scale_benchmark_G4/scripts/run_g4.py --mode all \
            --l2-source g3_ssl --l2-per-class 800 --l2-polish

用法（仓库根目录）：
  python 06_generation_scale_benchmark_G4/scripts/run_g4.py --mode plan
  python 06_generation_scale_benchmark_G4/scripts/run_g4.py --mode all --stage g4_1
  python 06_generation_scale_benchmark_G4/scripts/run_g4.py --mode all --stage g4_2
  nohup python 06_generation_scale_benchmark_G4/scripts/run_g4.py --mode all > 06_generation_scale_benchmark_G4/logs/run_g4.log 2>&1 &
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import g4_common as G  # noqa: E402
import gpu_guard  # noqa: E402


def code_version() -> str:
    return G.code_fingerprint(
        [
            Path(__file__).resolve(),
            SCRIPTS_DIR / "g4_common.py",
            G.G1G2_SCRIPTS / "benchmark_common.py",
        ]
    )


def apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    l2_cfg = cfg["best_from_g3"]["task2_level2"]
    if args.l2_source:
        l2_cfg["data_source"] = args.l2_source
    if args.l2_per_class:
        l2_cfg["per_class"] = int(args.l2_per_class)
    if args.l2_polish is not None:
        l2_cfg["polish"] = bool(args.l2_polish)
    return cfg


def try_load_seed42_reuse(
    task: str,
    model_id: str,
    data_source: str,
    per_class: int,
    polish: bool,
) -> dict[str, Any] | None:
    """当 seed=42 时，自动探测 G3 或 G3-SSL 已跑完的同配置结果并直接复用。"""
    if data_source == "g3":
        cand = G.G3_RESULTS_ROOT / f"G3_{model_id}_n{per_class}__{task}" / "summary.json"
        if cand.is_file():
            return G.read_json(cand)
    elif data_source == "g3_ssl":
        tag = "polish" if polish else "mix"
        cand = G.G3_SSL_RESULTS_ROOT / f"G3SSL_{tag}_{model_id}_n{per_class}__{task}" / "summary.json"
        if cand.is_file():
            return G.read_json(cand)
    return None


def build_jobs(cfg: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    models_by_id = {m["id"]: m for m in cfg["models"]}
    jobs: list[dict[str, Any]] = []

    if args.stage in {"all", "g4_1"}:
        for task, best_spec in cfg["best_from_g3"].items():
            if args.task and task not in args.task:
                continue
            src = best_spec["data_source"]
            per_cls = int(best_spec["per_class"])
            polish = bool(best_spec.get("polish", False))
            silver_w = float(best_spec.get("silver_weight", 1.0))
            for mid in best_spec["compare_models"]:
                if args.only and not any(k in mid for k in args.only):
                    continue
                mspec = models_by_id[mid]
                for seed in cfg["seeds"]:
                    jobs.append(
                        {
                            "substage": "G4-1",
                            "task": task,
                            "model": mspec,
                            "data_source": src,
                            "per_class": per_cls,
                            "silver_weight": silver_w,
                            "polish": polish,
                            "seed": int(seed),
                            "reasoning_mode": "standard",
                        }
                    )

    if args.stage in {"all", "g4_2"}:
        r_cfg = cfg["g4_2_reasoning"]
        task = r_cfg["task"]
        if not args.task or task in args.task:
            best_l2 = cfg["best_from_g3"][task]
            mspec = models_by_id[r_cfg["model_id"]]
            if not args.only or any(k in mspec["id"] for k in args.only):
                for mode_spec in r_cfg["modes"]:
                    jobs.append(
                        {
                            "substage": "G4-2",
                            "task": task,
                            "model": mspec,
                            "data_source": best_l2["data_source"],
                            "per_class": int(best_l2["per_class"]),
                            "silver_weight": float(best_l2.get("silver_weight", 0.5)),
                            "polish": bool(best_l2.get("polish", False)),
                            "seed": int(r_cfg.get("seed", 42)),
                            "reasoning_mode": mode_spec["id"],
                        }
                    )
    return jobs


def run_worker(args: argparse.Namespace) -> int:
    import torch
    from torch.utils.data import Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    cfg = apply_cli_overrides(G.read_json(args.config), args)
    task = args.worker_task
    labels = G.preprocess.TASK_LABELS[task]
    model_spec = next(m for m in cfg["models"] if m["id"] == args.model_id)
    per_class = int(args.per_class)
    data_source = args.data_source
    silver_weight = float(args.silver_weight)
    polish = bool(args.polish)
    seed = int(args.seed)
    rmode = args.reasoning_mode
    substage = "G4-1" if rmode == "standard" else "G4-2"

    if rmode == "standard":
        exp_id = f"G4_1_{model_spec['id']}_{data_source}_n{per_class}_s{seed}"
    else:
        exp_id = f"G4_2_{model_spec['id']}_{rmode}_{data_source}_n{per_class}_s{seed}"

    results_root = (G.G4_SMOKE_ROOT / "results") if args.smoke else G.G4_RESULTS_ROOT
    model_root = (G.G4_SMOKE_ROOT / "models") if args.smoke else G.G4_MODEL_ROOT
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
            "substage": substage,
            "task": task,
            "model_id": model_spec["id"],
            "data_source": data_source,
            "per_class": per_class,
            "silver_weight": silver_weight,
            "polish": polish,
            "seed": seed,
            "reasoning_mode": rmode,
            "data_sha": data_sha,
            "code": code_version(),
        }
    )

    if paths["summary"].is_file() and not args.no_skip_existing:
        stored = G.read_json(paths["summary"])
        if stored.get("fingerprint") == fingerprint:
            print(f"[SKIP] {paths['summary']}")
            return 0

    # G4-1 的 seed=42 自动复用 G3 或 G3-SSL 同配置结果
    if rmode == "standard" and seed == 42 and not args.smoke and not args.no_skip_existing:
        reused = try_load_seed42_reuse(task, model_spec["id"], data_source, per_class, polish)
        if reused is not None:
            payload = {
                **reused,
                "exp_id": exp_id,
                "stage": "G4",
                "substage": substage,
                "model_id": model_spec["id"],
                "model_label": model_spec.get("label", model_spec["id"]),
                "data_source": data_source,
                "per_class": per_class,
                "polish": polish,
                "seed": seed,
                "reasoning_mode": rmode,
                "data_sha": data_sha,
                "fingerprint": fingerprint,
                "source": f"reuse:{reused.get('exp_id', data_source)}",
            }
            G.write_json(paths["summary"], payload)
            print(f"[REUSE] {exp_id} <- {payload['source']} Acc={payload['accuracy']:.4f}")
            return 0

    gpu_guard.assert_cloud_gpu_allowed(f"{substage} {exp_id}")
    G.set_global_seed(seed)
    resolved_model = G.resolve_local_model_path(model_spec["model"])
    gold_records = [r for r in train_records if r.get("source") == "gold"]
    print(
        f"[START] {exp_id} | {task} | mode={rmode} | seed={seed} | "
        f"train={len(train_records)} (gold={len(gold_records)})"
    )

    if model_spec["runner"] == "encoder":

        class WeightedEncDataset(Dataset):
            def __init__(self, enc, label_ids, weights):
                self.enc = enc
                self.label_ids = label_ids
                self.weights = weights

            def __len__(self) -> int:
                return len(self.label_ids)

            def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
                item = {k: v[idx] for k, v in self.enc.items()}
                item["labels"] = torch.tensor(self.label_ids[idx], dtype=torch.long)
                item["sample_weight"] = torch.tensor(self.weights[idx], dtype=torch.float32)
                return item

        label_to_id = {lb: i for i, lb in enumerate(labels)}
        tok = AutoTokenizer.from_pretrained(resolved_model, use_fast=True)
        max_len = model_spec["max_length"]

        def build_enc_ds(recs):
            enc = tok(
                [r["text"] for r in recs],
                truncation=True,
                max_length=max_len,
                padding="max_length",
                return_tensors="pt",
            )
            w = [1.0 if r.get("source") == "gold" else silver_weight for r in recs]
            return WeightedEncDataset(enc, [label_to_id[r["label"]] for r in recs], w)

        tr_ds = build_enc_ds(train_records)
        val_ds = build_enc_ds(val_records)
        model = AutoModelForSequenceClassification.from_pretrained(resolved_model, num_labels=len(labels))
        if torch.cuda.is_available():
            model.to("cuda")
        trainable_params = total_params = sum(p.numel() for p in model.parameters())

        warmup = G.compute_warmup_steps(len(train_records), model_spec["batch_size"], model_spec["grad_accum"], cfg["epochs"], cfg["warmup_ratio"])
        targs = G.make_training_args(
            output_dir=paths["checkpoints"],
            epochs=cfg["epochs"],
            batch_size=model_spec["batch_size"],
            grad_accum=model_spec["grad_accum"],
            lr=model_spec["lr"],
            precision=model_spec["precision"],
            warmup_steps=warmup,
            seed=seed,
            max_steps=1 if args.smoke else -1,
        )
        trainer = G.WeightedTrainer(model=model, args=targs, train_dataset=tr_ds, processing_class=tok)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        tr_out = trainer.train()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0
        peak_train = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0

        if polish and len(gold_records) < len(train_records):
            gold_ds = build_enc_ds(gold_records)
            polish_lr = float(model_spec["lr"]) * float(cfg["polish_lr_factor"])
            w2 = G.compute_warmup_steps(len(gold_records), model_spec["batch_size"], model_spec["grad_accum"], cfg["polish_epochs"], cfg["warmup_ratio"])
            targs2 = G.make_training_args(
                output_dir=paths["checkpoints"],
                epochs=cfg["polish_epochs"],
                batch_size=model_spec["batch_size"],
                grad_accum=model_spec["grad_accum"],
                lr=polish_lr,
                precision=model_spec["precision"],
                warmup_steps=w2,
                seed=seed,
                max_steps=1 if args.smoke else -1,
            )
            model.train()
            trainer = G.WeightedTrainer(model=model, args=targs2, train_dataset=gold_ds, processing_class=tok)
            t2 = time.perf_counter()
            tr_out = trainer.train()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            train_sec += time.perf_counter() - t2

        t1 = time.perf_counter()
        pred_out = trainer.predict(val_ds)
        eval_sec = time.perf_counter() - t1
        probs = torch.softmax(torch.tensor(pred_out.predictions, dtype=torch.float32), dim=-1)
        pred_ids = probs.argmax(dim=-1).tolist()
        pred_rows = []
        for rec, pid, pvec in zip(val_records, pred_ids, probs.tolist()):
            row = {"gold": rec["label"], "pred": labels[pid], "correct": int(labels[pid] == rec["label"]), "text": rec["text"]}
            for lb, pv in zip(labels, pvec):
                row[f"prob_{lb}"] = round(float(pv), 6)
            pred_rows.append(row)
        report = G.M.evaluate([r["label"] for r in val_records], [labels[i] for i in pred_ids], labels)
        eval_eff = {
            "eval_time_sec": round(eval_sec, 2),
            "infer_samples_per_sec": round(len(val_records) / eval_sec, 2) if eval_sec else 0.0,
            "peak_eval_vram_gb": round(peak_train, 3),
            "eval_truncated_count": 0,
        }
    else:

        class WeightedCausalDataset(Dataset):
            def __init__(self, examples: list[dict[str, Any]]):
                self.examples = examples

            def __len__(self) -> int:
                return len(self.examples)

            def __getitem__(self, idx: int) -> dict[str, Any]:
                return self.examples[idx]

        sys_prompt = G.preprocess.get_system_prompt(task, "train")
        max_len = model_spec["max_length"]
        tok = AutoTokenizer.from_pretrained(resolved_model, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        def encode_records_for_mode(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            out = []
            for r in recs:
                if rmode == "think_cot":
                    ex = G.encode_cot_record(r, tok, sys_prompt, max_len)[0]
                elif rmode == "cue_prompt":
                    aug_rec = {
                        **r,
                        "user_raw": G.format_cue_augmented_user_raw(r["user_raw"], r["text"]),
                    }
                    ex = G.encode_record(aug_rec, tok, sys_prompt, max_len, False)[0]
                else:
                    ex = G.encode_record(r, tok, sys_prompt, max_len, False)[0]
                ex["sample_weight"] = 1.0 if r.get("source") == "gold" else silver_weight
                out.append(ex)
            return out

        encoded_train = encode_records_for_mode(train_records)
        model, trainable_params, total_params = G.build_peft_model(
            model_name=resolved_model,
            precision=model_spec["precision"],
            lora_r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"],
            target_scope=cfg["target_scope"],
            gradient_checkpointing=model_spec["gradient_checkpointing"],
        )
        warmup = G.compute_warmup_steps(len(encoded_train), model_spec["batch_size"], model_spec["grad_accum"], cfg["epochs"], cfg["warmup_ratio"])
        targs = G.make_training_args(
            output_dir=paths["checkpoints"],
            epochs=cfg["epochs"],
            batch_size=model_spec["batch_size"],
            grad_accum=model_spec["grad_accum"],
            lr=model_spec["lr"],
            precision=model_spec["precision"],
            warmup_steps=warmup,
            seed=seed,
            max_steps=1 if args.smoke else -1,
        )
        trainer = G.WeightedTrainer(
            model=model,
            args=targs,
            train_dataset=WeightedCausalDataset(encoded_train),
            data_collator=G.make_weighted_collate_fn(tok.pad_token_id),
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

        if polish and len(gold_records) < len(train_records):
            encoded_gold = encode_records_for_mode(gold_records)
            polish_lr = float(model_spec["lr"]) * float(cfg["polish_lr_factor"])
            w2 = G.compute_warmup_steps(len(encoded_gold), model_spec["batch_size"], model_spec["grad_accum"], cfg["polish_epochs"], cfg["warmup_ratio"])
            targs2 = G.make_training_args(
                output_dir=paths["checkpoints"],
                epochs=cfg["polish_epochs"],
                batch_size=model_spec["batch_size"],
                grad_accum=model_spec["grad_accum"],
                lr=polish_lr,
                precision=model_spec["precision"],
                warmup_steps=w2,
                seed=seed,
                max_steps=1 if args.smoke else -1,
            )
            eval_model.train()
            trainer2 = G.WeightedTrainer(
                model=eval_model,
                args=targs2,
                train_dataset=WeightedCausalDataset(encoded_gold),
                data_collator=G.make_weighted_collate_fn(tok.pad_token_id),
            )
            t2 = time.perf_counter()
            tr_out = trainer2.train()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            train_sec += time.perf_counter() - t2
            eval_model = trainer2.accelerator.unwrap_model(eval_model)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if rmode == "think_cot":
            max_think = 16 if args.smoke else int(cfg["g4_2_reasoning"].get("max_think_tokens", 96))
            report, pred_rows, eval_eff = G.evaluate_thinking_constrained(
                model=eval_model,
                tokenizer=tok,
                records=val_records,
                system_prompt=sys_prompt,
                labels=labels,
                max_length=max_len,
                max_think_tokens=max_think,
            )
        elif rmode == "cue_prompt":
            aug_val = [
                {**r, "user_raw": G.format_cue_augmented_user_raw(r["user_raw"], r["text"])}
                for r in val_records
            ]
            report, pred_rows, eval_eff = G.evaluate_label_scores(
                model=eval_model,
                tokenizer=tok,
                records=aug_val,
                system_prompt=sys_prompt,
                labels=labels,
                max_length=max_len,
                eval_batch_size=model_spec["eval_batch_size"],
                enable_thinking=False,
            )
        else:
            report, pred_rows, eval_eff = G.evaluate_label_scores(
                model=eval_model,
                tokenizer=tok,
                records=val_records,
                system_prompt=sys_prompt,
                labels=labels,
                max_length=max_len,
                eval_batch_size=model_spec["eval_batch_size"],
                enable_thinking=False,
            )

    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    with paths["predictions"].open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pred_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pred_rows)

    train_loss = getattr(tr_out, "training_loss", 0.0) or 0.0
    summary = {
        "exp_id": exp_id,
        "stage": "G4",
        "substage": substage,
        "reasoning_mode": rmode,
        "model_id": model_spec["id"],
        "model_label": model_spec.get("label", model_spec["id"]),
        "model": resolved_model,
        "runner": model_spec["runner"],
        "task": task,
        "data_source": data_source,
        "per_class": per_class,
        "polish": polish,
        "seed": seed,
        "train_samples": len(train_records),
        "val_samples": len(val_records),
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
        "source": "run",
        "finished_at": G.now_stamp(),
    }
    G.write_json(paths["summary"], summary)
    b_cls = "G" if task == "task2_level2" else "W"
    b_f1 = report["per_class"].get(b_cls, {}).get("f1", 0.0)
    print(
        f"[DONE] {exp_id} ({substage}/{rmode}) Acc={summary['accuracy']:.4f} "
        f"{b_cls}-F1={b_f1:.4f} MF1={summary['macro_f1']:.4f} Train={summary['train_time_sec']}s"
    )
    return 0


def summarize_g4(results_root: Path) -> None:
    rows: list[dict[str, Any]] = []
    for path in sorted(results_root.glob("*/summary.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        task = d["task"]
        b_cls = "G" if task == "task2_level2" else "W"
        pc = d.get("metrics_detail", {}).get("per_class", {})
        rows.append(
            {
                "exp_id": d["exp_id"],
                "substage": d.get("substage", "G4-1"),
                "task": task,
                "model_id": d["model_id"],
                "model_label": d.get("model_label", d["model_id"]),
                "data_source": d.get("data_source", "g3"),
                "per_class": int(d.get("per_class", 0)),
                "polish": bool(d.get("polish", False)),
                "reasoning_mode": d.get("reasoning_mode", "standard"),
                "seed": int(d.get("seed", 42)),
                "accuracy": float(d["accuracy"]),
                "macro_f1": float(d["macro_f1"]),
                "cohen_kappa": float(d["cohen_kappa"]),
                "bottleneck_f1": round(float(pc.get(b_cls, {}).get("f1", 0.0)), 4),
                "train_time_sec": float(d.get("train_time_sec", 0.0)),
                "source": d.get("source", "run"),
            }
        )
    if not rows:
        print("暂无 G4 结果")
        return

    results_root.mkdir(parents=True, exist_ok=True)
    csv_path = results_root / "g4_runs_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# 06 G4 稳定性检验 (G4-1) 与推理增强 (G4-2) 汇总报告",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 单次实验记录数：**{len(rows)}**",
        "",
        "## 1. G4-1 多种子稳定性检验（Mean ± Std，Seeds = 13 / 42 / 2025）",
        "",
        "| 任务 | 模型 | 数据源 | 单类 | Seeds数 | Acc (Mean ± Std) | MF1 (Mean ± Std) | Kappa (Mean ± Std) | 瓶颈类F1 (Mean ± Std) |",
        "|---|---|---|---:|---:|---|---|---|---|",
    ]

    g4_1_rows = [r for r in rows if r["substage"] == "G4-1"]
    grouped: dict[tuple[str, str, str, int, bool], list[dict[str, Any]]] = {}
    for r in g4_1_rows:
        key = (r["task"], r["model_id"], r["data_source"], r["per_class"], r["polish"])
        grouped.setdefault(key, []).append(r)

    for (task, mid, src, per_cls, pol), grp in sorted(grouped.items()):
        m_label = grp[0]["model_label"]
        src_tag = f"{src}{'+polish' if pol else ''}"
        accs = [x["accuracy"] for x in grp]
        mf1s = [x["macro_f1"] for x in grp]
        kps = [x["cohen_kappa"] for x in grp]
        bfs = [x["bottleneck_f1"] for x in grp]
        lines.append(
            f"| {task} | {m_label} | {src_tag} | {per_cls} | {len(grp)} | "
            f"{np.mean(accs):.4f} ± {np.std(accs, ddof=0):.4f} | "
            f"{np.mean(mf1s):.4f} ± {np.std(mf1s, ddof=0):.4f} | "
            f"{np.mean(kps):.4f} ± {np.std(kps, ddof=0):.4f} | "
            f"{np.mean(bfs):.4f} ± {np.std(bfs, ddof=0):.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. G4-2 Level-2 政令语气与受限思维链推理增强对照（Seed = 42）",
            "",
            "| 模式 | 模型 | 数据源 | 单类 | Acc | MF1 | Kappa | G-F1 | 耗时(s) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    # 将 G4-1 同配置的 seed=42 standard 基线并入表内作直观对比
    l2_std_s42 = [
        r for r in g4_1_rows if r["task"] == "task2_level2" and r["seed"] == 42
    ]
    g4_2_rows = l2_std_s42 + [r for r in rows if r["substage"] == "G4-2"]
    for r in g4_2_rows:
        lines.append(
            f"| `{r['reasoning_mode']}` | {r['model_label']} | {r['data_source']} | {r['per_class']} | "
            f"{r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['cohen_kappa']:.4f} | "
            f"{r['bottleneck_f1']:.4f} | {r['train_time_sec']:.1f} |"
        )

    md_path = results_root / "g4_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[汇总] {len(rows)} 条 -> {csv_path}\n[汇总] {md_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="G4 稳定性与推理增强编排")
    parser.add_argument("--mode", choices=["plan", "run", "all", "summarize", "worker"], default="plan")
    parser.add_argument("--stage", choices=["all", "g4_1", "g4_2"], default="all")
    parser.add_argument("--config", default=str(G.G4_CONFIG))
    parser.add_argument("--task", nargs="*", default=None)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--l2-source", choices=["g3", "g3_ssl"], default=None, help="覆盖 Level-2 数据源")
    parser.add_argument("--l2-per-class", type=int, default=None, help="覆盖 Level-2 每类样本数")
    parser.add_argument("--l2-polish", dest="l2_polish", action="store_true", default=None, help="开启 Level-2 金标准精调")
    parser.add_argument("--no-l2-polish", dest="l2_polish", action="store_false", help="关闭 Level-2 金标准精调")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-skip-existing", action="store_true")
    # worker 内部参数
    parser.add_argument("--worker-task", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--data-source", default="g3")
    parser.add_argument("--per-class", type=int, default=None)
    parser.add_argument("--silver-weight", type=float, default=1.0)
    parser.add_argument("--polish", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reasoning-mode", default="standard")
    args = parser.parse_args()

    if args.mode == "worker":
        return run_worker(args)

    cfg = apply_cli_overrides(G.read_json(args.config), args)
    jobs = build_jobs(cfg, args)

    if args.mode == "plan":
        print(f"G4 计划 {len(jobs)} 个实验单元（其中 seed=42 的 G4-1 单元会自动复用 G3/G3-SSL 已存在结果）")
        print("-" * 116)
        for j in jobs:
            m = j["model"]
            reuse_hint = " [seed=42 自动探测复用]" if (j["substage"] == "G4-1" and j["seed"] == 42) else ""
            pol_tag = "+polish" if j["polish"] else ""
            print(
                f"  {j['substage']:5s} | {j['task']:13s} | src={j['data_source'] + pol_tag:14s} "
                f"| n/cls={j['per_class']:4d} | seed={j['seed']:4d} | mode={j['reasoning_mode']:10s} "
                f"| {m['id']}{reuse_hint}"
            )
        print("-" * 116)
        return 0

    if args.mode in {"run", "all"}:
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
                "--seed", str(j["seed"]),
                "--reasoning-mode", j["reasoning_mode"],
            ]
            if j["polish"]:
                cmd.append("--polish")
            if args.smoke:
                cmd.append("--smoke")
            if args.no_skip_existing:
                cmd.append("--no-skip-existing")
            print(
                f"\n>>> [{j['substage']} | {j['task']} | {j['model']['id']} | "
                f"n={j['per_class']} | seed={j['seed']} | mode={j['reasoning_mode']}]"
            )
            subprocess.run(cmd, check=True)

    if args.mode in {"summarize", "all"}:
        res_root = (G.G4_SMOKE_ROOT / "results") if args.smoke else G.G4_RESULTS_ROOT
        summarize_g4(res_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
