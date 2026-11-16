# -*- coding: utf-8 -*-
"""G5 编排入口：
- G5-1: 提示词三级重构 (p1_compact / p2_boundary_sys / p3_struct_focus) 与候选子空间损失/正则 (std_ce / cand_ls / cand_margin_rdrop) 正交消融
- G5-2: 超参数配比 (lr=1e-4 vs 5e-5, LoRA r=8 vs r=16) 与数据源 (G3-SSL 500 vs Pure Gold 300 vs G3 500) 寻优
- G5-3: 自动锁定 G5-1/G5-2 最优配置进行 3 随机种子 (13/42/2025) 稳定性验证（自动复用 seed=42 结果，无需重跑）

用法（仓库根目录）：
  python 06_generation_scale_benchmark_G5/scripts/run_g5.py --mode plan --stage all
  python 06_generation_scale_benchmark_G5/scripts/run_g5.py --mode all --stage g5_1
  python 06_generation_scale_benchmark_G5/scripts/run_g5.py --mode all --stage g5_2
  python 06_generation_scale_benchmark_G5/scripts/run_g5.py --mode all --stage g5_3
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

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainerCallback,
)

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import g5_common as G  # noqa: E402
import gpu_guard  # noqa: E402


def code_version() -> str:
    return G.code_fingerprint(
        [
            Path(__file__).resolve(),
            SCRIPTS_DIR / "g5_common.py",
            G.G1G2_SCRIPTS / "benchmark_common.py",
        ]
    )


class BestMacroF1Callback(TrainerCallback):
    """每 eval_every_steps 步评估验证集 Macro-F1，并在内存中保留最优可训练权重（消除第3个Epoch后期过拟合）。"""

    def __init__(self, eval_fn, eval_every_steps: int, is_peft: bool):
        self.eval_fn = eval_fn
        self.eval_every_steps = max(1, int(eval_every_steps))
        self.is_peft = is_peft
        self.best_mf1 = -1.0
        self.best_acc = -1.0
        self.best_step = 0
        self.best_state: dict[str, torch.Tensor] | None = None

    def _snapshot_trainable(self, model) -> dict[str, torch.Tensor]:
        if self.is_peft:
            return {
                k: v.detach().cpu().clone()
                for k, v in model.named_parameters()
                if v.requires_grad
            }
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def restore_best(self, model) -> None:
        if self.best_state is None:
            return
        if self.is_peft:
            param_map = dict(model.named_parameters())
            for k, cpu_t in self.best_state.items():
                if k in param_map:
                    param_map[k].data.copy_(cpu_t.to(param_map[k].device))
        else:
            model.load_state_dict({k: v.to(model.device) for k, v in self.best_state.items()})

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


def resolve_task_dataset(cfg: dict[str, Any], task: str, data_tag: str = "primary") -> dict[str, Any]:
    spec = cfg["datasets"][task]
    return spec.get(data_tag, spec["primary"])


def pick_best_config_for_task(task: str, model_id: str) -> dict[str, str] | None:
    """按模型族挑选该任务的最优 (prompt_mode, loss_mode, hp_id, data_tag)。

    只统计同一 model_id 的结果；该族尚无 G5-1/G5-2 结果时返回 None，
    由调用方跳过并提示，绝不再回退到硬编码默认值（否则 G5-3 会在阶段未完成时锁错配置）。
    """
    if not G.G5_RESULTS_ROOT.is_dir():
        return None
    best_score = -1.0
    best: dict[str, str] | None = None
    bottleneck = "G" if task == "task2_level2" else "W"
    for sp in G.G5_RESULTS_ROOT.glob(f"G5_[12]_*{task}/summary.json"):
        d = G.read_json(sp)
        if d.get("model_id") != model_id:
            continue
        per = d.get("metrics_detail", {}).get("per_class", {})
        bf1 = float(per.get(bottleneck, {}).get("f1", 0.0))
        score = bf1 + 0.01 * float(d.get("accuracy", 0.0))
        if score > best_score:
            best_score = score
            best = {
                "prompt_mode": d.get("prompt_mode", ""),
                "loss_mode": d.get("loss_mode", ""),
                "hp_id": d.get("hp_id", ""),
                "data_tag": d.get("data_tag", "primary"),
            }
    return best


def build_jobs(cfg: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    models_by_id = {m["id"]: m for m in cfg["models"]}
    jobs: list[dict[str, Any]] = []

    if args.stage in {"all", "g5_1"}:
        seed = int(cfg["g5_1_prompt_loss_ablation"]["seed"])
        for task in ("task1_level1", "task2_level2"):
            if args.task and task not in args.task:
                continue
            for item in cfg["g5_1_prompt_loss_ablation"][task]:
                mid = item["model_id"]
                if args.only and not any(k in mid for k in args.only):
                    continue
                dtag = item.get("data_tag", "primary")
                dspec = resolve_task_dataset(cfg, task, dtag)
                jobs.append(
                    {
                        "substage": "G5-1",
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
                    }
                )

    if args.stage in {"all", "g5_2"}:
        g52 = cfg["g5_2_hp_data_search"]
        seed = int(g52["seed"])
        fixed_prompt = g52.get("prompt_mode", "p3_struct_focus")
        fixed_loss = g52.get("loss_mode", "cand_ls")
        for item in g52.get("task2_level2", []):
            if args.task and "task2_level2" not in args.task:
                continue
            mid = item["model_id"]
            if args.only and not any(k in mid for k in args.only):
                continue
            dtag = item.get("data_tag", "primary")
            dspec = resolve_task_dataset(cfg, "task2_level2", dtag)
            jobs.append(
                {
                    "substage": "G5-2",
                    "task": "task2_level2",
                    "model": models_by_id[mid],
                    "data_source": dspec["data_source"],
                    "per_class": int(dspec["per_class"]),
                    "silver_weight": float(dspec.get("silver_weight", 1.0)),
                    "data_tag": dtag,
                    "prompt_mode": item.get("prompt_mode", fixed_prompt),
                    "loss_mode": item.get("loss_mode", fixed_loss),
                    "hp_id": item["hp_id"],
                    "seed": seed,
                }
            )

    if args.stage in {"all", "g5_3"}:
        for task in ("task1_level1", "task2_level2"):
            if args.task and task not in args.task:
                continue
            for mid in ("qwen3_4b", "qwen3_1.7b", "roberta_large"):
                if args.only and not any(k in mid for k in args.only):
                    continue
                # 每个模型族单独选优；该族没有 G5-1/G5-2 结果时跳过，不套用其他族的配置。
                best_cfg = pick_best_config_for_task(task, mid)
                if best_cfg is None:
                    print(f"[SKIP] G5-3 {task}/{mid}: 尚无该族 G5-1/G5-2 结果，待阶段完成后再跑")
                    continue
                dspec = resolve_task_dataset(cfg, task, best_cfg["data_tag"])
                print(
                    f"[PICK] G5-3 {task}/{mid}: {best_cfg['prompt_mode']} + "
                    f"{best_cfg['loss_mode']} / {best_cfg['hp_id']} / {best_cfg['data_tag']}"
                )
                for seed in cfg["seeds"]:
                    jobs.append(
                        {
                            "substage": "G5-3",
                            "task": task,
                            "model": models_by_id[mid],
                            "data_source": dspec["data_source"],
                            "per_class": int(dspec["per_class"]),
                            "silver_weight": float(dspec.get("silver_weight", 1.0)),
                            "data_tag": best_cfg["data_tag"],
                            "prompt_mode": best_cfg["prompt_mode"],
                            "loss_mode": best_cfg["loss_mode"],
                            "hp_id": best_cfg["hp_id"],
                            "seed": int(seed),
                        }
                    )
    return jobs


def try_reuse_g5_seed42(
    results_root: Path,
    task: str,
    model_id: str,
    prompt_mode: str,
    loss_mode: str,
    hp_id: str,
    data_tag: str,
    seed: int,
) -> tuple[dict[str, Any] | None, Path | None]:
    if seed != 42 or not results_root.is_dir():
        return None, None
    for prefix in ("G5_1", "G5_2"):
        cand_dir = results_root / f"{prefix}_{model_id}_{prompt_mode}_{loss_mode}_{hp_id}_{data_tag}_s42__{task}"
        sp = cand_dir / "summary.json"
        pp = cand_dir / "predictions.csv"
        if sp.is_file() and pp.is_file():
            return G.read_json(sp), pp
    return None, None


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
    substage = args.substage

    exp_id = f"{substage.replace('-', '_')}_{model_spec['id']}_{prompt_mode}_{loss_mode}_{hp_id}_{data_tag}_s{seed}"
    results_root = (G.G5_SMOKE_ROOT / "results") if args.smoke else G.G5_RESULTS_ROOT
    model_root = (G.G5_SMOKE_ROOT / "models") if args.smoke else G.G5_MODEL_ROOT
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
        if args.reuse_completed:
            print(f"[REUSE-COMPLETED] {paths['summary']}（忽略指纹）")
            return 0
        stored = G.read_json(paths["summary"])
        if stored.get("fingerprint") == fingerprint:
            print(f"[SKIP] {paths['summary']}")
            return 0

    # G5-3 中 seed=42 自动复用 G5-1/G5-2 已跑完的同配置结果与 predictions.csv
    if substage == "G5-3" and seed == 42 and not args.smoke and not args.no_skip_existing:
        reused_sum, reused_pred = try_reuse_g5_seed42(
            results_root, task, model_spec["id"], prompt_mode, loss_mode, hp_id, data_tag, seed
        )
        if reused_sum is not None and reused_pred is not None:
            paths["results_dir"].mkdir(parents=True, exist_ok=True)
            paths["predictions"].write_bytes(reused_pred.read_bytes())
            payload = {
                **reused_sum,
                "exp_id": exp_id,
                "substage": substage,
                "fingerprint": fingerprint,
                "source": f"reuse:{reused_sum['exp_id']}",
            }
            G.write_json(paths["summary"], payload)
            print(f"[REUSE] {exp_id} <- {reused_sum['exp_id']} Acc={payload['accuracy']:.4f}")
            return 0

    gpu_guard.assert_cloud_gpu_allowed(f"{substage} {exp_id}")
    G.set_global_seed(seed)
    resolved_model = G.resolve_local_model_path(model_spec["model"])

    is_encoder = model_spec["runner"] == "encoder"
    lr = float(hp_spec["lr_encoder"] if is_encoder else hp_spec["lr_peft"])
    bs = int(hp_spec["batch_size_encoder"] if is_encoder else hp_spec["batch_size_peft"])
    ga = int(hp_spec["grad_accum_encoder"] if is_encoder else hp_spec["grad_accum_peft"])
    epochs = int(hp_spec["epochs"])

    print(
        f"[START] {exp_id} | {task} | prompt={prompt_mode} | loss={loss_mode} "
        f"| hp={hp_id}(lr={lr}, bs={bs}x{ga}) | src={data_source}({per_class}) | seed={seed}"
    )

    total_steps = max(1, math.ceil(len(train_records) / (bs * ga)) * epochs)
    eval_every = max(1, int(total_steps * float(hp_spec["eval_steps_fraction"]) / epochs))
    if args.smoke:
        eval_every = 1

    if is_encoder:
        label_to_id = {lb: i for i, lb in enumerate(labels)}
        tok = AutoTokenizer.from_pretrained(resolved_model, use_fast=True)
        max_len = model_spec["max_length"]

        def build_enc_ds(recs):
            texts = [G.format_g5_user_input(task, r, prompt_mode, is_encoder=True) for r in recs]
            enc = tok(
                texts,
                truncation=True,
                max_length=max_len,
                padding="max_length",
                return_tensors="pt",
            )
            w = [1.0 if r.get("source") == "gold" else silver_weight for r in recs]
            lids = [label_to_id[r["label"]] for r in recs]

            class EncDS(Dataset):
                def __len__(self):
                    return len(lids)

                def __getitem__(self, idx):
                    item = {k: v[idx] for k, v in enc.items()}
                    item["labels"] = torch.tensor(lids[idx], dtype=torch.long)
                    item["sample_weight"] = torch.tensor(w[idx], dtype=torch.float32)
                    return item

            return EncDS()

        tr_ds = build_enc_ds(train_records)
        val_ds = build_enc_ds(val_records)
        model = AutoModelForSequenceClassification.from_pretrained(
            resolved_model, num_labels=len(labels)
        )
        if torch.cuda.is_available():
            model.to("cuda")

        warmup = G.compute_warmup_steps(len(train_records), bs, ga, epochs, hp_spec["warmup_ratio"])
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

        def eval_enc_fn(cur_model):
            cur_model.eval()
            logits_list = []
            ebs = model_spec["eval_batch_size"]
            with torch.no_grad():
                for i in range(0, len(val_ds), ebs):
                    batch = [val_ds[j] for j in range(i, min(i + ebs, len(val_ds)))]
                    inp_ids = torch.stack([b["input_ids"] for b in batch]).to(cur_model.device)
                    att = torch.stack([b["attention_mask"] for b in batch]).to(cur_model.device)
                    logits_list.append(cur_model(input_ids=inp_ids, attention_mask=att).logits.float().cpu())
            cur_model.train()
            all_logits = torch.cat(logits_list, dim=0)
            pids = all_logits.argmax(dim=-1).tolist()
            return G.M.evaluate([r["label"] for r in val_records], [labels[i] for i in pids], labels)

        cb = BestMacroF1Callback(eval_enc_fn, eval_every, is_peft=False)
        trainer = G.CandidateSubspaceTrainer(
            model=model,
            args=targs,
            train_dataset=tr_ds,
            processing_class=tok,
            task_name=task,
            candidate_token_ids=list(range(len(labels))),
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

        t1 = time.perf_counter()
        eval_model.eval()
        logits_list = []
        ebs = model_spec["eval_batch_size"]
        with torch.no_grad():
            for i in range(0, len(val_ds), ebs):
                batch = [val_ds[j] for j in range(i, min(i + ebs, len(val_ds)))]
                inp_ids = torch.stack([b["input_ids"] for b in batch]).to(eval_model.device)
                att = torch.stack([b["attention_mask"] for b in batch]).to(eval_model.device)
                logits_list.append(eval_model(input_ids=inp_ids, attention_mask=att).logits.float().cpu())
        eval_sec = time.perf_counter() - t1
        all_logits = torch.cat(logits_list, dim=0)
        probs = torch.softmax(all_logits, dim=-1)
        pred_ids = probs.argmax(dim=-1).tolist()
        pred_rows = []
        for rec, pid, pvec in zip(val_records, pred_ids, probs.tolist()):
            row = {
                "gold": rec["label"],
                "pred": labels[pid],
                "correct": int(labels[pid] == rec["label"]),
                "text": rec["text"],
            }
            for lb, pv in zip(labels, pvec):
                row[f"prob_{lb}"] = round(float(pv), 6)
            pred_rows.append(row)
        report = G.M.evaluate([r["label"] for r in val_records], [labels[i] for i in pred_ids], labels)
        eval_eff = {
            "eval_time_sec": round(eval_sec, 2),
            "infer_samples_per_sec": round(len(val_records) / eval_sec, 2) if eval_sec else 0.0,
            "peak_eval_vram_gb": round(peak_train, 3),
            "eval_truncated_count": 0,
            "best_ckpt_step": cb.best_step,
        }
    else:
        sys_prompt = G.get_g5_system_prompt(task, prompt_mode)
        max_len = model_spec["max_length"]
        tok = AutoTokenizer.from_pretrained(resolved_model, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        cand_token_ids = []
        for lb in labels:
            ids = tok(lb, add_special_tokens=False)["input_ids"]
            if len(ids) != 1:
                raise ValueError(f"标签 {lb!r} 非单 token: {ids}")
            cand_token_ids.append(ids[0])

        def prep_records(recs):
            out = []
            for r in recs:
                r2 = {**r, "user_raw": G.format_g5_user_input(task, r, prompt_mode, is_encoder=False)}
                ex = G.encode_record(r2, tok, sys_prompt, max_len, False)[0]
                ex["sample_weight"] = 1.0 if r.get("source") == "gold" else silver_weight
                out.append(ex)
            return out

        encoded_train = prep_records(train_records)
        val_prepped = [
            {**r, "user_raw": G.format_g5_user_input(task, r, prompt_mode, is_encoder=False)}
            for r in val_records
        ]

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

        cb = BestMacroF1Callback(eval_causal_fn, eval_every, is_peft=True)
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
        "stage": "G5",
        "substage": substage,
        "task": task,
        "model_id": model_spec["id"],
        "model_label": model_spec.get("label", model_spec["id"]),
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
        f"{b_cls}-F1={b_f1:.4f} best_step={eval_eff.get('best_ckpt_step')}"
    )
    return 0


def summarize_g5(results_root: Path) -> None:
    rows = []
    for path in sorted(results_root.glob("*/summary.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        task = d["task"]
        b_cls = "G" if task == "task2_level2" else "W"
        pc = d.get("metrics_detail", {}).get("per_class", {})
        rows.append(
            {
                "exp_id": d["exp_id"],
                "substage": d.get("substage", "G5-1"),
                "task": task,
                "model_id": d["model_id"],
                "prompt_mode": d.get("prompt_mode", "p3_struct_focus"),
                "loss_mode": d.get("loss_mode", "cand_margin_rdrop"),
                "hp_id": d.get("hp_id", "hp_acl_1e4_bs16"),
                "data_tag": d.get("data_tag", "primary"),
                "seed": int(d.get("seed", 42)),
                "accuracy": float(d["accuracy"]),
                "macro_f1": float(d["macro_f1"]),
                "cohen_kappa": float(d["cohen_kappa"]),
                "bottleneck_f1": round(float(pc.get(b_cls, {}).get("f1", 0.0)), 4),
                "best_ckpt_step": d.get("best_ckpt_step", 0),
                "train_time_sec": float(d.get("train_time_sec", 0.0)),
            }
        )
    if not rows:
        print("暂无 G5 结果")
        return

    results_root.mkdir(parents=True, exist_ok=True)
    csv_path = results_root / "g5_runs_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# 06 G5 错误机理驱动提示词、候选子空间损失与超参配比汇总报告",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 实验总数：**{len(rows)}**",
        "",
        "| 阶段 | 任务 | 模型 | 提示词 | 损失模式 | 超参组 | 数据集 | Seed | Acc | MF1 | Kappa | 瓶颈类F1 | BestStep |",
        "|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['substage']} | {r['task']} | {r['model_id']} | `{r['prompt_mode']}` | "
            f"`{r['loss_mode']}` | `{r['hp_id']}` | `{r['data_tag']}` | {r['seed']} | "
            f"{r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['cohen_kappa']:.4f} | "
            f"{r['bottleneck_f1']:.4f} | {r['best_ckpt_step']} |"
        )
    md_path = results_root / "g5_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[汇总] {len(rows)} 条 -> {csv_path}\n[汇总] {md_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="G5 错误机理驱动优化与超参配比寻优")
    parser.add_argument("--mode", choices=["plan", "run", "all", "summarize", "worker"], default="plan")
    parser.add_argument("--stage", choices=["all", "g5_1", "g5_2", "g5_3"], default="all")
    parser.add_argument("--config", default=str(G.G5_CONFIG))
    parser.add_argument("--task", nargs="*", default=None)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument("--retry", type=int, default=1, help="失败单元的重试次数（默认 1）")
    parser.add_argument(
        "--reuse-completed",
        action="store_true",
        help="已有 summary 的单元直接复用（忽略指纹；用于编排代码改动后避免全量重跑）",
    )
    # worker args
    parser.add_argument("--substage", default="G5-1")
    parser.add_argument("--worker-task", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--data-source", default="g3")
    parser.add_argument("--per-class", type=int, default=200)
    parser.add_argument("--silver-weight", type=float, default=1.0)
    parser.add_argument("--data-tag", default="primary")
    parser.add_argument("--prompt-mode", default="p3_struct_focus")
    parser.add_argument("--loss-mode", default="cand_margin_rdrop")
    parser.add_argument("--hp-id", default="hp_acl_1e4_bs16")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "worker":
        return run_worker(args)

    cfg = G.read_json(args.config)
    jobs = build_jobs(cfg, args)

    if args.mode == "plan":
        print(f"G5 计划 {len(jobs)} 个实验单元（涵盖 G5-1 提示词/损失消融、G5-2 超参/数据寻优、G5-3 3种子验证）")
        print("-" * 124)
        for j in jobs:
            print(
                f"  {j['substage']:5s} | {j['task']:13s} | {j['model']['id']:14s} "
                f"| prompt={j['prompt_mode']:16s} | loss={j['loss_mode']:18s} "
                f"| hp={j['hp_id']:17s} | data={j['data_source']}({j['per_class']}) | seed={j['seed']}"
            )
        print("-" * 124)
        return 0

    exit_code = 0
    if args.mode in {"run", "all"}:
        # G5-3 的配置要读取 G5-1/G5-2 的结果（pick_best_config_for_task），
        # 因此 --stage all 必须按阶段顺序重建 jobs，不能只在启动时构建一次。
        stages = ["g5_1", "g5_2", "g5_3"] if args.stage == "all" else [args.stage]
        failures: list[str] = []
        for stage in stages:
            stage_args = argparse.Namespace(**vars(args))
            stage_args.stage = stage
            stage_jobs = build_jobs(cfg, stage_args)
            print(f"\n===== {stage} | {len(stage_jobs)} 单元 =====")
            for j in stage_jobs:
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--mode", "worker",
                    "--substage", j["substage"],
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
                if args.reuse_completed:
                    cmd.append("--reuse-completed")

                # 单个单元失败不再终止整批：重试 N 次后记录，继续后续单元。
                attempts = 1 + max(0, int(args.retry))
                rc = 1
                for attempt in range(attempts):
                    rc = subprocess.run(cmd).returncode
                    if rc == 0:
                        break
                    if attempt + 1 < attempts:
                        print(
                            f"[RETRY] {j['substage']} {j['task']} {j['model']['id']} "
                            f"失败 rc={rc}，重试 {attempt + 1}/{attempts - 1}"
                        )
                if rc != 0:
                    tag = (
                        f"{j['substage']}|{j['task']}|{j['model']['id']}|"
                        f"{j['prompt_mode']}|{j['loss_mode']}|{j['hp_id']}|{j['data_tag']}|s{j['seed']}"
                    )
                    failures.append(tag)
                    print(f"[FAIL] 跳过并继续: {tag}")

        if failures:
            exit_code = 1
            print(f"\n===== 失败单元 {len(failures)} 个（已完成单元会在重跑时自动跳过） =====")
            for tag in failures:
                print("  ", tag)

    if args.mode in {"summarize", "all"}:
        res_root = (G.G5_SMOKE_ROOT / "results") if args.smoke else G.G5_RESULTS_ROOT
        summarize_g5(res_root)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
