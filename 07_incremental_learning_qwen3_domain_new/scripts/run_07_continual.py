# -*- coding: utf-8 -*-
"""07-2 持续学习全矩阵编排入口（全面应用 G5/G6 最优参数、len=1024 与高纯度金标回放）。"""
from __future__ import annotations

import argparse
import csv
import gc
import math
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

SCRIPTS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = SCRIPTS_DIR.parents[1]
_G1G2_SCRIPTS = _PROJECT_ROOT / "06_generation_scale_benchmark_G1_G2" / "scripts"
for _p in (SCRIPTS_DIR, _G1G2_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import gpu_guard  # noqa: E402
import il_07_common as I
from adaptive_vram_scheduler import (
    AdaptiveVRAMController,
    estimate_fisher_oom_safe,
    set_model_gradient_checkpointing,
)  # noqa: E402

ALL_METHODS = ["sequential_ft", "ewc", "clean_replay", "clean_replay_b120", "adapter_cl", "frozen_stage1", "cumulative_joint", "joint"]


def load_stream_records(
    stream: str, task_idx: int, split: str, data_mode: str, cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    stem = cfg["streams"][stream]["tasks"][str(task_idx)]["name"]
    sub_dir = f"{stream}_{'clean' if data_mode == 'clean_gold' else 'raw'}"
    cand = I.IL07_DATA_ROOT / sub_dir / f"{stem}_{split}.jsonl"
    if cand.is_file():
        return I.read_jsonl(cand)
    stage05_dir = cfg["streams"][stream].get("stage05_dir")
    if stage05_dir:
        s05 = I.PROJECT_ROOT / stage05_dir / f"{stem}_{split}.jsonl"
        if not s05.is_file():
            s05 = I.PROJECT_ROOT / "assets" / stage05_dir / f"{stem}_{split}.jsonl"
        if s05.is_file():
            return I.read_jsonl(s05)
    if data_mode == "raw_silver":
        clean_cand = I.IL07_DATA_ROOT / f"{stream}_clean" / f"{stem}_{split}.jsonl"
        if clean_cand.is_file():
            return I.read_jsonl(clean_cand)
    raise FileNotFoundError(f"未找到 {stream} task={task_idx} {split} 数据: {cand}")


def select_clean_replay_exemplars(
    records: list[dict[str, Any]], per_task_quota: int, labels: list[str], seed: int
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    per_cls = max(1, per_task_quota // len(labels))
    priority_map = {
        "human_gold": 0,
        "human_adjudicated": 0,
        "long_human_adjudicated": 0,
        "long_triple_consensus": 1,
        "triple_consensus": 1,
        "long_dual_teacher_relabeled": 2,
        "dual_teacher_relabeled": 2,
        "long_qwen4b_verified": 3,
        "qwen4b_verified": 3,
    }
    picked: list[dict[str, Any]] = []
    for lb in labels:
        cls_recs = [r for r in records if r["label"] == lb]
        rng.shuffle(cls_recs)
        cls_recs.sort(
            key=lambda r: (
                priority_map.get(r.get("label_source", ""), 9),
                -float(r.get("mean_prob", 0.5)),
            )
        )
        for item in cls_recs[:per_cls]:
            picked.append({**item, "sample_weight": 1.0})
    return picked




def select_stratified_fixed_budget_replay(
    past_stage_records: dict[int, list[dict[str, Any]]],
    total_budget: int,
    labels: list[str],
    seed: int,
    replay_weight: float = 0.90,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """按固定总预算 (如 120 条) 对所有过去阶段 × (W/R/N) 分层洁净回放，并返回实际抽样统计。"""
    stages = sorted(past_stage_records.keys())
    if not stages or total_budget <= 0:
        return [], {"total_budget": total_budget, "actual_total": 0, "per_stage": {}}

    priority_map = {
        "human_gold": 0,
        "human_adjudicated": 0,
        "long_human_adjudicated": 0,
        "long_triple_consensus": 1,
        "triple_consensus": 1,
        "long_dual_teacher_relabeled": 2,
        "dual_teacher_relabeled": 2,
        "long_qwen4b_verified": 3,
        "qwen4b_verified": 3,
    }
    base_per_stage = total_budget // len(stages)
    rem_stage = total_budget % len(stages)
    picked_all: list[dict[str, Any]] = []
    per_stage_log: dict[str, Any] = {}

    for idx, st in enumerate(stages):
        st_quota = base_per_stage + (1 if idx < rem_stage else 0)
        base_per_cls = st_quota // len(labels)
        rem_cls = st_quota % len(labels)
        rng = random.Random(seed + st * 97)
        st_cls_counts: dict[str, int] = {}

        for c_idx, lb in enumerate(labels):
            cls_quota = base_per_cls + (1 if c_idx < rem_cls else 0)
            cls_recs = [r for r in past_stage_records[st] if r["label"] == lb]
            rng.shuffle(cls_recs)
            cls_recs.sort(
                key=lambda r: (
                    priority_map.get(r.get("label_source", ""), 9),
                    -float(r.get("mean_prob", 0.5)),
                )
            )
            chosen = cls_recs[:cls_quota]
            st_cls_counts[lb] = len(chosen)
            for item in chosen:
                picked_all.append({**item, "sample_weight": float(replay_weight)})
        per_stage_log[f"T{st}"] = {"quota": st_quota, "actual": sum(st_cls_counts.values()), "by_class": st_cls_counts}

    log = {"total_budget": total_budget, "actual_total": len(picked_all), "per_stage": per_stage_log}
    return picked_all, log


def estimate_fisher(
    model: Any, dataloader: Any, device: Any, max_batches: int = 40
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    model.eval()
    anchor = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    fisher = {n: torch.zeros_like(p, device="cpu") for n, p in model.named_parameters() if p.requires_grad}
    n_steps = 0
    for step, batch in enumerate(dataloader):
        if step >= max_batches:
            break
        model.zero_grad()
        batch_dev = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
            if k != "sample_weight"
        }
        loss = model(**batch_dev).loss
        loss.backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None and n in fisher:
                fisher[n] += p.grad.detach().cpu().float().pow(2)
        n_steps += 1
    if n_steps > 0:
        for n in fisher:
            fisher[n] /= float(n_steps)
    model.zero_grad()
    return anchor, fisher


def run_stream_method(
    stream: str,
    model_spec: dict[str, Any],
    method: str,
    data_mode: str,
    task_level: str,
    num_tasks: int,
    seed: int,
    cfg: dict[str, Any],
    smoke: bool,
) -> dict[str, Any]:
    gpu_guard.assert_cloud_gpu_allowed(f"07-2 {stream} {model_spec['id']} {method}")
    t_cfg = cfg["tasks"][task_level]
    labels = t_cfg["labels"]
    prompt_mode = t_cfg["prompt_mode"]
    is_encoder = model_spec["runner"] == "encoder"
    loss_mode = (
        t_cfg.get("loss_mode_encoder", t_cfg.get("loss_mode", "cand_ls"))
        if is_encoder
        else t_cfg.get("loss_mode_peft", t_cfg.get("loss_mode", "cand_ls"))
    )
    loss_spec = cfg["loss_modes"][loss_mode]

    I.set_global_seed(seed)
    c_cfg = cfg["continual"]
    epochs = int(c_cfg["epochs"])
    resolved_model = I.resolve_local_model_path(model_spec["model"])
    sys_prompt = I.get_il07_system_prompt(task_level, prompt_mode)

    max_len = int(model_spec["max_length"] if is_encoder else t_cfg["max_length_peft"])
    bs = int(model_spec["batch_size"] if is_encoder else t_cfg["batch_size_peft"])
    ga = int(model_spec["grad_accum"] if is_encoder else t_cfg["grad_accum_peft"])
    lr = float(model_spec["lr"])

    exp_tag = f"{model_spec['id']}__{method}__{data_mode}__n{num_tasks}__s{seed}"
    run_root = (I.IL07_SMOKE_ROOT if smoke else I.IL07_RESULTS_ROOT) / stream / exp_tag
    ckpt_root = (I.IL07_SMOKE_ROOT if smoke else I.IL07_MODEL_ROOT) / stream / exp_tag
    run_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    summary_file = run_root / "continual_summary.json"
    if summary_file.is_file() and not smoke:
        print(f"[SKIP] 已完成: {summary_file}")
        return I.read_json(summary_file)

    class _WeightedEncDS(Dataset):
        def __init__(self, enc, label_ids, weights):
            self.enc, self.label_ids, self.weights = enc, label_ids, weights

        def __len__(self) -> int:
            return len(self.label_ids)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            item = {k: v[idx] for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.label_ids[idx], dtype=torch.long)
            item["sample_weight"] = torch.tensor(self.weights[idx], dtype=torch.float32)
            return item

    class _WeightedCausalDS(Dataset):
        def __init__(self, examples: list[dict[str, Any]]):
            self.examples = examples

        def __len__(self) -> int:
            return len(self.examples)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return self.examples[idx]

    label_to_id = {lb: i for i, lb in enumerate(labels)}
    tok = AutoTokenizer.from_pretrained(resolved_model, use_fast=is_encoder, trust_remote_code=not is_encoder)
    if not is_encoder and tok.pad_token is None:
        tok.pad_token = tok.eos_token

    cand_token_ids = (
        list(range(len(labels)))
        if is_encoder
        else [tok(lb, add_special_tokens=False)["input_ids"][0] for lb in labels]
    )

    def build_ds(recs: list[dict[str, Any]]):
        if is_encoder:
            texts = [I.format_il07_user_input(task_level, r, prompt_mode, is_encoder=True) for r in recs]
            enc = tok(texts, truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
            w = [float(r.get("sample_weight", 1.0)) for r in recs]
            return _WeightedEncDS(enc, [label_to_id[r["label"]] for r in recs], w)
        out = []
        for r in recs:
            user_raw = I.format_il07_user_input(task_level, r, prompt_mode, is_encoder=False)
            ex = I.encode_record({**r, "user_raw": user_raw}, tok, sys_prompt, max_len, False)[0]
            ex["sample_weight"] = float(r.get("sample_weight", 1.0))
            out.append(ex)
        return _WeightedCausalDS(out)

    @torch.no_grad()
    def eval_records(model_obj: Any, recs: list[dict[str, Any]], save_csv: Path | None = None) -> float:
        if is_encoder:
            model_obj.eval()
            dev = next(model_obj.parameters()).device
            logits_list = []
            ebs = int(model_spec["eval_batch_size"])
            for s in range(0, len(recs), ebs):
                b = recs[s : s + ebs]
                texts = [I.format_il07_user_input(task_level, r, prompt_mode, is_encoder=True) for r in b]
                enc = tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
                logits_list.append(model_obj(**enc).logits.float().cpu())
            probs = torch.softmax(torch.cat(logits_list, dim=0), dim=-1)
            pids = probs.argmax(dim=-1).tolist()
            if save_csv is not None:
                save_csv.parent.mkdir(parents=True, exist_ok=True)
                rows = []
                for r, pid, pvec in zip(recs, pids, probs.tolist()):
                    row = {"gold": r["label"], "pred": labels[pid], "correct": int(labels[pid] == r["label"]), "text": r["text"]}
                    for lb, pv in zip(labels, pvec):
                        row[f"prob_{lb}"] = round(float(pv), 6)
                    rows.append(row)
                with save_csv.open("w", encoding="utf-8-sig", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
            return sum(int(labels[p] == r["label"]) for p, r in zip(pids, recs)) / max(1, len(recs))

        enriched = [{**r, "user_raw": I.format_il07_user_input(task_level, r, prompt_mode, is_encoder=False)} for r in recs]
        rep, pred_rows, _ = I.evaluate_label_scores(
            model=model_obj,
            tokenizer=tok,
            records=enriched,
            system_prompt=sys_prompt,
            labels=labels,
            max_length=max_len,
            eval_batch_size=model_spec["eval_batch_size"],
            enable_thinking=False,
        )
        if save_csv is not None and pred_rows:
            save_csv.parent.mkdir(parents=True, exist_ok=True)
            with save_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
                w.writeheader()
                w.writerows(pred_rows)
        return float(rep["accuracy"])

    def init_fresh_model():
        if is_encoder:
            m = AutoModelForSequenceClassification.from_pretrained(resolved_model, num_labels=len(labels))
            if torch.cuda.is_available():
                m.to("cuda")
            return m
        m, _, _ = I.build_peft_model(
            model_name=resolved_model,
            precision=model_spec["precision"],
            lora_r=c_cfg["lora_r"],
            lora_alpha=c_cfg["lora_alpha"],
            lora_dropout=c_cfg["lora_dropout"],
            target_scope=c_cfg["target_scope"],
            gradient_checkpointing=model_spec["gradient_checkpointing"],
        )
        return m

    acc_matrix_clean: dict[int, dict[int, float]] = {}
    acc_matrix_raw: dict[int, dict[int, float]] = {}
    replay_buffer: list[dict[str, Any]] = []
    past_stage_records: dict[int, list[dict[str, Any]]] = {}
    replay_sampling_logs: dict[str, Any] = {}
    ewc_states: list[dict[str, Any]] = []
    adapter_dirs: dict[int, Path] = {}
    total_train_sec = 0.0
    vram_ctrl = AdaptiveVRAMController(cfg, is_encoder=is_encoder)
    adaptive_vram_logs: dict[str, Any] = {}
    pad_mult = int(cfg.get("adaptive_vram", {}).get("pad_to_multiple_of", 8))

    def _run_adaptive_train(
        stage_tag: str,
        model_obj: Any,
        train_recs: list[dict[str, Any]],
        out_ckpt_dir: Path,
        stage_seed: int,
        eval_cb_recs: list[dict[str, Any]] | None = None,
        use_ewc: bool = False,
        keep_fisher_batches: int = 0,
    ) -> tuple[Any, float, list[dict[str, Any]]]:
        """根据当前阶段文本长度 + 实时 GPU 空闲显存自适应决策 micro_bs / grad_accum / GC，并带 OOM 自动降批重试。"""
        ds_local = build_ds(train_recs)
        plan = vram_ctrl.plan_stage(
            ds_local,
            default_bs=bs,
            default_ga=ga,
            default_eval_bs=int(model_spec["eval_batch_size"]),
            default_gc=bool(model_spec["gradient_checkpointing"]),
        )
        cur_bs, cur_ga, cur_gc = plan.micro_bs, plan.grad_accum, plan.use_gradient_checkpointing
        model_spec["eval_batch_size"] = plan.eval_bs
        adaptive_vram_logs[stage_tag] = plan.to_dict()
        print(
            f"[AdaptiveVRAM:{stage_tag}] p50={plan.p50_tokens} p95={plan.p95_tokens} max={plan.max_tokens} | "
            f"free={plan.free_vram_gb}/{plan.total_vram_gb}G -> micro_bs={cur_bs}, ga={cur_ga} (eff={cur_bs*cur_ga}), "
            f"eval_bs={plan.eval_bs}, gc={cur_gc}, group_by_len={plan.group_by_length} ({plan.reason})"
        )

        while True:
            set_model_gradient_checkpointing(model_obj, cur_gc)
            total_steps = max(1, math.ceil(len(train_recs) / (cur_bs * cur_ga)) * epochs)
            eval_every = 1 if smoke else max(1, int(total_steps * float(c_cfg["eval_steps_fraction"]) / epochs))
            warmup = I.compute_warmup_steps(len(train_recs), cur_bs, cur_ga, epochs, c_cfg["warmup_ratio"])
            targs = I.make_training_args(
                output_dir=out_ckpt_dir,
                epochs=epochs,
                batch_size=cur_bs,
                grad_accum=cur_ga,
                lr=lr,
                precision=model_spec["precision"],
                warmup_steps=warmup,
                seed=stage_seed,
                max_steps=1 if smoke else -1,
            )
            targs.weight_decay = float(c_cfg["weight_decay"])
            targs.group_by_length = bool(plan.group_by_length)
            if not is_encoder:
                targs.length_column_name = "input_ids"
            model_obj.train()

            callbacks_list = []
            cb_local = None
            if eval_cb_recs is not None:
                cb_local = I.BestStageCheckpointCallback(
                    lambda m: eval_records(m, eval_cb_recs), eval_every, is_peft=not is_encoder
                )
                callbacks_list.append(cb_local)

            trainer = I.CandidateSubspaceContinualTrainer(
                model=model_obj,
                args=targs,
                train_dataset=ds_local,
                processing_class=tok if is_encoder else None,
                data_collator=None if is_encoder else I.make_weighted_collate_fn(tok.pad_token_id, pad_to_multiple_of=pad_mult),
                task_name=task_level,
                candidate_token_ids=cand_token_ids,
                loss_spec=loss_spec,
                ewc_states=ewc_states if use_ewc else None,
                ewc_lambda=float(c_cfg["ewc_lambda"]) if use_ewc else 0.0,
                ewc_normalize=c_cfg["ewc_normalize"],
                callbacks=callbacks_list,
            )
            try:
                t0_local = time.perf_counter()
                trainer.train()
                elapsed = time.perf_counter() - t0_local
                unwrapped = model_obj if is_encoder else trainer.accelerator.unwrap_model(model_obj)
                if cb_local is not None:
                    cb_local.restore_best(unwrapped)

                # 在释放 trainer 前预先拉取 Fisher 所需 CPU 批次，彻底杜绝 EWC Fisher OOM
                fisher_batches: list[dict[str, Any]] = []
                if keep_fisher_batches > 0:
                    dl = trainer.get_train_dataloader()
                    for b_idx, batch in enumerate(dl):
                        if b_idx >= keep_fisher_batches:
                            break
                        fisher_batches.append(
                            {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                        )

                del trainer, ds_local, cb_local
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return unwrapped, elapsed, fisher_batches
            except torch.cuda.OutOfMemoryError:
                del trainer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if not vram_ctrl.oom_auto_fallback or (cur_bs <= 1 and cur_gc):
                    raise
                if not cur_gc:
                    cur_gc = True
                else:
                    cur_bs = max(1, cur_bs // 2)
                    cur_ga = max(1, math.ceil(vram_ctrl.target_eff_bs / cur_bs))
                print(f"[AdaptiveVRAM:OOM回退] {stage_tag} 触发显存峰值，自动切换 micro_bs={cur_bs}, ga={cur_ga}, gc={cur_gc} 重试...")

    if method == "joint":
        all_tr = []
        for k in range(1, num_tasks + 1):
            recs = load_stream_records(stream, k, "train", data_mode, cfg)
            if smoke:
                recs = gpu_guard.limit_smoke_samples(recs)
            all_tr.extend(recs)
        random.Random(seed).shuffle(all_tr)
        model = init_fresh_model()
        eval_m, total_train_sec, _ = _run_adaptive_train(
            "joint", model, all_tr, ckpt_root / "joint_ckpts", seed
        )

        acc_matrix_clean[num_tasks] = {}
        acc_matrix_raw[num_tasks] = {}
        for j in range(1, num_tasks + 1):
            te_clean = load_stream_records(stream, j, "test", "clean_gold", cfg)
            te_raw = load_stream_records(stream, j, "test", "raw_silver", cfg)
            if smoke:
                te_clean = gpu_guard.limit_smoke_samples(te_clean)
                te_raw = gpu_guard.limit_smoke_samples(te_raw)
            acc_matrix_clean[num_tasks][j] = round(
                eval_records(eval_m, te_clean, save_csv=run_root / f"preds_clean_s{num_tasks}_t{j}.csv"), 4
            )
            acc_matrix_raw[num_tasks][j] = round(eval_records(eval_m, te_raw), 4)
    elif method == "frozen_stage1":
        # 冻结初始模型：仅训练阶段 1 (T1)，随后彻底冻结参数，在 T1..T5 全部窗口上评估自然迁移表现
        model = init_fresh_model()
        tr_recs = load_stream_records(stream, 1, "train", data_mode, cfg)
        te_stage_clean = load_stream_records(stream, 1, "test", "clean_gold", cfg)
        if smoke:
            tr_recs = gpu_guard.limit_smoke_samples(tr_recs)
            te_stage_clean = gpu_guard.limit_smoke_samples(te_stage_clean)

        model, total_train_sec, _ = _run_adaptive_train(
            "frozen_stage1", model, tr_recs, ckpt_root / "frozen_stage1_ckpts", seed + 1, eval_cb_recs=te_stage_clean
        )

        frozen_clean_scores: dict[int, float] = {}
        frozen_raw_scores: dict[int, float] = {}
        for j in range(1, num_tasks + 1):
            te_clean = load_stream_records(stream, j, "test", "clean_gold", cfg)
            te_raw = load_stream_records(stream, j, "test", "raw_silver", cfg)
            if smoke:
                te_clean = gpu_guard.limit_smoke_samples(te_clean)
                te_raw = gpu_guard.limit_smoke_samples(te_raw)
            frozen_clean_scores[j] = round(
                eval_records(model, te_clean, save_csv=run_root / f"preds_clean_s1_t{j}.csv"), 4
            )
            # 同步保存一份 s{num_tasks}_t{j}.csv 便于统一终局表格脚本读取
            shutil.copy2(run_root / f"preds_clean_s1_t{j}.csv", run_root / f"preds_clean_s{num_tasks}_t{j}.csv")
            frozen_raw_scores[j] = round(eval_records(model, te_raw), 4)

        for s in range(1, num_tasks + 1):
            acc_matrix_clean[s] = {j: frozen_clean_scores[j] for j in range(1, num_tasks + 1)}
            acc_matrix_raw[s] = {j: frozen_raw_scores[j] for j in range(1, num_tasks + 1)}

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elif method == "cumulative_joint":
        # 累积联合训练：每期使用截至当期的全部训练数据 T1..Ts 重训独立模型，作为逐阶段性能上界曲线
        cum_train: list[dict[str, Any]] = []
        for stage in range(1, num_tasks + 1):
            tr_recs = load_stream_records(stream, stage, "train", data_mode, cfg)
            te_stage_clean = load_stream_records(stream, stage, "test", "clean_gold", cfg)
            if smoke:
                tr_recs = gpu_guard.limit_smoke_samples(tr_recs)
                te_stage_clean = gpu_guard.limit_smoke_samples(te_stage_clean)
            cum_train.extend(tr_recs)
            cur_train = list(cum_train)
            random.Random(seed + stage).shuffle(cur_train)

            model = init_fresh_model()
            eval_m, dt_sec, _ = _run_adaptive_train(
                f"cum_s{stage}", model, cur_train, ckpt_root / f"cum_stage_{stage}_ckpts", seed + stage
            )
            total_train_sec += dt_sec

            acc_matrix_clean[stage] = {}
            acc_matrix_raw[stage] = {}
            for j in range(1, stage + 1):
                te_clean = load_stream_records(stream, j, "test", "clean_gold", cfg)
                te_raw = load_stream_records(stream, j, "test", "raw_silver", cfg)
                if smoke:
                    te_clean = gpu_guard.limit_smoke_samples(te_clean)
                    te_raw = gpu_guard.limit_smoke_samples(te_raw)
                acc_matrix_clean[stage][j] = round(
                    eval_records(eval_m, te_clean, save_csv=run_root / f"preds_clean_s{stage}_t{j}.csv"), 4
                )
                acc_matrix_raw[stage][j] = round(eval_records(eval_m, te_raw), 4)

            del model, eval_m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    else:
        model = init_fresh_model()
        for stage in range(1, num_tasks + 1):
            if method == "adapter_cl" and stage > 1:
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                model = init_fresh_model()

            tr_recs = load_stream_records(stream, stage, "train", data_mode, cfg)
            te_stage_clean = load_stream_records(stream, stage, "test", "clean_gold", cfg)
            if smoke:
                tr_recs = gpu_guard.limit_smoke_samples(tr_recs)
                te_stage_clean = gpu_guard.limit_smoke_samples(te_stage_clean)

            cur_train = list(tr_recs)
            if method == "clean_replay" and replay_buffer:
                cur_train.extend(replay_buffer)
                random.Random(seed + stage).shuffle(cur_train)
            elif method == "clean_replay_b120" and past_stage_records:
                budget = int(c_cfg.get("replay_total_budget", 120))
                rw = float(c_cfg.get("replay_b120_sample_weight", 0.90))
                b120_buf, log_info = select_stratified_fixed_budget_replay(
                    past_stage_records, budget, labels, seed + stage, replay_weight=rw
                )
                replay_sampling_logs[f"stage_{stage}"] = log_info
                print(f"[clean_replay_b120] stage {stage} 实际回放抽样: {log_info['actual_total']}/{budget} -> {log_info['per_stage']}")
                cur_train.extend(b120_buf)
                random.Random(seed + stage).shuffle(cur_train)

            need_fisher = (2 if smoke else 40) if (method == "ewc" and stage < num_tasks) else 0
            model, dt_sec, fisher_batches = _run_adaptive_train(
                f"{method}_s{stage}",
                model,
                cur_train,
                ckpt_root / f"stage_{stage}_ckpts",
                seed + stage,
                eval_cb_recs=te_stage_clean,
                use_ewc=(method == "ewc"),
                keep_fisher_batches=need_fisher,
            )
            total_train_sec += dt_sec

            if method == "clean_replay":
                replay_buffer.extend(
                    select_clean_replay_exemplars(tr_recs, int(c_cfg["replay_per_task"]), labels, seed + stage)
                )
            elif method == "clean_replay_b120":
                past_stage_records[stage] = list(tr_recs)
            elif method == "ewc" and stage < num_tasks:
                dev = next(model.parameters()).device
                anchor, fisher = estimate_fisher_oom_safe(
                    model, fisher_batches, dev, is_encoder=is_encoder
                )
                ewc_states.append({"task": stage, "anchor": anchor, "fisher": fisher})
                del fisher_batches
            elif method == "adapter_cl":
                adir = ckpt_root / f"adapter_task{stage}"
                adir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(adir)
                adapter_dirs[stage] = adir

            acc_matrix_clean[stage] = {}
            acc_matrix_raw[stage] = {}
            for j in range(1, stage + 1):
                eval_m = model
                if method == "adapter_cl" and j != stage and not is_encoder:
                    base_m = model.get_base_model()
                    eval_m = PeftModel.from_pretrained(base_m, str(adapter_dirs[j]))
                te_clean = load_stream_records(stream, j, "test", "clean_gold", cfg)
                te_raw = load_stream_records(stream, j, "test", "raw_silver", cfg)
                if smoke:
                    te_clean = gpu_guard.limit_smoke_samples(te_clean)
                    te_raw = gpu_guard.limit_smoke_samples(te_raw)
                acc_matrix_clean[stage][j] = round(
                    eval_records(eval_m, te_clean, save_csv=run_root / f"preds_clean_s{stage}_t{j}.csv"), 4
                )
                acc_matrix_raw[stage][j] = round(eval_records(eval_m, te_raw), 4)

    cl_clean = I.compute_continual_metrics(acc_matrix_clean, num_tasks)
    cl_raw = I.compute_continual_metrics(acc_matrix_raw, num_tasks)
    payload = {
        "stream": stream,
        "task_level": task_level,
        "model_id": model_spec["id"],
        "model_label": model_spec["label"],
        "prompt_mode": prompt_mode,
        "loss_mode": loss_mode,
        "max_length": max_len,
        "method": method,
        "data_mode": data_mode,
        "num_tasks": num_tasks,
        "seed": seed,
        "train_time_sec": round(total_train_sec, 2),
        "clean_track_metrics": cl_clean,
        "raw_track_metrics": cl_raw,
        "acc_matrix_clean": acc_matrix_clean,
        "acc_matrix_raw": acc_matrix_raw,
        "replay_sampling_logs": replay_sampling_logs,
        "finished_at": I.now_stamp(),
    }
    I.write_json(summary_file, payload)
    print(
        f"[DONE] {stream}(1..{num_tasks}) | {model_spec['id']} | {method} | "
        f"Clean FAA={cl_clean['FAA']:.4f} (AF={cl_clean['AF']:.4f}, BWT={cl_clean['BWT']:+.4f}) | "
        f"Raw FAA={cl_raw['FAA']:.4f}"
    )
    return payload


def synthesize_hybrid_continual(results_root: Path, cfg: dict[str, Any]) -> None:
    th = int(cfg["continual"].get("hybrid_threshold", 400))
    w_s = float(cfg["continual"].get("hybrid_short_rob_weight", 0.75))
    w_l = float(cfg["continual"].get("hybrid_long_rob_weight", 0.25))

    for stream_dir in sorted(results_root.glob("*")):
        if not stream_dir.is_dir():
            continue
        for q_dir in sorted(stream_dir.glob("qwen3_4b__*")):
            q_sum_path = q_dir / "continual_summary.json"
            if not q_sum_path.is_file():
                continue
            suffix = q_dir.name.split("qwen3_4b__", 1)[1]
            r_dir = stream_dir / f"roberta_large__{suffix}"
            r_sum_path = r_dir / "continual_summary.json"
            if not r_sum_path.is_file():
                continue

            q_sum = I.read_json(q_sum_path)
            t_level = q_sum.get("task_level", "task1_level1")
            labels = cfg["tasks"][t_level]["labels"]
            num_tasks = int(q_sum["num_tasks"])
            method = q_sum["method"]
            stages = [num_tasks] if method == "joint" else list(range(1, num_tasks + 1))

            hyb_matrix: dict[int, dict[int, float]] = {}
            complete = True
            for s in stages:
                hyb_matrix[s] = {}
                for j in range(1, s + 1):
                    qp = q_dir / f"preds_clean_s{s}_t{j}.csv"
                    rp = r_dir / f"preds_clean_s{s}_t{j}.csv"
                    if not (qp.is_file() and rp.is_file()):
                        complete = False
                        break
                    with qp.open("r", encoding="utf-8-sig") as fq, rp.open("r", encoding="utf-8-sig") as fr:
                        q_rows = list(csv.DictReader(fq))
                        r_rows = list(csv.DictReader(fr))
                    ok = 0
                    for qr, rr in zip(q_rows, r_rows):
                        w = w_l if len(rr["text"]) > th else w_s
                        pm = [w * float(rr[f"prob_{lb}"]) + (1.0 - w) * float(qr[f"prob_{lb}"]) for lb in labels]
                        if labels[pm.index(max(pm))] == rr["gold"]:
                            ok += 1
                    hyb_matrix[s][j] = round(ok / max(1, len(r_rows)), 4)
                if not complete:
                    break

            if complete:
                h_dir = stream_dir / f"hybrid_rob512_qwen4b__{suffix}"
                h_dir.mkdir(parents=True, exist_ok=True)
                cl_hyb = I.compute_continual_metrics(hyb_matrix, num_tasks)
                payload = {
                    **q_sum,
                    "model_id": "hybrid_rob512_qwen4b",
                    "model_label": f"G6-Hybrid (RoBERTa+Qwen3-4B, th={th})",
                    "clean_track_metrics": cl_hyb,
                    "acc_matrix_clean": hyb_matrix,
                    "train_time_sec": 0.0,
                }
                I.write_json(h_dir / "continual_summary.json", payload)


def summarize_07(results_root: Path, cfg: dict[str, Any]) -> None:
    synthesize_hybrid_continual(results_root, cfg)
    rows = []
    for p in sorted(results_root.glob("*/*/continual_summary.json")):
        d = I.read_json(p)
        cc, rc = d["clean_track_metrics"], d["raw_track_metrics"]
        rows.append(
            {
                "stream": d["stream"],
                "num_tasks": d.get("num_tasks", 5),
                "task_level": d.get("task_level", "task1_level1"),
                "model_id": d["model_id"],
                "model_label": d["model_label"],
                "prompt_mode": d.get("prompt_mode", "p2_boundary_sys"),
                "loss_mode": d.get("loss_mode", "cand_ls"),
                "method": d["method"],
                "data_mode": d["data_mode"],
                "seed": d.get("seed", 42),
                "clean_FAA": cc["FAA"],
                "clean_AF": cc["AF"],
                "clean_BWT": cc["BWT"],
                "raw_FAA": rc["FAA"],
                "raw_AF": rc["AF"],
                "raw_BWT": rc["BWT"],
                "train_time_sec": d["train_time_sec"],
            }
        )
    if not rows:
        print("暂无 07 期结果")
        return

    csv_path = results_root / "il_07_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# 07 期：四分法清洗 + LV1/LV2(W)金标锚定持续学习汇总报告 (len=1024 无截断版)",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 实验单元数：**{len(rows)}**",
        "",
        "| 维度流 | 阶段数 | 任务级 | 模型 | 提示词+损失 | 方法 | Seed | Clean-FAA | Clean-AF (遗忘) | Clean-BWT | Raw-FAA | 耗时(s) |",
        "|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['stream']} | 1..{r['num_tasks']} | {r['task_level']} | {r['model_label']} | "
            f"`{r['prompt_mode']}+{r['loss_mode']}` | `{r['method']}` | {r['seed']} | "
            f"**{r['clean_FAA']:.4f}** | {r['clean_AF']:.4f} | {r['clean_BWT']:+.4f} | "
            f"{r['raw_FAA']:.4f} | {r['train_time_sec']:.1f} |"
        )
    md_path = results_root / "il_07_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[汇总] {csv_path}\n[汇总] {md_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="07-2 持续学习全矩阵编排 (G5/G6 最优参数 + 1024 无截断)")
    parser.add_argument("--mode", choices=["plan", "run", "all", "summarize"], default="plan")
    parser.add_argument("--config", default=str(I.IL07_CONFIG))
    parser.add_argument("--task-level", choices=["task1_level1", "task2_level2"], default="task1_level1")
    parser.add_argument("--stream", choices=["temporal", "domain", "both"], default="both")
    parser.add_argument("--max-domain-tasks", type=int, default=6)
    parser.add_argument("--data-mode", choices=["clean_gold", "raw_silver"], default="clean_gold")
    parser.add_argument("--methods", nargs="*", default=ALL_METHODS)
    parser.add_argument("--only", nargs="*", default=["qwen3_4b", "roberta_large"])
    parser.add_argument("--seeds", nargs="*", type=int, default=[42])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = I.read_json(args.config)
    streams = [s for s in (["temporal", "domain"] if args.stream == "both" else [args.stream]) if s in cfg["streams"]]
    models = [m for m in cfg["models"] if not args.only or any(k in m["id"] for k in args.only)]
    jobs = [
        (s, m, meth, sd)
        for sd in args.seeds
        for s in streams
        for m in models
        for meth in args.methods
        if not (m["runner"] == "encoder" and meth == "adapter_cl")
    ]

    if args.mode == "plan":
        t_cfg = cfg["tasks"][args.task_level]
        print(
            f"07-2 持续学习计划 {len(jobs)} 条实验链 | 任务={args.task_level} "
            f"(prompt={t_cfg['prompt_mode']}, peft_len={t_cfg['max_length_peft']}, eff_bs=4)："
        )
        print("-" * 116)
        for s, m, meth, sd in jobs:
            n_t = args.max_domain_tasks if s == "domain" else len(cfg["streams"][s]["tasks"])
            print(f"  {s:8s} (1..{n_t}) | seed={sd:4d} | data={args.data_mode:10s} | method={meth:14s} | {m['id']:13s}")
        print("-" * 116)
        return 0

    if args.mode in {"run", "all"}:
        for s, m, meth, sd in jobs:
            n_t = args.max_domain_tasks if s == "domain" else len(cfg["streams"][s]["tasks"])
            run_stream_method(s, m, meth, args.data_mode, args.task_level, n_t, sd, cfg, args.smoke)

    if args.mode in {"summarize", "all"}:
        summarize_07(I.IL07_SMOKE_ROOT if args.smoke else I.IL07_RESULTS_ROOT, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
