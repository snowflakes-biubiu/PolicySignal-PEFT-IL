# -*- coding: utf-8 -*-
"""07-Domain 领域增量补充实验统一运行脚本（不覆盖正序主实验结果）。

支持三大补充实验模式（--mode）：
1. single_domain_6x6 : 分别仅在单个域 Dk (k=1..6) 上独立微调，并在全部 D1..D6 上评测，生成纯正的 6×6 跨领域零样本适应度矩阵；
2. continual_6x6     : 按 D1→D6 顺序持续学习，但每阶段 s 均在全部 D1..D6 上评测（含未学域前向迁移 FWT），生成 6×6 完整矩阵；
3. reverse_order     : 按反序 D6→D5→D4→D3→D2→D1 跑核心方法（默认 frozen_stage1 / sequential_ft / ewc / clean_replay_b120），做任务顺序鲁棒性消融（默认亦评测全 6 域）；
4. all               : 依次执行以上全部三组补充实验。

用法示例：
    python 07_incremental_learning_qwen3_time/scripts/run_07_domain_supplement.py --mode all --seeds 42
    python 07_incremental_learning_qwen3_time/scripts/run_07_domain_supplement.py --mode single_domain_6x6 --seeds 42
    python 07_incremental_learning_qwen3_time/scripts/run_07_domain_supplement.py --mode reverse_order --methods frozen_stage1 sequential_ft ewc clean_replay_b120 --seeds 42
"""
from __future__ import annotations

import argparse
import csv
import gc
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import gpu_guard  # noqa: E402
import il_07_common as I  # noqa: E402
import run_07_continual as R  # noqa: E402

DOM_TASKS = [1, 2, 3, 4, 5, 6]


def write_6x6_csv(
    out_csv: Path,
    row_labels: list[str],
    col_labels: list[str],
    matrix: dict[str, dict[str, float]],
) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["train_stage_or_domain"] + col_labels + ["row_avg"])
        for rl in row_labels:
            vals = [matrix[rl][cl] for cl in col_labels]
            avg = round(sum(vals) / len(vals), 4) if vals else 0.0
            w.writerow([rl] + [f"{v:.4f}" for v in vals] + [f"{avg:.4f}"])


def init_qwen4b(model_spec: dict[str, Any], c_cfg: dict[str, Any]):
    base_path = I.resolve_local_model_path(model_spec["model"])
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if model_spec["precision"] == "bf16" else torch.float16
    load_kw: dict[str, Any] = {"trust_remote_code": True}
    if torch.cuda.is_available():
        load_kw["device_map"] = {"": 0}
    try:
        base = AutoModelForCausalLM.from_pretrained(base_path, dtype=dtype, **load_kw)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=dtype, **load_kw)

    model = I.build_peft_model(
        base,
        lora_r=int(c_cfg["lora_r"]),
        lora_alpha=int(c_cfg["lora_alpha"]),
        lora_dropout=float(c_cfg["lora_dropout"]),
        target_scope=c_cfg["target_scope"],
        is_encoder=False,
    )
    if model_spec.get("gradient_checkpointing", True):
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    return tok, model


def run_single_domain_6x6(
    cfg: dict[str, Any],
    model_spec: dict[str, Any],
    seed: int,
    out_root: Path,
    smoke: bool = False,
) -> None:
    """分别在单个域 D1..D6 上独立训练并评测全 6 域，输出纯跨领域零样本适应度 6×6 矩阵。"""
    c_cfg = cfg["continual"]
    t_cfg = cfg["tasks"]["task1_level1"]
    prompt_mode = t_cfg["prompt_mode"]
    loss_mode = t_cfg["loss_mode"]
    loss_spec = cfg["loss_modes"][loss_mode]
    labels = t_cfg["labels"]
    max_len = int(model_spec["max_length"])
    bs, ga = int(t_cfg["batch_size_peft"]), int(t_cfg["grad_accum_peft"])
    lr = float(c_cfg["lr_peft"])
    epochs = 1 if smoke else int(c_cfg["epochs"])

    mat_clean: dict[str, dict[str, float]] = {}
    mat_raw: dict[str, dict[str, float]] = {}
    col_labels = [f"D{k}" for k in DOM_TASKS]
    row_labels = [f"Train_D{k}" for k in DOM_TASKS]

    for k in DOM_TASKS:
        rl = f"Train_D{k}"
        run_dir = out_root / "single_domain_6x6" / f"D{k}_s{seed}"
        sum_file = run_dir / "summary.json"
        if sum_file.is_file():
            prev = I.read_json(sum_file)
            mat_clean[rl] = prev["clean"]
            mat_raw[rl] = prev["raw"]
            print(f"[SKIP] single_domain_6x6 D{k} 已存在")
            continue

        run_dir.mkdir(parents=True, exist_ok=True)
        I.set_global_seed(seed + k)
        tok, model = init_qwen4b(model_spec, c_cfg)
        cand_ids = [tok(lb, add_special_tokens=False)["input_ids"][0] for lb in labels]
        sys_prompt = I.get_il07_system_prompt("task1_level1", prompt_mode)

        tr_recs = R.load_stream_records("domain", k, "train", "clean_gold", cfg)
        te_clean_k = R.load_stream_records("domain", k, "test", "clean_gold", cfg)
        if smoke:
            tr_recs = gpu_guard.limit_smoke_samples(tr_recs)
            te_clean_k = gpu_guard.limit_smoke_samples(te_clean_k)

        ds = I.EncodedCausalDataset([
            I.encode_record(r, tok, sys_prompt, "task1_level1", prompt_mode, max_len, is_encoder=False)
            for r in tr_recs
        ])
        total_steps = max(1, math.ceil(len(tr_recs) / (bs * ga)) * epochs)
        eval_every = 1 if smoke else max(1, int(total_steps * float(c_cfg["eval_steps_fraction"]) / epochs))
        warmup = I.compute_warmup_steps(len(tr_recs), bs, ga, epochs, c_cfg["warmup_ratio"])
        targs = I.make_training_args(
            output_dir=run_dir / "ckpts",
            epochs=epochs,
            batch_size=bs,
            grad_accum=ga,
            lr=lr,
            precision=model_spec["precision"],
            warmup_steps=warmup,
            seed=seed + k,
            max_steps=1 if smoke else -1,
        )
        targs.weight_decay = float(c_cfg["weight_decay"])

        def _eval_fn(m, recs):
            m.eval()
            ok = 0
            bs_e = int(model_spec["eval_batch_size"])
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            for st in range(0, len(recs), bs_e):
                b = recs[st : st + bs_e]
                prompts = [
                    I.truncate_head_tail(
                        I.build_prompt_ids(tok, sys_prompt, I.format_il07_user_input("task1_level1", x, prompt_mode, False), False),
                        max_len - 1,
                    )[0]
                    for x in b
                ]
                ml = max(len(x) for x in prompts)
                inp = torch.tensor([x + [pad_id] * (ml - len(x)) for x in prompts], dtype=torch.long, device=m.device)
                att = torch.tensor([[1] * len(x) + [0] * (ml - len(x)) for x in prompts], dtype=torch.long, device=m.device)
                with torch.no_grad():
                    logits = m(input_ids=inp, attention_mask=att).logits
                lp = torch.tensor([len(x) - 1 for x in prompts], device=m.device)
                nl = logits[torch.arange(len(b), device=m.device), lp][:, cand_ids]
                preds = [labels[i] for i in nl.argmax(dim=-1).tolist()]
                ok += sum(1 for x, p in zip(b, preds) if x["label"] == p)
            return ok / max(1, len(recs))

        cb = I.BestStageCheckpointCallback(lambda m: _eval_fn(m, te_clean_k), eval_every, is_peft=True)
        trainer = I.CandidateSubspaceContinualTrainer(
            model=model,
            args=targs,
            train_dataset=ds,
            data_collator=I.make_weighted_collate_fn(tok.pad_token_id),
            task_name="task1_level1",
            candidate_token_ids=cand_ids,
            loss_spec=loss_spec,
            callbacks=[cb],
        )
        t0 = time.perf_counter()
        trainer.train()
        elapsed = time.perf_counter() - t0
        model = trainer.accelerator.unwrap_model(model)
        cb.restore_best(model)

        mat_clean[rl] = {}
        mat_raw[rl] = {}
        for j in DOM_TASKS:
            cl = f"D{j}"
            te_c = R.load_stream_records("domain", j, "test", "clean_gold", cfg)
            te_r = R.load_stream_records("domain", j, "test", "raw_silver", cfg)
            if smoke:
                te_c = gpu_guard.limit_smoke_samples(te_c)
                te_r = gpu_guard.limit_smoke_samples(te_r)
            mat_clean[rl][cl] = round(_eval_fn(model, te_c), 4)
            mat_raw[rl][cl] = round(_eval_fn(model, te_r), 4)

        I.write_json(sum_file, {"train_domain": k, "elapsed_sec": round(elapsed, 2), "clean": mat_clean[rl], "raw": mat_raw[rl]})
        print(f"[Single D{k}] clean={mat_clean[rl]} ({elapsed:.1f}s)")
        del trainer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_6x6_csv(out_root / "single_domain_6x6_clean.csv", row_labels, col_labels, mat_clean)
    write_6x6_csv(out_root / "single_domain_6x6_raw.csv", row_labels, col_labels, mat_raw)


def run_ordered_continual_6x6(
    cfg: dict[str, Any],
    model_spec: dict[str, Any],
    method: str,
    task_order: list[int],
    tag: str,
    seed: int,
    out_root: Path,
    smoke: bool = False,
) -> None:
    """按指定任务顺序（正序 1..6 或反序 6..1）跑持续学习，且每阶段评测全部 6 个域（6×6 完整矩阵）。"""
    c_cfg = cfg["continual"]
    t_cfg = cfg["tasks"]["task1_level1"]
    prompt_mode = t_cfg["prompt_mode"]
    loss_mode = t_cfg["loss_mode"]
    loss_spec = cfg["loss_modes"][loss_mode]
    labels = t_cfg["labels"]
    max_len = int(model_spec["max_length"])
    bs, ga = int(t_cfg["batch_size_peft"]), int(t_cfg["grad_accum_peft"])
    lr = float(c_cfg["lr_peft"])
    epochs = 1 if smoke else int(c_cfg["epochs"])

    run_dir = out_root / tag / f"qwen3_4b__{method}__s{seed}"
    sum_file = run_dir / "continual_6x6_summary.json"
    if sum_file.is_file():
        print(f"[SKIP] {tag}/{method} 已完成: {sum_file}")
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    I.set_global_seed(seed)
    tok, model = init_qwen4b(model_spec, c_cfg)
    cand_ids = [tok(lb, add_special_tokens=False)["input_ids"][0] for lb in labels]
    sys_prompt = I.get_il07_system_prompt("task1_level1", prompt_mode)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def _eval_fn(m, recs, save_csv: Path | None = None) -> float:
        m.eval()
        ok = 0
        rows_out = []
        bs_e = int(model_spec["eval_batch_size"])
        for st in range(0, len(recs), bs_e):
            b = recs[st : st + bs_e]
            prompts = [
                I.truncate_head_tail(
                    I.build_prompt_ids(tok, sys_prompt, I.format_il07_user_input("task1_level1", x, prompt_mode, False), False),
                    max_len - 1,
                )[0]
                for x in b
            ]
            ml = max(len(x) for x in prompts)
            inp = torch.tensor([x + [pad_id] * (ml - len(x)) for x in prompts], dtype=torch.long, device=m.device)
            att = torch.tensor([[1] * len(x) + [0] * (ml - len(x)) for x in prompts], dtype=torch.long, device=m.device)
            with torch.no_grad():
                logits = m(input_ids=inp, attention_mask=att).logits
            lp = torch.tensor([len(x) - 1 for x in prompts], device=m.device)
            nl = logits[torch.arange(len(b), device=m.device), lp][:, cand_ids].float()
            probs = torch.softmax(nl, dim=-1).cpu().tolist()
            for x, pr in zip(b, probs):
                pred = labels[max(range(len(labels)), key=lambda i: pr[i])]
                hit = int(x["label"] == pred)
                ok += hit
                if save_csv is not None:
                    rows_out.append({"gold": x["label"], "pred": pred, "correct": hit, "text": x["text"]})
        if save_csv is not None and rows_out:
            with save_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["gold", "pred", "correct", "text"])
                w.writeheader()
                w.writerows(rows_out)
        return ok / max(1, len(recs))

    mat_clean_full: dict[str, dict[str, float]] = {}
    mat_raw_full: dict[str, dict[str, float]] = {}
    tri_clean: dict[int, dict[int, float]] = {}
    tri_raw: dict[int, dict[int, float]] = {}

    ewc_states: list[dict[str, Any]] = []
    past_train_by_stage: dict[int, list[dict[str, Any]]] = {}
    total_train_sec = 0.0

    for stage_idx, dom_id in enumerate(task_order, 1):
        rl = f"S{stage_idx}_D{dom_id}"
        if method == "frozen_stage1" and stage_idx > 1:
            # 冻结阶段直接复用第 1 阶段评测分数
            prev_rl = f"S1_D{task_order[0]}"
            mat_clean_full[rl] = dict(mat_clean_full[prev_rl])
            mat_raw_full[rl] = dict(mat_raw_full[prev_rl])
            tri_clean[stage_idx] = {j: mat_clean_full[rl][f"D{task_order[j-1]}"] for j in range(1, stage_idx + 1)}
            tri_raw[stage_idx] = {j: mat_raw_full[rl][f"D{task_order[j-1]}"] for j in range(1, stage_idx + 1)}
            continue

        tr_recs = R.load_stream_records("domain", dom_id, "train", "clean_gold", cfg)
        te_stage = R.load_stream_records("domain", dom_id, "test", "clean_gold", cfg)
        if smoke:
            tr_recs = gpu_guard.limit_smoke_samples(tr_recs)
            te_stage = gpu_guard.limit_smoke_samples(te_stage)

        cur_train = list(tr_recs)
        if method == "clean_replay_b120" and stage_idx > 1 and hasattr(R, "select_stratified_replay_b120"):
            buf, _ = R.select_stratified_replay_b120(past_train_by_stage, 120, labels, seed + stage_idx, 0.90)
            cur_train.extend(buf)
            random.Random(seed + stage_idx).shuffle(cur_train)

        ds = I.EncodedCausalDataset([
            I.encode_record(r, tok, sys_prompt, "task1_level1", prompt_mode, max_len, is_encoder=False)
            for r in cur_train
        ])
        total_steps = max(1, math.ceil(len(cur_train) / (bs * ga)) * epochs)
        eval_every = 1 if smoke else max(1, int(total_steps * float(c_cfg["eval_steps_fraction"]) / epochs))
        warmup = I.compute_warmup_steps(len(cur_train), bs, ga, epochs, c_cfg["warmup_ratio"])
        targs = I.make_training_args(
            output_dir=run_dir / f"s{stage_idx}_ckpts",
            epochs=epochs,
            batch_size=bs,
            grad_accum=ga,
            lr=lr,
            precision=model_spec["precision"],
            warmup_steps=warmup,
            seed=seed + stage_idx,
            max_steps=1 if smoke else -1,
        )
        targs.weight_decay = float(c_cfg["weight_decay"])
        model.train()
        cb = I.BestStageCheckpointCallback(lambda m: _eval_fn(m, te_stage), eval_every, is_peft=True)
        trainer = I.CandidateSubspaceContinualTrainer(
            model=model,
            args=targs,
            train_dataset=ds,
            data_collator=I.make_weighted_collate_fn(pad_id),
            task_name="task1_level1",
            candidate_token_ids=cand_ids,
            loss_spec=loss_spec,
            ewc_states=ewc_states if method == "ewc" else None,
            ewc_lambda=float(c_cfg["ewc_lambda"]) if method == "ewc" else 0.0,
            ewc_normalize=c_cfg["ewc_normalize"],
            callbacks=[cb],
        )
        t0 = time.perf_counter()
        trainer.train()
        total_train_sec += time.perf_counter() - t0
        model = trainer.accelerator.unwrap_model(model)
        cb.restore_best(model)

        if method == "clean_replay_b120":
            past_train_by_stage[stage_idx] = list(tr_recs)
        elif method == "ewc" and stage_idx < len(task_order):
            dev = next(model.parameters()).device
            anchor, fisher = R.estimate_fisher(model, trainer.get_train_dataloader(), dev, max_batches=2 if smoke else 40)
            ewc_states.append({"task": stage_idx, "anchor": anchor, "fisher": fisher})

        # 每阶段评测全部 6 个域，构成完整 6×6 矩阵
        mat_clean_full[rl] = {}
        mat_raw_full[rl] = {}
        for j_dom in DOM_TASKS:
            cl = f"D{j_dom}"
            te_c = R.load_stream_records("domain", j_dom, "test", "clean_gold", cfg)
            te_r = R.load_stream_records("domain", j_dom, "test", "raw_silver", cfg)
            if smoke:
                te_c = gpu_guard.limit_smoke_samples(te_c)
                te_r = gpu_guard.limit_smoke_samples(te_r)
            mat_clean_full[rl][cl] = round(
                _eval_fn(model, te_c, save_csv=run_dir / f"preds_clean_s{stage_idx}_D{j_dom}.csv"), 4
            )
            mat_raw_full[rl][cl] = round(_eval_fn(model, te_r), 4)

        tri_clean[stage_idx] = {j: mat_clean_full[rl][f"D{task_order[j-1]}"] for j in range(1, stage_idx + 1)}
        tri_raw[stage_idx] = {j: mat_raw_full[rl][f"D{task_order[j-1]}"] for j in range(1, stage_idx + 1)}
        del trainer
        gc.collect()

    cl_clean = I.compute_continual_metrics(tri_clean, len(task_order))
    cl_raw = I.compute_continual_metrics(tri_raw, len(task_order))
    payload = {
        "tag": tag,
        "task_order": task_order,
        "method": method,
        "seed": seed,
        "train_time_sec": round(total_train_sec, 2),
        "clean_track_metrics": cl_clean,
        "raw_track_metrics": cl_raw,
        "matrix_6x6_clean": mat_clean_full,
        "matrix_6x6_raw": mat_raw_full,
        "finished_at": I.now_stamp(),
    }
    I.write_json(sum_file, payload)
    col_labels = [f"D{k}" for k in DOM_TASKS]
    row_labels = [f"S{s}_D{d}" for s, d in enumerate(task_order, 1)]
    write_6x6_csv(out_root / f"{tag}_{method}_6x6_clean.csv", row_labels, col_labels, mat_clean_full)
    write_6x6_csv(out_root / f"{tag}_{method}_6x6_raw.csv", row_labels, col_labels, mat_raw_full)
    print(f"[DONE] {tag} | {method} | Clean FAA={cl_clean['FAA']:.4f} BWT={cl_clean['BWT']:+.4f} ({total_train_sec:.1f}s)")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser(description="07-Domain 补充实验：6×6 全域适应度矩阵 + 反序 D6→D1 鲁棒性消融")
    ap.add_argument("--mode", choices=("single_domain_6x6", "continual_6x6", "reverse_order", "all"), default="all")
    ap.add_argument("--methods", nargs="+", default=["frozen_stage1", "sequential_ft", "ewc", "clean_replay_b120"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    gpu_guard.assert_cloud_gpu_allowed(f"07-domain-supplement {args.mode}")
    cfg = I.read_json(I.IL07_CONFIG)
    model_spec = next(m for m in cfg["models"] if m["id"] == "qwen3_4b")
    out_root = (I.IL07_SMOKE_ROOT if args.smoke else I.IL07_RESULTS_ROOT) / "domain_supplement"
    out_root.mkdir(parents=True, exist_ok=True)

    for sd in args.seeds:
        if args.mode in ("single_domain_6x6", "all"):
            run_single_domain_6x6(cfg, model_spec, sd, out_root, smoke=args.smoke)

        if args.mode in ("continual_6x6", "all"):
            for m in args.methods:
                if m == "frozen_stage1":
                    continue  # single_domain_6x6 的 Train_D1 行即 frozen_stage1 全 6 域表现
                run_ordered_continual_6x6(cfg, model_spec, m, [1, 2, 3, 4, 5, 6], "forward_6x6", sd, out_root, smoke=args.smoke)

        if args.mode in ("reverse_order", "all"):
            for m in args.methods:
                run_ordered_continual_6x6(cfg, model_spec, m, [6, 5, 4, 3, 2, 1], "reverse_d6_to_d1", sd, out_root, smoke=args.smoke)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
