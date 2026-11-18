# -*- coding: utf-8 -*-
"""07-1 四分法双师清洗 + Top-2 模糊剔除 + 原语料替补补齐 + LV1/LV2(W) 均衡金标锚定 + 五类占比报告 (v2.3)。"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = SCRIPTS_DIR.parents[1]
_G1G2_SCRIPTS = _PROJECT_ROOT / "06_generation_scale_benchmark_G1_G2" / "scripts"
for _p in (SCRIPTS_DIR, _G1G2_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import gpu_guard  # noqa: E402
import il_07_common as I  # noqa: E402

MANIFEST_FIELDS = [
    "task",
    "split",
    "label",
    "label_source",
    "sample_weight",
    "DocumentID",
    "year",
    "DocumentKey",
    "domain",
    "text_len",
]

REVIEW_FIELDS = [
    "review_id",
    "stream",
    "task",
    "split",
    "orig_R1",
    "pred_roberta",
    "rob_p1",
    "rob_p2",
    "pred_qwen",
    "qwen_p1",
    "qwen_p2",
    "manual_label",
    "DocumentID",
    "year",
    "Title",
    "text",
]


def find_corpus() -> Path | None:
    filename = "CN_DOCS_FINAL_complete.parquet"
    candidates = [
        Path("/root/autodl-tmp/hf_models/hub/datasets--Baron-Sun--CAPC-CG_V1.0/snapshots/local/data") / filename,
        I.PROJECT_ROOT / "assets" / "shared" / "datasets" / "raw" / "CAPC-CG_V1.0" / "data" / filename,
    ]
    try:
        candidates.insert(0, I.preprocess.find_snapshot() / "data" / filename)
    except Exception:
        pass
    return next((p for p in candidates if p.is_file()), None)


def load_title_domain_map() -> dict[str, str]:
    candidates = [
        I.PROJECT_ROOT / "assets" / "05_incremental_learning_domain" / "data" / "domain_v14" / "title_domain_labels_v14.jsonl",
        I.PROJECT_ROOT / "assets" / "05_incremental_learning_time" / "data" / "domain_v14" / "title_domain_labels_v14.jsonl",
        I.PROJECT_ROOT / "05_incremental_learning_domain" / "data" / "domain_v14" / "title_domain_labels_v14.jsonl",
    ]
    mapping: dict[str, str] = {}
    for path in candidates:
        if not path.is_file():
            continue
        for r in I.read_jsonl(path):
            if "error" in r:
                continue
            tk = r.get("title_key") or I.title_key(r.get("Title", ""))
            dom = r.get("domain")
            if dom:
                mapping[tk] = dom
        break
    return mapping


def load_stage05_stream(
    stream_key: str, cfg: dict[str, Any], max_tasks: int | None = None
) -> dict[tuple[int, str], list[dict[str, Any]]]:
    spec = cfg["streams"][stream_key]
    base_dir = I.PROJECT_ROOT / spec["stage05_dir"]
    if not base_dir.is_dir():
        alt_dir = I.PROJECT_ROOT / "assets" / spec["stage05_dir"]
        if alt_dir.is_dir():
            base_dir = alt_dir

    data: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for k_str, tinfo in spec["tasks"].items():
        k = int(k_str)
        if max_tasks is not None and k > max_tasks:
            continue
        stem = tinfo["name"]
        for split in ("train", "test"):
            p = base_dir / f"{stem}_{split}.jsonl"
            if not p.is_file():
                raise FileNotFoundError(f"未找到 05 期基础数据文件: {p}")
            data[(k, split)] = I.read_jsonl(p)
    return data


def load_manual_adjudications(csv_paths: list[str] | None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for p_str in csv_paths or []:
        p = Path(p_str)
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                lb = str(row.get("manual_label") or "").strip().upper()
                if lb in {"W", "R", "N"} and row.get("text"):
                    mapping[I.text_key_strong(row["text"])] = lb
    if mapping:
        print(f"[人工裁决] 已加载 {len(mapping)} 条人工确认标签")
    return mapping


def build_combined_gold_pools(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ga_cfg = cfg.get("gold_anchoring", {})
    l1_tr = [{**r, "gold_origin": "level1"} for r in I.preprocess.load_split("task1_level1", "train")]
    l1_val = [{**r, "gold_origin": "level1"} for r in I.preprocess.load_split("task1_level1", "validation")]

    if not ga_cfg.get("include_level2_as_W", True):
        return l1_tr, l1_val

    l2_tr = [
        {**r, "label": "W", "level2_gold_label": r["label"], "gold_origin": "level2_W"}
        for r in I.preprocess.load_split("task2_level2", "train")
    ]
    l2_val = [
        {**r, "label": "W", "level2_gold_label": r["label"], "gold_origin": "level2_W"}
        for r in I.preprocess.load_split("task2_level2", "validation")
    ]

    def dedup_merge(primary: list[dict[str, Any]], extra: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for r in primary + extra:
            tk = I.text_key_strong(r["text"])
            if tk in seen:
                continue
            seen.add(tk)
            out.append(r)
        return out

    merged_tr = dedup_merge(l1_tr, l2_tr)
    tr_keys = {I.text_key_strong(r["text"]) for r in merged_tr}
    merged_val = [r for r in dedup_merge(l1_val, l2_val) if I.text_key_strong(r["text"]) not in tr_keys]
    print(
        f"[金标并池] LV1+LV2(W) 去重后 train={len(merged_tr)} 条 {dict(Counter(r['label'] for r in merged_tr))}, "
        f"val={len(merged_val)} 条 {dict(Counter(r['label'] for r in merged_val))}"
    )
    return merged_tr, merged_val


def scan_corpus_length_and_pools(
    corpus_path: Path | None,
    title_domain_map: dict[str, str],
    exclude_tkeys: set[str],
    cfg: dict[str, Any],
    max_long_per_bucket: int = 120,
    max_refill_per_bucket: int = 400,
) -> tuple[
    dict[str, Any],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
]:
    """全片扫描原语料：
    1. 统计各时期/领域真实长度分布；
    2. 回捞 len >= 768 长文本候选池；
    3. 同步回捞 20 <= len < 768 常规替补池（用于在 Top-2 模糊剔除与分歧导出后补齐每阶段配额）。
    """
    lb_cfg = cfg.get("length_backfill", {})
    long_min = int(lb_cfg.get("long_min_chars", 768))
    long_max = int(lb_cfg.get("long_max_chars", 2400))
    valid_labels = set(cfg["tasks"]["task1_level1"]["labels"])

    era_stats: dict[str, Counter[str]] = defaultdict(Counter)
    dom_stats: dict[str, Counter[str]] = defaultdict(Counter)
    long_era_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    long_dom_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    refill_era_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    refill_dom_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)

    if corpus_path is None or not corpus_path.is_file():
        print("[全片普查] 未找到原始 Parquet 语料，跳过长文本与替补池回捞。")
        return {"era": {}, "domain": {}}, {}, {}, {}, {}

    import pyarrow.parquet as pq

    cols = [
        "DocumentID", "ID", "Paragraph_content", "Title", "IssueDate",
        "IssuingDepartment", "Category", "Validity", "R_1", "R_2",
    ]
    pf = pq.ParquetFile(corpus_path)
    seen_tkeys: set[str] = set(exclude_tkeys)
    long_era_cnt: Counter[tuple[str, str]] = Counter()
    long_dom_cnt: Counter[tuple[str, str]] = Counter()
    refill_era_cnt: Counter[tuple[str, str]] = Counter()
    refill_dom_cnt: Counter[tuple[str, str]] = Counter()

    print(f"[全片普查] 流式扫描语料统计分布并构建长文本池 + 常规替补池 ({corpus_path.name}) ...")
    for batch in pf.iter_batches(batch_size=250_000, columns=cols):
        df = batch.to_pandas()
        df = df[df["R_1"].isin(valid_labels)]
        lens = df["Paragraph_content"].fillna("").astype(str).str.len()
        df = df[lens >= 20]

        for rec in df.to_dict("records"):
            txt = str(rec["Paragraph_content"]).strip()
            tlen = len(txt)
            yr_raw = str(rec.get("IssueDate") or "")[:4]
            if not yr_raw.isdigit():
                continue
            yr = int(yr_raw)
            if not (1949 <= yr <= 2023):
                continue
            era = I.era_of(yr)
            title = str(rec.get("Title") or "")
            dept = str(rec.get("IssuingDepartment") or "")
            dom = I.infer_domain_from_title_or_dept(title, dept, title_domain_map)

            bucket = "ge_768" if tlen >= long_min else ("451_767" if tlen > 450 else "le_450")
            era_stats[era]["total"] += 1
            era_stats[era][bucket] += 1
            if dom:
                dom_stats[dom]["total"] += 1
                dom_stats[dom][bucket] += 1

            if tlen > long_max:
                continue
            tkey = I.text_key_strong(txt)
            if tkey in seen_tkeys:
                continue
            lb = str(rec["R_1"])

            is_long = tlen >= long_min
            if is_long:
                need_e = long_era_cnt[(era, lb)] < max_long_per_bucket
                need_d = dom is not None and long_dom_cnt[(dom, lb)] < max_long_per_bucket
            else:
                need_e = refill_era_cnt[(era, lb)] < max_refill_per_bucket
                need_d = dom is not None and refill_dom_cnt[(dom, lb)] < max_refill_per_bucket

            if not (need_e or need_d):
                continue
            seen_tkeys.add(tkey)
            item = {
                "text": txt,
                "label": lb,
                "label_source": "auto_R1_long_backfill" if is_long else "auto_R1_corpus_refill",
                "level2_auto": str(rec.get("R_2") or ""),
                "DocumentID": str(rec.get("DocumentID") or ""),
                "DocumentKey": [str(rec.get("DocumentID") or ""), str(rec.get("IssueDate") or ""), title],
                "ParagraphID": str(rec.get("ID") or ""),
                "year": yr,
                "era": era,
                "Title": title,
                "IssuingDepartment": dept,
                "Category": str(rec.get("Category") or ""),
                "Validity": str(rec.get("Validity") or ""),
                "period": era,
                "domain": dom,
            }
            if is_long:
                if need_e:
                    long_era_pool[era].append(item)
                    long_era_cnt[(era, lb)] += 1
                if need_d and dom is not None:
                    long_dom_pool[dom].append(item)
                    long_dom_cnt[(dom, lb)] += 1
            else:
                if need_e:
                    refill_era_pool[era].append(item)
                    refill_era_cnt[(era, lb)] += 1
                if need_d and dom is not None:
                    refill_dom_pool[dom].append(item)
                    refill_dom_cnt[(dom, lb)] += 1

    profile = {"era": {}, "domain": {}}
    for k, cnt in sorted(era_stats.items()):
        tot = max(1, cnt["total"])
        profile["era"][k] = {
            "total": cnt["total"],
            "le_450": cnt["le_450"],
            "451_767": cnt["451_767"],
            "ge_768": cnt["ge_768"],
            "ratio_ge_768": round(cnt["ge_768"] / tot, 4),
            "long_candidates": len(long_era_pool.get(k, [])),
            "refill_candidates": len(refill_era_pool.get(k, [])),
        }
    for k, cnt in sorted(dom_stats.items()):
        tot = max(1, cnt["total"])
        profile["domain"][k] = {
            "total": cnt["total"],
            "le_450": cnt["le_450"],
            "451_767": cnt["451_767"],
            "ge_768": cnt["ge_768"],
            "ratio_ge_768": round(cnt["ge_768"] / tot, 4),
            "long_candidates": len(long_dom_pool.get(k, [])),
            "refill_candidates": len(refill_dom_pool.get(k, [])),
        }
    return profile, dict(long_era_pool), dict(long_dom_pool), dict(refill_era_pool), dict(refill_dom_pool)


def backtrace_gold_anchors(
    gold_train: list[dict[str, Any]],
    gold_val: list[dict[str, Any]],
    corpus_path: Path | None,
    title_domain_map: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    norm_to_meta: dict[str, dict[str, Any]] = {}
    target_norms = {I.norm_text(r["text"]) for r in gold_train + gold_val}

    if corpus_path and corpus_path.is_file():
        import pyarrow.parquet as pq

        cols = [
            "DocumentID", "ID", "Paragraph_content", "Title", "IssueDate",
            "IssuingDepartment", "Category", "Validity", "R_2",
        ]
        pf = pq.ParquetFile(corpus_path)
        for batch in pf.iter_batches(batch_size=250_000, columns=cols):
            df = batch.to_pandas()
            df["_norm"] = df["Paragraph_content"].fillna("").astype(str).map(I.norm_text)
            hit = df[df["_norm"].isin(target_norms)]
            for rec in hit.to_dict("records"):
                nt = rec["_norm"]
                if nt not in norm_to_meta:
                    yr_raw = str(rec.get("IssueDate") or "")[:4]
                    yr = int(yr_raw) if yr_raw.isdigit() else 2015
                    yr = max(1949, min(2023, yr))
                    title = str(rec.get("Title") or "")
                    dept = str(rec.get("IssuingDepartment") or "")
                    dom = I.infer_domain_from_title_or_dept(title, dept, title_domain_map)
                    norm_to_meta[nt] = {
                        "DocumentID": str(rec.get("DocumentID") or "gold"),
                        "ParagraphID": str(rec.get("ID") or ""),
                        "Title": title,
                        "IssueDate": str(rec.get("IssueDate") or f"{yr}-01-01"),
                        "year": yr,
                        "era": I.era_of(yr),
                        "IssuingDepartment": dept,
                        "Category": str(rec.get("Category") or ""),
                        "Validity": str(rec.get("Validity") or ""),
                        "level2_auto": str(rec.get("R_2") or ""),
                        "domain": dom,
                    }

    def enrich(records: list[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
        out = []
        for idx, r in enumerate(records):
            nt = I.norm_text(r["text"])
            meta = norm_to_meta.get(nt)
            if meta is None:
                dom = I.infer_domain_from_title_or_dept(r["text"][:60], "", title_domain_map)
                meta = {
                    "DocumentID": f"gold_{split_name}_{idx}",
                    "ParagraphID": f"gold_p_{split_name}_{idx}",
                    "Title": "金标准专家标注段落",
                    "IssueDate": "2015-01-01",
                    "year": 2015,
                    "era": "T5_2013_2023",
                    "IssuingDepartment": "",
                    "Category": "",
                    "Validity": "",
                    "level2_auto": r.get("level2_gold_label", ""),
                    "domain": dom,
                }
            out.append(
                {
                    "text": r["text"],
                    "user_raw": r["user_raw"],
                    "label": r["label"],
                    "gold_origin": r.get("gold_origin", "level1"),
                    "label_source": "human_gold",
                    "sample_weight": 1.0,
                    "level2_auto": r.get("level2_gold_label") or meta["level2_auto"],
                    "DocumentID": meta["DocumentID"],
                    "DocumentKey": [meta["DocumentID"], meta["IssueDate"], meta["Title"]],
                    "ParagraphID": meta["ParagraphID"],
                    "year": meta["year"],
                    "era": meta["era"],
                    "Title": meta["Title"],
                    "IssuingDepartment": meta["IssuingDepartment"],
                    "Category": meta["Category"],
                    "Validity": meta["Validity"],
                    "period": meta["era"],
                    "domain": meta["domain"],
                    "split": split_name,
                }
            )
        return out

    tr_enriched = enrich(gold_train, "train")
    te_enriched = enrich(gold_val, "test")
    print(
        f"[金标回溯] train={len(tr_enriched)} 条, test={len(te_enriched)} 条 "
        f"(语料元数据精确命中 {len(norm_to_meta)}/{len(target_norms)})"
    )
    return tr_enriched, te_enriched


class _EncDataset(Dataset):
    def __init__(self, enc: dict[str, Any], label_ids: list[int]):
        self.enc, self.label_ids = enc, label_ids

    def __len__(self) -> int:
        return len(self.label_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.label_ids[idx], dtype=torch.long)
        return item


class _CausalDataset(Dataset):
    def __init__(self, examples: list[dict[str, Any]]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.examples[idx]


def ensure_l1_teachers(
    cfg: dict[str, Any], gold_train: list[dict[str, Any]], smoke: bool
) -> dict[str, Path]:
    t_cfg = cfg["tasks"]["task1_level1"]
    labels = t_cfg["labels"]
    prompt_mode = t_cfg["prompt_mode"]
    loss_spec = cfg["loss_modes"][t_cfg["loss_mode"]]
    seed = int(cfg["seed"])
    I.set_global_seed(seed)
    teacher_root = (I.IL07_SMOKE_ROOT / "teachers") if smoke else I.IL07_TEACHER_ROOT
    dirs: dict[str, Path] = {}

    for role, mspec in cfg["teachers"].items():
        mid = mspec["id"]
        tdir = teacher_root / f"teacher_l1_g5opt_{mid}_len{mspec['max_length']}"
        dirs[role] = tdir
        meta_file = tdir / "teacher_meta.json"
        if meta_file.is_file():
            print(f"[Teacher] 复用已缓存 G5/G6 最优 L1 Teacher: {tdir}")
            continue

        gpu_guard.assert_cloud_gpu_allowed(f"07-1 L1 Teacher {mid}")
        resolved = I.resolve_local_model_path(mspec["model"])
        print(f"[Teacher] 训练 L1 Teacher ({mid}, len={mspec['max_length']}, n={len(gold_train)}) ...")
        t0 = time.perf_counter()

        if role == "encoder":
            label_to_id = {lb: i for i, lb in enumerate(labels)}
            tok = AutoTokenizer.from_pretrained(resolved, use_fast=True)
            texts = [I.format_il07_user_input("task1_level1", r, prompt_mode, is_encoder=True) for r in gold_train]
            enc = tok(texts, truncation=True, max_length=mspec["max_length"], padding="max_length", return_tensors="pt")
            ds = _EncDataset(enc, [label_to_id[r["label"]] for r in gold_train])
            model = AutoModelForSequenceClassification.from_pretrained(resolved, num_labels=len(labels))
            if torch.cuda.is_available():
                model.to("cuda")
            warmup = I.compute_warmup_steps(len(gold_train), mspec["batch_size"], mspec["grad_accum"], 3, 0.10)
            targs = I.make_training_args(
                output_dir=tdir / "ckpts",
                epochs=3,
                batch_size=mspec["batch_size"],
                grad_accum=mspec["grad_accum"],
                lr=mspec["lr"],
                precision=mspec["precision"],
                warmup_steps=warmup,
                seed=seed,
                max_steps=1 if smoke else -1,
            )
            targs.weight_decay = 0.05
            trainer = I.CandidateSubspaceContinualTrainer(
                model=model,
                args=targs,
                train_dataset=ds,
                processing_class=tok,
                task_name="task1_level1",
                candidate_token_ids=list(range(len(labels))),
                loss_spec=loss_spec,
            )
            trainer.train()
            tdir.mkdir(parents=True, exist_ok=True)
            trainer.save_model(str(tdir))
            tok.save_pretrained(str(tdir))
            del model, trainer
        else:
            sys_prompt = I.get_il07_system_prompt("task1_level1", prompt_mode)
            tok = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            cand_ids = [tok(lb, add_special_tokens=False)["input_ids"][0] for lb in labels]
            encoded = []
            for r in gold_train:
                r2 = {**r, "user_raw": I.format_il07_user_input("task1_level1", r, prompt_mode, is_encoder=False)}
                ex = I.encode_record(r2, tok, sys_prompt, mspec["max_length"], False)[0]
                ex["sample_weight"] = 1.0
                encoded.append(ex)
            model, _, _ = I.build_peft_model(
                model_name=resolved,
                precision=mspec["precision"],
                lora_r=cfg["continual"]["lora_r"],
                lora_alpha=cfg["continual"]["lora_alpha"],
                lora_dropout=cfg["continual"]["lora_dropout"],
                target_scope=cfg["continual"]["target_scope"],
                gradient_checkpointing=mspec.get("gradient_checkpointing", True),
            )
            warmup = I.compute_warmup_steps(len(encoded), mspec["batch_size"], mspec["grad_accum"], 3, 0.10)
            targs = I.make_training_args(
                output_dir=tdir / "ckpts",
                epochs=3,
                batch_size=mspec["batch_size"],
                grad_accum=mspec["grad_accum"],
                lr=mspec["lr"],
                precision=mspec["precision"],
                warmup_steps=warmup,
                seed=seed,
                max_steps=1 if smoke else -1,
            )
            targs.weight_decay = 0.05
            trainer = I.CandidateSubspaceContinualTrainer(
                model=model,
                args=targs,
                train_dataset=_CausalDataset(encoded),
                data_collator=I.make_weighted_collate_fn(tok.pad_token_id),
                task_name="task1_level1",
                candidate_token_ids=cand_ids,
                loss_spec=loss_spec,
            )
            trainer.train()
            model = trainer.accelerator.unwrap_model(model)
            tdir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(tdir)
            tok.save_pretrained(tdir)
            del model, trainer

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        I.write_json(meta_file, {"model_id": mid, "max_length": mspec["max_length"], "train_sec": round(time.perf_counter() - t0, 2)})
        print(f"[Teacher] {mid} 保存完成 -> {tdir}")

    return dirs


@torch.no_grad()
def score_records_with_dual_teachers(
    records: list[dict[str, Any]],
    teacher_dirs: dict[str, Path],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    if not records:
        return []
    t_cfg = cfg["tasks"]["task1_level1"]
    labels = t_cfg["labels"]
    prompt_mode = t_cfg["prompt_mode"]
    enc_spec = cfg["teachers"]["encoder"]
    dec_spec = cfg["teachers"]["decoder"]

    print(f"[双师打分] Teacher-A ({enc_spec['id']}, len={enc_spec['max_length']}) 推理 {len(records)} 条 ...")
    tok_e = AutoTokenizer.from_pretrained(str(teacher_dirs["encoder"]), use_fast=True)
    mod_e = AutoModelForSequenceClassification.from_pretrained(str(teacher_dirs["encoder"]))
    mod_e.eval()
    if torch.cuda.is_available():
        mod_e.to("cuda")
    dev_e = next(mod_e.parameters()).device

    rob_probs: list[list[float]] = []
    bs_e = int(enc_spec["eval_batch_size"])
    for start in range(0, len(records), bs_e):
        batch = records[start : start + bs_e]
        texts = [I.format_il07_user_input("task1_level1", r, prompt_mode, is_encoder=True) for r in batch]
        enc = tok_e(texts, truncation=True, max_length=enc_spec["max_length"], padding=True, return_tensors="pt").to(dev_e)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            logits = mod_e(**enc).logits.float()
        rob_probs.extend(torch.softmax(logits, dim=-1).cpu().tolist())
    del mod_e
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[双师打分] Teacher-B ({dec_spec['id']}, len={dec_spec['max_length']}) 推理 {len(records)} 条 ...")
    base_path = I.resolve_local_model_path(dec_spec["model"])
    tok_d = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    if tok_d.pad_token is None:
        tok_d.pad_token = tok_d.eos_token
    try:
        base_d = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    except TypeError:
        base_d = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    mod_d = PeftModel.from_pretrained(base_d, str(teacher_dirs["decoder"]))
    mod_d.eval()
    dev_d = getattr(mod_d, "device", None) or next(mod_d.parameters()).device

    sys_prompt = I.get_il07_system_prompt("task1_level1", prompt_mode)
    cand_ids = [tok_d(lb, add_special_tokens=False)["input_ids"][0] for lb in labels]
    pad_id = tok_d.pad_token_id if tok_d.pad_token_id is not None else tok_d.eos_token_id

    prompts = []
    for r in records:
        user_raw = I.format_il07_user_input("task1_level1", r, prompt_mode, is_encoder=False)
        pids = I.build_prompt_ids(tok_d, sys_prompt, user_raw, enable_thinking=False)
        pids, _ = I.truncate_head_tail(pids, dec_spec["max_length"] - 1)
        prompts.append(pids)

    qwen_probs: list[list[float]] = []
    bs_d = int(dec_spec["eval_batch_size"])
    for start in range(0, len(prompts), bs_d):
        bp = prompts[start : start + bs_d]
        max_l = max(len(x) for x in bp)
        inp_ids, msk, last_pos = [], [], []
        for ids in bp:
            pad_n = max_l - len(ids)
            inp_ids.append(ids + [pad_id] * pad_n)
            msk.append([1] * len(ids) + [0] * pad_n)
            last_pos.append(len(ids) - 1)
        inp = torch.tensor(inp_ids, dtype=torch.long, device=dev_d)
        att = torch.tensor(msk, dtype=torch.long, device=dev_d)
        logits = mod_d(input_ids=inp, attention_mask=att).logits
        next_logits = logits[torch.arange(len(bp), device=dev_d), torch.tensor(last_pos, device=dev_d)][:, cand_ids].float()
        qwen_probs.extend(torch.softmax(next_logits, dim=-1).cpu().tolist())
    del mod_d, base_d
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    scored: list[dict[str, Any]] = []
    for r, rp, qp in zip(records, rob_probs, qwen_probs):
        r_sorted = sorted(zip(labels, rp), key=lambda x: -x[1])
        q_sorted = sorted(zip(labels, qp), key=lambda x: -x[1])
        r_p1, r_p2 = float(r_sorted[0][1]), float(r_sorted[1][1])
        q_p1, q_p2 = float(q_sorted[0][1]), float(q_sorted[1][1])
        scored.append(
            {
                **r,
                "pred_roberta": r_sorted[0][0],
                "prob_roberta": round(r_p1, 4),
                "rob_p2": round(r_p2, 4),
                "rob_margin": round(r_p1 - r_p2, 4),
                "pred_qwen": q_sorted[0][0],
                "prob_qwen": round(q_p1, 4),
                "qwen_p2": round(q_p2, 4),
                "qwen_margin": round(q_p1 - q_p2, 4),
                "mean_prob": round(0.5 * (r_p1 + q_p1), 4),
            }
        )
    return scored


def classify_by_four_way_rules(
    r: dict[str, Any],
    cfg: dict[str, Any],
    manual_map: dict[str, str],
) -> tuple[str, dict[str, Any]]:
    c_cfg = cfg["cleaning"]
    tkey = I.text_key_strong(r["text"])
    if tkey in manual_map:
        lb = manual_map[tkey]
        return "manual_adjudicated", {
            **r,
            "label": lb,
            "orig_auto_label": r["label"],
            "label_source": "human_adjudicated",
            "sample_weight": float(c_cfg["manual_adjudicated_weight"]),
        }

    p2_min = float(c_cfg["ambiguous_top2_min_p2"])
    m_max = float(c_cfg["ambiguous_top2_max_margin"])
    rob_ambig = float(r.get("rob_p2", 0.0)) >= p2_min and float(r.get("rob_margin", 1.0)) <= m_max
    qwen_ambig = float(r.get("qwen_p2", 0.0)) >= p2_min and float(r.get("qwen_margin", 1.0)) <= m_max
    if rob_ambig and qwen_ambig:
        return "dropped_top2_ambiguous", r

    orig_lb = r["label"]
    pr, pq = r["pred_roberta"], r["pred_qwen"]
    p1_r, p1_q, mp = float(r["prob_roberta"]), float(r["prob_qwen"]), float(r["mean_prob"])

    if pr != pq:
        return "conflict_manual_queue", r

    if pr == orig_lb and mp >= float(c_cfg["triple_agree_min_prob"]):
        return "triple_consensus", {
            **r,
            "label": orig_lb,
            "label_source": "triple_consensus",
            "sample_weight": float(c_cfg["triple_consensus_weight"]),
        }
    if pr != orig_lb and min(p1_r, p1_q) >= float(c_cfg["dual_teacher_relabel_min_p1"]) and mp >= float(c_cfg["dual_teacher_relabel_min_mean"]):
        return "dual_teacher_relabeled", {
            **r,
            "label": pq,
            "orig_auto_label": orig_lb,
            "label_source": "dual_teacher_relabeled",
            "sample_weight": float(c_cfg["relabeled_sample_weight"]),
        }
    return "low_conf_agreed", {
        **r,
        "label": pq,
        "label_source": "qwen4b_verified",
        "sample_weight": float(c_cfg.get("qwen4b_verified_weight", 0.78)),
    }


def clean_and_anchor_task_split(
    raw_records: list[dict[str, Any]],
    long_backfill_records: list[dict[str, Any]],
    corpus_refill_records: list[dict[str, Any]],
    long_quota_per_class: int,
    gold_anchors: list[dict[str, Any]],
    labels: list[str],
    quota_per_class: int,
    cfg: dict[str, Any],
    global_seen_tkeys: set[str],
    blocked_doc_ids: set[str],
    manual_map: dict[str, str],
    stream_name: str,
    task_stem: str,
    split: str,
    domain_val: str | None,
    task_tag: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    ga_cfg = cfg.get("gold_anchoring", {})
    max_gold_ratio = float(ga_cfg.get("max_gold_ratio_per_class", 0.40))
    align_plus = int(ga_cfg.get("align_W_gold_to_RN_max_plus", 10))
    gold_cap_abs = int(round(quota_per_class * max_gold_ratio))
    w_gold = float(cfg["cleaning"]["gold_sample_weight"])
    long_min = int(cfg.get("length_backfill", {}).get("long_min_chars", 768))

    buckets: dict[str, list[dict[str, Any]]] = {lb: [] for lb in labels}
    source_counter: Counter[str] = Counter()
    used_doc_ids: set[str] = set()
    conflict_rows: list[dict[str, Any]] = []
    dropped_top2_cnt = 0
    refilled_cnt = 0

    # 1. 金标按 R/N -> W 均衡锚定
    gold_by_cls: dict[str, list[dict[str, Any]]] = {lb: [] for lb in labels}
    for g in gold_anchors:
        gold_by_cls[g["label"]].append(g)
    gold_by_cls["W"].sort(key=lambda x: 0 if x.get("gold_origin") == "level1" else 1)

    rn_placed = 0
    for lb in ("R", "N"):
        placed = 0
        for g in gold_by_cls[lb]:
            if placed >= gold_cap_abs:
                break
            tk = I.text_key_strong(g["text"])
            if tk in global_seen_tkeys:
                continue
            global_seen_tkeys.add(tk)
            item = {
                **g,
                "label": lb,
                "label_source": "human_gold",
                "sample_weight": w_gold,
                "period": task_stem,
                "domain": domain_val,
                "split": split,
            }
            if task_tag:
                item["task"] = task_tag
            buckets[lb].append(item)
            used_doc_ids.add(str(g["DocumentID"]))
            source_counter["human_gold"] += 1
            placed += 1
        rn_placed = max(rn_placed, placed)

    w_cap = min(gold_cap_abs, rn_placed + align_plus)
    w_placed = 0
    excess_w_gold: list[dict[str, Any]] = []
    for g in gold_by_cls["W"]:
        tk = I.text_key_strong(g["text"])
        if tk in global_seen_tkeys:
            continue
        if w_placed < w_cap:
            global_seen_tkeys.add(tk)
            item = {
                **g,
                "label": "W",
                "label_source": "human_gold",
                "sample_weight": w_gold,
                "period": task_stem,
                "domain": domain_val,
                "split": split,
            }
            if task_tag:
                item["task"] = task_tag
            buckets["W"].append(item)
            used_doc_ids.add(str(g["DocumentID"]))
            source_counter["human_gold"] += 1
            w_placed += 1
        else:
            excess_w_gold.append(g)

    def filter_pool(recs: list[dict[str, Any]], tag_prefix: str = "", collect_conflicts: bool = True) -> dict[str, dict[str, list[dict[str, Any]]]]:
        pools: dict[str, dict[str, list[dict[str, Any]]]] = {
            t: {lb: [] for lb in labels}
            for t in ("manual_adjudicated", "triple_consensus", "dual_teacher_relabeled", "low_conf_agreed")
        }
        nonlocal dropped_top2_cnt
        for r in recs:
            did = str(r.get("DocumentID") or "")
            if did and did in blocked_doc_ids:
                continue
            status, res = classify_by_four_way_rules(r, cfg, manual_map)
            if status == "dropped_top2_ambiguous":
                dropped_top2_cnt += 1
                continue
            if status == "conflict_manual_queue":
                if collect_conflicts:
                    conflict_rows.append(
                        {
                            "review_id": f"{stream_name}_{task_stem}_{split}_{len(conflict_rows)+1}",
                            "stream": stream_name,
                            "task": task_stem,
                            "split": split,
                            "orig_R1": r["label"],
                            "pred_roberta": r["pred_roberta"],
                            "rob_p1": r["prob_roberta"],
                            "rob_p2": r.get("rob_p2", 0.0),
                            "pred_qwen": r["pred_qwen"],
                            "qwen_p1": r["prob_qwen"],
                            "qwen_p2": r.get("qwen_p2", 0.0),
                            "manual_label": "",
                            "DocumentID": did,
                            "year": r.get("year", ""),
                            "Title": r.get("Title", ""),
                            "text": r["text"],
                        }
                    )
                continue
            if tag_prefix:
                res["pool_origin"] = tag_prefix
            pools[status][res["label"]].append(res)
        return pools

    long_pools = filter_pool(long_backfill_records, "long", collect_conflicts=False) if (long_backfill_records and long_quota_per_class > 0) else None
    base_pools = filter_pool(raw_records, "base05", collect_conflicts=True)
    refill_pools = filter_pool(corpus_refill_records, "refill", collect_conflicts=False) if corpus_refill_records else None

    def try_add(cand: dict[str, Any], lb: str, is_refill: bool = False) -> bool:
        nonlocal refilled_cnt
        if len(buckets[lb]) >= quota_per_class:
            return False
        tk = I.text_key_strong(cand["text"])
        if tk in global_seen_tkeys:
            return False
        global_seen_tkeys.add(tk)
        cand["period"] = task_stem
        cand["domain"] = domain_val
        cand["split"] = split
        if task_tag:
            cand["task"] = task_tag
        buckets[lb].append(cand)
        used_doc_ids.add(str(cand.get("DocumentID") or ""))
        source_counter[cand["label_source"]] += 1
        if is_refill:
            refilled_cnt += 1
        return True

    # 2. 按比例补回 len >= 768 长文本
    if long_pools is not None:
        for lb in labels:
            need_long = max(0, long_quota_per_class - sum(1 for x in buckets[lb] if len(x["text"]) >= long_min))
            cands = (
                long_pools["manual_adjudicated"][lb]
                + long_pools["triple_consensus"][lb]
                + long_pools["dual_teacher_relabeled"][lb]
                + long_pools["low_conf_agreed"][lb]
            )
            added = 0
            for cand in cands:
                if added >= need_long or len(buckets[lb]) >= quota_per_class:
                    break
                if try_add(cand, lb, is_refill=True):
                    added += 1

    # 3. 从 05 期四分法清洗池补齐
    for lb in labels:
        for tier in ("manual_adjudicated", "triple_consensus", "dual_teacher_relabeled", "low_conf_agreed"):
            base_pools[tier][lb].sort(key=lambda x: -float(x.get("mean_prob", 0.0)))
        for cand in (
            base_pools["manual_adjudicated"][lb]
            + base_pools["triple_consensus"][lb]
            + base_pools["dual_teacher_relabeled"][lb]
            + base_pools["low_conf_agreed"][lb]
        ):
            if len(buckets[lb]) >= quota_per_class:
                break
            try_add(cand, lb, is_refill=False)

    # 4. Top-2 模糊剔除与人工分歧拦截导致缺口时，从原语料清洗后常规替补池按高置信度补齐至满额
    if refill_pools is not None:
        for lb in labels:
            if len(buckets[lb]) >= quota_per_class:
                continue
            for tier in ("triple_consensus", "dual_teacher_relabeled", "low_conf_agreed"):
                refill_pools[tier][lb].sort(key=lambda x: -float(x.get("mean_prob", 0.0)))
            for cand in (
                refill_pools["triple_consensus"][lb]
                + refill_pools["dual_teacher_relabeled"][lb]
                + refill_pools["low_conf_agreed"][lb]
            ):
                if len(buckets[lb]) >= quota_per_class:
                    break
                try_add(cand, lb, is_refill=True)

    final_rows: list[dict[str, Any]] = []
    for lb in labels:
        final_rows.extend(buckets[lb])

    tot = max(1, len(final_rows))
    n_long = sum(1 for x in final_rows if len(x["text"]) >= long_min)
    n_gold = source_counter["human_gold"]
    n_triple = source_counter["triple_consensus"]
    n_relabel = source_counter["dual_teacher_relabeled"]
    n_manual = source_counter["human_adjudicated"]
    n_other = tot - (n_gold + n_triple + n_relabel + n_manual)
    mean_w = sum(float(x.get("sample_weight", 1.0)) for x in final_rows) / tot

    stats = {
        "n": len(final_rows),
        "per_class": {lb: len(buckets[lb]) for lb in labels},
        "gold_per_class": {lb: sum(1 for x in buckets[lb] if x.get("label_source") == "human_gold") for lb in labels},
        "counts": {
            "human_gold": n_gold,
            "triple_consensus": n_triple,
            "dual_teacher_relabeled": n_relabel,
            "human_adjudicated": n_manual,
            "fallback_other": n_other,
            "dropped_top2_ambiguous": dropped_top2_cnt,
            "conflict_exported": len(conflict_rows),
            "refilled_from_corpus": refilled_cnt,
            "n_ge_768": n_long,
        },
        "ratios": {
            "gold_ratio": round(n_gold / tot, 4),
            "triple_ratio": round(n_triple / tot, 4),
            "relabel_ratio": round(n_relabel / tot, 4),
            "manual_ratio": round(n_manual / tot, 4),
            "ge_768_ratio": round(n_long / tot, 4),
            "mean_sample_weight": round(mean_w, 4),
        },
        "by_source": dict(source_counter),
        "used_doc_ids": used_doc_ids,
    }
    return final_rows, stats, conflict_rows, excess_w_gold


def write_task_files(out_dir: Path, stem: str, split: str, rows: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    I.write_jsonl(out_dir / f"{stem}_{split}.jsonl", rows)
    with (out_dir / f"{stem}_{split}_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "task": stem,
                    "split": split,
                    "label": r["label"],
                    "label_source": r.get("label_source", "auto_R1"),
                    "sample_weight": round(float(r.get("sample_weight", 1.0)), 4),
                    "DocumentID": r["DocumentID"],
                    "year": r["year"],
                    "DocumentKey": json.dumps(r["DocumentKey"], ensure_ascii=False),
                    "domain": r.get("domain") or "",
                    "text_len": len(r["text"]),
                }
            )


def write_manual_review_queue(out_path: Path, rows: list[dict[str, Any]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
        w.writeheader()
        w.writerows(rows)


def export_cleaning_summary_tables(report: dict[str, Any], out_root: Path) -> None:
    """导出包含五类数据每阶段占比的可视化 Markdown 与 CSV 清洗报告。"""
    csv_rows: list[dict[str, Any]] = []
    md_lines = [
        "# 07-1 数据清洗五类构成与各阶段占比汇总报告",
        "",
        f"- 生成时间：{report['generated_at']}",
        "",
        "| 维度流 | 阶段 | 划分 | 总数 | 金标锚定(%) | 三方共识(%) | 双师直修(%) | 人工纠偏(%) | Top-2模糊剔除(条) | 语料替补(条) | ≥768占比(%) | 平均权重 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stream_name, tasks in report["streams"].items():
        for stem, splits in tasks.items():
            for split in ("train", "test"):
                if split not in splits:
                    continue
                st = splits[split]
                cnts, rats = st["counts"], st["ratios"]
                row = {
                    "stream": stream_name,
                    "stage": stem,
                    "split": split,
                    "n": st["n"],
                    "human_gold": cnts["human_gold"],
                    "gold_pct": round(rats["gold_ratio"] * 100, 2),
                    "triple_consensus": cnts["triple_consensus"],
                    "triple_pct": round(rats["triple_ratio"] * 100, 2),
                    "dual_teacher_relabeled": cnts["dual_teacher_relabeled"],
                    "relabel_pct": round(rats["relabel_ratio"] * 100, 2),
                    "human_adjudicated": cnts["human_adjudicated"],
                    "manual_pct": round(rats["manual_ratio"] * 100, 2),
                    "dropped_top2_ambiguous": cnts["dropped_top2_ambiguous"],
                    "conflict_exported": cnts["conflict_exported"],
                    "refilled_from_corpus": cnts["refilled_from_corpus"],
                    "ge_768_pct": round(rats["ge_768_ratio"] * 100, 2),
                    "mean_sample_weight": rats["mean_sample_weight"],
                }
                csv_rows.append(row)
                md_lines.append(
                    f"| {stream_name} | {stem} | {split} | {st['n']} | "
                    f"{row['gold_pct']:.1f}% ({cnts['human_gold']}) | "
                    f"{row['triple_pct']:.1f}% ({cnts['triple_consensus']}) | "
                    f"{row['relabel_pct']:.1f}% ({cnts['dual_teacher_relabeled']}) | "
                    f"{row['manual_pct']:.1f}% ({cnts['human_adjudicated']}) | "
                    f"{cnts['dropped_top2_ambiguous']} | {cnts['refilled_from_corpus']} | "
                    f"{row['ge_768_pct']:.1f}% | {rats['mean_sample_weight']:.3f} |"
                )

    with (out_root / "cleaning_summary_table.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    (out_root / "cleaning_summary_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[清洗占比报告] 已导出 -> {out_root / 'cleaning_summary_report.md'}")


def compute_long_quota(natural_ratio: float, quota_per_class: int, split: str, cfg: dict[str, Any]) -> int:
    lb_cfg = cfg.get("length_backfill", {})
    if not lb_cfg.get("enabled", True):
        return 0
    min_q = int(lb_cfg.get("min_long_per_class_train" if split == "train" else "min_long_per_class_test", 2))
    cap = float(lb_cfg.get("max_long_ratio_cap", 0.25))
    return max(min_q, round(quota_per_class * min(cap, natural_ratio)))


def main() -> int:
    parser = argparse.ArgumentParser(description="07-1 四分法双师清洗 + 原语料替补 + LV1/LV2(W)均衡锚定")
    parser.add_argument("--config", default=str(I.IL07_CONFIG))
    parser.add_argument("--max-domain-tasks", type=int, default=6)
    parser.add_argument("--skip-long-backfill", action="store_true")
    parser.add_argument("--apply-manual-review", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = I.read_json(args.config)
    if args.skip_long_backfill:
        cfg.setdefault("length_backfill", {})["enabled"] = False
    t_cfg = cfg["tasks"]["task1_level1"]
    labels = t_cfg["labels"]
    q_tr = int(t_cfg["quotas"]["train_per_class"])
    q_te = int(t_cfg["quotas"]["test_per_class"])

    manual_map = load_manual_adjudications(args.apply_manual_review)
    gold_train_raw, gold_val_raw = build_combined_gold_pools(cfg)
    corpus_path = find_corpus()
    title_domain_map = load_title_domain_map()

    gold_tr_enriched, gold_te_enriched = backtrace_gold_anchors(
        gold_train_raw, gold_val_raw, corpus_path, title_domain_map
    )
    temporal_raw = load_stage05_stream("temporal", cfg)
    domain_raw = load_stage05_stream("domain", cfg, max_tasks=args.max_domain_tasks)

    # 扫描原语料时排除全部已有 05 期样本及金标样本，保证替补池绝对零重复
    exclude_tkeys = {I.text_key_strong(r["text"]) for r in gold_train_raw + gold_val_raw}
    for rows in list(temporal_raw.values()) + list(domain_raw.values()):
        for r in rows:
            exclude_tkeys.add(I.text_key_strong(r["text"]))

    length_profile, long_era_pool, long_dom_pool, refill_era_pool, refill_dom_pool = scan_corpus_length_and_pools(
        corpus_path, title_domain_map, exclude_tkeys, cfg
    )
    I.write_json(I.IL07_DATA_ROOT / "corpus_length_profile.json", length_profile)

    if args.dry_run:
        print("[DRY-RUN] 金标并池分布 (train):", dict(Counter(r["label"] for r in gold_tr_enriched)))
        print("[DRY-RUN] 各时期全片长度与替补候选:", json.dumps(length_profile["era"], ensure_ascii=False, indent=2))
        print("[DRY-RUN] 各领域全片长度与替补候选:", json.dumps(length_profile["domain"], ensure_ascii=False, indent=2))
        return 0

    if args.smoke:
        gold_train_smoke = gpu_guard.limit_smoke_samples([r for r in gold_train_raw if r.get("gold_origin") == "level1"])
        teacher_dirs = ensure_l1_teachers(cfg, gold_train_smoke, smoke=True)
        scored = score_records_with_dual_teachers(temporal_raw[(1, "test")][:4], teacher_dirs, cfg)
        print(f"[SMOKE] 四分法双师打分完成: {len(scored)} 条 -> rob_p2={scored[0]['rob_p2']}, qwen_p2={scored[0]['qwen_p2']}")
        return 0

    l1_only_train = [r for r in gold_train_raw if r.get("gold_origin") == "level1"]
    teacher_dirs = ensure_l1_teachers(cfg, l1_only_train, smoke=False)

    # 1. 打分 05 期基础池
    all_raw_list: list[dict[str, Any]] = []
    for rows in list(temporal_raw.values()) + list(domain_raw.values()):
        all_raw_list.extend(rows)
    scored_all = score_records_with_dual_teachers(all_raw_list, teacher_dirs, cfg)

    idx_cursor = 0
    temporal_scored, domain_scored = {}, {}
    for key, rows in temporal_raw.items():
        temporal_scored[key] = scored_all[idx_cursor : idx_cursor + len(rows)]
        idx_cursor += len(rows)
    for key, rows in domain_raw.items():
        domain_scored[key] = scored_all[idx_cursor : idx_cursor + len(rows)]
        idx_cursor += len(rows)

    # 2. 打分长文本池与常规替补池（按 2:1 拆分供 train / test 互不重叠抽样）
    def split_and_score_pool(pool_dict: dict[str, list[dict[str, Any]]], seed_off: int) -> dict[str, dict[str, list[dict[str, Any]]]]:
        out: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {"train": [], "test": []})
        flat = []
        keys_order = []
        for k, rows in pool_dict.items():
            keys_order.append((k, len(rows)))
            flat.extend(rows)
        scored_flat = score_records_with_dual_teachers(flat, teacher_dirs, cfg)
        cur = 0
        for k, n in keys_order:
            sub = scored_flat[cur : cur + n]
            cur += n
            random.Random(int(cfg["seed"]) + seed_off).shuffle(sub)
            cut = max(1, int(len(sub) * 2 / 3))
            out[k]["train"], out[k]["test"] = sub[:cut], sub[cut:]
        return out

    long_era_scored = split_and_score_pool(long_era_pool, 1)
    long_dom_scored = split_and_score_pool(long_dom_pool, 7)
    refill_era_scored = split_and_score_pool(refill_era_pool, 13)
    refill_dom_scored = split_and_score_pool(refill_dom_pool, 19)

    report: dict[str, Any] = {
        "version": "07.1-v2.3-fourway-refill-weightable",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "corpus_length_profile": length_profile,
        "streams": {"temporal": {}, "domain": {}},
    }
    enforce_doc_disjoint = bool(cfg.get("gold_anchoring", {}).get("enforce_train_test_doc_disjoint", True))
    excess_replay_w: list[dict[str, Any]] = []

    def build_stream(stream_name: str, tasks_dict: dict[str, Any], scored_map, raw_map, long_map, refill_map,
                     is_domain: bool, max_t: int | None = None) -> None:
        clean_dir = I.IL07_DATA_ROOT / f"{stream_name}_clean"
        raw_dir = I.IL07_DATA_ROOT / f"{stream_name}_raw"
        seen_tkeys: set[str] = set()
        train_doc_ids: set[str] = set()
        all_conflicts: list[dict[str, Any]] = []

        for split, q in (("train", q_tr), ("test", q_te)):
            for k_str, tinfo in tasks_dict.items():
                k = int(k_str)
                if max_t is not None and k > max_t:
                    continue
                stem = tinfo["name"]
                dom_name = tinfo.get("domain")
                if split == "train":
                    write_task_files(raw_dir, stem, "train", raw_map[(k, "train")])
                    write_task_files(raw_dir, stem, "test", raw_map[(k, "test")])
                    report["streams"][stream_name].setdefault(stem, {})

                key_meta = dom_name if is_domain else stem
                nat_ratio = float(
                    length_profile.get("domain" if is_domain else "era", {}).get(key_meta, {}).get("ratio_ge_768", 0.03)
                )
                lq = compute_long_quota(nat_ratio, q, split, cfg)
                gold_src = gold_tr_enriched if split == "train" else gold_te_enriched
                gold_pool = [g for g in gold_src if (g["domain"] == dom_name if is_domain else g["era"] == stem)]
                blocked = train_doc_ids if (split == "test" and enforce_doc_disjoint) else set()

                clean_rows, st, confs, ex_w = clean_and_anchor_task_split(
                    scored_map[(k, split)],
                    long_map[key_meta][split],
                    refill_map[key_meta][split],
                    lq,
                    gold_pool,
                    labels,
                    q,
                    cfg,
                    seen_tkeys,
                    blocked,
                    manual_map,
                    stream_name,
                    stem,
                    split,
                    dom_name,
                    f"{'D' if is_domain else 'T'}{k}",
                )
                if split == "train":
                    train_doc_ids.update(st.pop("used_doc_ids", set()))
                    excess_replay_w.extend(ex_w)
                else:
                    st.pop("used_doc_ids", None)

                write_task_files(clean_dir, stem, split, clean_rows)
                report["streams"][stream_name][stem][split] = st
                all_conflicts.extend(confs)
                print(f"[{stream_name} {split}] {stem}: n={st['n']} | counts={st['counts']} | ratios={st['ratios']}")

        if all_conflicts:
            q_path = I.IL07_DATA_ROOT / f"manual_review_queue_{stream_name}.csv"
            write_manual_review_queue(q_path, all_conflicts)
            print(f"[人工复核队列] {stream_name} 导出 {len(all_conflicts)} 条分歧样本 -> {q_path}")

    build_stream("temporal", cfg["streams"]["temporal"]["tasks"], temporal_scored, temporal_raw, long_era_scored, refill_era_scored, False)
    build_stream("domain", cfg["streams"]["domain"]["tasks"], domain_scored, domain_raw, long_dom_scored, refill_dom_scored, True, args.max_domain_tasks)

    if excess_replay_w:
        dedup_ex = list({I.text_key_strong(r["text"]): r for r in excess_replay_w}.values())
        I.write_jsonl(I.IL07_DATA_ROOT / "gold_replay_w_pool.jsonl", dedup_ex)

    I.write_jsonl(I.IL07_DATA_ROOT / "gold_anchor_test_l1_l2w.jsonl", gold_te_enriched)
    I.write_json(I.IL07_DATA_ROOT / "build_07_report.json", report)
    export_cleaning_summary_tables(report, I.IL07_DATA_ROOT)
    print(f"\n[07-1 v2.3 完成] 数据集、五类占比报告与人工复核表已全部写入 {I.IL07_DATA_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
