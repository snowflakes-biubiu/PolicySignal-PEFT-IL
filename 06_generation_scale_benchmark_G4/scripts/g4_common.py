# -*- coding: utf-8 -*-
"""G4 公共路径、跨阶段数据加载、基于 ACL 2026 附录 D.2/H 的政令边界消歧与 `<think>` 受限评测工具。"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Trainer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
G1G2_SCRIPTS = PROJECT_ROOT / "06_generation_scale_benchmark_G1_G2" / "scripts"
if str(G1G2_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(G1G2_SCRIPTS))

import benchmark_common as C  # noqa: E402
import gpu_guard  # noqa: E402

G4_ROOT = PROJECT_ROOT / "06_generation_scale_benchmark_G4"
G4_CONFIG = G4_ROOT / "configs" / "g4_matrix.json"
G4_DATA_ROOT = G4_ROOT / "data" / "g4"
G4_RESULTS_ROOT = G4_ROOT / "results"
G4_LOG_ROOT = G4_ROOT / "logs"
G4_ASSETS_ROOT = PROJECT_ROOT / "assets" / "06_generation_scale_benchmark_G4"
G4_MODEL_ROOT = G4_ASSETS_ROOT / "models"
G4_SMOKE_ROOT = G4_ASSETS_ROOT / "smoke_tests"

G3_ROOT = PROJECT_ROOT / "06_generation_scale_benchmark_G3"
G3_DATA_ROOT = G3_ROOT / "data" / "g3"
G3_RESULTS_ROOT = G3_ROOT / "results"

G3_SSL_ROOT = PROJECT_ROOT / "06_generation_scale_benchmark_G3_SSL"
G3_SSL_DATA_ROOT = G3_SSL_ROOT / "data" / "g3_ssl"
G3_SSL_RESULTS_ROOT = G3_SSL_ROOT / "results"

# 复用 G1/G2 公共导出
preprocess = C.preprocess
M = C.M
read_json = C.read_json
write_json = C.write_json
now_stamp = C.now_stamp
set_global_seed = C.set_global_seed
run_paths = C.run_paths
encode_record = C.encode_record
build_prompt_ids = C.build_prompt_ids
truncate_head_tail = C.truncate_head_tail
build_peft_model = C.build_peft_model
make_training_args = C.make_training_args
compute_warmup_steps = C.compute_warmup_steps
evaluate_label_scores = C.evaluate_label_scores
code_fingerprint = C.code_fingerprint
experiment_fingerprint = C.experiment_fingerprint


def resolve_local_model_path(model_name: str) -> str:
    """解析模型目录：本地目录 → AutoDL /root/autodl-tmp/ms → HF 缓存 → 原 HF id。"""
    path = Path(model_name)
    if path.is_dir():
        return str(path)
    short_name = model_name.split("/")[-1]
    autodl = Path("/root/autodl-tmp/ms") / short_name
    if autodl.is_dir():
        return str(autodl)
    cache_dir = "models--" + model_name.replace("/", "--")
    for hub_root in (
        Path("/root/autodl-tmp/hf_models/hub"),
        Path.home() / ".cache" / "huggingface" / "hub",
    ):
        snap_root = hub_root / cache_dir / "snapshots"
        if snap_root.is_dir():
            snaps = [d for d in snap_root.iterdir() if d.is_dir()]
            if snaps:
                return str(max(snaps, key=lambda d: d.stat().st_mtime))
    return model_name


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    return path


def resolve_train_dataset(
    task: str, data_source: str, per_class: int
) -> tuple[list[dict[str, Any]], str, Path]:
    """根据 data_source ('g3' 或 'g3_ssl') 和 per_class 解析训练集与文件 sha256。"""
    if data_source == "g3_ssl":
        path = G3_SSL_DATA_ROOT / task / f"train_per_class_{per_class}.jsonl"
    elif data_source == "g3":
        path = G3_DATA_ROOT / task / f"train_per_class_{per_class}.jsonl"
    else:
        raise ValueError(f"未知 data_source={data_source!r}，可选 'g3' 或 'g3_ssl'")

    if not path.is_file():
        gold_limit = 200 if task == "task1_level1" else 300
        if data_source == "g3" and per_class == gold_limit:
            rows = [
                {**r, "source": "gold"}
                for r in preprocess.load_split(task, "train")
            ]
            raw = json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")
            return rows, hashlib.sha256(raw).hexdigest()[:16], Path("gold_in_memory")
        raise FileNotFoundError(f"未找到训练集文件: {path}")

    records = read_jsonl(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return records, sha, path


class WeightedTrainer(Trainer):
    """支持逐样本权重 (sample_weight) 的 Trainer，兼容 Encoder(2D) 与 CausalLM(3D)。"""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        weights = inputs.pop("sample_weight", None)
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        if weights is None:
            loss = outputs.get("loss")
        else:
            if logits.dim() == 2:
                loss_vec = F.cross_entropy(logits, labels, reduction="none")
            else:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss_flat = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view(shift_labels.size())
                valid_mask = (shift_labels != -100).float()
                loss_vec = (loss_flat * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1.0)
            weights = weights.to(loss_vec.device, dtype=loss_vec.dtype)
            loss = (loss_vec * weights).sum() / weights.sum().clamp(min=1.0)
        return (loss, outputs) if return_outputs else loss


def make_weighted_collate_fn(pad_token_id: int):
    def collate_fn(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels, weights = [], [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
            weights.append(float(f.get("sample_weight", 1.0)))
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "sample_weight": torch.tensor(weights, dtype=torch.float32),
        }

    return collate_fn


# ---------------------------------------------------------------------------
# G4-2：严格对齐 ACL 2026 Appendix D.2 & Appendix H 错误分析的政令边界消歧词典
# ---------------------------------------------------------------------------
# 关键消歧规则（来自 G1-G3-SSL 错题诊断与原论文 Appendix H）：
# 1. G vs C 边界：
#    - G (Grey, 你可能做也可能不做)：含保留条件/资格门槛/可做可不做/协商解决，如
#      “有条件的地方”、“具备条件的”、“符合条件的”、“在...前提下”、“必要时”、“可以/可”、
#      “适度”、“适时”、“逐步推进”、“鼓励探索”、“协商决定”、“免予处分”。
#    - C (Charcoal, 你应当灵活地做)：指令本身明确必须开展，但实现路径灵活，如
#      “因地制宜”、“采取多种形式/多种方式”、“试点”、“示范区”、“先行先试”、“结合实际”。
# 2. Y vs C/G 边界：
#    - Y (Yellow, 你必须)：包含紧迫施压（“抓紧/尽快/必须/严格执行/全面落实/全面推进/立即”）
#      或明确纳入“考核/挂钩/问责/审计/督查/责任分解/限期”。
# 3. B (Black, 你可以)：无压力、无灵活性、无保留条件的常规制度部署（“建立/健全/完善/构建/制定”）。
_CUE_LEXICON = {
    "B_auth": [
        "建立", "健全", "完善", "构建", "制定", "印发", "设立", "实施",
        "统筹", "标准体系", "职责", "管理体系",
    ],
    "Y_press": [
        "必须", "抓紧", "尽快", "严格执行", "全面落实", "全面推进", "切实",
        "考核", "挂钩", "问责", "审计", "督查", "责任分解", "限期", "立即", "确保",
    ],
    "C_flex": [
        "因地制宜", "多种形式", "多种方式", "试点", "示范", "先行先试",
        "结合本地实际", "结合实际", "差异化", "自主", "灵活",
    ],
    "G_ambig": [
        "有条件的", "具备条件的", "符合条件的", "前提下", "必要时", "可以",
        "适度", "适当", "适时", "逐步", "鼓励探索", "协商", "酌情", "免予",
    ],
}

_LABEL_DESC = {
    "B": "B（明确批准或常规中性部署，无施压、无灵活试点、无保留条件）",
    "Y": "Y（紧迫施压指令，或明确纳入考核挂钩、问责、审计、限期落实）",
    "C": "C（指令明确但路径灵活，强调因地制宜、多种形式、试点示范或先行先试）",
    "G": "G（含糊或保留条件指令，含“有条件的地方/可/必要时/适度/逐步推进/协商决定”）",
}


def extract_policy_cues(text: str) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {}
    for key, words in _CUE_LEXICON.items():
        matched = [w for w in words if w in text]
        hits[key] = matched[:5]
    return hits


def format_cue_augmented_user_raw(user_raw: str, text: str) -> str:
    """在原始段落后附加严格对齐 ACL 2026 Appendix D.2/H 的政令边界消歧提示（无标签泄漏）。"""
    hits = extract_policy_cues(text)
    b_str = "、".join(hits["B_auth"]) or "无"
    y_str = "、".join(hits["Y_press"]) or "无"
    c_str = "、".join(hits["C_flex"]) or "无"
    g_str = "、".join(hits["G_ambig"]) or "无"
    cue_block = (
        "\n\n【政令边界消歧扫描（参照标注准则）】\n"
        f"- 常规部署词(B): {b_str}\n"
        f"- 紧迫施压/考核问责词(Y): {y_str}\n"
        f"- 明确指令+灵活路径词(C): {c_str}\n"
        f"- 条件保留/可做可不做/协商词(G): {g_str}\n"
        "【易混边界判定法则】\n"
        "1. 区分 C 与 G：若要求明确开展但方式灵活（因地制宜/多种形式/试点示范）判 C；若带前置门槛或可选保留（有条件的地方/必要时可以/适度/逐步推进/协商决定）判 G。\n"
        "2. 识别 Y：凡明确纳入绩效考核挂钩、责任分解、督查问责或限期严格执行，优先判 Y（若“必须”仅作资格条件或酌情免予处分除外）。\n"
        "3. 识别 B：仅当无 Y 类施压考核、无 C 类灵活试点、无 G 类保留条件时，常规制度建设判 B。\n"
        "请只输出最终分类标签（B/Y/C/G）："
    )
    return f"{user_raw}{cue_block}"


def build_rule_cot_rationale(text: str, label: str) -> str:
    """基于政令消歧准则与真实标签构造简洁 `<think>` 推理链（约 50–80 字）。"""
    hits = extract_policy_cues(text)
    b_w = "、".join(hits["B_auth"][:3]) or "常规行政部署"
    y_w = "、".join(hits["Y_press"][:3]) or "考核问责与紧迫落实"
    c_w = "、".join(hits["C_flex"][:3]) or "因地制宜与灵活路径"
    g_w = "、".join(hits["G_ambig"][:3]) or "保留条件或弹性酌情表述"
    if label == "B":
        return (
            f"扫描段落主要包含“{b_w}”等常规制度建设与任务部署，未见强制考核问责(Y)、"
            f"地方试点差异化路径(C)或条件保留词(G)，属于{_LABEL_DESC['B']}。"
        )
    if label == "Y":
        return (
            f"扫描段落包含“{y_w}”等紧迫执行或考核挂钩/问责追责要求，虽可能伴随常规部署，"
            f"但核心语用功能是对下级施加刚性执行压力，属于{_LABEL_DESC['Y']}。"
        )
    if label == "C":
        return (
            f"扫描段落出现“{c_w}”，指令目标明确必行，同时授权地方或执行端采取多种形式、"
            f"试点示范或因地制宜灵活推进，并非可做可不做的条件保留，属于{_LABEL_DESC['C']}。"
        )
    return (
        f"扫描段落含有“{g_w}”等前置门槛、适度裁量或协商决定表述，执行主体或强制强度留有余地"
        f"（你可能做也可能不做），区别于必行试点(C)与刚性考核(Y)，属于{_LABEL_DESC['G']}。"
    )


def encode_cot_record(
    record: dict[str, Any],
    tokenizer: Any,
    system_prompt: str,
    max_length: int,
) -> tuple[dict[str, list[int]], bool]:
    """将 `<think>短理由</think>\\n{label}` 编码为监督序列（prompt 算 -100，思考链+标签算 loss）。"""
    label_str = str(record["label"]).strip()
    rationale = record.get("rationale") or build_rule_cot_rationale(record["text"], label_str)
    user_augmented = format_cue_augmented_user_raw(record["user_raw"], record["text"])

    prompt_ids = build_prompt_ids(
        tokenizer, system_prompt, user_augmented, enable_thinking=True
    )
    target_text = f"{rationale}\n</think>\n{label_str}"
    target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]

    budget = max(64, max_length - len(target_ids))
    prompt_ids, truncated = truncate_head_tail(prompt_ids, budget)
    input_ids = prompt_ids + target_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prompt_ids) + target_ids,
    }, truncated


@torch.no_grad()
def evaluate_thinking_constrained(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    system_prompt: str,
    labels: list[str],
    max_length: int,
    max_think_tokens: int = 96,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, float]]:
    """两阶段受限思维链评估：先贪婪生成 `<think>...</think>`，闭合后取候选标签精确概率。"""
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    label_token_ids: dict[str, int] = {}
    for lb in labels:
        ids = tokenizer(lb, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise ValueError(f"评估标签 {lb!r} 非单 token: {ids}")
        label_token_ids[lb] = ids[0]
    candidate_ids = [label_token_ids[lb] for lb in labels]
    think_close_ids = tokenizer("</think>", add_special_tokens=False)["input_ids"]

    device = getattr(model, "device", None) or next(model.parameters()).device
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    preds: list[str] = []
    rows_out: list[dict[str, Any]] = []
    truncated_count = 0

    for rec in records:
        user_aug = format_cue_augmented_user_raw(rec["user_raw"], rec["text"])
        prompt_ids = build_prompt_ids(tokenizer, system_prompt, user_aug, enable_thinking=True)
        prompt_ids, hit = truncate_head_tail(prompt_ids, max_length - max_think_tokens - 8)
        truncated_count += int(hit)

        cur_ids = list(prompt_ids)
        gen_ids: list[int] = []
        for _ in range(max_think_tokens):
            inp = torch.tensor([cur_ids], dtype=torch.long, device=device)
            next_id = int(model(input_ids=inp).logits[0, -1].argmax().item())
            gen_ids.append(next_id)
            cur_ids.append(next_id)
            if len(gen_ids) >= len(think_close_ids) and gen_ids[-len(think_close_ids) :] == think_close_ids:
                break

        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        if "</think>" in gen_text:
            rationale_clean = gen_text.split("</think>")[0].strip()
        else:
            rationale_clean = gen_text.strip()

        suffix_ids = tokenizer(f"{rationale_clean}\n</think>\n", add_special_tokens=False)["input_ids"]
        full_prefix = prompt_ids + suffix_ids
        inp_final = torch.tensor([full_prefix], dtype=torch.long, device=device)
        cand_logits = model(input_ids=inp_final).logits[0, -1, candidate_ids].float()
        probs = torch.softmax(cand_logits, dim=-1).cpu().tolist()
        best_idx = int(np.argmax(probs))
        pred_label = labels[best_idx]
        preds.append(pred_label)

        row = {
            "gold": rec["label"],
            "pred": pred_label,
            "correct": int(pred_label == rec["label"]),
            "rationale": rationale_clean,
            "text": rec["text"],
        }
        for lb, pv in zip(labels, probs):
            row[f"prob_{lb}"] = round(float(pv), 6)
        rows_out.append(row)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    eval_sec = time.perf_counter() - t0
    peak_eval = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    report = M.evaluate([r["label"] for r in records], preds, labels)
    eff = {
        "eval_time_sec": round(eval_sec, 2),
        "infer_samples_per_sec": round(len(records) / eval_sec, 2) if eval_sec else 0.0,
        "peak_eval_vram_gb": round(peak_eval, 3),
        "eval_truncated_count": truncated_count,
    }
    return report, rows_out, eff
