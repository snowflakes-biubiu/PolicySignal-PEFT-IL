# -*- coding: utf-8 -*-
"""G5 公共核心模块：
1. 基于 06_TOP5_ERRORS.xlsx (E001–E099) 实证检验的分句结构拆解与中立冲突焦点提取（零误伤偏向）；
2. 三级提示词体系：p1_compact (去噪极简)、p2_boundary_sys (系统提示词边界重定向)、p3_struct_focus (主次分句+中立冲突焦点)；
3. 候选标签子空间对齐损失 (Candidate-Subspace CE) + K类真实标签平滑 + 易混对间隔惩罚 (Margin) + R-Drop 一致性正则。
"""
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

G5_ROOT = PROJECT_ROOT / "06_generation_scale_benchmark_G5"
G5_CONFIG = G5_ROOT / "configs" / "g5_matrix.json"
G5_RESULTS_ROOT = G5_ROOT / "results"
G5_LOG_ROOT = G5_ROOT / "logs"
G5_ASSETS_ROOT = PROJECT_ROOT / "assets" / "06_generation_scale_benchmark_G5"
G5_MODEL_ROOT = G5_ASSETS_ROOT / "models"
G5_SMOKE_ROOT = G5_ASSETS_ROOT / "smoke_tests"

G3_DATA_ROOT = PROJECT_ROOT / "06_generation_scale_benchmark_G3" / "data" / "g3"
G3_SSL_DATA_ROOT = PROJECT_ROOT / "06_generation_scale_benchmark_G3_SSL" / "data" / "g3_ssl"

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


def resolve_train_dataset(
    task: str, data_source: str, per_class: int
) -> tuple[list[dict[str, Any]], str, Path]:
    if data_source == "g3_ssl":
        path = G3_SSL_DATA_ROOT / task / f"train_per_class_{per_class}.jsonl"
    elif data_source == "g3":
        path = G3_DATA_ROOT / task / f"train_per_class_{per_class}.jsonl"
    else:
        raise ValueError(f"未知 data_source={data_source!r}")

    if not path.is_file():
        gold_limit = 200 if task == "task1_level1" else 300
        if data_source == "g3" and per_class == gold_limit:
            rows = [{**r, "source": "gold"} for r in preprocess.load_split(task, "train")]
            raw = json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")
            return rows, hashlib.sha256(raw).hexdigest()[:16], Path("gold_in_memory")
        raise FileNotFoundError(f"未找到训练集文件: {path}")

    records = read_jsonl(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return records, sha, path


# ---------------------------------------------------------------------------
# 1. 基于 E001–E099 实证校准的信号词典与中立冲突焦点检测（杜绝单向偏向误伤）
# ---------------------------------------------------------------------------

_L1_SIGNALS = {
    "R_redline": re.compile(
        r"(禁止新建|禁止|严禁|不得设定|不得用|不得违反|不得侵占|不得减损|不得作为|不得拒绝|不得由一个单位独占|不准|一律停止)"
    ),
    "W_penalty_auth": re.compile(
        r"(处警告|处.{0,8}(?:拘留|罚款|处分)|依法追究刑事责任|由.{0,12}(?:机关|中心|部门).{0,8}(?:处分|处罚|不予受理)|追究.{0,6}责任)"
    ),
    "N_nongov_or_past": re.compile(
        r"(医师应当|对急危患者|劳动争议发生后|当事人应当|当事人不得|开展了.{0,8}调查摸底|免税入境|复运出境|办理手续|可提出申办申请|联系方式如下)"
    ),
    "W_mandate": re.compile(
        r"(应当配套|应当按照|必须执行|必须按照|提倡联合引进|加强.{0,6}(?:管理|监督)|消除影响|恢复名誉)"
    ),
}

_L2_SIGNALS = {
    "Y_press_accountability": re.compile(
        r"(全面推进|健全责任机制|绩效考核|考核挂钩|考核结果|层层分解|责任分解|督导.+按期|限期|封锁期间.+限制性措施|必须在推广地区经过试验|给予表彰和奖励|给予补助、抚恤|严厉打击|立即送指定医院|配齐配强|积极扶持)"
    ),
    "C_flex_pilot": re.compile(
        r"(试点|试评估|示范区|示范校|示范创建|因地制宜|多种形式|多种方式|多种渠道|结合当地实际|结合本地区实际|符合实际|根据本行政区域内.+范围内.+确定|斟酌情形|选择部分|选定部分)"
    ),
    "G_cond_exploratory": re.compile(
        r"(有条件的地方|有条件的|具备条件的|符合条件的|适时开展|适时调整|适时|适度提高|适度优先|适当提高|可适当|必要时.{0,6}(?:可|集中|重点)|暂按原价|协商决定|选择和补充余地|批准，可以由.{0,25}自行管理|深入研究.+推进.+出台|逐步予以解决|期限可以缩短)"
    ),
    "B_routine_authority": re.compile(
        r"(物价分级管理权限|认真审查.+资金来源|分期付款|合同.+赔偿条款|建立国家统一的.+信息网络|能够复垦的土地|拨交价格)"
    ),
}


def split_lead_and_body(text: str) -> tuple[str, str]:
    """将政策段落切分为 [首句主干] 与 [后续展开/附带条款]。"""
    cleaned = text.strip()
    clauses = [c.strip() for c in re.split(r"(?<=[。；;！!\n])", cleaned) if c.strip()]
    if len(clauses) <= 1:
        return cleaned, ""
    if len(clauses[0]) <= 18 and len(clauses) >= 2:
        lead = clauses[0] + clauses[1]
        rest = "".join(clauses[2:]).strip()
    else:
        lead = clauses[0]
        rest = "".join(clauses[1:]).strip()
    return lead, rest


def detect_neutral_conflict_focus(task: str, text: str) -> str:
    """检测跨类别信号共存并生成完全中立的结构化审视焦点（绝不硬编码单向结论，防止误伤）。"""
    lead, _ = split_lead_and_body(text)
    focus_items: list[str] = []

    if task == "task1_level1":
        r_hits = list(dict.fromkeys(_L1_SIGNALS["R_redline"].findall(text)))
        p_hits = list(dict.fromkeys(_L1_SIGNALS["W_penalty_auth"].findall(text)))
        n_hits = list(dict.fromkeys(_L1_SIGNALS["N_nongov_or_past"].findall(text)))
        w_hits = list(dict.fromkeys(_L1_SIGNALS["W_mandate"].findall(text)))

        if p_hits:
            focus_items.append(
                f"执法/处分权责核查：检测到({', '.join(p_hits[:2])})，请甄别该句是“赋予行政机关进行处罚/不予受理的职权规定(W)”还是“直接禁止行为红线(R)”。"
            )
        if n_hits:
            focus_items.append(
                f"受众与时态核查：检测到({', '.join(n_hits[:2])})，请甄别受众是否为“医师/患者/当事人等非政府主体或既往摸底汇报/通关申办流程(N)”还是“现行上对下政府指令(W/R)”。"
            )
        if r_hits and w_hits and not n_hits:
            r_in_lead = bool(_L1_SIGNALS["R_redline"].search(lead))
            pos_tag = "首句主干含禁令词" if r_in_lead else "禁令词位于句末/从句"
            focus_items.append(
                f"W/R复合句核查({pos_tag})：同时出现禁令表述({', '.join(r_hits[:2])})与推进/规范要求({', '.join(w_hits[:2])})，"
                "请判断全段主旨是设定准入/管理红线(R)，还是推广合作并在末尾重申共享义务(W)。"
            )
    else:
        y_hits = list(dict.fromkeys(_L2_SIGNALS["Y_press_accountability"].findall(text)))
        c_hits = list(dict.fromkeys(_L2_SIGNALS["C_flex_pilot"].findall(text)))
        g_hits = list(dict.fromkeys(_L2_SIGNALS["G_cond_exploratory"].findall(text)))
        b_hits = list(dict.fromkeys(_L2_SIGNALS["B_routine_authority"].findall(text)))

        active_groups = sum(bool(x) for x in (y_hits, c_hits, g_hits, b_hits))
        if active_groups >= 1:
            parts = []
            if y_hits:
                y_pos = "主干" if _L2_SIGNALS["Y_press_accountability"].search(lead) else "句中/句末"
                parts.append(f"施压/考核/刚性要素[{y_pos}: {'/'.join(y_hits[:2])}]")
            if c_hits:
                c_pos = "主干" if _L2_SIGNALS["C_flex_pilot"].search(lead) else "句中/句末"
                parts.append(f"试点/灵活区域要素[{c_pos}: {'/'.join(c_hits[:2])}]")
            if g_hits:
                g_pos = "主干" if _L2_SIGNALS["G_cond_exploratory"].search(lead) else "句中/句末"
                parts.append(f"条件保留/适度适时/协商要素[{g_pos}: {'/'.join(g_hits[:2])}]")
            if b_hits:
                b_pos = "主干" if _L2_SIGNALS["B_routine_authority"].search(lead) else "句中/句末"
                parts.append(f"常规权限/财务合同要素[{b_pos}: {'/'.join(b_hits[:2])}]")
            focus_items.append(
                "多维信号句位结构：" + "；".join(parts) + "。请依据“全段核心语用重心高于局部附带抓手或例外但书”原则裁定唯一主类。"
            )

    return " ".join(focus_items)


# ---------------------------------------------------------------------------
# 2. 三级提示词体系 (p1_compact / p2_boundary_sys / p3_struct_focus)
# ---------------------------------------------------------------------------

_SYS_P1_COMPACT_L1 = (
    "你是中国政府政策文本信号分类专家。请将输入的政策段落归类为以下三类之一：\n"
    "- W（肯定性行政指令：上级对下级政府/部门的任务部署、管理要求或执法处罚赋权）\n"
    "- R（禁止性行政指令：明确包含禁止、严禁、不得等实质性管理红线或准入禁令）\n"
    "- N（无指令/中性文本：背景陈述、既往工作摸底总结、常规办事通关流程，或受众为医师/个人/当事人的非政府内部义务）\n"
    "请直接输出单个分类标签（W、R 或 N）："
)

_SYS_P1_COMPACT_L2 = (
    "你是中国政府政策指令细粒度信号分类专家。请将输入的肯定性指令段落归类为以下四类之一：\n"
    "- B（黑箱/常规赋权：明确的制度建设、权限划分、资金与价格核算规则，无施压考核、无地方试点、无条件保留）\n"
    "- Y（黄箱/刚性施压：包含全面推进、健全责任机制、绩效考核挂钩、督查问责、限期完成、表彰抚恤或严厉打击等高压指令）\n"
    "- C（炭箱/弹性必行：任务明确必行，但授权地方因地制宜、采取多种形式、开展试点示范或结合实际制定补充规定）\n"
    "- G（灰箱/模糊试探：落脚点带有“有条件的地方、适时、适度、必要时、协商决定、允许更多选择余地、深入研究推进出台”等保留条件或探索余地）\n"
    "请直接输出单个分类标签（B、Y、C 或 G）："
)

_SYS_P2_BOUNDARY_L1 = (
    "你是中国政府政策文本信号分类专家，需将政策段落精准归为 W、R 或 N。面对复合长难句时，必须严格执行以下三条边界消歧准则：\n"
    "1. 【实质禁令(R) vs 合作共享义务(W)】：若段落核心设定了产业准入或行政红线（如“禁止新建高硫矿井”“规范性文件不得设定行政许可/处罚”“名称不得用代号”“招标不得违反原则”），即使后文附带配套改造要求，仍判 R；但若全段旨在提倡联合技术攻关，仅末句要求“成果归参加单位共享、不得由一单位独占”，主旨属积极合作部署，判 W。\n"
    "2. 【执法处分授权归 W】：凡规定“泄露秘密由机关处警告/拘留/追究刑责”或“行政部门不予受理申请”，均属赋予国家机关的法定执法与审查职权，判 W 而非 R。\n"
    "3. 【非政府受众与既往汇报归 N】：凡受众为“医师、急危患者、劳动争议当事人”的行业/个人行为义务，或属于“开展了调查摸底工作”等既往工作回顾、以及登山免税入境/项目申报材料提交等常规办事手续说明，均非上对下政府指令，判 N。\n"
    "请直接输出唯一标签（W、R 或 N）："
)

_SYS_P2_BOUNDARY_L2 = (
    "你是中国政府政策指令细粒度信号分类专家，需区分 B、Y、C、G 四类信号。针对同时包含多类触发词的复合段落，必须依据“全段核心语用重心高于局部抓手/但书”执行以下四条消歧准则：\n"
    "1. 【G(条件保留/试探) vs C(必行试点)】：看落地前提是否受限——若落脚点为“适时开展评估、深入研究推进尽快出台、支持/鼓励有条件的地方建设或设立基金、允许地方有更多选择余地、经批准可自行管理、协商决定”，说明未作刚性一刀切要求，判 G；反之，若主干已下达必行定量示范任务（如“完成1-2个应用示范区”“完成资产管理试点”“结合当地实际作补充规定”或自治机关“采取多种形式发展民族教育”），仅对从属次要对象附带“有条件的”，判 C。\n"
    "2. 【Y(刚性施压/考核激励) vs C(局部试点方式)】：若全段主旨是“全面推进培育工程、健全脱贫责任机制、强化差异化绩效考核挂钩、配齐配强监察队伍、严厉打击违法或实施表彰抚恤”，句中出现的“为试点企业提供指导、开展金融扶贫示范区、采取多种渠道培训”仅为服务于刚性主干的抓手，判 Y 而非 C。\n"
    "3. 【B(常规权限/核算制度) vs G(末尾法定但书)】：若全段主体是规定“财政审查小钱柜资金、税控装置分期付款、出口物价分级审批权限或进出口原辅料拨交计价”，句末附带的“可适当增加派购、必要时可暂按原价计算”仅属法定例外但书条款，保持主干 B。\n"
    "请直接输出唯一标签（B、Y、C 或 G）："
)


def get_g5_system_prompt(task: str, prompt_mode: str) -> str:
    if prompt_mode == "p1_compact":
        return _SYS_P1_COMPACT_L1 if task == "task1_level1" else _SYS_P1_COMPACT_L2
    if prompt_mode in {"p2_boundary_sys", "p3_struct_focus"}:
        return _SYS_P2_BOUNDARY_L1 if task == "task1_level1" else _SYS_P2_BOUNDARY_L2
    return preprocess.get_system_prompt(task, "train")


def format_g5_user_input(task: str, record: dict[str, Any], prompt_mode: str, is_encoder: bool = False) -> str:
    text = record["text"].strip()
    if prompt_mode in {"p1_compact", "p2_boundary_sys"}:
        return text if is_encoder else f"政策段落：\n{text}\n\n分类标签："

    if prompt_mode == "p3_struct_focus":
        lead, rest = split_lead_and_body(text)
        focus = detect_neutral_conflict_focus(task, text)
        if rest:
            structured_text = f"【首句主干】{lead}\n【展开条款】{rest}"
        else:
            structured_text = f"【段落全文】{lead}"

        if is_encoder:
            return f"{structured_text}\n{focus}".strip() if focus else structured_text

        if focus:
            return f"{structured_text}\n【结构审视】{focus}\n\n分类标签："
        return f"{structured_text}\n\n分类标签："

    return record.get("user_raw", text)


# ---------------------------------------------------------------------------
# 3. 候选标签子空间对齐损失 + 易混对间隔惩罚 (Margin) + R-Drop 一致性正则
# ---------------------------------------------------------------------------

_HARD_CONFUSERS = {
    "task1_level1": {
        0: [1, 2],  # Gold=W: 易混 R, N
        1: [0, 2],  # Gold=R: 易混 W, N
        2: [0, 1],  # Gold=N: 易混 W, R
    },
    "task2_level2": {
        0: [3, 1],     # Gold=B: 最易误判为 G, Y (E008, E009, E012, E036)
        1: [2, 3],     # Gold=Y: 最易误判为 C, G (E001, E010, E019, E021, E026)
        2: [3, 1],     # Gold=C: 最易误判为 G, Y (E011, E014, E018, E031, E033, E039, E040)
        3: [2, 1, 0],  # Gold=G: 最易误判为 C, Y, B (E002, E003, E005, E007, E023, E024, E027, E028, E029)
    },
}


class CandidateSubspaceTrainer(Trainer):
    """对齐评测空间的训练器：
    - 对 CausalLM 提取目标位置候选标签子空间 logits [batch_size, K]，使 Label Smoothing (0.08~0.10)、
      易混边界 Margin 惩罚与 R-Drop 双次前向 KL 正则严格作用在 K 个候选类别上；
    - 同时兼容 Encoder (RoBERTa-large) 的 2D logits [batch_size, K]。
    """

    def __init__(
        self,
        *args,
        task_name: str = "task2_level2",
        candidate_token_ids: list[int] | None = None,
        loss_spec: dict[str, Any] | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.task_name = task_name
        self.candidate_token_ids = candidate_token_ids or []
        self.loss_spec = loss_spec or {
            "use_candidate_subspace": False,
            "label_smoothing": 0.0,
            "margin_weight": 0.0,
            "margin_value": 0.0,
            "rdrop_alpha": 0.0,
        }
        self.confuser_map = _HARD_CONFUSERS.get(task_name, {})

    def _extract_k_logits_and_targets(
        self, logits: torch.Tensor, labels: torch.Tensor, need_full_vocab: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """从 2D (Encoder) 或 3D (CausalLM) 输出中提取 [N, K] 候选类 logits 与 [N] 类别索引(0..K-1)。

        R-Drop 的第二次前向只需要候选子空间 logits；若仍计算全词表 CE，
        4B 的 [B, 768, 151936] 会撑爆 24G，因此用 need_full_vocab=False 跳过。
        """
        if logits.dim() == 2:
            return logits.float(), labels, None

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        valid_mask = shift_labels != -100  # [B, L-1]

        full_vocab_vec = None
        if need_full_vocab:
            vocab_loss_flat = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view(shift_labels.size())
            vf = valid_mask.float()
            full_vocab_vec = (vocab_loss_flat * vf).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0)

        if not self.loss_spec.get("use_candidate_subspace", False) or not self.candidate_token_ids:
            return shift_logits, shift_labels, full_vocab_vec

        batch_size = shift_labels.size(0)
        cand_ids_t = torch.tensor(self.candidate_token_ids, device=logits.device, dtype=torch.long)
        k_logits_list = []
        k_targets_list = []
        for b_idx in range(batch_size):
            pos_indices = torch.nonzero(valid_mask[b_idx], as_tuple=False).squeeze(-1)
            last_pos = int(pos_indices[-1].item()) if pos_indices.numel() > 0 else 0
            tok_id = int(shift_labels[b_idx, last_pos].item())
            k_vec = shift_logits[b_idx, last_pos, cand_ids_t].float()
            k_logits_list.append(k_vec)
            if tok_id in self.candidate_token_ids:
                k_targets_list.append(self.candidate_token_ids.index(tok_id))
            else:
                k_targets_list.append(0)

        k_logits = torch.stack(k_logits_list, dim=0)  # [B, K]
        k_targets = torch.tensor(k_targets_list, device=logits.device, dtype=torch.long)
        return k_logits, k_targets, full_vocab_vec

    def _compute_k_space_loss_vec(
        self, k_logits: torch.Tensor, k_targets: torch.Tensor
    ) -> torch.Tensor:
        ls = float(self.loss_spec.get("label_smoothing", 0.0))
        ce_vec = F.cross_entropy(k_logits, k_targets, reduction="none", label_smoothing=ls)

        m_weight = float(self.loss_spec.get("margin_weight", 0.0))
        m_val = float(self.loss_spec.get("margin_value", 1.0))
        if m_weight > 0.0 and self.confuser_map:
            margin_penalties = []
            for i in range(k_logits.size(0)):
                y = int(k_targets[i].item())
                confusers = self.confuser_map.get(y, [])
                if not confusers:
                    margin_penalties.append(torch.tensor(0.0, device=k_logits.device))
                    continue
                z_y = k_logits[i, y]
                z_conf_max = k_logits[i, confusers].max()
                pen = F.relu(m_val - (z_y - z_conf_max))
                margin_penalties.append(pen)
            margin_vec = torch.stack(margin_penalties, dim=0)
            ce_vec = ce_vec + m_weight * margin_vec
        return ce_vec

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        weights = inputs.pop("sample_weight", None)
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")

        if logits.dim() == 3 and not self.loss_spec.get("use_candidate_subspace", False):
            _, _, loss_vec = self._extract_k_logits_and_targets(logits, labels)
        else:
            k_logits1, k_targets, full_vocab_vec = self._extract_k_logits_and_targets(logits, labels)
            loss_vec = self._compute_k_space_loss_vec(k_logits1, k_targets)
            if full_vocab_vec is not None:
                anchor_w = float(self.loss_spec.get("full_vocab_anchor", 0.15))
                loss_vec = (1.0 - anchor_w) * loss_vec + anchor_w * full_vocab_vec

            rdrop_alpha = float(self.loss_spec.get("rdrop_alpha", 0.0))
            if rdrop_alpha > 0.0 and model.training:
                # Encoder（2D logits）不支持 logits_to_keep，直接第二次前向；
                # CausalLM 只保留覆盖各样本真实末位的窗口，避免再生成 [B, L, V] 全词表 logits。
                attn = None if logits.dim() == 2 else inputs.get("attention_mask")
                if attn is not None:
                    real_last = (attn.sum(dim=1) - 2).clamp(min=0)  # 对齐 shift_logits 中预测标签的前一位
                    max_len = attn.size(1)
                    keep = max(1, int((max_len - real_last.min()).item()))
                    inputs2 = {k: v for k, v in inputs.items() if k != "labels"}
                    outputs2 = model(**inputs2, logits_to_keep=keep)
                    logits2 = outputs2.get("logits")
                    cand = torch.tensor(
                        self.candidate_token_ids, device=logits2.device, dtype=torch.long
                    )
                    offset = max_len - keep
                    idx = (real_last - offset).clamp(min=0, max=keep - 1).long()
                    k_logits2 = logits2[
                        torch.arange(logits2.size(0), device=logits2.device), idx
                    ][:, cand].float()
                else:
                    outputs2 = model(**inputs)
                    k_logits2, _, _ = self._extract_k_logits_and_targets(
                        outputs2.get("logits"), labels, need_full_vocab=False
                    )
                loss_vec2 = self._compute_k_space_loss_vec(k_logits2, k_targets)
                loss_vec = 0.5 * (loss_vec + loss_vec2)

                p1 = F.log_softmax(k_logits1, dim=-1)
                p2 = F.log_softmax(k_logits2, dim=-1)
                kl_12 = F.kl_div(p1, p2.exp(), reduction="none").sum(dim=-1)
                kl_21 = F.kl_div(p2, p1.exp(), reduction="none").sum(dim=-1)
                kl_sym = 0.5 * (kl_12 + kl_21)
                loss_vec = loss_vec + rdrop_alpha * kl_sym

        if weights is not None:
            weights = weights.to(loss_vec.device, dtype=loss_vec.dtype)
            loss = (loss_vec * weights).sum() / weights.sum().clamp(min=1.0)
        else:
            loss = loss_vec.mean()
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