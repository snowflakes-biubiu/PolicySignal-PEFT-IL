# -*- coding: utf-8 -*-
"""07 期公共核心模块（v2.2，全面对齐 G5/G6 最优结论与 max_length=1024）。"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import Trainer, TrainerCallback

PROJECT_ROOT = Path(__file__).resolve().parents[2]
G1G2_SCRIPTS = PROJECT_ROOT / "06_generation_scale_benchmark_G1_G2" / "scripts"
if str(G1G2_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(G1G2_SCRIPTS))

import benchmark_common as C  # noqa: E402
import gpu_guard  # noqa: E402

IL07_ROOT = PROJECT_ROOT / "07_incremental_learning_qwen3_domain_new"
IL07_CONFIG = IL07_ROOT / "configs" / "il_07_config.json"
IL07_DATA_ROOT = IL07_ROOT / "data"
IL07_RESULTS_ROOT = IL07_ROOT / "results"
IL07_LOG_ROOT = IL07_ROOT / "logs"

IL07_ASSETS_ROOT = PROJECT_ROOT / "assets" / "07_incremental_learning_qwen3_domain_new"
IL07_TEACHER_ROOT = IL07_ASSETS_ROOT / "teachers"
IL07_MODEL_ROOT = IL07_ASSETS_ROOT / "models"
IL07_STATE_ROOT = IL07_ASSETS_ROOT / "continual_state"
IL07_SMOKE_ROOT = IL07_ASSETS_ROOT / "smoke_tests"

preprocess = C.preprocess
M = C.M
read_json = C.read_json
write_json = C.write_json
now_stamp = C.now_stamp
set_global_seed = C.set_global_seed
encode_record = C.encode_record
build_prompt_ids = C.build_prompt_ids
truncate_head_tail = C.truncate_head_tail
build_peft_model = C.build_peft_model
make_training_args = C.make_training_args
compute_warmup_steps = C.compute_warmup_steps
evaluate_label_scores = C.evaluate_label_scores
code_fingerprint = C.code_fingerprint
experiment_fingerprint = C.experiment_fingerprint
TARGET_MODULES_MAP = C.TARGET_MODULES_MAP

ERAS = [
    ("T1_1949_1978", 1949, 1978),
    ("T2_1979_1992", 1979, 1992),
    ("T3_1993_2002", 1993, 2002),
    ("T4_2003_2012", 2003, 2012),
    ("T5_2013_2023", 2013, 2023),
]

TRAIN_DOMAINS = {
    1: "经济与财税金融",
    2: "教育",
    3: "卫生健康与食药",
    4: "农业与农村",
    5: "自然资源与生态环境",
    6: "公共安全与应急管理",
}

DOMAIN_KEYWORDS = {
    "经济与财税金融": ["财政", "预算", "决算", "税收", "税务", "税率", "减免", "退税", "国债", "金融", "银行", "证券", "保险", "货币", "外汇", "贷款", "信贷", "价格", "投资", "国有资产", "国企", "审计", "统计", "普查", "国民经济", "小微", "民营", "涉企收费"],
    "教育": ["教育", "学校", "学前", "义务教育", "高中", "职业教育", "高等教育", "院校", "学科", "学位", "研究生", "招生", "考试", "教师", "师范", "教材", "学生", "学籍", "校外培训", "留学", "校园"],
    "卫生健康与食药": ["卫生", "医疗", "医院", "医师", "护士", "公共卫生", "疾病", "传染病", "疫情", "爱国卫生", "妇幼", "中医药", "医药卫生", "药品", "医疗器械", "食品安全", "食品", "化妆品", "生育", "职业病"],
    "农业与农村": ["农业", "农村", "农民", "种植", "畜牧", "渔业", "农垦", "粮食", "种子", "化肥", "农药", "农机", "农产品", "耕地", "农田水利", "灌溉", "林业", "土地改革", "合作化", "人民公社", "承包", "乡村振兴", "扶贫", "脱贫", "三农"],
    "自然资源与生态环境": ["环境保护", "污染", "防治", "排放", "环评", "排污", "气候变化", "碳达峰", "碳中和", "节能减排", "生态", "自然保护区", "国家公园", "森林", "草原", "湿地", "造林", "退耕还林", "水资源", "水利", "河湖", "水土保持", "防汛", "抗旱", "气象", "海洋", "矿产", "土地管理", "测绘", "核安全"],
    "公共安全与应急管理": ["安全生产", "矿山安全", "危险化学品", "烟花爆竹", "事故", "应急", "突发事件", "消防", "自然灾害", "救灾", "防灾减灾", "地震", "森林防火", "特种设备", "治安", "禁毒", "反恐", "户籍", "出入境", "公安"],
}


def era_of(year: int) -> str:
    for name, lo, hi in ERAS:
        if lo <= int(year) <= hi:
            return name
    return "T?"


def norm_text(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).casefold()


def text_key_strong(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or "")).casefold()
    s = re.sub(r"[^\w\u4e00-\u9fff]", "", s)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:20]


def title_key(title: str) -> str:
    normalized = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(title or ""))).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def infer_domain_from_title_or_dept(
    title: str, dept: str, title_label_map: dict[str, str]
) -> str | None:
    tkey = title_key(title)
    if tkey in title_label_map:
        dom = title_label_map[tkey]
        if dom in TRAIN_DOMAINS.values():
            return dom
    combined = f"{title} {dept}"
    best_dom, best_hits = None, 0
    for dom, kws in DOMAIN_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in combined)
        if hits > best_hits:
            best_dom, best_hits = dom, hits
    return best_dom


def resolve_local_model_path(model_name: str) -> str:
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
        if sum(bool(x) for x in (y_hits, c_hits, g_hits, b_hits)) >= 1:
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


def get_il07_system_prompt(task: str, prompt_mode: str) -> str:
    if prompt_mode in {"p2_boundary_sys", "p3_struct_focus"}:
        return _SYS_P2_BOUNDARY_L1 if task == "task1_level1" else _SYS_P2_BOUNDARY_L2
    return preprocess.get_system_prompt(task, "train")


def format_il07_user_input(task: str, record: dict[str, Any], prompt_mode: str, is_encoder: bool = False) -> str:
    text = record["text"].strip()
    if prompt_mode == "p2_boundary_sys":
        return text if is_encoder else f"政策段落：\n{text}\n\n分类标签："
    if prompt_mode == "p3_struct_focus":
        lead, rest = split_lead_and_body(text)
        focus = detect_neutral_conflict_focus(task, text)
        structured_text = f"【首句主干】{lead}\n【展开条款】{rest}" if rest else f"【段落全文】{lead}"
        if is_encoder:
            return f"{structured_text}\n{focus}".strip() if focus else structured_text
        if focus:
            return f"{structured_text}\n【结构审视】{focus}\n\n分类标签："
        return f"{structured_text}\n\n分类标签："
    return text if is_encoder else f"{preprocess.USER_PREFIX}\n{text}"


_HARD_CONFUSERS = {
    "task1_level1": {0: [1, 2], 1: [0, 2], 2: [0, 1]},
    "task2_level2": {0: [3, 1], 1: [2, 3], 2: [3, 1], 3: [2, 1, 0]},
}


class CandidateSubspaceContinualTrainer(Trainer):
    def __init__(
        self,
        *args,
        task_name: str = "task1_level1",
        candidate_token_ids: list[int] | None = None,
        loss_spec: dict[str, Any] | None = None,
        ewc_states: list[dict[str, Any]] | None = None,
        ewc_lambda: float = 0.0,
        ewc_normalize: str = "mean",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.task_name = task_name
        self.candidate_token_ids = candidate_token_ids or []
        self.loss_spec = loss_spec or {
            "use_candidate_subspace": True,
            "full_vocab_anchor": 0.15,
            "label_smoothing": 0.10,
            "margin_weight": 0.0,
            "margin_value": 0.0,
            "rdrop_alpha": 0.0,
        }
        self.confuser_map = _HARD_CONFUSERS.get(task_name, {})
        self.ewc_states = ewc_states or []
        self.ewc_lambda = float(ewc_lambda)
        self.ewc_normalize = ewc_normalize

    def _compute_ewc_penalty(self, model) -> torch.Tensor:
        if not self.ewc_states or self.ewc_lambda <= 0.0:
            return torch.tensor(0.0, device=next(model.parameters()).device)
        named_params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        total_penalty = torch.tensor(0.0, device=next(model.parameters()).device)
        for state in self.ewc_states:
            anchor, fisher = state["anchor"], state["fisher"]
            task_sum = torch.tensor(0.0, device=total_penalty.device)
            count = 0
            for name, param in named_params.items():
                if name not in anchor or name not in fisher:
                    continue
                a = anchor[name].to(param.device, dtype=param.dtype)
                f = fisher[name].to(param.device, dtype=param.dtype)
                diff = param - a
                task_sum = task_sum + (f * diff * diff).sum()
                count += param.numel()
            if self.ewc_normalize in {"mean", "param"} and count > 0:
                task_sum = task_sum / float(count)
            total_penalty = total_penalty + task_sum
        if self.ewc_normalize == "task" and len(self.ewc_states) > 0:
            total_penalty = total_penalty / float(len(self.ewc_states))
        return 0.5 * self.ewc_lambda * total_penalty

    def _extract_k_logits_and_targets(
        self, logits: torch.Tensor, labels: torch.Tensor, need_full_vocab: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if logits.dim() == 2:
            return logits.float(), labels, None

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        valid_mask = shift_labels != -100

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
        k_logits_list, k_targets_list = [], []
        for b_idx in range(batch_size):
            pos_indices = torch.nonzero(valid_mask[b_idx], as_tuple=False).squeeze(-1)
            last_pos = int(pos_indices[-1].item()) if pos_indices.numel() > 0 else 0
            tok_id = int(shift_labels[b_idx, last_pos].item())
            k_logits_list.append(shift_logits[b_idx, last_pos, cand_ids_t].float())
            k_targets_list.append(
                self.candidate_token_ids.index(tok_id) if tok_id in self.candidate_token_ids else 0
            )
        return (
            torch.stack(k_logits_list, dim=0),
            torch.tensor(k_targets_list, device=logits.device, dtype=torch.long),
            full_vocab_vec,
        )

    def _compute_k_space_loss_vec(self, k_logits: torch.Tensor, k_targets: torch.Tensor) -> torch.Tensor:
        ls = float(self.loss_spec.get("label_smoothing", 0.0))
        ce_vec = F.cross_entropy(k_logits, k_targets, reduction="none", label_smoothing=ls)
        m_weight = float(self.loss_spec.get("margin_weight", 0.0))
        m_val = float(self.loss_spec.get("margin_value", 1.0))
        if m_weight > 0.0 and self.confuser_map:
            penalties = []
            for i in range(k_logits.size(0)):
                y = int(k_targets[i].item())
                confusers = self.confuser_map.get(y, [])
                if not confusers:
                    penalties.append(torch.tensor(0.0, device=k_logits.device))
                    continue
                z_y = k_logits[i, y]
                z_conf_max = k_logits[i, confusers].max()
                penalties.append(F.relu(m_val - (z_y - z_conf_max)))
            ce_vec = ce_vec + m_weight * torch.stack(penalties, dim=0)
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
                attn = None if logits.dim() == 2 else inputs.get("attention_mask")
                if attn is not None:
                    real_last = (attn.sum(dim=1) - 2).clamp(min=0)
                    max_len = attn.size(1)
                    keep = max(1, int((max_len - real_last.min()).item()))
                    inputs2 = {k: v for k, v in inputs.items() if k != "labels"}
                    outputs2 = model(**inputs2, logits_to_keep=keep)
                    logits2 = outputs2.get("logits")
                    cand = torch.tensor(self.candidate_token_ids, device=logits2.device, dtype=torch.long)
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
                kl_sym = 0.5 * (
                    F.kl_div(p1, p2.exp(), reduction="none").sum(dim=-1)
                    + F.kl_div(p2, p1.exp(), reduction="none").sum(dim=-1)
                )
                loss_vec = loss_vec + rdrop_alpha * kl_sym

        if weights is not None:
            weights = weights.to(loss_vec.device, dtype=loss_vec.dtype)
            ce_loss = (loss_vec * weights).sum() / weights.sum().clamp(min=1.0)
        else:
            ce_loss = loss_vec.mean()

        if model.training and self.ewc_states and self.ewc_lambda > 0.0:
            loss = ce_loss + self._compute_ewc_penalty(model)
        else:
            loss = ce_loss
        return (loss, outputs) if return_outputs else loss


class BestStageCheckpointCallback(TrainerCallback):
    def __init__(self, eval_fn, eval_every_steps: int, is_peft: bool):
        self.eval_fn = eval_fn
        self.eval_every_steps = max(1, int(eval_every_steps))
        self.is_peft = is_peft
        self.best_score = -1.0
        self.best_step = 0
        self.best_state: dict[str, torch.Tensor] | None = None

    def _snapshot(self, model) -> dict[str, torch.Tensor]:
        if self.is_peft:
            return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def restore_best(self, model) -> None:
        if self.best_state is None:
            return
        if self.is_peft:
            pmap = dict(model.named_parameters())
            for k, t in self.best_state.items():
                if k in pmap:
                    pmap[k].data.copy_(t.to(pmap[k].device))
        else:
            model.load_state_dict({k: v.to(model.device) for k, v in self.best_state.items()})

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is None or state.global_step <= 0:
            return
        if state.global_step % self.eval_every_steps == 0 or state.global_step >= state.max_steps:
            acc = float(self.eval_fn(model))
            if acc >= self.best_score:
                self.best_score = acc
                self.best_step = int(state.global_step)
                self.best_state = self._snapshot(model)


def make_weighted_collate_fn(pad_token_id: int, pad_to_multiple_of: int = 8):
    def collate_fn(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        raw_max = max(len(f["input_ids"]) for f in features)
        if pad_to_multiple_of and pad_to_multiple_of > 1:
            max_len = ((raw_max + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        else:
            max_len = raw_max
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


def compute_continual_metrics(acc_matrix: dict[int, dict[int, float]], final_stage: int) -> dict[str, Any]:
    final_row = acc_matrix.get(final_stage, {})
    if not final_row:
        return {"FAA": 0.0, "AF": 0.0, "BWT": 0.0}
    faa = sum(final_row[j] for j in range(1, final_stage + 1)) / float(final_stage)
    if final_stage <= 1:
        return {"FAA": round(faa, 4), "AF": 0.0, "BWT": 0.0}

    forgetting_list, bwt_list = [], []
    for j in range(1, final_stage):
        hist_vals = [acc_matrix[l][j] for l in range(j, final_stage) if l in acc_matrix and j in acc_matrix[l]]
        peak = max(hist_vals) if hist_vals else final_row[j]
        diag = acc_matrix.get(j, {}).get(j, final_row[j])
        forgetting_list.append(peak - final_row[j])
        bwt_list.append(final_row[j] - diag)

    return {
        "FAA": round(faa, 4),
        "AF": round(sum(forgetting_list) / len(forgetting_list), 4),
        "BWT": round(sum(bwt_list) / len(bwt_list), 4),
    }
