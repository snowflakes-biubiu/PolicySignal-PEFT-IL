# -*- coding: utf-8 -*-
"""领域增量重建 Step 1 公共底座（纯 Python + pandas/pyarrow + openai，不依赖 torch）。

提供：
1. 项目路径探测、全量 Parquet 语料定位、HF 金标 snapshot 定位；
2. 14 领域 boundary-v4 定义加载（支持 lite 精简省 token 版与 full 全量版）；
3. 时间段分期（T1–T5）与最大余数法按权重分列配额（largest_remainder_allocate）；
4. 强文本去重键（text_key_strong）、标题哈希（title_key）、正文首尾截断（truncate_snippet）；
5. OpenAI 兼容外部 API（千问/Kimi/DeepSeek 等）密钥加载、批量请求重试与 JSON 数组解析。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

# 路径：scripts/prepare/domain_step1 -> 07_incremental_learning_qwen3_time -> PROJECT_ROOT
STEP1_DIR = Path(__file__).resolve().parent
IL07_ROOT = STEP1_DIR.parents[2]
PROJECT_ROOT = IL07_ROOT.parent
OUT_DATA_DIR = IL07_ROOT / "data" / "domain_step1"

ERAS: list[tuple[str, int, int]] = [
    ("T1_1949_1978", 1949, 1978),
    ("T2_1979_1992", 1979, 1992),
    ("T3_1993_2002", 1993, 2002),
    ("T4_2003_2012", 2003, 2012),
    ("T5_2013_2023", 2013, 2023),
]
ERA_NAMES: list[str] = [e[0] for e in ERAS]

TRAIN_DOMAINS: dict[int, str] = {
    1: "经济与财税金融",
    2: "教育",
    3: "卫生健康与食药",
    4: "农业与农村",
    5: "自然资源与生态环境",
    6: "公共安全与应急管理",
}

FALLBACK_DOMAINS: list[str] = [
    "经济与财税金融",
    "商贸与市场监管",
    "农业与农村",
    "工业能源与信息化",
    "科学技术",
    "教育",
    "文化旅游体育",
    "卫生健康与食药",
    "劳动就业与社会保障",
    "交通与城乡建设",
    "自然资源与生态环境",
    "公共安全与应急管理",
    "政务与法治",
    "国防外交与国家安全",
]
DOMAIN_UNSURE = "无法归类"

# 省 Token 精简版 boundary-v4 14 域核心边界（供 step1a_annotate_gold_domains --prompt-mode lite 使用）
LITE_14_DOMAIN_DEFS = """- 经济与财税金融：宏观规划、经济体制/国企改革、财政预算转移支付、税收征管退税、国债、银行证券保险金融、价格总政策、投资、统计普查、审计、小微民营减负。（不含外贸海关→商贸；具体行业产业→该行业）
- 商贸与市场监管：外贸进出口、关税海关、外资自贸区、国内商贸流通物流、工商注册、反垄断、商标广告、价格执法、质检通用标准计量。（不含退税→经济；食药→卫生健康）
- 农业与农村：种植畜牧渔业农垦、粮食购销储备、种子化肥农机、农产品安全、农业补贴、农田水利、耕地保护、林业产业、土改合作化、农村土地承包、乡村振兴扶贫脱贫。（不含农村公路电网教育医疗养老→对应专业域；森林湿地保护→自然资源生态）
- 工业能源与信息化：工业运行、制造业、钢铁化工轻工、医药工业政策、电子软件通信互联网基建、煤炭油气电力新能源能源节约、矿业产业、技改淘汰落后产能。（不含科研→科技；排污监管→自然资源生态；安全生产→公共安全）
- 科学技术：研发计划专项、科技体制改革、科研机构实验室、科技人才奖励、成果转化、高新区、科研经费、科普、专利知识产权。（不含高校招生学位→教育；工业技改→工业能源）
- 教育：学前/义务/高中/职业/高等教育、院校设置更名、招生考试学位、教师师范、教材课程、学生资助学籍、校外培训、留学、教育经费、校园管理。（不含毕业生就业/技能培训→劳动社保；高校科研→科技；校园食安→卫生健康）
- 文化旅游体育：文艺创作、文化产业、图书馆博物馆文物非遗、新闻出版广电网络视听、版权、旅游景区、竞技体育全民健身。（不含学校体育→教育；意识形态宣传→政务法治）
- 卫生健康与食药：医疗机构医院、医师护士、公共卫生传染病疫情防控、妇幼中医药、医改、药品医疗器械监管、食品安全保健食品、化妆品、生育计生、职业病。（不含医保→劳动社保；医药工业→工业能源；农产品→农业）
- 劳动就业与社会保障：就业再就业、劳动合同工资、职业技能培训、农民工权益、社保(养老医疗失业工伤生育)、退休养老服务、低保救助福利、民政殡葬婚姻、退役军人优抚安置。（不含住房保障→交通建设；救灾→公共安全）
- 交通与城乡建设：铁公水航管道邮政快递、城市公交轨交、道路运输驾照、城乡规划、市政道路供水燃气垃圾处理设施、建筑业工程施工、房地产住房保障公积金。（不含污染排放监管/防汛水利→自然资源生态）
- 自然资源与生态环境：大气水土固废污染防治、环评排污许可、双碳气候、生态修复保护区、森林草原湿地造林、水资源大型水利防汛抗旱、气象海洋、矿产土地管理、测绘、核安全。（不含工业节能→工业能源；灾害救援→公共安全）
- 公共安全与应急管理：安全生产(矿山危化烟花特种设备)、事故调查、应急预案突发事件、消防、自然灾害救援救灾防灾减灾地震森林防火、社会治安禁毒反恐户籍出入境。（不含疫情防控→卫生健康；食品安全→卫生健康）
- 政务与法治：党政机构改革编制、公务员干部人事任免考核、行政审批放管服、立法普法行政复议执法监督、政务公开电子政务、反腐倡廉纪检巡视、人大政协统战民族宗教、综合表彰纪念。
- 国防外交与国家安全：国防建设军事军工兵役、外交外事条约领事港澳台侨务、国家政治安全反间谍保密边界海防。"""

# 省 Token 精简版 6 训练域核心边界（供 step1c_verify_pool_domains_api --prompt-mode lite 使用）
LITE_6_DOMAIN_DEFS = """- 经济与财税金融：宏观经济规划、财政预算转移支付、税收征管退税、国债金融(银行/证券/保险/外汇)、投资、国企改革、统计普查、审计、涉企减负。（不含外贸市场监管、具体行业产业政策、劳动社保）
- 教育：学前/义务/高中/职业/高等教育、院校设置、招生考试学位、教师师范、教材课程、学生资助学籍、校外培训、留学、教育经费、校园管理。（不含毕业生就业/成人技能培训→劳动社保；校园食安→卫生健康）
- 卫生健康与食药：医疗机构医院管理、医师护士、公卫传染病疫情防控、妇幼中医药、医改、药品医疗器械、食品安全保健食品、化妆品、生育计生、职业病。（不含医保→劳动社保；医药工业→工业能源；农产品质量→农业）
- 农业与农村：种植畜牧渔业农垦、粮食购销储备、种子化肥农机、农产品安全、农业补贴、农田水利、耕地、林业产业、农村土地承包、乡村振兴扶贫脱贫。（不含农村公路/电网/教育/医疗/养老及森林湿地生态保护）
- 自然资源与生态环境：大气水土固废污染防治、环评排污许可、双碳气候、生态保护修复、自然保护区森林湿地造林、水资源大型水利防汛抗旱、气象海洋、矿产土地管理、测绘、核安全。（不含灾害救援→公共安全；工业技改→工业能源）
- 公共安全与应急管理：安全生产(矿山/危化品/烟花/特种设备)、事故调查、应急管理突发事件、消防、自然灾害救援救灾防灾减灾地震森林防火、社会治安禁毒反恐户籍出入境。（不含疫情防控、食品安全→卫生健康）"""

BOILERPLATE_RE = re.compile(
    r"^(抄送|主题词|附件|印发|签发|校对|共印|联系人|责任编辑|打字|份数|主送|分送)|"
    r"(现通知如下|请遵照执行|特此通知|特此批复|本办法自.*施行|本规定自.*施行|"
    r"以上报告如无不妥|附件：|联系人及电话|抄送：)"
)

DEFAULT_BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL",
    os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com"),
)
DEFAULT_MODEL = os.getenv("DOMAIN_CLASSIFICATION_MODEL", "deepseek-flash")


def build_thinking_extra_body(base_url: str, enable_thinking: bool) -> dict[str, Any] | None:
    """返回关闭思考所需的 extra_body；DeepSeek 用 thinking:{type:disabled}，其余端点用 enable_thinking:false。"""
    if enable_thinking:
        return None
    if "deepseek.com" in (base_url or "").lower():
        return {"thinking": {"type": "disabled"}}
    return {"enable_thinking": False}


def load_taxonomy(prompt_mode: str = "lite", scope: str = "14") -> tuple[list[str], str]:
    """加载领域列表与提示词定义。prompt_mode='lite' 极大幅压缩 token；'full' 加载完整 boundary-v4。"""
    if prompt_mode == "lite":
        if scope == "6":
            return list(FALLBACK_DOMAINS), LITE_6_DOMAIN_DEFS
        return list(FALLBACK_DOMAINS), LITE_14_DOMAIN_DEFS

    candidates = [
        PROJECT_ROOT / "05_incremental_learning_domain" / "scripts" / "prepare" / "domain_taxonomy_v14.py",
        PROJECT_ROOT / "05_incremental_learning_time" / "scripts" / "prepare" / "domain_taxonomy_v14.py",
    ]
    for p in candidates:
        if p.is_file():
            try:
                spec = importlib.util.spec_from_file_location("domain_taxonomy_v14", str(p))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    domains = list(getattr(mod, "DOMAINS", FALLBACK_DOMAINS))
                    defs = str(getattr(mod, "DOMAIN_DEFS", ""))
                    rules = str(getattr(mod, "RESOLUTION_RULES", ""))
                    combined = "\n".join(x for x in (defs, rules) if x).strip()
                    return domains, combined
            except Exception:
                pass
    return list(FALLBACK_DOMAINS), LITE_14_DOMAIN_DEFS


def truncate_snippet(text: str, max_chars: int = 400) -> str:
    """对长段落做头尾保留截断，大幅降低 API 输入 token 且不丢失首尾关键业务信息。"""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if max_chars <= 0 or len(s) <= max_chars:
        return s
    head = int(max_chars * 0.625)
    tail = max(40, max_chars - head)
    return f"{s[:head]} ...[略]... {s[-tail:]}"


def parse_year(val: Any) -> int | None:
    if val is None:
        return None
    s = str(val).strip()
    m = re.search(r"(19[4-9]\d|20[0-2]\d)", s)
    if not m:
        return None
    y = int(m.group(1))
    return y if 1949 <= y <= 2023 else None


def era_of(year: int | None) -> str:
    if year is None:
        return "T?"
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


def is_boilerplate(text: str) -> bool:
    s = str(text or "").strip()
    return bool(BOILERPLATE_RE.search(s))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def find_hf_snapshot(explicit_dir: str | None = None) -> Path:
    if explicit_dir:
        p = Path(explicit_dir)
        if p.is_dir():
            return p
        raise FileNotFoundError(f"指定的 HF 数据集目录不存在: {p}")

    candidates = [
        Path("/root/autodl-tmp/hf_models/hub/datasets--Baron-Sun--CAPC-CG_V1.0/snapshots/local"),
        PROJECT_ROOT / "assets" / "shared" / "datasets" / "raw" / "CAPC-CG_V1.0",
    ]
    hub_snaps = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "datasets--Baron-Sun--CAPC-CG_V1.0"
        / "snapshots"
    )
    if hub_snaps.is_dir():
        snaps = [p for p in hub_snaps.iterdir() if p.is_dir()]
        if snaps:
            candidates.insert(0, max(snaps, key=lambda p: p.stat().st_mtime))

    for c in candidates:
        if (c / "task1_level1" / "train.parquet").is_file():
            return c
    raise FileNotFoundError("未找到 CAPC-CG_V1.0 数据集目录，请通过 --hf-snapshot 显式指定。")


def find_corpus(explicit_path: str | None = None) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"指定的全量语料文件不存在: {p}")

    filename = "CN_DOCS_FINAL_complete.parquet"
    candidates = [
        Path("/root/autodl-tmp/hf_models/hub/datasets--Baron-Sun--CAPC-CG_V1.0/snapshots/local/data") / filename,
        PROJECT_ROOT / "assets" / "shared" / "datasets" / "raw" / "CAPC-CG_V1.0" / "data" / filename,
    ]
    hub_snaps = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "datasets--Baron-Sun--CAPC-CG_V1.0"
        / "snapshots"
    )
    if hub_snaps.is_dir():
        for snap in sorted(hub_snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if (snap / "data" / filename).is_file():
                candidates.insert(0, snap / "data" / filename)
                break

    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"未找到 {filename}，请通过 --corpus 显式指定。")


def load_gold_splits(hf_snapshot: str | None = None, include_level2_as_w: bool = True) -> list[dict[str, Any]]:
    """纯 pandas 读取 HF 金标数据集（不依赖 torch），按 text_key_strong 去重合并 L1 + L2(W)。"""
    import pandas as pd

    snap = find_hf_snapshot(hf_snapshot)
    user_prefix = "待判断政策段落："

    def _extract(messages: Any) -> tuple[str, str]:
        if hasattr(messages, "tolist"):
            messages = messages.tolist()
        u_raw, ans = "", ""
        for m in messages:
            if not isinstance(m, dict):
                continue
            if m.get("role") == "user":
                u_raw = str(m.get("content") or "")
            elif m.get("role") == "assistant":
                ans = str(m.get("content") or "").strip()
        u_clean = u_raw[len(user_prefix):] if u_raw.startswith(user_prefix) else u_raw
        return u_clean.strip(), ans

    def _read_one(task: str, split: str) -> list[dict[str, Any]]:
        df = pd.read_parquet(snap / task / f"{split}.parquet")
        out = []
        for idx, msg in enumerate(df["messages"]):
            txt, lb = _extract(msg)
            if not txt:
                continue
            out.append({
                "gold_id": f"{task}_{split}_{idx:04d}",
                "gold_origin": "level1" if task == "task1_level1" else "level2_W",
                "gold_split": split,
                "label": "W" if task == "task2_level2" else lb,
                "level2_gold_label": lb if task == "task2_level2" else None,
                "text": txt,
                "text_key": text_key_strong(txt),
                "text_len": len(txt),
            })
        return out

    rows = _read_one("task1_level1", "train") + _read_one("task1_level1", "validation")
    seen = {r["text_key"] for r in rows}
    if include_level2_as_w:
        for r in _read_one("task2_level2", "train") + _read_one("task2_level2", "validation"):
            if r["text_key"] not in seen:
                seen.add(r["text_key"])
                rows.append(r)
    return rows


def load_title_domain_map(explicit_path: str | None = None) -> dict[str, str]:
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    candidates.extend([
        PROJECT_ROOT / "assets" / "05_incremental_learning_domain" / "data" / "domain_v14" / "title_domain_labels_v14.jsonl",
        PROJECT_ROOT / "05_incremental_learning_domain" / "data" / "domain_v14" / "title_domain_labels_v14.jsonl",
        PROJECT_ROOT / "assets" / "05_incremental_learning_time" / "data" / "domain_v14" / "title_domain_labels_v14.jsonl",
    ])
    for p in candidates:
        if not p.is_file():
            continue
        mapping: dict[str, str] = {}
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if "error" in r:
                    continue
                tk = r.get("title_key") or title_key(r.get("Title", ""))
                dom = r.get("domain")
                if tk and dom:
                    mapping[tk] = dom
        if mapping:
            return mapping
    raise FileNotFoundError("未找到 title_domain_labels_v14.jsonl，请通过 --title-labels 显式指定。")


def load_temporal_used_keys() -> tuple[set[str], set[str]]:
    """收集时间增量阶段已占用的 DocumentID 与 text_key_strong，避免跨流泄漏。"""
    used_docs: set[str] = set()
    used_texts: set[str] = set()

    for used_json in [
        PROJECT_ROOT / "assets" / "05_incremental_learning_domain" / "data" / "used_documents.json",
        PROJECT_ROOT / "05_incremental_learning_domain" / "data" / "used_documents.json",
    ]:
        if used_json.is_file():
            try:
                obj = json.loads(used_json.read_text(encoding="utf-8"))
                if isinstance(obj, list):
                    used_docs.update(str(x) for x in obj)
                elif isinstance(obj, dict):
                    for v in obj.values():
                        if isinstance(v, list):
                            used_docs.update(str(x) for x in v)
            except Exception:
                pass

    for tdir in [
        IL07_ROOT / "data" / "temporal",
        PROJECT_ROOT / "05_incremental_learning_time" / "data" / "temporal",
        PROJECT_ROOT / "assets" / "05_incremental_learning_time" / "data" / "temporal",
    ]:
        if not tdir.is_dir():
            continue
        for jf in tdir.glob("*.jsonl"):
            for r in read_jsonl(jf):
                if r.get("DocumentID") is not None:
                    used_docs.add(str(r["DocumentID"]))
                if r.get("text"):
                    used_texts.add(text_key_strong(r["text"]))
    return used_docs, used_texts


def largest_remainder_allocate(
    total_target: int,
    weights: dict[str, float],
    capacities: dict[str, int],
    min_per_nonempty: int = 0,
) -> dict[str, int]:
    """按实际时间段权重（weights）+ 最大余数法分配名额，并受各期可用上限（capacities）约束。"""
    keys = [k for k in weights if capacities.get(k, 0) > 0 and weights[k] > 0]
    if not keys or total_target <= 0:
        return {k: 0 for k in weights}

    total_cap = sum(capacities[k] for k in keys)
    target = min(total_target, total_cap)
    alloc = {k: 0 for k in weights}

    if min_per_nonempty > 0:
        for k in keys:
            take = min(min_per_nonempty, capacities[k], target - sum(alloc.values()))
            alloc[k] += take

    rem_target = target - sum(alloc.values())
    if rem_target <= 0:
        return alloc

    w_sum = sum(weights[k] for k in keys)
    norm_w = {k: (weights[k] / w_sum if w_sum > 0 else 1.0 / len(keys)) for k in keys}

    while rem_target > 0:
        active = [k for k in keys if alloc[k] < capacities[k]]
        if not active:
            break
        act_w_sum = sum(norm_w[k] for k in active)
        act_w = {k: (norm_w[k] / act_w_sum if act_w_sum > 0 else 1.0 / len(active)) for k in active}

        raw = {k: rem_target * act_w[k] for k in active}
        floors = {k: min(int(raw[k]), capacities[k] - alloc[k]) for k in active}
        added = sum(floors.values())
        for k, v in floors.items():
            alloc[k] += v
        rem_target -= added
        if rem_target <= 0:
            break

        remainders = sorted(
            [k for k in active if alloc[k] < capacities[k]],
            key=lambda k: (raw[k] - int(raw[k]), act_w[k]),
            reverse=True,
        )
        if not remainders:
            break
        for k in remainders:
            if rem_target <= 0:
                break
            alloc[k] += 1
            rem_target -= 1
    return alloc


def load_api_key(explicit_key: str | None = None) -> str:
    if explicit_key:
        return explicit_key.strip()
    for env_name in ("DASHSCOPE_API_KEY", "OPENAI_API_KEY", "API_KEY"):
        val = os.getenv(env_name, "").strip()
        if val:
            return val
    for env_path in (PROJECT_ROOT / ".env", PROJECT_ROOT / "key.env", IL07_ROOT / ".env"):
        if not env_path.is_file():
            continue
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k in ("DASHSCOPE_API_KEY", "OPENAI_API_KEY", "API_KEY") and v:
                return v
    raise RuntimeError(
        "未检测到 API Key，请设置环境变量 DASHSCOPE_API_KEY / OPENAI_API_KEY，"
        "或在项目根目录 .env / key.env 中配置，或通过 --api-key 传入。"
    )


def parse_json_array(raw: str) -> list[dict[str, Any]]:
    """从模型输出中稳健解析 JSON 数组（兼容 markdown 代码块或 {"items": [...]} 包装）。"""
    s = (raw or "").strip()
    m = re.search(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", s, flags=re.DOTALL)
    if m:
        s = m.group(1)
    else:
        a_start, a_end = s.find("["), s.rfind("]")
        o_start, o_end = s.find("{"), s.rfind("}")
        if a_start != -1 and a_end > a_start and (o_start == -1 or a_start < o_start):
            s = s[a_start : a_end + 1]
        elif o_start != -1 and o_end > o_start:
            s = s[o_start : o_end + 1]

    parsed = json.loads(s)
    if isinstance(parsed, list):
        return [x for x in parsed if isinstance(x, dict)]
    if isinstance(parsed, dict):
        for key in ("items", "results", "data", "predictions"):
            if isinstance(parsed.get(key), list):
                return [x for x in parsed[key] if isinstance(x, dict)]
        return [parsed]
    raise ValueError(f"无法解析为 JSON 数组: {type(parsed)}")


def call_chat_json_array(
    client: Any,
    model: str,
    system_prompt: str,
    user_prompt: str,
    enable_thinking: bool = False,
    max_retries: int = 4,
    temperature: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
            }
            base_url = str(getattr(client, "base_url", "") or "")
            extra = build_thinking_extra_body(base_url, enable_thinking)
            if extra is not None:
                kwargs["extra_body"] = extra
            try:
                resp = client.chat.completions.create(**kwargs)
            except Exception as exc:
                if "extra_body" in kwargs and any(
                    kw in str(exc).lower() for kw in ("enable_thinking", "thinking", "unknown", "unprocessable")
                ):
                    kwargs.pop("extra_body", None)
                    resp = client.chat.completions.create(**kwargs)
                else:
                    raise
            content = resp.choices[0].message.content or ""
            arr = parse_json_array(content)
            usage = {}
            if getattr(resp, "usage", None) is not None:
                usage = {
                    "prompt_tokens": int(getattr(resp.usage, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(resp.usage, "completion_tokens", 0) or 0),
                }
            return arr, usage
        except Exception as exc:
            last_err = exc
            time.sleep(min(20.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"API 调用连续失败 ({max_retries} 次): {last_err}")
