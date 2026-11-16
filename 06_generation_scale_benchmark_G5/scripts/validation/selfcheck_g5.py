# -*- coding: utf-8 -*-
"""G5 静态配置、三级提示词与 E001–E040 真实全错样本覆盖率离线自检（无需 GPU）。"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

import g5_common as G  # noqa: E402

CHECKS: list[tuple[bool, str]] = []


def check(cond: bool, msg: str) -> None:
    CHECKS.append((bool(cond), msg))
    print(f"[{'PASS' if cond else 'FAIL'}] {msg}")


def main() -> int:
    cfg = G.read_json(G.G5_CONFIG)
    hp = cfg["hyperparam_profiles"]["hp_acl_1e4_bs16"]
    check(hp["batch_size_peft"] * hp["grad_accum_peft"] == 4, "PEFT 有效 batch = 4（与 G1-G4 对齐）")
    check(abs(float(hp["lr_peft"]) - 1e-4) < 1e-8, "PEFT 校准学习率 = 1e-4")

    ls_modes = cfg["loss_modes"]
    check(ls_modes["cand_ls"]["use_candidate_subspace"] is True, "cand_ls 开启候选标签子空间对齐")
    check(ls_modes["cand_margin_rdrop"]["margin_weight"] > 0 and ls_modes["cand_margin_rdrop"]["rdrop_alpha"] > 0, "cand_margin_rdrop 同时开启边界间隔与 R-Drop")

    # 1. 验证 Level-1 典型五模型全错样本 (E004, E006, E015, E016, E017) 与 E035 (W->R)
    f_e006 = G.detect_neutral_conflict_focus(
        "task1_level1",
        "三、禁止新建煤层含硫份大于３％的矿井，建成的生产煤层含硫份大于３％的矿井，逐步实行限产或关停。新建、改造含硫份大于１．５％的煤矿，应当配套建设相应规模的煤炭洗选设施。",
    )
    check("首句主干含禁令词" in f_e006, f"E006 首句禁令句位识别正确: {f_e006}")

    f_e035 = G.detect_neutral_conflict_focus(
        "task1_level1",
        "十、提倡联合引进国外新技术和各种刑式的联合技术攻关，避免重复引进和重复研制。联合引进的新技术和联合技术攻关的成果：应归参加单位共享，不得由一个单位独占。",
    )
    check("禁令词位于句末/从句" in f_e035, f"E035 末句共享义务句位识别正确: {f_e035}")

    f_e015 = G.detect_neutral_conflict_focus(
        "task1_level1",
        "第二十九条　泄露与国家情报工作有关的国家秘密的，由国家情报工作机构建议相关单位给予处分或者由国家安全机关、公安机关处警告或者十五日以下拘留；构成犯罪的，依法追究刑事责任。",
    )
    check("执法/处分权责核查" in f_e015, f"E015 执法授权识别正确: {f_e015}")

    # 2. 验证 Level-2 典型五模型全错样本 (E001, E002, E008, E018, E028)
    f_e001 = G.detect_neutral_conflict_focus(
        "task2_level2",
        "15.全面推进“工业企业知识产权运用能力培育工程”，研究制定《工业企业知识产权管理指南》，为试点企业开展知识产权管理提供指导。",
    )
    check("施压/考核/刚性要素[主干: 全面推进]" in f_e001, f"E001 Y/C 结构识别正确: {f_e001}")

    f_e002 = G.detect_neutral_conflict_focus(
        "task2_level2",
        "22.选定部分省市开展地方知识产权战略实施试评估工作。推动并指导各地方启动战略实施评估工作，制定符合实际的评估方案，适时开展评估。",
    )
    check("适时开展" in f_e002 and "试评估" in f_e002, f"E002 G/C 试评估+适时开展识别正确: {f_e002}")

    f_e028 = G.detect_neutral_conflict_focus(
        "task2_level2",
        "（２）集中统一与因地制宜、照顾历史习惯相结合。据此原则，《办法》作出了“对国有的金融、邮电等单位的专业发票，经国家税务总局或者省、自治区、直辖市税务局批准，可以由国务院或者省、自治区、直辖市人民政府有关主管部门自行管理”的特殊规定。",
    )
    check("因地制宜" in f_e028 and "自行管理" in f_e028, f"E028 G/C 经批准自行管理识别正确: {f_e028}")

    failed = [m for ok, m in CHECKS if not ok]
    print(f"\n=== G5 自检 {len(CHECKS) - len(failed)}/{len(CHECKS)} 通过 ===")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
