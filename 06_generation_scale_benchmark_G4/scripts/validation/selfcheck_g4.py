# -*- coding: utf-8 -*-
"""G4 静态配置、参数覆盖与政令信号提取/短理由构造自检。"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

import g4_common as G  # noqa: E402

CHECKS: list[tuple[bool, str]] = []


def check(cond: bool, msg: str) -> None:
    CHECKS.append((bool(cond), msg))
    print(f"[{'PASS' if cond else 'FAIL'}] {msg}")


def main() -> int:
    cfg = G.read_json(G.G4_CONFIG)
    check(cfg["seeds"] == [13, 42, 2025], f"G4-1 种子集合 = {cfg['seeds']}")
    check(cfg["lora_r"] == 8 and cfg["lora_alpha"] == 16, "统一 LoRA r=8 / α=16")

    for task in ("task1_level1", "task2_level2"):
        spec = cfg["best_from_g3"][task]
        check(spec["data_source"] in {"g3", "g3_ssl"}, f"{task}: data_source={spec['data_source']}")
        check(int(spec["per_class"]) > 0, f"{task}: per_class={spec['per_class']}")
        check(len(spec["compare_models"]) >= 1, f"{task}: compare_models={spec['compare_models']}")

    sample_text = "各省、自治区、直辖市人民政府要结合本地实际，因地制宜开展低碳园区试点探索。"
    cues = G.extract_policy_cues(sample_text)
    check("因地制宜" in cues["C_flex"] and "试点" in cues["C_flex"], f"政令要素提取正常: {cues['C_flex']}")
    rationale = G.build_rule_cot_rationale(sample_text, "C")
    check("C（" in rationale and len(rationale) >= 20, f"短理由生成正常: {rationale}")

    failed = [m for ok, m in CHECKS if not ok]
    print(f"\n=== G4 自检 {len(CHECKS) - len(failed)}/{len(CHECKS)} 通过 ===")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
