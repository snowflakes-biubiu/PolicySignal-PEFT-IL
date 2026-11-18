# -*- coding: utf-8 -*-
"""07 期离线自检脚本 v2.2：校验四分法清洗参数、Top-2模糊剔除阈值、LV1+LV2(W)金标均衡与1024无截断配置。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

IL07_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    cfg = json.loads((IL07_ROOT / "configs" / "il_07_config.json").read_text(encoding="utf-8"))
    assert cfg["cleaning"]["ambiguous_top2_min_p2"] == 0.22
    assert cfg["cleaning"]["ambiguous_top2_max_margin"] == 0.40
    assert cfg["gold_anchoring"]["include_level2_as_W"] is True
    assert cfg["gold_anchoring"]["enforce_train_test_doc_disjoint"] is True
    assert cfg["length_backfill"]["enabled"] is True and cfg["length_backfill"]["long_min_chars"] == 768
    assert cfg["tasks"]["task1_level1"]["max_length_peft"] == 1024

    common_src = (IL07_ROOT / "scripts" / "il_07_common.py").read_text(encoding="utf-8")
    assert "attn.sum(dim=1) - 2" in common_src

    rc = subprocess.run(
        [sys.executable, str(IL07_ROOT / "scripts" / "run_07_continual.py"), "--mode", "plan", "--max-domain-tasks", "6"],
        capture_output=True,
        text=True,
    )
    assert rc.returncode == 0, f"plan failed: {rc.stderr}"
    print("[PASS] 07 阶段 v2.2 离线自检全部通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
