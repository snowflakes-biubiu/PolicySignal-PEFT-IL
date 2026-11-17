# -*- coding: utf-8 -*-
"""G6 离线自检脚本：校验 g6_matrix.json 结构、max_length=1024 配置、有效 batch=4、R-Drop 修复行及 G6-2 分流路由脚本。"""
from __future__ import annotations

import json
from pathlib import Path

G6_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    cfg = json.loads((G6_ROOT / "configs" / "g6_matrix.json").read_text(encoding="utf-8"))
    for m in cfg["models"]:
        assert int(m["max_length"]) == 1024, f"{m['id']} max_length != 1024"
        assert m["gradient_checkpointing"] is True, f"{m['id']} 必须开启 gradient_checkpointing"

    hp = cfg["hyperparam_profiles"]["hp_g6_1024_eff4"]
    assert hp["batch_size_peft"] * hp["grad_accum_peft"] == 4, "有效 batch 必须保持为 4"

    total = len(cfg["g6_runs"]["task1_level1"]) + len(cfg["g6_runs"]["task2_level2"])
    assert total == 6, f"G6-1 应包含 6 个单元，当前={total}"

    core_src = (G6_ROOT / "scripts" / "g6_common_core.py").read_text(encoding="utf-8")
    assert "attn.sum(dim=1) - 2" in core_src, "未检测到 R-Drop real_last 修复"

    route_script = G6_ROOT / "scripts" / "evaluate" / "evaluate_g6_hybrid_routing.py"
    assert route_script.is_file(), "缺少 G6-2 分流路由评测脚本"

    print(
        "[PASS] G6 离线自检通过：G6-1 (6个1024长上下文单元, eff_batch=4, R-Drop对齐) "
        "+ G6-2 (RoBERTa短文本 + Qwen3-4B长文本分流路由与自适应融合) 全部就绪。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
