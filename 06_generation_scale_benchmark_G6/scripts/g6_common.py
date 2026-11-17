# -*- coding: utf-8 -*-
"""G6 公共模块：复用已修复 R-Drop 位置对齐 Bug 的 g6_common_core，并将输出目录指向 06_generation_scale_benchmark_G6。"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import g6_common_core as CORE  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
G6_ROOT = PROJECT_ROOT / "06_generation_scale_benchmark_G6"
G6_CONFIG = G6_ROOT / "configs" / "g6_matrix.json"
G6_RESULTS_ROOT = G6_ROOT / "results"
G6_LOG_ROOT = G6_ROOT / "logs"
G6_ASSETS_ROOT = PROJECT_ROOT / "assets" / "06_generation_scale_benchmark_G6"
G6_MODEL_ROOT = G6_ASSETS_ROOT / "models"
G6_SMOKE_ROOT = G6_ASSETS_ROOT / "smoke_tests"
G5_RESULTS_ROOT = PROJECT_ROOT / "06_generation_scale_benchmark_G5" / "results"

# 透传核心函数与类
G1G2_SCRIPTS = CORE.G1G2_SCRIPTS
preprocess = CORE.preprocess
M = CORE.M
read_json = CORE.read_json
write_json = CORE.write_json
now_stamp = CORE.now_stamp
set_global_seed = CORE.set_global_seed
run_paths = CORE.run_paths
encode_record = CORE.encode_record
build_peft_model = CORE.build_peft_model
make_training_args = CORE.make_training_args
compute_warmup_steps = CORE.compute_warmup_steps
evaluate_label_scores = CORE.evaluate_label_scores
code_fingerprint = CORE.code_fingerprint
experiment_fingerprint = CORE.experiment_fingerprint
resolve_local_model_path = CORE.resolve_local_model_path
resolve_train_dataset = CORE.resolve_train_dataset
get_g5_system_prompt = CORE.get_g5_system_prompt
format_g5_user_input = CORE.format_g5_user_input
CandidateSubspaceTrainer = CORE.CandidateSubspaceTrainer
make_weighted_collate_fn = CORE.make_weighted_collate_fn
