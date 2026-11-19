# 07 期：四分法清洗 + LV1/LV2(W)金标锚定持续学习汇总报告 (len=1024 无截断版)

- 生成时间：2026-11-19 11:21:19
- 实验单元数：**8**

| 维度流 | 阶段数 | 任务级 | 模型 | 提示词+损失 | 方法 | Seed | Clean-FAA | Clean-AF (遗忘) | Clean-BWT | Raw-FAA | 耗时(s) |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| temporal | 1..5 | task1_level1 | Qwen3-4B (BF16 LoRA r=8, len=1024 主力生成式) | `p2_boundary_sys+cand_ls` | `adapter_cl` | 42 | **0.9134** | -0.0058 | +0.0167 | 0.8200 | 2368.8 |
| temporal | 1..5 | task1_level1 | Qwen3-4B (BF16 LoRA r=8, len=1024 主力生成式) | `p2_boundary_sys+cand_ls` | `clean_replay` | 42 | **0.8893** | 0.0416 | -0.0375 | 0.8300 | 2736.2 |
| temporal | 1..5 | task1_level1 | Qwen3-4B (BF16 LoRA r=8, len=1024 主力生成式) | `p2_boundary_sys+cand_ls` | `clean_replay_b120` | 42 | **0.9167** | 0.0175 | -0.0100 | 0.8033 | 2428.7 |
| temporal | 1..5 | task1_level1 | Qwen3-4B (BF16 LoRA r=8, len=1024 主力生成式) | `p2_boundary_sys+cand_ls` | `cumulative_joint` | 42 | **0.9220** | 0.0033 | +0.0092 | 0.8427 | 5256.9 |
| temporal | 1..5 | task1_level1 | Qwen3-4B (BF16 LoRA r=8, len=1024 主力生成式) | `p2_boundary_sys+cand_ls` | `ewc` | 42 | **0.9200** | 0.0000 | +0.0008 | 0.8320 | 3249.9 |
| temporal | 1..5 | task1_level1 | Qwen3-4B (BF16 LoRA r=8, len=1024 主力生成式) | `p2_boundary_sys+cand_ls` | `frozen_stage1` | 42 | **0.8873** | 0.0000 | +0.0000 | 0.8147 | 438.7 |
| temporal | 1..5 | task1_level1 | Qwen3-4B (BF16 LoRA r=8, len=1024 主力生成式) | `p2_boundary_sys+cand_ls` | `joint` | 42 | **0.9253** | 0.0000 | +0.0000 | 0.8347 | 1997.8 |
| temporal | 1..5 | task1_level1 | Qwen3-4B (BF16 LoRA r=8, len=1024 主力生成式) | `p2_boundary_sys+cand_ls` | `sequential_ft` | 42 | **0.9060** | 0.0083 | -0.0058 | 0.8287 | 2216.1 |
