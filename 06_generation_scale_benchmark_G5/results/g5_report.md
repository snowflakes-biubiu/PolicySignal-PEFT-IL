# 06 G5 错误机理驱动提示词、候选子空间损失与超参配比汇总报告

- 生成时间：2026-11-17 10:15:31
- 实验总数：**38**

| 阶段 | 任务 | 模型 | 提示词 | 损失模式 | 超参组 | 数据集 | Seed | Acc | MF1 | Kappa | 瓶颈类F1 | BestStep |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G5-1 | task1_level1 | qwen3_1.7b | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.9300 | 0.9295 | 0.8950 | 0.9029 | 450 |
| G5-1 | task2_level2 | qwen3_1.7b | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.8525 | 0.8524 | 0.8033 | 0.7919 | 1500 |
| G5-1 | task1_level1 | qwen3_4b | `p1_compact` | `cand_ls` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.9700 | 0.9700 | 0.9550 | 0.9652 | 370 |
| G5-1 | task2_level2 | qwen3_4b | `p1_compact` | `cand_ls` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.8725 | 0.8728 | 0.8300 | 0.7980 | 750 |
| G5-1 | task2_level2 | qwen3_4b | `p1_compact` | `std_ce` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.8750 | 0.8748 | 0.8333 | 0.8163 | 1375 |
| G5-1 | task1_level1 | qwen3_4b | `p2_boundary_sys` | `cand_ls` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.9733 | 0.9733 | 0.9600 | 0.9697 | 450 |
| G5-1 | task2_level2 | qwen3_4b | `p2_boundary_sys` | `cand_ls` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.8700 | 0.8700 | 0.8267 | 0.8241 | 1375 |
| G5-1 | task1_level1 | qwen3_4b | `p3_struct_focus` | `cand_ls` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.9600 | 0.9599 | 0.9400 | 0.9495 | 333 |
| G5-1 | task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_ls` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.8700 | 0.8713 | 0.8267 | 0.8393 | 500 |
| G5-1 | task1_level1 | qwen3_4b | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.9633 | 0.9633 | 0.9450 | 0.9604 | 333 |
| G5-1 | task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.8800 | 0.8810 | 0.8400 | 0.8500 | 750 |
| G5-1 | task1_level1 | roberta_large | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.9567 | 0.9567 | 0.9350 | 0.9505 | 185 |
| G5-1 | task2_level2 | roberta_large | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.8925 | 0.8926 | 0.8567 | 0.8290 | 625 |
| G5-2 | task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_ls` | `hp_acl_1e4_bs16` | `g3_r2_500` | 42 | 0.8650 | 0.8654 | 0.8200 | 0.8103 | 1000 |
| G5-2 | task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_ls` | `hp_acl_1e4_bs16` | `pure_gold_300` | 42 | 0.8675 | 0.8658 | 0.8233 | 0.7826 | 900 |
| G5-2 | task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_ls` | `hp_gentle_5e5_bs16` | `primary` | 42 | 0.8600 | 0.8591 | 0.8133 | 0.8000 | 1000 |
| G5-2 | task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_ls` | `hp_rank16_1e4_bs16` | `primary` | 42 | 0.8675 | 0.8672 | 0.8233 | 0.8021 | 1000 |
| G5-3 | task1_level1 | qwen3_1.7b | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 13 | 0.9033 | 0.9031 | 0.8550 | 0.8738 | 375 |
| G5-3 | task2_level2 | qwen3_1.7b | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 13 | 0.8775 | 0.8773 | 0.8367 | 0.8223 | 1375 |
| G5-3 | task1_level1 | qwen3_1.7b | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 2025 | 0.9033 | 0.9035 | 0.8550 | 0.8832 | 450 |
| G5-3 | task2_level2 | qwen3_1.7b | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 2025 | 0.8575 | 0.8574 | 0.8100 | 0.8122 | 1250 |
| G5-3 | task1_level1 | qwen3_1.7b | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.9100 | 0.9093 | 0.8650 | 0.8835 | 450 |
| G5-3 | task2_level2 | qwen3_1.7b | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.8675 | 0.8672 | 0.8233 | 0.8148 | 1375 |
| G5-3 | task1_level1 | qwen3_4b | `p2_boundary_sys` | `cand_ls` | `hp_acl_1e4_bs16` | `primary` | 13 | 0.9600 | 0.9599 | 0.9400 | 0.9442 | 300 |
| G5-3 | task1_level1 | qwen3_4b | `p2_boundary_sys` | `cand_ls` | `hp_acl_1e4_bs16` | `primary` | 2025 | 0.9567 | 0.9570 | 0.9350 | 0.9366 | 450 |
| G5-3 | task1_level1 | qwen3_4b | `p2_boundary_sys` | `cand_ls` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.9733 | 0.9733 | 0.9600 | 0.9697 | 450 |
| G5-3 | task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_ls` | `hp_acl_1e4_bs16` | `primary` | 13 | 0.8575 | 0.8567 | 0.8100 | 0.7958 | 1000 |
| G5-3 | task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_ls` | `hp_acl_1e4_bs16` | `primary` | 2025 | 0.8800 | 0.8807 | 0.8400 | 0.8431 | 750 |
| G5-3 | task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_ls` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.8700 | 0.8713 | 0.8267 | 0.8393 | 500 |
| G5-3 | task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 2025 | 0.8775 | 0.8778 | 0.8367 | 0.8300 | 750 |
| G5-3 | task1_level1 | roberta_large | `p2_boundary_sys` | `cand_ls` | `hp_acl_1e4_bs16` | `primary` | 13 | 0.9667 | 0.9667 | 0.9500 | 0.9604 | 216 |
| G5-3 | task1_level1 | roberta_large | `p2_boundary_sys` | `cand_ls` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.9667 | 0.9667 | 0.9500 | 0.9604 | 198 |
| G5-3 | task1_level1 | roberta_large | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 13 | 0.9633 | 0.9633 | 0.9450 | 0.9500 | 222 |
| G5-3 | task2_level2 | roberta_large | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 13 | 0.8950 | 0.8950 | 0.8600 | 0.8632 | 250 |
| G5-3 | task1_level1 | roberta_large | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 2025 | 0.9500 | 0.9500 | 0.9250 | 0.9353 | 185 |
| G5-3 | task2_level2 | roberta_large | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 2025 | 0.9025 | 0.9034 | 0.8700 | 0.8716 | 250 |
| G5-3 | task1_level1 | roberta_large | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.9567 | 0.9567 | 0.9350 | 0.9505 | 185 |
| G5-3 | task2_level2 | roberta_large | `p3_struct_focus` | `cand_margin_rdrop` | `hp_acl_1e4_bs16` | `primary` | 42 | 0.8925 | 0.8926 | 0.8567 | 0.8290 | 625 |