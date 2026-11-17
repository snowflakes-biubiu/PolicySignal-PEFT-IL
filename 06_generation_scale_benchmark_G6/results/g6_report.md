# 06 G6 长上下文无截断 (max_length=1024) 与长短文本分流路由总报告

- 生成时间：2026-11-17 13:14:01
- 实验单元总数：**31**

| 子阶段 | 任务 | 模型 / 路由策略 | 提示词 | 损失/融合 | Len | 训练截断 | 验证截断 | Acc | MF1 | Kappa | 瓶颈类F1 | 显存(GB) | 耗时(s) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G6-Hybrid | task2_level2 | Rob512_s13_x_G5_4B_cand_ls_len768_s13 (length_adaptive_balanced, th=400) | `p3_struct_focus` | `length_adaptive_balanced` | 768 | 0 | 0 | 0.8950 | 0.8948 | 0.8600 | 0.8632 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s13_x_G5_4B_cand_ls_len768_s13 (length_adaptive_soft, th=400) | `p3_struct_focus` | `length_adaptive_soft` | 768 | 0 | 0 | 0.8950 | 0.8947 | 0.8600 | 0.8571 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s13_x_G6_4B_p1_compact_std_ce_len1024 (length_adaptive_balanced, th=400) | `p3_struct_focus` | `length_adaptive_balanced` | 1024 | 0 | 0 | 0.8900 | 0.8901 | 0.8533 | 0.8469 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s13_x_G6_4B_p1_compact_std_ce_len1024 (length_adaptive_soft, th=400) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.8975 | 0.8975 | 0.8633 | 0.8528 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s13_x_G6_4B_p3_struct_focus_cand_ls_len1024 (length_adaptive_balanced, th=400) | `p3_struct_focus` | `length_adaptive_balanced` | 1024 | 0 | 0 | 0.8975 | 0.8977 | 0.8633 | 0.8737 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s13_x_G6_4B_p3_struct_focus_cand_ls_len1024 (length_adaptive_soft, th=400) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.9000 | 0.9003 | 0.8667 | 0.8796 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s13_x_G6_4B_p3_struct_focus_cand_margin_rdrop_len1024 (length_adaptive_balanced, th=400) | `p3_struct_focus` | `length_adaptive_balanced` | 1024 | 0 | 0 | 0.9050 | 0.9055 | 0.8733 | 0.8866 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s13_x_G6_4B_p3_struct_focus_cand_margin_rdrop_len1024 (length_adaptive_soft, th=400) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.9100 | 0.9106 | 0.8800 | 0.8969 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s2025_x_G5_4B_cand_ls_len768_s2025 (length_adaptive_balanced, th=400) | `p3_struct_focus` | `length_adaptive_balanced` | 768 | 0 | 0 | 0.9075 | 0.9081 | 0.8767 | 0.8774 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s2025_x_G5_4B_cand_ls_len768_s2025 (length_adaptive_soft, th=400) | `p3_struct_focus` | `length_adaptive_soft` | 768 | 0 | 0 | 0.9025 | 0.9028 | 0.8700 | 0.8774 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s2025_x_G5_4B_margin_len768_s2025 (length_adaptive_balanced, th=400) | `p3_struct_focus` | `length_adaptive_balanced` | 768 | 0 | 0 | 0.9100 | 0.9107 | 0.8800 | 0.8720 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s2025_x_G5_4B_margin_len768_s2025 (length_adaptive_soft, th=400) | `p3_struct_focus` | `length_adaptive_soft` | 768 | 0 | 0 | 0.9125 | 0.9131 | 0.8833 | 0.8826 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s2025_x_G6_4B_p1_compact_std_ce_len1024 (length_adaptive_balanced, th=400) | `p3_struct_focus` | `length_adaptive_balanced` | 1024 | 0 | 0 | 0.9075 | 0.9082 | 0.8767 | 0.8679 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s2025_x_G6_4B_p1_compact_std_ce_len1024 (length_adaptive_soft, th=400) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.9050 | 0.9058 | 0.8733 | 0.8639 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s2025_x_G6_4B_p3_struct_focus_cand_ls_len1024 (length_adaptive_balanced, th=400) | `p3_struct_focus` | `length_adaptive_balanced` | 1024 | 0 | 0 | 0.9175 | 0.9180 | 0.8900 | 0.8804 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s2025_x_G6_4B_p3_struct_focus_cand_ls_len1024 (length_adaptive_soft, th=400) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.9125 | 0.9129 | 0.8833 | 0.8750 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s2025_x_G6_4B_p3_struct_focus_cand_margin_rdrop_len1024 (length_adaptive_balanced, th=400) | `p3_struct_focus` | `length_adaptive_balanced` | 1024 | 0 | 0 | 0.9100 | 0.9108 | 0.8800 | 0.8679 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s2025_x_G6_4B_p3_struct_focus_cand_margin_rdrop_len1024 (length_adaptive_soft, th=400) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.9075 | 0.9082 | 0.8767 | 0.8679 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s42_x_G5_4B_cand_ls_len768_s42 (length_adaptive_balanced, th=400) | `p3_struct_focus` | `length_adaptive_balanced` | 768 | 0 | 0 | 0.8900 | 0.8899 | 0.8533 | 0.8394 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s42_x_G5_4B_cand_ls_len768_s42 (length_adaptive_soft, th=400) | `p3_struct_focus` | `length_adaptive_soft` | 768 | 0 | 0 | 0.8875 | 0.8875 | 0.8500 | 0.8351 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s42_x_G5_4B_margin_len768_s42 (length_adaptive_balanced, th=400) | `p3_struct_focus` | `length_adaptive_balanced` | 768 | 0 | 0 | 0.8925 | 0.8922 | 0.8567 | 0.8316 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s42_x_G5_4B_margin_len768_s42 (length_adaptive_soft, th=400) | `p3_struct_focus` | `length_adaptive_soft` | 768 | 0 | 0 | 0.8950 | 0.8947 | 0.8600 | 0.8360 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s42_x_G6_4B_p1_compact_std_ce_len1024 (length_adaptive_balanced, th=400) | `p3_struct_focus` | `length_adaptive_balanced` | 1024 | 0 | 0 | 0.8875 | 0.8877 | 0.8500 | 0.8247 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s42_x_G6_4B_p1_compact_std_ce_len1024 (length_adaptive_soft, th=400) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.8925 | 0.8926 | 0.8567 | 0.8290 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s42_x_G6_4B_p3_struct_focus_cand_ls_len1024 (length_adaptive_balanced, th=400) | `p3_struct_focus` | `length_adaptive_balanced` | 1024 | 0 | 0 | 0.8900 | 0.8901 | 0.8533 | 0.8290 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s42_x_G6_4B_p3_struct_focus_cand_ls_len1024 (length_adaptive_soft, th=400) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.8975 | 0.8974 | 0.8633 | 0.8421 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s42_x_G6_4B_p3_struct_focus_cand_margin_rdrop_len1024 (length_adaptive_balanced, th=400) | `p3_struct_focus` | `length_adaptive_balanced` | 1024 | 0 | 0 | 0.8900 | 0.8901 | 0.8533 | 0.8290 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | Rob512_s42_x_G6_4B_p3_struct_focus_cand_margin_rdrop_len1024 (length_adaptive_soft, th=400) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.8925 | 0.8925 | 0.8567 | 0.8333 | 0.00 | 0.0 |
| G6-1 | task2_level2 | qwen3_4b | `p1_compact` | `std_ce` | 1024 | 1 | 1 | 0.8750 | 0.8753 | 0.8333 | 0.8241 | 12.27 | 1434.2 |
| G6-1 | task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_ls` | 1024 | 2 | 1 | 0.8850 | 0.8852 | 0.8467 | 0.8342 | 13.15 | 1741.8 |
| G6-1 | task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_margin_rdrop` | 1024 | 2 | 1 | 0.8850 | 0.8857 | 0.8467 | 0.8488 | 13.15 | 2961.4 |