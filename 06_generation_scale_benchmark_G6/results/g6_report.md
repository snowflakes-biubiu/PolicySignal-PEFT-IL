# 06 G6 长上下文无截断 (max_length=1024) 与长短文本分流路由总报告

- 生成时间：2026-11-17 13:08:09
- 实验单元总数：**31**

| 子阶段 | 任务 | 模型 / 路由策略 | 提示词 | 损失/融合 | Len | 训练截断 | 验证截断 | Acc | MF1 | Kappa | 瓶颈类F1 | 显存(GB) | 耗时(s) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | 768 | 0 | 0 | 0.8875 | 0.8875 | 0.8500 | 0.8571 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | 768 | 0 | 0 | 0.8975 | 0.8972 | 0.8633 | 0.8571 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | 768 | 0 | 0 | 0.9075 | 0.9082 | 0.8767 | 0.8796 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | 768 | 0 | 0 | 0.9050 | 0.9054 | 0.8733 | 0.8774 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | 768 | 0 | 0 | 0.9000 | 0.8999 | 0.8667 | 0.8438 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | 768 | 0 | 0 | 0.8925 | 0.8925 | 0.8567 | 0.8394 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | 768 | 0 | 0 | 0.9050 | 0.9058 | 0.8733 | 0.8744 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | 768 | 0 | 0 | 0.9125 | 0.9131 | 0.8833 | 0.8826 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | 768 | 0 | 0 | 0.8950 | 0.8947 | 0.8600 | 0.8316 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | 768 | 0 | 0 | 0.8950 | 0.8947 | 0.8600 | 0.8360 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | 1024 | 0 | 0 | 0.8950 | 0.8949 | 0.8600 | 0.8272 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.8925 | 0.8926 | 0.8567 | 0.8290 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | 1024 | 0 | 0 | 0.8925 | 0.8924 | 0.8567 | 0.8586 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.8975 | 0.8975 | 0.8633 | 0.8528 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | 1024 | 0 | 0 | 0.9025 | 0.9035 | 0.8700 | 0.8651 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.9050 | 0.9058 | 0.8733 | 0.8638 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | 1024 | 0 | 0 | 0.8975 | 0.8974 | 0.8633 | 0.8377 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.8975 | 0.8974 | 0.8633 | 0.8421 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | 1024 | 0 | 0 | 0.8950 | 0.8951 | 0.8600 | 0.8691 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.8975 | 0.8977 | 0.8633 | 0.8737 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | 1024 | 0 | 0 | 0.9050 | 0.9058 | 0.8733 | 0.8744 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.9100 | 0.9105 | 0.8800 | 0.8708 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | 1024 | 0 | 0 | 0.8975 | 0.8974 | 0.8633 | 0.8377 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.8925 | 0.8925 | 0.8567 | 0.8333 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | 1024 | 0 | 0 | 0.8950 | 0.8951 | 0.8600 | 0.8691 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.9100 | 0.9106 | 0.8800 | 0.8969 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | 1024 | 0 | 0 | 0.9050 | 0.9058 | 0.8733 | 0.8744 | 0.00 | 0.0 |
| G6-Hybrid | task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | 1024 | 0 | 0 | 0.9050 | 0.9058 | 0.8733 | 0.8638 | 0.00 | 0.0 |
| G6-1 | task2_level2 | qwen3_4b | `p1_compact` | `std_ce` | 1024 | 1 | 1 | 0.8750 | 0.8753 | 0.8333 | 0.8241 | 12.27 | 1434.2 |
| G6-1 | task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_ls` | 1024 | 2 | 1 | 0.8850 | 0.8852 | 0.8467 | 0.8342 | 13.15 | 1741.8 |
| G6-1 | task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_margin_rdrop` | 1024 | 2 | 1 | 0.8850 | 0.8857 | 0.8467 | 0.8488 | 13.15 | 2961.4 |