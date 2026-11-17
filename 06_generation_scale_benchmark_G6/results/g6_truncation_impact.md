# G6 (max_length=1024) vs G5 (max_length=768) 长文本截断影响对照报告

| 任务 | 模型 | 提示词 | 损失 | G5(768) Acc | G6(1024) Acc | 净变化 | 长文本(>450字) G5→G6 | 768错→1024对 | 768对→1024错 |
|---|---|---|---|---:|---:|---:|---|---:|---:|
| task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | - | 0.8875 | - | - | - | - |
| task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | - | 0.8975 | - | - | - | - |
| task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | - | 0.9075 | - | - | - | - |
| task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | - | 0.9050 | - | - | - | - |
| task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | - | 0.9000 | - | - | - | - |
| task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | - | 0.8925 | - | - | - | - |
| task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | - | 0.9050 | - | - | - | - |
| task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | - | 0.9125 | - | - | - | - |
| task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | - | 0.8950 | - | - | - | - |
| task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | - | 0.8950 | - | - | - | - |
| task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | - | 0.8950 | - | - | - | - |
| task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | - | 0.8925 | - | - | - | - |
| task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | - | 0.8975 | - | - | - | - |
| task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | - | 0.8975 | - | - | - | - |
| task2_level2 | hybrid_rob512_qwen4b (hard_length_route, th=450) | `p3_struct_focus` | `hard_length_route` | - | 0.8975 | - | - | - | - |
| task2_level2 | hybrid_rob512_qwen4b (length_adaptive_soft, th=450) | `p3_struct_focus` | `length_adaptive_soft` | - | 0.8925 | - | - | - | - |
| task2_level2 | qwen3_4b | `p1_compact` | `std_ce` | 0.8750 | 0.8750 | +0.0000 | 15/18 → 15/18 | 9 | 9 |
| task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_ls` | 0.8700 | 0.8850 | +0.0150 | 17/18 → 16/18 | 21 | 15 |
| task2_level2 | qwen3_4b | `p3_struct_focus` | `cand_margin_rdrop` | 0.8800 | 0.8850 | +0.0050 | 15/18 → 16/18 | 9 | 7 |