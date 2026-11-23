# 07-Domain 补充实验运行说明（6×6 适应度矩阵 + 反序 D6→D1）

解压覆盖到工程根目录，不会修改或覆盖 `results/domain/` 下的正序主实验产物；全部补充结果输出至 `results/domain_supplement/`。

## 1. 三种模式说明
- `single_domain_6x6`：分别只在单一域 `D1..D6` 上训练并评测全 6 域，直接输出 `single_domain_6x6_clean.csv`（纯跨领域零样本适应度 6×6 矩阵，单卡约 **45–50 分钟**）。
- `continual_6x6`：在正序 `D1→D6` 持续学习（`sequential_ft / ewc / clean_replay_b120`）的**每一个阶段**均评测全 6 域，输出 `forward_6x6_{method}_6x6_clean.csv`（下三角=历史保持，上三角=前向迁移 FWT，约 **2.8 小时**）。
- `reverse_order`：按反序 `D6→D5→D4→D3→D2→D1` 跑 `frozen_stage1 / sequential_ft / ewc / clean_replay_b120` 并评测全 6 域，输出 `reverse_d6_to_d1_{method}_6x6_clean.csv`（约 **2.8 小时**）。

## 2. 推荐运行命令
```bash
# 最推荐：先跑单域 6×6 迁移矩阵 + 反序 D6→D1 消融（合计约 3.5 小时）
python 07_incremental_learning_qwen3_time/scripts/run_07_domain_supplement.py --mode single_domain_6x6 --seeds 42
python 07_incremental_learning_qwen3_time/scripts/run_07_domain_supplement.py --mode reverse_order --seeds 42

# 或一键全跑（含 continual_6x6）
python 07_incremental_learning_qwen3_time/scripts/run_07_domain_supplement.py --mode all --seeds 42
```
