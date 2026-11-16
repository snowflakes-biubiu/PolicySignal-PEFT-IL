# 06_generation_scale_benchmark_G5

面向 **G1–G4 阶段 87 组实验总结与 Top-5 错题分析（`06_TOP5_ERRORS.xlsx` 共 99 条错题、其中 29 条五模型全错）** 的系统性改进实验包，同时覆盖 **Level-1 (`W/R/N`)** 与 **Level-2 (`B/Y/C/G`)**，从**提示词/关键词结构重定向**、**候选标签子空间损失与边界间隔优化**、**超参数配比与早停机制校准**三个正交维度探寻最优单模型与异构集成方案。

## 核心设计（解决 G4-2 `cue_prompt` 误伤与 `Qwen3-4B` 高方差/过自信瓶颈）

1. **提示词与关键词机制三级重构（杜绝 G4-2 单向规则导致的 19 条误伤）**
   - `p1_compact`：对齐 ACL 2026 Appendix E 的去噪极简提示词，消除 350 字冗余背景对政策正文的注意力稀释；
   - `p2_boundary_sys`：零样本污染的系统提示词级边界重定向，精确定义 L1（`R` 准入禁令 vs `W` 合作共享反面重申 vs `W` 执法处分授权 vs `N` 非政府主体/既往摸底）与 L2（`G` 条件保留/适时适度 vs `C` 定量必行试点、`Y` 全局施压考核 vs `C` 局部试点抓手、`B` 制度核算主干 vs `G` 法定但书）的消歧准则；
   - `p3_struct_focus`：自动将多句段落切分为 `【首句主干】` 与 `【展开条款】`，并提取**完全中立的句位信号结构（100% 覆盖 29 条五模型全错样本）**，只提示冲突要素所在的句位（主干 vs 句末），绝不硬编码单向偏向结论。
2. **候选标签子空间对齐优化方法（`CandidateSubspaceTrainer`）**
   - `std_ce`：G1–G4 原生 15 万全词表交叉熵（对照基线）；
   - `cand_ls`：提取目标位置候选标签子空间 Logits（`[W, R, N]` 或 `[B, Y, C, G]`）计算 K 类交叉熵与 **K 类真实 Label Smoothing (`0.10`)**，直接消除 `Qwen3-4B` 在错题上 `0.999` 的极端过自信；
   - `cand_margin_rdrop`：在候选子空间上引入针对高频混淆对（`G↔C, Y↔C, B↔G, R↔W, N↔W`）的 **Pairwise Margin 惩罚** 与 **Symmetric R-Drop KL 一致性正则**，把已处于 Top-2（占比高达 `82.2%`）的真实标签推回 Top-1。
3. **超参数配比与 Sub-Epoch 最优 Checkpoint 选择**
   - 对照测试 `hp_acl_1e4_bs16`（`lr=1e-4, eff_bs=16, r=8`）、`hp_gentle_5e5_bs16`（`lr=5e-5, eff_bs=16, r=8`）与 `hp_rank16_1e4_bs16`（`lr=1e-4, eff_bs=16, r=16`），并每 `0.25 Epoch` 验证留存最优 Macro-F1 权重。

## 运行流程（仓库根目录执行）

```bash
# 1. 离线自检（验证配置与 29 条全错样本句位冲突识别，无需 GPU）
python 06_generation_scale_benchmark_G5/scripts/validation/selfcheck_g5.py

# 2. 查看 G5 三阶段完整实验计划
python 06_generation_scale_benchmark_G5/scripts/run_g5.py --mode plan --stage all

# 3. 阶段一 (G5-1)：提示词三级重构 × 损失函数正交消融 (13 runs, seed=42)
python 06_generation_scale_benchmark_G5/scripts/run_g5.py --mode all --stage g5_1

# 4. 阶段二 (G5-2)：超参配比 (lr=5e-5/r=16) 与数据源 (PureGold300/G3-SSL500) 寻优 (4 runs, seed=42)
python 06_generation_scale_benchmark_G5/scripts/run_g5.py --mode all --stage g5_2

# 5. 阶段三 (G5-3)：自动锁定最优配置跑 3 随机种子 (13/42/2025，其中 seed=42 自动复用不重跑)
python 06_generation_scale_benchmark_G5/scripts/run_g5.py --mode all --stage g5_3

# 6. 错题修复率/误伤率审计与异构温度校准集成
python 06_generation_scale_benchmark_G5/scripts/evaluate/analyze_g5_errors.py \
  --task task2_level2 \
  --base-csv 06_generation_scale_benchmark_G3_SSL/results/G3SSL_mix_chinese_roberta_large_n500__task2_level2/predictions.csv \
  --new-csv 06_generation_scale_benchmark_G5/results/G5_1_qwen3_4b_p3_struct_focus_cand_margin_rdrop_hp_acl_1e4_bs16_primary_s42__task2_level2/predictions.csv
```
