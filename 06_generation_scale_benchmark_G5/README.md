# 06 G5：错误机理驱动的提示词重构、候选子空间损失与超参寻优

> 状态：**已完成**（2026-11-16/17，RTX 4090D，38 条结果，含补跑的修复验证）。

## 1. 设计

| 子阶段 | 内容 | 单元 |
|---|---|---:|
| G5-1 | 3 提示词（p1 极简 / p2 边界重定向 / p3 结构焦点）× 损失（std_ce / cand_ls / margin+R-Drop） | 13 |
| G5-2 | L2 超参/数据寻优（lr 5e-5、r16、纯金 300、R2 500），固定 p3+cand_ls | 4 |
| G5-3 | 各族按自己的胜出配置跑 3 种子 | 15 |

模型：Qwen3-4B（GC）、Qwen3-1.7B（GC）、中文 RoBERTa-large 全参。

## 2. 关键修正（开跑后实测）

| 项 | 修正 | 依据 |
|---|---|---|
| 有效 batch | bs4×ga4（有效 16）→ **bs4×ga1（有效 4）** | 16 时 L1 仅 114 步，0.9133；改回 4 后 450 步 **0.9700** |
| R-Drop 第二次前向 | 跳过全词表 CE，CausalLM 用 `logits_to_keep` 窗口 | 4B 双份 `[B,768,151936]` 会 OOM |
| 1.7B | 开梯度检查点 | 未开时 R-Drop 单元 OOM |
| R-Drop × Encoder | 2D 分支不走 `logits_to_keep` | Bert 不接受该参数，两个编码器单元曾失败 |
| 评估频率 | `eval_steps_fraction` 0.25 → **0.5** | 每单元省约 3 分钟 |
| G5-3 选优 | **按模型族**选，无结果则 SKIP | 原实现只按 4B 选并回退默认值，导致 1.7B/编码器配置错位 |

## 3. 实测结果（38 条）

### Level-1（Acc）

| 模型 / 配置 | 种子 | Acc |
|---|---|---:|
| **4B / p2_boundary_sys + cand_ls** | 13 / 42 / 2025 | **0.9633 ± 0.0072**（单点最高 0.9733） |
| 4B / p1_compact + cand_ls | 42 | 0.9700 |
| 4B / p3_struct_focus + cand_ls | 42 | 0.9600 |
| 4B / p3 + margin+R-Drop | 42 | 0.9633 |
| **编码器 / p2 + cand_ls** | 13 / 42 | **0.9667 ± 0.0000** |
| 编码器 / p3 + margin+R-Drop | 13 / 42 / 2025 | 0.9567 ± 0.0054 |
| 1.7B / p3 + margin+R-Drop | 13 / 42 / 2025 | 0.9122 ± 0.0125（s42 修复后 0.9300） |

### Level-2（Acc / G-F1）

| 模型 / 配置 | 种子 | Acc | G-F1 |
|---|---|---:|---:|
| **编码器 / p3 + margin+R-Drop** | 13 / 42 / 2025 | **0.8967 ± 0.0042** | 0.8546 ± 0.0184 |
| **4B / p3 + margin+R-Drop** | 42（修复后） | **0.8800** | **0.8500** |
| 4B / p1_compact + std_ce | 42 | 0.8750 | 0.8163 |
| 4B / p1_compact + cand_ls | 42 | 0.8725 | 0.7980 |
| 4B / p2 + cand_ls | 42 | 0.8700 | 0.8241 |
| 4B / p3 + cand_ls | 13 / 42 / 2025 | 0.8692 ± 0.0092 | 最高 0.8431 |
| 1.7B / p3 + margin | 13 / 42 / 2025 | 0.8675 ± 0.0082 | 0.8148–0.8223 |

### G5-2 超参/数据（4B，p3+cand_ls）

| 配置 | Acc | G-F1 |
|---|---:|---:|
| lr 5e-5 | 0.8600 | 0.8000 |
| r16 | 0.8675 | 0.8021 |
| 纯金 300 | 0.8675 | 0.7826 |
| R2 500 | 0.8650 | 0.8103 |

全部低于基准（p3+cand_ls 的 0.8700 / G-F1 0.8393），说明 `hp_acl_1e4_bs16` + r8 + 银标 500 已是该数据上的较优点。

## 4. 结论

1. **L1 的最优提示词是 p2 边界重定向**：4B 三种子 0.9633 ± 0.0072（单点 0.9733），p3 结构拆解反而降低（0.9600）。
2. **L1 编码器最稳**：p2 + cand_ls 两种子完全一致（0.9667 ± 0），训练约 30 秒。
3. **L2 的最优是 RoBERTa-large + p3 + margin/R-Drop：0.8967 ± 0.0042**，三种子 0.8925 / 0.8950 / 0.9025，是全项目 L2 最高且最稳的结果。
4. **4B 修复后 L2 达 0.8800 / G-F1 0.8500**（原 0.8725 / 0.8241），G-F1 与 RoBERTa 的 0.8546 均值只差 0.5pp，但 Acc 低 1.7pp。
5. **1.7B 修复后恢复**（L1 0.9300、L2 0.8525），但仍全面落后于 4B 与编码器。
6. **超参与数据都不是瓶颈**：降 lr、升 r16、换纯金/R2 全部无提升，说明瓶颈在 G/C 语义边界。

## 5. 最终底座（可进入 07 阶段）

| 任务 | 推荐 | Acc |
|---|---|---:|
| L1 | Qwen3-4B / p2_boundary_sys + cand_ls（200/类） | 0.9633 ± 0.0072（单点 0.9733） |
| L2 | 中文 RoBERTa-large / p3_struct_focus + margin+R-Drop（500/类） | **0.8967 ± 0.0042** |

## 6. 复现

```bash
python 06_generation_scale_benchmark_G5/scripts/validation/selfcheck_g5.py
python 06_generation_scale_benchmark_G5/scripts/run_g5.py --mode plan
nohup python 06_generation_scale_benchmark_G5/scripts/run_g5.py \
  --mode all --reuse-completed --retry 2 > 06_generation_scale_benchmark_G5/logs/run_g5.log 2>&1 &
```

`--reuse-completed` 按 exp_id 跳过已完成单元，失败自动重试 2 次并继续，不中断整批。
