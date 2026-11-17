# 06 G6 长上下文无截断验证 (`max_length=1024`) 与长短文本分流路由 (`G6-2`)

> 状态：**已完成**（2026-11-17，RTX 4090D，3 个 G6-1 训练单元 + 16 个分流组合）。

## 实验结构
1. **G6-1（单模长上下文无截断验证，`max_length=1024`）**：
   - 精选 G5 最优 6 个生成式模型配置（L1 × 3 + L2 × 3），验证将 `max_length` 从 `768` 提升至 `1024`（彻底消除验证集 15 条长文本截断）后的准确率变化。
   - 保持 `effective_batch = 4`（`bs=2 × grad_accum=2` + `gradient_checkpointing=true`），与 G5 优化动力学严格一致。
2. **G6-2（Level-2 长短文本分流调用与自适应融合，零额外训练开销）**：
   - **机理依据**：G5 实证表明，在 `<=450` 字的常规政策段落（占 95.5%）上，`RoBERTa-large (512)` 准确率高达 `89.79%~90.58%`；而在 `>450` 字的超长段落（易触发 512 截断丢掉句末但书）上，`RoBERTa-large` 跌至 `77.78%`，而 `Qwen3-4B` 高达 `83.33%~94.44%`。
   - **三种分流/融合策略同台评测**（支持阈值 `400 / 450 / 480` 字）：
     - `hard_length_route`：纯长度阈值硬分流（`len <= T` 交由 `RoBERTa-large`，`len > T` 交由 `Qwen3-4B`）。
     - `length_conf_gate`：长度 + 置信度双门控分流（`len > T` 且 `Qwen3-4B` 置信度更高或 `RoBERTa` 置信度 `<0.85` 时才切换，避免单种子波动误伤）。
     - `length_adaptive_soft`：长度自适应软概率融合（短文本 `0.75*RoBERTa + 0.25*Qwen4B`；长文本 `0.25*RoBERTa + 0.75*Qwen4B`）。

## 运行命令（仓库根目录）
```bash
# 1. 离线自检与计划预览
python 06_generation_scale_benchmark_G6/scripts/validation/selfcheck_g6.py
python 06_generation_scale_benchmark_G6/scripts/run_g6.py --mode plan

# 2. 【秒级验证】无需等待训练，直接利用 G5 已有结果验证 G6-2 分流路由（约 2 秒）
python 06_generation_scale_benchmark_G6/scripts/run_g6.py --mode route

# 3. 跑完 G6-1 (max_length=1024) 并自动更新 G6-2 (RoBERTa-512 + Qwen4B-1024) 分流路由与截断报告
python 06_generation_scale_benchmark_G6/scripts/run_g6.py --mode all --task task2_level2
```

## 3. 实测结果（2026-11-17）

### G6-1：Level-2 的 1024 vs 768

| 配置 | 768 Acc | **1024 Acc** | 净变化 | 长文本准确数 (768→1024) | 768错→1024对 | 768对→1024错 |
|---|---:|---:|---:|---|---:|---:|
| p1_compact + std_ce | 0.8750 | 0.8750 | +0.0pp | 15/18 → 15/18 | 9 | 9 |
| p3_struct_focus + cand_ls | 0.8700 | **0.8850** | **+1.5pp** | 17/18 → 16/18 | 21 | 15 |
| p3 + margin/R-Drop | 0.8800 | 0.8850 | +0.5pp | 15/18 → 16/18 | 9 | 7 |

- 验证集截断从 **15 条降到 1 条**，训练截断 2/2000；
- 但 **长文本本身没有变好**：`cand_ls` 的长文本准确数反而从 17/18 降到 16/18，净收益来自非长文本的边界样本重新分配；
- 因此 1024 的 +0.5~1.5pp 更应理解为“输入长度变化带来的训练波动”，而不是“修复了截断”。

### G6-2：分流路由

| 版本 | 最佳组合 | Acc | G-F1 | 相对 RoBERTa |
|---|---|---:|---:|---:|
| 4B-768 | margin × rob_s2025 + `adaptive_soft` + th400/450/480 | 0.9125 | 0.8826 | +1.0pp |
| **4B-1024** | cand_ls × rob_s2025 + **`adaptive_balanced`** + th400 | **0.9175** | 0.8804 | +1.5pp |
| 4B-1024 | cand_ls × rob_s2025 + `adaptive_soft` + th400 | 0.9125 | 0.8750 | +1.0pp |
| 4B-1024 | margin × rob_s13 + `adaptive_soft` + th400 | 0.9100 | **0.8969** | +1.5pp |

- 全配对共 **168 组**：1024 的 4B 与 s13/s42/s2025 的 RoBERTa 全部组合（不再要求同种子）；
- 新策略 `length_adaptive_balanced`（短文本 0.70/0.30、长文本 0.40/0.60）把 Acc 上限从 0.9125 提到 **0.9175**；
- 阈值 400 在 `balanced` 下最优（旧 `soft` 策略下 400 偏弱），450/480 次之；
- 策略排序（Acc）：`adaptive_balanced` > `adaptive_soft` ≈ `hard` ≈ `conf_gate`。

## 4. 结论

1. **1024 有边际收益但机理不是截断**：4B L2 从 0.8700/0.8800 提到 0.8850，但长文本样本的准确数没有增加，收益来自边界样本。
2. **截断不是 L2 的瓶颈**：验证集只剩 1 条截断样本，最多影响 1 条预测；G/C 语义边界才是主因（G-F1 仍 0.83–0.85）。
3. **4B 的提升体现在“短文本也参与融合”**：`adaptive_balanced` 把短文本的 4B 权重从 0.25 提到 0.30，吸收了 4B-1024 在短文本上新增的正确样本，Acc 从 0.9125 提到 **0.9175**；G-F1 上限 **0.8969**（`margin × rob_s13`）。两个数字都是验证集上的配对上限，需标注“best-of-pairs”。
4. **推荐主结果不变**：L2 仍用 RoBERTa-large 0.8967 ± 0.0042（G5-3 三种子）；分流 **0.9175**（best-of-pairs，1024 + balanced + th400）作为工程优化项单独列出，并注明配对与阈值是在验证集上选的。
