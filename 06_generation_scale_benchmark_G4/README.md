# 06 G4：多种子稳定性检验 (G4-1) 与政令语气推理增强 (G4-2)

本目录承载第 06 期收官阶段实验：
- **G4-1（三随机种子稳定性检验）**：在锁定的最优样本量档位上跑 `seeds = [13, 42, 2025]`（其中 `seed=42` 自动复用 G3 或 G3-SSL 已有结果，仅需补训 `seed=13` 与 `2025`），输出论文表格所需的 `Mean ± Std`（Acc / Macro-F1 / Kappa / 瓶颈类 F1）。
- **G4-2（Level-2 政令语气与受限思维链推理增强）**：针对 Level-2 的 `C/G/Y` 隐含语气边界，对比两种推理增强策略：
  1. `cue_prompt`：政令赋权(B)/问责施压(Y)/试点弹性(C)/宏观倡导(G)四维信号词显式扫描提示 + 单 Token 受限解码；
  2. `think_cot`：启用 Qwen3 原生 `enable_thinking=True`，在训练期监督 `<think>政令要素短理由</think>\n{label}`，评估期先贪婪生成 `<think>...</think>` 推理链再对候选标签做精确受限概率预测（100% 合法标签 + 保留显式推理链）。

---

## 1. 等 G3-SSL 跑完后如何修改关键参数（二选一）

### 方式 A：修改 `configs/g4_matrix.json` 第 17–24 行
打开 `06_generation_scale_benchmark_G4/configs/g4_matrix.json`，直接修改 `best_from_g3.task2_level2`：
```json
    "task2_level2": {
      "data_source": "g3_ssl",
      "per_class": 800,
      "silver_weight": 0.5,
      "polish": true,
      "primary_model": "qwen3_4b_bf16_r8",
      "compare_models": [
        "qwen3_4b_bf16_r8",
        "chinese_roberta_large"
      ]
    }
```
- 若 G3-SSL 胜出：设 `"data_source": "g3_ssl"`，`"per_class"` 填胜出档位（`500` / `800` / `1200`），若 `ssl_co_polish` 优于 `ssl_co_mix` 则设 `"polish": true`。
- 若原 G3 的 `500/类` 仍最优：保持默认的 `"data_source": "g3"`, `"per_class": 500`, `"polish": false` 即可，无需改动。

### 方式 B：不改文件，直接用命令行参数覆盖
`run_g4.py` 原生支持 `--l2-source`、`--l2-per-class`、`--l2-polish` / `--no-l2-polish`：
```bash
# 示例：直接指定使用 G3-SSL 的 800/类 + 金标准精调策略运行 G4
python 06_generation_scale_benchmark_G4/scripts/run_g4.py --mode plan \
  --l2-source g3_ssl --l2-per-class 800 --l2-polish
```

---

## 2. AutoDL 云端运行指令（仓库根目录 `/root/CAPC-CG-Project-06`）

```bash
# 1) 静态与逻辑自检
python 06_generation_scale_benchmark_G4/scripts/validation/selfcheck_g4.py

# 2) 预览实验排期（自动标出可复用的 seed=42 单元）
python 06_generation_scale_benchmark_G4/scripts/run_g4.py --mode plan

# 3) 后台运行 G4-1 + G4-2 全量实验并生成 g4_report.md
nohup python 06_generation_scale_benchmark_G4/scripts/run_g4.py --mode all \
  > 06_generation_scale_benchmark_G4/logs/run_g4.log 2>&1 &
```

---

## 3. 实测结果（2026-11-15，RTX 4090D）

17 个单元全部完成（seed=42 复用 5 个，实际训练 12 个），约 2 小时。

### G4-1：3 种子稳定性（Mean ± Std）

| 任务 | 模型 | 单类 | Acc | Macro-F1 | Kappa | 瓶颈类 F1 |
|---|---|---:|---|---|---|---|
| L1 | 编码器 0.33B | 200 | 0.9522 ± 0.0069 | 0.9523 ± 0.0068 | 0.9283 ± 0.0103 | 0.9397 ± 0.0082 |
| L1 | Qwen3-1.7B r8 | 200 | 0.9567 ± 0.0027 | 0.9567 ± 0.0027 | 0.9350 ± 0.0041 | 0.9524 ± 0.0020 |
| L1 | Qwen3-4B r8 | 200 | **0.9611 ± 0.0042** | 0.9611 ± 0.0042 | 0.9417 ± 0.0062 | 0.9519 ± 0.0051 |
| L2 | 编码器 0.33B | 500 | **0.8717 ± 0.0042** | 0.8720 ± 0.0043 | 0.8289 ± 0.0057 | 0.8072 ± 0.0049 |
| L2 | Qwen3-4B r8 | 500 | 0.8667 ± **0.0116** | 0.8672 ± 0.0117 | 0.8222 ± 0.0154 | 0.8123 ± 0.0160 |

### G4-2：推理增强对照（seed=42，L2 500/类）

| 模式 | Acc | Macro-F1 | G-F1 | 错题数 | 训练(s) |
|---|---:|---:|---:|---:|---:|
| `standard`（4B，seed42 单点） | 0.8825 | 0.8831 | 0.8350 | 47/400 | 1094 |
| `cue_prompt` | 0.8625 | 0.8628 | 0.8122 | 55/400 | 1637 |
| `think_cot` | 0.8500 | 0.8507 | 0.7839 | 60/400 | 1734 |

> 对照口径：`standard` 的 seed42 是 3 个种子中的最高点（0.8625 / 0.8825 / 0.8550），
> 更公平的基线是 **0.8667 ± 0.0116**（G4-1 的 3 种子均值），下表结论按此口径解释。

### 结论

1. **L1 的 4B 优势是稳的**：0.9611 ± 0.42pp，三种子里均高于 1.7B（0.9567）与编码器（0.9522）。
2. **L2 上编码器反而更好、更稳**：0.8717 ± 0.42pp vs 4B 的 0.8667 ± 1.16pp（方差约 3 倍）。
   G3 里 4B/500 的 0.8825 是 3 个种子中的最高点（0.8625 / 0.8825 / 0.8550），**不能当作典型值**；
   论文的 L2 主表应报 3 种子均值±标准差，或直接用编码器。
3. **G4-2 两种增强都没有带来收益**：
   - `cue_prompt` 0.8625，相对 3 种子均值 0.8667 为 **−0.42pp**（约 2 条样本，噪声内），
     相对 seed42 单点为 −2.0pp；
   - `think_cot` 0.8500，相对 3 种子均值 **−1.67pp**（G-F1 −2.84pp），是明确退化；
   - 两者训练时间比标准模式多 50%–60%（1637 s / 1734 s vs 1094 s）。
4. **thinking 的错题更多**：60/400，其中 `G→C` 从 8 增至 14、`C→G` 从 9 增至 11。
   显式推理链没有消解 G/C 边界，反而让模型更倾向把模糊条款判成 C。
5. **cue_prompt 的信号词提示是双刃剑**：`B→G` 从 7 增至 8、`Y→C` 从 6 增至 8，
   模型过度依赖关键词而忽略了整段语义。

### 对论文的建议

- **L1 主表**：Qwen3-4B r8 / 200 per class，0.9611 ± 0.0042。
- **L2 主表**：中文 RoBERTa-large / 500 per class，0.8717 ± 0.0042；4B 作为“大模型 + 弱银标不稳定”的对照，
  同时报告其 0.8667 ± 0.0116。
- **G4-2 作为负结果**：在小样本政策分类上，显式信号词或受限 CoT 均不能突破 0.89，
  原因集中在 G↔C 的语义边界，而不是推理深度。
