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
