# 07_incremental_learning_qwen3_domain_new 全流程指南（数据重构 + 自适应持续学习）

本目录集成**新版 D1–D6 数据集构建清洗（Step 1–4，全程免 API）**与**领域增量持续学习训练/补充实验（Step 5–6）**完整代码，重点解决上一轮实验暴露的 4 个核心问题：
1. **Clean 轨 97.78% 天花板效应** → 改为文档硬隔离 + 领域专有度去套话 + Dataset Cartography 分层（30% Easy / 40% Medium / 30% Hard）+ Gemini vs Claude 网页对话盲标对抗；
2. **跨拆分 DocumentID 重叠（50 份）** → 全局 `DocumentID` 硬隔离，强制零重叠；
3. **EWC `estimate_fisher()` OOM** → 永久内置 `del trainer` 释放优化器显存 + `sub_bs=1` 微批 + 仅对 `labels != -100` 有效答案位切片计算 CE；
4. **4090D (24GB) 显存仅用 14GB、训练偏慢** → 新增 `AdaptiveVRAMController`（实时读取 GPU 空闲显存 + 当前阶段文本 P95/Max token 长度，在严格锁定 `target_effective_batch_size=16` 下自动拉满最优 `micro_bs`、`eval_bs`、短句段自动关闭 GC，并配合 `group_by_length=True` + `pad_to_multiple_of=8` 与 OOM 自动降批回退）。

---

## 一、 完整执行步骤

将压缩包解压至项目根目录下的 `07_incremental_learning_qwen3_domain_new/` 后，进入该目录依次执行：

### Step 1：文档硬隔离 + 领域专有度过滤 + Cartography 分层
直接复用旧目录 `../07_incremental_learning_qwen3_time/data/` 中已完成的 `gold_domain_annotated.jsonl` 和 `domain_pool_scored.jsonl`：
```bash
python scripts/prepare/step1_doc_split_and_cartography.py
```

### Step 2：Gemini vs Claude 网页对话盲标对抗（全程免 API）
**Step 2A：导出盲标分批 CSV 与对话提示词**
```bash
python scripts/prepare/step2_adversarial_annotate.py --action export --chunk-size 150
```
- 打开 `data/stage2_adversarial/export_blind/CHAT_ANNOTATION_PROMPT.md` 复制提示词；
- 将 `export_blind/batches/` 下的盲标 CSV（已彻底隐藏原标与双师预测）分别上传给 **Gemini** 和 **Claude** 进行独立标注；
- 把两者的输出文件（`.csv`、或直接复制保存含 ` ```csv ` 代码块的 `.txt`/`.md`、或 `.jsonl`）分别放进：
  - `data/stage2_adversarial/imports/gemini/`
  - `data/stage2_adversarial/imports/claude/`

**Step 2B：自动回收合并、生成共识与分歧终裁表**
```bash
python scripts/prepare/step2_adversarial_annotate.py --action merge
```
- 双强一致样本自动写入 `adversarial_consensus.jsonl`；
- 打开 `data/stage2_adversarial/adversarial_disagreement_for_human.csv`，对照双强理由在 `human_final_label` 填入 `W`/`R`/`N`（残缺填 `DROP`）；
- 可顺手核验 `consensus_audit_sample_100.csv`，供 Step 4 自动计算 Human-vs-LLM Cohen's κ。

### Step 3：组装新版 D1–D6 训练集与分层测试集
```bash
python scripts/prepare/step3_assemble_domain_new.py
```

### Step 4：生成独立质量审计与评估报告
```bash
python scripts/prepare/step4_generate_audit_report.py
```
产出：`reports/DOMAIN_NEW_AUDIT_REPORT.md` 与 `reports/domain_new_audit_metrics.json`。

### Step 5：启动领域增量持续学习训练（含实时显存/长度自适应加速与 EWC OOM 修复）
先跑 1 分钟 `--smoke` 冒烟验证显存调度日志与全链路：
```bash
python scripts/run_07_continual.py --stream domain --models qwen3_4b --methods ewc --seeds 42 --mode run --smoke
```
正式跑齐 6 种核心方法：
```bash
python scripts/run_07_continual.py \
  --stream domain \
  --models qwen3_4b \
  --methods frozen_stage1 sequential_ft ewc clean_replay_b120 cumulative_joint joint \
  --seeds 42 \
  --mode run
```

### Step 6：6×6 跨领域迁移矩阵与 D6→D1 逆序补充实验（可选）
```bash
python scripts/run_07_domain_supplement.py --exp single_domain_6x6 --seed 42
python scripts/run_07_domain_supplement.py --exp reverse_order --methods sequential_ft ewc clean_replay_b120 --seed 42
```

---

## 二、 实时显存 + 文本长度自适应超参说明（`configs/il_07_config.json -> adaptive_vram`）

| 超参 | 默认值 | 作用说明 |
| :--- | :---: | :--- |
| `target_effective_batch_size` | `16` | 严格锁定全局等效批大小，无论 `micro_bs` 如何动态调整，自动换算 `grad_accum` 保持优化动力学完全一致 |
| `target_vram_utilization` | `0.82` | 目标显存利用率（24GB 4090D 目标峰值约 19.6GB，充分吃满算力同时留出 2.2GB 安全余量） |
| `min_micro_batch_size` / `max_micro_batch_size` | `1` / `8` | 允许动态探测的微批上下界 |
| `group_by_length` | `true` | 按文本长度分桶组批，避免短段落被同批长段落 padding 到 1024 |
| `pad_to_multiple_of` | `8` | TensorCore BF16 长度 8 对齐加速 |
| `auto_disable_gc_when_safe` | `true` | 当该阶段 `P95 <= 480` 且空闲显存 `>= 11.5GB` 时自动关闭 Gradient Checkpointing，额外提速 ~35% |
| `oom_auto_fallback` | `true` | 运行期若遇极端长文本峰值触发 OOM，自动开启 GC 并减半 `micro_bs`、加倍 `grad_accum` 无缝重试 |
