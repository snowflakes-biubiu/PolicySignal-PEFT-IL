# 领域增量 Step 2B：定稿组装与启动训练

解压覆盖到工程根目录后，直接运行（纯 CPU 秒级完成）：

```bash
python 07_incremental_learning_qwen3_time/scripts/prepare/domain_step2/step2b_assemble_domain_datasets.py
```

脚本会自动完成：
1. 生成 `07_incremental_learning_qwen3_time/data/domain_clean/D{1..6}_{域名}_{train,test}.jsonl` 与 `_manifest.csv`；
2. 生成 `joint_joint600.jsonl`、`joint_jointfull.jsonl` 及 `.sha256`、`global_gold_anchor_test.jsonl`；
3. 自动向 `configs/il_07_config.json` 注册 `streams.domain`；
4. 输出 `07_incremental_learning_qwen3_time/reports/DOMAIN_FINAL_CLEANING_REPORT.md`。

核对报告无误后，即可直接启动领域增量 `Qwen3-4B` 训练（可先跑 `--methods frozen_stage1 sequential_ft ewc clean_replay_b120 cumulative_joint joint`）。
