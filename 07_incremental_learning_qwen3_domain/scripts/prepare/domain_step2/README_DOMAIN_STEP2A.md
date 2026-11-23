# 领域增量 Step 2A：双师打分与五级分层分流

解压覆盖到工程根目录后，在带 GPU（RTX 4090D）的环境中运行：

```bash
python 07_incremental_learning_qwen3_time/scripts/prepare/domain_step2/step2a_dual_teacher_score_and_split.py
```

脚本会自动复用 `assets/07_incremental_learning_qwen3/teachers/` 中已训练好的 `RoBERTa-large` 与 `Qwen3-4B` 双师模型对 `domain_pool_verified.jsonl`（17,226 条）打分并缓存到 `domain_pool_scored.jsonl`，随后在 `07_incremental_learning_qwen3_time/data/domain_step2/` 生成：
1. `domain_step2a_routing_summary.md`（各域 36 个桶的 Tier 1 / Tier 3 / Tier 4 / Tier 5 数量与缺口明细）
2. `domain_tier4_gemini_verify_queue.csv`（双师高置信纠偏队列，回传给 Gemini 校验）
3. `domain_tier2_llm_joint_queue.csv`（仅针对仍有缺口的桶导出的 Tier 5 难样本，供 Claude + Gemini 联合判别）
