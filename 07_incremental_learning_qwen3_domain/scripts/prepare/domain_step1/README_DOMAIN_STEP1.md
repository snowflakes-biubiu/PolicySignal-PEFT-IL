# 领域增量 Step 1：金标领域标定 + 候选池按时间段权重足量扩充（省 Token 批量版）

解压覆盖到工程根目录（确保包含 `07_incremental_learning_qwen3_time/`）。以下脚本均不依赖 `torch`，可在 CPU 环境直接运行。

## 1. 省 Token 机制（默认开启）
- `--batch-size 15`：每次请求打包 15 条段落，共享一份 `system_prompt` 并返回 JSON 数组；
- `--prompt-mode lite`：`step1a` 使用 ~2,400 字 14 域摘要，`step1c` 使用 ~1,300 字 6 域边界摘要（如需全量规则可切 `--prompt-mode full`）；
- `--max-chars 400`：长段落自动做头尾保留截断（头 250 + 尾 150）；
- 默认关闭思考模式（`enable_thinking=False`）。

## 2. 执行顺序

### (1) 论文原金标段落级领域标定（统计短板效应上限）
```bash
python 07_incremental_learning_qwen3_time/scripts/prepare/domain_step1/step1a_annotate_gold_domains.py --dry-run
python 07_incremental_learning_qwen3_time/scripts/prepare/domain_step1/step1a_annotate_gold_domains.py \
  --model qwen-plus --batch-size 15 --prompt-mode lite --max-chars 400 --workers 8 --resume
```

### (2) 按全量语料 T1–T5 实际权重一次性足量扩充 6 域候选池
```bash
python 07_incremental_learning_qwen3_time/scripts/prepare/domain_step1/step1b_expand_domain_pool.py
```

### (3) 对扩充候选池做段落级领域二次核验（剔除跨领域跑偏段落）
```bash
python 07_incremental_learning_qwen3_time/scripts/prepare/domain_step1/step1c_verify_pool_domains_api.py --dry-run
python 07_incremental_learning_qwen3_time/scripts/prepare/domain_step1/step1c_verify_pool_domains_api.py \
  --model qwen-plus --batch-size 15 --prompt-mode lite --max-chars 400 --workers 10 --resume
```
