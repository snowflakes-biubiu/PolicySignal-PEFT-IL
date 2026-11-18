# 07-Time：时间增量（T1–T5）训练与评测

> **本目录已独立**：代码、配置、数据、报告都在这里，不再依赖 `07_incremental_learning_qwen3`（该目录已删除）。
> 领域流见 `../07_incremental_learning_qwen3_domain/`，两套互不影响，只共用 `assets/07_incremental_learning_qwen3/teachers`（双强 Teacher 缓存）。

## 1. 目录结构

```
07_incremental_learning_qwen3_time/
├── configs/il_07_config.json          # 只含 streams.temporal
├── scripts/
│   ├── il_07_common.py                # IL07_ROOT = 本目录（自适应）
│   ├── run_07_continual.py            # 训练编排（--stream 默认 both，会自动过滤为 temporal）
│   ├── prepare/build_07_gold_clean_datasets.py
│   ├── prepare/recompute_07_weights.py
│   └── validation/selfcheck_07.py
├── data/
│   ├── temporal_clean/                # 25 文件 / 8.5 MB（已回填 272 条）
│   ├── temporal_raw/
│   ├── manual_review_queue_temporal.csv
│   ├── cleaning_summary_table.csv     # 只含 temporal 10 行
│   ├── cleaning_summary_report.md
│   ├── corpus_length_profile.json
│   ├── gold_anchor_test_l1_l2w.jsonl
│   └── gold_replay_w_pool.jsonl
├── review/
│   ├── temporal_test_confirmed_for_T1_T5.csv   # 272 条（已回填）
│   └── temporal_test_uncertain_for_user.csv    # 27 条（已抛弃）
├── reports/
│   ├── T1_T5_DATASET_STATUS.md
│   └── temporal_status.csv
├── tools/
│   └── run_temporal_backfill_and_check.py
└── logs/
```

## 2. 当前数据状态

| 任务 | train | test | 备注 |
|---|---:|---:|---|
| T1 | 600 | 279 | R 缺 21 |
| T2 | 600 | 280 | R 缺 20 |
| T3 | 600 | 300 | 满 |
| T4 | 600 | 300 | 满 |
| T5 | 600 | 300 | 满 |

详见 `reports/T1_T5_DATASET_STATUS.md`。

## 3. 回填（已执行，无需重跑）

```bash
cd 07_incremental_learning_qwen3_time
python tools/run_temporal_backfill_and_check.py \
  --confirmed review/temporal_test_confirmed_for_T1_T5.csv \
  --summary-csv data/cleaning_summary_table.csv \
  --refill-limit 400
```

## 4. 启动时间流全矩阵

```bash
cd /root/CAPC-CG-Project-06
source /root/capc06.env && export HF_HUB_OFFLINE=1
nohup python 07_incremental_learning_qwen3_time/scripts/run_07_continual.py \
  --mode all --max-domain-tasks 6 --only qwen3_4b roberta_large \
  > 07_incremental_learning_qwen3_time/logs/run_temporal_all.log 2>&1 &
```

- 5 种方法：`sequential_ft / ewc / clean_replay / adapter_cl / joint`；
- `--stream` 默认 `both`，但 config 只有 `temporal`，实际只会跑时间流。

## 5. 自检

```bash
python 07_incremental_learning_qwen3_time/scripts/validation/selfcheck_07.py
python 07_incremental_learning_qwen3_time/scripts/run_07_continual.py --mode plan
```
