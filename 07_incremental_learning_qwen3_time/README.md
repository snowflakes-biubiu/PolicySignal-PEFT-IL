# 07-Time：时间增量（T1–T5）训练与评测

> 从 `07_incremental_learning_qwen3` 拆出的**时间流**工作区。领域流见 `../07_incremental_learning_qwen3_domain/`。
> 代码主体仍复用 `../07_incremental_learning_qwen3/scripts/`，本目录只放时间流专属配置、数据视图和实验记录。

## 1. 数据位置

| 内容 | 路径 |
|---|---|
| 清洗后时间数据 | `data/temporal_clean/`（25 个文件，8.5 MB） |
| 原始对照池 | `data/temporal_raw/` |
| 清洗占比 / 长度普查 | `data/cleaning_summary_table.csv`（仅 temporal 10 行）、`data/corpus_length_profile.json` |
| 人工复核队列 | `data/manual_review_queue_temporal.csv`（948 条） |
| 人工确认 / 抛弃表 | `temporal_test_confirmed_for_T1_T5.csv`（272 条已回填）、`temporal_test_uncertain_for_user.csv`（27 条，已抛弃） |
| 回填脚本 | `run_temporal_backfill_and_check.py` |
| 状态报告 | `T1_T5_DATASET_STATUS.md`、`temporal_status.csv` |
| 金标锚 / 回放池（两流共用） | `../07_incremental_learning_qwen3/data/gold_anchor_test_l1_l2w.jsonl`、`gold_replay_w_pool.jsonl` |

> 主目录 `07_incremental_learning_qwen3/data/temporal_clean` 与 `temporal_raw` 现在是指向本目录的软链（Linux）或 junction（Windows），脚本无需改路径。

## 2. 回填（人工确认 272 条）

```bash
cd 07_incremental_learning_qwen3
python run_temporal_backfill_and_check.py \
  --confirmed temporal_test_confirmed_for_T1_T5.csv \
  --summary-csv data/cleaning_summary_table.csv \
  --refill-limit 400
```

- 只传 `--confirmed`，**不传 `--uncertain`** → 27 条疑难样本按“抛弃”处理；
- 脚本会复用缓存的双强 Teacher，只重跑清洗（约 50 分钟）。

## 3. 只跑时间流的训练

```bash
cd /root/CAPC-CG-Project-06
source /root/capc06.env && export HF_HUB_OFFLINE=1
nohup python 07_incremental_learning_qwen3/scripts/run_07_continual.py \
  --mode all --stream temporal --max-domain-tasks 6 \
  --only qwen3_4b roberta_large \
  > 07_incremental_learning_qwen3_time/logs/run_temporal_all.log 2>&1 &
```

5 种方法：`sequential_ft / ewc / clean_replay / adapter_cl / joint`。

## 4. 当前状态

见 `T1_T5_DATASET_STATUS.md`（回填完成后生成）。
