# 07-Domain：领域增量（D1–D6）训练与评测

> **本目录已独立**：代码、配置、数据都在这里，不再依赖 `07_incremental_learning_qwen3`（该目录已删除）。
> 时间流见 `../07_incremental_learning_qwen3_time/`，两套只共用 `assets/07_incremental_learning_qwen3/teachers`。
> **当前阶段暂不训练**，等时间流（T1–T5）跑完后启动。

## 0. 目录结构

```
07_incremental_learning_qwen3_domain/
├── configs/il_07_config.json      # 只含 streams.domain
├── scripts/                       # il_07_common / run_07_continual / prepare / validation
├── data/
│   ├── domain_clean/ domain_raw/
│   ├── manual_review_queue_domain.csv
│   ├── cleaning_summary_table.csv # 只含 domain 12 行
│   ├── cleaning_summary_report.md
│   ├── corpus_length_profile.json
│   ├── gold_anchor_test_l1_l2w.jsonl
│   └── gold_replay_w_pool.jsonl
└── logs/
```

## 1. 数据位置

| 内容 | 路径 |
|---|---|
| 清洗后领域数据 | `data/domain_clean/`（6 域 × train/test） |
| 原始对照池 | `data/domain_raw/` |
| 清洗占比 / 长度普查 | `data/cleaning_summary_table.csv`（仅 domain 12 行）、`data/corpus_length_profile.json` |
| 领域人工复核队列 | `data/manual_review_queue_domain.csv`（947 条待裁决） |
| 金标锚 / 回放池（两流共用） | `../07_incremental_learning_qwen3/data/gold_anchor_test_l1_l2w.jsonl`、`gold_replay_w_pool.jsonl` |

> 主目录 `07_incremental_learning_qwen3/data/domain_clean` 与 `domain_raw` 现在是指向本目录的软链（Linux）或 junction（Windows）。

## 2. 启动命令（时间流完成后）

```bash
cd /root/CAPC-CG-Project-06
source /root/capc06.env && export HF_HUB_OFFLINE=1
nohup python 07_incremental_learning_qwen3_domain/scripts/run_07_continual.py \
  --mode all --max-domain-tasks 6 --only qwen3_4b roberta_large \
  > 07_incremental_learning_qwen3_domain/logs/run_domain_all.log 2>&1 &
```

## 3. 已知问题

- 领域 test 配额仍有缺口（D3 219、D4 245、D5 229、D6 204），时间流回填不影响领域流；
- 若要严格 300，需要单独对领域队列做人工裁决或放宽 `triple_agree_min_prob`。
