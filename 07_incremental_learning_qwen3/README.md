# 07 阶段 v2.2：四分法双师清洗 + LV1/LV2(W)均衡金标锚定 + 全片长文本还原

## v2.2 核心特性
1. **双 Teacher 四分法清洗（`RoBERTa-large len=512` + `Qwen3-4B len=1024`）**：
   - **Rule D（直接删除）**：双方 Top-2 均高且低 Margin（`p2 >= 0.22` 且 `p1 - p2 <= 0.40`），直接剔除边界骑墙样本。
   - **Rule C（人工纠偏队列）**：`pred_rob != pred_qwen`（你对我错/你错我对），导出至 `manual_review_queue_{temporal,domain}.csv`，填写 `manual_label` 后可通过 `--apply-manual-review` 回流。
   - **Rule B（双师高置信直修）**：`pred_rob == pred_qwen != auto_R1` 且 `min(p1) >= 0.85, mean >= 0.88`，直接修正标签。
   - **Rule A（三方一致入库）**：`pred_rob == pred_qwen == auto_R1` 且 `mean >= 0.75`。
2. **`LV1 (900)` + `LV2 (1600 全为 W)` 均衡金标锚定 + `DocumentID` 跨集隔离**：
   - 合并去重后，按同阶段 `R/N` 实际金标数对齐控制 `W` 金标注入上限（单类 `<=40%`），防止 `W` 垄断造成来源偏差；多余 `LV2(W)` 进入回放备用池与全局纯金标尺。
3. **全片 `len >= 768` 长文本按真实比例主动补齐 + 统一 `max_length = 1024` (`bs=2×ga=2`)**。

## 执行命令（仓库根目录）
```bash
# 1. 正式执行 07-1 清洗、长文本回捞与人工复核队列导出
nohup python 07_incremental_learning_qwen3/scripts/prepare/build_07_gold_clean_datasets.py --max-domain-tasks 6 \
  > 07_incremental_learning_qwen3/logs/build_07_data.log 2>&1 &

# (可选) 若人工填写了 manual_review_queue_*.csv 的 manual_label 列，执行回流重生成：
python 07_incremental_learning_qwen3/scripts/prepare/build_07_gold_clean_datasets.py --max-domain-tasks 6 \
  --apply-manual-review 07_incremental_learning_qwen3/data/manual_review_queue_temporal.csv 07_incremental_learning_qwen3/data/manual_review_queue_domain.csv

# 2. 运行 07-2 持续学习全矩阵
nohup python 07_incremental_learning_qwen3/scripts/run_07_continual.py --mode all \
  --stream both --max-domain-tasks 6 --only qwen3_4b roberta_large \
  > 07_incremental_learning_qwen3/logs/run_07_all.log 2>&1 &
```
