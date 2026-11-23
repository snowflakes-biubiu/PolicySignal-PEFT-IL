# 05 增量学习数据集：T1–T5 与 D1–D6 的构建过程与现状

> 依据：`05_incremental_learning_time/continual_learning_plan.md`、`实验现状与参数配置总览.md`、
> 两个 `data/*/build_report.json`、`joint` 的 manifest，以及实际数据文件统计（2026-11-17 核对）。

## 1. 一页概览

| 维度 | 时间增量（Time） | 领域增量（Domain） |
|---|---|---|
| 目录 | `05_incremental_learning_time` | `05_incremental_learning_domain` |
| 切分依据 | 发布年份 | 政策标题所属领域 |
| 任务数 | **5**（T1–T5） | **6**（D1–D6） |
| 每任务 train/test | 600 / 300（N/R/W 各 200 / 100） | 600 / 300（N/R/W 各 200 / 100） |
| 数据文件 | 10 个 jsonl + 20 个 manifest | 12 个 jsonl + 24 个 manifest |
| 行数 / 体积 | 4 500 行 / 5.34 MB | 5 400 行 / 6.77 MB |
| 标签来源 | 语料 `R_1` 列（自动回打） | 同左（`R_1`）+ `boundary-v4` 领域标注 |

> 注意：领域增量实际是 **D1–D6 共 6 个域**（含 D6 公共安全与应急管理），不是 5 个。

## 2. 共同底座：语料与标签

- **语料**：中国中央政府政策文件 1949–2023，段落级（`shared/datasets`，raw 498 MB / processed 6.8 GB）。
- **标签 N/R/W**：一律取自语料的 `R_1` 列——论文 §5 微调模型对全量语料的回打结果，
  不是人工金标。数据文件里 `label_source` 字段即 `auto_R1`。
- **二级标签**：`level2_auto` 字段保留了细类（06 阶段用的 B/Y/C/G 即来源于此体系）。
- **领域标签**：`boundary-v4` 分类法，14 个领域 + “无法归类”，**仅凭标题**判定，
  每个领域写明“包含 / 不含（→去向）”，并附 1949–1978 历史用语对照与边界判例。

## 3. 时间增量：T1–T5

### 3.1 五个年份窗口

| 任务 | 年份区间 | 候选文档 | 候选段落 | train 文档数 | test 文档数 | 平均文本长度 |
|---|---|---:|---:|---:|---:|---:|
| T1 | 1949–1978 | 1 887 | 5 735 | 438 | 228 | 162.9 |
| T2 | 1979–1992 | 18 404 | 59 895 | 586 | 290 | 166.5 |
| T3 | 1993–2002 | 37 286 | 119 097 | 597 | 298 | 169.1 |
| T4 | 2003–2012 | 118 174 | 324 387 | 595 | 300 | 188.9 |
| T5 | 2013–2023 | 149 130 | 436 842 | 596 | 299 | 195.4 |

候选规模随年代增长近 80 倍，但每期只取 600 / 300，**样本量与文本长度都被人为对齐**，
这是“时代漂移”实验而非“数据量增长”实验的前提。

### 3.2 构建流程

```
全量语料（段落级，含 R_1/R_2/年份/标题/发文机关）
  → 过滤：R_1 ∈ {N,R,W}、年份可解析、20 ≤ len ≤ 768
  → 去重：文档级 + 文本归一化后去重
  → 排除：与 gold 验证集重合的文档（load_gold_norm_texts）
  → 分期：按年份落入 T1–T5 五个窗口
  → 期内均衡：每类按年份分层，抽到 200（train）/ 100（test）
  → 互斥校验：文本与文档不跨任务、不跨 train/test（purge_temporal_overlap.py）
  → 输出：T{i}_{区间}_train.jsonl / _test.jsonl + manifest.csv + build_report.json
```

- 参数：`seed=42`、`min_len=20`、`max_len=768`、`n_train_per_class=200`、`n_test_per_class=100`、`max_para_per_doc=4`。
- 期内年份均衡：T3–T5 各年每类 10–20 条；T1 因 1959–1975 语料稀少，个别年份只能取到 1–4 条（build_report 有逐年纪录）。
- 训练超参（时间增量实验）：Epoch 2、LoRA r16 / α32 / lr 2e-4、目标模块 q/k/v/o_proj。

## 4. 领域增量：D1–D6

### 4.1 六个领域

| 任务 | 领域 | train 文档数 | test 文档数 | 覆盖年代 |
|---|---|---:|---:|---|
| D1 | 经济与财税金融 | 490 | 254 | T1–T5 |
| D2 | 教育 | 396 | 232 | T1–T5 |
| D3 | 卫生健康与食药 | 400 | 248 | T1–T5 |
| D4 | 农业与农村 | 406 | 251 | T1–T5 |
| D5 | 自然资源与生态环境 | 439 | 247 | T1–T5 |
| D6 | 公共安全与应急管理 | 401 | 225 | T1–T5 |

每个域 600 train / 300 test，N/R/W 各 200 / 100；6 域合计 5 400 段。

### 4.2 构建流程

```
14 类 boundary-v4 标题分类（classify_domains.py）
  → 全量唯一标题打标（title_domain_labels_v14.jsonl）
  → composite 候选池（build_composite_pool / refill_composite_pool）
  → 人工核对（verify_composite / audit_final_5400 / blind_audit_final）
  → final 5 400 段（每域 900 段：600 train + 300 test）
  → 按域分层抽取，N/R/W 各 200/100，并保持 T1–T5 年代分布（by_class_era）
  → 段落互斥校验（paragraph_exclusive=true）
  → 输出：D{i}_{领域}_train.jsonl / _test.jsonl + manifest + build_report.json
```

- **段落严格互斥，文档不互斥**：同一份政策文件的段落可以分别进入不同域，但同一段落不会重复出现。
- 每个域的 900 段都来自 `data/domain_v14/composite/final`，即 14 类里被人工核对通过的那批；
  5 400 = 6 域 × 900，恰好等于该 final 集合的总量，说明领域增量**用尽了全部人工核对数据**。
- 年代分布不均：T4/T5 占 70% 左右，T1 每类仅 1–10 条（政策文件的历史分布本身如此）。

## 5. 联合训练集（joint）

| 集合 | 规则 | 行数 | 用途 |
|---|---|---:|---|
| `joint_joint600` | 每任务每类抽 40 条（时间 5×120=600；领域 6×100=600），N/R/W 各 200 | 600 | 等量“多任务联合”对照 |
| `joint_jointfull` | 全部任务 train 合并（时间 3 000；领域 3 600） | 3 000 / 3 600 | 全历史数据上界参照 |

两者都有 `*.sha256` 与 manifest（含 `sample_ids` 与逐任务配额），可精确复现抽样。

## 6. 当前文件清单

| 路径 | 内容 | 规模 |
|---|---|---:|
| `05_incremental_learning_time/data/temporal/` | 5 期 × (train/test jsonl + 2 manifest) + `build_report.json` | 21 文件 / 4 500 行 / 5.34 MB |
| `05_incremental_learning_time/data/joint/` | joint600、jointfull、manifest、sha256 | 7 文件 / 3 600 行 / 3.73 MB |
| `05_incremental_learning_domain/data/domain_incremental/` | 6 域 × (train/test jsonl + 2 manifest) + `build_report.json` + `validate_report.json` | 26 文件 / 5 400 行 / 6.77 MB |
| `05_incremental_learning_domain/data/joint/` | joint600、jointfull、manifest、sha256 | 7 文件 / 4 200 行 / 4.51 MB |

每个 jsonl 单行字段一致：`text`、`label`(N/R/W)、`label_source`(auto_R1)、`level2_auto`、
`DocumentID`、`DocumentKey`（ID+日期+标题）、`ParagraphID`、`year`、`era`/`period`、`Title`、
`IssuingDepartment`、`Category`、`Validity`、`domain`（领域集有）、`split`、`task`（领域集有）。

## 7. 已知限制（写论文必须披露）

1. **标签是自动回打（R_1），不是人工金标**；L1 的 N/R/W 与二级标签都继承同一模型的偏差。
2. **类别强制 1:1:1**：抽样时每类等量，因此 600 条训练集**不代表**语料真实的国家/市场/社会比例，
   只能用于“可控类别平衡下的时代漂移/领域漂移”实验。
3. **时间增量的遗忘不显著**：结果说明中 E1（无保护顺序微调）BWT 为 +0.67pp、KR 100.8%，
   说明该设置下“同分布累积”掩盖了遗忘，EWC/Replay 没有发挥空间；这是实验判别力问题，不是方法结论。
4. **领域增量文档不互斥**：同一份文件的不同段落可进入不同域，存在“同文档上下文”泄漏的可能；
   段落级严格互斥，但跨域评测仍可能受益于同一文件的其他段落。
5. **年代分布不均**：T1 每类仅 1–10 条，T4/T5 占七成；跨年代比较时要按年代分层报告。
6. **旧批次 E4（Adapter-CL）训练/推理不一致**已在 2026-11-05 修复（`--adapter-inference route`），
   但 11-04 批次的 E4 结果不可用于方法排名。

## 8. 与 06 阶段的关系

- 06 的 **L1（W/R/N）** 与 **L2（B/Y/C/G）** 使用的是同一语料、同一 `R_1` 标签体系与 `level2_auto`；
  区别在于 06 只做**单任务分类**（600 / 1200 条训练），不按年代或领域切分。
- 05 的 T/D 划分可以视为 06 的“分布漂移版本”：同样的标签定义，按时间或领域切成多个子任务。
- 因此两阶段的结论可以互相引用，但**不能直接比较绝对 Acc**：
  05 每任务只有 600 条且按年份/领域强约束，06 是 200/类（600 条）或 300/类（1200 条）的随机分层。
