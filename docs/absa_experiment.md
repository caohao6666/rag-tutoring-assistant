# RAG-ABSA 探索实验：口径、结果与复现

本文记录项目中 RAG 用于方面级情感分析（Aspect-Based Sentiment Analysis, ABSA）的探索实验。**这些实验是小型探索性对照，不是已发表结论，也没有证明 RAG 带来稳定提升。** 所有数字都可以从 `evals/absa/results/` 的原始 JSON 用 `evals/absa/summarize_results.py` 离线复核。

## 1. 研究问题与一句话结论

- 问题：在标注样例有限时，把训练集中相似样例或从中抽取的非标签知识作为检索上下文，能否帮助小规模 LLM 判断「评论中某个方面词的情感」？
- 设置：SemEval-2014 Task 4 Restaurant；训练 3693 条、测试 1134 条；四条情感标签 `positive / negative / neutral / conflict`；主实验模型 `qwen2.5:7b`（本地 Ollama，temperature=0，单模型）。
- 结论：带标签的相似样例会把标签先验带入提示；过滤/隐藏标签/加守卫提示只能止损，未稳定超过同模型 No-RAG。非标签观点词知识卡与 No-RAG 基本持平（差异约 1 条样本），不显著。

## 2. 第一轮：No-RAG / Full-RAG / Filtered-RAG

### 2.1 设置

- 测试阶段用 BM25 从训练集检索 Top-5 相似样例作为参考上下文。
- `no_rag`：只给评论文本 + 方面词。
- `full_rag`：直接给检索到的 5 条带标签参考样例。
- `filtered_rag`：对参考样例做方面词一致性过滤，并做相对分数截断（阈值 0.6）等，平均保留 3.73/5 条；1134 条测试中没有过滤后为空的样本。
- 全量评测条目数 1134；类别分布 positive 728 / negative 196 / neutral 196 / conflict 14。

### 2.2 全量结果

| 模式 | Accuracy | Macro-F1 | positive F1 | negative F1 | neutral F1 | conflict F1 |
|---|---|---|---|---|---|---|
| No-RAG | **0.8501** | **0.5614** | 0.9368 | 0.8209 | 0.4881 | 0 |
| Full-RAG | 0.8430 | 0.5539 | 0.9339 | 0.8182 | 0.4636 | 0 |
| Filtered-RAG | 0.8395 | 0.5489 | 0.9314 | 0.8174 | 0.4467 | 0 |

- 过滤把参考样例的方面匹配率从 0.6071 提升到 0.8073，但分类效果没有同步提升；Accuracy 与 Macro-F1 都略低于 No-RAG。
- conflict 类只有 14 条，模型全部没有预测出来（F1=0）。
- 成对预测差异（同一测试集、同一模型）：
  - `no_rag` vs `full_rag`：41 条预测不同；gold 分布 conflict 1 / negative 6 / neutral 23 / positive 11。
  - `no_rag` vs `filtered_rag`：46 条不同；gold 分布 conflict 1 / negative 5 / neutral 29 / positive 11。
  - `full_rag` vs `filtered_rag`：20 条不同；gold 分布 negative 3 / neutral 15 / positive 2。
  - **任意两种模式预测不同（任一模式与另两个不一致）的题目共 53 条**；这 53 条的 gold 分布是 neutral 33 / positive 12 / negative 7 / conflict 1。不要把「53 条差异的分布」写成整个测试集分布。
- 原始结果：`evals/absa/results/absa_eval_full.json`。另有 `absa_eval_pilot100.json`（100 条探索实验，seed 42），仅作历史保留，不要与全量结果混用。

## 3. 第二轮：标签噪音与过滤变体（v2）

### 3.1 为什么要做

进一步诊断发现，过滤后的带标签参考样例虽然方面词更一致，但其情感标签不总与目标样例一致（离线统计中多数投票也不稳定）。模型可能从参考样例的标签分布学到了错误先验。

### 3.2 变体与抽样

- `filtered_guard`：过滤后仍给标签，但加强系统提示，要求独立判断、不要模仿参考标签。
- `filtered_unlabeled`：过滤后隐藏参考样例的标签。
- `filtered_top3_unlabeled`：只保留前 3 条且隐藏标签。**该变体只在 seed 42 跑过。**
- `strict_aspect_unlabeled`：只保留方面词精确一致的样例并隐藏标签。
- `no_rag`：不使用参考样例。
- 抽样：seed 42 / 7 / 123 各抽 100 条测试样例；**三组样本不是互斥的**：两两重叠为 42∩7=8、7∩123=7、42∩123=11，并集为 274 条。均值是三个 seed 的均值，不是 300 条独立样本的总体估计；没有统计显著性检验。
- v2 中 `filtered_top3_unlabeled` 只出现在 seed 42，因此其均值不能与三个 seed 的变体直接比较。

### 3.3 三 seed 结果（Accuracy / Macro-F1 的 seed 均值）

| 变体 | Accuracy | Macro-F1 | 可用 seeds | 参考样例条数均值 | 无参考样例数（均值） |
|---|---|---|---|---|---|
| No-RAG | 0.8400 | 0.5469 | 42, 7, 123 | 0 | 100 |
| Filtered-RAG（带标签） | 0.8133 | 0.5192 | 42, 7, 123 | 3.7467 | 0 |
| Filtered + guard（带标签+防模仿提示） | 0.8300 | 0.5224 | 42, 7, 123 | 3.7467 | 0 |
| Filtered + unlabeled（隐藏标签） | 0.8433 | 0.5500 | 42, 7, 123 | 3.7467 | 0 |
| Strict-aspect + unlabeled | 0.8467 | 0.5575 | 42, 7, 123 | 2.3933 | 31.0 |
| Filtered Top-3 + unlabeled | 0.7900 | 0.5015 | **仅 42** | 2.69 | 0 |

- strict 变体在 seed 42/7/123 中分别有 33 / 32 / 28 条没有找到任何精确方面匹配的参考样例（均值 31），所以它的均值和「总是给你 3–4 条参考」的变体并不同质。
- 三 seed 的 `filtered_rag` 平均参考条数分别是 3.91 / 3.74 / 3.59；其余带参考的三 seed 变体没有无参考样例。
- 结论：隐藏标签或加强提示能消除带标签参考样例的负作用，但没有稳定超过 No-RAG；在 7B 模型 + 带标签相似样例设置下，检索主要提供「标签先验」而非模型缺少的新知识。

### 3.4 pilot 与 v2 的同 seed 对比（复现性问题）

- seed 42、100 条的旧 `filtered_rag` 是 0.7800 / 0.5139；v2 的 `filtered_rag`（seed 42）是 0.7700 / 0.5033。
- 逐条比对同一批 100 条，只有 **1 条预测不同**：`36072604#1106889#0#1`，gold=negative，旧 pilot 预测 negative，v2 预测 neutral。
- 因此不能写成「v2 在 seed42 提升/复现了 pilot 结果」。不同运行版本之间的差异只是运行/提示版本差异，不是方法增益。

原始结果：`absa_eval_v2.json`（seed 42）、`absa_eval_v2_seed7.json`、`absa_eval_v2_seed123.json`。

## 4. 第三轮：非标签知识

### 4.1 设计

第二轮说明带标签参考样例的标签先验有害。本轮不提供任何 ABSA 样本标签，比较：

| 变体 | 给模型的输入 |
|---|---|
| No-RAG | 仅评论 + 方面词 |
| Unlabeled examples | 过滤后的参考评论，隐藏标签（最多 3 条；不使用参考标签） |
| Opinion knowledge | 方面-观点词知识卡（不使用参考样例、不使用训练标签） |
| Opinion knowledge + unlabeled | 知识卡 + 无标签参考评论 |

知识卡构建：完全忽略训练标签；在训练集评论文本中统计方面词前后 ±6 token 窗口内共现的候选词，用 Bing Liu 公开 positive/negative 观点词典判定词的极性，再按方面+极性保留支持度高的词；某方面没有条目时回退到全局高频观点词。提示告诉模型该方面常伴随哪些褒贬词，要求模型独立判断。

### 4.2 词典与覆盖审计（重要）

- 训练方面字符串总数：1208；知识卡条目数：224；有专属条目的不同方面：**81**，覆盖率 **81/1208 ≈ 6.7%**。不能把「224 条目」写成「覆盖 1208 个方面」。
- 全局回退条目：107 个；公开词典总词数：6786。
- 构建函数参数 `max_words_per_polarity=8` 被记录在结果 config 中，但评测脚本调用 `kb.lookup(aspect)` 时没有传入该参数，实际每个极性最多取默认 6 个词。**所以文档只能写「最多 6 词/极性」**；若要写 8 词，需修改调用并重跑全部非标签实验。
- 测试抽样中方面词命中专属条目的比例（seed 42/7/123）为 0.57 / 0.62 / 0.57；使用全局回退 0.43 / 0.38 / 0.43；空知识 0。它是稀疏词级先验，不是完整句义知识。

### 4.3 三 seed 结果

seed 42 / 7 / 123 各 100 条（与第二轮相同的抽样范围；同样有重叠）；模型 `qwen2.5:7b`，temperature=0：

| 变体 | Accuracy 均值 | Macro-F1 均值 | 参考条数均值（有参考的变体） |
|---|---|---|---|
| No-RAG | 0.8400 | 0.5469 | 0 |
| Unlabeled examples | 0.8333 | 0.5369 | 2.6533 |
| Opinion knowledge | 0.8433 | 0.5530 | 0 |
| Opinion knowledge + unlabeled | 0.8233 | 0.5123 | 2.6533 |

- 观点词知识卡相对 No-RAG 只高 +0.33 Accuracy 点 / +0.61 Macro-F1 点（约 1 条样本），**不构成统计显著提升**；无标签参考评论与组合变体更差。
- 当前稳妥结论：非标签观点词知识卡没有重演带标签参考样例的负作用，但与 No-RAG 基本持平；RAG 的增益仍需更强知识表示、更多 seed/模型和全量验证。
- 原始结果：`absa_nonlabel_pilot100.json`（seed42）、`absa_nonlabel_seed7.json`、`absa_nonlabel_seed123.json`。

## 5. 判别式基线

同一 3693/1134 划分，TF-IDF 特征为评论文本 + 方面词重复两次的词级 1–2 gram（`min_df=2, sublinear_tf=True, max_features=30000`），部分加入 char_wb 3–5 gram 或 `class_weight=balanced`，`random_state=42`。

| 模型 | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + LR | 0.7213 | 0.4149 |
| TF-IDF + LR（balanced） | 0.7028 | 0.5194 |
| TF-IDF word+char + LR | 0.7257 | 0.4248 |
| TF-IDF word+char + LR（balanced） | 0.7028 | 0.4782 |
| TF-IDF + LinearSVC（balanced） | 0.7205 | 0.4988 |
| LLM No-RAG（qwen2.5:7b） | **0.8501** | **0.5614** |

BERT-base-uncased 句对分类（`[CLS] review [SEP] aspect [SEP]`），全量训练集 3 epoch、batch 16、lr 2e-5、max_length 128、seed 42；类别加权版只改 CrossEntropyLoss 权重。它是**单 seed、固定超参的微调基线，不是上界**，且没有方面词掩码或辅助损失。

| 模型 | Accuracy | Macro-F1 |
|---|---|---|
| BERT-base（标准） | 0.7998 | 0.5231 |
| BERT-base（balanced） | 0.7716 | **0.5817** |

- TF-IDF 最佳 Accuracy 0.7257 低于 LLM No-RAG 0.8501；BERT 标准版 Accuracy 也低于 LLM No-RAG。
- BERT balanced 的 Macro-F1 0.5817 高于 LLM No-RAG 0.5614，差 0.0203；但 Accuracy 低 0.0785。只是同测试集的点估计，没有置信区间，不能写成「BERT 超过 LLM」。
- 原始结果：`absa_baselines.json`、`absa_bert_standard.json`、`absa_bert_balanced.json`。
- BERT 运行需要可选的大体积依赖（`torch`、`transformers`）。若系统 Python 有 CUDA 版 torch 而 venv 没有，可在系统 Python 上把 venv 的 site-packages 加入 `PYTHONPATH`；同时设置 `USE_TF=0`、`USE_FLAX=0`（或 `TRANSFORMERS_NO_TF=1`）避免导入与 NumPy 2 不兼容的系统 TensorFlow。历史结果的 config 保留了训练时环境与路径。

## 6. 结果文件与审计汇总

新增的离线审计脚本 `evals/absa/summarize_results.py` 只读取已有结果，不改原始 JSON、不调用模型，生成 `evals/absa/results/absa_reporting_summary.json`。汇总包含：

- `v2_label_filter`：每 seed 的指标、参考条数/无参考条数、可用 seeds、seed 样本重叠与并集；
- `pilot_vs_v2`：旧 pilot 与 v2 seed42 的预测差异（1 条）；
- `nonlabel`：三个 seed 结果、三 seed 均值与词典覆盖审计；
- `full_label_filter`：全量三模式指标与任意两模式预测差异的 gold 分布；
- `bert`：BERT 两个变体的指标和配置。

审计中发现并已修正文档口径的问题：

1. 把三个 seed 的 100 条写成「300 条独立样本」不准确：并集只有 274 条，两两有 7–11 条重叠。
2. `filtered_top3_unlabeled` 只有 seed42；不能放进三 seed 平均表与三 seed 变体横比。
3. v2 的 `filtered_rag` 与旧 pilot 只有 1/100 条不同，不能宣称复现或提升。
4. 任意模式预测不同的 53 条不是全量类别分布；全量类别分布是 728/196/196/14。
5. 知识卡覆盖是 81/1208 个方面（6.7%），不是 1208 个方面；实际提示每极性最多 6 词（不是 8 词）。
6. strict 变体有 31 条（均值）无任何参考样例，比较参考条数时不能忽略。
7. BERT 是单 seed 固定超参基线，不是上界；balanced Macro-F1 的优势只是点估计。

历史结果 JSON 中的 `config` 保留了旧本机绝对路径（`train_xml` / `test_xml`）；本次没有改写原始结果文件。公开分享时只引用汇总 JSON 或手工脱敏。

## 7. 复现入口

```powershell
# 1) 首次下载公开数据（原始 XML 已在 .gitignore，不入库）
.\.venv\Scripts\python.exe evals\absa\download_data.py
# 可选：仅当网络需要代理时显式指定自己的端口
# .\.venv\Scripts\python.exe evals\absa\download_data.py --proxy http://127.0.0.1:7890

# 2) 第一轮全量（需要可用的 LLM；模型/URL 按 --help 配置）
.\.venv\Scripts\python.exe evals\absa\run_absa_eval.py --limit 0

# 3) 第二轮（seed 42 / 7 / 123 的 100 条抽样）
.\.venv\Scripts\python.exe evals\absa\run_absa_v2.py --limit 100 --seed 42 --output evals\absa\results\absa_eval_v2.json
.\.venv\Scripts\python.exe evals\absa\run_absa_v2.py --limit 100 --seed 7 --output evals\absa\results\absa_eval_v2_seed7.json
.\.venv\Scripts\python.exe evals\absa\run_absa_v2.py --limit 100 --seed 123 --output evals\absa\results\absa_eval_v2_seed123.json

# 4) 第三轮（非标签知识；默认输出名会覆盖 pilot，请显式指定 --output）
.\.venv\Scripts\python.exe evals\absa\run_nonlabel_eval.py --limit 100 --seed 42 --output evals\absa\results\absa_nonlabel_pilot100.json
.\.venv\Scripts\python.exe evals\absa\run_nonlabel_eval.py --limit 100 --seed 7 --output evals\absa\results\absa_nonlabel_seed7.json
.\.venv\Scripts\python.exe evals\absa\run_nonlabel_eval.py --limit 100 --seed 123 --output evals\absa\results\absa_nonlabel_seed123.json

# 5) 判别式基线与 BERT 微调
.\.venv\Scripts\python.exe evals\absa\run_baselines.py
.\.venv\Scripts\python.exe evals\absa\run_bert_baseline.py --class-weights none --output evals\absa\results\absa_bert_standard.json
.\.venv\Scripts\python.exe evals\absa\run_bert_baseline.py --class-weights balanced --output evals\absa\results\absa_bert_balanced.json

# 6) 不重跑模型，只做口径审计
.\.venv\Scripts\python.exe evals\absa\summarize_results.py
```

**不要为了「让结果更好看」而重跑后替换历史结果，或修改原始结果 JSON。** 若以后更改了提示、过滤、采样或判分逻辑，请使用新文件名保存并在此文档注明新口径；当前历史结果仅对应上述设置。
