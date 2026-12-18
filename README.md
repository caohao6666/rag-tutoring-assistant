# 困惑感知的自适应 RAG 答疑系统

基于 **Milvus / 本地向量库 + DashScope 或 Ollama + Flask** 的学习资料知识库答疑系统。在标准 RAG 之上增加了**学习困惑感知**：识别学生每一轮的「困惑 / 挫败 / 好奇 / 中性」状态，自动改写追问、调整检索宽度，并按状态切换教学策略（换种说法重讲、分步拆解、情绪安抚、原理拓展）。项目的重点是让 RAG 的控制流程感知“学生是否理解”，而不仅仅是返回相似片段。

## 主要工作

1. **学习状态识别**：基于中文线索的规则打分（困惑 / 挫折 / 好奇 / 中性），可选调用大模型对模糊样本复核；连续困惑时自动升级教学策略。
2. **多轮检索改写与主题锚定**：短追问或含指代词的输入会拼回上一轮主题；连续困惑时锚定原始问题，避免检索查询被“还是没懂”这类元话语带偏。
3. **自适应检索与策略生成**：困惑 / 挫败状态下扩大召回宽度，并按状态选择 `clarify` / `step_by_step` / `encourage` / `deepen` / `normal` 教学指令。
4. **可插拔的 RAG 基础设施**：直接使用 `pymilvus` + `openai` SDK，不依赖 LangChain；本地 JSON 与 Milvus 后端可切换，支持同名文档覆盖更新、引用溯源和拒答。
5. **可复现的工程实现**：69 个单元测试与离线评测脚本（无需外部服务）；提供 Flask REST API、命令行脚本和原生前端页面。
6. **RAG-ABSA 探索实验**：在 SemEval-2014 Restaurant 上搭建 No-RAG / Full-RAG / Filtered-RAG 对照流程，并进一步检验去标签、提示约束、严格方面过滤，以及非标签知识（方面-观点词知识卡）对方面级情感分类的影响。
7. **判别式基线对照**：在同一数据划分上补充 TF-IDF + 逻辑回归 / 线性 SVM 与 BERT 微调基线，与 LLM 的 No-RAG / RAG 结果做受控比较。

## 功能

- 文档入库：支持 PDF / TXT / MD / DOCX / CSV / XLSX，按 `chunk_size=500 / overlap=50` 递归切分
- 向量化与存储：本地 Ollama `bge-m3`（1024 维）/ DashScope `text-embedding-v1`（1536 维），后端支持本地 JSON 或 Milvus HNSW
- RAG 问答：相似度检索 → 阈值过滤 → 拼接参考资料 → 生成带 `[编号]` 引用的回答
- **学习困惑感知**：规则线索 + 大模型复核识别学习状态；连续困惑自动升级策略；困惑/挫败时多召回片段
- **多轮会话**：会话持久化到 `data/sessions/`；追问自动补全检索查询（如「还是没懂」结合上一轮问题）
- 参考来源与置信度：返回命中的来源文件、页码、片段序号、分数与摘要
- 文档更新：同名文件默认覆盖更新（按 `source` 删除旧片段后重新入库）
- 三种使用方式：命令行脚本、Flask REST API、自带前端页面

## 目录结构

```
rag-kb-assistant/
├── app/
│   ├── __init__.py            # create_app 工厂，注册蓝图与静态页面
│   ├── config.py              # 从 .env / 环境变量读取配置
│   ├── domain.py              # Document / AnswerResult 数据结构
│   ├── ingestion.py           # 多格式文档解析与递归切分
│   ├── vector_index.py        # 向量索引抽象与 Milvus 实现
│   ├── local_index.py         # 本地 JSON 向量索引（无需 Docker）
│   ├── rag.py                 # 阈值过滤、上下文拼接、LLM 生成回答
│   ├── learning_state.py      # 学习困惑/情绪识别与教学策略（rule / llm / hybrid）
│   ├── sessions.py            # 多轮会话持久化（data/sessions/*.json）
│   ├── tutoring.py            # 困惑感知答疑编排：识别 → 改写 → 检索 → 策略生成
│   ├── llm_client.py          # OpenAI 兼容客户端（本机模型绕过系统代理）
│   └── api/
│       ├── dependencies.py    # 应用工厂依赖与统一错误处理
│       ├── knowledge.py       # /api/knowledge/* 文档、检索与问答
│       └── chat.py            # /api/chat/* 多轮困惑感知对话
├── scripts/
│   ├── ingest.py              # 命令行入库
│   └── ask.py                 # 命令行问答
├── frontend/                  # 原生 HTML / CSS / JS 对话页面
├── evals/                     # 离线评测与消融实验
│   ├── data/                  # 小型原创语料、检索题、状态标注、追问数据
│   ├── results/               # 评测结果 JSON（随仓库提交）
│   ├── embedders.py           # 离线哈希向量 / 真实 API embedding
│   ├── metrics.py             # Recall@k、MRR、Macro-F1、混淆矩阵
│   ├── run_retrieval_eval.py  # 检索评测与阈值扫描
│   ├── run_state_eval.py      # 学习状态识别评测
│   ├── run_ablation_eval.py   # 追问改写与多轮策略消融
│   ├── run_assistant_comparison.py # 本系统 vs 通用模型（无资料）小实验
│   └── absa/                  # RAG-ABSA：SemEval 数据、BM25 检索、知识过滤、对照评测
│       ├── data/              # 数据说明、下载脚本与公开观点词典（原始 XML 不入库）
│       ├── results/           # ABSA 全量 / 小样本 / 多轮对照 / 非标签实验 / 基线结果
│       ├── data.py / retrieval.py / prompting.py / nonlabel.py
│       ├── run_absa_eval.py   # 第一轮：No-RAG / Full-RAG / Filtered-RAG
│       ├── run_absa_v2.py     # 第二轮：去标签 / 提示约束 / 严格方面过滤
│       ├── run_nonlabel_eval.py # 第三轮：无标签样例 / 观点词知识卡对照
│       ├── run_baselines.py   # 判别式基线：TF-IDF + LR / LinearSVC
│       └── run_bert_baseline.py # 判别式上界：BERT 句对微调
├── tests/                     # pytest 单元测试（不需要 Milvus 和 API Key）
├── docker-compose.yml         # Milvus standalone（etcd + minio + milvus）
├── requirements.txt
└── .env.example
```

## 快速开始

项目支持两种向量库后端，用 `.env` 里的 `VECTOR_BACKEND` 切换：

| 方式 | 后端 | 需要 Docker | 适合 |
|---|---|---|---|
| A. 本地版（默认） | `local`，JSON 文件存储 | 不需要 | 先跑通全流程、本地演示 |
| B. Milvus 版 | `milvus`，真实向量数据库 | 需要 | 演示向量库、贴近企业方案 |

### 公共步骤：安装依赖并配置

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1   Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

Copy-Item .env.example .env      # macOS/Linux 用 cp
# 编辑 .env，填入 DASHSCOPE_API_KEY；VECTOR_BACKEND 默认 local

pytest -q                        # 应显示 69 passed，不消耗模型额度
```

### 方式 A：本地版（无需 Docker）

```bash
python server.py
```

浏览器打开 http://localhost:5000 ，在左侧上传文档后即可提问。
向量数据保存在 `data/local_store/<集合名>.json`，删除该文件或调用 `DELETE /api/knowledge/collections/<集合名>` 即可清空。

### 方式 B：Milvus 版

```bash
docker compose up -d             # 首次会拉镜像，等 rag-milvus 变为 healthy
# 把 .env 里的 VECTOR_BACKEND 改为 milvus 后：
python server.py
```

### 命令行使用（两种后端通用）

```bash
python scripts/ingest.py data/uploads/示例.pdf
python scripts/ask.py "这份文档讲了什么？"
```

## 学习困惑感知答疑

每轮对话依次执行：**状态识别 → 追问查询改写 → 自适应检索 → 教学策略生成 → 记录会话**。

| 识别状态 | 触发条件（规则模式示例） | 教学策略 | 对回答的要求 |
|---|---|---|---|
| 困惑 `confused` | 命中「没懂 / 看不懂 / 不明白 / 什么意思」等线索 | 首次：`clarify` 换种说法重讲 + 举例 | 先安抚、通俗重讲、给例子、总结要点 |
| 困惑（连续 ≥2 轮或困惑度 ≥0.75） | 最近对话中连续处于困惑/挫败 | `step_by_step` 分步拆解 + 类比 + 检查理解 | 拆成 2~4 小步，最后提一个小问题检查理解 |
| 挫败 `frustrated` | 命中「好难 / 崩溃 / 学不会 / 焦虑」等 | `encourage` 情绪安抚 + 降低难度重讲 | 先鼓励并正常化情绪，再给最简例子 |
| 好奇 `curious` | 命中「深入 / 推导 / 原理 / 区别」等 | `deepen` 原理展开 + 延伸 | 补充原理与适用条件，区分资料与延伸 |
| 中性 `neutral` | 无上述线索 | `normal` 常规解答 | 直接准确回答 |

其他机制：
- **询问改写**：当前消息 ≤14 字或含「这个 / 还是 / 没懂」等指代词时，把上一轮学生问题与当前消息拼接后检索；展示在回答的「检索改写」处。
- **检索宽度自适应**：困惑 / 挫败状态下 `k = TOP_K + CONFUSION_K_BOOST`（默认 7），最多 20。
- **判定模式** `LEARNER_STATE_MODE`：`rule` 纯关键词规则（快、可解释）；`llm` 全部交大模型输出 JSON；`hybrid`（默认）规则为主，困惑+挫败分落在 0.15~0.60 的模糊区间才调大模型复核，调用失败自动回落规则。
- **会话记录**：`data/sessions/<id>.json` 保存每轮的用户消息、识别状态、策略、检索查询、来源与置信度，可直接作为评测数据来源。

## 模型与 API 要求

不绑定具体厂商，只要提供 **OpenAI 兼容接口** 即可。需要两类模型：

| 用途 | 要求 | 默认值 |
|---|---|---|
| Embedding（入库 + 检索向量化） | 必须支持 `/embeddings`；输出维度要与 `EMBEDDING_DIM` 一致 | DashScope `text-embedding-v1`（1536 维） |
| Chat（生成回答） | 支持 `/chat/completions` 与 system/user 消息 | DashScope `qwen-plus` |

- **同一家服务商**：只填 `DASHSCOPE_API_KEY`（或把 `DASHSCOPE_BASE_URL` 换成其他兼容网关地址）+ 对应的模型名。
- **不同服务商**（例如聊天用 DeepSeek、向量用硅基流动）：额外填 `LLM_API_KEY / LLM_BASE_URL` 与 `EMBEDDING_API_KEY / EMBEDDING_BASE_URL`，留空项自动沿用 `DASHSCOPE_*`。
- **换 Embedding 模型必须同步改 `EMBEDDING_DIM`，并清空旧向量后重新上传全部文档**（不同模型向量不在同一空间，不能混用）。
- 常见模型维度参考：`text-embedding-v1/v2` 1536、`text-embedding-v3/v4` 默认 1024、OpenAI `text-embedding-3-small` 1536、`text-embedding-3-large` 3072、`bge-m3` 1024。以服务商文档为准。
- 注意：DeepSeek 目前只提供对话模型、没有 embedding 接口，需要搭配另一家向量服务；本地 Ollama 可用 `LLM_BASE_URL=http://localhost:11434/v1`、Key 随便填。
- PDF 文本提取依赖 `pypdf>=7.4`：旧版 5.x 遇到字体编码异常（ToUnicode CMap 损坏）的 PDF 会整页提取失败；扫描版 PDF 无文字层，需先 OCR。

## REST API

成功时直接返回业务结果字段；失败时返回 `{"error": {"code", "message"}}`（如 `collection_not_found`、`invalid_argument`、`file_too_large`）。

| 端点 | 方法 | 请求体 / 参数 | 说明 |
|---|---|---|---|
| `/api/knowledge/documents` | POST | multipart：`file`、`collection_name?`、`replace?` | 上传文件并入库 |
| `/api/knowledge/documents/import` | POST | JSON：`file_path`、`collection_name?`、`replace?` | 按服务器本地路径入库 |
| `/api/knowledge/query` | POST | JSON：`question`、`collection_name?`、`k?` | RAG 问答 |
| `/api/knowledge/search` | POST | JSON：`query`、`collection_name?`、`k?` | 纯相似度检索 |
| `/api/knowledge/collections/<name>` | GET | 路径参数：集合名 | 集合行数、文档列表、模型信息 |
| `/api/knowledge/collections/<name>` | DELETE | 路径参数：集合名 | 清空集合数据 |
| `/api/chat/messages` | POST | JSON：`message`、`session_id?`、`collection_name?`、`k?` | 困惑感知多轮问答，返回回答 + `learner_state` + `retrieval_query` + `used_k` |
| `/api/chat/sessions/<session_id>` | GET | 路径参数：`session_id` | 查看会话历史（含每轮状态与策略） |
| `/api/chat/sessions/<session_id>` | DELETE | 路径参数：`session_id` | 清空并结束该会话 |
| `/api/health` | GET | — | 健康检查 |

示例：

```bash
curl -X POST http://localhost:5000/api/knowledge/query \
  -H "Content-Type: application/json" \
  -d '{"question": "什么是 RAG？", "collection_name": "knowledge_base", "k": 5}'
```

## 设计取舍

| 设计问题 | 本实现 | 原因 |
|---|---|---|
| 相似度过滤方向 | 默认 `COSINE`，按 `score >= threshold` 过滤；使用 `L2` 时自动反转为 `<=` | 避免距离/相似度方向混用 |
| 依赖 | 只依赖 `pymilvus` + `openai` SDK，自行实现切分与检索编排 | 链路透明、减少版本冲突 |
| 重复上传 | 按 `source` 删除旧片段后重新入库 | 避免同名文档重复召回 |
| 引用与拒答 | 回答带 `[编号]`，返回 sources、score、confidence；无命中时不调用 LLM；生成后剔除超出实际来源范围的引用编号和尾部重复来源列表 | 让来源可追溯、拒答可检查，避免模型编造引用 |
| 向量存储 | 默认本地 JSON，可切换 Milvus HNSW | 无 Docker 也能跑通，同时支持真实向量库 |
| 多轮交互 | 会话持久化，状态、策略、检索改写写入 turn | 便于复现分析与后续评测 |
| 测试与评测 | 69 个单测，用 fake/临时目录替换外部服务；评测提供离线哈希向量基线 | 改动能离线回归验证，结果可复现 |
| 本机模型服务 | 回环地址（localhost/127.0.0.1）统一绕过系统代理 | 开启 Clash 等系统代理时访问本机 Ollama 不会返回 502 |

## 评测结果

所有评测均可在离线环境复现，数据、脚本与结果分别在 `evals/data/`、`evals/*.py`、`evals/results/`。

### 总览

| 评测项 | 数据规模 | 指标 | 结果 |
|---|---|---|---|
| 检索（哈希向量，dim=1024，chunk=200/50） | 12 篇原创文档、28 道检索题 | Recall@1 / R@3 / R@5 / MRR@10 | **0.8929 / 0.9643 / 1.0000 / 0.9315** |
| 检索（chunk=350/50 或 500/50） | 同上 | Recall@1 / R@3 / R@5 / MRR@10 | 0.8214 / 0.9286 / 0.9643 / 0.8899 |
| 学习状态识别（`rule` 模式） | 120 条标注，四类各 30 条 | Accuracy / Macro-F1 | 0.5000 / 0.4766 |
| 追问改写对检索的影响 | 8 条多轮追问 | Top-5 命中率 | **0.2500 → 1.0000** |
| 多轮策略编排 | 4 个场景共 12 轮 | 策略 / 检索宽度 / 主题锚定 | 12/12 / 12/12 / 8/8 |
| RAG-ABSA（SemEval-2014 Restaurant，全量测试） | 3693 训练样例 / 1134 测试样例 | Accuracy / Macro-F1 | No-RAG 0.8501 / 0.5614；Full-RAG 0.8430 / 0.5539；Filtered-RAG 0.8395 / 0.5489 |
| RAG-ABSA 第二轮（3 个 seed 各 100 条） | 300 条抽样测试样例 | Accuracy / Macro-F1 | No-RAG 0.8400 / 0.5469；Filtered-RAG 0.8133 / 0.5192；去标签 0.8433 / 0.5500；严格方面去标签 0.8467 / 0.5575 |
| RAG-ABSA 第三轮：非标签知识（3 个 seed 各 100 条） | 300 条抽样测试样例 | Accuracy / Macro-F1 | No-RAG 0.8400 / 0.5469；无标签样例 0.8333 / 0.5369；观点词知识卡 0.8433 / 0.5530；知识卡+无标签样例 0.8233 / 0.5123 |
| ABSA 判别式基线（TF-IDF + LR/SVM，全量测试） | 3693 训练样例 / 1134 测试样例 | Accuracy / Macro-F1 | 最佳 Accuracy 0.7257 / 0.4248（word+char LR）；最佳 Macro-F1 0.7028 / 0.5194（balanced LR） |
| ABSA 判别式上界（BERT 微调，全量测试） | 3693 训练样例 / 1134 测试样例 | Accuracy / Macro-F1 | 标准 0.7998 / 0.5231；类别加权 0.7716 / 0.5817 |
| 本系统 vs 通用模型（同一本地模型，无资料） | 28 道课程内题 + 10 道课程外题 | 事实命中 / 正确来源引用 / 资料不足说明 | 课程内 0.9286 vs 0.2500；正确来源引用 26/28；课程外说明资料不足 10/10 |

### 本系统 vs 通用模型小实验

为了回答“通用网页 AI 已经能答疑，为什么还需要本系统”，用同一本地模型 `qwen2.5:7b` 做受控对照：本系统按 RAG 流程检索 12 篇原创知识文档并生成带引用回答；通用基线不提供任何检索资料，直接回答同一问题（作为网页 AI 的近似，而不是 ChatGPT / DeepSeek 实测）。课程内 28 题来自检索评测集，按“来源文档 + 事实关键词组”判分；课程外 10 题为知识文档未覆盖的技术问题。

| 指标 | 本系统 RAG | 通用模型（无资料） |
|---|---|---|
| 课程内事实命中（28 题） | **26/28（0.9286）** | 7/28（0.2500） |
| 回答带正确来源引用 | **26/28（0.9286）** | 0/28（不提供来源） |
| Top-5 命中正确来源文档 | **27/28（0.9643）** | — |
| 课程外问题明确说明“资料不足”（10 题） | **10/10** | 0/10 |
| 其中严格拒答（不调用模型、无来源） | 1/10 | 0/10 |
| 平均单题耗时（课程内 / 课程外） | 1.41s / 2.95s | 1.94s / 3.37s |

结果解读与边界：
- 课程内差距主要来自项目/课程文档中的专属信息（路径、字段、参数、策略），无资料模型只能依赖通用常识，且无法给出可追溯引用。
- 课程外 10 题中，本系统 10/10 都明确说明参考资料中未找到直接依据；但按当前提示词，9/10 在声明后补充了通用知识，只有 1/10 因检索无命中而严格拒答（无来源、不调用模型）。因此不能宣称“课程外问题全部硬拒答”，只能说“资料不足时全部显式声明”。通用模型 0/10 声明资料限制。
- 判分使用关键词组自动匹配（允许同义表达），不是 LLM judge 或人工评分；基线为同模型无检索，不是真实网页版 AI 产品。该实验适合作为邮件中的初步对比证据，下一步可扩大题量、引入人工评分与真实网页 AI 抽样对照。
- 原始回答与逐题结果保存在 `evals/results/assistant_comparison.json`，数据在 `evals/data/assistant_comparison.json`，脚本为 `evals/run_assistant_comparison.py`。

### 检索评测

固定 12 篇原创知识文档、28 道带「来源文件 + 关键词」标注的题目，最大检索 10 条；相关判定为命中同一来源且片段包含关键词。

| chunk_size / overlap | 片段数 | Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---|---|---|---|---|
| 200 / 50 | 18 | 0.8929 | 0.9643 | 1.0000 | 0.9315 |
| 350 / 50 | 12 | 0.8214 | 0.9286 | 0.9643 | 0.8899 |
| 500 / 50 | 12 | 0.8214 | 0.9286 | 0.9643 | 0.8899 |

阈值扫描（chunk=350/50）：

| score_threshold | Hit@5 | 覆盖率 |
|---|---|---|
| 0.00 | 0.9643 | 1.0000 |
| 0.10 | 0.9643 | 1.0000 |
| 0.20 | 0.7857 | 0.8214 |
| 0.30 | 0.2857 | 0.2857 |
| 0.35 | 0.1429 | 0.1429 |

> 注意：该表使用离线哈希向量的打分分布，阈值与具体 embedding 模型强相关，0.35 这一默认阈值是为真实语义向量准备的，不能直接套用到哈希向量结果上。

### 学习状态识别评测

规则分析器在 120 条人工构造话术上的混淆矩阵（行=真实，列=预测，顺序为 confused / frustrated / curious / neutral）：

| 真实 \ 预测 | confused | frustrated | curious | neutral | 召回率 |
|---|---|---|---|---|---|
| confused | 8 | 0 | 0 | 22 | 0.2667 |
| frustrated | 0 | 18 | 0 | 12 | 0.6000 |
| curious | 0 | 0 | 4 | 26 | 0.1333 |
| neutral | 0 | 0 | 0 | 30 | 1.0000 |

Macro-F1 = 0.4766，准确率 = 0.5000。规则方法对「没听懂 / 好难 / 崩溃」这类显式线索有较高精确率，但对隐含表达（「脑子转不过来」「能再讲一遍吗」「想了解一下原理」）覆盖不足，大量样本落入 neutral。这正说明需要 `hybrid` 复核或训练分类器来补齐。

### 追问改写与多轮策略消融

| 场景 | 对话 | 期望策略 | 实际策略 | 实际 k |
|---|---|---|---|---|
| A 连续困惑与主题锚定 | 正常提问 → 还是没懂 → 我还是没听懂 | normal / clarify / step_by_step | 全匹配 | 5 / 7 / 7 |
| B 挫败后继续困惑 | 正常提问 → 崩溃学不会 → 没看懂 | normal / encourage / step_by_step | 全匹配 | 5 / 7 / 7 |
| C 好奇连续追问 | 正常提问 → 详细讲讲原理 → 再讲讲原理和推导 | normal / deepen / deepen | 全匹配 | 5 / 5 / 5 |
| D 好奇后转为困惑 | 正常提问 → 详细讲讲原理 → 没懂 | normal / deepen / clarify | 全匹配 | 5 / 5 / 7 |

追问改写消融中，原始追问直接检索的 Hit@5 仅为 0.2500（8 条中 2 条命中），拼接上一轮主题后提升至 1.0000；多轮场景的主题锚定全部通过。

### RAG-ABSA 对照实验

在 SemEval-2014 Task 4 Restaurant 上验证「检索参考样例 + 知识过滤」用于方面级情感分类（ABSA）的可行性：训练集 3693 条、测试集 1134 条；测试阶段用 BM25 从训练集检索 Top-5 相似样例作为 RAG 知识，`filtered_rag` 额外做相对分数截断（0.6）与方面词一致性过滤。

全量测试集结果（模型 `qwen2.5:7b`，本地 Ollama，temperature=0）：

| 模式 | Accuracy | Macro-F1 | positive F1 | negative F1 | neutral F1 | conflict F1 |
|---|---|---|---|---|---|---|
| No-RAG | **0.8501** | **0.5614** | 0.9368 | 0.8209 | 0.4881 | 0.0000 |
| Full-RAG | 0.8430 | 0.5539 | 0.9339 | 0.8182 | 0.4636 | 0.0000 |
| Filtered-RAG | 0.8395 | 0.5489 | 0.9314 | 0.8174 | 0.4467 | 0.0000 |

检索侧过滤把参考样例的方面匹配率从 0.6071 提升到 0.8073，平均保留 3.73 / 5 条（保留率 74.6%），且没有出现过滤后为空的样本；但分类效果没有同步提升，Full-RAG / Filtered-RAG 的 Accuracy 和 Macro-F1 均略低于 No-RAG。1134 条测试中 53 条在三种模式下预测不同，且主要集中在 positive 类（728 条）和 neutral 类（196 条）；conflict 类仅 14 条，模型全部未预测出。当前结果说明「BM25 检索相似标注样例」并不天然带来提升，可能原因包括参考样例标签与目标上下文不一致、模型倾向模仿参考样例标签、neutral/conflict 边界困难等；后续需要更细的知识过滤（标签一致性、样例去噪）或判别式模型基线来验证。结果文件：`evals/absa/results/absa_eval_full.json`；另有 100 条抽样的探索结果 `absa_eval_pilot100.json`。

#### 第二轮：参考样例标签噪音与过滤策略

为定位「过滤后仍未提升」的原因，我们进一步做了离线诊断：在过滤后的参考样例中，多数样例的方面词虽然与目标一致，但其情感标签并不等于目标样例标签（对参考标签做多数投票，整体正确率约 63%，negative 只有约 34%、neutral 约 24%）。也就是说，带标签的相似样例会把「标签先验」带入提示，模型可能模仿了错误的参考标签。

为此在 `run_absa_v2.py` 中加入四类对照（模型同为 `qwen2.5:7b`，temperature=0）：`filtered_guard`（保留标签但加强「忽略参考标签」的系统提示）、`filtered_unlabeled`（过滤后隐藏参考标签）、`filtered_top3_unlabeled`（只保留前 3 条且隐藏标签）、`strict_aspect_unlabeled`（只保留方面词精确一致的样例且隐藏标签）。由于单次 100 条抽样波动较大，第二轮使用 seed=42 / 7 / 123 三个独立随机抽样的 100 条子集，共 300 次预测取平均：

| 模式 | Accuracy | Macro-F1 | 说明 |
|---|---|---|---|
| No-RAG | 0.8400 | 0.5469 | 不使用参考样例 |
| Filtered-RAG（带标签） | 0.8133 | 0.5192 | 比 No-RAG 低约 2.7 个点 |
| Filtered + guard（带标签+强提示） | 0.8300 | 0.5224 | 部分恢复，仍略低 |
| Filtered + unlabeled（去标签） | 0.8433 | 0.5500 | 与 No-RAG 基本持平 |
| Strict-aspect + unlabeled（严格方面+去标签） | **0.8467** | **0.5575** | 与 No-RAG 持平略高，差异约 1–2 条样本，不显著 |

结论：① 带标签的过滤参考样例稳定地略微拉低效果；② 隐藏标签或加强提示可以消除这部分负作用，但并没有稳定超过 No-RAG；③ 在 7B 模型 + 情感标签参考样例这一设置下，检索主要提供的是「相似样例的标签先验」，而不是模型自身缺少的新知识，因此知识过滤只能「止损」，难以带来正收益。若要让 RAG 在该任务上真正增益，下一步应引入非标签知识（如方面级观点词/情感词典、解释性证据）或改用判别式基线做受控对比。结果文件：`absa_eval_v2.json`、`absa_eval_v2_seed7.json`、`absa_eval_v2_seed123.json`。

#### 第三轮：非标签知识

第二轮表明带标签的参考样例会把「标签先验」带入提示，因此第三轮完全不再提供任何标签，比较四组输入：

| 变体 | 提供给模型的知识 |
|---|---|
| No-RAG | 仅评论文本 + 方面词 |
| Unlabeled examples | 过滤后的 Top-3 参考评论（隐藏标签） |
| Opinion knowledge | 方面-观点词知识卡（无标签、无参考样例） |
| Opinion knowledge + unlabeled | 知识卡 + 无标签参考评论 |

知识卡的构建完全忽略训练样本标签：仅从训练集评论文本中，统计方面词前后 ±6 token 窗口内出现的候选词，用 Bing Liu 公开观点词典（positive/negative）判定极性，再按方面和极性保留支持度最高的 8 个词；某方面没有匹配条目时回退到全局高频观点词。当前词典共 224 个条目、覆盖 1208 个方面（平均每个方面仅 0.19 个条目，覆盖较稀疏）；测试样例的方面词命中率约 57%–62%，全局回退约 38%–43%，没有空知识样本。提示只给出「该方面常伴随哪些褒贬词」，要求模型独立判断，不将知识卡视为标签。

使用 seed=42 / 7 / 123 三个独立随机抽样的 100 条子集，共 300 条测试样例（模型 `qwen2.5:7b`，temperature=0）：

| 变体 | Accuracy | Macro-F1 | seed 42 | seed 7 | seed 123 |
|---|---|---|---|---|---|
| No-RAG | 0.8400 | 0.5469 | 0.8000 / 0.5170 | 0.8700 / 0.5731 | 0.8500 / 0.5507 |
| Unlabeled examples | 0.8333 | 0.5369 | 0.7900 / 0.5015 | 0.8700 / 0.5695 | 0.8400 / 0.5397 |
| Opinion knowledge | **0.8433** | **0.5530** | 0.8200 / 0.5485 | 0.8700 / 0.5750 | 0.8400 / 0.5355 |
| Opinion knowledge + unlabeled | 0.8233 | 0.5123 | 0.7900 / 0.5015 | 0.8700 / 0.5732 | 0.8100 / 0.4623 |

（seed 列格式为 Accuracy / Macro-F1。）

解读：① 仅 seed 42 上观点词知识卡带来较明显提升（Accuracy +2.0 个点、Macro-F1 +3.2 个点）；seed 7 基本持平，seed 123 略降；3 个 seed 平均仅 +0.33 个 Accuracy 点 / +0.61 个 Macro-F1 点，约相当于 1 条样本的差异，**不构成统计显著的提升**；② 纯知识卡没有重演带标签参考样例的负作用，但也没有稳定超越 No-RAG；③ 无标签参考评论以及「知识卡 + 无标签评论」整体更差，说明无标签样例仍可能引入噪声；④ 观点词知识卡只提供词级先验，覆盖稀疏（命中率约 57%–62%），尚不足以替代上下文推理。当前更稳妥的结论是：在 `qwen2.5:7b` 上，非标签观点词知识卡是一种低噪声的知识注入方式，但与 No-RAG 基本持平，RAG 增益仍需更强的知识表示、更多 seed/模型和全量测试验证。结果文件：`evals/absa/results/absa_nonlabel_pilot100.json`、`absa_nonlabel_seed7.json`、`absa_nonlabel_seed123.json`。

#### 判别式基线对比

为判断 LLM 的优势是否来自任务本身较简单，补充 TF-IDF + 逻辑回归 / 线性 SVM 基线，训练/测试划分与 LLM 实验完全一致（3693 / 1134）。特征为「评论文本 + 方面词重复两次」的词级 TF-IDF（1–2 gram，`min_df=2`，`sublinear_tf=True`，`max_features=30000`），部分变体加入 char_wb 3–5 gram 或 `class_weight="balanced"`；所有分类器固定 `random_state=42`。

| 模型 | Accuracy | Macro-F1 | positive F1 | negative F1 | neutral F1 | conflict F1 |
|---|---|---|---|---|---|---|
| TF-IDF + LR | 0.7213 | 0.4149 | 0.8343 | 0.5419 | 0.2835 | 0.0000 |
| TF-IDF + LR（balanced） | 0.7028 | **0.5194** | 0.8292 | 0.5612 | 0.3842 | **0.3030** |
| TF-IDF word+char + LR | **0.7257** | 0.4248 | 0.8418 | 0.5851 | 0.2721 | 0.0000 |
| TF-IDF word+char + LR（balanced） | 0.7028 | 0.4782 | 0.8337 | 0.5791 | 0.3333 | 0.1667 |
| TF-IDF + LinearSVC（balanced） | 0.7205 | 0.4988 | 0.8449 | 0.5608 | 0.3671 | 0.2222 |
| LLM No-RAG（`qwen2.5:7b`） | **0.8501** | **0.5614** | **0.9368** | **0.8209** | **0.4881** | 0.0000 |

- 最佳判别式 Accuracy 为 0.7257，低于 LLM No-RAG 的 0.8501（约 12.4 个百分点）；最佳判别式 Macro-F1 为 0.5194，也低于 LLM 的 0.5614（约 4.2 个百分点）。
- balanced 权重能显著提升少数类（尤其 conflict）F1，但以牺牲 Accuracy 为代价；LLM 在 positive / negative / neutral 三类上均更高，但在 conflict 上仍为 0。
- 这说明 LLM 的 No-RAG 优势并非任务过于简单，RAG 目前还没有在这套设置下超过同模型 No-RAG 与经典判别式基线。结果文件：`evals/absa/results/absa_baselines.json`。

#### BERT 微调基线

使用 `bert-base-uncased` 做句对分类：输入为 `[CLS] review text [SEP] aspect [SEP]`，在全量训练集上训练 3 个 epoch（batch size 16、lr 2e-5、max_length 128、seed 42），在相同 1134 条测试集上评估；`balanced` 版本仅在 CrossEntropyLoss 上加入类别权重。模型没有使用方面词掩码或辅助句子对，属于标准 BERT 句子对分类基线。

| 模型 | Accuracy | Macro-F1 | positive F1 | negative F1 | neutral F1 | conflict F1 |
|---|---|---|---|---|---|---|
| BERT-base（标准） | **0.7998** | 0.5231 | 0.8930 | 0.7548 | 0.4444 | 0.0000 |
| BERT-base（balanced） | 0.7716 | **0.5817** | 0.8762 | 0.7413 | 0.5175 | 0.1918 |

- BERT 标准版 Accuracy 为 0.7998，低于 LLM No-RAG（0.8501）但高于 TF-IDF 最佳值（0.7257）；Macro-F1 为 0.5231，与 LLM No-RAG（0.5614）仍有差距。
- 类别加权版把 Macro-F1 提升到 0.5817，超过 LLM No-RAG 的 0.5614 和 TF-IDF balanced 的 0.5194，但 Accuracy 降至 0.7716；代价是 conflict 召回升到 0.5（仅 14 条样本），但 positive / neutral 的精确率下降。
- 结果说明「更大的预训练模型 + 微调」并不自动优于 zero-shot LLM：本设置下标准 BERT 与 LLM 仍有差距，类别加权可以换取更高的宏平均 F1。由于 BERT 输入是完整句子对，没有显式进行方面词定位或方面掩码，且只训练了单一 seed，这仍属于基线对照，不是严格的模型能力定论。结果文件：`absa_bert_standard.json`、`absa_bert_balanced.json`。
- 运行需要可选的大体积依赖：`pip install torch transformers`（需要 GPU 时安装对应 CUDA 版本）。若当前 Python 环境中没有安装 `torch` 而系统 Python 已有可用 `torch`，可在本机用系统 Python + 将虚拟环境 site-packages 加入 `PYTHONPATH` 运行；同时建议设置 `USE_TF=0 TRANSFORMERS_NO_TF=1`，避免 transformers 可选导入到与 NumPy 2 不兼容的系统 TensorFlow。

### 复现命令

```bash
python evals/run_state_eval.py
python evals/run_retrieval_eval.py                  # 离线哈希向量
python evals/run_retrieval_eval.py --embedder api   # 使用 .env 中的真实 embedding
python evals/run_ablation_eval.py

# 小实验：需先启动 server.py 与 Ollama，自动导入 12 篇知识文档并对比通用模型
python evals/run_assistant_comparison.py

# ABSA：首次需下载 SemEval-2014 Restaurant 原始数据（不入仓库）
python evals/absa/download_data.py --proxy http://127.0.0.1:7897
python evals/absa/run_absa_eval.py --limit 100 --seed 42   # 第一轮小样本快速验证
python evals/absa/run_absa_eval.py --limit 0               # 第一轮全量测试，需可用 LLM
python evals/absa/run_absa_v2.py --limit 100 --seed 42     # 第二轮：去标签 / guard / 严格方面对照
python evals/absa/run_nonlabel_eval.py --limit 100 --seed 42 \
  --output evals/absa/results/absa_nonlabel_pilot100.json  # 第三轮：非标签知识对照
python evals/absa/run_nonlabel_eval.py --limit 100 --seed 7 \
  --output evals/absa/results/absa_nonlabel_seed7.json
python evals/absa/run_nonlabel_eval.py --limit 100 --seed 123 \
  --output evals/absa/results/absa_nonlabel_seed123.json
python evals/absa/run_baselines.py                         # TF-IDF + LR / SVM 判别式基线
python evals/absa/run_bert_baseline.py --class-weights none \
  --output evals/absa/results/absa_bert_standard.json      # BERT 微调（标准）
python evals/absa/run_bert_baseline.py --class-weights balanced \
  --output evals/absa/results/absa_bert_balanced.json      # BERT 微调（类别加权）
```

### 局限与待补充

- 语料和标注集（28 题 / 120 条 / 8 条追问）均为小型自建数据，且状态标签由单人构造，结论只用于验证评测流程与规则基线，不代表真实线上分布。
- 检索评测默认使用离线哈希向量，仅反映词面匹配能力；真实语义效果需用 `--embedder api` 重跑，并补充与 Milvus / DashScope 的对照。
- 策略场景使用固定返回的 stub 检索器，验证的是控制流、检索宽度与查询改写是否正确，尚未评估生成回答质量。
- 尚未评测：`llm` / `hybrid` 状态识别对比、BM25 + RRF / rerank 对照。回答质量目前只有 28 + 10 题的关键词组自动判分小实验（本系统 vs 同模型无检索基线），尚未使用 LLM judge 或人工评分，也未与真实网页版 AI（如 ChatGPT / DeepSeek）做抽样对照；课程外问题中 9/10 是“说明资料不足后补充通用知识”，严格拒答仅 1/10。
- ABSA 全量测试集类别分布不均衡（positive 728 / negative 196 / neutral 196 / conflict 14），且三轮 LLM 实验都只使用单一 `qwen2.5:7b` 模型；RAG 未带来提升的结论目前仅适用于该设置。第二、三轮均为 3 × 100 条抽样的探索性结果，且各模式间差异多在 1–2 条样本量级，尚需更多模型与全量测试验证。
- 第三轮的非标签观点词知识卡只使用了 Bing Liu 公开词典和 ±6 token 窗口共现统计，字典对餐饮领域表达覆盖有限（如部分口语化褒贬词未被收录），且近邻窗口可能混入其他方面词的观点；测试样例方面词命中率约 57%–62%，因此目前只能说明该知识形式没有引入标签先验噪音，不能证明非标签知识本身无效。
- BERT 基线只训练了单一 seed 的 `bert-base-uncased`（3 epoch），未做超参搜索、方面词掩码或跨模型验证；与 LLM 的结果来自同一数据划分与同一测试集，但训练/推理环境不同（本地 Ollama vs GPU 微调）。
- 当前 LLM 与 RAG-ABSA 实验主要使用单一 `qwen2.5:7b` 模型；BERT 标准版未超过 LLM，类别加权版以 Accuracy 换 Macro-F1，后续仍需更多模型与更强基线的公平对比。

## 后续工作

- 向量检索 + BM25 关键词检索，用 RRF 融合结果
- 接入 rerank 模型，对 Top-K 结果二次排序
- 在已完成的 RAG-ABSA 对照、非标签观点词知识卡、TF-IDF 基线与 BERT 微调基线基础上，扩展非标签知识（观点短语、证据句、跨领域词典）并补充全量测试与多种子验证
- 扫描版 PDF 接入 OCR、目录增量同步

## 参考与致谢

本项目的 RAG 基础架构参考了公开课程文档《RAG 知识库助手实战》中的设计说明。该文档只提供架构讲解，未包含可直接使用的源代码；本项目代码为重新实现，并在此基础上加入了学习状态识别、多轮检索改写、自适应检索和教学策略等模块。感谢原文档作者对 RAG 流程的清晰介绍。

非标签知识实验使用 Bing Liu 公开的 Opinion Lexicon（positive/negative words），原始说明见 <https://www.cs.uic.edu/~liub/FBS/sentiment-analysis.html>；词典文件镜像自 <https://github.com/jeffreybreen/twitter-sentiment-analysis-tutorial-201107>。SemEval-2014 Task 4 Restaurant 数据来自公开评测数据集，仅用于学术实验，原始 XML 不纳入版本库。
