# 困惑感知的自适应 RAG 答疑系统

一个基于 **Flask + 可插拔向量索引（本地 JSON / Milvus）+ OpenAI 兼容模型接口** 的学习资料答疑工程。系统在普通 RAG 的「检索 → 带引用回答」之上，增加了学习状态识别、多轮追问改写、自适应检索宽度和教学策略切换，并附带一套可以离线运行的评测与 RAG-ABSA 探索实验。

## 定位与结论边界

- 这是一个**本科进组学习用的工程实践 + 小型探索性研究项目**，不是论文复现成品，也不宣称提出了新方法。
- **工程部分已可本地运行**：本地 JSON 索引、文档入库/覆盖更新、带引用回答与拒答、Flask API、原生前端和命令行脚本均已实现；默认测试不依赖外部模型服务。
- **RAG-ABSA 是带预注册对照的探索实验，目前是负结果 / 不显著结果**：在 SemEval-2014 Restaurant、`qwen2.5:7b`、temperature=0 下，带标签示例的 RAG 没有超过同模型 No-RAG；非标签观点词知识卡略高但只相当于约 1 条样本的差异，**不能写成「已显著提升」**。
- 评测数据多为小型自建数据；LLM-ABSA 主要使用单一模型；多 seed 抽样不独立且没有统计显著性检验。详细口径见下文「评测结果」与 [`docs/absa_experiment.md`](docs/absa_experiment.md)。
- 历史结果保留原始 JSON，不覆盖、不伪造；本轮只新增离线审计脚本、离线复判结果和修订后的文档。

## 主要功能

- 文档入库：PDF / TXT / MD / DOCX / CSV / XLSX；默认递归切分 `chunk_size=500 / overlap=50`。
- 向量索引：`local`（JSON，默认）或 `milvus`（HNSW）；COSINE / IP / L2 三种度量，过滤方向随度量切换。
- RAG 问答：相似度检索 → 阈值过滤 → 拼接参考资料 → 生成带 `[编号]` 引用的回答；没有命中片段时不调用 LLM，直接返回拒答。
- **学习困惑感知**：先用规则给出 `confused / frustrated / curious / neutral` 初值；`llm` 模式在初值上尝试让 LLM 复核，`hybrid` 只对模糊样本复核，异常/非法输出自动回落到规则结果（因此 `llm` 不是「完全由大模型判定」）。连续困惑升级策略并扩大检索宽度。
- **多轮会话**：追问会以最近一条非困惑、非好奇（无状态）的上一个问题作为主题锚点；全是困惑问题时回退到最早的锚点，当前消息已包含锚点时不重复拼接。会话写入 `data/sessions/`，回答生成只带入最近若干轮预算内的对话。
- **文档覆盖更新**：网页/API 上传默认 `replace=true`，按 `source` 替换旧片段；命令行 `scripts/ingest.py` 默认**不覆盖**，需显式加 `--replace`。写入使用临时文件 + 原子替换，失败不会丢掉旧版本数据。
- 三种使用方式：Flask REST API、原生前端、`scripts/` 命令行。

## 目录结构

```text
rag-kb-assistant/
├── app/
│   ├── __init__.py            # create_app：CORS、API 令牌校验、蓝图与前端
│   ├── config.py              # .env / 环境变量配置与安全校验
│   ├── domain.py              # Document / AnswerResult
│   ├── ingestion.py           # 文档解析、解压/页数/行数/字符数保护、递归切分
│   ├── vector_index.py        # Milvus 索引实现
│   ├── local_index.py         # 本地 JSON 索引及 create_index 工厂
│   ├── rag.py                 # 阈值过滤、上下文拼接、回答与引用清理
│   ├── learning_state.py      # 规则 / LLM / hybrid 学习状态识别
│   ├── sessions.py            # 会话持久化（单文件锁 + 线程锁 + 原子写入）
│   ├── tutoring.py            # 状态识别 → 改写 → 检索 → 策略生成
│   ├── llm_client.py          # OpenAI 兼容客户端（超时、重试、本机地址绕过代理）
│   └── api/                   # dependencies / knowledge / chat 路由
├── scripts/                   # ask.py（问答）、ingest.py（入库）
├── frontend/                  # 原生 HTML / CSS / JS
├── evals/                     # 离线评测、助手对照小实验、ABSA 实验
│   ├── data/ evals/results/   # 数据与结果 JSON
│   └── absa/                  # 数据、提示、检索、基线与结果
├── docs/absa_experiment.md    # ABSA 实验口径、完整数值、复现命令与审计说明
├── examples/sample.md         # 可直接用于命令行入库的样例文档
├── tests/                     # pytest，96 个测试，不需要 Milvus / API Key / 网络
├── docker-compose.yml         # Milvus standalone
├── requirements.txt
├── .env.example
└── server.py
```

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

Copy-Item .env.example .env
# 编辑 .env：至少填写模型服务配置；VECTOR_BACKEND 默认 local，HOST 默认 127.0.0.1
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider   # 当前为 96 passed
.\.venv\Scripts\python.exe server.py
```

浏览器打开 <http://127.0.0.1:5000>，在左侧上传文档即可提问。向量数据保存在 `data/local_store/<集合名>.json`。

- **Windows / macOS / Linux** 命令差异仅在 venv 激活与 `python` 路径；其余命令通用。
- 模型配置支持 OpenAI 兼容接口：`DASHSCOPE_API_KEY + DASHSCOPE_BASE_URL`（默认），或用 `LLM_*` 与 `EMBEDDING_*` 分开配置。换 embedding 模型时必须同步修改 `EMBEDDING_DIM` 并重新入库所有文档。
- 本地 Ollama 示例：`LLM_BASE_URL=http://127.0.0.1:11434/v1`、`LLM_MODEL=qwen2.5:7b`、`EMBEDDING_BASE_URL=http://127.0.0.1:11434/v1`、`EMBEDDING_MODEL=bge-m3`、`EMBEDDING_DIM=1024`；回环地址会自动绕过系统代理。
- Milvus：`docker compose up -d` 后把 `VECTOR_BACKEND` 改为 `milvus`。**当前真实运行与端到端验证以本地 JSON 后端为主；Milvus 路径有单测覆盖，但未纳入本轮真实 Milvus 端到端验证。**

### 命令行

```powershell
.\.venv\Scripts\python.exe scripts\ingest.py examples\sample.md --collection demo --replace
.\.venv\Scripts\python.exe scripts\ask.py "什么是 RAG？" --collection demo --k 5
```

两个脚本读取 `.env`，直接调用服务层，不经过 Flask，也不需要设置 `API_TOKEN`。把 `examples\sample.md` 换成你自己的文档路径即可；更多参数见 `--help`。

## 配置与安全默认

`.env.example` 已列出完整配置。关键项：

| 配置 | 默认 | 说明 |
|---|---|---|
| `HOST` / `PORT` | `127.0.0.1` / `5000` | 默认仅本机可访问 |
| `API_TOKEN` | 空 | 设置后 `/api/*`（`/api/health` 除外）需要 `Authorization: Bearer <token>` 或 `X-API-Token: <token>`；非回环地址未设置令牌时拒绝启动 |
| `CORS_ALLOWED_ORIGINS` | 空 | 逗号分隔精确来源白名单；空表示不下发 CORS 头；禁止 `*` |
| `IMPORT_ALLOWED_DIRS` | 空 | `/api/knowledge/documents/import` 只能读取这些目录；空时仅允许 `UPLOAD_DIR`，并做路径穿越校验 |
| `UPLOAD_DIR` | `data/uploads` | 上传文件最终保存位置 |
| `MAX_CONTENT_LENGTH_MB` | `50` | 单次请求体上限；`MAX_UPLOAD_BYTES` 可覆盖为字节限制 |
| `MAX_EXTRACTED_CHARS / ROWS / PAGES / BYTES` | 2,000,000 / 50,000 / 500 / 20,000,000 | 解析后的字符、表格行、PDF 页数与解压字节上限 |
| `LLM_TIMEOUT_SECONDS / LLM_MAX_RETRIES` | 120 / 1 | 回答生成超时与重试 |
| `EMBEDDING_TIMEOUT_SECONDS / EMBEDDING_MAX_RETRIES` | 60 / 1 | 向量化超时与重试 |
| `STATE_LLM_TIMEOUT_SECONDS / STATE_LLM_MAX_RETRIES` | 15 / 0 | 状态复核超时与重试；失败回落规则 |
| `SCORE_THRESHOLD` | 0.35 | COSINE / IP 低于阈值丢弃；L2 高于阈值丢弃。阈值与具体 embedding 模型相关 |
| `SIMILARITY_METRIC` | `COSINE` | 支持 `COSINE` / `IP` / `L2` |
| `LEARNER_STATE_MODE` | `hybrid` | `rule` / `llm` / `hybrid`；离线评测可单独指定 rule |
| `DIALOGUE_HISTORY_TURNS / DIALOGUE_HISTORY_MAX_CHARS` | 3 / 2400 | 生成提示中历史对话预算；与状态识别历史窗口独立 |

说明：本地 JSON 索引使用进程内文件锁和原子替换，适合单进程本地使用；**不要用多 worker 共享同一本地索引目录**。生产部署请使用 Milvus 或为每进程分配独立本地目录。

### REST API

失败统一返回 `{"error": {"code", "message"}}`。设置 `API_TOKEN` 后，除 `/api/health` 外的 `/api/*` 请求都要带令牌。

| 端点 | 方法 | 参数 | 说明 |
|---|---|---|---|
| `/api/knowledge/documents` | POST | multipart：`file`、`collection_name?`、`replace?`（默认 true） | 上传并入库；失败不留下残缺文件或旧数据 |
| `/api/knowledge/documents/import` | POST | JSON：`file_path`、`collection_name?`、`replace?` | 导入服务器允许目录内的文件 |
| `/api/knowledge/query` | POST | JSON：`question`、`collection_name?`、`k?` | 单轮 RAG 问答 |
| `/api/knowledge/search` | POST | JSON：`query`、`collection_name?`、`k?` | 不调用 LLM，但会经 `SCORE_THRESHOLD` 分数过滤，返回条数可能少于 `k` 甚至为空 |
| `/api/knowledge/collections/<name>` | GET / DELETE | 路径参数 | 集合信息 / 清空集合 |
| `/api/chat/messages` | POST | JSON：`message`、`session_id?`、`collection_name?`、`k?` | 多轮困惑感知问答 |
| `/api/chat/sessions/<session_id>` | GET / DELETE | 路径参数 | 会话历史 / 重置会话 |
| `/api/health` | GET | — | 健康检查 |

示例：

```bash
curl -X POST http://127.0.0.1:5000/api/knowledge/query \
  -H "Authorization: Bearer $API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "什么是 RAG？", "collection_name": "knowledge_base", "k": 5}'
```

## 评测结果（当前可引用的版本）

哈希检索、规则状态识别、消融等子集可离线复算，不需要模型服务；助手对照与 ABSA 的运行需要可用的 LLM（ABSA 首次还需联网下载数据）。**下列结果均标注了数据规模与限制，不能外推为通用结论。**

### 1. 离线工程评测

| 评测 | 数据 | 指标 | 结果 |
|---|---|---|---|
| 检索（离线哈希向量 dim=1024，chunk 200/50） | 12 篇自建文档、28 题、31 个 gold 片段 | Hit@1 / Hit@3 / Hit@5；Recall@1 / @3 / @5；MRR@10 | 0.8929 / 0.9643 / 1.0000；0.8393 / 0.9464 / 0.9821；0.9315 |
| 检索（chunk 350/50 或 500/50） | 同上 | 同上 | Hit 0.8214 / 0.9286 / 0.9643；Recall 相同；MRR 0.8899 |
| 学习状态识别（`rule` 模式） | 120 条单人构造话术，四类各 30 | Accuracy / Macro-F1 | 0.5000 / 0.4766 |
| 追问改写（8 条多轮追问） | 离线哈希检索 | Top-5 命中率 | 0.2500 → 1.0000 |
| 多轮策略编排（4 场景 12 轮） | stub 检索器 | 策略 / 宽度 / 主题锚定 | 12/12、12/12、8/8 |

- **Hit@k 与 Recall@k 已分开**：Hit@k 表示「前 k 条里是否至少有一条相关片段」，Recall@k 的分母是该题全部 gold 片段数。旧 `recall@*` 字段实际是 Hit，已在 `evals/results/retrieval_eval_v2.json` 中纠正；旧 `retrieval_eval.json` 仅作历史保留。
- **这是小池子里的探索性切块对比**：12 篇原创文档切分后只有 12–18 个片段，top-k=10 已接近对整个语料排序，trivial（平凡）程度高。200/50 这一行是该 28 题上试 200/350/500 后的最佳探索值（测试集内选优，不代表泛化）；应用默认是 `chunk 500/50 + top_k 5 + score_threshold 0.35`，其 Hit@1 为 0.8214。350/50 在默认阈值 0.35 下 hash 向量的 Hit@5 覆盖率仅 0.1429，说明默认阈值是为真实语义向量准备的，不能直接套 hash 分数。
- 检索使用离线哈希向量，只反映词面匹配，与生产 bge-m3 语义检索不是同一系统；**尚未跑真实生产 embedding 的检索成绩**，`--embedder api` 只是脚本能力。
- 状态识别的 rule 基线在 120 条自建数据上只有 0.50 准确率，说明规则对隐含表达覆盖不足；**尚无 `llm` / `hybrid` 的实测结果**，不能把 `evals/run_state_eval.py --mode all` 的接口支持当作已评测。规则打分需要组合线索才会越过阈值：单个「什么意思」或「原理」在规则模式下可能是 neutral，不能暗示单个中/弱线索必然触发状态。
- 多轮策略场景使用固定返回的 stub，只验证控制流，不代表生成回答质量。

### 2. 本系统 RAG vs 同模型无资料（小实验）

12 篇自建知识文档、`qwen2.5:7b`；28 道课程内题 + 10 道知识库未覆盖的课程外题。无资料基线是同一本地模型直接回答，不是 ChatGPT / DeepSeek 网页版的实测。

| 指标 | 本系统 RAG | 同模型无资料 |
|---|---|---|
| 课程内事实命中 | 26/28（0.9286） | 7/28（0.2500） |
| 引用了标注来源文件的题目（任一引用命中文件名） | 26/28 | — |
| 事实正确 **且** 引用正确来源 | **25/28（0.8929）** | — |
| Top-5 检索命中正确来源文档 | 27/28 | — |
| 课程外问题明确声明「资料不足」 | 10/10 | 0/10（历史提示词结果） |
| 课程外严格拒答（无来源、不调用模型） | 1/10 | — |
| 课程外声明后补充通用知识 | 9/10 | — |

- 判分已修复为英文词边界匹配，并把「正确来源引用」拆成「任一引用命中文件名」与「事实正确且引用命中」。**命中 gold 文件名不等于引用内容真的支持答案**。`evals/results/assistant_comparison_rechecked.json` 是对历史回答的**离线复判**（同一批回答，未重新调用模型）；旧 `assistant_comparison.json` 保留为历史原始输出。关键词仍无法可靠处理否定、语义等价和命题完整性，所以不把它继续称为「事实正确率」，只能叫关键词组命中率。
- 旧的无资料基线在旧提示词下 0/10 声明资料不足；代码中的基线提示词已改为允许/要求说明资料不足，但**这些回答没有重跑**，表格中该数字只能当作历史结果。
- 课程外 9/10 是先声明资料不足再补通用知识，且这 9 条仍附 `[1]` 引用（来自不相关文档，如 `agent_tools.md` / `prompt_citation.md`）；只有 1/10 无来源、未调用模型。不能宣称「课程外全部硬拒答」，也不能把带引用当作引用可靠/忠实。
- 自动判分使用关键词组，不是 LLM judge / 人工评分；样本只有 38 题，结论只适用于这套自建数据。

### 3. RAG-ABSA 探索实验

详细设置、完整表格、复现命令与审计说明见 [`docs/absa_experiment.md`](docs/absa_experiment.md)。这里先给结论：**在 `qwen2.5:7b` 上 RAG 未稳定超过 No-RAG**。

全量测试集 1134 条（训练 3693 条；类别分布 positive 728 / negative 196 / neutral 196 / conflict 14）：

| 模式 | Accuracy | Macro-F1 |
|---|---|---|
| No-RAG | **0.8501** | **0.5614** |
| Full-RAG（BM25 Top-5） | 0.8430 | 0.5539 |
| Filtered-RAG（方面词一致性 + 相对分数过滤） | 0.8395 | 0.5489 |

第二轮 3 个 seed 各抽 100 条（有重叠，并集 274 条，不是 300 条独立样本）：

| 变体 | Accuracy 均值 | Macro-F1 均值 |
|---|---|---|
| No-RAG | 0.8400 | 0.5469 |
| Filtered-RAG（带标签） | 0.8133 | 0.5192 |
| Filtered + guard（带标签 + 防模仿提示） | 0.8300 | 0.5224 |
| Filtered + unlabeled（隐藏标签） | 0.8433 | 0.5500 |
| Strict-aspect + unlabeled | 0.8467 | 0.5575 |
| Filtered Top-3 + unlabeled | 0.7900（仅 seed 42） | 0.5015（仅 seed 42） |

- v2 的 seed42 100 条 `filtered_rag` 为 0.7700 / 0.5033，与旧 pilot 的 0.7800 / 0.5139 只有 **1/100 条预测不同**；提示/采样版本变化没有被「复现」，不能挑更好的数当提升。
- 第三轮非标签知识（3 个 seed 各 100 条）：No-RAG 0.8400 / 0.5469；无标签样例 0.8333 / 0.5369；方面-观点词知识卡 0.8433 / 0.5530；知识卡 + 无标签样例 0.8233 / 0.5123。观点词知识卡相对 No-RAG 仅高约 1 条样本，**不显著**。
- 知识卡词典共 224 个条目，只覆盖 1208 个训练方面中的 81 个（约 6.7%），有 107 个全局回退条目；构建参数写最多 8 词/极性，但实际 `lookup()` 默认每极性最多 6 词。公开观点词典词数 6786。测试样例中约 57%–62% 命中方面条目、38%–43% 使用全局回退、没有空知识。
- 全量 1134 条中三种模式**任意两者预测不同**的题目共 53 条，gold 分布为 neutral 33 / positive 12 / negative 7 / conflict 1（不是整个测试集的类别分布）。模型在 conflict 类 F1=0；No-RAG 的 Accuracy 与 Macro-F1 都高于 RAG。
- 判别式基线：TF-IDF best Accuracy 0.7257 / Macro-F1 0.4248；best Macro-F1 0.7028 / 0.5194。BERT-base 标准版 0.7998 / 0.5231；类别加权 0.7716 / 0.5817。BERT 是单 seed、固定超参的微调基线，**不是上界**；balanced Macro-F1 比同模型 LLM No-RAG（0.5614）高 0.0203 只是点估计差异，没有置信区间。

### 复现命令

```powershell
# 全部单元/评测单元测试
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider

# 离线工程评测
.\.venv\Scripts\python.exe evals\run_retrieval_eval.py            # 写 retrieval_eval_v2.json
.\.venv\Scripts\python.exe evals\run_state_eval.py --mode rule --output evals\results\state_eval_rule.json
.\.venv\Scripts\python.exe evals\run_state_eval.py --mode all     # 需要可用 LLM 才能得到非 fallback 结果
.\.venv\Scripts\python.exe evals\run_ablation_eval.py

# 助手对照：离线复判无需服务器；重新跑回答需启动 Ollama 与 server.py
.\.venv\Scripts\python.exe evals\recompute_assistant_comparison.py
.\.venv\Scripts\python.exe evals\run_assistant_comparison.py

# ABSA 审计（只读已有 JSON，不调用模型）
.\.venv\Scripts\python.exe evals\absa\summarize_results.py
```

ABSA 重跑需要原始 SemEval 数据和可用的 LLM，命令、环境注意点与旧结果文件清单见 [`docs/absa_experiment.md`](docs/absa_experiment.md)。

## 局限与后续工作

- 评测数据规模小且多为单人构造；未做 LLM judge、人工双评、置信区间或显著性检验。策略场景是控制流测试，不是回答质量评测。
- RAG-ABSA 只测了单一 `qwen2.5:7b`，结论限定在这一设置；三条 seed 样本重叠且 Top-3 变体只有 seed42，因此不能把不同 seed 数的均值混在同一张显著性表里。
- 知识卡依赖公开词级词典和 ±6 token 共现窗口，领域覆盖稀疏；非标签知识目前没有验证出稳定收益，只能说它是一种不引入标签先验的探索方向。
- 没有做 OCR（扫描 PDF 无文字层）、BM25+RRF、rerank 或真实 Milvus 的端到端回归；这些属于后续工作，不影响当前可复现的离线测试。
- 评测后续：请负责人基于独立文档出题/复核，增加同来源多相关块与困难负例、固定 dev/test；报告 bootstrap 置信区间、BM25/TF-IDF 检索基线；助手对照改用独立冻结题集、人工盲评或人工校准的 LLM rubric，并对每个配置重复多次报告均值与区间。当前未做这些实验，不预设数字。
- 当前仓库中的历史结果 JSON 保留产生时的配置（部分含本机绝对路径），不应直接作为无路径信息的发布数据；新的审计汇总不包含本机路径。

## 参考与致谢

- RAG 基础架构参考了公开课程文档《RAG 知识库助手实战》的设计说明；本项目为独立重新实现，并在其上做工程加固、学习状态感知与评测扩展。
- 非标签观点词实验使用 Bing Liu 公开的 Opinion Lexicon（<https://www.cs.uic.edu/~liub/FBS/sentiment-analysis.html>），镜像自 <https://github.com/jeffreybreen/twitter-sentiment-analysis-tutorial-201107>。
- SemEval-2014 Task 4 Restaurant 数据来自公开评测数据集，仅用于学术实验，原始 XML 不纳入版本库。
