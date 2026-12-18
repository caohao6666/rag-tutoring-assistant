# ABSA 数据说明

实验使用 SemEval-2014 Task 4 的 Restaurant 域数据：

- `restaurants_train.xml`：训练集（带 aspect 极性标注），作为被检索的知识库。
- `restaurants_test_gold.xml`：测试集 gold 标注，仅用于评测，不进入检索库。

数据仅用于学术研究，遵循 SemEval 原始数据的使用条款，因此原始 XML 不提交到本仓库。
首次使用可在仓库根目录执行：

```bash
python evals/absa/download_data.py
# 如需代理：
python evals/absa/download_data.py --proxy http://127.0.0.1:7897
```

下载后文件位于 `evals/absa/data/raw/`，该目录已加入 `.gitignore`。

第三轮非标签知识实验额外使用 `opinion_lexicon/` 下的 Bing Liu 公开英文观点词典（positive/negative 词表），说明见 `opinion_lexicon/README.md`。该词典可以随仓库分发，训练/测试标签不会从中泄露。
