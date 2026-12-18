# Opinion Lexicon

本目录存放 **Bing Liu Opinion Lexicon** 的 positive / negative 英文观点词列表，用于第三轮「非标签知识」RAG-ABSA 实验：

- `positive-words.txt`：约 2000 个正面观点词
- `negative-words.txt`：约 4800 个负面观点词

来源：

- 原始说明：<https://www.cs.uic.edu/~liub/FBS/sentiment-analysis.html>
- 本次文件镜像：<https://github.com/jeffreybreen/twitter-sentiment-analysis-tutorial-201107/tree/master/data/opinion-lexicon-English>

使用方式见 `evals/absa/nonlabel.py` 中的 `load_opinion_lexicon()`。该词典仅作为词级极性先验，不包含方面信息；方面-观点词知识卡由训练集文本统计构建（不使用训练标签）。词典仅用于学术研究，版权归原作者所有。
