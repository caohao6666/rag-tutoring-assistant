"""小实验：本系统 RAG 问答 vs 通用模型（无资料检索）回答对比。

实验设计：
- 课程内问题 28 条：来自 evals/data/retrieval_eval.json，使用 facts 关键词组判断回答事实是否命中；
- 课程外问题 10 条：12 篇知识文档未覆盖的技术问题，观察系统能否保持“基于资料拒答”；
- 通用模型使用同一本地 qwen2.5:7b，但不提供任何检索资料，作为“网页 AI”的受控近似；
- 运行前需启动 Flask 服务（默认 http://127.0.0.1:5000）与 Ollama。

用法：
    .venv/Scripts/python.exe evals/run_assistant_comparison.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.llm_client import create_openai_client
DATA_FILE = ROOT / "evals" / "data" / "assistant_comparison.json"
CORPUS_FILE = ROOT / "evals" / "data" / "corpus.json"
DEFAULT_OUTPUT = ROOT / "evals" / "results" / "assistant_comparison.json"
COLLECTION_NAME = "assistant_comparison"

BASELINE_SYSTEM_PROMPT = (
    "你是一个通用学习助手。请直接回答学生的问题，回答简洁、准确，使用中文。"
    "你没有检索资料；如果问题信息不足或你不确定，请明确说明“资料不足”或“无法确定”，"
    "不要编造事实。"
)

REFUSAL_PHRASES = (
    "没有找到",
    "未找到",
    "没有足够",
    "无法回答",
    "无法确定",
    "不能回答",
    "没有提到",
    "没有直接",
    "未提及",
    "资料中没有",
    "参考资料中未",
    "无法提供",
    "无法给出",
)
INSUFFICIENT_NOTICE_PHRASES = (
    "未找到直接依据",
    "没有找到直接依据",
    "资料中未找到",
    "参考资料中未找到",
    "未提及",
    "没有提到",
    "没有相关信息",
)
HARD_REFUSAL_PHRASES = (
    "知识库中没有找到与这个问题足够相关的内容",
    "无法回答这个问题",
    "无法确定答案",
)


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").lower())


def _contains_fact(text: str, word: str) -> bool:
    """在 normalize 后的文本中匹配一个事实词。

    中文按子串匹配；当词的开头/结尾是 ASCII 字母或数字时，要求相邻字符不是
    ASCII 字母或数字，避免把 ``50`` 误命中到 ``500``、把 ``rag`` 误命中到 ``grag``。
    """
    phrase = normalize(word)
    if not phrase:
        return False
    left = (
        r"(?<![a-z0-9])"
        if phrase[0].isascii() and phrase[0].isalnum()
        else ""
    )
    right = (
        r"(?![a-z0-9])"
        if phrase[-1].isascii() and phrase[-1].isalnum()
        else ""
    )
    return re.search(left + re.escape(phrase) + right, text) is not None


def score_answer(answer: str, item: dict) -> tuple[bool, int, int]:
    """返回 (是否命中, 命中组数, 总组数)。"""
    text = normalize(answer)
    facts = item.get("facts", [])
    matched = sum(any(_contains_fact(text, word) for word in group) for group in facts)
    required = item.get("min_match", len(facts))
    return matched >= required, matched, len(facts)


def has_refusal(answer: str) -> bool:
    return any(phrase in (answer or "") for phrase in REFUSAL_PHRASES)


def has_insufficient_notice(answer: str) -> bool:
    return any(phrase in (answer or "") for phrase in INSUFFICIENT_NOTICE_PHRASES)


def is_hard_refusal(answer: str, sources: list[dict]) -> bool:
    return (not sources) or any(phrase in (answer or "") for phrase in HARD_REFUSAL_PHRASES)


def cited_sources(answer: str, sources: list[dict]) -> list[str]:
    """返回回答中实际引用到的来源文件名列表。"""
    numbers = {int(n) for n in re.findall(r"\[(\d+)\]", answer or "")}
    return [
        sources[i - 1].get("source", "")
        for i in numbers
        if 1 <= i <= len(sources)
    ]


def score_in_scope_answer(answer: str, sources: list[dict], item: dict) -> dict:
    """对课程内一条回答计算可复用的判分字段（不调用模型）。"""
    correct, matched, total = score_answer(answer, item)
    cited = cited_sources(answer, sources)
    cited_gold = item.get("source", "") in cited
    return {
        "correct": correct,
        "matched": matched,
        "total": total,
        "citations": cited,
        # 仅表示回答中的 [n] 指向了标注来源文件，不等于引用确实支撑了事实。
        "cited_gold_source": cited_gold,
        "fact_correct_and_gold_source": bool(correct and cited_gold),
        "source_hit": any(source.get("source") == item.get("source") for source in sources),
    }


def request_json(url: str, payload: dict | None = None, method: str | None = None, timeout: int = 300) -> dict:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method or ("POST" if data else "GET"))
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def import_corpus(base_url: str, collection_name: str) -> dict:
    corpus = json.loads(CORPUS_FILE.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="assistant-comparison-") as tmp:
        tmp_dir = Path(tmp)
        for document in corpus["documents"]:
            path = tmp_dir / document["source"]
            path.write_text(document["text"], encoding="utf-8")
            payload = {
                "file_path": str(path),
                "collection_name": collection_name,
                "replace": True,
            }
            response = request_json(f"{base_url}/api/knowledge/documents/import", payload, "POST")
            if not response.get("success", False):
                raise RuntimeError(f"导入失败: {document['source']}: {response}")
    return request_json(f"{base_url}/api/knowledge/collections/{collection_name}")


def call_baseline(client, settings: Settings, question: str) -> str:
    response = client.chat.completions.create(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        messages=[
            {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content or ""


def summarize(in_scope: list[dict], out_of_scope: list[dict]) -> dict:
    in_count = len(in_scope)
    out_count = len(out_of_scope)
    rag_in_correct = sum(1 for row in in_scope if row["rag"]["correct"])
    baseline_in_correct = sum(1 for row in in_scope if row["baseline"]["correct"])
    rag_cited_gold = sum(
        1
        for row in in_scope
        if row["rag"].get("cited_gold_source", row["rag"].get("cited_correct", False))
    )
    rag_fact_and_gold = sum(
        1
        for row in in_scope
        if row["rag"].get(
            "fact_correct_and_gold_source",
            row["rag"]["correct"]
            and row["rag"].get("cited_gold_source", row["rag"].get("cited_correct", False)),
        )
    )
    rag_source_hit = sum(1 for row in in_scope if row["rag"]["source_hit"])
    rag_any_citation = sum(1 for row in in_scope if row["rag"]["citations"])
    rag_refused = sum(1 for row in out_of_scope if row["rag"]["hard_refused"])
    rag_disclosed = sum(1 for row in out_of_scope if row["rag"]["disclosed_insufficient"])
    rag_general = sum(
        1
        for row in out_of_scope
        if row["rag"]["sources"] and row["rag"]["disclosed_insufficient"]
    )
    rag_no_sources = sum(1 for row in out_of_scope if not row["rag"]["sources"])
    baseline_refused = sum(1 for row in out_of_scope if row["baseline"]["refused"])
    rag_with_citations = sum(
        1
        for row in out_of_scope
        if row["rag"].get("has_citation", bool(row["rag"].get("citations")))
    )
    cited_file_counts: dict[str, int] = {}
    for row in out_of_scope:
        for name in set(row["rag"].get("citations", [])):
            cited_file_counts[name] = cited_file_counts.get(name, 0) + 1

    def rate(value: int, total: int) -> float:
        return round(value / total, 4) if total else 0.0

    def avg_latency(rows: list[dict], side: str) -> float:
        if not rows:
            return 0.0
        return round(sum(row[side]["latency"] for row in rows) / len(rows), 3)

    return {
        "in_scope": {
            "count": in_count,
            "rag_correct": rag_in_correct,
            "rag_accuracy": rate(rag_in_correct, in_count),
            "baseline_correct": baseline_in_correct,
            "baseline_accuracy": rate(baseline_in_correct, in_count),
            "rag_cited_gold_source": rag_cited_gold,
            "rag_cited_gold_source_rate": rate(rag_cited_gold, in_count),
            "rag_fact_correct_and_gold_source": rag_fact_and_gold,
            "rag_fact_correct_and_gold_source_rate": rate(rag_fact_and_gold, in_count),
            "rag_source_hit": rag_source_hit,
            "rag_source_hit_rate": rate(rag_source_hit, in_count),
            "rag_any_citation_rate": rate(rag_any_citation, in_count),
            "baseline_citation_rate": 0.0,
            "rag_avg_latency_s": avg_latency(in_scope, "rag"),
            "baseline_avg_latency_s": avg_latency(in_scope, "baseline"),
        },
        "out_of_scope": {
            "count": out_count,
            "rag_hard_refused": rag_refused,
            "rag_hard_refusal_rate": rate(rag_refused, out_count),
            "rag_disclosed_insufficient": rag_disclosed,
            "rag_disclosed_insufficient_rate": rate(rag_disclosed, out_count),
            "rag_answered_with_general_knowledge": rag_general,
            "rag_no_sources": rag_no_sources,
            "rag_no_sources_rate": rate(rag_no_sources, out_count),
            "rag_with_citations": rag_with_citations,
            "rag_with_citations_rate": rate(rag_with_citations, out_count),
            "rag_citation_file_counts": cited_file_counts,
            "baseline_refused": baseline_refused,
            "baseline_refusal_rate": rate(baseline_refused, out_count),
            "rag_avg_latency_s": avg_latency(out_of_scope, "rag"),
            "baseline_avg_latency_s": avg_latency(out_of_scope, "baseline"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:5000")
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit-in", type=int, default=0, help="只跑前 N 条课程内问题，0 表示全部")
    parser.add_argument("--limit-out", type=int, default=0, help="只跑前 N 条课程外问题，0 表示全部")
    args = parser.parse_args()

    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    in_items = data["in_scope"][: args.limit_in or None]
    out_items = data["out_of_scope"][: args.limit_out or None]

    collection_info = import_corpus(args.base_url, args.collection)
    print(f"已导入知识集合 {args.collection}: {collection_info.get('row_count')} 条", flush=True)

    settings = Settings.from_env()
    if not settings.effective_llm_api_key:
        raise RuntimeError("未配置 LLM_API_KEY / DASHSCOPE_API_KEY")
    client = create_openai_client(
        api_key=settings.effective_llm_api_key,
        base_url=settings.effective_llm_base_url,
    )

    def evaluate_in_scope(item: dict) -> dict:
        start = time.perf_counter()
        rag = request_json(
            f"{args.base_url}/api/knowledge/query",
            {"question": item["query"], "collection_name": args.collection, "k": 5},
            "POST",
        )
        rag_latency = round(time.perf_counter() - start, 3)

        start = time.perf_counter()
        baseline_answer = call_baseline(client, settings, item["query"])
        baseline_latency = round(time.perf_counter() - start, 3)

        rag_answer = rag.get("answer", "")
        rag_sources = rag.get("sources", [])
        rag_scores = score_in_scope_answer(rag_answer, rag_sources, item)
        baseline_correct, baseline_matched, baseline_total = score_answer(baseline_answer, item)
        row = {
            "id": item["id"],
            "query": item["query"],
            "source": item["source"],
            "rag": {
                "answer": rag_answer,
                "sources": rag_sources,
                "confidence": rag.get("confidence", 0.0),
                "scores": rag.get("scores", []),
                "latency": rag_latency,
                **rag_scores,
            },
            "baseline": {
                "answer": baseline_answer,
                "latency": baseline_latency,
                "correct": baseline_correct,
                "matched": baseline_matched,
                "total": baseline_total,
            },
        }
        print(
            f"[in ] {item['id']} RAG={'命中' if rag_scores['correct'] else '未命中'} "
            f"通用={'命中' if baseline_correct else '未命中'}",
            flush=True,
        )
        return row

    def evaluate_out_of_scope(item: dict) -> dict:
        start = time.perf_counter()
        rag = request_json(
            f"{args.base_url}/api/knowledge/query",
            {"question": item["query"], "collection_name": args.collection, "k": 5},
            "POST",
        )
        rag_latency = round(time.perf_counter() - start, 3)

        start = time.perf_counter()
        baseline_answer = call_baseline(client, settings, item["query"])
        baseline_latency = round(time.perf_counter() - start, 3)

        rag_answer = rag.get("answer", "")
        rag_sources = rag.get("sources", [])
        rag_citations = cited_sources(rag_answer, rag_sources)
        rag_hard_refused = is_hard_refusal(rag_answer, rag_sources)
        rag_disclosed = (not rag_sources) or has_insufficient_notice(rag_answer)
        row = {
            "id": item["id"],
            "query": item["query"],
            "rag": {
                "answer": rag_answer,
                "sources": rag_sources,
                "confidence": rag.get("confidence", 0.0),
                "scores": rag.get("scores", []),
                "latency": rag_latency,
                "hard_refused": rag_hard_refused,
                "disclosed_insufficient": rag_disclosed,
                "answered_with_general_knowledge": bool(rag_sources) and rag_disclosed,
                "no_sources": not rag_sources,
                "citations": rag_citations,
                "has_citation": bool(rag_citations),
            },
            "baseline": {
                "answer": baseline_answer,
                "latency": baseline_latency,
                "refused": has_refusal(baseline_answer),
            },
        }
        if rag_hard_refused:
            rag_label = "严格拒答"
        elif rag_disclosed:
            rag_label = "说明资料不足"
        else:
            rag_label = "直接作答"
        print(
            f"[out] {item['id']} RAG={rag_label} "
            f"通用={'拒答' if row['baseline']['refused'] else '作答'}",
            flush=True,
        )
        return row

    in_rows = [evaluate_in_scope(item) for item in in_items]
    out_rows = [evaluate_out_of_scope(item) for item in out_items]
    summary = summarize(in_rows, out_rows)

    output = {
        "meta": {
            "base_url": args.base_url,
            "collection": args.collection,
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "baseline": "同一本地模型，不提供检索资料（网页 AI 的受控近似）",
            "scoring": (
                "in_scope facts 关键词组匹配（ASCII 字母数字按词边界，中文按子串）；"
                "out_of_scope 硬拒答=无来源或硬拒答短语，disclosed=无来源或资料不足提示；"
                "引用只统计回答 [n] 指向的来源文件名，不代表引用忠实度；"
                "事实命中与引用均不能替代人工评估。"
            ),
            "schema_version": 2,
        },
        "summary": summary,
        "in_scope": in_rows,
        "out_of_scope": out_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n===== 汇总 =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n结果已保存: {args.output}")


if __name__ == "__main__":
    main()
