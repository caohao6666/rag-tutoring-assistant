#!/usr/bin/env python
"""对历史助手对照实验的回答重新判分（不重新调用模型）。

用途：
- 旧脚本的关键词匹配是子串匹配，``50`` 会误命中 ``500`` 这类更长数字；
- 此脚本用修正后的词边界判分与引用统计，基于旧的回答文本重新计算；
- 只重算判分，不生成新的模型回答；旧结果文件保持不变。

用法：
    .venv/Scripts/python.exe evals/recompute_assistant_comparison.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.run_assistant_comparison import (
    DATA_FILE,
    DEFAULT_OUTPUT,
    cited_sources,
    has_insufficient_notice,
    has_refusal,
    is_hard_refusal,
    score_answer,
    score_in_scope_answer,
    summarize,
)

DEFAULT_OUTPUT_RECHECKED = ROOT / "evals" / "results" / "assistant_comparison_rechecked.json"


def recompute(data: dict, old: dict) -> dict:
    in_items = {item["id"]: item for item in data["in_scope"]}
    out_items = {item["id"]: item for item in data["out_of_scope"]}

    in_rows: list[dict] = []
    rag_changed: list[str] = []
    baseline_changed: list[str] = []
    for old_row in old.get("in_scope", []):
        item = in_items[old_row["id"]]
        rag = dict(old_row.get("rag", {}))
        baseline = dict(old_row.get("baseline", {}))
        rag_scores = score_in_scope_answer(
            rag.get("answer", ""), rag.get("sources", []), item
        )
        base_correct, base_matched, base_total = score_answer(
            baseline.get("answer", ""), item
        )
        if bool(rag.get("correct")) != rag_scores["correct"]:
            rag_changed.append(old_row["id"])
        if bool(baseline.get("correct")) != base_correct:
            baseline_changed.append(old_row["id"])
        rag.pop("cited_correct", None)
        rag.update(rag_scores)
        baseline.update(
            {"correct": base_correct, "matched": base_matched, "total": base_total}
        )
        row = dict(old_row)
        row["rag"] = rag
        row["baseline"] = baseline
        in_rows.append(row)

    out_rows: list[dict] = []
    for old_row in old.get("out_of_scope", []):
        # 只为校验 id 存在；课程外题目没有 source/facts，不用于事实判分。
        if old_row["id"] not in out_items:
            raise KeyError(f"课程外题目 {old_row['id']} 不在数据集中")
        rag = dict(old_row.get("rag", {}))
        baseline = dict(old_row.get("baseline", {}))
        answer = rag.get("answer", "")
        sources = rag.get("sources", [])
        citations = cited_sources(answer, sources)
        disclosed = (not sources) or has_insufficient_notice(answer)
        rag.update(
            {
                "hard_refused": is_hard_refusal(answer, sources),
                "disclosed_insufficient": disclosed,
                "answered_with_general_knowledge": bool(sources) and disclosed,
                "no_sources": not sources,
                "citations": citations,
                "has_citation": bool(citations),
            }
        )
        baseline["refused"] = has_refusal(baseline.get("answer", ""))
        row = dict(old_row)
        row["rag"] = rag
        row["baseline"] = baseline
        out_rows.append(row)

    summary = summarize(in_rows, out_rows)
    meta = dict(old.get("meta", {}))
    meta.update(
        {
            "schema_version": 2,
            "scoring": (
                "对历史回答做离线重判分：in_scope facts 关键词组匹配（ASCII 字母数字按词边界，"
                "中文按子串）；out_of_scope 硬拒答=无来源或硬拒答短语，disclosed=无来源或资料不足提示；"
                "引用只统计回答 [n] 指向的来源文件名，不代表引用忠实度，也不代表事实正确；"
                "事实命中与引用均不能替代人工评估。"
            ),
            "recompute": {
                "answers_rerun": False,
                "note": (
                    "仅使用修正后的关键词边界规则对历史回答重新判分，没有重新调用模型；"
                    "原始结果文件保持不变。"
                ),
                "rag_correct_flag_changed_ids": rag_changed,
                "baseline_correct_flag_changed_ids": baseline_changed,
            },
        }
    )
    return {"meta": meta, "summary": summary, "in_scope": in_rows, "out_of_scope": out_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_RECHECKED)
    args = parser.parse_args()

    data = json.loads(args.data.read_text(encoding="utf-8"))
    old = json.loads(args.input.read_text(encoding="utf-8"))
    result = recompute(data, old)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("仅重算判分，未重新调用模型。")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"结果已写入 {args.output}")


if __name__ == "__main__":
    main()
