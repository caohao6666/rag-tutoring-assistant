#!/usr/bin/env python
"""从已有 ABSA 结果文件生成只读审计汇总，不调用模型、不修改历史原始结果。

输出用于文档引用的口径核对：seed 重叠、参考条数、旧 pilot 与 v2 的差异、
全量三模式的预测差异、BERT 基线与词典覆盖情况。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.absa.data import parse_semeval_xml
from evals.absa.nonlabel import build_opinion_knowledge, load_opinion_lexicon

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_OUTPUT = RESULTS_DIR / "absa_reporting_summary.json"
V2_FILES = {
    42: "absa_eval_v2.json",
    7: "absa_eval_v2_seed7.json",
    123: "absa_eval_v2_seed123.json",
}
NONLABEL_FILES = {
    42: "absa_nonlabel_pilot100.json",
    7: "absa_nonlabel_seed7.json",
    123: "absa_nonlabel_seed123.json",
}


def load(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def prediction_map(predictions: list[dict]) -> dict[str, dict]:
    return {item["example_id"]: item for item in predictions}


def reference_stats(predictions: list[dict]) -> dict:
    refs = [len(item.get("reference_ids") or []) for item in predictions]
    return {
        "num_examples": len(predictions),
        "avg_references": round(sum(refs) / len(refs), 4) if refs else 0.0,
        "zero_reference_count": sum(1 for value in refs if value == 0),
        "max_references": max(refs) if refs else 0,
    }


def variant_block(variant: dict) -> dict:
    metrics = variant["metrics"]
    predictions = variant.get("predictions", [])
    refs = [len(item.get("reference_ids") or []) for item in predictions]
    return {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "invalid_predictions": variant.get("invalid_predictions", 0),
        **reference_stats(predictions),
        "nonempty_reference_rate": (
            round(sum(1 for value in refs if value > 0) / len(refs), 4) if refs else 0.0
        ),
    }


def paired_stats(variants: dict) -> dict:
    """在同一 seed、同一批样例上与 no_rag 做逐题配对比较（不重跑模型）。"""
    if "no_rag" not in variants:
        return {}
    base = prediction_map(variants["no_rag"]["predictions"])
    result: dict[str, dict] = {}
    for name, variant in variants.items():
        if name == "no_rag":
            continue
        other = prediction_map(variant["predictions"])
        common = sorted(set(base) & set(other))
        counts = {"both_correct": 0, "variant_only_correct": 0, "no_rag_only_correct": 0, "both_wrong": 0}
        for example_id in common:
            a = base[example_id]["prediction"] == base[example_id]["gold"]
            b = other[example_id]["prediction"] == other[example_id]["gold"]
            if a and b:
                counts["both_correct"] += 1
            elif b:
                counts["variant_only_correct"] += 1
            elif a:
                counts["no_rag_only_correct"] += 1
            else:
                counts["both_wrong"] += 1
        result[name] = {
            "paired_examples": len(common),
            **counts,
            "accuracy_delta_vs_no_rag": round((counts["variant_only_correct"] - counts["no_rag_only_correct"]) / len(common), 4) if common else 0.0,
        }
    return result


def average_variant_rows(rows_by_seed: dict[int, dict]) -> dict:
    names = sorted({name for variants in rows_by_seed.values() for name in variants})
    averaged: dict[str, dict] = {}
    for name in names:
        available = [
            (seed, rows[name])
            for seed, rows in rows_by_seed.items()
            if name in rows
        ]
        entry: dict = {
            "available_seeds": [seed for seed, _ in available],
            "num_seeds": len(available),
        }
        for field in ("accuracy", "macro_f1", "avg_references", "zero_reference_count"):
            entry[f"{field}_mean"] = round(mean(row[field] for _, row in available), 4)
        averaged[name] = entry
    return averaged


def v2_summary() -> dict:
    seeds: dict[str, dict] = {}
    ids_by_seed: dict[int, set[str]] = {}
    rows_by_seed: dict[int, dict] = {}
    for seed, filename in V2_FILES.items():
        data = load(filename)
        rows: dict[str, dict] = {}
        ids: set[str] = set()
        for name, variant in data["variants"].items():
            rows[name] = variant_block(variant)
            ids.update(item["example_id"] for item in variant["predictions"])
        rows_by_seed[seed] = rows
        ids_by_seed[seed] = ids
        seeds[str(seed)] = {
            "file": filename,
            "num_examples_per_variant": len(ids),
            "retrieval": data.get("retrieval", {}),
            "variants": rows,
            "paired_vs_no_rag": paired_stats(data["variants"]),
        }
    overlaps = {}
    seed_values = sorted(ids_by_seed)
    for i, first in enumerate(seed_values):
        for second in seed_values[i + 1 :]:
            overlaps[f"{first}_vs_{second}"] = len(ids_by_seed[first] & ids_by_seed[second])
    all_ids = set().union(*ids_by_seed.values())
    return {
        "seeds": seeds,
        "mean_by_variant": average_variant_rows(rows_by_seed),
        "seed_sample_overlap": overlaps,
        "union_unique_examples": len(all_ids),
        "notes": [
            "三个 seed 各抽 100 条但样本有重叠，不应当作 300 条独立样本。",
            "filtered_top3_unlabeled 只出现在 seed 42；其均值只基于可用 seed，不能与其他三 seed 均值直接横比。",
            "strict_aspect_unlabeled 经常没有参考样例；其参考条数与非标签观点词实验是不同概念。",
        ],
    }


def pilot_comparison(v2_seed42_data: dict) -> dict:
    old = load("absa_eval_pilot100.json")["modes"]["filtered_rag"]
    new = v2_seed42_data["variants"]["filtered_rag"]
    old_map = prediction_map(old["predictions"])
    new_map = prediction_map(new["predictions"])
    diffs = []
    for example_id in sorted(set(old_map) & set(new_map)):
        old_row, new_row = old_map[example_id], new_map[example_id]
        if old_row["prediction"] != new_row["prediction"]:
            diffs.append(
                {
                    "example_id": example_id,
                    "gold": old_row["gold"],
                    "pilot_prediction": old_row["prediction"],
                    "v2_prediction": new_row["prediction"],
                }
            )
    return {
        "description": "seed42 pilot100 的 filtered_rag（标签过滤/旧提示）与 v2 filtered_rag 对比",
        "pilot": {"accuracy": old["metrics"]["accuracy"], "macro_f1": old["metrics"]["macro_f1"]},
        "v2": {"accuracy": new["metrics"]["accuracy"], "macro_f1": new["metrics"]["macro_f1"]},
        "num_prediction_differences": len(diffs),
        "differences": diffs,
        "note": "只有 1/100 条不同，二者差异不能解释为稳定提升或复现。",
    }


def nonlabel_summary() -> dict:
    seeds: dict[str, dict] = {}
    rows_by_seed: dict[int, dict] = {}
    for seed, filename in NONLABEL_FILES.items():
        data = load(filename)
        rows = {name: variant_block(variant) for name, variant in data["variants"].items()}
        rows_by_seed[seed] = rows
        seeds[str(seed)] = {
            "file": filename,
            "lexicon": data.get("lexicon", {}),
            "variants": rows,
            "paired_vs_no_rag": paired_stats(data["variants"]),
        }
    lexicon = {}
    train_path = DATA_DIR / "raw" / "restaurants_train.xml"
    lexicon_dir = DATA_DIR / "opinion_lexicon"
    if train_path.exists() and (lexicon_dir / "positive-words.txt").exists():
        train = parse_semeval_xml(train_path)
        kb = build_opinion_knowledge(train, min_support=2, window=6, max_words_per_polarity=8)
        aspect_keys = {}
        for entry in kb.entries:
            aspect_keys.setdefault(entry.aspect.lower(), set()).add(entry.polarity)
        with_entries = len(aspect_keys)
        lexicon = {
            "num_aspects": len(kb.aspects),
            "num_entries": len(kb.entries),
            "num_distinct_aspects_with_entries": with_entries,
            "aspect_coverage_rate": round(with_entries / len(kb.aspects), 4) if kb.aspects else 0.0,
            "global_entry_count": len(kb.global_entries),
            "lookup_default_max_words_per_polarity": 6,
            "build_max_words_per_polarity_arg": 8,
            "lexicon_word_count": len(load_opinion_lexicon(str(lexicon_dir))),
            "note": (
                "build 阶段保留每个 aspect+极性最多 8 个词，但 run_nonlabel_eval 调用 "
                "kb.lookup(aspect) 未传参，实际提示中每个极性最多 6 个词。"
            ),
        }
    return {
        "seeds": seeds,
        "mean_by_variant": average_variant_rows(rows_by_seed),
        "lexicon_audit": lexicon,
        "notes": [
            "观点词来自训练文本共现统计+公开词级情感词典，不使用 ABSA 样本标签；unlabeled_examples 也不使用参考样本的标签。",
            "词典很稀疏，存在 global fallback；非标签组略降/接近 No-RAG，不能宣称显著提升。",
        ],
    }


def full_summary() -> dict:
    data = load("absa_eval_full.json")
    modes = data["modes"]
    maps = {name: prediction_map(mode["predictions"]) for name, mode in modes.items()}
    names = list(modes)
    pairwise = {}
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            changed = [
                example_id
                for example_id in set(maps[first]) & set(maps[second])
                if maps[first][example_id]["prediction"] != maps[second][example_id]["prediction"]
            ]
            gold = Counter(maps[first][example_id]["gold"] for example_id in changed)
            pairwise[f"{first}_vs_{second}"] = {
                "num_prediction_differences": len(changed),
                "gold_distribution": dict(sorted(gold.items())),
            }
    no_vs_filtered = [
        example_id
        for example_id in maps["no_rag"]
        if maps["no_rag"][example_id]["prediction"] != maps["filtered_rag"][example_id]["prediction"]
    ]
    any_disagreement = [
        example_id
        for example_id in maps["no_rag"]
        if len({maps[name][example_id]["prediction"] for name in names}) > 1
    ]
    return {
        "metrics": {
            name: {
                "accuracy": mode["metrics"]["accuracy"],
                "macro_f1": mode["metrics"]["macro_f1"],
                "invalid_predictions": mode.get("invalid_predictions", 0),
            }
            for name, mode in modes.items()
        },
        "pairwise_prediction_differences": pairwise,
        "no_rag_vs_filtered_rag_changed_gold_distribution": dict(
            sorted(Counter(maps["no_rag"][i]["gold"] for i in no_vs_filtered).items())
        ),
        "any_mode_disagreement": {
            "num_examples": len(any_disagreement),
            "gold_distribution": dict(
                sorted(Counter(maps["no_rag"][i]["gold"] for i in any_disagreement).items())
            ),
        },
        "note": "全量 1134 条，qwen2.5:7b；RAG 没有超过 No-RAG，是负结果而非提升。",
    }


def bert_summary() -> dict:
    out = {}
    for label, filename in {
        "standard": "absa_bert_standard.json",
        "balanced": "absa_bert_balanced.json",
    }.items():
        data = load(filename)
        out[label] = {
            "file": filename,
            "accuracy": data["metrics"]["accuracy"],
            "macro_f1": data["metrics"]["macro_f1"],
            "config": data.get("config", {}),
        }
    return {
        "runs": out,
        "note": (
            "单 seed=42、固定超参、3 epoch、max_length=128 的 BERT 微调基线，"
            "不是上界；与 LLM 的差异只是点估计，没有置信区间。"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    v2_seed42 = load(V2_FILES[42])
    result = {
        "schema_version": 1,
        "v2_label_filter": v2_summary(),
        "pilot_vs_v2": pilot_comparison(v2_seed42),
        "nonlabel": nonlabel_summary(),
        "full_label_filter": full_summary(),
        "bert": bert_summary(),
        "global_notes": [
            "本文件由已有结果 JSON 离线汇总，未调用任何模型，未修改历史原始结果。",
            "历史结果文件中的 config 仍保留旧绝对路径，本汇总不包含本机绝对路径。",
            "所有数值为历史结果；若修改提示/采样/判分代码后未重跑，不得把这些数字当作新结果。",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\n结果已写入 {args.output}")


if __name__ == "__main__":
    main()
