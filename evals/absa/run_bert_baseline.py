#!/usr/bin/env python
"""ABSA 判别式上界基线：BERT 微调。

输入格式为句对 [CLS] review text [SEP] aspect [SEP]，在 SemEval-2014
Restaurant 全量训练集上微调，测试集与 LLM / TF-IDF 基线保持一致。

依赖（可选，体积较大）：
    pip install torch transformers
用法：
    python evals/absa/run_bert_baseline.py --epochs 3 --batch-size 16
    python evals/absa/run_bert_baseline.py --class-weights balanced \
        --output evals/absa/results/absa_bert_balanced.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.absa.data import ABSAExample, LABELS, parse_semeval_xml
from evals.absa.run_absa_eval import DEFAULT_TEST, DEFAULT_TRAIN, select_test
from evals.metrics import classification_report

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "results" / "absa_bert.json"
DEFAULT_MODEL = "bert-base-uncased"


def _import_runtime():
    """延迟导入，避免只用 TF-IDF 基线的环境被迫安装 torch / transformers。"""
    try:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            get_linear_schedule_with_warmup,
        )
        from torch.optim import AdamW
        from torch.nn import CrossEntropyLoss
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:  # pragma: no cover - 依赖缺失时的友好提示
        raise SystemExit(
            "缺少 BERT 依赖，请先安装：pip install torch transformers"
        ) from exc
    return {
        "torch": torch,
        "AutoModelForSequenceClassification": AutoModelForSequenceClassification,
        "AutoTokenizer": AutoTokenizer,
        "get_linear_schedule_with_warmup": get_linear_schedule_with_warmup,
        "AdamW": AdamW,
        "CrossEntropyLoss": CrossEntropyLoss,
        "DataLoader": DataLoader,
        "Dataset": Dataset,
    }


def encode_examples(tokenizer, examples: list[ABSAExample], max_length: int) -> dict:
    """把 (review, aspect) 编码成 BERT 句对输入。"""
    return tokenizer(
        [item.text for item in examples],
        [item.aspect for item in examples],
        truncation=True,
        max_length=max_length,
        padding=False,
        return_token_type_ids=True,
    )


def make_collate_fn(torch, pad_token_id: int, label_to_id: dict[str, int]):
    def collate(batch: list[dict]) -> dict:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids = []
        attention_mask = []
        token_type_ids = []
        labels = []
        for item in batch:
            length = len(item["input_ids"])
            padding = max_len - length
            input_ids.append(list(item["input_ids"]) + [pad_token_id] * padding)
            attention_mask.append([1] * length + [0] * padding)
            token_type_ids.append(list(item["token_type_ids"]) + [0] * padding)
            labels.append(label_to_id[item["label"]])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "token_type_ids": torch.tensor(token_type_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def run_training(args) -> dict:
    runtime = _import_runtime()
    torch = runtime["torch"]
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)

    train = parse_semeval_xml(args.train_xml)
    test_all = parse_semeval_xml(args.test_xml)
    if not train or not test_all:
        raise SystemExit("训练集或测试集为空，请先运行 evals/absa/download_data.py")
    test = select_test(test_all, args.limit, args.seed)
    label_to_id = {label: index for index, label in enumerate(LABELS)}
    id_to_label = {index: label for label, index in label_to_id.items()}

    tokenizer = runtime["AutoTokenizer"].from_pretrained(
        args.model_name, use_fast=True
    )
    model = runtime["AutoModelForSequenceClassification"].from_pretrained(
        args.model_name,
        num_labels=len(LABELS),
        id2label=id_to_label,
        label2id=label_to_id,
    ).to(device)

    train_enc = encode_examples(tokenizer, train, args.max_length)
    test_enc = encode_examples(tokenizer, test, args.max_length)

    class ABSADataset(runtime["Dataset"]):
        def __init__(self, examples: list[ABSAExample], enc: dict):
            self.items = []
            token_type_ids = enc.get("token_type_ids")
            for index, example in enumerate(examples):
                item = {
                    "input_ids": enc["input_ids"][index],
                    "attention_mask": enc["attention_mask"][index],
                    "label": example.label,
                }
                if token_type_ids is not None:
                    item["token_type_ids"] = token_type_ids[index]
                else:
                    item["token_type_ids"] = [0] * len(item["input_ids"])
                self.items.append(item)

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            return self.items[index]

    collate_fn = make_collate_fn(torch, tokenizer.pad_token_id, label_to_id)
    train_loader = runtime["DataLoader"](
        ABSADataset(train, train_enc),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    test_loader = runtime["DataLoader"](
        ABSADataset(test, test_enc),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    weights = None
    if args.class_weights == "balanced":
        counts = Counter(example.label for example in train)
        weights = torch.tensor(
            [len(train) / (len(LABELS) * counts[label]) for label in LABELS],
            dtype=torch.float,
            device=device,
        )
    criterion = runtime["CrossEntropyLoss"](weight=weights)
    optimizer = runtime["AdamW"](model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = runtime["get_linear_schedule_with_warmup"](
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )

    started = time.time()
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = criterion(outputs.logits, batch["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.item())
        print(
            f"epoch {epoch + 1}/{args.epochs} "
            f"loss={epoch_loss / max(len(train_loader), 1):.4f} "
            f"elapsed={time.time() - started:.1f}s"
        )

    model.eval()
    predicted_ids: list[int] = []
    with torch.no_grad():
        for batch in test_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            predicted_ids.extend(int(item) for item in logits.argmax(dim=-1).cpu())
    elapsed = round(time.time() - started, 2)

    predicted = [id_to_label[index] for index in predicted_ids]
    y_true = [item.label for item in test]
    predictions = [
        {
            "example_id": example.example_id,
            "text": example.text,
            "aspect": example.aspect,
            "gold": example.label,
            "prediction": prediction,
        }
        for example, prediction in zip(test, predicted)
    ]
    return {
        "name": f"{args.model_name} ({args.class_weights})",
        "config": {
            "model_name": args.model_name,
            "device": str(device),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "max_length": args.max_length,
            "class_weights": args.class_weights,
            "seed": args.seed,
            "num_train": len(train),
            "num_test": len(test),
            "test_total": len(test_all),
            "limit": args.limit,
        },
        "elapsed_seconds": elapsed,
        "metrics": classification_report(y_true, predicted, list(LABELS)),
        "predictions": predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ABSA BERT 微调基线")
    parser.add_argument("--train-xml", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test-xml", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument(
        "--class-weights",
        choices=("none", "balanced"),
        default="none",
    )
    parser.add_argument("--device", default="", help="默认自动选择 cuda/cpu")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    result = run_training(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metrics = result["metrics"]
    print(
        f"{result['name']}: accuracy={metrics['accuracy']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} "
        f"elapsed={result['elapsed_seconds']}s"
    )
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
