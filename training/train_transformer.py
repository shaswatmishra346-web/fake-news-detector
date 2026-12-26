#!/usr/bin/env python3
"""
training/train_transformer.py — Fine-tune a Hugging Face transformer
(English DistilRoBERTa or native multilingual XLM-RoBERTa) for Verascope.

Install optional dependencies first:
    pip install transformers torch datasets accelerate sentencepiece

Usage:
    # Native multilingual fine-tuning (100+ languages, no pre-translation!)
    python training/train_transformer.py \
        --data training/domain_seed_data.jsonl \
        --model xlm-roberta-base \
        --output models/verascope-xlmr \
        --epochs 3

Then run Verascope with:
    VERASCOPE_USE_TRANSFORMER=true
    VERASCOPE_TRANSFORMER_MODE=classification
    VERASCOPE_TRANSFORMER_MODEL=models/verascope-xlmr
"""

import argparse
import json
from pathlib import Path


def load_records(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rows.append({"text": str(item["text"]), "label": int(item["label"])})
    return rows


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a transformer classifier for Verascope.")
    parser.add_argument("--data", type=Path, required=True, help="JSONL file with {text, label} rows (0=FAKE, 1=REAL)")
    parser.add_argument("--model", type=str, default="xlm-roberta-base", help="Base HF checkpoint (e.g., distilroberta-base, xlm-roberta-base)")
    parser.add_argument("--output", type=Path, default=Path("models/verascope-transformer"), help="Output checkpoint directory")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    try:
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            f"Missing optional ML packages ({exc}). Install with:\n"
            "  pip install transformers torch datasets accelerate sentencepiece"
        )

    records = load_records(args.data)
    if len(records) < 20:
        raise SystemExit("Provide at least 20 labeled records for transformer fine-tuning.")

    ds = Dataset.from_list(records).train_test_split(test_size=0.2, seed=42)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=256)

    tokenized = ds.map(tokenize, batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=2,
        id2label={0: "FAKE", 1: "REAL"},
        label2id={"FAKE": 0, "REAL": 1},
    )

    training_args = TrainingArguments(
        output_dir=str(args.output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        weight_decay=0.01,
        logging_steps=10,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
    )
    trainer.train()
    args.output.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    print(f"Saved fine-tuned transformer checkpoint to {args.output}")


if __name__ == "__main__":
    main()
