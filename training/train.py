#!/usr/bin/env python3
"""
training/train.py — Reproducible TF-IDF + Logistic Regression training script
for Verascope with shortcut-artifact stripping and per-domain evaluation.

Usage examples:
    # Evaluate on the bundled domain seed starter data only (dry run)
    python training/train.py

    # Combine ISOT / custom CSVs + domain seed data + user feedback and save new .pkl artifacts
    python training/train.py \
        --true-csv data/True.csv \
        --fake-csv data/Fake.csv \
        --extra-jsonl data/bharat_fake_news.jsonl \
        --include-feedback \
        --save

Note: See training/DATASET_SOURCES.md for real public datasets covering
sports, finance, crisis/conflict, and multilingual news.
"""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
SEED_PATH = Path(__file__).resolve().parent / "domain_seed_data.jsonl"
FEEDBACK_PATH = ROOT_DIR / "feedback_log.jsonl"

# Strip publisher/wire shortcuts so the classifier learns claim style rather than agency names
_SHORTCUT_PATTERNS = [
    r"\b\([a-z\s]{2,20}\)\s*[-–—]",
    r"\b(?:reuters|associated press|getty images|featured image|pic\.twitter\.com/\S+|https?://\S+)\b",
]
_SHORTCUT_RE = re.compile("|".join(_SHORTCUT_PATTERNS), re.IGNORECASE)


def clean_for_training(text: str, strip_shortcuts: bool = True) -> str:
    cleaned = text or ""
    if strip_shortcuts:
        cleaned = _SHORTCUT_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def load_jsonl(path: Path, default_domain: str = "general") -> List[Dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            text = str(item.get("text", "")).strip()
            raw_label = item.get("label")
            if isinstance(raw_label, str):
                label = 1 if raw_label.strip().upper() in ("REAL", "TRUE", "1") else 0
            else:
                label = 1 if int(raw_label) == 1 else 0
            if text:
                rows.append({
                    "text": text,
                    "label": label,
                    "domain": str(item.get("domain", default_domain)).lower(),
                })
    return rows


def load_single_label_csv(path: Path, label: int, domain: str = "general") -> List[Dict]:
    rows = []
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        for item in reader:
            title = (item.get("title") or "").strip()
            body = (item.get("text") or item.get("content") or item.get("claim") or "").strip()
            combined = f"{title}. {body}".strip(" .")
            if combined:
                rows.append({"text": combined, "label": label, "domain": domain})
    return rows


def load_feedback(path: Path) -> List[Dict]:
    """Load only explicit user-corrected entries (`vote == disagree` flips label)."""
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            snippet = str(rec.get("snippet", "")).strip()
            pred = str(rec.get("predicted_label", "")).upper()
            vote = str(rec.get("vote", "")).lower()
            if not snippet or pred not in ("REAL", "FAKE") or vote not in ("agree", "disagree"):
                continue
            label = 1 if pred == "REAL" else 0
            if vote == "disagree":
                label = 1 - label
            rows.append({"text": snippet, "label": label, "domain": "feedback"})
    return rows


def main():
    parser = argparse.ArgumentParser(description="Train Verascope TF-IDF + Logistic Regression model.")
    parser.add_argument("--true-csv", type=Path, help="Path to CSV of REAL articles (e.g., ISOT True.csv)")
    parser.add_argument("--fake-csv", type=Path, help="Path to CSV of FAKE articles (e.g., ISOT Fake.csv)")
    parser.add_argument("--extra-jsonl", type=Path, action="append", default=[], help="Additional JSONL dataset(s)")
    parser.add_argument("--include-feedback", action="store_true", help="Include feedback_log.jsonl entries")
    parser.add_argument("--no-strip-shortcuts", action="store_true", help="Keep wire/agency markers like (Reuters)")
    parser.add_argument("--max-features", type=int, default=50000, help="Max TF-IDF vocabulary size")
    parser.add_argument("--save", action="store_true", help="Overwrite fake_news_model.pkl and tfidf_vectorizer.pkl")
    args = parser.parse_args()

    records: List[Dict] = []
    if SEED_PATH.exists():
        records.extend(load_jsonl(SEED_PATH))
    if args.true_csv:
        records.extend(load_single_label_csv(args.true_csv, label=1, domain="external_real"))
    if args.fake_csv:
        records.extend(load_single_label_csv(args.fake_csv, label=0, domain="external_fake"))
    for extra in args.extra_jsonl:
        records.extend(load_jsonl(extra))
    if args.include_feedback:
        records.extend(load_feedback(FEEDBACK_PATH))

    if len(records) < 10:
        raise SystemExit("Not enough records to train. Provide CSV/JSONL data or keep domain_seed_data.jsonl.")

    strip_shortcuts = not args.no_strip_shortcuts
    texts = [clean_for_training(r["text"], strip_shortcuts=strip_shortcuts) for r in records]
    labels = [r["label"] for r in records]
    domains = [r["domain"] for r in records]

    print(f"Loaded {len(records)} records (REAL={sum(labels)}, FAKE={len(labels) - sum(labels)})")
    domain_counts: Dict[str, int] = {}
    for d in domains:
        domain_counts[d] = domain_counts.get(d, 0) + 1
    print("Domain breakdown:", json.dumps(domain_counts, sort_keys=True))

    X_train, X_test, y_train, y_test, d_train, d_test = train_test_split(
        texts, labels, domains, test_size=0.25, random_state=42, stratify=labels
    )

    vectorizer = TfidfVectorizer(
        max_features=args.max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1 if len(records) < 500 else 2,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0)
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_test_vec)
    print(f"\nHold-out accuracy: {accuracy_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds, target_names=["FAKE", "REAL"], zero_division=0))

    if args.save:
        model_out = ROOT_DIR / "fake_news_model.pkl"
        vec_out = ROOT_DIR / "tfidf_vectorizer.pkl"
        joblib.dump(model, model_out)
        joblib.dump(vectorizer, vec_out)
        print(f"Saved model to {model_out}")
        print(f"Saved vectorizer to {vec_out}")
    else:
        print("Dry run complete (pass --save to overwrite fake_news_model.pkl and tfidf_vectorizer.pkl).")


if __name__ == "__main__":
    main()
