# Recommended Public Datasets for Expanding Verascope

`training/domain_seed_data.jsonl` includes 36 **synthetic starter examples** covering sports, finance, and crisis/conflict so `train.py` runs out of the box. For production accuracy, combine those domains with real, peer-reviewed public datasets below:

## Sports & Entertainment
- **AG News (`sports` split):** Real wire-style sports articles useful for negative (`REAL`) balance.
- **FakeNewsNet / GossipCop:** Real and false celebrity, sports-adjacent, and entertainment stories.
- **LIAR / PolitiFact public claims:** Short factual statements spanning multiple beats including sports funding and stadium policy.

## Finance & Markets
- **Financial PhraseBank / FNSPID / Reuters Finance:** Authentic corporate earnings, central bank, and market reporting.
- **Kaggle Stock/Crypto Scam & Misinformation Datasets:** Real pump-and-dump social posts and fabricated market alerts.

## Crisis & Conflict
- **CrisisNLP (`crisisnlp.qcri.org`):** Annotated disaster, earthquake, flood, hurricane, and conflict social media streams.
- **Constraint@AAAI COVID-19 & Crisis Misinformation Dataset:** Balanced real advisories vs viral crisis rumors.
- **Alt News / Boom / Factly archives (via Google Fact Check Explorer):** Real-world crisis & recycled-video debunks.

## Native Multilingual (No Pre-Translation)
- **BharatFakeNewsKosh (original Indic text):** Hindi, Bengali, Tamil, Telugu, Marathi, Gujarati, and more.
- **X-Fact (`huggingface.co/datasets/utahnlp/x_fact`):** Multilingual fact-checking dataset across 25 languages.
- **FakeNews-Multilingual / MultiFC:** Cross-lingual factual claims across European, Arabic, and Asian languages.

## Retraining Command

```bash
python training/train.py \
  --true-csv path/to/True.csv \
  --fake-csv path/to/Fake.csv \
  --extra-jsonl path/to/sports_finance_crisis.jsonl \
  --include-feedback \
  --save
```

> **Tip:** `training/train.py` automatically strips `(Reuters)`, `Getty Images`, and URLs by default so the classifier stops cheating on publisher names.
