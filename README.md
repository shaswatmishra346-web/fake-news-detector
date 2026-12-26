<p align="center">
  <img src="static/img/verascope-banner.png" alt="Verascope — News Verification Desk" width="100%">
</p>

<p align="center">
  <strong>Transparent, multi-engine fake news verification desk with offline ML, optional Groq LLM &amp; multilingual transformer support, linguistic cue analysis, and a one-click browser extension.</strong>
</p>

<p align="center">
  <a href="https://verascope-two.vercel.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-verascope--two.vercel.app-1D4B8F?style=flat-square&logo=vercel&logoColor=white" alt="Live Demo">
  </a>
  <a href="https://github.com/shaswatmishra346-web/fake-news-detector/actions/workflows/test.yml">
    <img src="https://github.com/shaswatmishra346-web/fake-news-detector/actions/workflows/test.yml/badge.svg" alt="CI Status">
  </a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-1D4B8F?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Flask-3.x-161614?style=flat-square&logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20LR-146644?style=flat-square" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Extension-Manifest%20V3-4A4740?style=flat-square&logo=googlechrome&logoColor=white" alt="Chrome Manifest V3">
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-635E54?style=flat-square" alt="MIT License">
  </a>
</p>

<p align="center">
  <a href="https://verascope-two.vercel.app/">Live Site</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#features">Features</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#api-reference">API</a> •
  <a href="#browser-extension">Extension</a> •
  <a href="#training--datasets">Training</a> •
  <a href="#limitations">Limitations</a>
</p>

---

## Overview

**Verascope** is an open-source **News Verification Desk** built with Flask and vanilla HTML/CSS/JavaScript. Paste a headline, article, or public URL to receive a structured credibility dossier instead of a black-box score:

- Works **100% offline out of the box** using the bundled `LogisticRegression` classifier and 50,000-term `TfidfVectorizer`.
- Optionally pairs with **Groq LLM reasoning** (`openai/gpt-oss-120b`) and a **Hugging Face transformer engine** (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`) for stronger semantic accuracy and **native multilingual analysis without pre-translation**.
- **Never fabricates fallback verdicts** — missing keys or upstream failures fall back transparently to the local ML score (or return HTTP `503` if no engine is available).

---

## Features

| Capability | Description |
|---|---|
| **Photo, Screenshot & Video Checks** | Upload photos, screenshots, or videos (`POST /api/predict-media`). Browser-side image compression and 4-keyframe video sampling work seamlessly on serverless hosts, paired with EXIF/metadata inspection, **Groq Vision** OCR/cues (`meta-llama/llama-4-scout-17b-16e-instruct`), and reverse search links. |
| **Hybrid Multi-Engine Analysis** | Always runs the local TF-IDF classifier on English text, optionally combines it with Groq LLM and/or a Hugging Face transformer, and prominently flags engine disagreements. |
| **Top Lexical Signals & Highlighting** | Surfaces the highest-impact TF-IDF terms pushing toward `REAL` or `FAKE` and safely highlights matched words and urgency cues directly inside the analyzed text. |
| **Domain Classification & Risk Cues** | Detects **Sports**, **Finance & Markets**, **Crisis & Conflict**, or **General News** and applies domain-specific misinformation red flags (e.g., pump-and-dump phrasing, crisis panic cues, rigged-match rumors). |
| **Native Multilingual Support** | Detects 13 non-Latin scripts (`hi`, `bn`, `pa`, `gu`, `ta`, `te`, `kn`, `ml`, `ar`, `ru`, `zh`, `ja`, `ko`) plus `es`, `fr`, `de`, and `pt`; adds multilingual urgency cues and routes non-English text natively to Groq LLM or `mDeBERTa-v3`. |
| **SSRF-Safe URL Extraction** | Validates public `http(s)` hosts across every redirect hop, blocks loopback/private/link-local IPs, caps downloads at 2 MB, and parses pre-fetched HTML via `newspaper3k` with a boilerplate-stripped `BeautifulSoup` fallback. |
| **Key Claims & Fact-Check Lookup** | Extracts verifiable sentences with one-click lateral search links (**Fact Check Explorer**, **Reuters**, **Alt News**) and optionally queries the **Google Fact Check Tools API**. |
| **Follow-Up Consultation Bot** | Grounded `/api/chat` assistant (`openai/gpt-oss-20b`) that explains the fixed verdict, summarizes claims, and suggests manual verification steps. |
| **Export, Print & Feedback** | Copy a Markdown summary, download a `.md` dossier, print with `@media print` styling, keep filterable history in `localStorage`, and log `Looks right` / `Seems wrong` feedback locally to `feedback_log.jsonl`. |
| **One-Click Browser Extension** | Manifest V3 extension (`extension/`) for Chrome, Edge, and Brave with popup checks and a right-click context menu. |

---

## Architecture

```mermaid
flowchart LR
    U[User / Browser Extension] -->|Text or URL| API[Flask API + Rate Limiter]
    API -->|URL mode| SCRAPE[SSRF-Safe Fetcher + newspaper3k / BS4]
    SCRAPE --> ANALYZE[Language, Domain & Cue Analyzer]
    API -->|Text mode| ANALYZE
    ANALYZE --> ML[Local TF-IDF + LogisticRegression]
    ANALYZE --> TR[Optional Transformer / mDeBERTa-v3]
    ANALYZE --> LLM[Optional Groq gpt-oss-120b]
    ANALYZE --> FC[Optional Google Fact Check API]
    ML & TR & LLM & FC --> DOSSIER[Structured Verification Dossier]
    DOSSIER --> CHAT[Optional /api/chat Consultation Bot]
```

---

## Quick Start

### 1. Local Python Setup

```bash
git clone https://github.com/shaswatmishra346-web/fake-news-detector.git
cd fake-news-detector
python -m venv venv
# Windows: venv\Scripts\activate  |  macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Optional: add API keys below
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

### 2. Optional Environment Variables (`.env`)

| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` | Enables hybrid LLM reasoning, native multilingual analysis, and `/api/chat` | _(optional)_ |
| `GROQ_MODEL` | Groq model used for article analysis | `openai/gpt-oss-120b` |
| `GROQ_CHAT_MODEL` | Groq model used for follow-up chat | `openai/gpt-oss-20b` |
| `GOOGLE_FACT_CHECK_API_KEY` | Enables live published fact-check lookups | _(optional)_ |
| `VERASCOPE_USE_TRANSFORMER` | Enable local Hugging Face transformer engine (`true`/`false`) | `false` |
| `VERASCOPE_TRANSFORMER_MODEL` | HF model name or local fine-tuned checkpoint path | `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` |
| `PREDICT_TEXT_RATE_LIMIT` | Per-minute limit for `/api/predict-text` | `30` |
| `PREDICT_URL_RATE_LIMIT` | Per-minute limit for `/api/predict-url` | `20` |
| `CHAT_RATE_LIMIT` | Per-minute limit for `/api/chat` | `40` |
| `RATELIMIT_STORAGE_URI` | Flask-Limiter backend (use Redis in multi-worker production) | `memory://` |
| `PORT` | HTTP server port | `5000` |

> To enable the optional transformer engine:
> ```bash
> pip install transformers torch sentencepiece
> ```

### 3. Docker

```bash
docker build -t verascope .
docker run -p 5000:5000 --env-file .env verascope
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/predict-text` | Analyze raw article text (max 50,000 chars). Returns verdict, confidence, engine, domain, language, lexical `top_terms`, `cues`, `key_claims`, and optional `fact_checks`. |
| `POST` | `/api/predict-url` | Safely fetch a public `http(s)` article URL, extract text, and return the full dossier plus `title`, `source_url`, and `extracted_text`. |
| `POST` | `/api/predict-media` | Inspect uploaded photos, screenshots, or up to 4 client-extracted video keyframes (EXIF/metadata + Groq Vision OCR/cues + text verification). |
| `POST` | `/api/chat` | Answer follow-up questions grounded in an existing verdict (`GROQ_API_KEY` required). |
| `POST` | `/api/feedback` | Save local `agree` / `disagree` verdict feedback to `feedback_log.jsonl`. |
| `GET` | `/health` | Report server health, version, ML artifact status, Groq readiness, Fact Check API status, transformer status, and supported domains. |

### Example Request

```bash
curl -X POST http://127.0.0.1:5000/api/predict-text \
  -H "Content-Type: application/json" \
  -d '{"text": "The Reserve Bank held benchmark rates steady following its meeting on Friday, officials said."}'
```

---

## Browser Extension

Verascope includes an unpacked **Manifest V3** extension in [`extension/`](extension/) for Chrome, Edge, and Brave:

1. Run Verascope locally (`python app.py`) or deploy it.
2. Open `chrome://extensions` (or `edge://extensions`) and enable **Developer mode**.
3. Click **Load unpacked** and select the `extension/` folder.
4. Click the **Verascope** toolbar icon to check the active page or selected text, or right-click any text/page. Use the gear icon inside the popup to point to a custom server URL.

Full instructions: [extension/README.md](extension/README.md).

---

## Training & Datasets

The bundled local model (`fake_news_model.pkl` + `tfidf_vectorizer.pkl`) was trained on:
- **ISOT Fake News Dataset** (~44,900 English political/world news articles)
- **BharatFakeNewsKosh** (~26,200 Indian fact-checked claims translated to English)

To expand coverage for **sports**, **finance**, **crisis/conflict**, and reduce publisher-name shortcuts (like `(Reuters)` or `Getty Images`), use the reproducible pipeline in [`training/`](training/):

```bash
# Dry-run smoke test using bundled starter seed data (sports, finance, crisis)
python training/train.py

# Train on real datasets + domain seed data + local feedback and save .pkl files
python training/train.py \
  --true-csv path/to/True.csv \
  --fake-csv path/to/Fake.csv \
  --extra-jsonl path/to/sports_finance_crisis.jsonl \
  --include-feedback \
  --save
```

For transformer fine-tuning (English `distilroberta-base` or native multilingual `xlm-roberta-base`):

```bash
python training/train_transformer.py \
  --data path/to/multilingual_dataset.jsonl \
  --model xlm-roberta-base \
  --output models/verascope-xlmr \
  --epochs 3
```

See [training/DATASET_SOURCES.md](training/DATASET_SOURCES.md) for recommended public datasets.

---

## Project Structure

```text
fake-news-detector/
├── app.py                        # Flask server, hybrid orchestrator, SSRF-safe scraper, routes
├── analyzer.py                   # Language & domain detection, cues, claims, Fact Check API
├── chatbot.py                    # /api/chat blueprint for grounded follow-up Q&A
├── transformer_engine.py         # Optional Hugging Face transformer & multilingual backend
├── templates/
│   └── index.html                # Verification Desk UI template
├── static/
│   ├── css/styles.css            # Archival paper-and-ink design system + print styles
│   ├── js/app.js                 # Frontend state, highlights, history, export, API tabs
│   └── img/                      # Logo banner, vector marks, favicon, icons
├── extension/                    # Chrome / Edge / Brave Manifest V3 extension
├── training/
│   ├── train.py                  # Reproducible TF-IDF + LogisticRegression trainer
│   ├── train_transformer.py      # Hugging Face fine-tuning script
│   ├── domain_seed_data.jsonl    # Synthetic starter data (sports, finance, crisis)
│   └── DATASET_SOURCES.md        # Recommended real public datasets
├── fake_news_model.pkl           # Bundled LogisticRegression classifier (0=FAKE, 1=REAL)
├── tfidf_vectorizer.pkl          # Bundled 50,000-term TfidfVectorizer
├── verify_changes.py             # Automated verification suite (12 tests)
├── .github/workflows/test.yml    # GitHub Actions CI workflow
├── Dockerfile                    # Production container with stdlib healthcheck
├── .env.example                  # Environment configuration template
├── PRODUCT.md                    # Product truth & constraints
├── DESIGN.md                     # Visual design specification
└── LICENSE                       # MIT License
```

---

## Running Tests

```bash
python verify_changes.py
```

The suite verifies ML artifact loading, security headers, static assets, offline predictions, input validation, SSRF blocking, chatbot guardrails, hybrid blend/disagreement logic, language/domain detection, linguistic cues, feedback logging, and Manifest V3 extension integrity.

---

## Limitations

- Verascope **does not** verify breaking news against live wire services unless you configure `GOOGLE_FACT_CHECK_API_KEY` (which searches published fact-checks only).
- Verascope **does not** cryptographically certify deepfakes or AI pixels; the **Photo / Video** tab inspects EXIF/file metadata, extracted video keyframes, screenshot OCR text, and visible cues — always cross-check recycled media with Google Lens or TinEye.
- The bundled TF-IDF model reflects English-language training data (2016–2017 Reuters-heavy ISOT corpus + translated BharatFakeNewsKosh). Always inspect the highlighted terms, engine agreement notices, and **Cross-check key claims** links before trusting or sharing sensitive claims.

---

## License

Released under the [MIT License](LICENSE) — © 2026 Shaswat Mishra.
