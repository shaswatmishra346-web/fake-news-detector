# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Readers, students, and independent fact-checkers who want a quick, transparent first-pass assessment of a news claim, pasted article, or public article link before deciding whether to trust or share it.

## Product Purpose

Verascope is a Flask-based fake news detection desk that combines a local scikit-learn TF-IDF + Logistic Regression classifier with optional Groq LLM reasoning and follow-up Q&A. Success means users can test text or URLs immediately, understand *why* the tool leaned `REAL` or `FAKE` (including when the ML model and LLM disagree), and never receive a fabricated or silent-fallback verdict.

## Positioning

A transparent dual-engine verification desk rather than a black-box verdict box: every prediction runs the bundled local ML classifier (with top weighted TF-IDF lexical terms exposed even offline), optionally pairs it with Groq LLM reasoning (`llama-3.3-70b-versatile`) when `GROQ_API_KEY` is configured, and offers a constrained follow-up consultation assistant (`llama-3.1-8b-instant`) grounded in the fixed verdict.

## Operating Context

- Runs as a single Flask web app (`python app.py` or gunicorn/Docker) with zero frontend build step.
- Works offline out of the box using `fake_news_model.pkl` and `tfidf_vectorizer.pkl`.
- Optional `.env` configuration enables Groq LLM hybrid reasoning and the `/api/chat` follow-up assistant.

## Capabilities and Constraints

- **Text check (`POST /api/predict-text`):** Classifies pasted headlines or full articles up to 50,000 characters.
- **URL check (`POST /api/predict-url`):** Fetches public `http(s)` pages with SSRF protection (blocks loopback/private/link-local IPs across redirects and caps response size), extracts article text via `newspaper3k` on pre-fetched HTML with a boilerplate-stripped `BeautifulSoup` fallback, and returns title, URL, snippet, and analysis.
- **Follow-up assistant (`POST /api/chat`):** Explains the fixed verdict, summarizes the article, and suggests independent verification steps; requires `GROQ_API_KEY`.
- **Health check (`GET /health`):** Reports real engine readiness (`hybrid`, `ml`, `llm`, or `unavailable`).
- **Known limits:** Does not perform live web fact-checking, does not detect deepfakes/images/video, and the local ML model reflects vocabulary patterns from English-language datasets (ISOT + BharatFakeNewsKosh).

## Brand Commitments

- Name: **VERASCOPE** (News Verification Desk)
- Voice: calm, direct, honest about statistical limitations, zero hype or fabricated claims.
- Repository: `https://github.com/shaswatmishra346-web/fake-news-detector`

## Evidence on Hand

- `fake_news_model.pkl` — `LogisticRegression` binary classifier (class `0` = `FAKE`, class `1` = `REAL`, 50,000 features).
- `tfidf_vectorizer.pkl` — `TfidfVectorizer` (50,000-term unigram vocabulary).
- Training corpus documented in `README.md`: ISOT Fake News Dataset (~44,900 articles) and BharatFakeNewsKosh (~26,200 translated claims).
- No fabricated metrics, benchmarks, enterprise clients, or media/deepfake detection capabilities.

## Product Principles

1. **Tool first:** Open straight into the working Verification Desk — no marketing hero blocking the task.
2. **Never fabricate a verdict:** API errors or missing keys fall back honestly to the local ML model or return HTTP 503.
3. **Explain the signal:** Surface engine provenance, ML vs LLM agreement/disagreement, and top weighted TF-IDF terms.
4. **Honest boundaries:** Clearly distinguish linguistic/LLM plausibility scoring from live fact-checking.

## Accessibility & Inclusion

- Semantic HTML landmarks, keyboard-operable tabs/accordions/shortcuts, visible focus rings, `aria-live` status regions, and ≥4.5:1 text contrast on all surfaces.
