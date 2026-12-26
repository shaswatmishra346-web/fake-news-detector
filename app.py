import ipaddress
import json
import logging
import math
import os
import re
import socket
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import joblib
import numpy as np
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.exceptions import HTTPException

# Load environment variables from .env before reading config
load_dotenv()

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("verascope")

from chatbot import chatbot_bp  # noqa: E402
from analyzer import (  # noqa: E402
    analyze_linguistic_cues,
    detect_domain,
    detect_language,
    extract_key_claims,
    get_fact_check_api_key,
    lookup_fact_checks,
)
import transformer_engine  # noqa: E402
import media_analyzer  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "fake_news_model.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"
FEEDBACK_LOG_PATH = BASE_DIR / "feedback_log.jsonl"

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_TEXT_LENGTH = 50_000
MAX_FETCH_BYTES = 2 * 1024 * 1024  # 2 MB cap for fetched HTML pages
MAX_REDIRECTS = 5
FETCH_TIMEOUT = 10
PLACEHOLDER_KEY = "your_groq_api_key_here"
USER_AGENT = (
    "Mozilla/5.0 (compatible; Verascope/2.0; +https://github.com/shaswatmishra346-web/fake-news-detector)"
)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY") or os.urandom(32).hex()
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB payload limit for compressed media/frames


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using default %d", name, raw, default)
        return default


PREDICT_TEXT_RATE_LIMIT = _env_int("PREDICT_TEXT_RATE_LIMIT", 30)
PREDICT_URL_RATE_LIMIT = _env_int("PREDICT_URL_RATE_LIMIT", 20)
CHAT_RATE_LIMIT = _env_int("CHAT_RATE_LIMIT", 40)

limiter = Limiter(
    key_func=get_remote_address,
    default_limits=["120 per hour"],
    storage_uri=os.environ.get("RATELIMIT_STORAGE_URI", "memory://"),
)
limiter.init_app(app)

app.register_blueprint(chatbot_bp)
# Apply rate limit to the chatbot blueprint view without coupling chatbot.py to Limiter
if "chatbot.api_chat" in app.view_functions:
    app.view_functions["chatbot.api_chat"] = limiter.limit(
        f"{CHAT_RATE_LIMIT} per minute"
    )(app.view_functions["chatbot.api_chat"])


def get_groq_api_key() -> str:
    """Read GROQ_API_KEY dynamically so env changes take effect cleanly."""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == PLACEHOLDER_KEY:
        return ""
    return key


DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
FALLBACK_GROQ_MODELS = ["openai/gpt-oss-20b"]


def get_groq_model() -> str:
    return os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL


def _groq_model_candidates(primary: str):
    seen = set()
    for name in [primary, *FALLBACK_GROQ_MODELS]:
        if name and name not in seen:
            seen.add(name)
            yield name


# ----------------------------
# Local ML model loading
# ----------------------------
ml_model = None
tfidf_vectorizer = None
ml_feature_names = None
ml_load_error = None


def load_ml_artifacts():
    """Load the bundled TF-IDF vectorizer and Logistic Regression classifier."""
    global ml_model, tfidf_vectorizer, ml_feature_names, ml_load_error
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        ml_load_error = "Model or vectorizer file not found."
        logger.warning("ML artifacts missing at %s / %s", MODEL_PATH, VECTORIZER_PATH)
        return
    try:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        ml_model = model
        tfidf_vectorizer = vectorizer
        try:
            ml_feature_names = np.array(vectorizer.get_feature_names_out())
        except Exception:
            ml_feature_names = None
        ml_load_error = None
        logger.info(
            "Loaded local ML model (%s) with %d features",
            type(model).__name__,
            getattr(model, "n_features_in_", 0),
        )
    except Exception as exc:
        ml_model = None
        tfidf_vectorizer = None
        ml_feature_names = None
        ml_load_error = str(exc)
        logger.exception("Failed to load local ML model artifacts")


load_ml_artifacts()


# ----------------------------
# Middleware & Error handlers
# ----------------------------
@app.before_request
def start_timer():
    request._verascope_start = time.monotonic()


@app.after_request
def add_headers_and_log(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    start = getattr(request, "_verascope_start", None)
    elapsed_ms = (time.monotonic() - start) * 1000 if start is not None else 0.0
    logger.info("%s %s -> %s (%.1fms)", request.method, request.path, response.status_code, elapsed_ms)
    return response


@app.errorhandler(429)
def handle_rate_limit(exc):
    return jsonify({
        "success": False,
        "error": "Too many requests. Please wait a moment before trying again.",
    }), 429


@app.errorhandler(413)
def handle_payload_too_large(exc):
    return jsonify({
        "success": False,
        "error": "Request payload is too large. Please shorten the text and try again.",
    }), 413


@app.errorhandler(HTTPException)
def handle_http_exception(exc):
    if request.path.startswith("/api/"):
        return jsonify({
            "success": False,
            "error": exc.description or "Request error.",
        }), exc.code or 500
    return exc


@app.errorhandler(Exception)
def handle_unexpected_exception(exc):
    logger.exception("Unhandled error on %s %s", request.method, request.path)
    if request.path.startswith("/api/"):
        return jsonify({
            "success": False,
            "error": "An unexpected server error occurred. Please try again.",
        }), 500
    return "Internal Server Error", 500


# ----------------------------
# Text cleaning & ML prediction
# ----------------------------
def normalize_text(text: str) -> str:
    """Collapse control chars and excessive whitespace without distorting vocabulary."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _extract_top_terms(vec_row, top_k: int = 6):
    """Return the highest-impact TF-IDF terms contributing to the local ML verdict."""
    if ml_model is None or ml_feature_names is None or not hasattr(ml_model, "coef_"):
        return []
    try:
        coef = ml_model.coef_[0]
        indices = vec_row.indices
        values = vec_row.data
        if len(indices) == 0:
            return []
        contributions = values * coef[indices]
        order = np.argsort(np.abs(contributions))[::-1][:top_k]
        terms = []
        for idx in order:
            weight = float(contributions[idx])
            if abs(weight) < 1e-4:
                continue
            terms.append({
                "term": str(ml_feature_names[indices[idx]]),
                "direction": "REAL" if weight > 0 else "FAKE",
                "weight": round(abs(weight), 3),
            })
        return terms
    except Exception:
        return []


def predict_news_ml(text: str):
    """
    Classify text using the bundled TF-IDF + LogisticRegression model.
    Class 1 corresponds to REAL news; class 0 corresponds to FAKE news.
    Returns a dict or None if the local model is unavailable.
    """
    if ml_model is None or tfidf_vectorizer is None:
        return None

    cleaned = normalize_text(text)
    if not cleaned:
        return None

    vec_row = tfidf_vectorizer.transform([cleaned])
    classes = list(getattr(ml_model, "classes_", [0, 1]))

    if hasattr(ml_model, "predict_proba"):
        probs = ml_model.predict_proba(vec_row)[0]
        real_idx = classes.index(1) if 1 in classes else len(classes) - 1
        fake_idx = classes.index(0) if 0 in classes else 0
        real_prob = float(np.clip(probs[real_idx], 0.0, 1.0))
        fake_prob = float(np.clip(probs[fake_idx], 0.0, 1.0))
    else:
        pred = int(ml_model.predict(vec_row)[0])
        real_prob = 1.0 if pred == 1 else 0.0
        fake_prob = 1.0 - real_prob

    label = "REAL" if real_prob >= fake_prob else "FAKE"
    confidence = real_prob if label == "REAL" else fake_prob
    top_terms = _extract_top_terms(vec_row, top_k=6)

    matching_terms = [t["term"] for t in top_terms if t["direction"] == label][:3]
    if matching_terms:
        joined = ", ".join(f'"{t}"' for t in matching_terms)
        reasoning = (
            f"The local TF-IDF classifier leans {label} ({confidence:.1%}) based on "
            f"style and vocabulary patterns seen in its training corpus, notably {joined}. "
            "This reflects linguistic similarity, not live fact-checking."
        )
    else:
        reasoning = (
            f"The local TF-IDF classifier leans {label} ({confidence:.1%}) based on "
            "overall word distribution compared with its training corpus. "
            "This reflects linguistic similarity, not live fact-checking."
        )

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "real_probability": round(real_prob, 4),
        "fake_probability": round(fake_prob, 4),
        "reasoning": reasoning,
        "top_terms": top_terms,
    }


# ----------------------------
# Groq LLM prediction (optional enrichment)
# ----------------------------
def _parse_json_object(raw: str) -> dict:
    """Parse a JSON object from an LLM response, tolerating code fences."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Model response did not contain a valid JSON object.")


def predict_news_llm(text: str, language_label: str = "English", domain_label: str = "General News"):
    """
    Ask Groq LLM to assess whether text reads as REAL or FAKE news.
    Analyzes non-English text natively in its original language without requiring translation.
    Returns (result_dict, None) on success or (None, error_note) on failure.
    """
    api_key = get_groq_api_key()
    if not api_key:
        return None, "GROQ_API_KEY is not configured; showing local ML analysis only."

    lang_instruction = (
        f"The text appears to be in {language_label}. Analyze it natively in its original "
        "language without requiring pre-translation, and write your reasoning in English."
        if language_label and language_label != "English"
        else "Write your reasoning in clear, concise English."
    )

    prompt = (
        f"You are a fact-checking assistant specializing in {domain_label}. Analyze the text "
        "below and assess whether it reads as REAL (credible, plausible journalism) or FAKE "
        "(misinformation, fabricated, scam, or heavily misleading).\n\n"
        "Consider:\n"
        "- Internal consistency and plausibility\n"
        "- Specific, attributable details (names, dates, institutions) vs vague claims\n"
        "- Sensationalist, manipulative, panic-inducing, or scam phrasing\n"
        "- Consistency with well-established facts (do not claim to have checked live web sources)\n"
        "- Tone typical of reporting vs rumor, satire, or fabrication\n"
        f"- {lang_instruction}\n\n"
        f'Text to analyze:\n"""\n{text[:4000]}\n"""\n\n'
        'Respond with ONLY a JSON object in this exact format:\n'
        '{"label": "REAL" or "FAKE", "confidence": <float 0.0 to 1.0>, '
        '"reasoning": "<concise 1-2 sentence explanation>"}'
    )

    primary_model = get_groq_model()
    last_error_note = "AI reasoning service is temporarily unreachable; showing local ML analysis only."
    raw = None
    used_model = primary_model

    for model_name in _groq_model_candidates(primary_model):
        body = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 600,
            "response_format": {"type": "json_object"},
        }
        if "gpt-oss" in model_name.lower():
            body["reasoning_effort"] = "low"

        try:
            resp = requests.post(
                GROQ_API_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
                timeout=20,
            )
            if resp.status_code == 401:
                logger.warning("Groq API rejected credentials (401)")
                return None, "Groq API key was rejected (HTTP 401); showing local ML analysis only."
            if resp.status_code == 429:
                logger.warning("Groq API rate limited (429)")
                return None, "Groq API rate limit reached (HTTP 429); showing local ML analysis only."
            if resp.status_code in (400, 404):
                err_code = ""
                try:
                    err_obj = resp.json().get("error") or {}
                    err_code = str(err_obj.get("code") or err_obj.get("type") or "").strip()
                except ValueError:
                    pass
                logger.warning("Groq API %s for model %s (code=%s)", resp.status_code, model_name, err_code)
                if err_code in ("model_decommissioned", "model_not_found") or resp.status_code == 404:
                    last_error_note = f"Configured Groq model ({model_name}) is unavailable; showing local ML analysis only."
                    continue
                return None, f"AI reasoning request rejected (HTTP {resp.status_code}); showing local ML analysis only."

            resp.raise_for_status()
            payload = resp.json()
            content = payload["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Empty response from Groq.")
            raw = content
            used_model = model_name
            break
        except requests.exceptions.Timeout:
            logger.warning("Groq API request timed out during prediction (%s)", model_name)
            return None, "AI reasoning timed out; showing local ML analysis only."
        except requests.exceptions.RequestException as exc:
            logger.warning("Groq API request failed (%s): %s", model_name, exc)
            return None, "AI reasoning service is temporarily unreachable; showing local ML analysis only."
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            logger.warning("Unexpected Groq API payload (%s): %s", model_name, exc)
            return None, "AI reasoning returned an unreadable response; showing local ML analysis only."

    if raw is None:
        return None, last_error_note

    try:
        parsed = _parse_json_object(raw)
        label = str(parsed.get("label", "")).strip().upper()
        if label not in ("REAL", "FAKE"):
            raise ValueError(f"Invalid label: {label!r}")
        confidence = float(parsed["confidence"])
        if not math.isfinite(confidence):
            raise ValueError("Non-finite confidence score")
        confidence = max(0.0, min(1.0, confidence))
        reasoning = parsed.get("reasoning", "")
        reasoning = reasoning.strip() if isinstance(reasoning, str) else ""
        if not reasoning:
            reasoning = f"Groq LLM assessed the text as {label} with {confidence:.1%} confidence."
        real_prob = confidence if label == "REAL" else (1.0 - confidence)
        return {
            "label": label,
            "confidence": round(confidence, 4),
            "real_probability": round(real_prob, 4),
            "fake_probability": round(1.0 - real_prob, 4),
            "reasoning": reasoning,
            "model": used_model,
        }, None
    except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Could not parse Groq JSON verdict: %s", exc)
        return None, "AI reasoning response could not be parsed; showing local ML analysis only."


def analyze_article(text: str, title_hint: str = ""):
    """
    Multi-engine analysis combining:
    - Domain detection (sports, finance, crisis/conflict, general)
    - Native language detection & multilingual cues (no pre-translation required)
    - Optional Hugging Face transformer backend (e.g., mDeBERTa-v3 multilingual)
    - Bundled local TF-IDF + Logistic Regression model (used on English text)
    - Optional Groq LLM reasoning (native multilingual)
    - Optional Google Fact Check Tools API lookup
    Returns (response_dict, http_status).
    """
    language = detect_language(text)
    domain = detect_domain(text)
    cues = analyze_linguistic_cues(text, domain=str(domain["key"]))
    key_claims = extract_key_claims(text, max_claims=4)

    is_english = bool(language.get("is_english", True))
    lang_code = str(language.get("code", "en"))
    lang_label = str(language.get("label", "English"))

    ml_result = predict_news_ml(text) if is_english else None
    transformer_result, transformer_note = (
        transformer_engine.predict_transformer(text, language_label=lang_label)
        if transformer_engine.is_enabled()
        else (None, None)
    )
    llm_result, llm_note = predict_news_llm(
        text,
        language_label=lang_label,
        domain_label=str(domain["label"]),
    )

    # On non-English input, if neither native LLM nor native transformer ran,
    # still offer the local ML score clearly flagged as English-only fallback.
    if not is_english and not llm_result and not transformer_result:
        ml_result = predict_news_ml(text)

    fc_query = title_hint.strip() or (key_claims[0] if key_claims else text[:140])
    fact_checks, fact_check_note = lookup_fact_checks(fc_query, language_code=lang_code, max_results=4)

    words = len(text.split())
    chars = len(text)

    extra_fields = {
        "language": language,
        "domain": domain,
        "cues": cues,
        "key_claims": key_claims,
        "fact_checks": fact_checks,
        "fact_check_note": fact_check_note,
        "transformer_signal": (
            {
                "label": transformer_result["label"],
                "confidence": transformer_result["confidence"],
                "model": transformer_result["model"],
                "mode": transformer_result["mode"],
            }
            if transformer_result
            else None
        ),
        "transformer_note": transformer_note if transformer_engine.is_enabled() and not transformer_result else None,
        "word_count": words,
        "char_count": chars,
    }

    # Combine all active native signals transparently
    signals = []
    if llm_result:
        signals.append(("llm", 0.55, llm_result))
    if transformer_result:
        signals.append(("transformer", 0.45 if llm_result else 0.70, transformer_result))
    if ml_result and is_english:
        signals.append(("ml", 0.30 if (llm_result or transformer_result) else 1.0, ml_result))

    if signals:
        total_w = sum(w for _, w, _ in signals)
        combined_real = sum(w * s["real_probability"] for _, w, s in signals) / total_w
        label = "REAL" if combined_real >= 0.5 else "FAKE"
        confidence = combined_real if label == "REAL" else (1.0 - combined_real)
        unique_labels = {s["label"] for _, _, s in signals}
        agreement = len(unique_labels) == 1 if len(signals) > 1 else None

        names = [n for n, _, _ in signals]
        if len(signals) > 1:
            engine = "hybrid"
        elif names[0] == "transformer":
            engine = "transformer" if is_english else "transformer-multilingual"
        elif names[0] == "llm":
            engine = "llm" if is_english else "llm-multilingual"
        else:
            engine = "ml"

        primary = llm_result or transformer_result or ml_result
        reasoning = primary["reasoning"]
        if agreement is False:
            breakdown = ", ".join(
                f"{n.upper()}: {s['label']} ({s['confidence']:.1%})" for n, _, s in signals
            )
            reasoning += (
                f" Note: active engines disagreed ({breakdown}), so treat this result "
                "cautiously and cross-check primary sources."
            )

        return {
            "success": True,
            "label": label,
            "confidence": round(confidence, 4),
            "reasoning": reasoning,
            "engine": engine,
            "agreement": agreement,
            "ml_signal": (
                {
                    "label": ml_result["label"],
                    "confidence": ml_result["confidence"],
                    "real_probability": ml_result["real_probability"],
                    "fake_probability": ml_result["fake_probability"],
                }
                if ml_result
                else None
            ),
            "llm_signal": (
                {
                    "label": llm_result["label"],
                    "confidence": llm_result["confidence"],
                    "reasoning": llm_result["reasoning"],
                    "model": llm_result["model"],
                }
                if llm_result
                else None
            ),
            "top_terms": ml_result["top_terms"] if ml_result else [],
            "llm_note": llm_note if not llm_result else None,
            **extra_fields,
        }, 200

    # Non-English fallback if only English ML model is loaded
    if ml_result:
        return {
            "success": True,
            "label": ml_result["label"],
            "confidence": ml_result["confidence"],
            "reasoning": ml_result["reasoning"],
            "engine": "ml",
            "agreement": None,
            "ml_signal": {
                "label": ml_result["label"],
                "confidence": ml_result["confidence"],
                "real_probability": ml_result["real_probability"],
                "fake_probability": ml_result["fake_probability"],
            },
            "llm_signal": None,
            "top_terms": ml_result["top_terms"],
            "llm_note": llm_note,
            **extra_fields,
        }, 200

    return {
        "success": False,
        "error": llm_note or transformer_note or "Verification engines are currently unavailable. Check server logs.",
    }, 503


# ----------------------------
# SSRF-safe URL fetching & extraction
# ----------------------------
def _is_public_ip(ip_str: str) -> bool:
    addr = ipaddress.ip_address(ip_str)
    return not (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_public_url(url: str):
    """
    Validate that URL is http(s) with a public, resolvable host (mitigates SSRF).
    Returns (True, None) or (False, error_message).
    """
    try:
        parsed = urlparse(url)
    except ValueError:
        return False, "The URL format is invalid."

    if parsed.scheme not in ("http", "https"):
        return False, "Only http:// and https:// URLs are supported."
    if not parsed.hostname:
        return False, "Please provide a complete URL including a domain name."
    if parsed.username or parsed.password:
        return False, "URLs containing embedded credentials are not allowed."

    hostname = parsed.hostname.strip(".").lower()
    if hostname in ("localhost", "localhost.localdomain"):
        return False, "Local or private network URLs are not allowed."

    # Reject literal private/loopback IP addresses directly
    try:
        if not _is_public_ip(hostname):
            return False, "Local or private network URLs are not allowed."
        return True, None
    except ValueError:
        pass

    try:
        infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        return False, "Could not resolve that domain name. Check the URL and try again."

    if not infos:
        return False, "Could not resolve that domain name."

    for info in infos:
        ip_str = info[4][0]
        try:
            if not _is_public_ip(ip_str):
                return False, "Local or private network URLs are not allowed."
        except ValueError:
            return False, "Invalid destination address."

    return True, None


def _fetch_html_safely(url: str):
    """Fetch HTML while validating every redirect target and capping response bytes."""
    session = requests.Session()
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
        "Accept-Language": "en-US,en;q=0.9",
    }
    current_url = url

    for _ in range(MAX_REDIRECTS + 1):
        ok, err = validate_public_url(current_url)
        if not ok:
            return None, current_url, err

        try:
            resp = session.get(
                current_url,
                headers=headers,
                timeout=FETCH_TIMEOUT,
                allow_redirects=False,
                stream=True,
            )
        except requests.exceptions.Timeout:
            return None, current_url, "The website took too long to respond."
        except requests.exceptions.RequestException:
            return None, current_url, "Could not connect to that website."

        if resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location")
            resp.close()
            if not location:
                return None, current_url, "Website returned an invalid redirect."
            current_url = urljoin(current_url, location)
            continue

        if resp.status_code >= 400:
            code = resp.status_code
            resp.close()
            if code in (401, 403):
                return None, current_url, "This website blocked automated reading (paywall or bot protection). Try pasting the article text instead."
            if code == 404:
                return None, current_url, "Page not found (HTTP 404)."
            return None, current_url, f"The website returned HTTP {code}. Try pasting the article text instead."

        content_type = resp.headers.get("Content-Type", "").lower()
        if content_type and not any(t in content_type for t in ("text/html", "application/xhtml+xml", "text/plain")):
            resp.close()
            return None, current_url, "That link does not point to a readable web article."

        chunks = []
        total = 0
        try:
            for chunk in resp.iter_content(chunk_size=16_384):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_FETCH_BYTES:
                    break
                chunks.append(chunk)
        finally:
            resp.close()

        raw_bytes = b"".join(chunks)
        encoding = resp.encoding or "utf-8"
        try:
            html = raw_bytes.decode(encoding, errors="replace")
        except LookupError:
            html = raw_bytes.decode("utf-8", errors="replace")

        if "text/plain" in content_type:
            return {"plain_text": html}, current_url, None
        return {"html": html}, current_url, None

    return None, current_url, "Too many redirects while fetching that URL."


def extract_article_from_url(url: str):
    """Fetch safely once, then extract article content with newspaper3k + BeautifulSoup fallback."""
    fetched, final_url, err = _fetch_html_safely(url)
    if err or not fetched:
        return {"success": False, "error": err or "Could not fetch this URL."}

    if "plain_text" in fetched:
        text = normalize_text(fetched["plain_text"])
        if text:
            return {"success": True, "title": "", "text": text, "url": final_url}
        return {"success": False, "error": "No readable text found at that URL."}

    html = fetched["html"]

    # 1. Try newspaper3k on the already-fetched HTML (never re-fetches over the network)
    try:
        from newspaper import Article

        article = Article(final_url)
        article.set_html(html)
        article.parse()
        cleaned = normalize_text(article.text or "")
        if len(cleaned) >= 80:
            return {
                "success": True,
                "title": normalize_text(article.title or ""),
                "text": cleaned,
                "url": final_url,
            }
    except Exception:
        logger.debug("newspaper3k parse failed for %s; falling back to BeautifulSoup", final_url)

    # 2. BeautifulSoup fallback stripping boilerplate elements
    try:
        soup = BeautifulSoup(html, "html.parser")
        title = ""
        og_title = soup.find("meta", attrs={"property": "og:title"})
        if og_title and og_title.get("content"):
            title = normalize_text(og_title["content"])
        elif soup.title and soup.title.string:
            title = normalize_text(soup.title.string)

        for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "iframe", "svg"]):
            tag.decompose()

        container = soup.find("article") or soup.find("main") or soup.body or soup
        paragraphs = [
            normalize_text(p.get_text(" ", strip=True))
            for p in container.find_all("p")
        ]
        paragraphs = [p for p in paragraphs if len(p) >= 25]
        text = normalize_text(" ".join(paragraphs))

        if text:
            return {"success": True, "title": title, "text": text, "url": final_url}
        return {
            "success": False,
            "error": "No readable article text found on this page. It may require JavaScript — try pasting the text directly.",
        }
    except Exception:
        logger.exception("BeautifulSoup extraction failed for %s", final_url)
        return {"success": False, "error": "Could not parse readable text from this page."}


# ----------------------------
# Routes
# ----------------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/predict-text", methods=["POST"])
@limiter.limit(f"{PREDICT_TEXT_RATE_LIMIT} per minute")
def api_predict_text():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Request body must be valid JSON."}), 400

    raw_text = data.get("text")
    if not isinstance(raw_text, str):
        return jsonify({"success": False, "error": "The 'text' field must be a string."}), 400

    text = normalize_text(raw_text)
    if not text:
        return jsonify({
            "success": False,
            "error": "Please enter or paste some article text first.",
        }), 400

    if len(text) > MAX_TEXT_LENGTH:
        return jsonify({
            "success": False,
            "error": f"Text exceeds the {MAX_TEXT_LENGTH:,}-character limit. Please trim it and try again.",
        }), 400

    payload, status = analyze_article(text)
    return jsonify(payload), status


@app.route("/api/predict-url", methods=["POST"])
@limiter.limit(f"{PREDICT_URL_RATE_LIMIT} per minute")
def api_predict_url():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Request body must be valid JSON."}), 400

    raw_url = data.get("url")
    if not isinstance(raw_url, str):
        return jsonify({"success": False, "error": "The 'url' field must be a string."}), 400

    url = raw_url.strip()
    if not url:
        return jsonify({"success": False, "error": "Please enter a news article URL."}), 400

    result = extract_article_from_url(url)
    if not result["success"]:
        return jsonify({
            "success": False,
            "error": result.get("error", "Could not extract article text from this URL."),
        }), 422

    article_text = result["text"]
    payload, status = analyze_article(article_text, title_hint=result.get("title", ""))
    if status == 200:
        payload["title"] = result.get("title", "")
        payload["source_url"] = result.get("url", url)
        payload["extracted_text"] = article_text[:3000]
    return jsonify(payload), status


@app.route("/api/predict-media", methods=["POST"])
@limiter.limit("15 per minute")
def api_predict_media():
    """
    Analyze an uploaded photo, screenshot, or client-extracted video keyframes.
    Accepts JSON:
        {
            "media_kind": "photo" | "screenshot" | "video",
            "images": ["data:image/jpeg;base64,...", ...],  # 1 to 4 images/frames
            "caption": "Optional accompanying claim or context",
            "filename": "optional-name.png",
            "video_meta": { "duration": 18.4, "width": 1280, "height": 720, "bytes": 4200000 }
        }
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Request body must be valid JSON."}), 400

    raw_images = data.get("images")
    if not isinstance(raw_images, list) or len(raw_images) == 0:
        return jsonify({"success": False, "error": "Please upload a photo, screenshot, or video first."}), 400
    if len(raw_images) > media_analyzer.MAX_FRAMES:
        return jsonify({
            "success": False,
            "error": f"Too many frames submitted (max {media_analyzer.MAX_FRAMES})."
        }), 400

    media_kind = str(data.get("media_kind", "photo")).strip().lower()
    if media_kind not in ("photo", "screenshot", "video"):
        media_kind = "photo"

    raw_caption = data.get("caption")
    caption = normalize_text(raw_caption)[:4000] if isinstance(raw_caption, str) else ""
    filename = normalize_text(str(data.get("filename", "")))[:120]
    video_meta = data.get("video_meta") if isinstance(data.get("video_meta"), dict) else None

    decoded_meta = []
    valid_urls = []
    for data_url in raw_images:
        raw_bytes, mime, err = media_analyzer.decode_data_url(data_url)
        if err or raw_bytes is None:
            return jsonify({"success": False, "error": err or "Invalid image payload."}), 400
        decoded_meta.append(media_analyzer.inspect_image_metadata(raw_bytes, mime_type=mime or ""))
        valid_urls.append(data_url)

    primary_meta = decoded_meta[0]
    if media_kind == "photo" and primary_meta.get("likely_screenshot"):
        media_kind = "screenshot"

    vision_result, vision_note = media_analyzer.analyze_media_with_vision(
        valid_urls,
        media_kind=media_kind,
        caption=caption,
    )

    ocr_text = (vision_result or {}).get("ocr_text", "") if vision_result else ""
    combined_text = normalize_text(
        "\n\n".join(part for part in [caption, ocr_text] if part)
    )

    # Run our full text/domain/language/claims/fact-check pipeline when text is available
    if combined_text:
        payload, status = analyze_article(combined_text)
        if status != 200:
            payload = {
                "success": True,
                "label": (vision_result or {}).get("label", "UNCERTAIN"),
                "confidence": (vision_result or {}).get("confidence", 0.5),
                "reasoning": (vision_result or {}).get("reasoning", "") or (vision_note or ""),
                "engine": "vision" if vision_result else "media-metadata",
                "agreement": None,
                "ml_signal": None,
                "llm_signal": None,
                "top_terms": [],
                "llm_note": vision_note,
                "language": detect_language(combined_text),
                "domain": detect_domain(combined_text),
                "cues": analyze_linguistic_cues(combined_text),
                "key_claims": extract_key_claims(combined_text, max_claims=4),
                "fact_checks": [],
                "fact_check_note": None,
                "word_count": len(combined_text.split()),
                "char_count": len(combined_text),
            }
        elif vision_result:
            # Surface vision assessment alongside text engine signals cleanly
            payload["vision_signal"] = {
                "label": vision_result["label"],
                "confidence": vision_result["confidence"],
                "model": vision_result["model"],
                "visual_summary": vision_result["visual_summary"],
                "visual_flags": vision_result["visual_flags"],
            }
            if vision_result["label"] in ("REAL", "FAKE") and payload.get("engine") in ("ml", "hybrid", "llm", "llm-multilingual"):
                text_real = (
                    float(payload["confidence"])
                    if payload["label"] == "REAL"
                    else 1.0 - float(payload["confidence"])
                )
                vis_real = (
                    float(vision_result["confidence"])
                    if vision_result["label"] == "REAL"
                    else 1.0 - float(vision_result["confidence"])
                )
                blended = 0.55 * vis_real + 0.45 * text_real
                payload["label"] = "REAL" if blended >= 0.5 else "FAKE"
                payload["confidence"] = round(blended if payload["label"] == "REAL" else 1.0 - blended, 4)
                payload["engine"] = "vision-hybrid"
                if vision_result["reasoning"]:
                    payload["reasoning"] = vision_result["reasoning"]
    elif vision_result:
        payload = {
            "success": True,
            "label": vision_result["label"],
            "confidence": vision_result["confidence"],
            "reasoning": vision_result["reasoning"] or vision_result["visual_summary"],
            "engine": "vision",
            "agreement": None,
            "ml_signal": None,
            "llm_signal": None,
            "vision_signal": {
                "label": vision_result["label"],
                "confidence": vision_result["confidence"],
                "model": vision_result["model"],
                "visual_summary": vision_result["visual_summary"],
                "visual_flags": vision_result["visual_flags"],
            },
            "top_terms": [],
            "llm_note": None,
            "language": {"is_english": True, "code": "en", "label": "Visual", "note": None},
            "domain": {"key": "general", "label": "General Media", "score": 0},
            "cues": None,
            "key_claims": [],
            "fact_checks": [],
            "fact_check_note": None,
            "word_count": 0,
            "char_count": 0,
        }
    else:
        payload = {
            "success": True,
            "label": "UNCERTAIN",
            "confidence": 0.5,
            "reasoning": (
                vision_note
                or "No caption or readable text was found. Inspect the metadata flags below and try reverse image search or paste the accompanying claim."
            ),
            "engine": "media-metadata",
            "agreement": None,
            "ml_signal": None,
            "llm_signal": None,
            "top_terms": [],
            "llm_note": vision_note,
            "language": {"is_english": True, "code": "en", "label": "Media", "note": None},
            "domain": {"key": "general", "label": "General Media", "score": 0},
            "cues": None,
            "key_claims": [],
            "fact_checks": [],
            "fact_check_note": None,
            "word_count": 0,
            "char_count": 0,
        }

    payload["media"] = {
        "kind": media_kind,
        "filename": filename,
        "frame_count": len(valid_urls),
        "primary": primary_meta,
        "video_meta": {
            "duration": round(float(video_meta.get("duration", 0)), 1) if video_meta.get("duration") else None,
            "width": int(video_meta.get("width", 0)) if video_meta.get("width") else None,
            "height": int(video_meta.get("height", 0)) if video_meta.get("height") else None,
            "bytes": int(video_meta.get("bytes", 0)) if video_meta.get("bytes") else None,
        } if video_meta else None,
        "ocr_text": ocr_text,
        "visual_summary": (vision_result or {}).get("visual_summary", ""),
        "visual_flags": (vision_result or {}).get("visual_flags", []),
        "vision_note": vision_note if not vision_result else None,
    }
    payload["extracted_text"] = combined_text[:3000]
    return jsonify(payload), 200


@app.route("/api/feedback", methods=["POST"])
@limiter.limit("30 per minute")
def api_feedback():
    """Log user agreement/disagreement locally to gather future retraining cases."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Request body must be valid JSON."}), 400

    vote = data.get("vote")
    if vote not in ("agree", "disagree"):
        return jsonify({"success": False, "error": "Vote must be 'agree' or 'disagree'."}), 400

    predicted_label = str(data.get("label", "")).strip().upper()
    if predicted_label not in ("REAL", "FAKE"):
        return jsonify({"success": False, "error": "Label must be 'REAL' or 'FAKE'."}), 400

    try:
        confidence = float(data.get("confidence", 0.0))
        if not math.isfinite(confidence):
            confidence = 0.0
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    snippet = data.get("snippet", "")
    snippet = normalize_text(snippet)[:280] if isinstance(snippet, str) else ""
    note = data.get("note", "")
    note = normalize_text(note)[:400] if isinstance(note, str) else ""
    engine = str(data.get("engine", "")).strip().lower()[:20]

    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "vote": vote,
        "predicted_label": predicted_label,
        "confidence": round(confidence, 4),
        "engine": engine,
        "snippet": snippet,
        "note": note,
    }

    persisted = "log"
    line = json.dumps(record, ensure_ascii=False)
    for target_path, label in (
        (FEEDBACK_LOG_PATH, "disk"),
        (Path("/tmp/feedback_log.jsonl"), "temp"),
    ):
        try:
            with open(target_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            persisted = label
            break
        except OSError:
            continue

    if persisted != "disk":
        logger.info("FEEDBACK_EVENT %s", line)

    return jsonify({
        "success": True,
        "message": (
            "Feedback recorded locally. Thank you!"
            if persisted == "disk"
            else "Feedback received and logged. Thank you!"
        ),
        "persisted": persisted,
    })


@app.route("/health")
def health_check():
    """Health and engine readiness endpoint."""
    ml_ready = ml_model is not None and tfidf_vectorizer is not None
    groq_ready = bool(get_groq_api_key())
    fact_check_ready = bool(get_fact_check_api_key())
    if ml_ready and groq_ready:
        engine_mode = "hybrid"
    elif ml_ready:
        engine_mode = "ml"
    elif groq_ready:
        engine_mode = "llm"
    else:
        engine_mode = "unavailable"

    return jsonify({
        "status": "healthy" if engine_mode != "unavailable" else "degraded",
        "timestamp": time.time(),
        "version": "2.3.0",
        "ml_model_loaded": ml_ready,
        "groq_configured": groq_ready,
        "vision_configured": groq_ready,
        "vision_model": media_analyzer.get_vision_model() if groq_ready else None,
        "fact_check_configured": fact_check_ready,
        "transformer": transformer_engine.status(),
        "multilingual_native_ready": groq_ready or (transformer_engine.is_enabled() and transformer_engine.is_installed()),
        "domains_supported": ["general", "sports", "finance", "crisis"],
        "engine_mode": engine_mode,
        "model_name": get_groq_model() if groq_ready else None,
    })


if __name__ == "__main__":
    port = _env_int("PORT", 5000)
    app.run(debug=False, host="0.0.0.0", port=port)
