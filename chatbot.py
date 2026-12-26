"""
chatbot.py — AI consultation module for the Verascope Fake News Detector.

Explains an already-made verdict (hybrid, local ML, or LLM) without predicting,
re-classifying, or overriding the verdict shown in the Verification Desk.
"""

import logging
import math
import os

import requests
from flask import Blueprint, jsonify, request

logger = logging.getLogger("verascope.chatbot")

chatbot_bp = Blueprint("chatbot", __name__)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
PLACEHOLDER_KEY = "your_groq_api_key_here"
MAX_MESSAGE_LENGTH = 2000
MAX_HISTORY_TURNS = 10
MAX_HISTORY_CONTENT = 1500

SYSTEM_PROMPT = """You are an AI assistant inside Verascope, a fake news detection tool.

You do NOT classify articles yourself. Verascope has already produced the verdict
provided below. Your job is to:
- Explain the existing verdict and confidence score clearly
- Summarize the analyzed article or claim when asked
- Point out general signs of misinformation or credible journalism
- Suggest concrete ways to independently verify the claims (lateral reading,
  checking primary sources, IFCN-certified fact-checkers like Alt News,
  Snopes, PolitiFact, Reuters Fact Check)
- Answer follow-up questions about the analyzed article

Hard rules:
- NEVER contradict, override, or silently replace the provided verdict.
- NEVER invent a new or different confidence score. Only cite the exact value given.
- Frame stylistic flags (sensational wording, vague attribution, wire-service phrasing)
  as possibilities and indicators, never as proof of truth or falsehood.
- Be honest about uncertainty and about the limits of automated text analysis.
- If the user asks about something unrelated to this article or media literacy,
  politely explain your scope and steer back to the analysis.
"""


def get_groq_api_key() -> str:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == PLACEHOLDER_KEY:
        return ""
    return key


DEFAULT_CHAT_MODEL = "openai/gpt-oss-20b"
FALLBACK_CHAT_MODELS = ["openai/gpt-oss-120b"]


def get_chat_model() -> str:
    return os.environ.get("GROQ_CHAT_MODEL", DEFAULT_CHAT_MODEL).strip() or DEFAULT_CHAT_MODEL


def _chat_model_candidates(primary: str):
    seen = set()
    for name in [primary, *FALLBACK_CHAT_MODELS]:
        if name and name not in seen:
            seen.add(name)
            yield name


def _engine_description(engine: str) -> str:
    mapping = {
        "hybrid": "hybrid (local TF-IDF + Logistic Regression model combined with Groq LLM reasoning)",
        "ml": "local TF-IDF + Logistic Regression classifier",
        "llm": "Groq LLM analysis",
    }
    return mapping.get(engine, "Verascope classifier")


def _build_messages(user_message, news_text, prediction, confidence, history=None, engine="", reasoning=""):
    """Assemble the message list sent to the Groq chat completions endpoint."""
    context_lines = [
        f"ARTICLE TEXT (may be truncated):\n{news_text[:3000]}",
        "",
        f"ENGINE USED: {_engine_description(engine)}",
        f"VERDICT: {prediction}",
        f"CONFIDENCE: {confidence:.2%}",
    ]
    if reasoning:
        context_lines.append(f"INITIAL ANALYSIS NOTE: {reasoning[:800]}")
    context_lines.append(
        "\nTreat the verdict and confidence above as fixed ground truth. "
        "Do not recompute or restate them differently."
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + "\n".join(context_lines)}]

    if isinstance(history, list):
        for turn in history[-MAX_HISTORY_TURNS:]:
            if not isinstance(turn, dict):
                continue
            role = turn.get("role")
            content = turn.get("content")
            if role not in ("user", "assistant") or not isinstance(content, str):
                continue
            trimmed = content.strip()[:MAX_HISTORY_CONTENT]
            if trimmed:
                messages.append({"role": role, "content": trimmed})

    messages.append({"role": "user", "content": user_message})
    return messages


@chatbot_bp.route("/api/chat", methods=["POST"])
def api_chat():
    """
    POST /api/chat

    Request JSON:
        {
            "user_message": str,              # required
            "news_text": str,                 # required — analyzed article text
            "prediction": "REAL" | "FAKE",    # required — existing verdict
            "confidence": float,              # required — 0.0 to 1.0
            "engine": str,                    # optional — "hybrid" | "ml" | "llm"
            "reasoning": str,                 # optional — initial verdict note
            "history": [                      # optional prior turns
                {"role": "user" | "assistant", "content": str}
            ]
        }
    """
    api_key = get_groq_api_key()
    if not api_key:
        return jsonify({
            "success": False,
            "error": "Follow-up chat needs a Groq API key. Add GROQ_API_KEY to your .env file and restart the server."
        }), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Request body must be valid JSON."}), 400

    raw_message = data.get("user_message")
    raw_news_text = data.get("news_text")
    raw_prediction = data.get("prediction")
    raw_engine = data.get("engine")
    raw_reasoning = data.get("reasoning")
    history = data.get("history") or []

    user_message = raw_message.strip() if isinstance(raw_message, str) else ""
    news_text = raw_news_text.strip() if isinstance(raw_news_text, str) else ""
    prediction = raw_prediction.strip().upper() if isinstance(raw_prediction, str) else ""
    engine = raw_engine.strip().lower() if isinstance(raw_engine, str) else ""
    reasoning = raw_reasoning.strip() if isinstance(raw_reasoning, str) else ""

    if not user_message:
        return jsonify({"success": False, "error": "Please enter a question first."}), 400

    if len(user_message) > MAX_MESSAGE_LENGTH:
        return jsonify({
            "success": False,
            "error": f"Question is too long (max {MAX_MESSAGE_LENGTH:,} characters)."
        }), 400

    if not news_text or prediction not in ("REAL", "FAKE"):
        return jsonify({
            "success": False,
            "error": "Missing article context. Run an analysis first, then ask follow-up questions."
        }), 400

    if not isinstance(history, list):
        return jsonify({"success": False, "error": "The 'history' field must be a list."}), 400

    try:
        confidence = float(data.get("confidence", 0.0))
        if not math.isfinite(confidence):
            confidence = 0.0
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    messages = _build_messages(
        user_message=user_message,
        news_text=news_text,
        prediction=prediction,
        confidence=confidence,
        history=history,
        engine=engine,
        reasoning=reasoning,
    )

    primary_model = get_chat_model()
    for model_name in _chat_model_candidates(primary_model):
        body = {
            "model": model_name,
            "messages": messages,
            "temperature": 0.4,
            "max_tokens": 900,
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
                logger.warning("Groq API rejected credentials for chat (401)")
                return jsonify({
                    "success": False,
                    "error": "The configured GROQ_API_KEY was rejected (HTTP 401). Check your key and restart."
                }), 502
            if resp.status_code == 429:
                logger.warning("Groq API rate limited chat (429)")
                return jsonify({
                    "success": False,
                    "error": "Groq API rate limit reached (HTTP 429). Wait a moment and try again."
                }), 429
            if resp.status_code in (400, 404):
                err_code = ""
                try:
                    err_obj = resp.json().get("error") or {}
                    err_code = str(err_obj.get("code") or err_obj.get("type") or "").strip()
                except ValueError:
                    pass
                logger.warning("Groq chat %s for model %s (code=%s)", resp.status_code, model_name, err_code)
                if err_code in ("model_decommissioned", "model_not_found") or resp.status_code == 404:
                    continue
                return jsonify({
                    "success": False,
                    "error": f"Assistant request was rejected (HTTP {resp.status_code})."
                }), 502

            resp.raise_for_status()
            payload = resp.json()
            reply = payload["choices"][0]["message"]["content"].strip()
            if not reply:
                raise ValueError("Empty reply")
            return jsonify({"success": True, "chatbot_reply": reply, "model": model_name})

        except requests.exceptions.Timeout:
            return jsonify({
                "success": False,
                "error": "The assistant took too long to respond. Please try again."
            }), 504
        except requests.exceptions.RequestException as exc:
            logger.warning("Groq chat request error (%s): %s", model_name, exc)
            return jsonify({
                "success": False,
                "error": "Could not reach the assistant service right now. Please try again."
            }), 502
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            logger.warning("Unexpected Groq chat payload (%s): %s", model_name, exc)
            return jsonify({
                "success": False,
                "error": "Unexpected response from the assistant service."
            }), 502

    return jsonify({
        "success": False,
        "error": f"Configured Groq chat model ({primary_model}) is unavailable. Update GROQ_CHAT_MODEL in your environment."
    }), 502
