"""
transformer_engine.py — Optional Hugging Face transformer backend for Verascope.

Disabled by default so local startup remains instant and offline-friendly.
Enable by setting environment variable:
    VERASCOPE_USE_TRANSFORMER=true

Supports:
- Native multilingual zero-shot classification (default:
  `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`), covering 100+ languages including
  Hindi, Bengali, Tamil, Telugu, Marathi, Arabic, Spanish, French, German, and
  Chinese without pre-translation.
- Any fine-tuned binary text-classification model via `VERASCOPE_TRANSFORMER_MODEL`
  (e.g., a local checkpoint exported by `training/train_transformer.py`).
"""

import importlib.util
import logging
import os
from typing import Dict, Optional, Tuple

logger = logging.getLogger("verascope.transformer")

DEFAULT_MULTILINGUAL_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

_pipeline = None
_loaded_model_name: Optional[str] = None
_load_error: Optional[str] = None


def is_enabled() -> bool:
    return os.environ.get("VERASCOPE_USE_TRANSFORMER", "").strip().lower() in ("1", "true", "yes", "on")


def is_installed() -> bool:
    return importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None


def get_model_name() -> str:
    return os.environ.get("VERASCOPE_TRANSFORMER_MODEL", DEFAULT_MULTILINGUAL_MODEL).strip() or DEFAULT_MULTILINGUAL_MODEL


def get_mode() -> str:
    """'zero-shot' (multilingual NLI default) or 'classification' (fine-tuned binary checkpoint)."""
    raw = os.environ.get("VERASCOPE_TRANSFORMER_MODE", "").strip().lower()
    if raw in ("classification", "sequence-classification", "binary"):
        return "classification"
    if raw == "zero-shot":
        return "zero-shot"
    model = get_model_name().lower()
    if "mnli" in model or "xnli" in model or "nli" in model:
        return "zero-shot"
    return "classification"


def status() -> Dict[str, object]:
    return {
        "enabled": is_enabled(),
        "installed": is_installed(),
        "loaded": _pipeline is not None,
        "model": get_model_name() if is_enabled() else None,
        "mode": get_mode() if is_enabled() else None,
        "error": _load_error,
    }


def _ensure_loaded():
    global _pipeline, _loaded_model_name, _load_error
    if not is_enabled():
        return None, "Transformer engine is disabled (set VERASCOPE_USE_TRANSFORMER=true to enable)."
    if not is_installed():
        return None, "Transformer dependencies are not installed (pip install transformers torch sentencepiece)."

    target_model = get_model_name()
    if _pipeline is not None and _loaded_model_name == target_model:
        return _pipeline, None

    try:
        from transformers import pipeline

        task = "zero-shot-classification" if get_mode() == "zero-shot" else "text-classification"
        logger.info("Loading transformer model %s (%s)...", target_model, task)
        _pipeline = pipeline(task, model=target_model)
        _loaded_model_name = target_model
        _load_error = None
        return _pipeline, None
    except Exception as exc:
        _load_error = str(exc)
        logger.warning("Failed to load transformer model %s: %s", target_model, exc)
        return None, f"Could not load transformer model ({target_model})."


def predict_transformer(text: str, language_label: str = "English") -> Tuple[Optional[Dict[str, object]], Optional[str]]:
    """
    Classify text using the configured Hugging Face transformer pipeline.
    Returns (result_dict, None) or (None, note_string).
    """
    pipe, err = _ensure_loaded()
    if pipe is None:
        return None, err

    snippet = text[:1800].strip()
    if not snippet:
        return None, "Empty text."

    model_name = _loaded_model_name or get_model_name()
    mode = get_mode()

    try:
        if mode == "zero-shot":
            candidate_labels = [
                "credible factual news reporting",
                "misleading fabricated fake news or rumor",
            ]
            out = pipe(
                snippet,
                candidate_labels=candidate_labels,
                hypothesis_template="This text is {}.",
                multi_label=False,
            )
            scores = dict(zip(out["labels"], out["scores"]))
            real_prob = float(scores.get(candidate_labels[0], 0.5))
            fake_prob = float(scores.get(candidate_labels[1], 0.5))
            total = real_prob + fake_prob
            if total > 0:
                real_prob /= total
                fake_prob /= total
        else:
            out = pipe(snippet, truncation=True, max_length=512)
            row = out[0] if isinstance(out, list) else out
            raw_label = str(row.get("label", "")).upper()
            score = max(0.0, min(1.0, float(row.get("score", 0.5))))
            if any(k in raw_label for k in ("FAKE", "FALSE", "LABEL_0", "UNRELIABLE")):
                fake_prob = score
                real_prob = 1.0 - score
            else:
                real_prob = score
                fake_prob = 1.0 - score

        label = "REAL" if real_prob >= fake_prob else "FAKE"
        confidence = real_prob if label == "REAL" else fake_prob
        reasoning = (
            f"The transformer model ({model_name}) evaluated the text natively in {language_label} "
            f"and leaned {label} ({confidence:.1%})."
        )
        return {
            "label": label,
            "confidence": round(confidence, 4),
            "real_probability": round(real_prob, 4),
            "fake_probability": round(fake_prob, 4),
            "reasoning": reasoning,
            "model": model_name,
            "mode": mode,
        }, None
    except Exception as exc:
        logger.warning("Transformer inference failed: %s", exc)
        return None, "Transformer inference failed; using fallback engine."
