"""
media_analyzer.py — Photo, screenshot, and video-frame verification module.

Performs:
1. Safe image inspection (format, dimensions, SHA-256 fingerprint, EXIF metadata
   such as camera model, timestamp, editing software, and screenshot aspect cues).
2. Optional Groq Vision analysis (`meta-llama/llama-4-scout-17b-16e-instruct`,
   with fallback to `meta-llama/llama-4-maverick-17b-128e-instruct`) to transcribe
   text from screenshots/news cards and inspect visual context clues across up to
   4 images (e.g., extracted video keyframes).
3. Clean metadata-only fallback when Groq Vision is unavailable (never fabricates
   a deepfake/REAL verdict).
"""

import base64
import hashlib
import io
import json
import logging
import os
import re
from typing import Dict, List, Optional, Tuple

import requests

logger = logging.getLogger("verascope.media")

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_VISION_MODEL = "qwen/qwen3.8-27b"
FALLBACK_VISION_MODELS = ["meta-llama/llama-4-scout-17b-16e-instruct"]
PLACEHOLDER_KEY = "your_groq_api_key_here"

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/gif"}
MAX_FRAMES = 3
MAX_SINGLE_IMAGE_BYTES = 3_500_000  # 3.5 MB decoded cap per image

_EDITING_SOFTWARE_RE = re.compile(
    r"photoshop|canva|gimp|snapseed|lightroom|pixlr|picsart|midjourney|dall-?e|"
    r"stable\s*diffusion|firefly|photopea|facetune|capcut|after\s*effects|premiere",
    re.IGNORECASE,
)


def get_groq_api_key() -> str:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == PLACEHOLDER_KEY:
        return ""
    return key


def get_vision_model() -> str:
    return os.environ.get("GROQ_VISION_MODEL", DEFAULT_VISION_MODEL).strip() or DEFAULT_VISION_MODEL


def _vision_model_candidates(primary: str):
    seen = set()
    for name in [primary, *FALLBACK_VISION_MODELS]:
        if name and name not in seen:
            seen.add(name)
            yield name


def decode_data_url(data_url: str) -> Tuple[Optional[bytes], Optional[str], Optional[str]]:
    """
    Decode a `data:image/...;base64,...` string safely.
    Returns (raw_bytes, mime_type, error_message).
    """
    if not isinstance(data_url, str) or not data_url.startswith("data:"):
        return None, None, "Invalid image encoding."
    match = re.match(r"^data:([^;,]+);base64,(.+)$", data_url, flags=re.DOTALL | re.IGNORECASE)
    if not match:
        return None, None, "Image must be base64-encoded."
    mime = match.group(1).strip().lower()
    if mime == "image/jpg":
        mime = "image/jpeg"
    if mime not in ALLOWED_IMAGE_TYPES:
        return None, None, f"Unsupported image type ({mime}). Use PNG, JPEG, WebP, or GIF."
    try:
        raw = base64.b64decode(match.group(2), validate=False)
    except Exception:
        return None, None, "Could not decode image data."
    if not raw:
        return None, None, "Uploaded image is empty."
    if len(raw) > MAX_SINGLE_IMAGE_BYTES:
        return None, None, "Image is too large after compression (max 3.5 MB per image)."
    return raw, mime, None


def inspect_image_metadata(raw_bytes: bytes, mime_type: str = "") -> Dict[str, object]:
    """
    Extract safe technical metadata and EXIF indicators using Pillow (if installed).
    Never claims missing EXIF alone proves manipulation.
    """
    sha256_short = hashlib.sha256(raw_bytes).hexdigest()[:16]
    meta: Dict[str, object] = {
        "bytes": len(raw_bytes),
        "mime_type": mime_type or "image/unknown",
        "sha256_prefix": sha256_short,
        "width": None,
        "height": None,
        "format": None,
        "exif_present": False,
        "camera": None,
        "software": None,
        "captured_at": None,
        "gps_present": False,
        "likely_screenshot": False,
        "metadata_flags": [],
    }

    flags: List[Dict[str, str]] = []

    try:
        from PIL import ExifTags, Image

        with Image.open(io.BytesIO(raw_bytes)) as img:
            w, h = img.size
            meta["width"] = int(w)
            meta["height"] = int(h)
            meta["format"] = str(img.format or "").upper() or None

            # Check common phone/desktop screenshot aspect ratios
            if w > 0 and h > 0:
                ratio = h / w
                if (mime_type == "image/png" or img.format == "PNG") and (1.6 <= ratio <= 2.35 or 0.5 <= ratio <= 0.65):
                    meta["likely_screenshot"] = True

            exif = img.getexif() if hasattr(img, "getexif") else None
            if exif and len(exif) > 0:
                meta["exif_present"] = True
                tag_map = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}

                make = str(tag_map.get("Make", "")).strip()
                model = str(tag_map.get("Model", "")).strip()
                if make or model:
                    meta["camera"] = f"{make} {model}".strip()[:80]

                software = str(tag_map.get("Software", "")).strip()
                if software:
                    meta["software"] = software[:80]
                    if _EDITING_SOFTWARE_RE.search(software):
                        flags.append({
                            "type": "warn",
                            "label": "Editing software tag",
                            "detail": f'Metadata lists "{software}". This indicates editing/exporting, not necessarily fabrication.',
                        })
                    else:
                        flags.append({
                            "type": "info",
                            "label": "Software tag present",
                            "detail": software[:80],
                        })

                captured = str(tag_map.get("DateTimeOriginal") or tag_map.get("DateTime") or "").strip()
                if captured:
                    meta["captured_at"] = captured[:40]
                    flags.append({
                        "type": "info",
                        "label": "Capture timestamp",
                        "detail": captured[:40],
                    })

                if "GPSInfo" in tag_map:
                    meta["gps_present"] = True
            else:
                flags.append({
                    "type": "info",
                    "label": "No EXIF metadata",
                    "detail": "Common for screenshots and images downloaded from WhatsApp, X, or Instagram (metadata is stripped).",
                })
    except ImportError:
        flags.append({
            "type": "info",
            "label": "Basic file check",
            "detail": "Install Pillow for EXIF metadata inspection.",
        })
    except Exception as exc:
        logger.debug("Image metadata read warning: %s", exc)
        flags.append({
            "type": "info",
            "label": "Metadata unavailable",
            "detail": "Could not parse image EXIF headers.",
        })

    if meta["likely_screenshot"]:
        flags.append({
            "type": "info",
            "label": "Screenshot-like dimensions",
            "detail": f"{meta['width']}×{meta['height']} PNG matches typical phone or desktop capture ratios.",
        })

    meta["metadata_flags"] = flags
    return meta


def _parse_json_object(raw: str) -> dict:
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
    raise ValueError("Vision response did not contain a valid JSON object.")


def analyze_media_with_vision(
    data_urls: List[str],
    media_kind: str = "image",
    caption: str = "",
) -> Tuple[Optional[Dict[str, object]], Optional[str]]:
    """
    Send 1–4 images (photo, screenshot, or video keyframes) to Groq Vision.
    Returns (result_dict, None) or (None, note_string).
    """
    api_key = get_groq_api_key()
    if not api_key:
        return None, "GROQ_API_KEY is not configured; showing file metadata only (add a caption to run text verification)."

    kind_desc = {
        "video": "extracted keyframes from an uploaded video",
        "screenshot": "a screenshot (possibly a news card, tweet, headline, or forwarded message)",
        "photo": "an uploaded photograph",
    }.get(media_kind, "uploaded media")

    caption_line = f'\nUser-provided caption/context:\n"""\n{caption[:1500]}\n"""\n' if caption else ""

    instruction = (
        f"You are a media verification assistant inside Verascope. Inspect {kind_desc} carefully."
        f"{caption_line}\n"
        "Tasks:\n"
        "1. Transcribe ALL readable text visible in the image(s) (headlines, captions, usernames, chyrons, dates, WhatsApp text, in any language). Keep original language.\n"
        "2. Briefly describe what the visual(s) show.\n"
        "3. List concrete visible verification cues (e.g., missing source/date, cropped interface, sensational overlay text, visible watermarks, obvious meme/satire layout, inconsistent lighting/text artifacts, or clear official branding).\n"
        "4. Assess whether the claim/content reads as credible (`REAL`) or suspicious/misleading/fabricated (`FAKE`), or `UNCERTAIN` if it is an ordinary photo with no verifiable news claim. Do NOT claim cryptographic proof of deepfakes.\n\n"
        "Respond with ONLY a JSON object in this exact shape:\n"
        '{"ocr_text": "<transcribed text or empty string>", '
        '"visual_summary": "<1-2 sentence objective description>", '
        '"visual_flags": ["<short cue 1>", "<short cue 2>"], '
        '"label": "REAL" | "FAKE" | "UNCERTAIN", '
        '"confidence": <float 0.0 to 1.0>, '
        '"reasoning": "<concise 1-2 sentence assessment>"}'
    )

    content_parts: List[Dict[str, object]] = [{"type": "text", "text": instruction}]
    for url in data_urls[:MAX_FRAMES]:
        content_parts.append({"type": "image_url", "image_url": {"url": url}})

    primary = get_vision_model()
    last_note = "Vision analysis service is temporarily unreachable."

    for model_name in _vision_model_candidates(primary):
        body = {
            "model": model_name,
            "messages": [{"role": "user", "content": content_parts}],
            "temperature": 0.2,
            "max_tokens": 1100,
            "response_format": {"type": "json_object"},
        }
        if "qwen" in model_name.lower() or "gpt-oss" in model_name.lower():
            body["reasoning_effort"] = "low"

        try:
            resp = requests.post(
                GROQ_API_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
                timeout=30,
            )
            if resp.status_code == 401:
                logger.warning("Groq Vision rejected credentials (401)")
                return None, "Groq API key was rejected (HTTP 401); showing metadata only."
            if resp.status_code == 429:
                logger.warning("Groq Vision rate limited (429)")
                return None, "Groq API rate limit reached (HTTP 429); try again shortly."
            if resp.status_code in (400, 404):
                err_code = ""
                try:
                    err_obj = resp.json().get("error") or {}
                    err_code = str(err_obj.get("code") or err_obj.get("type") or "").strip()
                except ValueError:
                    pass
                logger.warning("Groq Vision %s for model %s (code=%s)", resp.status_code, model_name, err_code)
                if err_code in ("model_decommissioned", "model_not_found") or resp.status_code == 404:
                    last_note = f"Vision model ({model_name}) is unavailable."
                    continue
                return None, f"Vision analysis request rejected (HTTP {resp.status_code}); check image format/size."

            resp.raise_for_status()
            payload = resp.json()
            raw = payload["choices"][0]["message"]["content"]
            parsed = _parse_json_object(raw)

            label = str(parsed.get("label", "UNCERTAIN")).strip().upper()
            if label not in ("REAL", "FAKE", "UNCERTAIN"):
                label = "UNCERTAIN"
            try:
                conf = float(parsed.get("confidence", 0.5))
                if not (conf == conf):  # NaN check
                    conf = 0.5
            except (TypeError, ValueError):
                conf = 0.5
            conf = max(0.0, min(1.0, conf))

            ocr_text = str(parsed.get("ocr_text", "") or "").strip()[:5000]
            visual_summary = str(parsed.get("visual_summary", "") or "").strip()[:600]
            reasoning = str(parsed.get("reasoning", "") or "").strip()[:600]
            raw_flags = parsed.get("visual_flags")
            visual_flags = [
                str(f).strip()[:160]
                for f in (raw_flags if isinstance(raw_flags, list) else [])
                if str(f).strip()
            ][:6]

            return {
                "ocr_text": ocr_text,
                "visual_summary": visual_summary,
                "visual_flags": visual_flags,
                "label": label,
                "confidence": round(conf, 4),
                "reasoning": reasoning,
                "model": model_name,
            }, None
        except requests.exceptions.Timeout:
            logger.warning("Groq Vision timed out (%s)", model_name)
            return None, "Vision analysis timed out; try a smaller image or try again."
        except requests.exceptions.RequestException as exc:
            logger.warning("Groq Vision error (%s): %s", model_name, exc)
            return None, "Vision analysis service is temporarily unreachable."
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            logger.warning("Unexpected Groq Vision payload (%s): %s", model_name, exc)
            return None, "Vision analysis returned an unreadable response."

    return None, last_note
