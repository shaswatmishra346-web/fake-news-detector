"""
analyzer.py — Transparent local linguistic analysis, domain classification
(sports, finance, crisis/conflict), native multilingual detection & cues,
claim extraction, and optional Google Fact Check Tools API lookup.

Every heuristic in this module is deterministic and inspectable offline.
"""

import logging
import os
import re
from typing import Dict, List, Optional, Tuple

import requests

logger = logging.getLogger("verascope.analyzer")

FACT_CHECK_API_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
PLACEHOLDER_KEY = "your_google_fact_check_api_key_here"

# High-frequency English stopwords for lightweight language detection
_ENGLISH_STOPWORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
    "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
    "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their", "what",
    "so", "up", "out", "if", "about", "who", "get", "which", "go", "me",
    "is", "are", "was", "were", "has", "had", "been", "said", "also", "after",
    "more", "than", "into", "over", "its", "new", "no", "can", "may", "two",
}

# Lightweight Latin-script language hints
_LATIN_LANG_HINTS = {
    "es": ("Spanish", {"el", "la", "los", "las", "que", "en", "para", "con", "por", "una", "del", "como", "más", "según", "pero"}),
    "fr": ("French", {"le", "la", "les", "des", "une", "est", "dans", "pour", "avec", "sur", "pas", "plus", "selon", "mais"}),
    "de": ("German", {"der", "die", "das", "und", "ist", "ein", "eine", "mit", "für", "von", "nicht", "auch", "nach", "laut"}),
    "pt": ("Portuguese", {"os", "as", "uma", "para", "com", "por", "não", "mais", "como", "pelo", "pela", "segundo", "mas"}),
}

# Non-Latin script ranges mapped to (ISO code, display label, regex)
_SCRIPT_RANGES = [
    ("hi", "Devanagari (Hindi/Marathi)", re.compile(r"[\u0900-\u097F]")),
    ("bn", "Bengali", re.compile(r"[\u0980-\u09FF]")),
    ("pa", "Gurmukhi (Punjabi)", re.compile(r"[\u0A00-\u0A7F]")),
    ("gu", "Gujarati", re.compile(r"[\u0A80-\u0AFF]")),
    ("ta", "Tamil", re.compile(r"[\u0B80-\u0BFF]")),
    ("te", "Telugu", re.compile(r"[\u0C00-\u0CFF]")),
    ("kn", "Kannada", re.compile(r"[\u0C80-\u0CFF]")),
    ("ml", "Malayalam", re.compile(r"[\u0D00-\u0D7F]")),
    ("ar", "Arabic/Urdu", re.compile(r"[\u0600-\u06FF]")),
    ("ru", "Cyrillic", re.compile(r"[\u0400-\u04FF]")),
    ("zh", "Chinese/CJK", re.compile(r"[\u4E00-\u9FFF]")),
    ("ja", "Japanese", re.compile(r"[\u3040-\u30FF]")),
    ("ko", "Korean", re.compile(r"[\uAC00-\uD7AF]")),
]

# General + multilingual sensationalism / urgency patterns
_SENSATIONAL_PATTERNS = [
    # English
    r"share\s+(?:this\s+)?(?:before|now|fast|urgently)",
    r"before\s+(?:it(?:'s| is)\s+)?(?:deleted|removed|banned|censored)",
    r"doctors\s+(?:hate|don'?t\s+want\s+you\s+to\s+know)",
    r"big\s+pharma",
    r"miracle\s+cure",
    r"secret\s+(?:cure|ingredient|formula|remedy|memo)",
    r"shocking\s+(?:news|breaking|truth|revelation|video)",
    r"breaking\s*!+",
    r"they\s+don'?t\s+want\s+you\s+to\s+know",
    r"mainstream\s+media\s+(?:won'?t|refuses|is\s+hiding)",
    r"100%\s+(?:proven|guaranteed|effective|cure)",
    r"overnight\s+(?:cure|results|weight\s+loss)",
    r"wake\s+up\s+(?:people|america|india|everyone)",
    r"forward\s+(?:this\s+)?to\s+(?:all|everyone|every\s+group)",
    r"you\s+won'?t\s+believe",
    r"exposed\s*!+",
    r"confirmed\s*!+\s*must\s+(?:read|watch|share)",
    # Hindi / Devanagari & Hinglish
    r"तुरंत\s+शेयर\s+करें",
    r"डिलीट\s+होने\s+से\s+पहले",
    r"सभी\s+ग्रुप\s+में\s+भेजें",
    r"वायरल\s+सच",
    r"ब्रेकिंग\s+न्यूज़",
    r"share\s+karo",
    r"delete\s+hone\s+se\s+pehle",
    r"sabhi\s+groups?\s+mein\s+bhejo",
    # Spanish / French quick cues
    r"comparte\s+antes\s+de\s+que",
    r"urgente\s*!+",
    r"partagez\s+avant\s+suppression",
]

# Domain keyword sets & domain-specific misinformation red-flag cues
_DOMAIN_KEYWORDS = {
    "sports": {
        "match", "tournament", "league", "stadium", "coach", "player", "goal", "wicket",
        "innings", "cricket", "football", "soccer", "nba", "nfl", "fifa", "ipl", "bcci",
        "olympics", "championship", "transfer", "striker", "captain", "referee", "medal",
        "series", "quarterfinal", "semifinal", "final", "score", "injury", "suspension",
        "quarterback", "tennis", "grand slam", "f1", "formula 1",
    },
    "finance": {
        "stock", "stocks", "market", "markets", "share", "shares", "earnings", "revenue",
        "profit", "loss", "dividend", "nasdaq", "nyse", "sensex", "nifty", "sebi", "sec",
        "federal reserve", "interest rate", "inflation", "gdp", "recession", "bond", "yield",
        "crypto", "bitcoin", "ethereum", "bank", "banks", "banking", "account", "accounts",
        "trading", "money", "returns", "fund", "funds", "ipo", "acquisition", "merger",
        "central bank", "rbi", "quarter", "fiscal", "investor", "investors", "valuation",
        "currency", "rupee", "dollar", "tariff", "economy", "economic", "loan", "debt",
    },
    "crisis": {
        "earthquake", "flood", "tsunami", "cyclone", "hurricane", "wildfire", "evacuation",
        "casualties", "airstrike", "ceasefire", "missile", "troops", "military", "border",
        "conflict", "war", "attack", "explosion", "lockdown", "curfew", "martial law",
        "emergency", "shelter", "aid", "refugees", "disaster", "rescue", "humanitarian",
        "alert", "outbreak", "pandemic", "quarantine", "missile strike", "mobilization",
        "hostage", "riot", "sanctions",
    },
}

_DOMAIN_RED_FLAGS = {
    "finance": [
        re.compile(r"guaranteed\s+(?:returns?|profit|gains?)", re.IGNORECASE),
        re.compile(r"double\s+your\s+money", re.IGNORECASE),
        re.compile(r"risk[-\s]?free\s+(?:investment|crypto|profit)", re.IGNORECASE),
        re.compile(r"free\s+(?:bitcoin|crypto|airdrop|giveaway)", re.IGNORECASE),
        re.compile(r"(?:10x|100x|1000x)\s+(?:returns?|gains?|overnight)", re.IGNORECASE),
        re.compile(r"secret\s+(?:trading|stock|crypto)\s+(?:tip|signal|insider)", re.IGNORECASE),
        re.compile(r"banks?\s+are\s+(?:freezing|collapsing|closing)\s+all\s+accounts", re.IGNORECASE),
    ],
    "sports": [
        re.compile(r"secretly\s+(?:signed|traded|fired|banned)", re.IGNORECASE),
        re.compile(r"banned\s+for\s+life\s+(?:over|for)", re.IGNORECASE),
        re.compile(r"leaked\s+(?:medical|doping|locker\s+room)\s+(?:report|video|audio)", re.IGNORECASE),
        re.compile(r"match\s+was\s+(?:100%\s+)?rigged\s+(?:proof|exposed)", re.IGNORECASE),
        re.compile(r"exclusive\s+insider\s+confirms\s+retire", re.IGNORECASE),
    ],
    "crisis": [
        re.compile(r"martial\s+law\s+(?:declared|imposed|tonight)", re.IGNORECASE),
        re.compile(r"border\s+(?:completely\s+)?sealed\s+overnight", re.IGNORECASE),
        re.compile(r"stockpile\s+(?:food|water|cash)\s+(?:immediately|now)", re.IGNORECASE),
        re.compile(r"old\s+(?:video|clip|photo)\s+(?:circulating|going\s+viral)", re.IGNORECASE),
        re.compile(r"government\s+(?:hiding|covering\s+up)\s+(?:deaths?|casualties|radiation)", re.IGNORECASE),
        re.compile(r"do\s+not\s+leave\s+(?:your\s+)?house\s+for\s+\d+\s+days", re.IGNORECASE),
    ],
}

_DOMAIN_LABELS = {
    "sports": "Sports",
    "finance": "Finance & Markets",
    "crisis": "Crisis & Conflict",
    "general": "General News",
}

_SENSATIONAL_RE = [re.compile(p, re.IGNORECASE) for p in _SENSATIONAL_PATTERNS]

_ATTRIBUTION_RE = re.compile(
    r"\b(?:said|told|according\s+to|reported|announced|confirmed|stated|spokesperson|"
    r"officials?|ministry|department|court|reuters|associated\s+press|afp|pti|ani|study|"
    r"researchers?|journal|university|published|survey|data\s+shows|filing|sec|sebi|"
    r"club\s+statement|federation|red\s+cross|united\s+nations|nato|pentagon|unhcr)\b",
    re.IGNORECASE,
)

_NUMBER_OR_DATE_RE = re.compile(
    r"\b(?:\d{1,3}(?:,\d{3})*(?:\.\d+)?%?|20\d{2}|19\d{2}|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"crore|lakh|billion|million|thousand|percent)\b",
    re.IGNORECASE,
)

_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_QUOTE_RE = re.compile(r'["“][^"”]{12,}["”]')


def detect_domain(text: str) -> Dict[str, object]:
    """Classify article text into sports, finance, crisis, or general."""
    lower = text.lower()
    words = set(re.findall(r"[a-z0-9]+", lower))
    scores: Dict[str, int] = {}

    for domain, keywords in _DOMAIN_KEYWORDS.items():
        score = 0
        for kw in keywords:
            if " " in kw:
                if kw in lower:
                    score += 2
            elif kw in words:
                score += 1
        scores[domain] = score

    best_domain = max(scores, key=scores.get)
    best_score = scores[best_domain]
    if best_score < 2:
        best_domain = "general"

    return {
        "key": best_domain,
        "label": _DOMAIN_LABELS[best_domain],
        "score": best_score,
    }


def detect_language(text: str) -> Dict[str, object]:
    """
    Detect language code, script label, and whether the text is English.
    Supports native detection across major Indian, Middle Eastern, East Asian,
    Cyrillic, and Western European languages.
    """
    non_space = re.sub(r"\s+", "", text)
    if not non_space:
        return {"is_english": True, "code": "en", "label": "Unknown", "note": None}

    total_chars = len(non_space)
    for code, script_name, pattern in _SCRIPT_RANGES:
        matches = len(pattern.findall(non_space))
        if matches >= 4 and (matches / total_chars) > 0.15:
            return {
                "is_english": False,
                "code": code,
                "label": script_name,
                "note": (
                    f"Detected {script_name} text. Native analysis uses Groq LLM or the optional "
                    "multilingual transformer (mDeBERTa-v3) when enabled; the bundled TF-IDF model "
                    "is English-only."
                ),
            }

    words = re.findall(r"[A-Za-zÀ-ÿ]+", text.lower())
    if len(words) >= 8:
        en_hits = sum(1 for w in words if w in _ENGLISH_STOPWORDS)
        en_ratio = en_hits / len(words)

        best_code, best_label, best_hits = None, None, 0
        for code, (label, stopwords) in _LATIN_LANG_HINTS.items():
            hits = sum(1 for w in words if w in stopwords)
            if hits > best_hits:
                best_code, best_label, best_hits = code, label, hits

        if best_code and best_hits >= 3 and (best_hits / len(words)) > en_ratio:
            return {
                "is_english": False,
                "code": best_code,
                "label": best_label,
                "note": (
                    f"Detected likely {best_label} text. Native analysis uses Groq LLM or the "
                    "optional multilingual transformer when enabled."
                ),
            }

        if len(words) >= 25 and en_ratio < 0.05:
            return {
                "is_english": False,
                "code": "und",
                "label": "Possibly non-English",
                "note": (
                    "Low proportion of common English words detected. For best accuracy on "
                    "non-English text, enable Groq LLM or the multilingual transformer engine."
                ),
            }

    return {"is_english": True, "code": "en", "label": "English", "note": None}


def analyze_linguistic_cues(text: str, domain: Optional[str] = None) -> Dict[str, object]:
    """
    Scan text for general, multilingual, and domain-specific sensationalism
    and journalistic attribution cues.
    """
    if domain is None:
        domain = str(detect_domain(text)["key"])

    words = re.findall(r"\b[A-Za-z0-9']+\b", text)
    word_count = max(1, len(words))

    matched_phrases: List[str] = []
    for regex in _SENSATIONAL_RE:
        for m in regex.finditer(text):
            phrase = m.group(0).strip()
            if phrase.lower() not in {p.lower() for p in matched_phrases}:
                matched_phrases.append(phrase)

    domain_flags: List[str] = []
    for regex in _DOMAIN_RED_FLAGS.get(domain, []):
        for m in regex.finditer(text):
            phrase = m.group(0).strip()
            if phrase.lower() not in {p.lower() for p in domain_flags}:
                domain_flags.append(phrase)
            if phrase.lower() not in {p.lower() for p in matched_phrases}:
                matched_phrases.append(phrase)

    allowed_acronyms = {
        "NASA", "NATO", "WHO", "UNESCO", "UNICEF", "COVID", "GDP", "RBI", "SEBI",
        "ISRO", "BBC", "CNN", "AFP", "PTI", "ANI", "USA", "UK", "EU", "UN",
        "FIFA", "BCCI", "IPL", "NYSE", "NASDAQ", "SEC", "UNHCR", "ICRC",
    }
    caps_words = [
        w for w in re.findall(r"\b[A-Z]{4,}\b", text)
        if w not in allowed_acronyms
    ]
    caps_ratio = len(caps_words) / word_count

    exclamations = text.count("!")
    multi_exclam = len(re.findall(r"!{2,}|\?!|!\?", text))
    attribution_matches = len(_ATTRIBUTION_RE.findall(text))
    quote_count = len(_QUOTE_RE.findall(text))
    link_count = len(_URL_RE.findall(text))

    flags: List[Dict[str, str]] = []
    score = 0

    if domain_flags:
        score += min(45, 25 * len(domain_flags))
        flags.append({
            "type": "warn",
            "label": f"{_DOMAIN_LABELS.get(domain, domain)} risk cue",
            "detail": ", ".join(f'"{p}"' for p in domain_flags[:3]),
        })

    general_only = [p for p in matched_phrases if p.lower() not in {d.lower() for d in domain_flags}]
    if general_only:
        score += min(55, 22 * len(general_only))
        flags.append({
            "type": "warn",
            "label": f"{len(general_only)} urgency/clickbait phrase{'s' if len(general_only) != 1 else ''}",
            "detail": ", ".join(f'"{p}"' for p in general_only[:4]),
        })

    if multi_exclam >= 1 or exclamations >= 4:
        score += min(25, 10 + 5 * multi_exclam + exclamations)
        flags.append({
            "type": "warn",
            "label": "Heavy exclamation usage",
            "detail": f"{exclamations} exclamation mark{'s' if exclamations != 1 else ''} detected.",
        })

    if len(caps_words) >= 2 and caps_ratio >= 0.04:
        score += min(20, int(caps_ratio * 200))
        sample_caps = ", ".join(dict.fromkeys(caps_words[:4]))
        flags.append({
            "type": "warn",
            "label": "Elevated ALL-CAPS emphasis",
            "detail": f"Words such as {sample_caps}.",
        })

    if attribution_matches >= 2:
        flags.append({
            "type": "good",
            "label": f"{attribution_matches} attribution cues",
            "detail": "Includes reporting verbs, titles, or named sources.",
        })
    elif word_count >= 25:
        score += 12
        flags.append({
            "type": "info",
            "label": "Low source attribution",
            "detail": "Few reporting verbs or named institutional attributions found.",
        })

    if quote_count >= 1:
        flags.append({
            "type": "good",
            "label": f"{quote_count} direct quote{'s' if quote_count != 1 else ''}",
            "detail": "Contains quoted statements that can be verified independently.",
        })

    if link_count >= 1:
        flags.append({
            "type": "info",
            "label": f"{link_count} inline link{'s' if link_count != 1 else ''}",
            "detail": "External links present — verify they point to primary sources.",
        })

    score = max(0, min(100, score))
    if score >= 50:
        level = "High"
    elif score >= 25:
        level = "Moderate"
    else:
        level = "Low"

    return {
        "sensational_score": score,
        "sensational_level": level,
        "matched_phrases": matched_phrases[:10],
        "domain_risk_phrases": domain_flags[:6],
        "exclamation_count": exclamations,
        "caps_word_count": len(caps_words),
        "attribution_count": attribution_matches,
        "quote_count": quote_count,
        "link_count": link_count,
        "flags": flags,
    }


def extract_key_claims(text: str, max_claims: int = 4) -> List[str]:
    """
    Pick up to `max_claims` concise, verifiable sentences across English and
    major Unicode punctuation (including Devanagari danda `।`).
    """
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    raw_sentences = re.split(r"(?<=[.!?।])\s+", cleaned)
    candidates: List[Tuple[int, int, str]] = []

    for idx, sent in enumerate(raw_sentences):
        s = sent.strip()
        if len(s) < 30 or len(s) > 260:
            continue
        score = 0
        if idx == 0:
            score += 2
        score += min(4, len(_NUMBER_OR_DATE_RE.findall(s)))
        score += min(3, len(_ATTRIBUTION_RE.findall(s)))
        if _QUOTE_RE.search(s):
            score += 2
        if re.search(r"\b(?:confirmed|canceled|cancelled|banned|announced|discovered|passed|arrested|killed|cured|causes?|signed|reported|declared|sealed)\b", s, re.IGNORECASE):
            score += 2
        if re.search(r"share\s+before|forward\s+this|click\s+here", s, re.IGNORECASE):
            score -= 3
        candidates.append((score, -idx, s))

    if not candidates:
        return [cleaned[:180]] if len(cleaned) >= 20 else []

    candidates.sort(reverse=True)
    selected: List[str] = []
    for _, _, sentence in candidates:
        if sentence not in selected:
            selected.append(sentence)
        if len(selected) >= max_claims:
            break
    return selected


def get_fact_check_api_key() -> str:
    key = os.environ.get("GOOGLE_FACT_CHECK_API_KEY", "").strip()
    if not key or key == PLACEHOLDER_KEY:
        return ""
    return key


def lookup_fact_checks(query: str, language_code: str = "en", max_results: int = 4) -> Tuple[List[Dict[str, str]], Optional[str]]:
    """
    Optional live lookup against Google Fact Check Tools API.
    Passes detected language code when supported so non-English claims match natively.
    """
    api_key = get_fact_check_api_key()
    if not api_key:
        return [], None

    q = re.sub(r"\s+", " ", query).strip()[:160]
    if len(q) < 10:
        return [], None

    params = {
        "query": q,
        "key": api_key,
        "pageSize": max_results,
    }
    if language_code and language_code != "und":
        params["languageCode"] = language_code

    try:
        resp = requests.get(FACT_CHECK_API_URL, params=params, timeout=6)
        if resp.status_code in (400, 403):
            logger.warning("Google Fact Check API rejected request (%s)", resp.status_code)
            return [], "Fact-check lookup key was rejected or quota exceeded."
        resp.raise_for_status()
        payload = resp.json()
    except requests.exceptions.Timeout:
        logger.warning("Google Fact Check API timed out")
        return [], "Live fact-check lookup timed out."
    except requests.exceptions.RequestException as exc:
        logger.warning("Google Fact Check API request error: %s", exc)
        return [], "Live fact-check database is temporarily unreachable."
    except ValueError:
        return [], "Received an unreadable response from the fact-check API."

    results: List[Dict[str, str]] = []
    for claim in payload.get("claims", [])[:max_results]:
        claim_text = str(claim.get("text", "")).strip()
        claimant = str(claim.get("claimant", "")).strip()
        reviews = claim.get("claimReview") or []
        if not reviews:
            continue
        review = reviews[0]
        publisher = review.get("publisher") or {}
        url = str(review.get("url", "")).strip()
        if not url.lower().startswith(("http://", "https://")):
            url = ""
        results.append({
            "claim_text": claim_text[:240],
            "claimant": claimant[:100],
            "publisher": str(publisher.get("name") or publisher.get("site") or "Fact-checker").strip(),
            "rating": str(review.get("textualRating", "Reviewed")).strip()[:60],
            "title": str(review.get("title", "")).strip()[:160],
            "url": url,
            "review_date": str(review.get("reviewDate", ""))[:10],
        })

    return results, None
