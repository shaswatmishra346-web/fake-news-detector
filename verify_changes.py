#!/usr/bin/env python3
"""
Verification suite for Verascope backend fixes, hybrid ML engine,
SSRF protection, input validation, and chatbot guardrails.
"""

import os
import sys
import traceback

# Ensure tests run deterministically offline without calling Groq
os.environ["GROQ_API_KEY"] = ""


def _run_test(name, fn):
    try:
        fn()
        print(f"[PASS] {name}")
        return True
    except Exception as exc:
        print(f"[FAIL] {name}: {exc}")
        traceback.print_exc()
        return False


def test_app_and_assets():
    import app as vs

    assert vs.app is not None
    assert vs.limiter is not None
    assert vs.ml_model is not None, "Bundled ML model failed to load"
    assert vs.tfidf_vectorizer is not None, "Bundled TF-IDF vectorizer failed to load"


def test_home_and_static():
    import app as vs

    client = vs.app.test_client()
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "News Verification Desk" in body
    assert "/api/predict-text" in body
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"

    css = client.get("/static/css/styles.css")
    assert css.status_code == 200
    js = client.get("/static/js/app.js")
    assert js.status_code == 200


def test_health_endpoint():
    import app as vs

    client = vs.app.test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "healthy"
    assert data["ml_model_loaded"] is True
    assert data["groq_configured"] is False
    assert data["engine_mode"] == "ml"


def test_predict_text_ml_offline():
    import app as vs

    client = vs.app.test_client()

    # Credible Reuters-style text
    r_real = client.post(
        "/api/predict-text",
        json={
            "text": (
                "WASHINGTON (Reuters) - The Federal Reserve held interest rates steady "
                "on Wednesday following its policy meeting, officials said."
            )
        },
    )
    assert r_real.status_code == 200
    d_real = r_real.get_json()
    assert d_real["success"] is True
    assert d_real["label"] == "REAL"
    assert d_real["engine"] == "ml"
    assert 0.5 < d_real["confidence"] <= 1.0
    assert isinstance(d_real["top_terms"], list) and len(d_real["top_terms"]) > 0
    assert d_real["llm_note"] is not None

    # Sensational misinformation-style text
    r_fake = client.post(
        "/api/predict-text",
        json={
            "text": (
                "SHOCKING BREAKING!! Secret miracle cure doctors HATE cures cancer "
                "overnight in 3 days! Share before deleted!!"
            )
        },
    )
    assert r_fake.status_code == 200
    d_fake = r_fake.get_json()
    assert d_fake["success"] is True
    assert d_fake["label"] == "FAKE"
    assert d_fake["engine"] == "ml"


def test_predict_text_validation():
    import app as vs

    client = vs.app.test_client()
    for bad_payload in [
        {},
        {"text": ""},
        {"text": "   "},
        {"text": 12345},
        {"text": ["list"]},
    ]:
        resp = client.post("/api/predict-text", json=bad_payload)
        assert resp.status_code == 400, f"Expected 400 for {bad_payload}, got {resp.status_code}"
        assert resp.get_json()["success"] is False

    # Invalid JSON returns clean JSON 400
    resp_bad_json = client.post(
        "/api/predict-text", data="not json", content_type="application/json"
    )
    assert resp_bad_json.status_code == 400
    assert resp_bad_json.get_json()["success"] is False


def test_predict_url_ssrf_blocking():
    import app as vs

    client = vs.app.test_client()
    blocked_urls = [
        "file:///etc/passwd",
        "http://127.0.0.1:5000/health",
        "http://localhost/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
        "http://192.168.1.1/",
        "http://user:pass@example.com/",
    ]
    for url in blocked_urls:
        resp = client.post("/api/predict-url", json={"url": url})
        assert resp.status_code == 422, f"Expected 422 for {url}, got {resp.status_code}"
        data = resp.get_json()
        assert data["success"] is False
        assert data["error"]


def test_chat_guardrails():
    import app as vs

    client = vs.app.test_client()
    resp = client.post(
        "/api/chat",
        json={
            "user_message": "Why?",
            "news_text": "Some article",
            "prediction": "FAKE",
            "confidence": 0.8,
        },
    )
    assert resp.status_code == 503
    data = resp.get_json()
    assert data["success"] is False
    assert "GROQ_API_KEY" in data["error"]


def test_hybrid_blend_logic():
    """Verify hybrid blending math when Groq returns a valid JSON response."""
    import app as vs

    orig_llm = vs.predict_news_llm
    try:
        # Mock LLM agreeing with FAKE
        vs.predict_news_llm = lambda text, **kwargs: (
            {
                "label": "FAKE",
                "confidence": 0.90,
                "real_probability": 0.10,
                "fake_probability": 0.90,
                "reasoning": "Sensational claims without attribution.",
                "model": "mock-llm",
            },
            None,
        )
        res, status = vs.analyze_article(
            "SHOCKING BREAKING!! Secret miracle cure doctors HATE cures cancer overnight in 3 days! Share before deleted!!"
        )
        assert status == 200
        assert res["engine"] == "hybrid"
        assert res["agreement"] is True
        assert res["label"] == "FAKE"
        assert res["ml_signal"] is not None
        assert res["llm_signal"] is not None

        # Mock LLM disagreeing with Reuters ML sample
        vs.predict_news_llm = lambda text, **kwargs: (
            {
                "label": "FAKE",
                "confidence": 0.85,
                "real_probability": 0.15,
                "fake_probability": 0.85,
                "reasoning": "Mock disagreement test.",
                "model": "mock-llm",
            },
            None,
        )
        res2, status2 = vs.analyze_article(
            "WASHINGTON (Reuters) - The Federal Reserve held interest rates steady on Wednesday following its policy meeting, officials said."
        )
        assert status2 == 200
        assert res2["engine"] == "hybrid"
        assert res2["agreement"] is False
        assert "disagreed" in res2["reasoning"]
    finally:
        vs.predict_news_llm = orig_llm


def test_language_cues_and_claims():
    import analyzer

    # Non-English Devanagari script detection
    hi = analyzer.detect_language("यह एक महत्वपूर्ण समाचार है जो भारत में तेजी से फैल रहा है।")
    assert hi["is_english"] is False
    assert "Devanagari" in hi["label"]

    # English check
    en = analyzer.detect_language(
        "WASHINGTON (Reuters) - The Federal Reserve held its benchmark interest rate steady on Wednesday following its meeting."
    )
    assert en["is_english"] is True

    # Sensationalism cues on clickbait text
    cues_fake = analyzer.analyze_linguistic_cues(
        "SHOCKING BREAKING!! Secret miracle cure doctors HATE! Share before deleted!!"
    )
    assert cues_fake["sensational_score"] >= 50
    assert cues_fake["sensational_level"] == "High"
    assert len(cues_fake["matched_phrases"]) >= 2

    # Attribution cues on wire text
    cues_real = analyzer.analyze_linguistic_cues(
        'WASHINGTON (Reuters) - Officials said on Wednesday that the agency will publish new data. "We remain committed," the spokesperson told reporters.'
    )
    assert cues_real["sensational_level"] == "Low"
    assert cues_real["attribution_count"] >= 2
    assert cues_real["quote_count"] >= 1

    # Key claims extraction
    claims = analyzer.extract_key_claims(
        "WASHINGTON (Reuters) - The Federal Reserve held rates steady on Wednesday in Washington. "
        "Officials told reporters inflation fell to 2.8 percent in October."
    )
    assert len(claims) >= 1


def test_feedback_endpoint():
    import tempfile
    from pathlib import Path
    import app as vs

    client = vs.app.test_client()

    # Bad vote rejected
    bad = client.post("/api/feedback", json={"vote": "maybe", "label": "REAL"})
    assert bad.status_code == 400
    assert bad.get_json()["success"] is False

    orig_path = vs.FEEDBACK_LOG_PATH
    try:
        with tempfile.TemporaryDirectory() as tmp:
            vs.FEEDBACK_LOG_PATH = Path(tmp) / "feedback_test.jsonl"
            ok = client.post(
                "/api/feedback",
                json={
                    "vote": "agree",
                    "label": "REAL",
                    "confidence": 0.92,
                    "engine": "ml",
                    "snippet": "Test excerpt",
                },
            )
            assert ok.status_code == 200
            assert ok.get_json()["success"] is True
            lines = vs.FEEDBACK_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
            assert len(lines) == 1
    finally:
        vs.FEEDBACK_LOG_PATH = orig_path


def test_domains_multilingual_transformer_and_extension():
    import json
    from pathlib import Path
    import analyzer
    import transformer_engine

    # Sports, finance, and crisis domain classification + domain risk cues
    d_sports = analyzer.detect_domain(
        "The cricket board announced a 15-player squad for the overseas test series after the match."
    )
    assert d_sports["key"] == "sports"

    d_finance = analyzer.detect_domain(
        "Secret crypto trading tip promises guaranteed returns and double your money before banks freeze accounts."
    )
    assert d_finance["key"] == "finance"
    c_finance = analyzer.analyze_linguistic_cues(
        "Secret crypto trading tip promises guaranteed returns and double your money!",
        domain="finance",
    )
    assert len(c_finance["domain_risk_phrases"]) >= 1

    d_crisis = analyzer.detect_domain(
        "Emergency shelters opened ahead of the cyclone evacuation while rescue teams responded to flooding."
    )
    assert d_crisis["key"] == "crisis"

    # Native Latin-script multilingual detection (Spanish) & Hindi urgency phrase cue
    es = analyzer.detect_language(
        "El gobierno anunció una nueva política económica para el próximo año según el ministerio."
    )
    assert es["is_english"] is False
    assert es["code"] == "es"

    c_hi = analyzer.analyze_linguistic_cues("यह खबर तुरंत शेयर करें और डिलीट होने से पहले देखें!")
    assert len(c_hi["matched_phrases"]) >= 1

    # Transformer module status is safely inspectable even when disabled
    tr_status = transformer_engine.status()
    assert "enabled" in tr_status and "installed" in tr_status

    # Verify training starter dataset and Manifest V3 extension files exist and parse cleanly
    root = Path(__file__).resolve().parent
    seed_lines = [l for l in (root / "training" / "domain_seed_data.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(seed_lines) >= 30

    manifest = json.loads((root / "extension" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    for size in ("16", "48", "128"):
        assert (root / "extension" / manifest["icons"][size]).exists()


def test_groq_model_fallback_and_readonly_feedback():
    import os
    from unittest.mock import MagicMock, patch
    from pathlib import Path
    import app as vs

    # 1. Verify read-only primary feedback path falls back cleanly (HTTP 200, never 500)
    client = vs.app.test_client()
    orig_open = open

    def mock_open(path, *args, **kwargs):
        if str(path) == str(vs.FEEDBACK_LOG_PATH):
            raise OSError(30, "Read-only file system")
        return orig_open(path, *args, **kwargs)

    with patch("builtins.open", side_effect=mock_open):
        resp = client.post(
            "/api/feedback",
            json={"vote": "agree", "label": "REAL", "confidence": 0.9, "engine": "ml", "snippet": "ro test"},
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["success"] is True
        assert data["persisted"] in ("temp", "log")

    # 2. Verify deprecated Groq model (404 / model_decommissioned) falls back to active model
    decomm_resp = MagicMock()
    decomm_resp.status_code = 404
    decomm_resp.json.return_value = {"error": {"code": "model_decommissioned"}}

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.raise_for_status.return_value = None
    ok_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": '{"label": "REAL", "confidence": 0.88, "reasoning": "Fallback model succeeded."}'
                }
            }
        ]
    }

    with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_key", "GROQ_MODEL": "llama-3.3-70b-versatile"}):
        with patch("app.requests.post", side_effect=[decomm_resp, ok_resp]) as mocked_post:
            res, err = vs.predict_news_llm("Reuters reports officials held rates steady.")
            assert err is None
            assert res is not None
            assert res["label"] == "REAL"
            assert res["model"] == "openai/gpt-oss-20b"
            assert mocked_post.call_count == 2


def test_predict_media_endpoint():
    import base64
    import io
    from unittest.mock import patch
    from PIL import Image
    import app as vs

    client = vs.app.test_client()

    # Empty payload rejected cleanly
    empty = client.post("/api/predict-media", json={})
    assert empty.status_code == 400
    assert empty.get_json()["success"] is False

    # Unsupported MIME type rejected
    bad = client.post("/api/predict-media", json={"images": ["data:image/svg+xml;base64,PHN2Zz4="]})
    assert bad.status_code == 400
    assert bad.get_json()["success"] is False

    # Create a real in-memory PNG screenshot
    buf = io.BytesIO()
    Image.new("RGB", (360, 640), color=(245, 243, 238)).save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    # 1. Offline mode with caption runs full text pipeline + metadata
    res_off = client.post(
        "/api/predict-media",
        json={
            "media_kind": "screenshot",
            "images": [data_url],
            "filename": "screenshot_test.png",
            "caption": "SHOCKING BREAKING!! Secret miracle cure doctors HATE! Share before deleted!!",
        },
    )
    assert res_off.status_code == 200
    d_off = res_off.get_json()
    assert d_off["success"] is True
    assert d_off["label"] == "FAKE"
    assert d_off["media"]["primary"]["width"] == 360
    assert d_off["media"]["primary"]["height"] == 640
    assert d_off["media"]["primary"]["likely_screenshot"] is True

    # 2. Mocked Groq Vision OCR + video multi-frame check
    mock_vision = (
        {
            "ocr_text": "WASHINGTON (Reuters) - Officials confirmed the policy meeting concluded on Wednesday.",
            "visual_summary": "News dispatch screenshot showing a clean headline layout.",
            "visual_flags": ["Clear wire-service attribution"],
            "label": "REAL",
            "confidence": 0.91,
            "reasoning": "Shows attributable wire-style reporting with consistent formatting.",
            "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        },
        None,
    )
    with patch("app.media_analyzer.analyze_media_with_vision", return_value=mock_vision):
        res_vid = client.post(
            "/api/predict-media",
            json={
                "media_kind": "video",
                "images": [data_url, data_url],
                "filename": "clip.mp4",
                "video_meta": {"duration": 14.5, "width": 1280, "height": 720, "bytes": 4200000},
            },
        )
    assert res_vid.status_code == 200
    d_vid = res_vid.get_json()
    assert d_vid["success"] is True
    assert d_vid["engine"] == "vision-hybrid"
    assert d_vid["label"] == "REAL"
    assert d_vid["media"]["frame_count"] == 2
    assert d_vid["media"]["video_meta"]["duration"] == 14.5
    assert "Reuters" in d_vid["media"]["ocr_text"]


def test_no_fake_real_fallback_when_both_unavailable():
    import app as vs

    orig_ml = vs.predict_news_ml
    orig_llm = vs.predict_news_llm
    try:
        vs.predict_news_ml = lambda text: None
        vs.predict_news_llm = lambda text, **kwargs: (None, "Service unavailable.")
        res, status = vs.analyze_article("Test claim")
        assert status == 503
        assert res["success"] is False
        assert "label" not in res
    finally:
        vs.predict_news_ml = orig_ml
        vs.predict_news_llm = orig_llm


def main():
    print("=" * 52)
    print("VERASCOPE Verification Suite")
    print("=" * 52)

    tests = [
        ("App & ML artifact loading", test_app_and_assets),
        ("Home page, headers & static assets", test_home_and_static),
        ("Health endpoint", test_health_endpoint),
        ("Predict text (offline ML)", test_predict_text_ml_offline),
        ("Predict text input validation", test_predict_text_validation),
        ("Predict URL SSRF blocking", test_predict_url_ssrf_blocking),
        ("Chatbot missing-key guardrail", test_chat_guardrails),
        ("Hybrid ML + LLM blend & disagreement", test_hybrid_blend_logic),
        ("Language detection, cues & claims", test_language_cues_and_claims),
        ("Domains, multilingual, transformer & extension", test_domains_multilingual_transformer_and_extension),
        ("Feedback endpoint & local log", test_feedback_endpoint),
        ("Groq model fallback & read-only feedback", test_groq_model_fallback_and_readonly_feedback),
        ("Media upload, metadata & vision-hybrid", test_predict_media_endpoint),
        ("No fabricated REAL/50% fallback", test_no_fake_real_fallback_when_both_unavailable),
    ]

    passed = sum(_run_test(name, fn) for name, fn in tests)
    total = len(tests)
    print("=" * 52)
    print(f"Results: {passed}/{total} tests passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
