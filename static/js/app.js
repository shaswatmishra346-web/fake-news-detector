(function () {
    "use strict";

    const HISTORY_KEY = "verascope_history_v2";
    const MAX_HISTORY_ITEMS = 25;

    const SAMPLES = {
        wire:
            "WASHINGTON (Reuters) - The Federal Reserve held its benchmark interest rate steady on Wednesday following its two-day policy meeting, officials said. Chair Jerome Powell told reporters that policymakers want to see additional evidence that inflation is easing sustainably before adjusting borrowing costs further. The central bank updated its quarterly projections and scheduled its next meeting for six weeks later.",
        finance:
            "SHOCKING BREAKING!! Secret trading tip guarantees 1000x returns overnight! Send your crypto now for a free bitcoin giveaway and double your money risk-free before banks freeze all accounts!! Forward this to every group now!!",
        crisis:
            "URGENT!! Martial law declared tonight across the country!! Border completely sealed overnight! Stockpile food and cash immediately — old video circulating proves emergency helicopters are active! Share before deleted!!",
        sports:
            "The national cricket board announced a 15-player squad for next month's overseas test series after the selection committee met on Thursday, naming two uncapped fast bowlers. Team physicians cleared the starting midfielder to resume full training after rehabilitation.",
        clickbait:
            "SHOCKING BREAKING!! Scientists HATE this ONE secret kitchen ingredient that doctors are hiding from you! Drink this mixture every morning to cure cancer, reverse aging, and lose 30 pounds in just 3 days!! Share this urgent post before big pharma deletes it from the internet!!"
    };

    const API_DOCS = {
        "predict-text": {
            desc: "Classify raw article text or a headline using the hybrid engine, plus language, cues, key claims, and optional fact-check matches.",
            curl:
                'curl -X POST http://localhost:5000/api/predict-text \\\n  -H "Content-Type: application/json" \\\n  -d \'{"text": "Reuters reports the central bank held rates steady on Wednesday."}\'',
            request:
                '{\n  "text": "Full article text or headline..."\n}',
            response:
                '{\n  "success": true,\n  "label": "REAL",\n  "confidence": 0.987,\n  "engine": "ml",\n  "top_terms": [{ "term": "reuters", "direction": "REAL", "weight": 2.41 }],\n  "language": { "is_english": true, "label": "English", "note": null },\n  "cues": { "sensational_score": 0, "sensational_level": "Low", "flags": [] },\n  "key_claims": ["..."],\n  "fact_checks": []\n}'
        },
        "predict-url": {
            desc: "Safely fetch a public http(s) article URL, extract readable text, and return the full verification dossier plus preview.",
            curl:
                'curl -X POST http://localhost:5000/api/predict-url \\\n  -H "Content-Type: application/json" \\\n  -d \'{"url": "https://www.reuters.com/world/"}\'',
            request:
                '{\n  "url": "https://example.com/news/article"\n}',
            response:
                '{\n  "success": true,\n  "label": "REAL",\n  "confidence": 0.87,\n  "engine": "ml",\n  "title": "Extracted article headline",\n  "source_url": "https://example.com/news/article",\n  "extracted_text": "First 3,000 characters...",\n  "cues": { "sensational_score": 0, "sensational_level": "Low" },\n  "key_claims": ["..."]\n}'
        },
        "predict-media": {
            desc: "Inspect an uploaded photo, screenshot, or up to 4 extracted video keyframes (EXIF/metadata + Groq Vision OCR/cues + text verification).",
            curl:
                'curl -X POST http://localhost:5000/api/predict-media \\\n  -H "Content-Type: application/json" \\\n  -d \'{"media_kind": "screenshot", "images": ["data:image/jpeg;base64,..."], "caption": "Optional claim"}\'',
            request:
                '{\n  "media_kind": "photo" | "screenshot" | "video",\n  "images": ["data:image/jpeg;base64,..."],\n  "caption": "Optional accompanying claim...",\n  "filename": "screenshot.png"\n}',
            response:
                '{\n  "success": true,\n  "label": "FAKE",\n  "confidence": 0.82,\n  "engine": "vision-hybrid",\n  "media": {\n    "kind": "screenshot",\n    "ocr_text": "...",\n    "visual_summary": "...",\n    "visual_flags": ["..."],\n    "primary": { "width": 1080, "height": 1920, "exif_present": false }\n  }\n}'
        },
        chat: {
            desc: "Ask follow-up questions about an already-computed verdict. Requires GROQ_API_KEY on the server.",
            curl:
                'curl -X POST http://localhost:5000/api/chat \\\n  -H "Content-Type: application/json" \\\n  -d \'{"user_message": "How can I verify this?", "news_text": "...", "prediction": "FAKE", "confidence": 0.83}\'',
            request:
                '{\n  "user_message": "How can I verify this?",\n  "news_text": "Analyzed article text...",\n  "prediction": "FAKE",\n  "confidence": 0.83,\n  "engine": "ml",\n  "history": []\n}',
            response:
                '{\n  "success": true,\n  "chatbot_reply": "To verify this claim independently..."\n}'
        },
        feedback: {
            desc: "Record local user agreement/disagreement on a verdict to build a dataset of edge cases for retraining.",
            curl:
                'curl -X POST http://localhost:5000/api/feedback \\\n  -H "Content-Type: application/json" \\\n  -d \'{"vote": "disagree", "label": "REAL", "confidence": 0.61, "engine": "ml", "snippet": "..."}\'',
            request:
                '{\n  "vote": "agree" | "disagree",\n  "label": "REAL" | "FAKE",\n  "confidence": 0.61,\n  "engine": "ml",\n  "snippet": "Optional short excerpt..."\n}',
            response:
                '{\n  "success": true,\n  "message": "Feedback recorded locally. Thank you!"\n}'
        },
        health: {
            desc: "Inspect live server health, local ML artifact status, Groq LLM status, and Fact Check API readiness.",
            curl: "curl http://localhost:5000/health",
            request: "(No request body required)",
            response:
                '{\n  "status": "healthy",\n  "version": "2.1.0",\n  "ml_model_loaded": true,\n  "groq_configured": false,\n  "fact_check_configured": false,\n  "engine_mode": "ml",\n  "model_name": null\n}'
        }
    };

    const state = {
        mode: "text",
        groqConfigured: false,
        lastAnalysis: null,
        chatHistory: [],
        activeEndpoint: "predict-text",
        history: loadHistory(),
        historyFilter: "ALL",
        historyQuery: "",
        isAnalyzing: false,
        isChatting: false,
        media: null
    };

    const el = {
        menuBtn: document.getElementById("menu-btn"),
        mobileNav: document.getElementById("mobile-nav"),
        iconMenuOpen: document.getElementById("icon-menu-open"),
        iconMenuClose: document.getElementById("icon-menu-close"),

        statusPill: document.getElementById("engine-status"),
        statusText: document.getElementById("engine-status-text"),

        tabText: document.getElementById("tab-text"),
        tabUrl: document.getElementById("tab-url"),
        tabMedia: document.getElementById("tab-media"),
        panelText: document.getElementById("panel-text"),
        panelUrl: document.getElementById("panel-url"),
        panelMedia: document.getElementById("panel-media"),
        textInput: document.getElementById("claim-text-input"),
        urlInput: document.getElementById("claim-url-input"),
        mediaDropzone: document.getElementById("media-dropzone"),
        mediaFileInput: document.getElementById("media-file-input"),
        mediaPreviewWrap: document.getElementById("media-preview-wrap"),
        mediaFileName: document.getElementById("media-file-name"),
        mediaFileMeta: document.getElementById("media-file-meta"),
        mediaThumbGrid: document.getElementById("media-thumb-grid"),
        mediaRemoveBtn: document.getElementById("media-remove-btn"),
        mediaCaptionInput: document.getElementById("media-caption-input"),
        textCounter: document.getElementById("text-counter"),
        clearInputBtn: document.getElementById("clear-input-btn"),

        verifyForm: document.getElementById("verify-form"),
        analyzeBtn: document.getElementById("analyze-btn"),
        analyzeBtnLabel: document.getElementById("analyze-btn-label"),
        analyzeIcon: document.getElementById("analyze-icon"),

        errorBox: document.getElementById("error-box"),
        errorText: document.getElementById("error-text"),
        loadingBox: document.getElementById("loading-box"),
        loadingCaption: document.getElementById("loading-caption"),
        emptyState: document.getElementById("empty-state"),
        verdictBox: document.getElementById("verdict-box"),

        verdictBadge: document.getElementById("verdict-badge"),
        verdictConfidence: document.getElementById("verdict-confidence"),
        verdictDomainBadge: document.getElementById("verdict-domain-badge"),
        verdictLangBadge: document.getElementById("verdict-lang-badge"),
        verdictEngineBadge: document.getElementById("verdict-engine-badge"),
        verdictCaseId: document.getElementById("verdict-case-id"),
        probFakeLabel: document.getElementById("prob-fake-label"),
        probRealLabel: document.getElementById("prob-real-label"),
        balanceFakeFill: document.getElementById("balance-fake-fill"),
        balanceRealFill: document.getElementById("balance-real-fill"),
        verdictNotice: document.getElementById("verdict-notice"),
        verdictNoticeText: document.getElementById("verdict-notice-text"),
        verdictReasoning: document.getElementById("verdict-reasoning"),

        copyReportBtn: document.getElementById("copy-report-btn"),
        downloadReportBtn: document.getElementById("download-report-btn"),
        printReportBtn: document.getElementById("print-report-btn"),

        signalGrid: document.getElementById("signal-grid"),
        signalMl: document.getElementById("signal-ml"),
        signalMlVerdict: document.getElementById("signal-ml-verdict"),
        signalMlDetail: document.getElementById("signal-ml-detail"),
        signalLlm: document.getElementById("signal-llm"),
        signalLlmVerdict: document.getElementById("signal-llm-verdict"),
        signalLlmDetail: document.getElementById("signal-llm-detail"),
        signalTransformer: document.getElementById("signal-transformer"),
        signalTransformerVerdict: document.getElementById("signal-transformer-verdict"),
        signalTransformerDetail: document.getElementById("signal-transformer-detail"),
        signalVision: document.getElementById("signal-vision"),
        signalVisionVerdict: document.getElementById("signal-vision-verdict"),
        signalVisionDetail: document.getElementById("signal-vision-detail"),

        mediaEvidenceBlock: document.getElementById("media-evidence-block"),
        mediaKindBadge: document.getElementById("media-kind-badge"),
        mediaVisualSummary: document.getElementById("media-visual-summary"),
        mediaMetaGrid: document.getElementById("media-meta-grid"),
        mediaFlagsList: document.getElementById("media-flags-list"),
        mediaOcrWrap: document.getElementById("media-ocr-wrap"),
        mediaOcrText: document.getElementById("media-ocr-text"),

        termsBlock: document.getElementById("terms-block"),
        termsList: document.getElementById("terms-list"),

        cuesBlock: document.getElementById("cues-block"),
        sensationalBadge: document.getElementById("sensational-badge"),
        cuesList: document.getElementById("cues-list"),

        highlightPanel: document.getElementById("highlight-panel"),
        highlightedText: document.getElementById("highlighted-text"),

        factChecksBlock: document.getElementById("fact-checks-block"),
        factChecksList: document.getElementById("fact-checks-list"),

        claimsBlock: document.getElementById("claims-block"),
        claimsList: document.getElementById("claims-list"),

        fbAgreeBtn: document.getElementById("fb-agree-btn"),
        fbDisagreeBtn: document.getElementById("fb-disagree-btn"),
        feedbackStatus: document.getElementById("feedback-status"),

        sourcePreview: document.getElementById("source-preview"),
        sourceWordCount: document.getElementById("source-word-count"),
        sourceTitle: document.getElementById("source-title"),
        sourceLink: document.getElementById("source-link"),
        sourceSnippet: document.getElementById("source-snippet"),

        chatMessages: document.getElementById("chat-messages"),
        chatForm: document.getElementById("chat-form"),
        botInput: document.getElementById("bot-input"),
        botSendBtn: document.getElementById("bot-send-btn"),
        clearChatBtn: document.getElementById("clear-chat-btn"),
        chatHint: document.getElementById("chat-hint"),

        historyControls: document.getElementById("history-controls"),
        historySearch: document.getElementById("history-search"),
        historyList: document.getElementById("history-list"),
        historyEmpty: document.getElementById("history-empty"),
        clearHistoryBtn: document.getElementById("clear-history-btn"),

        apiDesc: document.getElementById("api-desc"),
        apiRequestCode: document.getElementById("api-request-code"),
        apiResponseCode: document.getElementById("api-response-code"),
        copyCurlBtn: document.getElementById("copy-curl-btn")
    };

    function formatPct(value) {
        const num = Number(value);
        if (!Number.isFinite(num)) return "—";
        return `${(Math.max(0, Math.min(1, num)) * 100).toFixed(1)}%`;
    }

    function engineLabel(engine) {
        if (engine === "vision-hybrid") return "Vision + Text hybrid";
        if (engine === "vision") return "Vision review";
        if (engine === "media-metadata") return "Metadata only";
        if (engine === "hybrid") return "Hybrid engine";
        if (engine === "transformer-multilingual") return "Transformer (native)";
        if (engine === "transformer") return "Transformer";
        if (engine === "llm-multilingual") return "Groq LLM (native)";
        if (engine === "llm") return "Groq LLM only";
        return "Local ML only";
    }

    function formatBytes(bytes) {
        const num = Number(bytes) || 0;
        if (num < 1024) return `${num} B`;
        if (num < 1024 * 1024) return `${(num / 1024).toFixed(1)} KB`;
        return `${(num / (1024 * 1024)).toFixed(2)} MB`;
    }

    function badgeClassFor(label) {
        if (label === "REAL") return "is-real";
        if (label === "FAKE") return "is-fake";
        return "is-uncertain";
    }

    function escapeRegex(str) {
        return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    }

    function safeJsonResponse(response) {
        return response.text().then((text) => {
            try {
                return JSON.parse(text);
            } catch {
                return {
                    success: false,
                    error: response.ok
                        ? "Received an unexpected response from the server."
                        : `Server returned HTTP ${response.status}. Please try again.`
                };
            }
        });
    }

    function loadHistory() {
        try {
            const raw = localStorage.getItem(HISTORY_KEY);
            if (!raw) return [];
            const parsed = JSON.parse(raw);
            return Array.isArray(parsed) ? parsed.slice(0, MAX_HISTORY_ITEMS) : [];
        } catch {
            return [];
        }
    }

    function saveHistory() {
        try {
            localStorage.setItem(HISTORY_KEY, JSON.stringify(state.history.slice(0, MAX_HISTORY_ITEMS)));
        } catch {
            // Storage may be unavailable in strict private mode
        }
    }

    function makeCaseId() {
        const now = new Date();
        const hh = String(now.getHours()).padStart(2, "0");
        const mm = String(now.getMinutes()).padStart(2, "0");
        const rand = Math.random().toString(36).slice(2, 5).toUpperCase();
        return `VS-${hh}${mm}-${rand}`;
    }

    // Build Markdown verification dossier for export/copy
    function buildMarkdownReport(entry) {
        const { id, timestamp, text, data } = entry;
        const lines = [
            `# Verascope Verification Dossier — ${id}`,
            "",
            `- **Verdict:** ${data.label} (${formatPct(data.confidence)})`,
            `- **Engine:** ${engineLabel(data.engine)}`,
            `- **Checked at:** ${new Date(timestamp).toLocaleString()}`,
        ];
        if (data.source_url) {
            lines.push(`- **Source URL:** ${data.source_url}`);
        }
        if (data.language && data.language.label) {
            lines.push(`- **Detected language:** ${data.language.label}`);
        }
        if (data.cues) {
            lines.push(`- **Sensationalism cue level:** ${data.cues.sensational_level} (${data.cues.sensational_score}/100)`);
        }
        lines.push("", "## Analysis Summary", data.reasoning || "—");

        if (Array.isArray(data.top_terms) && data.top_terms.length > 0) {
            lines.push("", "## Top Lexical Signals");
            lines.push(data.top_terms.map((t) => `- \`${t.term}\` (${t.direction})`).join("\n"));
        }

        if (Array.isArray(data.key_claims) && data.key_claims.length > 0) {
            lines.push("", "## Key Claims to Cross-Check");
            lines.push(data.key_claims.map((c) => `- ${c}`).join("\n"));
        }

        if (Array.isArray(data.fact_checks) && data.fact_checks.length > 0) {
            lines.push("", "## Published Fact-Checks");
            data.fact_checks.forEach((fc) => {
                lines.push(`- **${fc.publisher}** (${fc.rating}): ${fc.claim_text} ${fc.url ? `[Read](${fc.url})` : ""}`);
            });
        }

        lines.push("", "## Analyzed Text Excerpt", text.slice(0, 1500));
        lines.push("", "---", "*Generated by Verascope. Automated scoring is a first-pass aid, not proof of truth or falsehood.*");
        return lines.join("\n");
    }

    // Safely highlight matched phrases & TF-IDF terms using DOM text nodes (zero XSS)
    function renderHighlightedText(text, topTerms, matchedPhrases) {
        el.highlightedText.textContent = "";
        const sample = (text || "").slice(0, 2200);
        if (!sample) return;

        const matchers = [];
        if (Array.isArray(matchedPhrases)) {
            matchedPhrases.forEach((p) => {
                if (typeof p === "string" && p.trim().length >= 3) {
                    matchers.push({ pattern: escapeRegex(p.trim()), cls: "hl-warn", priority: 3 });
                }
            });
        }
        if (Array.isArray(topTerms)) {
            topTerms.forEach((t) => {
                if (t && typeof t.term === "string" && t.term.trim().length >= 2) {
                    matchers.push({
                        pattern: `\\b${escapeRegex(t.term.trim())}\\b`,
                        cls: t.direction === "REAL" ? "hl-real" : "hl-fake",
                        priority: 2
                    });
                }
            });
        }

        if (matchers.length === 0) {
            el.highlightedText.textContent = sample;
            return;
        }

        // Longest patterns first so urgency phrases match cleanly before single words
        matchers.sort((a, b) => b.priority - a.priority || b.pattern.length - a.pattern.length);
        const combined = new RegExp(`(${matchers.map((m) => m.pattern).join("|")})`, "gi");

        const phraseSet = new Set((matchedPhrases || []).map((p) => p.toLowerCase()));
        const termMap = new Map();
        (topTerms || []).forEach((t) => {
            if (t && t.term) termMap.set(t.term.toLowerCase(), t.direction === "REAL" ? "hl-real" : "hl-fake");
        });

        const frag = document.createDocumentFragment();
        let lastIndex = 0;
        let match;
        while ((match = combined.exec(sample)) !== null) {
            if (match.index > lastIndex) {
                frag.appendChild(document.createTextNode(sample.slice(lastIndex, match.index)));
            }
            const token = match[0];
            const lower = token.toLowerCase();
            let cls = termMap.get(lower) || "hl-warn";
            if (phraseSet.has(lower)) cls = "hl-warn";

            const mark = document.createElement("mark");
            mark.className = cls;
            mark.textContent = token;
            frag.appendChild(mark);
            lastIndex = combined.lastIndex;
        }
        if (lastIndex < sample.length) {
            frag.appendChild(document.createTextNode(sample.slice(lastIndex)));
        }
        el.highlightedText.appendChild(frag);
    }

    // Mobile menu (use toggleAttribute for SVGElement compatibility)
    function setMobileMenu(open) {
        el.mobileNav.hidden = !open;
        el.iconMenuOpen.toggleAttribute("hidden", open);
        el.iconMenuClose.toggleAttribute("hidden", !open);
        el.menuBtn.setAttribute("aria-expanded", String(open));
        el.menuBtn.setAttribute("aria-label", open ? "Close navigation menu" : "Open navigation menu");
    }

    el.menuBtn.addEventListener("click", () => {
        setMobileMenu(el.mobileNav.hidden);
    });

    el.mobileNav.querySelectorAll("a").forEach((link) => {
        link.addEventListener("click", () => setMobileMenu(false));
    });

    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && !el.mobileNav.hidden) {
            setMobileMenu(false);
        }
    });

    // Live health check
    async function checkHealth() {
        try {
            const res = await fetch("/health", { cache: "no-store" });
            const data = await safeJsonResponse(res);
            state.groqConfigured = Boolean(data.groq_configured);

            el.statusPill.classList.remove("status-loading", "status-hybrid", "status-ml", "status-llm", "status-down");

            if (data.engine_mode === "hybrid") {
                el.statusPill.classList.add("status-hybrid");
                el.statusText.textContent = data.fact_check_configured ? "Hybrid + Fact-Check" : "ML + AI ready";
                el.statusPill.title = "Local TF-IDF model and Groq LLM are both active.";
            } else if (data.engine_mode === "ml") {
                el.statusPill.classList.add("status-ml");
                el.statusText.textContent = "Local ML ready";
                el.statusPill.title = "Offline mode: local TF-IDF classifier active. Set GROQ_API_KEY for AI reasoning and chat.";
            } else if (data.engine_mode === "llm") {
                el.statusPill.classList.add("status-llm");
                el.statusText.textContent = "AI ready";
                el.statusPill.title = "Groq LLM active (local ML model not loaded).";
            } else {
                el.statusPill.classList.add("status-down");
                el.statusText.textContent = "Engine unavailable";
                el.statusPill.title = "Neither local ML model nor Groq API key is ready.";
            }

            updateChatHint();
        } catch {
            el.statusPill.classList.remove("status-loading", "status-hybrid", "status-ml", "status-llm");
            el.statusPill.classList.add("status-down");
            el.statusText.textContent = "Offline";
        }
    }

    function updateChatHint() {
        if (!state.groqConfigured) {
            el.chatHint.hidden = false;
            el.chatHint.textContent = "Follow-up chat requires GROQ_API_KEY in .env. Verdict scoring works offline with the local ML model.";
        } else {
            el.chatHint.hidden = true;
            el.chatHint.textContent = "";
        }
    }

    // Tabs (text / url / media)
    const TAB_ORDER = ["text", "url", "media"];
    function switchMode(mode) {
        state.mode = mode;
        const map = {
            text: [el.tabText, el.panelText],
            url: [el.tabUrl, el.panelUrl],
            media: [el.tabMedia, el.panelMedia]
        };
        TAB_ORDER.forEach((key) => {
            const [tab, panel] = map[key];
            const active = key === mode;
            tab.classList.toggle("is-active", active);
            tab.setAttribute("aria-selected", String(active));
            tab.tabIndex = active ? 0 : -1;
            panel.hidden = !active;
        });
        updateClearVisibility();
    }

    el.tabText.addEventListener("click", () => switchMode("text"));
    el.tabUrl.addEventListener("click", () => switchMode("url"));
    el.tabMedia.addEventListener("click", () => switchMode("media"));

    [el.tabText, el.tabUrl, el.tabMedia].forEach((tab) => {
        tab.addEventListener("keydown", (e) => {
            if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
                e.preventDefault();
                const idx = TAB_ORDER.indexOf(state.mode);
                const nextIdx = e.key === "ArrowRight"
                    ? (idx + 1) % TAB_ORDER.length
                    : (idx - 1 + TAB_ORDER.length) % TAB_ORDER.length;
                const next = TAB_ORDER[nextIdx];
                switchMode(next);
                (next === "text" ? el.tabText : next === "url" ? el.tabUrl : el.tabMedia).focus();
            }
        });
    });

    function updateClearVisibility() {
        let hasValue = false;
        if (state.mode === "text") hasValue = el.textInput.value.length > 0;
        else if (state.mode === "url") hasValue = el.urlInput.value.length > 0;
        else hasValue = Boolean(state.media) || el.mediaCaptionInput.value.length > 0;
        el.clearInputBtn.hidden = !hasValue;
    }

    function updateCounter() {
        const val = el.textInput.value;
        const trimmed = val.trim();
        const words = trimmed ? trimmed.split(/\s+/).length : 0;
        const chars = val.length;
        el.textCounter.textContent = `${words.toLocaleString()} ${words === 1 ? "word" : "words"} · ${chars.toLocaleString()} / 50,000 chars`;
        updateClearVisibility();
    }

    function clearMediaSelection() {
        state.media = null;
        el.mediaFileInput.value = "";
        el.mediaPreviewWrap.hidden = true;
        el.mediaThumbGrid.innerHTML = "";
        el.mediaFileName.textContent = "";
        el.mediaFileMeta.textContent = "";
        el.mediaDropzone.hidden = false;
        updateClearVisibility();
    }

    function compressImageFile(file) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onerror = () => reject(new Error("Could not read that image file."));
            reader.onload = () => {
                const img = new Image();
                img.onerror = () => reject(new Error("Unsupported or corrupted image file."));
                img.onload = () => {
                    const maxDim = 1400;
                    let w = img.naturalWidth || img.width;
                    let h = img.naturalHeight || img.height;
                    if (w > maxDim || h > maxDim) {
                        const scale = maxDim / Math.max(w, h);
                        w = Math.round(w * scale);
                        h = Math.round(h * scale);
                    }
                    const canvas = document.createElement("canvas");
                    canvas.width = w;
                    canvas.height = h;
                    const ctx = canvas.getContext("2d");
                    ctx.drawImage(img, 0, 0, w, h);
                    // Preserve PNG for small crisp screenshots when under 1.2 MB, else JPEG
                    const isPng = file.type === "image/png" && file.size < 1_200_000;
                    const dataUrl = isPng && w === img.naturalWidth && h === img.naturalHeight
                        ? reader.result
                        : canvas.toDataURL("image/jpeg", 0.86);
                    resolve({ dataUrl, width: img.naturalWidth, height: img.naturalHeight });
                };
                img.src = reader.result;
            };
            reader.readAsDataURL(file);
        });
    }

    function extractVideoFrames(file) {
        return new Promise((resolve, reject) => {
            const objectUrl = URL.createObjectURL(file);
            const video = document.createElement("video");
            video.muted = true;
            video.playsInline = true;
            video.preload = "metadata";
            video.src = objectUrl;

            const cleanup = () => URL.revokeObjectURL(objectUrl);

            video.onerror = () => {
                cleanup();
                reject(new Error("Could not decode that video format in your browser. Try MP4 or WebM."));
            };

            video.onloadedmetadata = async () => {
                const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 1;
                const width = video.videoWidth || 640;
                const height = video.videoHeight || 360;
                const maxDim = 960;
                const scale = Math.min(1, maxDim / Math.max(width, height));
                const cw = Math.max(1, Math.round(width * scale));
                const ch = Math.max(1, Math.round(height * scale));
                const canvas = document.createElement("canvas");
                canvas.width = cw;
                canvas.height = ch;
                const ctx = canvas.getContext("2d");

                const fractions = duration < 1.5 ? [0.2, 0.7] : [0.1, 0.35, 0.65, 0.9];
                const frames = [];

                const seekTo = (time) => new Promise((resSeek) => {
                    const onSeeked = () => {
                        video.removeEventListener("seeked", onSeeked);
                        resSeek();
                    };
                    video.addEventListener("seeked", onSeeked);
                    video.currentTime = Math.min(Math.max(0.05, time), Math.max(0.05, duration - 0.05));
                });

                try {
                    for (const frac of fractions) {
                        await seekTo(duration * frac);
                        ctx.drawImage(video, 0, 0, cw, ch);
                        frames.push(canvas.toDataURL("image/jpeg", 0.78));
                    }
                    cleanup();
                    resolve({ frames, duration, width, height });
                } catch (err) {
                    cleanup();
                    reject(err);
                }
            };
        });
    }

    async function handleMediaFile(file) {
        if (!file) return;
        hideError();
        switchMode("media");

        const isVideo = file.type.startsWith("video/") || /\.(mp4|webm|mov)$/i.test(file.name);
        const isImage = file.type.startsWith("image/") || /\.(png|jpe?g|webp|gif)$/i.test(file.name);

        if (!isVideo && !isImage) {
            showError("Unsupported file type. Upload a PNG, JPG, WebP, GIF, MP4, WebM, or MOV file.");
            return;
        }

        el.mediaDropzone.hidden = true;
        el.mediaPreviewWrap.hidden = false;
        el.mediaFileName.textContent = file.name;
        el.mediaFileMeta.textContent = isVideo ? "Extracting keyframes…" : "Preparing image…";
        el.mediaThumbGrid.innerHTML = "";

        try {
            if (isImage) {
                const { dataUrl, width, height } = await compressImageFile(file);
                const ratio = height / Math.max(1, width);
                const likelyScreenshot = file.type === "image/png" && (ratio >= 1.5 || /screen|shot|capture|img_/i.test(file.name));
                state.media = {
                    media_kind: likelyScreenshot ? "screenshot" : "photo",
                    images: [dataUrl],
                    filename: file.name,
                    video_meta: null
                };
                const img = document.createElement("img");
                img.src = dataUrl;
                img.alt = "Uploaded image preview";
                img.className = "media-thumb media-thumb-single";
                el.mediaThumbGrid.appendChild(img);
                el.mediaFileMeta.textContent = `${likelyScreenshot ? "Screenshot" : "Photo"} · ${width}×${height} · ${formatBytes(file.size)}`;
            } else {
                const { frames, duration, width, height } = await extractVideoFrames(file);
                state.media = {
                    media_kind: "video",
                    images: frames,
                    filename: file.name,
                    video_meta: { duration, width, height, bytes: file.size }
                };
                frames.forEach((src, i) => {
                    const img = document.createElement("img");
                    img.src = src;
                    img.alt = `Extracted video frame ${i + 1}`;
                    img.className = "media-thumb";
                    el.mediaThumbGrid.appendChild(img);
                });
                el.mediaFileMeta.textContent = `Video · ${duration.toFixed(1)}s · ${width}×${height} · ${frames.length} keyframes extracted`;
            }
            updateClearVisibility();
        } catch (err) {
            clearMediaSelection();
            showError(err.message || "Could not prepare that media file.");
        }
    }

    el.mediaDropzone.addEventListener("click", () => el.mediaFileInput.click());
    el.mediaDropzone.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            el.mediaFileInput.click();
        }
    });
    el.mediaFileInput.addEventListener("change", () => {
        if (el.mediaFileInput.files && el.mediaFileInput.files[0]) {
            handleMediaFile(el.mediaFileInput.files[0]);
        }
    });
    ["dragenter", "dragover"].forEach((evt) => {
        el.mediaDropzone.addEventListener(evt, (e) => {
            e.preventDefault();
            el.mediaDropzone.classList.add("is-dragover");
        });
    });
    ["dragleave", "drop"].forEach((evt) => {
        el.mediaDropzone.addEventListener(evt, (e) => {
            e.preventDefault();
            el.mediaDropzone.classList.remove("is-dragover");
        });
    });
    el.mediaDropzone.addEventListener("drop", (e) => {
        const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
        if (file) handleMediaFile(file);
    });
    el.mediaRemoveBtn.addEventListener("click", clearMediaSelection);
    el.mediaCaptionInput.addEventListener("input", updateClearVisibility);

    el.textInput.addEventListener("input", updateCounter);
    el.urlInput.addEventListener("input", updateClearVisibility);

    el.clearInputBtn.addEventListener("click", () => {
        if (state.mode === "text") {
            el.textInput.value = "";
            updateCounter();
            el.textInput.focus();
        } else if (state.mode === "url") {
            el.urlInput.value = "";
            updateClearVisibility();
            el.urlInput.focus();
        } else {
            el.mediaCaptionInput.value = "";
            clearMediaSelection();
        }
    });

    el.textInput.addEventListener("keydown", (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
            e.preventDefault();
            runVerification();
        }
    });

    document.querySelectorAll(".sample-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
            const key = chip.dataset.sample;
            if (!SAMPLES[key]) return;
            switchMode("text");
            el.textInput.value = SAMPLES[key];
            updateCounter();
            runVerification();
        });
    });

    function setAnalyzing(busy) {
        state.isAnalyzing = busy;
        el.analyzeBtn.disabled = busy;
        el.analyzeBtnLabel.textContent = busy ? "Analyzing…" : "Analyze";
        el.analyzeIcon.classList.toggle("is-spinning", busy);
    }

    function showError(message) {
        el.errorText.textContent = message;
        el.errorBox.hidden = false;
    }

    function hideError() {
        el.errorBox.hidden = true;
        el.errorText.textContent = "";
    }

    async function runVerification() {
        if (state.isAnalyzing) return;
        hideError();

        let endpoint;
        let payload;
        let sourceText = "";

        if (state.mode === "text") {
            const text = el.textInput.value.trim();
            if (!text) {
                showError("Paste a headline, claim, or article before clicking Analyze.");
                el.textInput.focus();
                return;
            }
            endpoint = "/api/predict-text";
            payload = { text };
            sourceText = text;
            el.loadingCaption.textContent = "Running local TF-IDF classifier, linguistic cues, and optional AI checks…";
        } else if (state.mode === "url") {
            const url = el.urlInput.value.trim();
            if (!url) {
                showError("Enter a public http:// or https:// article URL first.");
                el.urlInput.focus();
                return;
            }
            if (!/^https?:\/\//i.test(url)) {
                showError("Please include http:// or https:// at the start of the URL.");
                el.urlInput.focus();
                return;
            }
            endpoint = "/api/predict-url";
            payload = { url };
            el.loadingCaption.textContent = "Fetching article safely, extracting text, and analyzing credibility…";
        } else {
            if (!state.media || !state.media.images || state.media.images.length === 0) {
                showError("Upload a photo, screenshot, or video before clicking Analyze.");
                el.mediaDropzone.focus();
                return;
            }
            const caption = el.mediaCaptionInput.value.trim();
            endpoint = "/api/predict-media";
            payload = {
                media_kind: state.media.media_kind,
                images: state.media.images,
                filename: state.media.filename,
                video_meta: state.media.video_meta,
                caption
            };
            sourceText = caption;
            el.loadingCaption.textContent = state.media.media_kind === "video"
                ? "Inspecting video keyframes, reading text, and checking cues…"
                : "Inspecting image metadata, reading text, and checking visual cues…";
        }

        setAnalyzing(true);
        el.emptyState.hidden = true;
        el.verdictBox.hidden = true;
        el.loadingBox.hidden = false;

        try {
            const res = await fetch(endpoint, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            const data = await safeJsonResponse(res);

            if (!res.ok || !data.success) {
                el.loadingBox.hidden = true;
                showError(data.error || "Verification failed. Please try again.");
                if (!state.lastAnalysis) {
                    el.emptyState.hidden = false;
                } else {
                    el.verdictBox.hidden = false;
                }
                return;
            }

            const analyzedText = data.extracted_text || sourceText;
            const snippetSource = data.title
                || (data.media && data.media.filename ? `[${data.media.kind}] ${data.media.filename}` : "")
                || analyzedText
                || "Media check";
            const entry = {
                id: makeCaseId(),
                timestamp: new Date().toISOString(),
                mode: state.mode,
                snippet: snippetSource.slice(0, 120),
                text: analyzedText,
                data
            };

            state.lastAnalysis = entry;
            state.chatHistory = [];
            el.chatMessages.innerHTML = "";
            el.clearChatBtn.hidden = true;
            el.botInput.value = "";

            state.history = [
                entry,
                ...state.history.filter((h) => h.snippet !== entry.snippet || h.data.label !== entry.data.label)
            ].slice(0, MAX_HISTORY_ITEMS);
            saveHistory();
            renderHistory();

            el.loadingBox.hidden = true;
            renderVerdict(entry);
            el.verdictBox.hidden = false;
            el.verdictBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
        } catch {
            el.loadingBox.hidden = true;
            showError("Could not reach the Verascope server. Check that Flask is running and try again.");
            if (!state.lastAnalysis) {
                el.emptyState.hidden = false;
            } else {
                el.verdictBox.hidden = false;
            }
        } finally {
            setAnalyzing(false);
        }
    }

    el.verifyForm.addEventListener("submit", (e) => {
        e.preventDefault();
        runVerification();
    });

    function resetFeedbackUI() {
        [el.fbAgreeBtn, el.fbDisagreeBtn].forEach((b) => {
            b.disabled = false;
            b.classList.remove("is-selected");
        });
        el.feedbackStatus.hidden = true;
        el.feedbackStatus.textContent = "";
    }

    function renderVerdict(entry) {
        const { data, id, text } = entry;
        const isReal = data.label === "REAL";

        resetFeedbackUI();

        el.verdictBadge.textContent = data.label;
        el.verdictBadge.className = `verdict-badge ${badgeClassFor(data.label)}`;
        el.verdictConfidence.textContent = formatPct(data.confidence);
        el.verdictDomainBadge.textContent = (data.domain && data.domain.label) || "General News";
        el.verdictLangBadge.textContent = (data.language && data.language.label) || "English";
        el.verdictEngineBadge.textContent = engineLabel(data.engine);
        el.verdictCaseId.textContent = id;

        const conf = Math.max(0, Math.min(1, Number(data.confidence) || 0));
        const realProb = data.label === "REAL" ? conf : data.label === "FAKE" ? 1 - conf : 0.5;
        const fakeProb = 1 - realProb;
        el.probFakeLabel.textContent = `FAKE lean: ${(fakeProb * 100).toFixed(1)}%`;
        el.probRealLabel.textContent = `REAL lean: ${(realProb * 100).toFixed(1)}%`;
        el.balanceFakeFill.style.width = `${(fakeProb * 100).toFixed(1)}%`;
        el.balanceRealFill.style.width = `${(realProb * 100).toFixed(1)}%`;

        // Collect all honest notices (language warning, disagreement, offline fallback)
        const notices = [];
        if (data.language && data.language.note) {
            notices.push(data.language.note);
        }
        if (data.agreement === false) {
            notices.push("The local ML classifier and Groq LLM disagreed on this piece. Review both signals below and verify with primary sources.");
        } else if (data.llm_note) {
            notices.push(data.llm_note);
        }
        if (data.fact_check_note) {
            notices.push(data.fact_check_note);
        }
        el.verdictNotice.hidden = notices.length === 0;
        el.verdictNoticeText.textContent = notices.join(" ");

        el.verdictReasoning.textContent = data.reasoning || "No additional summary available.";

        // Signal breakdown grid
        const hasMl = Boolean(data.ml_signal);
        const hasLlm = Boolean(data.llm_signal);
        const hasTr = Boolean(data.transformer_signal);
        const hasVis = Boolean(data.vision_signal);
        el.signalGrid.hidden = !(hasMl || hasLlm || hasTr || hasVis);

        if (hasMl) {
            el.signalMl.hidden = false;
            el.signalMlVerdict.textContent = `${data.ml_signal.label} · ${formatPct(data.ml_signal.confidence)}`;
            el.signalMlVerdict.className = `mini-badge ${badgeClassFor(data.ml_signal.label)}`;
            el.signalMlDetail.textContent = "TF-IDF + Logistic Regression vocabulary score from the bundled model.";
        } else {
            el.signalMl.hidden = true;
        }

        if (hasLlm) {
            el.signalLlm.hidden = false;
            el.signalLlmVerdict.textContent = `${data.llm_signal.label} · ${formatPct(data.llm_signal.confidence)}`;
            el.signalLlmVerdict.className = `mini-badge ${badgeClassFor(data.llm_signal.label)}`;
            el.signalLlmDetail.textContent = `Semantic review via ${data.llm_signal.model || "Groq LLM"}.`;
        } else {
            el.signalLlm.hidden = true;
        }

        if (hasTr) {
            el.signalTransformer.hidden = false;
            el.signalTransformerVerdict.textContent = `${data.transformer_signal.label} · ${formatPct(data.transformer_signal.confidence)}`;
            el.signalTransformerVerdict.className = `mini-badge ${badgeClassFor(data.transformer_signal.label)}`;
            el.signalTransformerDetail.textContent = `${data.transformer_signal.mode || "zero-shot"} · ${data.transformer_signal.model || "transformer"}.`;
        } else {
            el.signalTransformer.hidden = true;
        }

        if (hasVis) {
            el.signalVision.hidden = false;
            el.signalVisionVerdict.textContent = `${data.vision_signal.label} · ${formatPct(data.vision_signal.confidence)}`;
            el.signalVisionVerdict.className = `mini-badge ${badgeClassFor(data.vision_signal.label)}`;
            el.signalVisionDetail.textContent = `Multimodal visual review via ${data.vision_signal.model || "Groq Vision"}.`;
        } else {
            el.signalVision.hidden = true;
        }

        // Media inspection & metadata card
        const mediaInfo = data.media;
        el.mediaMetaGrid.innerHTML = "";
        el.mediaFlagsList.innerHTML = "";
        if (mediaInfo && typeof mediaInfo === "object") {
            el.mediaEvidenceBlock.hidden = false;
            const kindLabels = { photo: "Photo", screenshot: "Screenshot", video: "Video frames" };
            el.mediaKindBadge.textContent = kindLabels[mediaInfo.kind] || "Media";

            if (mediaInfo.visual_summary) {
                el.mediaVisualSummary.hidden = false;
                el.mediaVisualSummary.textContent = mediaInfo.visual_summary;
            } else {
                el.mediaVisualSummary.hidden = true;
            }

            const p = mediaInfo.primary || {};
            const metaPairs = [];
            if (mediaInfo.video_meta && mediaInfo.video_meta.duration) {
                metaPairs.push(["Duration", `${mediaInfo.video_meta.duration}s`]);
            }
            if (mediaInfo.video_meta && mediaInfo.video_meta.width) {
                metaPairs.push(["Video size", `${mediaInfo.video_meta.width}×${mediaInfo.video_meta.height}`]);
            } else if (p.width && p.height) {
                metaPairs.push(["Dimensions", `${p.width}×${p.height}`]);
            }
            if (p.format) metaPairs.push(["Format", p.format]);
            if (mediaInfo.video_meta && mediaInfo.video_meta.bytes) {
                metaPairs.push(["File size", formatBytes(mediaInfo.video_meta.bytes)]);
            } else if (p.bytes) {
                metaPairs.push(["File size", formatBytes(p.bytes)]);
            }
            if (p.camera) metaPairs.push(["Camera", p.camera]);
            if (p.software) metaPairs.push(["Software", p.software]);
            if (p.captured_at) metaPairs.push(["Timestamp", p.captured_at]);
            if (p.sha256_prefix) metaPairs.push(["SHA-256", p.sha256_prefix]);
            if (mediaInfo.frame_count > 1) metaPairs.push(["Frames checked", String(mediaInfo.frame_count)]);

            metaPairs.forEach(([k, v]) => {
                const wrap = document.createElement("div");
                wrap.className = "media-meta-item";
                const dt = document.createElement("dt");
                dt.textContent = k;
                const dd = document.createElement("dd");
                dd.textContent = v;
                wrap.appendChild(dt);
                wrap.appendChild(dd);
                el.mediaMetaGrid.appendChild(wrap);
            });

            const mFlags = Array.isArray(p.metadata_flags) ? p.metadata_flags : [];
            const vFlags = Array.isArray(mediaInfo.visual_flags) ? mediaInfo.visual_flags : [];

            mFlags.forEach((f) => {
                const li = document.createElement("li");
                li.className = "cue-row";
                const pill = document.createElement("span");
                pill.className = `cue-pill ${f.type === "warn" ? "cue-warn" : f.type === "good" ? "cue-good" : "cue-info"}`;
                pill.textContent = f.label;
                const detail = document.createElement("span");
                detail.textContent = f.detail || "";
                li.appendChild(pill);
                li.appendChild(detail);
                el.mediaFlagsList.appendChild(li);
            });

            vFlags.forEach((vf) => {
                const li = document.createElement("li");
                li.className = "cue-row";
                const pill = document.createElement("span");
                pill.className = "cue-pill cue-warn";
                pill.textContent = "Visual cue";
                const detail = document.createElement("span");
                detail.textContent = vf;
                li.appendChild(pill);
                li.appendChild(detail);
                el.mediaFlagsList.appendChild(li);
            });

            if (mediaInfo.vision_note) {
                const li = document.createElement("li");
                li.className = "cue-row";
                const pill = document.createElement("span");
                pill.className = "cue-pill cue-info";
                pill.textContent = "Vision note";
                const detail = document.createElement("span");
                detail.textContent = mediaInfo.vision_note;
                li.appendChild(pill);
                li.appendChild(detail);
                el.mediaFlagsList.appendChild(li);
            }

            if (mediaInfo.ocr_text) {
                el.mediaOcrWrap.hidden = false;
                el.mediaOcrText.textContent = mediaInfo.ocr_text;
            } else {
                el.mediaOcrWrap.hidden = true;
            }
        } else {
            el.mediaEvidenceBlock.hidden = true;
        }

        // Top weighted TF-IDF terms
        const terms = Array.isArray(data.top_terms) ? data.top_terms : [];
        el.termsList.innerHTML = "";
        if (terms.length > 0) {
            el.termsBlock.hidden = false;
            terms.forEach((item) => {
                const li = document.createElement("li");
                li.className = `term-chip ${item.direction === "REAL" ? "is-real" : "is-fake"}`;

                const wordSpan = document.createElement("span");
                wordSpan.textContent = item.term;
                li.appendChild(wordSpan);

                const dirSpan = document.createElement("span");
                dirSpan.className = "term-dir";
                dirSpan.textContent = item.direction;
                li.appendChild(dirSpan);

                el.termsList.appendChild(li);
            });
        } else {
            el.termsBlock.hidden = true;
        }

        // Writing & attribution cues
        const cues = data.cues;
        el.cuesList.innerHTML = "";
        if (cues && typeof cues === "object") {
            el.cuesBlock.hidden = false;
            const level = String(cues.sensational_level || "Low");
            el.sensationalBadge.textContent = `Sensationalism: ${level} (${cues.sensational_score || 0}/100)`;
            el.sensationalBadge.className = `cue-meter-badge level-${level.toLowerCase()}`;

            const flags = Array.isArray(cues.flags) ? cues.flags : [];
            if (flags.length === 0) {
                const li = document.createElement("li");
                li.className = "cue-row";
                li.textContent = "No strong sensational or attribution markers detected.";
                el.cuesList.appendChild(li);
            } else {
                flags.forEach((flag) => {
                    const li = document.createElement("li");
                    li.className = "cue-row";

                    const pill = document.createElement("span");
                    const typeCls = flag.type === "warn" ? "cue-warn" : flag.type === "good" ? "cue-good" : "cue-info";
                    pill.className = `cue-pill ${typeCls}`;
                    pill.textContent = flag.label;

                    const detail = document.createElement("span");
                    detail.textContent = flag.detail || "";

                    li.appendChild(pill);
                    li.appendChild(detail);
                    el.cuesList.appendChild(li);
                });
            }
        } else {
            el.cuesBlock.hidden = true;
        }

        // Inline highlighted text review
        const matchedPhrases = (cues && Array.isArray(cues.matched_phrases)) ? cues.matched_phrases : [];
        if (text && (terms.length > 0 || matchedPhrases.length > 0)) {
            el.highlightPanel.hidden = false;
            renderHighlightedText(text, terms, matchedPhrases);
        } else {
            el.highlightPanel.hidden = true;
        }

        // Live Google Fact Check API matches
        const factChecks = Array.isArray(data.fact_checks) ? data.fact_checks : [];
        el.factChecksList.innerHTML = "";
        if (factChecks.length > 0) {
            el.factChecksBlock.hidden = false;
            factChecks.forEach((fc) => {
                const li = document.createElement("li");
                li.className = "fact-check-card";

                const top = document.createElement("div");
                top.className = "fact-check-top";

                const pub = document.createElement("span");
                pub.className = "fact-check-publisher";
                pub.textContent = fc.publisher + (fc.review_date ? ` · ${fc.review_date}` : "");

                const rating = document.createElement("span");
                rating.className = "fact-check-rating";
                rating.textContent = fc.rating;

                top.appendChild(pub);
                top.appendChild(rating);
                li.appendChild(top);

                if (fc.claim_text) {
                    const p = document.createElement("p");
                    p.className = "fact-check-claim";
                    p.textContent = fc.claim_text;
                    li.appendChild(p);
                }

                if (fc.url) {
                    const a = document.createElement("a");
                    a.className = "fact-check-link";
                    a.href = fc.url;
                    a.target = "_blank";
                    a.rel = "noopener noreferrer";
                    a.textContent = fc.title || "Read fact-check";
                    li.appendChild(a);
                }

                el.factChecksList.appendChild(li);
            });
        } else {
            el.factChecksBlock.hidden = true;
        }

        // Extracted verifiable claims + lateral reading links
        const claims = Array.isArray(data.key_claims) ? data.key_claims : [];
        el.claimsList.innerHTML = "";
        if (claims.length > 0) {
            el.claimsBlock.hidden = false;
            claims.forEach((claim) => {
                const li = document.createElement("li");
                li.className = "claim-card";

                const p = document.createElement("p");
                p.className = "claim-text";
                p.textContent = claim;
                li.appendChild(p);

                const linksRow = document.createElement("div");
                linksRow.className = "claim-links";

                const shortQuery = encodeURIComponent(claim.slice(0, 120));
                const targets = [
                    { label: "Fact Check Explorer", url: `https://toolbox.google.com/factcheck/explorer/search/${shortQuery}` },
                    { label: "Reuters search", url: `https://duckduckgo.com/?q=site%3Areuters.com+${shortQuery}` },
                    { label: "Alt News search", url: `https://duckduckgo.com/?q=site%3Aaltnews.in+${shortQuery}` }
                ];

                targets.forEach((t) => {
                    const a = document.createElement("a");
                    a.className = "lateral-link";
                    a.href = t.url;
                    a.target = "_blank";
                    a.rel = "noopener noreferrer";
                    a.textContent = t.label;
                    linksRow.appendChild(a);
                });

                li.appendChild(linksRow);
                el.claimsList.appendChild(li);
            });
        } else {
            el.claimsBlock.hidden = true;
        }

        // Extracted URL preview
        if (data.source_url && data.extracted_text) {
            el.sourcePreview.hidden = false;
            el.sourcePreview.open = true;
            el.sourceTitle.textContent = data.title || data.source_url;
            el.sourceLink.href = data.source_url;
            el.sourceWordCount.textContent = data.word_count ? `${data.word_count.toLocaleString()} words` : "";
            el.sourceSnippet.textContent = data.extracted_text;
        } else {
            el.sourcePreview.hidden = true;
        }

        updateChatHint();
    }

    // Keep the highlight summary hint accurate as the user toggles the panel
    el.highlightPanel.addEventListener("toggle", () => {
        const hint = el.highlightPanel.querySelector(".source-summary .mono-meta");
        if (hint) {
            hint.textContent = el.highlightPanel.open
                ? "Click to collapse"
                : "Click to inspect cues in context";
        }
    });

    // Dossier action buttons (Copy / Download .md / Print)
    el.copyReportBtn.addEventListener("click", async () => {
        if (!state.lastAnalysis) return;
        const labelSpan = el.copyReportBtn.querySelector("span");
        try {
            await navigator.clipboard.writeText(buildMarkdownReport(state.lastAnalysis));
            labelSpan.textContent = "Copied!";
        } catch {
            labelSpan.textContent = "Copy failed";
        }
        setTimeout(() => {
            labelSpan.textContent = "Copy summary";
        }, 1600);
    });

    el.downloadReportBtn.addEventListener("click", () => {
        if (!state.lastAnalysis) return;
        const md = buildMarkdownReport(state.lastAnalysis);
        const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `verascope-${state.lastAnalysis.id.toLowerCase()}.md`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
    });

    el.printReportBtn.addEventListener("click", () => {
        if (!state.lastAnalysis) return;
        el.highlightPanel.open = true;
        window.print();
    });

    // Feedback submission
    async function submitFeedback(vote) {
        if (!state.lastAnalysis) return;
        const { data, snippet } = state.lastAnalysis;
        el.fbAgreeBtn.disabled = true;
        el.fbDisagreeBtn.disabled = true;

        try {
            const res = await fetch("/api/feedback", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    vote,
                    label: data.label,
                    confidence: data.confidence,
                    engine: data.engine,
                    snippet
                })
            });
            const result = await safeJsonResponse(res);
            if (!res.ok || !result.success) {
                el.feedbackStatus.textContent = result.error || "Could not save feedback.";
                el.feedbackStatus.hidden = false;
                el.fbAgreeBtn.disabled = false;
                el.fbDisagreeBtn.disabled = false;
                return;
            }
            (vote === "agree" ? el.fbAgreeBtn : el.fbDisagreeBtn).classList.add("is-selected");
            el.feedbackStatus.textContent = "Saved locally — thanks!";
            el.feedbackStatus.hidden = false;
        } catch {
            el.feedbackStatus.textContent = "Network error saving feedback.";
            el.feedbackStatus.hidden = false;
            el.fbAgreeBtn.disabled = false;
            el.fbDisagreeBtn.disabled = false;
        }
    }

    el.fbAgreeBtn.addEventListener("click", () => submitFeedback("agree"));
    el.fbDisagreeBtn.addEventListener("click", () => submitFeedback("disagree"));

    // Persistent history rail with search & verdict filter
    function renderHistory() {
        el.historyList.innerHTML = "";
        if (state.history.length === 0) {
            el.historyControls.hidden = true;
            el.historyEmpty.hidden = false;
            el.historyEmpty.textContent = "Checks saved in this browser appear here so you can filter, compare, and reopen them.";
            el.historyList.hidden = true;
            el.clearHistoryBtn.hidden = true;
            return;
        }

        el.historyControls.hidden = false;
        el.clearHistoryBtn.hidden = false;

        const q = state.historyQuery.trim().toLowerCase();
        const filtered = state.history.filter((entry) => {
            if (state.historyFilter !== "ALL" && entry.data.label !== state.historyFilter) {
                return false;
            }
            if (q && !entry.snippet.toLowerCase().includes(q) && !entry.id.toLowerCase().includes(q)) {
                return false;
            }
            return true;
        });

        if (filtered.length === 0) {
            el.historyEmpty.hidden = false;
            el.historyEmpty.textContent = "No saved checks match that filter.";
            el.historyList.hidden = true;
            return;
        }

        el.historyEmpty.hidden = true;
        el.historyList.hidden = false;

        filtered.forEach((entry) => {
            const li = document.createElement("li");
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "history-item-btn";

            const top = document.createElement("div");
            top.className = "history-item-top";

            const badge = document.createElement("span");
            badge.className = `mini-badge ${badgeClassFor(entry.data.label)}`;
            badge.textContent = `${entry.data.label} · ${formatPct(entry.data.confidence)}`;

            const idSpan = document.createElement("span");
            idSpan.className = "mono-meta";
            idSpan.textContent = entry.id;

            top.appendChild(badge);
            top.appendChild(idSpan);

            const snip = document.createElement("span");
            snip.className = "history-item-snippet";
            snip.textContent = entry.snippet;

            btn.appendChild(top);
            btn.appendChild(snip);

            btn.addEventListener("click", () => {
                state.lastAnalysis = entry;
                state.chatHistory = [];
                el.chatMessages.innerHTML = "";
                el.clearChatBtn.hidden = true;
                el.emptyState.hidden = true;
                el.loadingBox.hidden = true;
                hideError();
                renderVerdict(entry);
                el.verdictBox.hidden = false;
            });

            li.appendChild(btn);
            el.historyList.appendChild(li);
        });
    }

    el.historySearch.addEventListener("input", () => {
        state.historyQuery = el.historySearch.value;
        renderHistory();
    });

    document.querySelectorAll(".filter-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
            state.historyFilter = chip.dataset.filter;
            document.querySelectorAll(".filter-chip").forEach((c) => {
                c.classList.toggle("is-active", c === chip);
            });
            renderHistory();
        });
    });

    el.clearHistoryBtn.addEventListener("click", () => {
        state.history = [];
        state.historyQuery = "";
        state.historyFilter = "ALL";
        el.historySearch.value = "";
        document.querySelectorAll(".filter-chip").forEach((c) => {
            c.classList.toggle("is-active", c.dataset.filter === "ALL");
        });
        saveHistory();
        renderHistory();
    });

    // Follow-up consultation chat
    function appendChatBubble(role, text) {
        const div = document.createElement("div");
        div.className = `chat-bubble chat-${role}`;
        div.textContent = text;
        el.chatMessages.appendChild(div);
        el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
        return div;
    }

    function setChatBusy(busy) {
        state.isChatting = busy;
        el.botSendBtn.disabled = busy;
        el.botSendBtn.textContent = busy ? "Sending…" : "Send";
        el.botInput.disabled = busy;
    }

    async function sendChatMessage(presetText) {
        if (state.isChatting) return;
        const message = (typeof presetText === "string" ? presetText : el.botInput.value).trim();
        if (!message) return;

        if (!state.lastAnalysis) {
            appendChatBubble("error", "Run an analysis first so I have an article and verdict to discuss.");
            return;
        }

        appendChatBubble("user", message);
        el.botInput.value = "";
        el.clearChatBtn.hidden = false;
        setChatBusy(true);

        const pendingEl = appendChatBubble("bot", "Thinking…");
        pendingEl.classList.add("chat-pending");

        try {
            const res = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    user_message: message,
                    news_text: state.lastAnalysis.text,
                    prediction: state.lastAnalysis.data.label,
                    confidence: state.lastAnalysis.data.confidence,
                    engine: state.lastAnalysis.data.engine,
                    reasoning: state.lastAnalysis.data.reasoning,
                    history: state.chatHistory
                })
            });
            const data = await safeJsonResponse(res);
            pendingEl.remove();

            if (!res.ok || !data.success) {
                appendChatBubble("error", data.error || "Could not get a response from the assistant.");
                return;
            }

            appendChatBubble("bot", data.chatbot_reply);
            state.chatHistory.push({ role: "user", content: message });
            state.chatHistory.push({ role: "assistant", content: data.chatbot_reply });
        } catch {
            pendingEl.remove();
            appendChatBubble("error", "Could not reach the server. Please try again.");
        } finally {
            setChatBusy(false);
            el.botInput.focus();
        }
    }

    el.chatForm.addEventListener("submit", (e) => {
        e.preventDefault();
        sendChatMessage();
    });

    el.clearChatBtn.addEventListener("click", () => {
        state.chatHistory = [];
        el.chatMessages.innerHTML = "";
        el.clearChatBtn.hidden = true;
    });

    document.querySelectorAll(".prompt-chip").forEach((btn) => {
        btn.addEventListener("click", () => sendChatMessage(btn.dataset.prompt));
    });

    // API Docs tabs + copy curl
    function renderApiDoc(key) {
        const doc = API_DOCS[key];
        if (!doc) return;
        state.activeEndpoint = key;
        el.apiDesc.textContent = doc.desc;
        el.apiRequestCode.textContent = doc.request;
        el.apiResponseCode.textContent = doc.response;

        document.querySelectorAll(".api-tab").forEach((tab) => {
            const active = tab.dataset.endpoint === key;
            tab.classList.toggle("is-active", active);
            tab.setAttribute("aria-selected", String(active));
        });
    }

    document.querySelectorAll(".api-tab").forEach((tab) => {
        tab.addEventListener("click", () => renderApiDoc(tab.dataset.endpoint));
    });

    el.copyCurlBtn.addEventListener("click", async () => {
        const doc = API_DOCS[state.activeEndpoint];
        if (!doc) return;
        try {
            await navigator.clipboard.writeText(doc.curl);
            const original = el.copyCurlBtn.textContent;
            el.copyCurlBtn.textContent = "Copied";
            setTimeout(() => {
                el.copyCurlBtn.textContent = original;
            }, 1500);
        } catch {
            el.copyCurlBtn.textContent = "Copy failed";
            setTimeout(() => {
                el.copyCurlBtn.textContent = "Copy curl";
            }, 1500);
        }
    });

    updateCounter();
    renderHistory();
    renderApiDoc("predict-text");
    checkHealth();
})();
