(function () {
    "use strict";

    const DEFAULT_API_BASE = "http://127.0.0.1:5000";

    const el = {
        settingsToggle: document.getElementById("settings-toggle"),
        settingsPanel: document.getElementById("settings-panel"),
        apiBaseInput: document.getElementById("api-base-input"),
        saveSettingsBtn: document.getElementById("save-settings-btn"),
        settingsStatus: document.getElementById("settings-status"),
        tabTitle: document.getElementById("tab-title"),
        tabUrl: document.getElementById("tab-url"),
        checkPageBtn: document.getElementById("check-page-btn"),
        checkSelectionBtn: document.getElementById("check-selection-btn"),
        loading: document.getElementById("loading"),
        errorBox: document.getElementById("error-box"),
        resultBox: document.getElementById("result-box"),
        resBadge: document.getElementById("res-badge"),
        resConf: document.getElementById("res-conf"),
        resEngine: document.getElementById("res-engine"),
        resDomain: document.getElementById("res-domain"),
        resLang: document.getElementById("res-lang"),
        resReasoning: document.getElementById("res-reasoning"),
        resCues: document.getElementById("res-cues"),
        openDeskLink: document.getElementById("open-desk-link")
    };

    let apiBase = DEFAULT_API_BASE;
    let activeTab = null;

    async function loadSettings() {
        const stored = await chrome.storage.sync.get({ apiBase: DEFAULT_API_BASE });
        apiBase = (stored.apiBase || DEFAULT_API_BASE).replace(/\/+$/, "");
        el.apiBaseInput.value = apiBase;
        el.openDeskLink.href = apiBase;
    }

    function setBusy(busy) {
        el.checkPageBtn.disabled = busy;
        el.checkSelectionBtn.disabled = busy;
        el.loading.hidden = !busy;
    }

    function showError(msg) {
        el.errorBox.textContent = msg;
        el.errorBox.hidden = false;
        el.resultBox.hidden = true;
    }

    function renderResult(data) {
        el.errorBox.hidden = true;
        el.resultBox.hidden = false;

        const isReal = data.label === "REAL";
        el.resBadge.textContent = data.label;
        el.resBadge.className = `badge ${isReal ? "is-real" : "is-fake"}`;
        el.resConf.textContent = `${(Math.max(0, Math.min(1, Number(data.confidence) || 0)) * 100).toFixed(1)}%`;

        el.resEngine.textContent = data.engine || "ml";
        el.resDomain.textContent = (data.domain && data.domain.label) || "General News";
        el.resLang.textContent = (data.language && data.language.label) || "English";
        el.resReasoning.textContent = data.reasoning || "";

        if (data.cues) {
            el.resCues.textContent = `Sensationalism: ${data.cues.sensational_level} (${data.cues.sensational_score}/100) · Attribution cues: ${data.cues.attribution_count}`;
        } else {
            el.resCues.textContent = "";
        }
        el.openDeskLink.href = apiBase;
    }

    async function callApi(endpoint, payload) {
        setBusy(true);
        el.errorBox.hidden = true;
        el.resultBox.hidden = true;
        try {
            const resp = await fetch(`${apiBase}${endpoint}`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            const data = await resp.json();
            if (!resp.ok || !data.success) {
                showError(data.error || `Server returned HTTP ${resp.status}.`);
                return;
            }
            renderResult(data);
        } catch {
            showError(`Cannot reach Verascope at ${apiBase}. Make sure Flask is running (or update the URL in settings).`);
        } finally {
            setBusy(false);
        }
    }

    async function checkCurrentPage() {
        if (!activeTab || !activeTab.url || !/^https?:\/\//i.test(activeTab.url)) {
            showError("Open a public http:// or https:// web page to check it by URL.");
            return;
        }
        await callApi("/api/predict-url", { url: activeTab.url });
    }

    async function checkSelectedText() {
        if (!activeTab || !activeTab.id) {
            showError("No active tab available.");
            return;
        }
        try {
            const [{ result }] = await chrome.scripting.executeScript({
                target: { tabId: activeTab.id },
                func: () => window.getSelection().toString().trim()
            });
            if (!result) {
                showError("Highlight some text on the page first, then click Check selection.");
                return;
            }
            await callApi("/api/predict-text", { text: result });
        } catch {
            showError("Could not read selection on this restricted browser page.");
        }
    }

    el.settingsToggle.addEventListener("click", () => {
        el.settingsPanel.hidden = !el.settingsPanel.hidden;
    });

    el.saveSettingsBtn.addEventListener("click", async () => {
        const val = el.apiBaseInput.value.trim().replace(/\/+$/, "");
        if (!/^https?:\/\//i.test(val)) {
            el.settingsStatus.textContent = "Enter a valid http:// or https:// server URL.";
            el.settingsStatus.hidden = false;
            return;
        }
        apiBase = val;
        await chrome.storage.sync.set({ apiBase });
        el.openDeskLink.href = apiBase;
        el.settingsStatus.textContent = "Saved.";
        el.settingsStatus.hidden = false;
    });

    el.checkPageBtn.addEventListener("click", checkCurrentPage);
    el.checkSelectionBtn.addEventListener("click", checkSelectedText);

    async function init() {
        await loadSettings();
        const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
        activeTab = tabs[0] || null;
        if (activeTab) {
            el.tabTitle.textContent = activeTab.title || "Current page";
            el.tabUrl.textContent = activeTab.url || "";
        }

        // Auto-run if launched from right-click context menu
        const pending = await chrome.storage.local.get("pendingAction");
        if (pending.pendingAction && Date.now() - pending.pendingAction.ts < 10000) {
            const action = pending.pendingAction;
            await chrome.storage.local.remove("pendingAction");
            if (action.type === "text" && action.value) {
                await callApi("/api/predict-text", { text: action.value });
            } else if (action.type === "url" && action.value) {
                await callApi("/api/predict-url", { url: action.value });
            }
        }
    }

    init();
})();
