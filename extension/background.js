const DEFAULT_API_BASE = "http://127.0.0.1:5000";

chrome.runtime.onInstalled.addListener(() => {
    chrome.contextMenus.create({
        id: "verascope-check-selection",
        title: "Check selected text with Verascope",
        contexts: ["selection"]
    });
    chrome.contextMenus.create({
        id: "verascope-check-page",
        title: "Check this page with Verascope",
        contexts: ["page"]
    });
});

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
    const stored = await chrome.storage.sync.get({ apiBase: DEFAULT_API_BASE });
    const apiBase = (stored.apiBase || DEFAULT_API_BASE).replace(/\/+$/, "");

    if (info.menuItemId === "verascope-check-selection" && info.selectionText) {
        await chrome.storage.local.set({
            pendingAction: {
                type: "text",
                value: info.selectionText.trim(),
                ts: Date.now()
            }
        });
    } else if (info.menuItemId === "verascope-check-page" && info.pageUrl) {
        await chrome.storage.local.set({
            pendingAction: {
                type: "url",
                value: info.pageUrl,
                ts: Date.now()
            }
        });
    }

    if (chrome.action && chrome.action.openPopup) {
        try {
            await chrome.action.openPopup();
            return;
        } catch {
            // Fallback for older Chromium versions: open desk tab directly
        }
    }
    chrome.tabs.create({ url: apiBase });
});
