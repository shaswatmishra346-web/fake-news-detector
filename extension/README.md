# Verascope Browser Extension (Manifest V3)

One-click verification for Chrome, Edge, and Brave. Check the current article URL or any highlighted claim directly against your local or hosted Verascope server.

## Install Locally (30 seconds)

1. Start your Verascope server (`python app.py` on `http://127.0.0.1:5000`).
2. Open `chrome://extensions` (or `edge://extensions`).
3. Turn on **Developer mode** (top right).
4. Click **Load unpacked** and select this `extension/` folder.
5. Pin **Verascope** to your toolbar.

## Usage

- **Check this page:** Analyzes the active tab's URL via `POST /api/predict-url`.
- **Check selection:** Reads highlighted text on the active tab and calls `POST /api/predict-text`.
- **Right-click menu:** Select any text or right-click a page and choose **Check selected text with Verascope** / **Check this page with Verascope**.
- **Custom server URL:** Click the gear icon in the popup to point the extension at a deployed Render, Railway, or Docker instance.
