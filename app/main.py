"""
FastAPI application and lightweight web UI for LinkedIn Job Source Agent.
"""

from __future__ import annotations
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from app.agent import resolve_batch_async
from app.models import BatchResolveRequest, BatchResolveResponse

app = FastAPI(
    title="LinkedIn Job Source Agent",
    description="Resolves LinkedIn job posting URLs to company websites, career pages, and job listings / ATS boards.",
    version="0.1.0",
)

_HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>LinkedIn Job Source Agent</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --text: #f8fafc;
      --muted: #94a3b8;
      --border: #334155;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --ok: #22c55e;
      --warn: #eab308;
      --err: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 24px;
    }
    .container { max-width: 1160px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 1.6rem; }
    .subtitle { color: var(--muted); margin: 0 0 20px; font-size: 0.95rem; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 18px;
      margin-bottom: 20px;
    }
    textarea {
      width: 100%;
      min-height: 130px;
      background: #0b1120;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.88rem;
      resize: vertical;
    }
    .controls {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      margin-top: 12px;
    }
    button {
      background: var(--accent);
      color: #082f49;
      font-weight: 600;
      border: none;
      border-radius: 8px;
      padding: 10px 18px;
      cursor: pointer;
      font-size: 0.92rem;
    }
    button:hover:not(:disabled) { background: var(--accent-hover); }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    button.secondary {
      background: transparent;
      color: var(--text);
      border: 1px solid var(--border);
    }
    .hint { color: var(--muted); font-size: 0.85rem; }
    .summary {
      display: flex;
      gap: 16px;
      flex-wrap: wrap;
      margin-bottom: 14px;
      font-size: 0.9rem;
    }
    .pill {
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 700;
      text-transform: uppercase;
    }
    .pill-success { background: rgba(34, 197, 94, 0.16); color: #86efac; }
    .pill-partial { background: rgba(234, 179, 8, 0.16); color: #fde047; }
    .pill-failed { background: rgba(239, 68, 68, 0.16); color: #fca5a5; }
    .table-wrap { overflow-x: auto; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.86rem;
    }
    th, td {
      text-align: left;
      padding: 10px 8px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }
    th { color: var(--muted); font-weight: 600; }
    a { color: var(--accent); word-break: break-all; }
    .notes { color: var(--muted); font-size: 0.8rem; max-width: 280px; }
    #error-box { color: #fca5a5; margin-top: 10px; font-size: 0.9rem; }
  </style>
</head>
<body>
  <div class="container">
    <h1>LinkedIn Job Source Agent</h1>
    <p class="subtitle">Paste 1 to 10 LinkedIn job posting URLs (one per line) to resolve company websites, career pages, and job listing boards.</p>

    <div class="card">
      <textarea id="urls-input" placeholder="https://www.linkedin.com/jobs/view/4427787182/&#10;https://www.linkedin.com/jobs/view/4492978819/"></textarea>
      <div class="controls">
        <button id="run-btn" onclick="runBatch()">Resolve URLs</button>
        <button class="secondary" onclick="fillSample()">Load Sample URLs</button>
        <button class="secondary" id="export-btn" onclick="exportJson()" disabled>Download JSON</button>
        <span class="hint" id="status-text">Max 10 URLs per run.</span>
      </div>
      <div id="error-box"></div>
    </div>

    <div class="card" id="results-card" style="display:none;">
      <div class="summary" id="summary-bar"></div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Status</th>
              <th>Input URL</th>
              <th>Company</th>
              <th>Website</th>
              <th>Job Listings / Career URL</th>
              <th>ATS</th>
              <th>Notes</th>
            </tr>
          </thead>
          <tbody id="results-body"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    let lastPayload = null;

    function fillSample() {
      document.getElementById("urls-input").value = [
        "https://www.linkedin.com/jobs/view/4427787182/",
        "https://www.linkedin.com/jobs/view/4492978819/"
      ].join("\\n");
    }

    function esc(str) {
      if (!str) return "";
      return String(str)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }

    function linkOrDash(url) {
      if (!url) return "<span style='color:#64748b'>—</span>";
      const safe = esc(url);
      return `<a href="${safe}" target="_blank" rel="noopener noreferrer">${safe}</a>`;
    }

    async function runBatch() {
      const errBox = document.getElementById("error-box");
      const runBtn = document.getElementById("run-btn");
      const statusText = document.getElementById("status-text");
      errBox.textContent = "";

      const rawLines = document.getElementById("urls-input").value
        .split(/\\r?\\n/)
        .map(s => s.trim())
        .filter(Boolean);

      if (rawLines.length === 0) {
        errBox.textContent = "Please enter at least one LinkedIn job URL.";
        return;
      }
      if (rawLines.length > 10) {
        errBox.textContent = `You entered ${rawLines.length} URLs. Please enter at most 10 URLs per run.`;
        return;
      }

      runBtn.disabled = true;
      statusText.textContent = `Resolving ${rawLines.length} URL(s)...`;

      try {
        const resp = await fetch("/api/resolve", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ urls: rawLines })
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || "Request failed");
        }
        lastPayload = data;
        renderResults(data);
        document.getElementById("export-btn").disabled = false;
        statusText.textContent = `Done (${data.total} URLs processed).`;
      } catch (err) {
        errBox.textContent = "Error: " + err.message;
        statusText.textContent = "Failed.";
      } finally {
        runBtn.disabled = false;
      }
    }

    function renderResults(data) {
      document.getElementById("results-card").style.display = "block";
      document.getElementById("summary-bar").innerHTML = `
        <span><strong>Total:</strong> ${data.total}</span>
        <span><strong>Success:</strong> ${data.succeeded}</span>
        <span><strong>Partial:</strong> ${data.partial}</span>
        <span><strong>Failed:</strong> ${data.failed}</span>
      `;

      const tbody = document.getElementById("results-body");
      tbody.innerHTML = data.results.map(r => {
        const bestUrl = r.job_listings_url || r.career_page_url;
        const pillClass = r.status === "success"
          ? "pill-success"
          : (r.status === "partial" ? "pill-partial" : "pill-failed");
        return `
          <tr>
            <td><span class="pill ${pillClass}">${esc(r.status)}</span></td>
            <td>${linkOrDash(r.input_url)}</td>
            <td>${esc(r.company_name) || "<span style='color:#64748b'>—</span>"}</td>
            <td>${linkOrDash(r.company_website)}</td>
            <td>${linkOrDash(bestUrl)}</td>
            <td>${esc(r.ats_provider) || "<span style='color:#64748b'>—</span>"}</td>
            <td class="notes">${esc(r.notes)}</td>
          </tr>
        `;
      }).join("");
    }

    function exportJson() {
      if (!lastPayload) return;
      const blob = new Blob([JSON.stringify(lastPayload, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "linkedin_job_sources.json";
      a.click();
      URL.revokeObjectURL(url);
    }
  </script>
</body>
</html>
"""

@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}

@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the interactive web UI for testing 1 to 10 LinkedIn job URLs."""
    return HTMLResponse(content=_HTML_UI)

@app.post("/api/resolve", response_model=BatchResolveResponse)
async def api_resolve(payload: BatchResolveRequest) -> BatchResolveResponse:
    """Resolve a batch of 1 to 10 LinkedIn job posting URLs."""
    if not payload.urls:
        raise HTTPException(status_code=400, detail="No URLs provided.")
    return await resolve_batch_async(payload.urls)