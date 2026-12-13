# LinkedIn Job Source Agent

A multi-stage AI agent and FastAPI web service that resolves LinkedIn job posting URLs (`1` to `10` per batch) into verified official company websites, career portals, and direct Applicant Tracking System (ATS) job boards.

- **Live Web UI:** https://linkedin-job-source-agent-wp19.onrender.com
- **Health Check:** https://linkedin-job-source-agent-wp19.onrender.com/health
- **Note:** Hosted on Render's free tier; the first request after inactivity may take ~20–50 seconds to spin up.

## Architecture

The pipeline processes each LinkedIn job URL through three sequential stages:

1. **Stage 1 — Company & Website Resolution (`app/stage1.py`)**: Normalizes the LinkedIn URL, parses public metadata, and uses Tavily search plus Gemini extraction to identify the hiring company and official root domain.
2. **Stage 2 — Career & ATS Discovery (`app/stage2.py`)**: Probes company career paths, extracts embedded ATS links (Ashby, Greenhouse, Lever, Workday, SmartRecruiters, Workable, Personio, BambooHR, Recruitee, Teamtailor), filters out aggregators, and ranks candidates with company-ownership verification.
3. **Stage 3 — Job Listings Verification (`app/stage3.py`)**: Fetches top candidates, fast-paths verified ATS boards, and classifies active job boards (`success`) versus general career landing pages (`partial`).

## Project Structure

```text
linkedin-job-source-agent/
├── app/
│   ├── agent.py        # End-to-end single & async batch orchestrator
│   ├── config.py       # Typed environment configuration
│   ├── main.py         # FastAPI endpoints (/health, /, /api/resolve) & web UI
│   ├── models.py       # Pydantic request/response and stage schemas
│   ├── stage1.py       # Company & official domain resolution
│   ├── stage2.py       # Career page & ATS candidate discovery/ranking
│   └── stage3.py       # Job listings verification & status classification
├── data/
│   └── sample_20_urls.txt
├── scripts/
│   └── eval_20.py      # 20-URL batch evaluation runner (JSON & CSV reports)
├── .env.example
├── render.yaml         # Render Blueprint web service configuration
└── requirements.txt
```

## Local Setup

1. **Create and activate environment**:
   ```bash
   conda create -n job-source-agent python=3.11 -y
   conda activate job-source-agent
   pip install -r requirements.txt
   ```

2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Fill in `GEMINI_API_KEY` and `TAVILY_API_KEY` inside `.env`.

3. **Run the FastAPI server**:
   ```bash
   uvicorn app.main:app --reload
   ```
   Open `http://127.0.0.1:8000/` in your browser.

## API Usage

* **Health check**: `GET /health` $\rightarrow$ `{"status": "ok"}`
* **Batch resolution**: `POST /api/resolve`
  ```json
  {
    "urls": [
      "[https://www.linkedin.com/jobs/view/4427787182/](https://www.linkedin.com/jobs/view/4427787182/)",
      "[https://www.linkedin.com/jobs/view/4492978819/](https://www.linkedin.com/jobs/view/4492978819/)"
    ]
  }
  ```

## Batch Evaluation

Run the 20-URL evaluation benchmark:

```bash
python scripts/eval_20.py
```

Timestamped JSON and CSV reports are saved under `outputs/`.

## Deployment (Render)

This repository includes a `render.yaml` Blueprint:

1. Create a new Blueprint or Web Service on Render connected to this GitHub repository.
2. Add your secret GEMINI_API_KEY and TAVILY_API_KEY values in Render's Environment tab.
3. Deploy and verify https://linkedin-job-source-agent-wp19.onrender.com/health.