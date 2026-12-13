# LinkedIn Job Source Agent

A multi-stage AI agent and FastAPI web service that resolves LinkedIn job posting URLs (`1` to `10` per batch) into verified official company websites, career portals, and direct Applicant Tracking System (ATS) job boards.

## Architecture

The pipeline processes each LinkedIn job URL through three sequential stages:

1. **Stage 1 — Company & Website Resolution (`app/stage1.py`)**: Normalizes the LinkedIn URL, extracts the numeric job ID, inspects public JSON-LD/meta tags, and falls back to Tavily search plus structured Gemini extraction (`Stage1CompanyInfo`) to identify the hiring company and official root domain.
2. **Stage 2 — Career & ATS Candidate Discovery (`app/stage2.py`)**: Scans the company homepage and common career paths (`/careers`, `/jobs`, `/karriere`), extracts embedded ATS links (Ashby, Greenhouse, Lever, Workday, SmartRecruiters, Workable, Personio, BambooHR, Recruitee, Teamtailor), derives root ATS board URLs, filters out third-party job aggregators, and ranks candidates (`CareerRankingResult`).
3. **Stage 3 — Job Listings Verification (`app/stage3.py`)**: Fetches top candidate URLs, fast-paths verified ATS boards, and uses structured classification (`JobListingsVerification`) to distinguish active job boards (`success`) from general career landing pages (`partial`).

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


## 💻 How to Run Locally

1. Create and activate environment:
   ```bash
   conda create -n job-source-agent python=3.11 -y
   conda activate job-source-agent
   pip install -r requirements.txt
   ```

2. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
Fill in GEMINI_API_KEY and TAVILY_API_KEY inside .env.

3. Run the FastAPI server:
   ```bash
   uvicorn app.main:app --reload
   ```
Open http://127.0.0.1:8000/ in your browser.

## API Usage

* **Health check:** `GET /health` → `{"status": "ok"}`
* **Batch resolution:** `POST /api/resolve`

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
Timestamped JSON and CSV reports are saved under outputs/.