"""Runs batch evaluation on sample LinkedIn URLs and writes JSON and CSV reports."""

from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agent import resolve_batch  

def load_urls(path: Path) -> list[str]:
    """Load non-empty, non-comment URLs from a text file."""
    if not path.exists():
        raise FileNotFoundError(f"URL file not found: {path}")
    urls: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            urls.append(stripped)
    return urls

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LinkedIn Job Source Agent on URLs.")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample_20_urls.txt",
        help="Path to text file containing LinkedIn job URLs (one per line).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum number of URLs to evaluate (default: 20).",
    )
    args = parser.parse_args()

    urls = load_urls(args.input)[: args.limit]
    if not urls:
        print(f"No URLs found in {args.input}")
        sys.exit(1)

    print(f"Running evaluation on {len(urls)} URL(s) from {args.input}...")
    response = resolve_batch(urls)

    success_rate = (response.succeeded / response.total * 100.0) if response.total else 0.0
    partial_rate = (response.partial / response.total * 100.0) if response.total else 0.0
    failed_rate = (response.failed / response.total * 100.0) if response.total else 0.0

    print("\n=== Evaluation Summary ===")
    print(f"Total URLs : {response.total}")
    print(f"Succeeded  : {response.succeeded} ({success_rate:.1f}%)")
    print(f"Partial    : {response.partial} ({partial_rate:.1f}%)")
    print(f"Failed     : {response.failed} ({failed_rate:.1f}%)")

    outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    json_path = outputs_dir / f"eval_{len(urls)}urls_{stamp}.json"
    csv_path = outputs_dir / f"eval_{len(urls)}urls_{stamp}.csv"

    report_payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total": response.total,
        "succeeded": response.succeeded,
        "partial": response.partial,
        "failed": response.failed,
        "success_rate_pct": round(success_rate, 2),
        "results": [r.model_dump() for r in response.results],
    }
    json_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = [
        "status",
        "input_url",
        "job_id",
        "company_name",
        "company_website",
        "career_page_url",
        "job_listings_url",
        "ats_provider",
        "notes",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in response.results:
            writer.writerow({k: r.model_dump().get(k, "") for k in fieldnames})

    print(f"\nSaved JSON report: {json_path}")
    print(f"Saved CSV report : {csv_path}")

if __name__ == "__main__":
    main()