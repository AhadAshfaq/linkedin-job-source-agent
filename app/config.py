import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv(override=False)

def _get_optional_str(name: str) -> str | None:
    """Return a stripped environment variable value, or None if unset/blank."""
    raw = os.getenv(name)
    if raw is None:
        return None
    cleaned = raw.strip()
    return cleaned if cleaned else None

def _get_float(
    name: str,
    default: float,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    """Parse a float environment variable safely, enforcing optional bounds."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = float(raw.strip())
        except ValueError:
            value = default

    if min_value is not None and value < min_value:
        value = min_value
    if max_value is not None and value > max_value:
        value = max_value
    return value

def _get_int(
    name: str,
    default: int,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Parse an integer environment variable safely, enforcing optional bounds."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = int(raw.strip())
        except ValueError:
            value = default

    if min_value is not None and value < min_value:
        value = min_value
    if max_value is not None and value > max_value:
        value = max_value
    return value

@dataclass(frozen=True)
class Settings:
    """Runtime settings read from environment variables."""

    # API credentials for Gemini (ranking/verification) and Tavily (search fallback)
    gemini_api_key: str | None = _get_optional_str("GEMINI_API_KEY")
    tavily_api_key: str | None = _get_optional_str("TAVILY_API_KEY")

    # Fast Gemini model for structured JSON link ranking and page verification
    gemini_model: str = _get_optional_str("GEMINI_MODEL") or "gemini-3.5-flash-lite"

    # Network timeout (seconds) and concurrency cap for batch/URL fetching
    request_timeout: float = _get_float(
        "REQUEST_TIMEOUT_SECONDS", 15.0, min_value=1.0, max_value=120.0
    )
    max_concurrency: int = _get_int(
        "MAX_CONCURRENCY", 1, min_value=1, max_value=10
    )
    gemini_min_interval: float = _get_float(
        "GEMINI_MIN_INTERVAL_SECONDS", 2.2, min_value=0.0, max_value=30.0
    )

settings = Settings()