"""Centralized runtime configuration loaded from the single root .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

# Load the single root .env file once without overriding explicit process env vars.
load_dotenv(dotenv_path=ENV_FILE, override=False)
os.environ.setdefault("GOOGLE_GENAI_USE_ENTERPRISE", "FALSE")


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(raw: str | None, default: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _parse_float(raw: str | None, default: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings resolved from environment variables."""

    project_root: Path
    env_file: Path
    catalog_path: Path
    gemini_model: str
    enable_google_search: bool
    news_max_age_days: int
    http_timeout_seconds: float
    tavily_api_key: str | None
    has_google_api_key: bool


def load_settings(reload_env: bool = False) -> Settings:
    """Build a Settings snapshot from the current environment."""
    if reload_env:
        load_dotenv(dotenv_path=ENV_FILE, override=False)

    tavily_key = (os.getenv("TAVILY_API_KEY") or "").strip() or None
    google_key = (os.getenv("GOOGLE_API_KEY") or "").strip()

    return Settings(
        project_root=PROJECT_ROOT,
        env_file=ENV_FILE,
        catalog_path=PROJECT_ROOT / "data" / "indian_vehicles.json",
        gemini_model=(os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip(),
        enable_google_search=_parse_bool(os.getenv("ENABLE_GOOGLE_SEARCH"), default=True),
        news_max_age_days=max(1, _parse_int(os.getenv("NEWS_MAX_AGE_DAYS"), default=90)),
        http_timeout_seconds=max(1.0, _parse_float(os.getenv("HTTP_TIMEOUT_SECONDS"), default=8.0)),
        tavily_api_key=tavily_key,
        has_google_api_key=bool(google_key),
    )


settings = load_settings()
