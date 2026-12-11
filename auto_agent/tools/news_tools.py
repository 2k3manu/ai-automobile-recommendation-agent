"""Live Indian automotive news & upcoming launch retrieval tools with freshness checks."""

from __future__ import annotations

import calendar
import html
import os
import re
from datetime import UTC, date, datetime
from time import struct_time
from typing import Any
from urllib.parse import quote_plus

import feedparser
import httpx
from tavily import TavilyClient
from tavily.errors import (
    BadRequestError,
    ForbiddenError,
    InvalidAPIKeyError,
    MissingAPIKeyError,
    UsageLimitExceededError,
)
from tavily.errors import TimeoutError as TavilyTimeoutError

from auto_agent.config import load_settings
from auto_agent.schemas import NewsLaunchItem, ReliabilityTag, normalize_brands

RUSHLANE_FEED_URL = "https://www.rushlane.com/feed"
GOOGLE_NEWS_RSS_TEMPLATE = (
    "https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
)

INDIAN_AUTO_DOMAINS: list[str] = [
    "autocarindia.com",
    "carwale.com",
    "cardekho.com",
    "rushlane.com",
    "overdrive.in",
    "zigwheels.com",
    "cars.tatamotors.com",
    "ev.tatamotors.com",
    "auto.mahindra.com",
    "hyundai.com",
    "kia.com",
    "marutisuzuki.com",
    "toyotabharat.com",
    "mgmotor.co.in",
    "hondacarindia.com",
]

_SPECULATION_PATTERNS = re.compile(
    r"\b(spied|spy shots?|spotted testing|rumou?r(?:ed)?|expected to|likely to|"
    r"could launch|may launch|speculat(?:ed|ion)|render(?:ing)?|leak(?:ed)?)\b",
    re.IGNORECASE,
)
_CONFIRMED_PATTERNS = re.compile(
    r"\b(officially launched|launched in india|price announced|bookings open|"
    r"launch date confirmed|deliveries begin|confirmed to launch|arriving on)\b",
    re.IGNORECASE,
)
_OFFICIAL_PATTERNS = re.compile(
    r"\b(officially confirmed|official teaser|teased|teaser|unveiled|unveils|"
    r"showcased|investor presentation|confirmed for india|announces)\b",
    re.IGNORECASE,
)
_WINDOW_PATTERNS = re.compile(
    r"\b((?:Q[1-4]|H[12]|early|mid|late)[-\s]+20\d{2}|"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
    r"\s+20\d{2}|next\s+\d+\s+months?|202[6-8])\b",
    re.IGNORECASE,
)

_MONTH_MAP = {month.lower(): idx for idx, month in enumerate(calendar.month_name) if month}

_KNOWN_BRAND_TOKENS = [
    "Maruti Suzuki",
    "Tata",
    "Mahindra",
    "Hyundai",
    "Kia",
    "Toyota",
    "Honda",
    "MG",
    "Skoda",
    "Volkswagen",
    "Renault",
    "Nissan",
    "Citroen",
    "BYD",
]


def _build_http_client(timeout_seconds: float) -> httpx.Client:
    return httpx.Client(
        timeout=timeout_seconds,
        follow_redirects=True,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (compatible; AutoAgentNewsBot/1.0; +https://localhost)"
            )
        },
    )


def _clean_html(raw_text: str | None) -> str:
    if not raw_text:
        return ""
    text = html.unescape(raw_text)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_struct_or_iso_date(entry: Any) -> str:
    parsed_tuple = entry.get("published_parsed") or entry.get("updated_parsed")
    if isinstance(parsed_tuple, struct_time):
        return f"{parsed_tuple.tm_year:04d}-{parsed_tuple.tm_mon:02d}-{parsed_tuple.tm_mday:02d}"

    raw_date = str(entry.get("published") or entry.get("published_date") or "").strip()
    if raw_date:
        iso_match = re.search(r"(20\d{2}-\d{2}-\d{2})", raw_date)
        if iso_match:
            return iso_match.group(1)
    return "Date unavailable"


def classify_reliability_tag(title: str, summary: str = "") -> ReliabilityTag:
    """Assign a conservative reliability label based on title and summary phrasing."""
    combined = f"{title} {summary}".strip()
    if _SPECULATION_PATTERNS.search(combined):
        return "Media Speculation"
    if _CONFIRMED_PATTERNS.search(combined):
        return "Confirmed Launch"
    if _OFFICIAL_PATTERNS.search(combined):
        return "Official Announcement"
    return "Media Speculation"


def _extract_launch_window(text: str) -> str | None:
    match = _WINDOW_PATTERNS.search(text)
    return match.group(1).strip() if match else None


def _infer_brand(text: str, preferred_brands: list[str] | None = None) -> str:
    lowered = text.lower()
    for brand in (preferred_brands or []) + _KNOWN_BRAND_TOKENS:
        if brand.lower() in lowered or (brand == "Maruti Suzuki" and "maruti" in lowered):
            return brand
    return preferred_brands[0] if preferred_brands else "Indian Auto OEM"


def _infer_model_name(title: str, brand: str) -> str:
    cleaned = re.sub(r"\s+-\s+[^-]+$", "", title).strip()
    if brand != "Indian Auto OEM":
        pattern = re.compile(
            rf"\b{re.escape(brand)}\s+([A-Za-z0-9.\-]+(?:\s+[A-Za-z0-9.\-]+)?)",
            re.IGNORECASE,
        )
        match = pattern.search(cleaned)
        if match:
            candidate = match.group(1).strip()
            if len(candidate) >= 2:
                return f"{brand} {candidate}"
    return cleaned[:60] or "Upcoming Model"


def _is_window_in_past(window_text: str | None, ref_date: date) -> bool:
    if not window_text:
        return False
    lowered = window_text.lower()
    year_match = re.search(r"(20\d{2})", lowered)
    if not year_match:
        return False
    year = int(year_match.group(1))
    if year < ref_date.year:
        return True
    if year > ref_date.year:
        return False

    q_match = re.search(r"\bq([1-4])\b", lowered)
    if q_match:
        quarter_end_month = int(q_match.group(1)) * 3
        return quarter_end_month < ref_date.month

    for month_name, month_num in _MONTH_MAP.items():
        if month_name in lowered:
            return month_num < ref_date.month
    return False


def evaluate_launch_freshness(
    items: list[NewsLaunchItem],
    max_age_days: int = 90,
    reference_date: date | None = None,
) -> list[NewsLaunchItem]:
    """Internal Python helper: flag stale articles/past windows and sort fresh-first."""
    ref_date = reference_date or datetime.now(UTC).date()
    evaluated: list[NewsLaunchItem] = []

    for item in items:
        is_stale = False
        notes: list[str] = []

        if item.published_date == "Date unavailable":
            is_stale = True
            notes.append("Publication date unavailable — verify recency before relying on launch window.")
        else:
            try:
                pub_date = date.fromisoformat(item.published_date)
                age_days = (ref_date - pub_date).days
                if age_days > max_age_days:
                    is_stale = True
                    notes.append(
                        f"Potentially outdated ({age_days} days old; >{max_age_days}-day freshness window) — verify current OEM status."
                    )
                elif age_days < 0:
                    notes.append("Published today/recent timezone offset.")
                else:
                    notes.append(f"Fresh ({age_days} days old).")
            except ValueError:
                is_stale = True
                notes.append("Unrecognized publication date format — verify recency manually.")

        if _is_window_in_past(item.expected_launch_window, ref_date):
            is_stale = True
            notes.append(
                f"Expected window ({item.expected_launch_window}) is in the past relative to {ref_date.isoformat()} — verify whether launched or delayed."
            )

        evaluated.append(
            item.model_copy(
                update={
                    "is_stale": is_stale,
                    "freshness_note": " ".join(notes),
                }
            )
        )

    evaluated.sort(
        key=lambda x: (
            x.is_stale,
            -(date.fromisoformat(x.published_date).toordinal() if re.fullmatch(r"\d{4}-\d{2}-\d{2}", x.published_date) else 0),
        )
    )
    return evaluated


def _deduplicate_items(items: list[NewsLaunchItem]) -> list[NewsLaunchItem]:
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    unique: list[NewsLaunchItem] = []
    for item in items:
        norm_title = re.sub(r"[^a-z0-9]", "", item.title.lower())
        if item.source_url in seen_urls or (norm_title and norm_title in seen_titles):
            continue
        seen_urls.add(item.source_url)
        if norm_title:
            seen_titles.add(norm_title)
        unique.append(item)
    return unique


def _parse_google_news_rss(
    xml_text: str,
    preferred_brands: list[str] | None = None,
) -> list[NewsLaunchItem]:
    feed = feedparser.parse(xml_text)
    items: list[NewsLaunchItem] = []
    for entry in getattr(feed, "entries", []):
        raw_title = _clean_html(entry.get("title"))
        link = str(entry.get("link") or "").strip()
        if not raw_title or not link:
            continue

        source_obj = entry.get("source")
        source_name = (
            str(source_obj.get("title")).strip()
            if isinstance(source_obj, dict) and source_obj.get("title")
            else "Google News India"
        )
        summary = _clean_html(entry.get("summary") or entry.get("description")) or raw_title
        combined = f"{raw_title} {summary}"
        brand = _infer_brand(combined, preferred_brands)
        items.append(
            NewsLaunchItem(
                title=raw_title,
                brand=brand,
                model_name=_infer_model_name(raw_title, brand),
                expected_launch_window=_extract_launch_window(combined),
                reliability_tag=classify_reliability_tag(raw_title, summary),
                source_name=source_name,
                source_url=link,
                published_date=_parse_struct_or_iso_date(entry),
                summary=summary[:320],
            )
        )
    return items


def _parse_rushlane_rss(
    xml_text: str,
    keywords: list[str],
    preferred_brands: list[str] | None = None,
) -> list[NewsLaunchItem]:
    feed = feedparser.parse(xml_text)
    items: list[NewsLaunchItem] = []
    for entry in getattr(feed, "entries", []):
        raw_title = _clean_html(entry.get("title"))
        link = str(entry.get("link") or "").strip()
        summary = _clean_html(entry.get("summary") or entry.get("description")) or raw_title
        if not raw_title or not link:
            continue

        combined = f"{raw_title} {summary}"
        lowered = combined.lower()
        if keywords and not any(tok in lowered for tok in keywords):
            continue

        brand = _infer_brand(combined, preferred_brands)
        items.append(
            NewsLaunchItem(
                title=raw_title,
                brand=brand,
                model_name=_infer_model_name(raw_title, brand),
                expected_launch_window=_extract_launch_window(combined),
                reliability_tag=classify_reliability_tag(raw_title, summary),
                source_name="RushLane",
                source_url=link,
                published_date=_parse_struct_or_iso_date(entry),
                summary=summary[:320],
            )
        )
    return items


def _build_rss_query_string(query: str, brands: list[str] | None, days_back: int) -> str:
    parts = [query.strip()]
    if brands:
        brand_clause = " OR ".join(f'"{b}"' for b in brands)
        if not any(b.lower() in query.lower() for b in brands):
            parts.append(f"({brand_clause})")
    if "india" not in query.lower():
        parts.append("India")
    parts.append(f"when:{days_back}d")
    return " ".join(parts)


def _fetch_rss_xml(
    client: httpx.Client,
    url: str,
    feed_label: str,
    feed_errors: list[str],
) -> str | None:
    try:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.text
    except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.RequestError) as exc:
        feed_errors.append(f"{feed_label} failed: {type(exc).__name__}: {exc}")
        return None


def fetch_auto_rss_news(
    query: str,
    brands: list[str] | None = None,
    days_back: int = 90,
    max_items: int = 8,
) -> dict[str, Any]:
    """Fetch recent Indian automotive news and upcoming launch reports from zero-key RSS feeds.

    Args:
        query: Search topic (e.g., "upcoming Mahindra Tata SUV launch").
        brands: Optional preferred OEM names to prioritize (e.g., ["Mahindra", "Tata"]).
        days_back: Freshness lookback window in days (1-365, default 90).
        max_items: Maximum number of news items to return (1-20, default 8).
    """
    if not query or not query.strip():
        return {"status": "error", "source_type": "rss", "items": [], "message": "query cannot be empty."}
    if days_back < 1 or days_back > 365:
        return {"status": "error", "source_type": "rss", "items": [], "message": "days_back must be 1-365."}
    if max_items < 1 or max_items > 20:
        return {"status": "error", "source_type": "rss", "items": [], "message": "max_items must be 1-20."}

    norm_brands = normalize_brands(brands)
    runtime_settings = load_settings()
    today_iso = datetime.now(UTC).date().isoformat()
    feed_errors: list[str] = []
    collected: list[NewsLaunchItem] = []

    keyword_tokens = [
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9.]+", f"{query} {' '.join(norm_brands or [])}")
        if len(tok) >= 3 and tok.lower() not in {"upcoming", "cars", "india", "launch", "launches", "news", "next", "months"}
    ]

    try:
        with _build_http_client(runtime_settings.http_timeout_seconds) as client:
            gnews_query = _build_rss_query_string(query, norm_brands, days_back)
            gnews_url = GOOGLE_NEWS_RSS_TEMPLATE.format(query=quote_plus(gnews_query))
            gnews_xml = _fetch_rss_xml(client, gnews_url, "Google News RSS", feed_errors)
            if gnews_xml is not None:
                collected.extend(_parse_google_news_rss(gnews_xml, norm_brands))

            # Broadened single retry on Google News RSS if initial query returned zero items.
            if not collected and not feed_errors:
                broad_query = (
                    f"{' OR '.join(norm_brands)} upcoming car SUV India when:{max(days_back, 180)}d"
                    if norm_brands
                    else f"upcoming car SUV launch India when:{max(days_back, 180)}d"
                )
                retry_url = GOOGLE_NEWS_RSS_TEMPLATE.format(query=quote_plus(broad_query))
                retry_xml = _fetch_rss_xml(client, retry_url, "Google News RSS retry", feed_errors)
                if retry_xml is not None:
                    collected.extend(_parse_google_news_rss(retry_xml, norm_brands))

            rush_xml = _fetch_rss_xml(client, RUSHLANE_FEED_URL, "RushLane RSS", feed_errors)
            if rush_xml is not None:
                collected.extend(_parse_rushlane_rss(rush_xml, keyword_tokens, norm_brands))
    except (httpx.HTTPError, OSError, ValueError) as exc:
        return {
            "status": "error",
            "source_type": "rss",
            "retrieved_at": today_iso,
            "items": [],
            "feed_errors": [f"{type(exc).__name__}: {exc}"],
        }

    unique_items = _deduplicate_items(collected)
    evaluated = evaluate_launch_freshness(
        unique_items,
        max_age_days=min(days_back, runtime_settings.news_max_age_days)
        if days_back <= runtime_settings.news_max_age_days
        else days_back,
    )[:max_items]

    stale_count = sum(1 for item in evaluated if item.is_stale)
    if not evaluated and feed_errors and len(feed_errors) >= 2:
        status = "error"
    elif not evaluated:
        status = "empty"
    else:
        status = "ok"

    return {
        "status": status,
        "source_type": "rss",
        "retrieved_at": today_iso,
        "item_count": len(evaluated),
        "stale_count": stale_count,
        "items": [item.model_dump() for item in evaluated],
        "feed_errors": feed_errors,
    }


def search_tavily_news(
    query: str,
    brands: list[str] | None = None,
    days_back: int = 90,
    max_results: int = 6,
) -> dict[str, Any]:
    """Search Indian automotive news via Tavily API when TAVILY_API_KEY is configured.

    Args:
        query: Search query (e.g., "upcoming Mahindra SUV launch India 2026 2027").
        brands: Optional OEM brand filter list.
        days_back: Recency filter in days (1-365, default 90).
        max_results: Maximum articles to retrieve (1-10, default 6).
    """
    if not query or not query.strip():
        return {"status": "error", "source_type": "tavily", "items": [], "message": "query cannot be empty."}
    if days_back < 1 or days_back > 365:
        return {"status": "error", "source_type": "tavily", "items": [], "message": "days_back must be 1-365."}
    if max_results < 1 or max_results > 10:
        return {"status": "error", "source_type": "tavily", "items": [], "message": "max_results must be 1-10."}

    api_key = (os.getenv("TAVILY_API_KEY") or "").strip()
    today_iso = datetime.now(UTC).date().isoformat()
    if not api_key:
        return {
            "status": "not_configured",
            "source_type": "tavily",
            "retrieved_at": today_iso,
            "items": [],
            "message": "TAVILY_API_KEY is not configured; rely on fetch_auto_rss_news or google_search_agent.",
        }

    norm_brands = normalize_brands(brands)
    scoped_query = query.strip()
    if norm_brands and not any(b.lower() in scoped_query.lower() for b in norm_brands):
        scoped_query = f"{' '.join(norm_brands)} {scoped_query}"
    if "india" not in scoped_query.lower():
        scoped_query = f"{scoped_query} India"

    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=scoped_query,
            search_depth="basic",
            topic="news",
            days=days_back,
            max_results=max_results,
            include_domains=INDIAN_AUTO_DOMAINS,
        )
    except (
        BadRequestError,
        ForbiddenError,
        InvalidAPIKeyError,
        MissingAPIKeyError,
        TavilyTimeoutError,
        UsageLimitExceededError,
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:
        return {
            "status": "error",
            "source_type": "tavily",
            "retrieved_at": today_iso,
            "items": [],
            "message": f"Tavily request failed ({type(exc).__name__}): {exc}",
        }

    parsed_items: list[NewsLaunchItem] = []
    for result in response.get("results", []):
        title = _clean_html(result.get("title"))
        url = str(result.get("url") or "").strip()
        if not title or not url:
            continue
        snippet = _clean_html(result.get("content")) or title
        combined = f"{title} {snippet}"
        brand = _infer_brand(combined, norm_brands)
        pub_date = _parse_struct_or_iso_date(result)
        domain_match = re.search(r"https?://(?:www\.)?([^/]+)", url)
        source_name = domain_match.group(1) if domain_match else "Tavily Web Result"

        parsed_items.append(
            NewsLaunchItem(
                title=title,
                brand=brand,
                model_name=_infer_model_name(title, brand),
                expected_launch_window=_extract_launch_window(combined),
                reliability_tag=classify_reliability_tag(title, snippet),
                source_name=source_name,
                source_url=url,
                published_date=pub_date,
                summary=snippet[:320],
            )
        )

    unique_items = _deduplicate_items(parsed_items)
    evaluated = evaluate_launch_freshness(unique_items, max_age_days=days_back)[:max_results]
    return {
        "status": "ok" if evaluated else "empty",
        "source_type": "tavily",
        "retrieved_at": today_iso,
        "item_count": len(evaluated),
        "stale_count": sum(1 for item in evaluated if item.is_stale),
        "items": [item.model_dump() for item in evaluated],
    }
