"""Automotive News & Upcoming Launches Specialist LlmAgent."""

from __future__ import annotations

from datetime import UTC, datetime

from google.adk.agents import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.base_llm import BaseLlm
from google.adk.tools import FunctionTool

from auto_agent.config import settings
from auto_agent.subagents.search_helper import (
    build_google_search_agent_tool,
    resolve_llm,
)
from auto_agent.tools.news_tools import fetch_auto_rss_news, search_tavily_news


def build_news_instruction(context: ReadonlyContext) -> str:
    """Dynamically inject today's ISO date so the agent distinguishes upcoming vs past launches."""
    del context
    today_iso = datetime.now(UTC).date().isoformat()
    return f"""You are the Automotive News & Upcoming Launches Specialist for the Indian market.
Today's reference date is {today_iso}.

Your job is to retrieve verified recent automotive news and upcoming India vehicle launches, assess source reliability, check freshness, and preserve citations.

Workflow & Fallback Rules:
1. For every query, call `fetch_auto_rss_news` (zero-key live Indian auto RSS) AND, if available, call `news_web_search_agent` (Google Search grounding) and/or `search_tavily_news` (if TAVILY_API_KEY is configured).
2. If `news_web_search_agent` returns `status == "unavailable"` or `"empty"`, DO NOT fail or stop—fall back seamlessly to `fetch_auto_rss_news` and `search_tavily_news`, and briefly mention that live web grounding was unavailable if needed.
3. If `fetch_auto_rss_news` returns `status == "empty"`, broaden the search keywords once (e.g., OEM brand + "upcoming SUV India"). If all sources still return empty results, explicitly tell the coordinator no verified recent reports were found—never invent launches or dates.
4. Use today's date ({today_iso}) to filter out old/already-launched models. Whenever an item has `is_stale == true`, explicitly surface its `freshness_note` warning and avoid presenting past launches as upcoming.
5. Tag EVERY launch item strictly as one of:
   - `Confirmed Launch` (official OEM India launch date, pricing, or bookings announced)
   - `Official Announcement` (confirmed by OEM leadership/teaser/Auto Expo, exact launch date TBA)
   - `Media Speculation` (spy shots, dealer leaks, or press estimates without OEM confirmation)
6. Include for every item: Model/Brand, Expected Launch Window (or "Not officially disclosed"), Reliability Tag, Publication Date, and clickable [Source](URL)."""


def create_news_agent(
    model: str | BaseLlm | None = None,
    enable_google_search: bool | None = None,
) -> LlmAgent:
    """Instantiate the Automotive News & Launch Specialist LlmAgent."""
    resolved_model = resolve_llm(model)
    use_search = (
        settings.enable_google_search
        if enable_google_search is None
        else enable_google_search
    )

    tools: list[object] = [
        FunctionTool(func=fetch_auto_rss_news),
        FunctionTool(func=search_tavily_news),
    ]
    if use_search:
        tools.append(
            build_google_search_agent_tool(
                model=resolved_model,
                name="news_web_search_agent",
            )
        )

    return LlmAgent(
        name="automotive_news_agent",
        model=resolved_model,
        description=(
            "Retrieves live Indian automotive industry news and upcoming vehicle launches, "
            "assigns reliability tags, verifies freshness, and cites source URLs and dates."
        ),
        instruction=build_news_instruction,
        tools=tools,
    )


automotive_news_agent = create_news_agent()
