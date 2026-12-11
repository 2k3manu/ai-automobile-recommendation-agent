"""Shared isolated Google Search AgentTool helper with grounding-URL preservation."""

from __future__ import annotations

from typing import Any

import httpx
from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.base_llm import BaseLlm
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import ToolContext, google_search
from google.adk.tools.google_search_agent_tool import GoogleSearchAgentTool
from google.genai import types
from google.genai.errors import APIError

from auto_agent.config import settings


def resolve_llm(model: str | BaseLlm | None = None) -> BaseLlm:
    """Resolve a model name or BaseLlm into a retry-hardened Gemini instance."""
    if isinstance(model, BaseLlm):
        return model
    model_name = (model or settings.gemini_model).strip()
    return Gemini(
        model=model_name,
        retry_options=types.HttpRetryOptions(initial_delay=2.0, attempts=5),
    )


def append_grounding_sources_after_model(
    callback_context: CallbackContext,
    llm_response: LlmResponse,
) -> LlmResponse:
    """Append verified grounding_chunks URLs into response text so AgentTool never drops citations."""
    del callback_context  # Unused; metadata lives on llm_response.
    if not llm_response or llm_response.partial:
        return llm_response

    metadata = llm_response.grounding_metadata
    if not metadata or not getattr(metadata, "grounding_chunks", None):
        return llm_response

    sources: list[str] = []
    seen_uris: set[str] = set()
    for chunk in metadata.grounding_chunks:
        web = getattr(chunk, "web", None)
        uri = getattr(web, "uri", None) if web else None
        if not uri or uri in seen_uris:
            continue
        seen_uris.add(uri)
        title = getattr(web, "title", None) or uri
        sources.append(f"- [{title}]({uri})")

    if not sources:
        return llm_response

    citation_block = "\n\nVerified Grounding Sources:\n" + "\n".join(sources)
    if llm_response.content and llm_response.content.parts:
        last_part = llm_response.content.parts[-1]
        if getattr(last_part, "text", None) is not None:
            last_part.text = f"{last_part.text}{citation_block}"
        else:
            llm_response.content.parts.append(types.Part(text=citation_block))
    else:
        llm_response.content = types.Content(
            role="model",
            parts=[types.Part(text=citation_block.strip())],
        )
    return llm_response


class SafeGoogleSearchAgentTool(GoogleSearchAgentTool):
    """GoogleSearchAgentTool that catches quota/billing/network errors for graceful fallback."""

    async def run_async(
        self,
        *,
        args: dict[str, Any],
        tool_context: ToolContext,
    ) -> Any:
        try:
            result = await super().run_async(args=args, tool_context=tool_context)
        except (APIError, httpx.HTTPError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
            return {
                "status": "unavailable",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "fallback_instruction": (
                    "Google Search grounding is unavailable on the current API key or quota. "
                    "Immediately fall back to fetch_auto_rss_news and search_tavily_news (if configured)."
                ),
            }
        if not result:
            return {
                "status": "empty",
                "fallback_instruction": (
                    "Google Search returned no grounded summary. "
                    "Use fetch_auto_rss_news and search_tavily_news (if configured)."
                ),
            }
        return result


def build_google_search_agent_tool(
    model: str | BaseLlm,
    name: str = "google_search_agent",
) -> GoogleSearchAgentTool:
    """Create a single-tool google_search LlmAgent wrapped in SafeGoogleSearchAgentTool."""
    search_agent = LlmAgent(
        name=name,
        model=model,
        description=(
            "Performs live Google Search grounding to verify Indian automotive news, "
            "upcoming launches, or unlisted vehicle specs."
        ),
        instruction=(
            "You are a dedicated Google Search grounding specialist for Indian automobiles. "
            "Answer the query strictly using Google Search grounding results. "
            "Include dates, ex-showroom pricing or specs when explicitly stated in results, "
            "and never fabricate unavailable details."
        ),
        tools=[google_search],
        after_model_callback=append_grounding_sources_after_model,
    )
    return SafeGoogleSearchAgentTool(agent=search_agent)
