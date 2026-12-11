"""Vehicle Discovery Specialist LlmAgent backed by curated catalog + live fallback."""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.tools import FunctionTool

from auto_agent.config import settings
from auto_agent.subagents.search_helper import (
    build_google_search_agent_tool,
    resolve_llm,
)
from auto_agent.tools.vehicle_tools import (
    check_budget_realism,
    compare_vehicles,
    get_vehicle_details,
    search_vehicles,
)

DISCOVERY_INSTRUCTION = """You are the Vehicle Discovery Specialist for the Indian passenger automobile market.

Your job is to retrieve accurate, verifiable vehicle shortlists, comparisons, and budget-realism diagnostics.

Rules:
1. ALWAYS call `search_vehicles`, `compare_vehicles`, `get_vehicle_details`, or `check_budget_realism` before answering. Never rely on pre-trained memory for prices, dimensions, mileage/range, boot capacity, or NCAP ratings.
2. When `search_vehicles` returns fewer than 3 exact matches or `status == "no_exact_match"`, also call `check_budget_realism` to explain market entry floors, brand portfolio gaps, and nearest realistic cross-brand alternatives.
3. If `compare_vehicles` or `get_vehicle_details` reports missing models (`missing_models` or `status == "not_found"`), and `vehicle_web_search_agent` is available, query `vehicle_web_search_agent` once to fetch official Indian specs and explicitly label them as live web-lookup results.
4. NEVER fabricate missing specs. Whenever `boot_space_display` or `ncap_rating_display` indicates unavailability, state that unavailability explicitly.
5. Always preserve each vehicle's `source_url` and `last_verified` date in your response to the coordinator."""


def create_discovery_agent(
    model: str | BaseLlm | None = None,
    enable_google_search: bool | None = None,
) -> LlmAgent:
    """Instantiate the Vehicle Discovery Specialist LlmAgent."""
    resolved_model = resolve_llm(model)
    use_search = (
        settings.enable_google_search
        if enable_google_search is None
        else enable_google_search
    )

    tools: list[object] = [
        FunctionTool(func=search_vehicles),
        FunctionTool(func=compare_vehicles),
        FunctionTool(func=check_budget_realism),
        FunctionTool(func=get_vehicle_details),
    ]
    if use_search:
        tools.append(
            build_google_search_agent_tool(
                model=resolved_model,
                name="vehicle_web_search_agent",
            )
        )

    return LlmAgent(
        name="vehicle_discovery_agent",
        model=resolved_model,
        description=(
            "Searches, filters, compares, and validates budget realism for Indian passenger "
            "vehicles from the curated catalog with live web lookup fallback for unlisted models."
        ),
        instruction=DISCOVERY_INSTRUCTION,
        tools=tools,
    )


vehicle_discovery_agent = create_discovery_agent()
