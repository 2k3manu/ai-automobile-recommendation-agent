"""Root Hub-and-Spoke Automobile Consultant agent exposed for ADK Web and Runner."""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.tools import AgentTool, FunctionTool

from auto_agent.prompts import build_root_instruction
from auto_agent.subagents.discovery_agent import create_discovery_agent
from auto_agent.subagents.news_agent import create_news_agent
from auto_agent.subagents.search_helper import resolve_llm
from auto_agent.tools.preference_tools import (
    get_preferences,
    reset_preferences,
    update_preferences,
)


def create_root_agent(
    model: str | BaseLlm | None = None,
    enable_google_search: bool | None = None,
) -> LlmAgent:
    """Construct the root Hub-and-Spoke Automobile Consultant LlmAgent."""
    resolved_model = resolve_llm(model)
    discovery_agent = create_discovery_agent(
        model=resolved_model,
        enable_google_search=enable_google_search,
    )
    news_agent = create_news_agent(
        model=resolved_model,
        enable_google_search=enable_google_search,
    )

    return LlmAgent(
        name="automobile_consultant",
        model=resolved_model,
        description=(
            "Intelligent Indian automobile consultant that manages customer preferences, "
            "recommends and compares vehicles, retrieves live launch news, and provides "
            "Buy-Now vs. Wait decision support."
        ),
        instruction=build_root_instruction,
        tools=[
            FunctionTool(func=update_preferences),
            FunctionTool(func=get_preferences),
            FunctionTool(func=reset_preferences),
            AgentTool(agent=discovery_agent),
            AgentTool(agent=news_agent),
        ],
    )


root_agent = create_root_agent()
