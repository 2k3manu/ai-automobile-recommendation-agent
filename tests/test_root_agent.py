"""Wiring, prompt injection, and ADK AgentLoader smoke tests for root_agent."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

from google.adk.agents import LlmAgent
from google.adk.cli.utils.agent_loader import AgentLoader
from google.adk.tools import AgentTool, FunctionTool

from auto_agent.agent import create_root_agent, root_agent
from auto_agent.config import PROJECT_ROOT
from auto_agent.prompts import build_root_instruction
from auto_agent.tools.preference_tools import PREFERENCES_STATE_KEY


def test_root_agent_wires_function_tools_and_specialist_agent_tools() -> None:
    assert isinstance(root_agent, LlmAgent)
    assert root_agent.name == "automobile_consultant"
    assert len(root_agent.tools) == 5

    fn_tools = [t for t in root_agent.tools if isinstance(t, FunctionTool)]
    agent_tools = [t for t in root_agent.tools if isinstance(t, AgentTool)]
    assert len(fn_tools) == 3
    assert len(agent_tools) == 2

    declared_names = []
    for tool in root_agent.tools:
        decl = tool._get_declaration()
        assert decl is not None
        assert decl.name
        declared_names.append(decl.name)

    assert set(declared_names) == {
        "update_preferences",
        "get_preferences",
        "reset_preferences",
        "vehicle_discovery_agent",
        "automotive_news_agent",
    }


def test_create_root_agent_respects_search_flag_override() -> None:
    offline_safe = create_root_agent(enable_google_search=False)
    agent_tools = [t for t in offline_safe.tools if isinstance(t, AgentTool)]
    discovery = next(t.agent for t in agent_tools if t.agent.name == "vehicle_discovery_agent")
    news = next(t.agent for t in agent_tools if t.agent.name == "automotive_news_agent")

    assert len(discovery.tools) == 4
    assert len(news.tools) == 2


def test_root_instruction_injects_today_iso_and_session_preferences() -> None:
    today_iso = datetime.now(UTC).date().isoformat()
    ctx = SimpleNamespace(
        state={
            PREFERENCES_STATE_KEY: {
                "preferred_brands": ["Hyundai", "Kia"],
                "budget_max_lakhs": 20.0,
                "fuel_types": ["electric"],
            }
        }
    )
    rendered = build_root_instruction(ctx)
    assert today_iso in rendered
    assert "Hyundai" in rendered
    assert "20.0" in rendered
    assert "needs_clarification == True" in rendered
    assert "Buy-Now vs. Wait" in rendered


def test_adk_agent_loader_discovers_and_loads_auto_agent() -> None:
    loader = AgentLoader(agents_dir=str(PROJECT_ROOT))
    agents = loader.list_agents()
    assert "auto_agent" in agents

    loaded = loader.load_agent("auto_agent")
    assert isinstance(loaded, LlmAgent)
    assert loaded.name == "automobile_consultant"

    detailed = loader.list_agents_detailed()
    auto_meta = next((item for item in detailed if item["name"] == "auto_agent"), None)
    assert auto_meta is not None
    assert auto_meta["root_agent_name"] == "automobile_consultant"
    assert auto_meta["language"] == "python"
