"""Unit tests for preference schemas, session-state partial merge, and ADK tool schemas."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.adk.tools import FunctionTool

from auto_agent.config import ENV_FILE, settings
from auto_agent.schemas import SUV_SUBCATEGORIES, CustomerPreferences
from auto_agent.tools.preference_tools import (
    PREFERENCES_STATE_KEY,
    SHORTLIST_STATE_KEY,
    get_preferences,
    reset_preferences,
    update_preferences,
)


def make_tool_context(initial_state: dict | None = None) -> SimpleNamespace:
    """Create a lightweight ToolContext stand-in exposing mutable .state dict."""
    return SimpleNamespace(state=dict(initial_state or {}), function_call_id=None)


def test_single_root_env_config_points_to_project_root() -> None:
    assert ENV_FILE.name == ".env"
    assert ENV_FILE.parent.name == "Automobile"
    assert settings.env_file == ENV_FILE
    assert not (ENV_FILE.parent / "auto_agent" / ".env").exists()


def test_partial_merge_preserves_other_constraints_scenario_4() -> None:
    ctx = make_tool_context()

    first = update_preferences(
        tool_context=ctx,
        category=["suv"],
        preferred_brands=["hyundai", "kia"],
        budget_max_lakhs=20,
        seating_capacity=5,
        fuel_types=["petrol"],
    )
    assert first["status"] == "updated"
    assert first["current_preferences"]["category"] == SUV_SUBCATEGORIES
    assert first["current_preferences"]["preferred_brands"] == ["Hyundai", "Kia"]
    assert first["current_preferences"]["fuel_types"] == ["petrol"]

    # Turn 2: customer switches petrol -> electric; other constraints must remain intact.
    second = update_preferences(
        tool_context=ctx,
        fuel_types=["ev"],
    )
    assert second["status"] == "updated"
    prefs = second["current_preferences"]
    assert prefs["fuel_types"] == ["electric"]
    assert prefs["category"] == SUV_SUBCATEGORIES
    assert prefs["preferred_brands"] == ["Hyundai", "Kia"]
    assert prefs["budget_max_lakhs"] == 20.0
    assert prefs["seating_capacity"] == 5


def test_alias_normalization_before_pydantic_validation() -> None:
    ctx = make_tool_context()
    res = update_preferences(
        tool_context=ctx,
        category=["SUV", "Compact SUV"],
        preferred_brands=["maruti", "tata motors", "M&M"],
        fuel_types=["EV", "e:HEV"],
        primary_usage=["city driving", "family use"],
        budget_min_lakhs=1200000,  # Rupees -> 12.0 lakhs
        budget_max_lakhs=2000000,  # Rupees -> 20.0 lakhs
    )
    assert res["status"] == "updated"
    prefs = res["current_preferences"]
    assert prefs["category"] == SUV_SUBCATEGORIES
    assert prefs["preferred_brands"] == ["Maruti Suzuki", "Tata", "Mahindra"]
    assert prefs["fuel_types"] == ["electric", "hybrid"]
    assert prefs["primary_usage"] == ["city", "family"]
    assert prefs["budget_min_lakhs"] == 12.0
    assert prefs["budget_max_lakhs"] == 20.0


def test_clear_fields_and_auto_clear_conflicting_old_budget_min() -> None:
    ctx = make_tool_context()
    update_preferences(
        tool_context=ctx,
        budget_min_lakhs=15.0,
        budget_max_lakhs=20.0,
        preferred_brands=["Hyundai"],
    )

    # Lowering max budget below prior min auto-clears stale min instead of failing.
    lowered = update_preferences(
        tool_context=ctx,
        budget_max_lakhs=12.0,
        clear_fields=["preferred_brands"],
    )
    assert lowered["status"] == "updated"
    assert lowered["auto_cleared_fields"] == ["budget_min_lakhs"]
    assert lowered["current_preferences"]["budget_max_lakhs"] == 12.0
    assert "budget_min_lakhs" not in lowered["current_preferences"]
    assert "preferred_brands" not in lowered["current_preferences"]


def test_clarification_gate_and_carve_outs() -> None:
    # Scenario 5: "I want a premium family car. What should I buy?"
    ctx_vague = make_tool_context()
    update_preferences(
        tool_context=ctx_vague,
        primary_usage=["family"],
        priorities=["premium"],
    )
    vague_status = get_preferences(tool_context=ctx_vague, query_intent="purchase_recommendation")
    assert vague_status["needs_clarification"] is True
    assert "budget_max_lakhs" in vague_status["missing_core_fields"]

    # Scenario 3 carve-out: upcoming launches do NOT require budget_max_lakhs.
    ctx_news = make_tool_context()
    update_preferences(
        tool_context=ctx_news,
        category=["suv"],
        preferred_brands=["Mahindra", "Tata"],
        purchase_timeline_months=6,
    )
    news_status = get_preferences(tool_context=ctx_news, query_intent="upcoming_launches")
    assert news_status["needs_clarification"] is False
    assert news_status["missing_core_fields"] == []

    # Explicit model comparison carve-out: comparing >=2 models does NOT require budget_max_lakhs.
    ctx_cmp = make_tool_context()
    update_preferences(
        tool_context=ctx_cmp,
        explicit_models_to_compare=["Hyundai Creta", "Kia Seltos"],
    )
    cmp_status = get_preferences(tool_context=ctx_cmp, query_intent="model_comparison")
    assert cmp_status["needs_clarification"] is False


def test_invalid_inputs_return_structured_error_without_corrupting_state() -> None:
    ctx = make_tool_context({PREFERENCES_STATE_KEY: {"budget_max_lakhs": 15.0}})

    bad_cat = update_preferences(tool_context=ctx, category=["spaceship"])
    assert bad_cat["status"] == "error"
    assert ctx.state[PREFERENCES_STATE_KEY] == {"budget_max_lakhs": 15.0}

    bad_budget = update_preferences(tool_context=ctx, budget_min_lakhs=25.0, budget_max_lakhs=10.0)
    assert bad_budget["status"] == "error"

    bad_intent = get_preferences(tool_context=ctx, query_intent="invalid_mode")
    assert bad_intent["status"] == "error"


def test_reset_preferences_clears_preferences_and_shortlist() -> None:
    ctx = make_tool_context(
        {
            PREFERENCES_STATE_KEY: {"budget_max_lakhs": 18.0},
            SHORTLIST_STATE_KEY: ["hyundai-creta"],
        }
    )
    res = reset_preferences(tool_context=ctx)
    assert res["status"] == "reset"
    assert ctx.state[PREFERENCES_STATE_KEY] == {}
    assert SHORTLIST_STATE_KEY not in ctx.state


def test_pydantic_schema_rejects_negative_budget() -> None:
    with pytest.raises(ValueError):
        CustomerPreferences(budget_max_lakhs=-5)


def test_hyphen_underscore_and_string_budget_normalization() -> None:
    prefs = CustomerPreferences(
        category=["mid-size-suv", "7_seater_suv"],
        preferred_brands=["tata-motors", "jsw-mg"],
        fuel_types=["electric vehicle"],
        budget_min_lakhs="₹12.5 lakh",
        budget_max_lakhs="1.2 crore",
    )
    assert prefs.category == ["midsize_suv", "three_row_suv"]
    assert prefs.preferred_brands == ["Tata", "MG"]
    assert prefs.fuel_types == ["electric"]
    assert prefs.budget_min_lakhs == 12.5
    assert prefs.budget_max_lakhs == 120.0


async def test_adk_function_tool_runtime_injection_and_validation() -> None:
    ctx = make_tool_context()
    update_tool = FunctionTool(func=update_preferences)
    get_tool = FunctionTool(func=get_preferences)
    reset_tool = FunctionTool(func=reset_preferences)

    for tool, fn in (
        (update_tool, update_preferences),
        (get_tool, get_preferences),
        (reset_tool, reset_preferences),
    ):
        declaration = tool._get_declaration()
        assert declaration is not None
        assert declaration.name == fn.__name__
        if declaration.parameters and declaration.parameters.properties:
            assert "tool_context" not in declaration.parameters.properties

    res = await update_tool.run_async(
        args={"category": ["suv"], "budget_max_lakhs": 20, "fuel_types": ["ev"]},
        tool_context=ctx,
    )
    assert res["status"] == "updated"
    assert res["current_preferences"]["category"] == SUV_SUBCATEGORIES
    assert res["current_preferences"]["fuel_types"] == ["electric"]

    fetched = await get_tool.run_async(
        args={"query_intent": "purchase_recommendation"},
        tool_context=ctx,
    )
    assert fetched["needs_clarification"] is False
    assert fetched["current_preferences"]["budget_max_lakhs"] == 20.0
