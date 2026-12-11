"""Tests for the curated Indian vehicle catalog, deterministic discovery tools, and ADK agent."""

from __future__ import annotations

import re
from types import SimpleNamespace

from google.adk.models.llm_response import LlmResponse
from google.adk.tools import FunctionTool, google_search
from google.adk.tools.google_search_agent_tool import GoogleSearchAgentTool
from google.genai import types

from auto_agent.schemas import VehicleRecord
from auto_agent.subagents.discovery_agent import (
    create_discovery_agent,
    vehicle_discovery_agent,
)
from auto_agent.subagents.search_helper import append_grounding_sources_after_model
from auto_agent.tools.vehicle_tools import (
    UNAVAILABLE_BOOT_TEXT,
    UNAVAILABLE_NCAP_TEXT,
    check_budget_realism,
    compare_vehicles,
    get_vehicle_details,
    load_vehicle_catalog,
    search_vehicles,
)


def test_catalog_size_schema_and_verified_urls() -> None:
    catalog = load_vehicle_catalog()
    assert 20 <= len(catalog) <= 25

    ids = [v.id for v in catalog]
    assert len(ids) == len(set(ids))

    for record in catalog:
        assert isinstance(record, VehicleRecord)
        assert record.source_url.startswith("https://")
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", record.last_verified)
        assert record.ex_showroom_min_lakhs <= record.ex_showroom_max_lakhs

    # Verify unverified NCAP and boot-space specs remain strictly null in catalog.
    assert any(v.ncap_rating is None for v in catalog)
    assert any(v.boot_space_liters is None for v in catalog)


def test_scenario_1_five_seater_suv_under_15l_tata_or_hyundai() -> None:
    res = search_vehicles(
        category=["suv"],
        preferred_brands=["Tata", "Hyundai"],
        budget_max_lakhs=15.0,
        seating_capacity=5,
    )
    assert res["status"] == "ok"
    assert res["exact_match_count"] >= 3
    names = {f"{item['brand']} {item['model']}" for item in res["matches"]}
    assert {"Tata Punch", "Tata Nexon", "Hyundai Venue"}.issubset(names)
    for item in res["matches"]:
        assert item["brand"] in {"Tata", "Hyundai"}
        assert item["ex_showroom_min_lakhs"] <= 15.0
        assert item["source_url"].startswith("https://")


def test_scenario_2_compare_creta_and_seltos_within_20l() -> None:
    res = compare_vehicles(["Hyundai Creta", "Kia Seltos"], budget_max_lakhs=20.0)
    assert res["status"] == "ok"
    assert res["missing_models"] == []
    assert len(res["compared_vehicles"]) == 2

    by_id = {v["id"]: v for v in res["compared_vehicles"]}
    assert by_id["kia-seltos"]["ncap_rating_display"] == "5-Star Bharat NCAP"
    assert by_id["kia-seltos"]["boot_space_liters"] == 447
    assert by_id["hyundai-creta"]["ncap_rating"] is None
    assert by_id["hyundai-creta"]["ncap_rating_display"] == UNAVAILABLE_NCAP_TEXT
    assert by_id["hyundai-creta"]["boot_space_liters"] == 433
    assert "20.00L" in res["budget_note"]


def test_scenario_4_ev_suv_under_20l_hyundai_kia_and_cross_brand_supplement() -> None:
    res = search_vehicles(
        category=["suv"],
        preferred_brands=["Hyundai", "Kia"],
        budget_max_lakhs=20.0,
        seating_capacity=5,
        fuel_types=["ev"],
    )
    assert res["status"] == "ok"
    exact_ids = {item["id"] for item in res["matches"]}
    assert "hyundai-creta-electric" in exact_ids

    # Since only 1 Hyundai/Kia EV SUV fits <= 20L, relaxed_matches surfaces cross-brand EVs.
    relaxed_ids = {item["id"] for item in res["relaxed_matches"]}
    assert {"tata-nexon-ev", "tata-curvv-ev", "mg-windsor-ev"}.issubset(relaxed_ids)
    assert res["relaxation_reason"] is not None


def test_brand_gap_and_conflicting_7_seater_ev_under_10l_realism() -> None:
    # Kia-only EV under 20L has no brand match, but market is realistic cross-brand.
    kia_ev = check_budget_realism(
        budget_max_lakhs=20.0,
        category=["suv"],
        fuel_types=["electric"],
        preferred_brands=["Kia"],
    )
    assert kia_ev["is_realistic"] is True
    assert kia_ev["brand_has_match"] is False
    assert kia_ev["segment_entry_price_lakhs"] == 9.79
    assert len(kia_ev["suggested_alternatives"]) >= 3

    # Impossible constraint combo: 7-seater EV SUV under 10L.
    impossible = check_budget_realism(
        budget_max_lakhs=10.0,
        category=["suv"],
        seating_capacity=7,
        fuel_types=["electric"],
    )
    assert impossible["is_realistic"] is False
    assert impossible["brand_has_match"] is False
    assert impossible["segment_entry_price_lakhs"] is None
    assert len(impossible["suggested_alternatives"]) >= 1


def test_null_specs_and_missing_model_handling() -> None:
    scorpio = get_vehicle_details("Scorpio N")
    assert scorpio["status"] == "ok"
    assert scorpio["vehicle"]["boot_space_liters"] is None
    assert scorpio["vehicle"]["boot_space_display"] == UNAVAILABLE_BOOT_TEXT

    exter = get_vehicle_details("Hyundai Exter")
    assert exter["status"] == "ok"
    assert exter["vehicle"]["ncap_rating"] is None
    assert exter["vehicle"]["ncap_rating_display"] == UNAVAILABLE_NCAP_TEXT

    missing = get_vehicle_details("Skoda Kylaq")
    assert missing["status"] == "not_found"

    partial_cmp = compare_vehicles(["Creta", "Skoda Kylaq"])
    assert partial_cmp["status"] == "partial"
    assert partial_cmp["missing_models"] == ["Skoda Kylaq"]


def test_invalid_vehicle_search_inputs_return_error() -> None:
    bad_limit = search_vehicles(limit=0)
    assert bad_limit["status"] == "error"

    bad_cat = search_vehicles(category=["spaceship"])
    assert bad_cat["status"] == "error"

    bad_bounds = search_vehicles(budget_min_lakhs=25.0, budget_max_lakhs=15.0)
    assert bad_bounds["status"] == "error"


def test_discovery_agent_tools_register_cleanly_without_tool_mixing_errors() -> None:
    agent = create_discovery_agent(enable_google_search=True)
    assert agent.name == vehicle_discovery_agent.name
    assert len(agent.tools) == 5

    function_tools = [t for t in agent.tools if isinstance(t, FunctionTool)]
    search_tools = [t for t in agent.tools if isinstance(t, GoogleSearchAgentTool)]
    assert len(function_tools) == 4
    assert len(search_tools) == 1

    # Isolated search sub-agent must contain ONLY google_search.
    isolated_agent = search_tools[0].agent
    assert isolated_agent.name == "vehicle_web_search_agent"
    assert isolated_agent.tools == [google_search]

    # Every tool on vehicle_discovery_agent must produce a valid Gemini declaration.
    for tool in agent.tools:
        decl = tool._get_declaration()
        assert decl is not None
        assert decl.name


def test_grounding_callback_appends_verified_source_urls() -> None:
    mock_chunk = SimpleNamespace(
        web=SimpleNamespace(title="Hyundai India", uri="https://www.hyundai.com/in/en")
    )
    response = LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text="Sample search answer.")]),
        grounding_metadata=types.GroundingMetadata(grounding_chunks=[mock_chunk]),
        partial=False,
    )
    updated = append_grounding_sources_after_model(SimpleNamespace(), response)
    text = updated.content.parts[-1].text
    assert "Verified Grounding Sources:" in text
    assert "[Hyundai India](https://www.hyundai.com/in/en)" in text
