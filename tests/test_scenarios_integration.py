"""End-to-end InMemoryRunner integration tests for Scenarios 1-5 and Business Use Case."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from google.adk.models._capabilities import LlmCapabilities
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types
from pydantic import Field

from auto_agent.agent import create_root_agent
from auto_agent.config import load_settings
from auto_agent.schemas import SUV_SUBCATEGORIES
from auto_agent.tools import news_tools
from auto_agent.tools.preference_tools import PREFERENCES_STATE_KEY
from auto_agent.tools.vehicle_tools import UNAVAILABLE_NCAP_TEXT

StepHandler = Callable[[LlmRequest], LlmResponse]


class ScriptedLlm(BaseLlm):
    """Deterministic BaseLlm driving real ADK InMemoryRunner, FunctionTools, and AgentTools."""

    model: str = "scripted-gemini-2.5-flash"
    queues: dict[str, list[StepHandler]] = Field(default_factory=dict)
    recorded_roles: list[str] = Field(default_factory=list)
    tool_responses_seen: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    system_instructions_seen: dict[str, list[str]] = Field(default_factory=dict)

    @property
    def capabilities(self) -> LlmCapabilities:
        return LlmCapabilities(output_schema_and_tools=True)

    @staticmethod
    def _detect_role(llm_request: LlmRequest) -> str:
        tools = llm_request.tools_dict or {}
        if "update_preferences" in tools:
            return "root"
        if "search_vehicles" in tools:
            return "discovery"
        if "fetch_auto_rss_news" in tools:
            return "news"
        return "unknown"

    def _capture_request_telemetry(self, role: str, llm_request: LlmRequest) -> None:
        self.recorded_roles.append(role)
        sys_inst = ""
        if llm_request.config and llm_request.config.system_instruction:
            sys_inst = str(llm_request.config.system_instruction)
        self.system_instructions_seen.setdefault(role, []).append(sys_inst)

        if not llm_request.contents:
            return
        last_content = llm_request.contents[-1]
        for part in last_content.parts or []:
            fn_resp = getattr(part, "function_response", None)
            if fn_resp and fn_resp.name:
                payload = fn_resp.response if isinstance(fn_resp.response, dict) else {"raw": fn_resp.response}
                self.tool_responses_seen.setdefault(fn_resp.name, []).append(payload)

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        del stream
        role = self._detect_role(llm_request)
        self._capture_request_telemetry(role, llm_request)
        queue = self.queues.get(role)
        if not queue:
            raise AssertionError(f"No scripted response remaining for role {role!r}.")
        handler = queue.pop(0)
        yield handler(llm_request)


def _fc_response(calls: list[tuple[str, dict[str, Any]]]) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_function_call(name=name, args=args) for name, args in calls],
        ),
        partial=False,
    )


def _text_response(text: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part.from_text(text=text)]),
        partial=False,
    )


def _last_tool_payload(llm_request: LlmRequest, tool_name: str) -> dict[str, Any]:
    for content in reversed(llm_request.contents or []):
        for part in content.parts or []:
            fn_resp = getattr(part, "function_response", None)
            if fn_resp and fn_resp.name == tool_name and isinstance(fn_resp.response, dict):
                return fn_resp.response
    raise AssertionError(f"Expected function_response for {tool_name!r} in llm_request.")


async def _run_turn(
    runner: InMemoryRunner,
    user_id: str,
    session_id: str,
    message: str,
) -> tuple[str, list[str], dict[str, Any]]:
    tool_calls_made: list[str] = []
    final_text = ""

    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=types.Content(role="user", parts=[types.Part.from_text(text=message)]),
    ):
        for fn_call in event.get_function_calls():
            if fn_call.name:
                tool_calls_made.append(fn_call.name)
        if event.is_final_response() and event.content and event.content.parts:
            text_chunks = [p.text for p in event.content.parts if getattr(p, "text", None)]
            if text_chunks:
                final_text = "\n".join(text_chunks)

    session = await runner.session_service.get_session(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
    )
    assert session is not None
    return final_text, tool_calls_made, dict(session.state)


async def test_e2e_scenario_1_basic_recommendation() -> None:
    def root_final_from_discovery(req: LlmRequest) -> LlmResponse:
        disc_payload = _last_tool_payload(req, "vehicle_discovery_agent")
        return _text_response(
            "Top Tata and Hyundai 5-seater SUVs under ₹15 lakh:\n"
            + str(disc_payload.get("result", ""))
        )

    def discovery_summarize(req: LlmRequest) -> LlmResponse:
        search_res = _last_tool_payload(req, "search_vehicles")
        lines = [
            f"- {m['brand']} {m['model']} ({m['ex_showroom_price_display']}) [{m['source_url']}]"
            for m in search_res["matches"][:4]
        ]
        return _text_response("\n".join(lines))

    scripted = ScriptedLlm(
        queues={
            "root": [
                lambda _: _fc_response(
                    [
                        (
                            "update_preferences",
                            {
                                "category": ["suv"],
                                "seating_capacity": 5,
                                "budget_max_lakhs": 15.0,
                                "preferred_brands": ["Tata", "Hyundai"],
                            },
                        )
                    ]
                ),
                lambda _: _fc_response(
                    [("get_preferences", {"query_intent": "purchase_recommendation"})]
                ),
                lambda _: _fc_response(
                    [
                        (
                            "vehicle_discovery_agent",
                            {
                                "request": (
                                    "Find >=3 5-seater Tata or Hyundai SUVs under ₹15 lakh ex-showroom."
                                )
                            },
                        )
                    ]
                ),
                root_final_from_discovery,
            ],
            "discovery": [
                lambda _: _fc_response(
                    [
                        (
                            "search_vehicles",
                            {
                                "category": ["suv"],
                                "preferred_brands": ["Tata", "Hyundai"],
                                "budget_max_lakhs": 15.0,
                                "seating_capacity": 5,
                            },
                        )
                    ]
                ),
                discovery_summarize,
            ],
        }
    )

    agent = create_root_agent(model=scripted, enable_google_search=False)
    runner = InMemoryRunner(agent=agent, app_name="test_s1")
    await runner.session_service.create_session(
        app_name="test_s1", user_id="u1", session_id="s1"
    )

    final_text, root_tools, state = await _run_turn(
        runner,
        "u1",
        "s1",
        "I need a 5-seater SUV under ₹15 lakh. I prefer Tata or Hyundai.",
    )

    assert root_tools == ["update_preferences", "get_preferences", "vehicle_discovery_agent"]
    assert state[PREFERENCES_STATE_KEY]["budget_max_lakhs"] == 15.0
    assert state[PREFERENCES_STATE_KEY]["category"] == SUV_SUBCATEGORIES
    assert state[PREFERENCES_STATE_KEY]["preferred_brands"] == ["Tata", "Hyundai"]

    search_outputs = scripted.tool_responses_seen["search_vehicles"]
    assert search_outputs[0]["exact_match_count"] >= 3
    assert "Tata Punch" in final_text
    assert "Hyundai Venue" in final_text
    assert "Tata Nexon" in final_text
    assert "https://" in final_text


async def test_e2e_scenario_2_brand_budget_comparison() -> None:
    def discovery_compare_reply(req: LlmRequest) -> LlmResponse:
        cmp_res = _last_tool_payload(req, "compare_vehicles")
        summary = {
            v["id"]: {
                "price": v["ex_showroom_price_display"],
                "boot": v["boot_space_display"],
                "ncap": v["ncap_rating_display"],
                "source": v["source_url"],
            }
            for v in cmp_res["compared_vehicles"]
        }
        return _text_response(json.dumps(summary) + f"\nBudget Note: {cmp_res['budget_note']}")

    scripted = ScriptedLlm(
        queues={
            "root": [
                lambda _: _fc_response(
                    [
                        (
                            "update_preferences",
                            {
                                "explicit_models_to_compare": ["Hyundai Creta", "Kia Seltos"],
                                "budget_max_lakhs": 20.0,
                            },
                        )
                    ]
                ),
                lambda _: _fc_response([("get_preferences", {"query_intent": "model_comparison"})]),
                lambda _: _fc_response(
                    [
                        (
                            "vehicle_discovery_agent",
                            {"request": "Compare Hyundai Creta and Kia Seltos within ₹20 lakh."},
                        )
                    ]
                ),
                lambda req: _text_response(
                    f"Creta vs Seltos comparison:\n{_last_tool_payload(req, 'vehicle_discovery_agent')['result']}"
                ),
            ],
            "discovery": [
                lambda _: _fc_response(
                    [
                        (
                            "compare_vehicles",
                            {"model_names": ["Hyundai Creta", "Kia Seltos"], "budget_max_lakhs": 20.0},
                        )
                    ]
                ),
                discovery_compare_reply,
            ],
        }
    )

    agent = create_root_agent(model=scripted, enable_google_search=False)
    runner = InMemoryRunner(agent=agent, app_name="test_s2")
    await runner.session_service.create_session(
        app_name="test_s2", user_id="u2", session_id="s2"
    )

    final_text, _, _ = await _run_turn(
        runner,
        "u2",
        "s2",
        "Compare the Hyundai Creta and Kia Seltos within a budget of ₹20 lakh.",
    )

    assert scripted.tool_responses_seen["get_preferences"][0]["needs_clarification"] is False
    cmp_payload = scripted.tool_responses_seen["compare_vehicles"][0]
    by_id = {v["id"]: v for v in cmp_payload["compared_vehicles"]}
    assert by_id["kia-seltos"]["ncap_rating_display"] == "5-Star Bharat NCAP"
    assert by_id["hyundai-creta"]["ncap_rating_display"] == UNAVAILABLE_NCAP_TEXT
    assert UNAVAILABLE_NCAP_TEXT in final_text
    assert "5-Star Bharat NCAP" in final_text


async def test_e2e_scenario_3_upcoming_launches_no_budget_gate(monkeypatch) -> None:
    today = datetime.now(UTC).date()
    fresh_pub = (today - timedelta(days=3)).strftime("%a, %d %b %Y 09:00:00 GMT")
    gnews_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Auto News</title>
  <item>
    <title>Tata Sierra EV official teaser released ahead of Q2 2027 debut - Autocar India</title>
    <link>https://www.autocarindia.com/car-news/tata-sierra-ev-2027</link>
    <pubDate>{fresh_pub}</pubDate>
    <source url="https://www.autocarindia.com">Autocar India</source>
    <description>Officially teased for Q2 2027 India launch.</description>
  </item>
  <item>
    <title>Mahindra XEV 9e officially launched in India; bookings open - CarWale</title>
    <link>https://www.carwale.com/news/mahindra-xev-9e-launch</link>
    <pubDate>{fresh_pub}</pubDate>
    <source url="https://www.carwale.com">CarWale</source>
    <description>Bookings open now for deliveries across India.</description>
  </item>
</channel></rss>"""
    empty_rush = '<?xml version="1.0"?><rss version="2.0"><channel></channel></rss>'

    monkeypatch.setattr(
        news_tools,
        "_build_http_client",
        lambda timeout_seconds: httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    text=gnews_xml if "news.google.com" in str(req.url) else empty_rush,
                )
            )
        ),
    )

    def news_reply(req: LlmRequest) -> LlmResponse:
        rss_res = _last_tool_payload(req, "fetch_auto_rss_news")
        lines = [
            f"- {item['model_name']} | {item['expected_launch_window']} | {item['reliability_tag']} | {item['published_date']} | {item['source_url']}"
            for item in rss_res["items"]
        ]
        return _text_response("\n".join(lines))

    scripted = ScriptedLlm(
        queues={
            "root": [
                lambda _: _fc_response(
                    [
                        (
                            "update_preferences",
                            {
                                "category": ["suv"],
                                "preferred_brands": ["Mahindra", "Tata"],
                                "purchase_timeline_months": 6,
                            },
                        )
                    ]
                ),
                lambda _: _fc_response([("get_preferences", {"query_intent": "upcoming_launches"})]),
                lambda _: _fc_response(
                    [
                        (
                            "automotive_news_agent",
                            {
                                "request": (
                                    "Find upcoming Mahindra or Tata SUV launches in India over the next 6 months."
                                )
                            },
                        )
                    ]
                ),
                lambda req: _text_response(
                    "Upcoming Launches & Buy-Now vs. Wait:\n"
                    + str(_last_tool_payload(req, "automotive_news_agent")["result"])
                    + "\nBuy-Now vs. Wait: Consider confirmed deliveries now or wait only for Official Announcement models."
                ),
            ],
            "news": [
                lambda _: _fc_response(
                    [
                        (
                            "fetch_auto_rss_news",
                            {
                                "query": "upcoming SUV launch",
                                "brands": ["Mahindra", "Tata"],
                                "days_back": 90,
                            },
                        )
                    ]
                ),
                news_reply,
            ],
        }
    )

    agent = create_root_agent(model=scripted, enable_google_search=False)
    runner = InMemoryRunner(agent=agent, app_name="test_s3")
    await runner.session_service.create_session(
        app_name="test_s3", user_id="u3", session_id="s3"
    )

    final_text, root_tools, _ = await _run_turn(
        runner,
        "u3",
        "s3",
        "I am planning to buy an SUV in the next six months. Are there any upcoming launches from Mahindra or Tata that I should consider?",
    )

    assert root_tools == ["update_preferences", "get_preferences", "automotive_news_agent"]
    assert scripted.tool_responses_seen["get_preferences"][0]["needs_clarification"] is False
    assert datetime.now(UTC).date().isoformat() in scripted.system_instructions_seen["news"][0]
    assert "Official Announcement" in final_text
    assert "Confirmed Launch" in final_text
    assert "Buy-Now vs. Wait" in final_text
    assert "https://www.autocarindia.com/car-news/tata-sierra-ev-2027" in final_text


async def test_e2e_scenario_4_multi_turn_dynamic_preference_modification() -> None:
    def discovery_summary(req: LlmRequest) -> LlmResponse:
        search_res = _last_tool_payload(req, "search_vehicles")
        exact = [f"{m['brand']} {m['model']}" for m in search_res["matches"]]
        relaxed = [f"{m['brand']} {m['model']}" for m in search_res["relaxed_matches"]]
        return _text_response(f"Exact={exact} | CrossBrand={relaxed}")

    scripted = ScriptedLlm(
        queues={
            "root": [
                # Turn 1: Petrol SUV under 20L, Hyundai/Kia, family of 5
                lambda _: _fc_response(
                    [
                        (
                            "update_preferences",
                            {
                                "category": ["suv"],
                                "preferred_brands": ["Hyundai", "Kia"],
                                "budget_max_lakhs": 20.0,
                                "seating_capacity": 5,
                                "fuel_types": ["petrol"],
                            },
                        )
                    ]
                ),
                lambda _: _fc_response([("get_preferences", {"query_intent": "purchase_recommendation"})]),
                lambda _: _fc_response(
                    [("vehicle_discovery_agent", {"request": "Petrol SUV <=20L Hyundai/Kia 5 seats"})]
                ),
                lambda req: _text_response(
                    f"Turn 1 Petrol Options: {_last_tool_payload(req, 'vehicle_discovery_agent')['result']}"
                ),
                # Turn 2: Switch petrol -> electric ONLY; budget, brands, category, seating persist!
                lambda _: _fc_response([("update_preferences", {"fuel_types": ["ev"]})]),
                lambda _: _fc_response([("get_preferences", {"query_intent": "purchase_recommendation"})]),
                lambda req: _fc_response(
                    [
                        (
                            "vehicle_discovery_agent",
                            {
                                "request": (
                                    "Updated prefs from state: "
                                    + json.dumps(_last_tool_payload(req, "get_preferences")["current_preferences"])
                                )
                            },
                        )
                    ]
                ),
                lambda req: _text_response(
                    f"Turn 2 EV Options: {_last_tool_payload(req, 'vehicle_discovery_agent')['result']}"
                ),
            ],
            "discovery": [
                # Turn 1 search
                lambda _: _fc_response(
                    [
                        (
                            "search_vehicles",
                            {
                                "category": ["suv"],
                                "preferred_brands": ["Hyundai", "Kia"],
                                "budget_max_lakhs": 20.0,
                                "seating_capacity": 5,
                                "fuel_types": ["petrol"],
                            },
                        )
                    ]
                ),
                discovery_summary,
                # Turn 2 search + budget realism for EV switch
                lambda _: _fc_response(
                    [
                        (
                            "search_vehicles",
                            {
                                "category": ["suv"],
                                "preferred_brands": ["Hyundai", "Kia"],
                                "budget_max_lakhs": 20.0,
                                "seating_capacity": 5,
                                "fuel_types": ["electric"],
                            },
                        ),
                        (
                            "check_budget_realism",
                            {
                                "budget_max_lakhs": 20.0,
                                "category": ["suv"],
                                "seating_capacity": 5,
                                "fuel_types": ["electric"],
                                "preferred_brands": ["Hyundai", "Kia"],
                            },
                        ),
                    ]
                ),
                discovery_summary,
            ],
        }
    )

    agent = create_root_agent(model=scripted, enable_google_search=False)
    runner = InMemoryRunner(agent=agent, app_name="test_s4")
    await runner.session_service.create_session(
        app_name="test_s4", user_id="u4", session_id="s4"
    )

    turn1_text, _, state_1 = await _run_turn(
        runner,
        "u4",
        "s4",
        "I need a petrol SUV under ₹20 lakh for a family of 5 from Hyundai or Kia.",
    )
    assert "Hyundai Creta" in turn1_text
    assert state_1[PREFERENCES_STATE_KEY]["fuel_types"] == ["petrol"]

    turn2_text, _, state_2 = await _run_turn(
        runner,
        "u4",
        "s4",
        "I initially wanted a petrol SUV, but I am now considering an electric vehicle. My budget remains ₹20 lakh.",
    )
    # Critical check: partial-merge preserved all other constraints across turns.
    prefs_2 = state_2[PREFERENCES_STATE_KEY]
    assert prefs_2["fuel_types"] == ["electric"]
    assert prefs_2["budget_max_lakhs"] == 20.0
    assert prefs_2["seating_capacity"] == 5
    assert prefs_2["preferred_brands"] == ["Hyundai", "Kia"]
    assert prefs_2["category"] == SUV_SUBCATEGORIES
    assert "Hyundai Creta Electric" in turn2_text
    assert "Tata Curvv.ev" in turn2_text


async def test_e2e_scenario_5_insufficient_info_clarifying_questions() -> None:
    scripted = ScriptedLlm(
        queues={
            "root": [
                lambda _: _fc_response(
                    [
                        (
                            "update_preferences",
                            {"primary_usage": ["family"], "priorities": ["premium"]},
                        )
                    ]
                ),
                lambda _: _fc_response([("get_preferences", {"query_intent": "purchase_recommendation"})]),
                lambda _: _text_response(
                    "I'd be happy to help you shortlist the best premium family car! "
                    "Before I recommend models, could you clarify:\n"
                    "1. What is your ex-showroom budget ceiling (in ₹ lakh)?\n"
                    "2. Do you need a 5-seater or 6/7-seater, and do you prefer an SUV, sedan, or MUV?\n"
                    "3. Which fuel type do you prefer (petrol, diesel, hybrid, or electric)?\n"
                    "4. Will it be used mostly in the city or for highway family trips?"
                ),
            ]
        }
    )

    agent = create_root_agent(model=scripted, enable_google_search=False)
    runner = InMemoryRunner(agent=agent, app_name="test_s5")
    await runner.session_service.create_session(
        app_name="test_s5", user_id="u5", session_id="s5"
    )

    final_text, root_tools, _ = await _run_turn(
        runner,
        "u5",
        "s5",
        "I want a premium family car. What should I buy?",
    )

    assert root_tools == ["update_preferences", "get_preferences"]
    assert "vehicle_discovery_agent" not in root_tools
    assert "automotive_news_agent" not in root_tools
    assert "discovery" not in scripted.recorded_roles
    assert "news" not in scripted.recorded_roles
    assert scripted.tool_responses_seen["get_preferences"][0]["needs_clarification"] is True
    assert "budget" in final_text.lower()


async def test_e2e_business_use_case_dual_specialist_orchestration(monkeypatch) -> None:
    today = datetime.now(UTC).date()
    fresh_pub = (today - timedelta(days=2)).strftime("%a, %d %b %Y 09:00:00 GMT")
    gnews_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Auto News</title>
  <item>
    <title>Hyundai compact EV SUV spied testing ahead of 2027 India launch - Autocar India</title>
    <link>https://www.autocarindia.com/car-news/hyundai-ev-2027</link>
    <pubDate>{fresh_pub}</pubDate>
    <source url="https://www.autocarindia.com">Autocar India</source>
    <description>Camouflaged Hyundai prototype spotted; expected in mid 2027.</description>
  </item>
</channel></rss>"""
    empty_rush = '<?xml version="1.0"?><rss version="2.0"><channel></channel></rss>'

    monkeypatch.setattr(
        news_tools,
        "_build_http_client",
        lambda timeout_seconds: httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    text=gnews_xml if "news.google.com" in str(req.url) else empty_rush,
                )
            )
        ),
    )

    scripted = ScriptedLlm(
        queues={
            "root": [
                lambda _: _fc_response(
                    [
                        (
                            "update_preferences",
                            {
                                "category": ["suv"],
                                "budget_min_lakhs": 15.0,
                                "budget_max_lakhs": 20.0,
                                "preferred_brands": ["Hyundai", "Kia"],
                                "seating_capacity": 5,
                                "space_priority": "spacious family of five",
                                "purchase_timeline_months": 6,
                            },
                        )
                    ]
                ),
                lambda _: _fc_response([("get_preferences", {"query_intent": "purchase_recommendation"})]),
                # Invoke BOTH specialists in the same turn!
                lambda _: _fc_response(
                    [
                        (
                            "vehicle_discovery_agent",
                            {"request": "Find >=3 spacious 5-seater SUVs ₹15-20L preferring Hyundai/Kia."},
                        ),
                        (
                            "automotive_news_agent",
                            {"request": "Check Hyundai or Kia SUV launches expected in India in next 6 months."},
                        ),
                    ]
                ),
                lambda req: _text_response(
                    "Consolidated SUV Recommendations & Launch Outlook:\n"
                    + f"Vehicles: {_last_tool_payload(req, 'vehicle_discovery_agent')['result']}\n"
                    + f"News: {_last_tool_payload(req, 'automotive_news_agent')['result']}\n"
                    + "Buy-Now vs. Wait: Buy an existing proven model now unless waiting beyond 6 months."
                ),
            ],
            "discovery": [
                lambda _: _fc_response(
                    [
                        (
                            "search_vehicles",
                            {
                                "category": ["suv"],
                                "preferred_brands": ["Hyundai", "Kia"],
                                "budget_min_lakhs": 15.0,
                                "budget_max_lakhs": 20.0,
                                "seating_capacity": 5,
                            },
                        )
                    ]
                ),
                lambda req: _text_response(
                    ", ".join(
                        f"{m['brand']} {m['model']}"
                        for m in (
                            _last_tool_payload(req, "search_vehicles")["matches"]
                            + _last_tool_payload(req, "search_vehicles")["relaxed_matches"]
                        )[:4]
                    )
                ),
            ],
            "news": [
                lambda _: _fc_response(
                    [
                        (
                            "fetch_auto_rss_news",
                            {"query": "upcoming SUV launch", "brands": ["Hyundai", "Kia"], "days_back": 90},
                        )
                    ]
                ),
                lambda req: _text_response(
                    "; ".join(
                        f"{i['model_name']} [{i['reliability_tag']}] ({i['source_url']})"
                        for i in _last_tool_payload(req, "fetch_auto_rss_news")["items"]
                    )
                ),
            ],
        }
    )

    agent = create_root_agent(model=scripted, enable_google_search=False)
    runner = InMemoryRunner(agent=agent, app_name="test_biz")
    await runner.session_service.create_session(
        app_name="test_biz", user_id="ubiz", session_id="sbiz"
    )

    final_text, root_tools, state = await _run_turn(
        runner,
        "ubiz",
        "sbiz",
        "I am looking to purchase an SUV within a budget of ₹15-20 lakh. I prefer Hyundai or Kia, "
        "need a spacious vehicle suitable for a family of five, and would like to know if either "
        "manufacturer is planning to launch a new SUV in the next six months.",
    )

    assert "vehicle_discovery_agent" in root_tools
    assert "automotive_news_agent" in root_tools
    assert scripted.recorded_roles.count("discovery") >= 1
    assert scripted.recorded_roles.count("news") >= 1
    prefs = state[PREFERENCES_STATE_KEY]
    assert prefs["budget_min_lakhs"] == 15.0
    assert prefs["budget_max_lakhs"] == 20.0
    assert prefs["purchase_timeline_months"] == 6
    assert "Hyundai Creta" in final_text
    assert "Kia Seltos" in final_text
    assert "Media Speculation" in final_text
    assert "Buy-Now vs. Wait" in final_text


def _require_live_google_api_key() -> str:
    runtime = load_settings(reload_env=True)
    if not runtime.has_google_api_key:
        pytest.skip("GOOGLE_API_KEY not configured in .env")
    # Use Google's recommended replacement if .env still carries deprecated gemini-2.5-flash.
    if runtime.gemini_model == "gemini-2.5-flash":
        return "gemini-3.5-flash-lite"
    return runtime.gemini_model


@pytest.mark.live
async def test_live_scenario_1_and_4_multi_turn_state_retention() -> None:
    live_model = _require_live_google_api_key()
    agent = create_root_agent(model=live_model)
    runner = InMemoryRunner(agent=agent, app_name="live_test_1_4")
    await runner.session_service.create_session(
        app_name="live_test_1_4", user_id="live_u1", session_id="live_s1"
    )

    turn1_text, turn1_tools, turn1_state = await _run_turn(
        runner,
        "live_u1",
        "live_s1",
        "I need a 5-seater petrol SUV under ₹20 lakh. I prefer Hyundai or Kia.",
    )
    print("\n[LIVE S1 tools]:", turn1_tools)
    print("[LIVE S1 state]:", turn1_state.get(PREFERENCES_STATE_KEY))
    assert "update_preferences" in turn1_tools
    assert "vehicle_discovery_agent" in turn1_tools
    assert turn1_state[PREFERENCES_STATE_KEY]["budget_max_lakhs"] == 20.0
    assert turn1_state[PREFERENCES_STATE_KEY]["fuel_types"] == ["petrol"]
    assert turn1_text.strip()

    # Pace requests to stay safely under free-tier RPM limits.
    await asyncio.sleep(5)

    turn2_text, turn2_tools, turn2_state = await _run_turn(
        runner,
        "live_u1",
        "live_s1",
        "I initially wanted a petrol SUV, but I am now considering an electric vehicle. My budget remains ₹20 lakh.",
    )
    print("\n[LIVE S4 tools]:", turn2_tools)
    print("[LIVE S4 state]:", turn2_state.get(PREFERENCES_STATE_KEY))
    assert "update_preferences" in turn2_tools
    assert "vehicle_discovery_agent" in turn2_tools
    prefs_after = turn2_state[PREFERENCES_STATE_KEY]
    assert prefs_after["fuel_types"] == ["electric"]
    assert prefs_after["budget_max_lakhs"] == 20.0
    assert prefs_after["seating_capacity"] == 5
    assert "electric" in turn2_text.lower() or "ev" in turn2_text.lower()


@pytest.mark.live
async def test_live_scenario_5_clarifying_questions_no_specialist_call() -> None:
    live_model = _require_live_google_api_key()
    await asyncio.sleep(5)
    agent = create_root_agent(model=live_model)
    runner = InMemoryRunner(agent=agent, app_name="live_test_5")
    await runner.session_service.create_session(
        app_name="live_test_5", user_id="live_u5", session_id="live_s5"
    )

    text, tools, _ = await _run_turn(
        runner,
        "live_u5",
        "live_s5",
        "I want a premium family car. What should I buy?",
    )
    print("\n[LIVE S5 tools]:", tools)
    assert "vehicle_discovery_agent" not in tools
    assert "automotive_news_agent" not in tools
    assert "?" in text


@pytest.mark.live
async def test_live_scenario_3_upcoming_launches() -> None:
    live_model = _require_live_google_api_key()
    await asyncio.sleep(5)
    agent = create_root_agent(model=live_model)
    runner = InMemoryRunner(agent=agent, app_name="live_test_3")
    await runner.session_service.create_session(
        app_name="live_test_3", user_id="live_u3", session_id="live_s3"
    )

    text, tools, _ = await _run_turn(
        runner,
        "live_u3",
        "live_s3",
        "I am planning to buy an SUV in the next six months. Are there any upcoming launches from Mahindra or Tata that I should consider?",
    )
    print("\n[LIVE S3 tools]:", tools)
    assert "automotive_news_agent" in tools
    assert "http" in text.lower()
    assert any(
        tag in text
        for tag in ("Confirmed Launch", "Official Announcement", "Media Speculation")
    )
