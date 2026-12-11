"""Tests for live Indian auto news tools, freshness checks, and news_agent ADK wiring."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import httpx
from google.adk.tools import FunctionTool, google_search
from google.adk.tools.google_search_agent_tool import GoogleSearchAgentTool

from auto_agent.schemas import NewsLaunchItem
from auto_agent.subagents.news_agent import (
    automotive_news_agent,
    build_news_instruction,
    create_news_agent,
)
from auto_agent.subagents.search_helper import SafeGoogleSearchAgentTool
from auto_agent.tools import news_tools
from auto_agent.tools.news_tools import (
    classify_reliability_tag,
    evaluate_launch_freshness,
    fetch_auto_rss_news,
    search_tavily_news,
)


def _rfc822(target_date: date) -> str:
    return target_date.strftime("%a, %d %b %Y 09:00:00 GMT")


def _sample_google_news_xml(fresh_date: date, stale_date: date) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Google News - Upcoming SUV India</title>
    <item>
      <title>Tata Sierra EV official teaser released ahead of Q2 2027 debut - Autocar India</title>
      <link>https://news.google.com/rss/articles/tata-sierra-ev</link>
      <pubDate>{_rfc822(fresh_date)}</pubDate>
      <source url="https://www.autocarindia.com">Autocar India</source>
      <description>Tata Motors teased the Sierra EV ahead of its Q2 2027 India debut.</description>
    </item>
    <item>
      <title>Mahindra XEV 9e officially launched in India with bookings open - CarWale</title>
      <link>https://news.google.com/rss/articles/mahindra-xev-9e</link>
      <pubDate>{_rfc822(fresh_date)}</pubDate>
      <source url="https://www.carwale.com">CarWale</source>
      <description>Bookings open across India following price announcement.</description>
    </item>
    <item>
      <title>Old Tata SUV concept teaser from earlier - MotorOctane</title>
      <link>https://news.google.com/rss/articles/old-tata-suv</link>
      <pubDate>{_rfc822(stale_date)}</pubDate>
      <source url="https://motoroctane.com">MotorOctane</source>
      <description>Early 2025 preview of Tata SUV.</description>
    </item>
  </channel>
</rss>"""


def _sample_rushlane_xml(fresh_date: date) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>RushLane</title>
    <item>
      <title>New Tata compact SUV spied testing on Pune highway, expected in mid 2027</title>
      <link>https://www.rushlane.com/tata-compact-suv-spied-2027.html</link>
      <pubDate>{_rfc822(fresh_date)}</pubDate>
      <description>Camouflaged test mule spotted testing; likely to launch in mid 2027.</description>
    </item>
    <item>
      <title>Unrelated 125cc commuter motorcycle update</title>
      <link>https://www.rushlane.com/commuter-bike.html</link>
      <pubDate>{_rfc822(fresh_date)}</pubDate>
      <description>Two-wheeler commuter launch update.</description>
    </item>
  </channel>
</rss>"""


def test_reliability_classification_and_freshness_sorting() -> None:
    today = datetime.now(UTC).date()
    fresh_str = (today - timedelta(days=5)).isoformat()
    stale_str = (today - timedelta(days=140)).isoformat()

    assert classify_reliability_tag("Mahindra XUV 3XO EV bookings open, officially launched") == "Confirmed Launch"
    assert classify_reliability_tag("Tata Motors official teaser for upcoming SUV") == "Official Announcement"
    assert classify_reliability_tag("Hyundai SUV spied testing, expected to launch soon") == "Media Speculation"

    # Mixed speculative + confirmed cues must fall back conservatively to Media Speculation.
    assert classify_reliability_tag("New SUV expected to launch; bookings open rumour") == "Media Speculation"

    items = [
        NewsLaunchItem(
            title="Stale SUV report",
            brand="Tata",
            model_name="Tata Test",
            expected_launch_window="Q1 2025",
            reliability_tag="Media Speculation",
            source_name="TestSite",
            source_url="https://example.com/stale",
            published_date=stale_str,
            summary="Old article",
        ),
        NewsLaunchItem(
            title="Fresh launch report",
            brand="Mahindra",
            model_name="Mahindra Test",
            expected_launch_window="Q2 2027",
            reliability_tag="Confirmed Launch",
            source_name="Autocar India",
            source_url="https://example.com/fresh",
            published_date=fresh_str,
            summary="New article",
        ),
    ]

    evaluated = evaluate_launch_freshness(items, max_age_days=90, reference_date=today)
    assert evaluated[0].title == "Fresh launch report"
    assert evaluated[0].is_stale is False
    assert evaluated[1].title == "Stale SUV report"
    assert evaluated[1].is_stale is True
    assert "Potentially outdated" in (evaluated[1].freshness_note or "")


def test_fetch_auto_rss_news_parses_tags_dates_and_staleness(monkeypatch) -> None:
    today = datetime.now(UTC).date()
    fresh_date = today - timedelta(days=4)
    stale_date = today - timedelta(days=150)

    def handler(request: httpx.Request) -> httpx.Response:
        if "news.google.com" in str(request.url):
            return httpx.Response(200, text=_sample_google_news_xml(fresh_date, stale_date))
        return httpx.Response(200, text=_sample_rushlane_xml(fresh_date))

    monkeypatch.setattr(
        news_tools,
        "_build_http_client",
        lambda timeout_seconds: httpx.Client(transport=httpx.MockTransport(handler)),
    )

    res = fetch_auto_rss_news(
        query="upcoming SUV launch",
        brands=["Tata", "Mahindra"],
        days_back=90,
        max_items=8,
    )
    assert res["status"] == "ok"
    assert res["source_type"] == "rss"
    assert res["item_count"] == 4
    assert res["stale_count"] == 1
    assert res["feed_errors"] == []

    # Fresh items appear before the stale one, and unrelated motorcycle item was filtered out.
    titles = [item["title"] for item in res["items"]]
    assert not any("motorcycle" in t.lower() for t in titles)
    assert res["items"][-1]["is_stale"] is True

    tags = {item["reliability_tag"] for item in res["items"]}
    assert {"Confirmed Launch", "Official Announcement", "Media Speculation"}.issubset(tags)


def test_fetch_auto_rss_news_handles_partial_timeout_and_empty_feeds(monkeypatch) -> None:
    today = datetime.now(UTC).date()
    fresh_date = today - timedelta(days=2)

    def partial_timeout_handler(request: httpx.Request) -> httpx.Response:
        if "news.google.com" in str(request.url):
            raise httpx.ReadTimeout("Timed out fetching Google News RSS", request=request)
        return httpx.Response(200, text=_sample_rushlane_xml(fresh_date))

    monkeypatch.setattr(
        news_tools,
        "_build_http_client",
        lambda timeout_seconds: httpx.Client(transport=httpx.MockTransport(partial_timeout_handler)),
    )

    partial = fetch_auto_rss_news(query="Tata SUV", brands=["Tata"])
    assert partial["status"] == "ok"
    assert partial["item_count"] == 1
    assert len(partial["feed_errors"]) == 1
    assert "ReadTimeout" in partial["feed_errors"][0]

    empty_xml = '<?xml version="1.0"?><rss version="2.0"><channel><title>Empty</title></channel></rss>'
    monkeypatch.setattr(
        news_tools,
        "_build_http_client",
        lambda timeout_seconds: httpx.Client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text=empty_xml))
        ),
    )
    empty = fetch_auto_rss_news(query="NonexistentCarBrandXYZ")
    assert empty["status"] == "empty"
    assert empty["items"] == []

    def total_failure_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("DNS offline", request=request)

    monkeypatch.setattr(
        news_tools,
        "_build_http_client",
        lambda timeout_seconds: httpx.Client(transport=httpx.MockTransport(total_failure_handler)),
    )
    failed = fetch_auto_rss_news(query="Mahindra SUV")
    assert failed["status"] == "error"
    assert failed["items"] == []
    assert len(failed["feed_errors"]) >= 2


def test_search_tavily_news_unconfigured_and_mocked_success(monkeypatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    unconfigured = search_tavily_news(query="upcoming Tata SUV")
    assert unconfigured["status"] == "not_configured"
    assert unconfigured["items"] == []

    today = datetime.now(UTC).date()
    fresh_iso = (today - timedelta(days=3)).isoformat()

    class FakeTavilyClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def search(self, **kwargs) -> dict:
            return {
                "results": [
                    {
                        "title": "Mahindra confirms XUV 3XO EV launch window for early 2027",
                        "url": "https://www.autocarindia.com/car-news/mahindra-xuv3xo-ev",
                        "content": "Officially confirmed by Mahindra during investor briefing for early 2027.",
                        "published_date": fresh_iso,
                    }
                ]
            }

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
    monkeypatch.setattr(news_tools, "TavilyClient", FakeTavilyClient)

    res = search_tavily_news(query="Mahindra EV launch", brands=["Mahindra"])
    assert res["status"] == "ok"
    assert res["source_type"] == "tavily"
    assert res["item_count"] == 1
    item = res["items"][0]
    assert item["source_url"] == "https://www.autocarindia.com/car-news/mahindra-xuv3xo-ev"
    assert item["published_date"] == fresh_iso
    assert item["reliability_tag"] == "Official Announcement"
    assert item["is_stale"] is False


def test_news_tool_validation_errors() -> None:
    assert fetch_auto_rss_news(query="  ")["status"] == "error"
    assert fetch_auto_rss_news(query="Tata", days_back=0)["status"] == "error"
    assert fetch_auto_rss_news(query="Tata", max_items=99)["status"] == "error"
    assert search_tavily_news(query="")["status"] == "error"
    assert search_tavily_news(query="Tata", max_results=20)["status"] == "error"


def test_news_agent_tools_dynamic_date_and_no_list_dict_exposed() -> None:
    agent = create_news_agent(enable_google_search=True)
    assert agent.name == automotive_news_agent.name
    assert len(agent.tools) == 3

    tool_names = []
    for tool in agent.tools:
        decl = tool._get_declaration()
        assert decl is not None
        assert decl.name
        tool_names.append(decl.name)

    assert "evaluate_launch_freshness" not in tool_names
    assert set(tool_names) == {
        "fetch_auto_rss_news",
        "search_tavily_news",
        "news_web_search_agent",
    }

    fn_tools = [t for t in agent.tools if isinstance(t, FunctionTool)]
    search_tools = [t for t in agent.tools if isinstance(t, GoogleSearchAgentTool)]
    assert len(fn_tools) == 2
    assert len(search_tools) == 1
    assert isinstance(search_tools[0], SafeGoogleSearchAgentTool)
    assert search_tools[0].agent.tools == [google_search]

    today_iso = datetime.now(UTC).date().isoformat()
    rendered_instruction = build_news_instruction(SimpleNamespace())
    assert today_iso in rendered_instruction
    assert "Confirmed Launch" in rendered_instruction
    assert "Official Announcement" in rendered_instruction
    assert "Media Speculation" in rendered_instruction


async def test_safe_google_search_agent_tool_catches_403_or_429_gracefully(monkeypatch) -> None:
    async def broken_super_run(self, *, args, tool_context):
        raise RuntimeError("403 RESOURCE_EXHAUSTED: Search grounding unavailable on free tier")

    monkeypatch.setattr(GoogleSearchAgentTool, "run_async", broken_super_run)

    safe_tool = SafeGoogleSearchAgentTool(
        agent=create_news_agent(enable_google_search=True).tools[-1].agent
    )
    ctx = SimpleNamespace(state={}, function_call_id=None)
    result = await safe_tool.run_async(args={"request": "upcoming Mahindra SUV"}, tool_context=ctx)
    assert result["status"] == "unavailable"
    assert result["error_type"] == "RuntimeError"
    assert "fetch_auto_rss_news" in result["fallback_instruction"]
