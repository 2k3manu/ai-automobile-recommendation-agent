# Technical Notes & Architecture Decisions

This document explains the engineering rationale, ADK-specific workarounds, grounding safeguards, data sources, and known limitations behind the **AI Automobile Recommendation Agent**.

---

## 1. Why Hub-and-Spoke `AgentTool` Instead of Raw `sub_agents` Handoffs

Google ADK supports two multi-agent patterns: transferring control via `sub_agents=[...]` (`transfer_to_agent`) or wrapping specialists via `AgentTool(agent=...)`. We deliberately chose **Hub-and-Spoke `AgentTool`**:

1. **Root Retains Conversational Ownership:** With `sub_agents` transfers, control shifts to the child agent, fragmenting multi-turn persona consistency and preference updates. With `AgentTool`, `automobile_consultant` remains the single customer-facing consultant across every turn.
2. **Parallel Dual-Specialist Calls in One Turn:** Combined user queries (e.g., the Business Use Case requesting ₹15–20L SUV recommendations *and* upcoming 6-month launches) require invoking both `vehicle_discovery_agent` and `automotive_news_agent` before synthesizing a unified **Buy-Now vs. Wait** recommendation. `AgentTool` supports invoking both specialists cleanly within one turn.
3. **Explicit Context Passing:** Because `AgentTool` executes each child agent inside an isolated child `Runner` that does not automatically inherit the parent's full chat history, `prompts.py` instructs `automobile_consultant` to forward the structured `get_preferences()` summary explicitly inside each `AgentTool` `request`.

---

## 2. Isolating ADK `google_search`, Fallback Resilience, and Citation Preservation

ADK enforces a single-tool constraint on Gemini's built-in `google_search` tool: an `LlmAgent` cannot mix `google_search` directly with custom `FunctionTool`s in the same `tools=[...]` list. In addition:
- `AgentTool` returns text back to the parent agent and can discard `grounding_metadata.grounding_chunks` URIs unless explicitly captured.
- On unbilled Google AI Studio free-tier keys, Grounding with Google Search can return `403` / `429` errors (*Not available* on unbilled Free Tier in Gemini API pricing).

Our solution in `auto_agent/subagents/search_helper.py`:
- **Single-Tool Sub-Agent Isolation:** `build_google_search_agent_tool` puts `[google_search]` alone inside a dedicated `LlmAgent`, wrapped in `SafeGoogleSearchAgentTool` (subclassing ADK's `GoogleSearchAgentTool`).
- **Citation Preservation (`after_model_callback`):** `append_grounding_sources_after_model` reads `llm_response.grounding_metadata.grounding_chunks` (skipping `partial=True` chunks) and appends formatted `- [Title](URI)` links directly to the response text so parent agents never lose source URLs.
- **Non-Crashing `403`/`429` Fallback:** `SafeGoogleSearchAgentTool.run_async` catches `APIError`, `httpx.HTTPError`, `TimeoutError`, `OSError`, `RuntimeError`, and `ValueError`, returning a structured `{"status": "unavailable", "fallback_instruction": ...}` payload so `automotive_news_agent` smoothly relies on zero-key RSS feeds and optional Tavily search instead of aborting the turn.

---

## 3. Deterministic `session.state` & Pre-Validation Normalization

LLM conversational memory alone frequently drops prior constraints during follow-up edits (Scenario 4). Instead, we enforce deterministic state via ADK `ToolContext` in `auto_agent/tools/preference_tools.py`:

- **Partial-Merge Semantics:** `update_preferences` merges only non-`None` parameters onto `tool_context.state["customer_preferences"]`, preserving omitted constraints automatically (e.g., updating `fuel_types=["ev"]` keeps `budget_max_lakhs=20.0`, `seating_capacity=5`, `preferred_brands`, and `category` intact). `clear_fields` allows explicit constraint removal, and lowering `budget_max_lakhs` below an older `budget_min_lakhs` automatically clears the stale lower bound rather than throwing an error.
- **Pre-Validation Alias Normalization (`auto_agent/schemas.py`):** Pydantic `@field_validator(..., mode="before")` normalizers expand broad user terms before strict `Literal` validation—for example, `"suv"` expands to `["compact_suv", "midsize_suv", "three_row_suv", "ev_suv"]`, `"ev"` maps to `"electric"`, `"maruti"` / `"tata motors"` canonicalize, and rupee/crore amounts (`1500000` -> `15.0`) normalize to lakhs.
- **Intent-Aware Clarifying Gate Carve-Outs:** `get_preferences(query_intent=...)` requires `budget_max_lakhs` and structural anchors only for `"purchase_recommendation"`. Queries classified as `"upcoming_launches"` (Scenario 3) or `"model_comparison"` with >=2 named models (Scenario 2) bypass the budget gate cleanly.

---

## 4. Schema Hygiene & Internal Freshness Evaluation

1. **No Untyped `list[dict]` ADK Tool Parameters:** Gemini's OpenAPI function-declaration validator rejects untyped `dict` / `list[dict]` tool parameters. Therefore, `evaluate_launch_freshness` and `classify_reliability_tag` in `auto_agent/tools/news_tools.py` are strictly **internal Python helpers** executed inside `fetch_auto_rss_news` and `search_tavily_news` before returning JSON—never exposed as LLM-callable `FunctionTool`s.
2. **Dynamic Reference Date Injection:** Both `build_root_instruction` (`prompts.py`) and `build_news_instruction` (`news_agent.py`) use ADK's `InstructionProvider` (`Callable[[ReadonlyContext], str]`) to inject today's UTC ISO date (`today_iso`) on every LLM turn, preventing past launches from being treated as upcoming.
3. **Freshness & Reliability Guardrails:** Articles older than `NEWS_MAX_AGE_DAYS` (default `90`), lacking publication dates, or referencing past launch windows (`Q1 2025`, etc.) are automatically flagged `is_stale=True` with explicit `freshness_note` warnings and sorted below fresh coverage. Titles/summaries containing speculative terms (`spied`, `expected`, `rumoured`, `render`) are conservatively locked to `Media Speculation` rather than `Confirmed Launch`.

---

## 5. Anti-Hallucination & API Resilience

- **Strict `null` Handling:** Unverified crash-test ratings (e.g., Hyundai Exter, Maruti Grand Vitara, Honda Elevate, MG Windsor EV, current Hyundai Creta facelift) and unmeasured 3-row-up boot figures (Mahindra Scorpio-N) are stored as `null` in `data/indian_vehicles.json` and serialized explicitly as `"Not officially tested (Global NCAP / Bharat NCAP rating unavailable)"` or `"Not officially published / unavailable"`. Prompts forbid interpolating ratings across generations or sibling models.
- **Progressive Relaxation & Budget Realism:** When `search_vehicles` yields `<3` exact matches, it surfaces cross-brand or `+20%` budget supplements; `check_budget_realism` diagnoses market entry floors and conflicting constraints (e.g., *"7-seater EV SUV under ₹10 lakh"*).
- **Gemini Model & Retry Hardening:** During live testing (`December 2026`), `gemini-2.5-flash` returned `404 NOT_FOUND` for new AI Studio keys (with Google's API recommending `gemini-3.5-flash-lite`), and high-load periods occasionally triggered transient `503 UNAVAILABLE` spikes. All agents instantiate models through `resolve_llm` (`Gemini(..., retry_options=types.HttpRetryOptions(initial_delay=2.0, attempts=5))`) and default to `gemini-3.5-flash-lite`.

---

## 6. Data Sources, Limitations & Future Improvements

### Data Sources
- **Curated Local Catalog:** `data/indian_vehicles.json` (25 high-volume Indian models verified against OEM India portals on `2026-12-11` with `source_url` and `last_verified`).
- **Live News Feeds:** Google News India RSS (`news.google.com/rss/search`, zero API key) + RushLane RSS (`rushlane.com/feed`, zero API key).
- **Live Search Grounding:** ADK built-in `google_search` (`SafeGoogleSearchAgentTool`) + optional Tavily Search API (`tavily-python`, free tier 1,000 credits/month) restricted to Indian automotive portals and OEM domains.

### Known Limitations & Future Enhancements
1. **Ex-Showroom Snapshot vs. State-Wise On-Road Pricing:** Catalog prices capture ex-showroom bands as of `2026-12-11`; adding an RTO/road-tax/insurance estimator tool per Indian state would improve total-cost comparisons.
2. **Google News RSS Redirect URLs:** Google News RSS returns `news.google.com/rss/articles/...` links; configuring `TAVILY_API_KEY` or billed `google_search` yields direct publisher URLs (`autocarindia.com`, `carwale.com`).
3. **Catalog Coverage Beyond 25 Models:** Unlisted vehicles rely on the live web search fallback; a scheduled scraper/refresh workflow could expand `data/indian_vehicles.json` to 60+ models automatically.
4. **Ephemeral vs. Persistent Sessions:** Launching `adk web --session_service_uri=memory:// .` keeps test sessions clean in RAM; omitting that flag switches to ADK's local SQLite storage for persistent multi-day customer histories.
