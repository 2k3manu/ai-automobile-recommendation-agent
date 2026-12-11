# Architecture & Data Flow

The **AI Automobile Recommendation Agent** uses a **Hub-and-Spoke Orchestrator + `AgentTool`** architecture built on **Google Agent Development Kit (`google-adk`)** and **Google Gemini**.

## System Architecture Diagram

```mermaid
flowchart TD
    User["User via adk web UI or InMemoryRunner"] --> Root["Root Hub: automobile_consultant (LlmAgent)"]

    subgraph StateLayer["Deterministic Session State (ADK session.state)"]
        PrefTools["preference_tools.py (FunctionTools + ToolContext): update_preferences | get_preferences | reset_preferences"]
        StateStore[("session.state: customer_preferences")]
        PrefTools <--> StateStore
    end

    Root <-->|"State-First read & partial-merge"| PrefTools

    subgraph DiscoverySpoke["Spoke 1: Vehicle Discovery (AgentTool)"]
        DiscAgent["vehicle_discovery_agent (LlmAgent)"]
        VehTools["vehicle_tools.py (FunctionTools): search_vehicles | compare_vehicles | get_vehicle_details | check_budget_realism"]
        Catalog[("data/indian_vehicles.json (25 verified Indian models + source_url & last_verified)")]
        DiscSearch["SafeGoogleSearchAgentTool (vehicle_web_search_agent -> google_search)"]
        DiscAgent --> VehTools
        VehTools --> Catalog
        DiscAgent -.->|"Unlisted model fallback"| DiscSearch
    end

    subgraph NewsSpoke["Spoke 2: Automotive News & Launches (AgentTool)"]
        NewsAgent["automotive_news_agent (LlmAgent)"]
        NewsTools["news_tools.py (FunctionTools): fetch_auto_rss_news | search_tavily_news (optional)"]
        Freshness["Internal Python Helper: evaluate_launch_freshness & reliability tagging"]
        NewsSearch["SafeGoogleSearchAgentTool (news_web_search_agent -> google_search)"]
        RSS["Zero-Key Live Feeds: Google News India RSS & RushLane RSS"]
        Tavily["Tavily Search API (optional when TAVILY_API_KEY set)"]
        NewsAgent --> NewsTools
        NewsAgent --> NewsSearch
        NewsTools --> Freshness
        NewsTools --> RSS
        NewsTools -.-> Tavily
    end

    Root -->|"AgentTool: explicit preferences summary"| DiscAgent
    Root -->|"AgentTool: brand/segment/timeline query"| NewsAgent
    DiscAgent -->|"Grounded specs, trade-offs & realism diagnostics"| Root
    NewsAgent -->|"Dated launches + reliability tags + source URLs"| Root
    Root -->|"Shortlist comparison + Buy-Now vs. Wait verdict"| User
```

## End-to-End Turn Flow

1. **State-First Preference Synchronization (`preference_tools.py`):**
   - On every user turn that introduces or modifies constraints, `automobile_consultant` calls `update_preferences` first. Only non-null arguments overwrite existing keys in ADK `session.state["customer_preferences"]`, preserving prior constraints automatically across turns (e.g., Scenario 4's petrol-to-EV switch retains budget, body style, brands, and seating).
   - Broad aliases (`"suv"`, `"ev"`, `"maruti"`, `"tata motors"`, rupee amounts like `1500000`) are normalized before Pydantic validation.
   - `automobile_consultant` then calls `get_preferences(query_intent=...)` to check readiness.

2. **Intent-Aware Clarifying Question Gate:**
   - For `"purchase_recommendation"`, if both `budget_max_lakhs` and structural anchors (`category`/`seating_capacity`/`fuel_types`) are missing (e.g., Scenario 5: *"I want a premium family car"*), `get_preferences` sets `needs_clarification=True`. The root agent asks 3–4 concise clarifying questions without invoking specialist agents.
   - `"upcoming_launches"` and `"model_comparison"` (with >=2 named models) bypass the budget gate cleanly so Scenario 2 and Scenario 3 proceed directly.

3. **Explicit Context Passing & Dual-Specialist Orchestration (`AgentTool`):**
   - Because ADK `AgentTool` executes each specialist inside an isolated child `Runner` without the parent's full chat transcript, `automobile_consultant` passes a complete structured preference summary from `get_preferences()` inside the `request` argument.
   - For combined requests (such as the Business Use Case asking for ₹15–20L Hyundai/Kia SUVs **and** 6-month upcoming launches), the root agent invokes **both** `vehicle_discovery_agent` and `automotive_news_agent` in the same turn and synthesizes a unified recommendation with a **Buy-Now vs. Wait** verdict.

4. **Isolated `google_search` + Resilient Fallbacks:**
   - ADK restricts `google_search` from coexisting directly with custom `FunctionTool`s on the same agent. Each specialist wraps `google_search` inside a dedicated single-tool `LlmAgent` via `SafeGoogleSearchAgentTool` (`GoogleSearchAgentTool` subclass) with an `after_model_callback` (`append_grounding_sources_after_model`) that preserves grounding URLs in text and catches `403`/`429`/API errors so `automotive_news_agent` falls back seamlessly to live RSS feeds (`fetch_auto_rss_news`) and optional Tavily (`search_tavily_news`).
