# AI Automobile Recommendation Agent

An intelligent, multi-agent Indian automobile recommendation consultant built with **Google Agent Development Kit (`google-adk`)** and **Google Gemini**. Instead of relying on static model knowledge, the system manages customer preferences in deterministic ADK session state, filters and compares vehicles against a verified Indian automotive catalog, and retrieves live launch news with explicit reliability tags and source citations.

## Key Capabilities

- **Hub-and-Spoke Multi-Agent Orchestration:** Root `automobile_consultant` (`LlmAgent`) coordinates `vehicle_discovery_agent` and `automotive_news_agent` via ADK `AgentTool`, enabling multi-specialist execution in a single turn while keeping conversational control at the root.
- **Deterministic Session Memory (`ToolContext`):** Partial-merge `update_preferences`, intent-aware `get_preferences`, and `reset_preferences` persist customer constraints in `session.state["customer_preferences"]` across turns without losing prior context.
- **Curated Indian Vehicle Catalog (`data/indian_vehicles.json`):** 25 high-volume Indian models (Tata, Hyundai, Kia, Mahindra, Maruti Suzuki, Toyota, Honda, MG) across hatchback, sedan, compact/midsize/3-row SUV, MUV, and EV SUV segments—with OEM `source_url`s, `last_verified` timestamps, progressive constraint relaxation, budget-realism checks, and strict `null` handling for unverified NCAP/boot specs.
- **Resilient Live News & Launch Grounding:** Combines ADK `google_search` (isolated via `SafeGoogleSearchAgentTool` + citation-preserving `after_model_callback`) with zero-key **Google News India RSS** and **RushLane RSS** feeds, optional **Tavily** search, automatic staleness detection (`>90 days` / past launch windows), and strict reliability labels (`Confirmed Launch`, `Official Announcement`, `Media Speculation`).
- **Decision Support:** Produces >=3 shortlisted options (when available), structured Markdown comparison tables, pros/cons/trade-offs, cross-brand or budget-stretch alternatives, and **Buy-Now vs. Wait** guidance.

## Architecture Overview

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
        Catalog[("data/indian_vehicles.json (25 verified Indian models)")]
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
        NewsAgent --> NewsTools
        NewsAgent --> NewsSearch
        NewsTools --> Freshness
        NewsTools --> RSS
    end

    Root -->|"AgentTool: explicit preferences summary"| DiscAgent
    Root -->|"AgentTool: brand/segment/timeline query"| NewsAgent
```

See [docs/architecture.md](docs/architecture.md) for the complete turn-by-turn data flow and [TECHNICAL_NOTES.md](TECHNICAL_NOTES.md) for design rationales.

---

## Setup Instructions

### Prerequisites
- **Python 3.11+** (tested with **Python 3.12.10**; `google-adk>=1.16.0` requires `>=3.11`)
- A free **Google AI Studio API key** (`GOOGLE_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey))
- *(Optional)* A free **Tavily API key** (`TAVILY_API_KEY`, 1,000 credits/month, no credit card required) for cleaner direct publisher URLs alongside RSS

### 1. Clone & Create Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
```

### 2. Configure `.env`

Edit the single root `.env` file and add your API key(s):

```env
GOOGLE_API_KEY=your_google_ai_studio_api_key_here
GOOGLE_GENAI_USE_ENTERPRISE=FALSE
GEMINI_MODEL=gemini-3.5-flash-lite
ENABLE_GOOGLE_SEARCH=true
NEWS_MAX_AGE_DAYS=90
HTTP_TIMEOUT_SECONDS=8.0
TAVILY_API_KEY=
```

*(Note: Never commit `.env`. `auto_agent/config.py` loads the root `.env` automatically for both `adk web` and `pytest`.)*

---

## Running the Agent & Tests

### Launch the ADK Web UI (Primary Interface)
Run from the repository root (`D:\Projects\Automobile`):

```bash
adk web --session_service_uri=memory:// .
```

*(Or run `adk web .` to use ADK's default local session storage.)*
Open the printed `http://127.0.0.1:8000` URL in your browser, select **`auto_agent`**, and use the **Events** and **State** panels to inspect live tool calls and `session.state["customer_preferences"]`.

### Run Automated Tests & Linter

```bash
# Offline unit + deterministic InMemoryRunner E2E tests (36 tests, zero API cost)
pytest -v

# Opt-in live Gemini API E2E tests (requires valid GOOGLE_API_KEY in .env)
pytest -m live -v -s

# Static linting
ruff check auto_agent tests
```

---

## Supported Test Scenarios

| Scenario | Sample Customer Prompt | Expected Tool Flow | Expected Behavior |
|---|---|---|---|
| **1. Basic Recommendation** | *"I need a 5-seater SUV under ₹15 lakh. I prefer Tata or Hyundai."* | `update_preferences` → `get_preferences` → `vehicle_discovery_agent` (`search_vehicles`) | >=3 Tata/Hyundai SUVs <=₹15L with price table, specs, pros/cons, and OEM source links |
| **2. Brand & Budget Comparison** | *"Compare the Hyundai Creta and Kia Seltos within a budget of ₹20 lakh."* | `update_preferences` → `get_preferences(model_comparison)` → `vehicle_discovery_agent` (`compare_vehicles`) | Side-by-side comparison (price, powertrain, mileage, dimensions, boot, NCAP status, trim coverage); unrated Creta facelift NCAP explicitly flagged as unavailable |
| **3. Upcoming Launches** | *"I am planning to buy an SUV in the next six months. Are there any upcoming launches from Mahindra or Tata that I should consider?"* | `update_preferences` → `get_preferences(upcoming_launches)` → `automotive_news_agent` (`fetch_auto_rss_news` / search) | Bypasses budget gate; returns dated launch news with URLs, reliability tags (`Confirmed Launch` / `Official Announcement` / `Media Speculation`), and Buy-Now vs. Wait verdict |
| **4. Dynamic Preference Modification** | Turn 1: *"I need a petrol SUV under ₹20 lakh from Hyundai or Kia for a family of 5."*<br>Turn 2: *"I initially wanted a petrol SUV, but I am now considering an electric vehicle. My budget remains ₹20 lakh."* | Turn 2 calls `update_preferences(fuel_types=["electric"])` ONLY → `get_preferences` → `vehicle_discovery_agent` (`search_vehicles` + `check_budget_realism`) | Preserves budget (`₹20L`), seating (`5`), category, and brands; recommends Hyundai Creta Electric plus cross-brand EV SUVs (Tata Nexon.ev, Curvv.ev, MG Windsor EV) |
| **5. Insufficient Information** | *"I want a premium family car. What should I buy?"* | `get_preferences(purchase_recommendation)` (`needs_clarification=True`) | Asks 3–4 concise clarifying questions (budget, seating/body style, fuel, usage) with 0 specialist discovery calls |
| **Business Use Case (Combined)** | *"I am looking to purchase an SUV within a budget of ₹15–20 lakh. I prefer Hyundai or Kia, need a spacious vehicle suitable for a family of five, and would like to know if either manufacturer is planning to launch a new SUV in the next six months."* | `update_preferences` → `get_preferences` → **both** `vehicle_discovery_agent` AND `automotive_news_agent` | Consolidated Hyundai/Kia shortlist + verified 6-month launch outlook + Buy-Now vs. Wait recommendation |

---

## Project Structure

```text
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
├── TECHNICAL_NOTES.md
├── docs/
│   ├── architecture.md
│   └── DEMO_SCRIPT.md
├── data/
│   └── indian_vehicles.json
├── auto_agent/
│   ├── __init__.py
│   ├── agent.py
│   ├── config.py
│   ├── prompts.py
│   ├── schemas.py
│   ├── subagents/
│   │   ├── __init__.py
│   │   ├── discovery_agent.py
│   │   ├── news_agent.py
│   │   └── search_helper.py
│   └── tools/
│       ├── __init__.py
│       ├── preference_tools.py
│       ├── vehicle_tools.py
│       └── news_tools.py
└── tests/
    ├── test_preference_tools.py
    ├── test_vehicle_tools.py
    ├── test_news_tools.py
    ├── test_root_agent.py
    └── test_scenarios_integration.py
```
