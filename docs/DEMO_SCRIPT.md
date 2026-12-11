# Live Demo Script (~3 Minutes) — `adk web`

This walkthrough demonstrates all functional requirements and the 5 test scenarios live inside the **Google ADK Web UI** (`adk web`), highlighting the **Events** and **State** inspector panels to prove real tool orchestration and deterministic memory.

---

## Pre-Demo Checklist (30 Seconds Before Recording)

1. Confirm `D:\Projects\Automobile\.env` contains a valid `GOOGLE_API_KEY`, `GEMINI_MODEL=gemini-3.5-flash-lite`, and (optionally) `TAVILY_API_KEY`.
2. Activate `.venv` and start ADK Web from the project root:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   adk web --session_service_uri=memory:// .
   ```
3. Open `http://127.0.0.1:8000`, select **`auto_agent`**, and verify the **Events** and **State** tabs are visible in the right-hand inspector pane.

---

## Segment 1 — Architecture Intro & Scenario 5: Clarifying Gate (0:00 – 0:40)

- **Talking Point:** *"This is a Hub-and-Spoke multi-agent automobile consultant built with Google ADK and Gemini. Notice we'll use the Events and State panels to inspect live tool calls rather than trusting black-box LLM text."*
- **Action (Prompt 1 — Scenario 5):**
  > `I want a premium family car. What should I buy?`
- **What to Highlight:**
  - Open the **Events** tab: point out that `get_preferences` detected `needs_clarification=True` and **zero calls** were made to `vehicle_discovery_agent` or `automotive_news_agent`.
  - The agent asks 3–4 crisp clarifying questions (budget, seating/body style, fuel, driving usage) instead of guessing models.

---

## Segment 2 — Business Use Case: Dual-Specialist Turn + Buy-vs-Wait (0:40 – 1:25)

- **Action:** Start a **New Session** (click `+` in ADK Web so session state starts clean).
- **Prompt (Business Use Case):**
  > `I am looking to purchase an SUV within a budget of ₹15–20 lakh. I prefer Hyundai or Kia, need a spacious vehicle suitable for a family of five, and would like to know if either manufacturer is planning to launch a new SUV in the next six months.`
- **What to Highlight:**
  - Open the **Events** tab and expand the tool calls:
    1. `update_preferences` structured budget (`15.0–20.0`), `preferred_brands=["Hyundai", "Kia"]`, `seating_capacity=5`, `purchase_timeline_months=6`.
    2. `automobile_consultant` invoked **both** `vehicle_discovery_agent` and `automotive_news_agent` in the same turn via `AgentTool`.
  - Point out the structured comparison table, explicit `[Source](url)` links, reliability tags (`Confirmed Launch` / `Official Announcement` / `Media Speculation`), and the **Buy-Now vs. Wait** recommendation.

---

## Segment 3 — Scenario 4: Dynamic Multi-Turn State Retention (1:25 – 2:10)

- **Talking Point:** *"Now let's test conversation memory without repeating our budget, seating, or brand preferences."*
- **Prompt (Follow-up in the SAME session):**
  > `I initially wanted a petrol SUV, but I am now considering an electric vehicle. My budget remains ₹20 lakh.`
- **What to Highlight:**
  - Open the **State** tab right after the turn finishes: show `session.state["customer_preferences"]` updated `fuel_types` to `["electric"]` while **retaining** `budget_max_lakhs: 20.0`, `seating_capacity: 5`, `preferred_brands: ["Hyundai", "Kia"]`, and `category`.
  - Show how `vehicle_discovery_agent` surfaced `Hyundai Creta Electric` alongside cross-brand EV SUVs (`Tata Curvv.ev`, `Tata Nexon.ev`, `MG Windsor EV`) via progressive relaxation / `check_budget_realism`.

---

## Segment 4 — Scenario 2: Model Comparison & Anti-Hallucination (2:10 – 2:40)

- **Action:** Start a **New Session** (or ask directly).
- **Prompt (Scenario 2):**
  > `Compare the Hyundai Creta and Kia Seltos within a budget of ₹20 lakh.`
- **What to Highlight:**
  - Point to the side-by-side comparison table (`433L` vs `447L` boot, dimensions, transmissions, trim coverage under ₹20L).
  - Highlight anti-hallucination precision: **Kia Seltos** shows its verified **5-Star Bharat NCAP** rating, while the facelifted **Hyundai Creta** explicitly states **"Not officially tested / unavailable"** rather than fabricating a star rating.

---

## Segment 5 — Scenario 3 / Wrap-Up (2:40 – 3:00)

- **Action:** Optional quick prompt (or refer back to `automotive_news_agent` events):
  > `I am planning to buy an SUV in the next six months. Are there any upcoming launches from Mahindra or Tata that I should consider?`
- **What to Highlight:**
  - Show `get_preferences(query_intent="upcoming_launches")` bypassing the budget gate, RSS/search results with publication dates and reliability tags, and mention the **36 automated `pytest` checks** + opt-in live suite backing every component.
