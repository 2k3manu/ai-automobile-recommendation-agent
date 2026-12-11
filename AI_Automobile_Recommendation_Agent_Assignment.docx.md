**AI-POWERED**  
**AUTOMOBILE RECOMMENDATION AGENT**

**Technical Take-Home Assignment**

Role: AI Engineer / Agentic AI Developer   •   Domain: Automotive   •   Stack: Google Gemini, Google ADK, Python

# **1\. Problem Statement**

Develop an AI-powered automobile recommendation agent that helps customers identify suitable vehicles based on their requirements, preferences, and budget. The system should behave like an intelligent automobile consultant: understand natural-language requests, discover and compare relevant vehicles, retrieve current industry news, and provide contextual recommendations about existing models and upcoming launches.

The solution must be built using Google Gemini and Google Agent Development Kit (ADK). It should demonstrate an agentic workflow with tool use and external information retrieval—not merely a static chatbot that relies on the language model's pre-trained knowledge.

# **2\. Business Use Case**

Example customer request:

*“I am looking to purchase an SUV within a budget of ₹15–20 lakh. I prefer Hyundai or Kia, need a spacious vehicle suitable for a family of five, and would like to know if either manufacturer is planning to launch a new SUV in the next six months.”*

The agent should be able to:

* Understand and structure the customer's vehicle preferences.  
* Identify suitable vehicles based on budget, brand, category, and space requirements.  
* Compare shortlisted vehicles using relevant specifications.  
* Retrieve recent automobile news and information about upcoming launches.  
* Distinguish confirmed announcements from tentative reports or speculation.  
* Present a consolidated recommendation with supporting sources and links.

# **3\. Functional Requirements**

## **A. Customer Input and Intent Understanding**

Accept natural-language input and extract relevant parameters, including:

* Vehicle category: hatchback, sedan, SUV, MUV, etc.  
* Preferred brand(s), such as Hyundai, Kia, Tata, Mahindra, Maruti Suzuki, or Toyota.  
* Budget range, including minimum and maximum spend.  
* Vehicle size, cabin-space, and boot-space requirements.  
* Seating capacity.  
* Fuel preference: petrol, diesel, electric, hybrid, or CNG.  
* Primary usage: city driving, highway driving, family use, or commercial use.  
* Additional preferences: safety, mileage, performance, features, and maintenance costs.

The agent should recognize missing information and ask concise follow-up questions when needed.

## **B. Automobile Recommendation Engine**

Based on the customer's requirements, the agent should:

* Identify vehicles that match the stated preferences and constraints.  
* Filter results by budget, category, brand, and other relevant attributes.  
* Recommend at least three relevant options when sufficient matching vehicles are available.  
* Explain why each recommended vehicle is a suitable match.  
* Highlight advantages, disadvantages, and important trade-offs.  
* Compare ex-showroom price, engine and transmission, mileage or range, dimensions, boot capacity, seating, safety ratings, and key features where reliable data is available.

## **C. Latest Automobile News and Upcoming Launches**

The agent must retrieve recent information from external sources and answer questions such as:

* Which SUVs are expected to launch in India in the next six months?  
* Is Hyundai planning to introduce a new model?  
* Are there upcoming electric-vehicle launches?  
* What are the latest announcements from Tata Motors or Mahindra?  
* Should the customer wait for an upcoming model or purchase an existing vehicle?

News-retrieval requirements:

* Use relevant automotive news sources, manufacturer announcements, or other credible sources.  
* Include the expected launch date or launch window when available.  
* Clearly distinguish confirmed launches, official announcements, and media speculation.  
* Provide source URLs and publication dates.  
* Do not present outdated or unverified information as fact.

## **D. Contextual Conversation**

Maintain relevant conversation context across turns. If a customer changes one preference, the agent should update that preference while retaining the other constraints.

**Customer:** I need an SUV under ₹20 lakh.

**Agent:** Do you have a preferred manufacturer?

**Customer:** Hyundai or Kia.

**Agent:** Here are some suitable options…

**Customer:** What if I increase my budget to ₹23 lakh?

**Expected behaviour:** Update the budget and regenerate recommendations without asking the customer to repeat the remaining preferences.

## **E. Intelligent Decision Support**

The agent should provide decision support beyond listing vehicle specifications. For example:

* Recommend whether to purchase an existing model or wait for an upcoming launch.  
* Suggest alternatives when a preferred brand has no suitable vehicle.  
* Explain trade-offs between competing models.  
* Identify whether the customer's budget is realistic for the stated requirements.  
* Explain the basis for recommendations using verifiable information.

# **4\. Technical Requirements**

**Google Gemini:** Use Gemini as the underlying language model for natural-language understanding, reasoning, and response generation.

**Google Agent Development Kit (ADK):** Implement the solution using Google's ADK. Design an appropriate agent architecture, use tools and orchestration where useful, maintain session state, and demonstrate external tool invocation.

**External data retrieval:** Integrate suitable APIs, search tools, or web-retrieval mechanisms for automobile specifications and current news. Do not rely entirely on the model's training knowledge. Attribute externally sourced information.

**Backend:** Use Python with a modular implementation, appropriate input validation, and error handling.

**User interface:** A simple conversational interface is sufficient. Streamlit, a web application, or an ADK-supported interface may be used.

# **5\. Suggested Agent Architecture**

The candidate may choose the architecture that best fits the problem. A multi-agent design is encouraged but not mandatory. One possible decomposition is:

* **Customer Preference Agent —** Extracts customer requirements, identifies intent and constraints, and maintains conversation context.  
* **Vehicle Discovery Agent —** Retrieves vehicle specifications, filters the available options, and prepares shortlists and comparisons.  
* **Automotive News Agent —** Retrieves recent industry news, identifies upcoming launches, and assesses the status and reliability of launch information.  
* **Recommendation Agent —** Consolidates results, generates personalized recommendations, and provides purchase-versus-wait analysis.

The candidate should explain the rationale for the chosen architecture and how information flows between its components.

# **6\. Expected Deliverables**

1. Working prototype: a functional AI automobile recommendation agent.  
2. Source code: complete Python implementation with Google Gemini and ADK integration.  
3. Architecture diagram: visual representation of the agent architecture, tools, and information flow.  
4. README: setup instructions, dependencies, configuration, and execution steps.  
5. Demonstration: a short video or live demonstration covering the key capabilities.  
6. Technical notes: brief explanation of agent design, tool integrations, data sources, and key implementation decisions.

# **7\. Evaluation Criteria**

| Evaluation parameter | Weight |
| :---- | ----- |
| **Understanding of requirements and intent extraction** | 15% |
| **Gemini and Google ADK implementation** | 20% |
| **Agent architecture and orchestration** | 20% |
| **Automobile recommendation accuracy** | 15% |
| **Real-time news retrieval and source reliability** | 15% |
| **Conversation memory and contextual reasoning** | 10% |
| **Code quality and documentation** | 5% |
| **TOTAL** | **100%** |

# **8\. Test Scenarios**

**Scenario 1 — Basic Recommendation**

*“I need a 5-seater SUV under ₹15 lakh. I prefer Tata or Hyundai.”*

Expected: Relevant vehicle recommendations with specifications and pricing.

**Scenario 2 — Brand and Budget Comparison**

*“Compare the Hyundai Creta and Kia Seltos within a budget of ₹20 lakh.”*

Expected: A structured comparison covering pricing, dimensions, performance, features, and safety.

**Scenario 3 — Upcoming Launches**

*“I am planning to buy an SUV in the next six months. Are there any upcoming launches from Mahindra or Tata that I should consider?”*

Expected: Recent launch information, expected timelines, source links, and a purchase-versus-wait recommendation.

**Scenario 4 — Dynamic Preference Modification**

*“I initially wanted a petrol SUV, but I am now considering an electric vehicle. My budget remains ₹20 lakh.”*

Expected: Update the fuel preference while retaining the other relevant constraints.

**Scenario 5 — Insufficient Information**

*“I want a premium family car. What should I buy?”*

Expected: Ask relevant clarifying questions before making recommendations.

# **9\. Constraints and Considerations**

* Google Gemini and Google ADK must be used.  
* Publicly available APIs, datasets, and web-search integrations may be used.  
* The candidate may choose the database and frontend framework.  
* The implementation should be modular and extensible.  
* API keys and credentials must be managed through environment variables and must not be committed to source control.  
* The agent must not fabricate vehicle specifications, pricing, or launch dates.  
* Time-sensitive information must include source references and dates.  
* If reliable information is unavailable, the agent should explicitly communicate the uncertainty.

# **10\. Expected Outcome**

The final solution should demonstrate how an AI-powered automobile consultant can translate a customer's natural-language requirements into personalized vehicle recommendations and actionable purchase insights.

**The objective is not simply to build a chatbot that answers automobile-related questions. The candidate is expected to develop a functional, tool-enabled AI agent that understands customer intent, retrieves external information, coordinates specialized tasks, maintains conversational context, and produces reliable, source-grounded recommendations.**

*— End of Assignment —*