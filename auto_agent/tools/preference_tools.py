"""Deterministic session-state preference tools powered by ADK ToolContext."""

from __future__ import annotations

from google.adk.tools import ToolContext
from pydantic import ValidationError

from auto_agent.schemas import (
    CustomerPreferences,
    IntentMode,
    normalize_budget_to_lakhs,
)

PREFERENCES_STATE_KEY = "customer_preferences"
SHORTLIST_STATE_KEY = "shortlist_context"

_VALID_INTENTS: set[str] = {
    "purchase_recommendation",
    "model_comparison",
    "upcoming_launches",
}


def _compute_clarification_status(
    prefs: CustomerPreferences,
    query_intent: IntentMode,
) -> tuple[bool, list[str]]:
    """Apply intent-aware readiness rules (carving out launches & comparisons)."""
    if query_intent == "upcoming_launches":
        return False, []

    if query_intent == "model_comparison":
        models = prefs.explicit_models_to_compare or []
        if len(models) >= 2:
            return False, []
        return True, ["explicit_models_to_compare"]

    missing: list[str] = []
    if prefs.budget_max_lakhs is None and prefs.budget_min_lakhs is None:
        missing.append("budget_max_lakhs")

    has_body_or_seating = bool(prefs.category) or prefs.seating_capacity is not None
    if not has_body_or_seating:
        missing.append("category_or_seating")

    if not prefs.fuel_types:
        missing.append("fuel_types")

    # Need clarification if budget is absent OR both body/seating and fuel are absent.
    needs_clarification = (
        "budget_max_lakhs" in missing
        or ("category_or_seating" in missing and "fuel_types" in missing)
    )
    return needs_clarification, missing


def update_preferences(
    tool_context: ToolContext,
    category: list[str] | None = None,
    preferred_brands: list[str] | None = None,
    budget_min_lakhs: float | None = None,
    budget_max_lakhs: float | None = None,
    seating_capacity: int | None = None,
    fuel_types: list[str] | None = None,
    primary_usage: list[str] | None = None,
    space_priority: str | None = None,
    priorities: list[str] | None = None,
    purchase_timeline_months: int | None = None,
    explicit_models_to_compare: list[str] | None = None,
    notes: str | None = None,
    clear_fields: list[str] | None = None,
) -> dict:
    """Update customer automobile preferences in ADK session state using partial-merge semantics.

    Only non-null fields overwrite existing constraints; omitted fields are preserved across turns.

    Args:
        category: Vehicle categories (e.g., ["suv"], ["compact_suv", "midsize_suv"], ["sedan"]).
        preferred_brands: Preferred OEMs (e.g., ["Tata", "Hyundai", "Maruti Suzuki"]).
        budget_min_lakhs: Minimum ex-showroom budget in INR lakhs (e.g., 15.0).
        budget_max_lakhs: Maximum ex-showroom budget in INR lakhs (e.g., 20.0).
        seating_capacity: Required passenger seats between 2 and 9 (e.g., 5 or 7).
        fuel_types: Desired fuel types (e.g., ["petrol"], ["electric"], ["hybrid", "cng"]).
        primary_usage: Usage context (e.g., ["city", "highway", "family"]).
        space_priority: Cabin or boot space preference description.
        priorities: Key decision priorities (e.g., ["safety", "mileage", "features"]).
        purchase_timeline_months: Planned purchase horizon in months (e.g., 6).
        explicit_models_to_compare: Specific vehicle names requested for comparison.
        notes: Additional free-text preferences or constraints.
        clear_fields: Optional preference field names to explicitly reset to null.
    """
    existing_raw = tool_context.state.get(PREFERENCES_STATE_KEY)
    merged: dict = dict(existing_raw) if isinstance(existing_raw, dict) else {}

    valid_fields = set(CustomerPreferences.model_fields.keys())
    auto_cleared: list[str] = []

    if clear_fields:
        unknown_clear = [field for field in clear_fields if field not in valid_fields]
        if unknown_clear:
            return {
                "status": "error",
                "updated_fields": [],
                "current_preferences": merged,
                "message": f"Unknown field(s) in clear_fields: {unknown_clear}.",
            }
        for field in clear_fields:
            merged[field] = None

    incoming: dict = {
        "category": category,
        "preferred_brands": preferred_brands,
        "budget_min_lakhs": budget_min_lakhs,
        "budget_max_lakhs": budget_max_lakhs,
        "seating_capacity": seating_capacity,
        "fuel_types": fuel_types,
        "primary_usage": primary_usage,
        "space_priority": space_priority,
        "priorities": priorities,
        "purchase_timeline_months": purchase_timeline_months,
        "explicit_models_to_compare": explicit_models_to_compare,
        "notes": notes,
    }

    try:
        # Normalize budgets early so stale opposite bound can be cleared cleanly if lowered/raised.
        norm_min = normalize_budget_to_lakhs(budget_min_lakhs)
        norm_max = normalize_budget_to_lakhs(budget_max_lakhs)
        if norm_max is not None and norm_min is None:
            old_min = merged.get("budget_min_lakhs")
            if old_min is not None and old_min > norm_max:
                merged["budget_min_lakhs"] = None
                auto_cleared.append("budget_min_lakhs")
        elif norm_min is not None and norm_max is None:
            old_max = merged.get("budget_max_lakhs")
            if old_max is not None and norm_min > old_max:
                merged["budget_max_lakhs"] = None
                auto_cleared.append("budget_max_lakhs")

        updated_fields: list[str] = []
        for key, value in incoming.items():
            if value is not None:
                merged[key] = value
                updated_fields.append(key)

        validated = CustomerPreferences.model_validate(merged)
    except (ValidationError, ValueError) as exc:
        return {
            "status": "error",
            "updated_fields": [],
            "current_preferences": existing_raw if isinstance(existing_raw, dict) else {},
            "message": f"Preference validation failed: {exc}",
        }

    serialized = validated.model_dump(exclude_none=True)
    tool_context.state[PREFERENCES_STATE_KEY] = serialized

    return {
        "status": "updated",
        "updated_fields": updated_fields,
        "auto_cleared_fields": auto_cleared,
        "current_preferences": serialized,
        "message": "Customer preferences updated in session state.",
    }


def get_preferences(
    tool_context: ToolContext,
    query_intent: str = "purchase_recommendation",
) -> dict:
    """Retrieve stored customer preferences and check whether clarifying questions are needed.

    Args:
        query_intent: One of 'purchase_recommendation', 'model_comparison', or 'upcoming_launches'.
    """
    normalized_intent = (query_intent or "purchase_recommendation").strip().lower()
    if normalized_intent not in _VALID_INTENTS:
        return {
            "status": "error",
            "has_preferences": False,
            "current_preferences": {},
            "missing_core_fields": [],
            "needs_clarification": False,
            "message": (
                f"Invalid query_intent {query_intent!r}. "
                f"Expected one of {sorted(_VALID_INTENTS)}."
            ),
        }

    raw_state = tool_context.state.get(PREFERENCES_STATE_KEY)
    if not isinstance(raw_state, dict) or not raw_state:
        empty_prefs = CustomerPreferences()
        needs_clarification, missing = _compute_clarification_status(
            empty_prefs,
            normalized_intent,  # type: ignore[arg-type]
        )
        return {
            "status": "ok",
            "has_preferences": False,
            "query_intent": normalized_intent,
            "current_preferences": {},
            "needs_clarification": needs_clarification,
            "missing_core_fields": missing,
        }

    validated = CustomerPreferences.model_validate(raw_state)
    needs_clarification, missing = _compute_clarification_status(
        validated,
        normalized_intent,  # type: ignore[arg-type]
    )
    return {
        "status": "ok",
        "has_preferences": True,
        "query_intent": normalized_intent,
        "current_preferences": validated.model_dump(exclude_none=True),
        "needs_clarification": needs_clarification,
        "missing_core_fields": missing,
    }


def reset_preferences(tool_context: ToolContext) -> dict:
    """Clear all saved customer preferences and shortlist state for a fresh search."""
    tool_context.state[PREFERENCES_STATE_KEY] = {}
    tool_context.state.pop(SHORTLIST_STATE_KEY, None)
    return {
        "status": "reset",
        "current_preferences": {},
        "message": "Customer preferences cleared from session state.",
    }
