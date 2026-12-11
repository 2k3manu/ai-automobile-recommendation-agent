"""Deterministic vehicle catalog search, comparison, and budget-realism tools."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from auto_agent.config import settings
from auto_agent.schemas import (
    SUV_SUBCATEGORIES,
    VehicleRecord,
    normalize_brands,
    normalize_budget_to_lakhs,
    normalize_categories,
    normalize_fuel_types,
)

UNAVAILABLE_NCAP_TEXT = "Not officially tested (Global NCAP / Bharat NCAP rating unavailable)"
UNAVAILABLE_BOOT_TEXT = "Not officially published / unavailable"


@lru_cache(maxsize=8)
def _load_catalog_cached(resolved_path: str, mtime_ns: int) -> tuple[VehicleRecord, ...]:
    del mtime_ns  # Cache key ensures reload whenever JSON file changes on disk.
    raw = json.loads(Path(resolved_path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError("Vehicle catalog JSON must contain a top-level list of records.")
    return tuple(VehicleRecord.model_validate(item) for item in raw)


def load_vehicle_catalog(catalog_path: Path | None = None) -> list[VehicleRecord]:
    """Load and validate all vehicles from data/indian_vehicles.json."""
    target = (catalog_path or settings.catalog_path).resolve()
    stat = target.stat()
    return list(_load_catalog_cached(str(target), stat.st_mtime_ns))


def _normalize_lookup_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _fuzzy_match_vehicle(query: str, catalog: list[VehicleRecord]) -> VehicleRecord | None:
    """Resolve user-supplied model names (e.g. 'Hyundai Creta', 'Creta', 'XUV3XO')."""
    needle = _normalize_lookup_key(query)
    if not needle:
        return None

    # Pass 1: Exact match against id, 'brand model', or model name.
    for vehicle in catalog:
        candidates = {
            _normalize_lookup_key(vehicle.id),
            _normalize_lookup_key(f"{vehicle.brand} {vehicle.model}"),
            _normalize_lookup_key(vehicle.model),
        }
        if needle in candidates:
            return vehicle

    # Pass 2: Substring match preferring longer normalized model/brand+model names.
    scored: list[tuple[int, VehicleRecord]] = []
    for vehicle in catalog:
        full_name = _normalize_lookup_key(f"{vehicle.brand} {vehicle.model}")
        model_only = _normalize_lookup_key(vehicle.model)
        if needle in full_name or full_name in needle or needle in model_only:
            scored.append((abs(len(full_name) - len(needle)), vehicle))

    if not scored:
        return None
    scored.sort(key=lambda pair: pair[0])
    return scored[0][1]


def _budget_fit_note(vehicle: VehicleRecord, budget_max_lakhs: float | None) -> str:
    if budget_max_lakhs is None:
        return f"Ex-showroom ₹{vehicle.ex_showroom_min_lakhs:.2f}–{vehicle.ex_showroom_max_lakhs:.2f}L"
    if vehicle.ex_showroom_max_lakhs <= budget_max_lakhs:
        return f"All variants fit within ₹{budget_max_lakhs:.2f}L"
    if vehicle.ex_showroom_min_lakhs <= budget_max_lakhs:
        return (
            f"Entry/mid variants fit within ₹{budget_max_lakhs:.2f}L "
            f"(top trims go up to ₹{vehicle.ex_showroom_max_lakhs:.2f}L)"
        )
    diff = vehicle.ex_showroom_min_lakhs - budget_max_lakhs
    return (
        f"Starts ₹{diff:.2f}L above ₹{budget_max_lakhs:.2f}L budget "
        f"(starts at ₹{vehicle.ex_showroom_min_lakhs:.2f}L)"
    )


def _format_vehicle_dict(
    vehicle: VehicleRecord,
    budget_max_lakhs: float | None = None,
) -> dict[str, Any]:
    """Serialize a VehicleRecord with explicit unavailability markers for null fields."""
    data = vehicle.model_dump()
    data["ex_showroom_price_display"] = (
        f"₹{vehicle.ex_showroom_min_lakhs:.2f}–{vehicle.ex_showroom_max_lakhs:.2f} lakh"
    )
    data["boot_space_display"] = (
        f"{vehicle.boot_space_liters} litres"
        if vehicle.boot_space_liters is not None
        else UNAVAILABLE_BOOT_TEXT
    )
    data["ncap_rating_display"] = (
        vehicle.ncap_rating if vehicle.ncap_rating else UNAVAILABLE_NCAP_TEXT
    )
    data["budget_fit_note"] = _budget_fit_note(vehicle, budget_max_lakhs)
    return data


def _matches_filters(
    vehicle: VehicleRecord,
    categories: list[str] | None = None,
    brands: list[str] | None = None,
    budget_min_lakhs: float | None = None,
    budget_max_lakhs: float | None = None,
    seating_capacity: int | None = None,
    fuel_types: list[str] | None = None,
    min_boot_space_liters: int | None = None,
    require_safety_rating: bool = False,
) -> bool:
    if categories and vehicle.category not in categories:
        return False
    if brands and vehicle.brand not in brands:
        return False
    if budget_max_lakhs is not None and vehicle.ex_showroom_min_lakhs > budget_max_lakhs:
        return False
    if budget_min_lakhs is not None and vehicle.ex_showroom_max_lakhs < budget_min_lakhs:
        return False
    if seating_capacity is not None and not any(
        seats >= seating_capacity for seats in vehicle.seating_capacity
    ):
        return False
    if fuel_types and not (set(vehicle.fuel_types) & set(fuel_types)):
        return False
    if min_boot_space_liters is not None and (
        vehicle.boot_space_liters is None or vehicle.boot_space_liters < min_boot_space_liters
    ):
        return False
    if not require_safety_rating:
        return True
    return bool(
        vehicle.ncap_rating
        and (
            vehicle.ncap_rating.startswith("5-Star")
            or vehicle.ncap_rating.startswith("4-Star")
        )
    )


def _score_vehicle(
    vehicle: VehicleRecord,
    budget_max_lakhs: float | None,
    seating_capacity: int | None,
    fuel_types: list[str] | None = None,
) -> tuple[int, int, int, float, int, float]:
    """Rank matches deterministically by fuel alignment, budget coverage, seating, and safety."""
    # When user did not ask specifically for electric, rank mainstream ICE/CNG/Hybrid first.
    fuel_alignment = 1 if (fuel_types is not None or vehicle.category != "ev_suv") else 0
    full_budget_fit = (
        1 if (budget_max_lakhs is not None and vehicle.ex_showroom_max_lakhs <= budget_max_lakhs) else 0
    )
    if budget_max_lakhs is not None:
        span = max(0.1, vehicle.ex_showroom_max_lakhs - vehicle.ex_showroom_min_lakhs)
        covered = max(0.0, min(budget_max_lakhs, vehicle.ex_showroom_max_lakhs) - vehicle.ex_showroom_min_lakhs)
        coverage_bucket = round(covered / span, 2)
        price_gap = abs(budget_max_lakhs - vehicle.ex_showroom_min_lakhs)
    else:
        coverage_bucket = 1.0
        price_gap = vehicle.ex_showroom_min_lakhs
    exact_seating = (
        1 if (seating_capacity is not None and seating_capacity in vehicle.seating_capacity) else 0
    )
    safety_rank = (
        2
        if (vehicle.ncap_rating and vehicle.ncap_rating.startswith("5-Star"))
        else (1 if vehicle.ncap_rating else 0)
    )
    return (-fuel_alignment, -full_budget_fit, -exact_seating, -coverage_bucket, -safety_rank, price_gap)


def search_vehicles(
    category: list[str] | None = None,
    preferred_brands: list[str] | None = None,
    budget_min_lakhs: float | None = None,
    budget_max_lakhs: float | None = None,
    seating_capacity: int | None = None,
    fuel_types: list[str] | None = None,
    min_boot_space_liters: int | None = None,
    require_safety_rating: bool = False,
    limit: int = 6,
) -> dict[str, Any]:
    """Search the curated Indian vehicle catalog using deterministic filters and progressive relaxation.

    Args:
        category: Vehicle body styles (e.g., ["suv"], ["compact_suv", "midsize_suv"], ["sedan"]).
        preferred_brands: Preferred OEMs (e.g., ["Tata", "Hyundai"]).
        budget_min_lakhs: Minimum ex-showroom budget in INR lakhs.
        budget_max_lakhs: Maximum ex-showroom budget in INR lakhs.
        seating_capacity: Required minimum passenger seating capacity (2-9).
        fuel_types: Desired fuel types (e.g., ["petrol"], ["electric"], ["hybrid", "cng"]).
        min_boot_space_liters: Optional minimum luggage boot capacity in litres.
        require_safety_rating: When True, filters for 4-Star or 5-Star NCAP rated vehicles.
        limit: Maximum number of vehicle results to return (1-15).
    """
    if limit < 1 or limit > 15:
        return {"status": "error", "message": "limit must be between 1 and 15."}

    try:
        norm_categories = normalize_categories(category)
        norm_brands = normalize_brands(preferred_brands)
        norm_fuels = normalize_fuel_types(fuel_types)
        norm_min = normalize_budget_to_lakhs(budget_min_lakhs)
        norm_max = normalize_budget_to_lakhs(budget_max_lakhs)
    except (ValidationError, ValueError) as exc:
        return {"status": "error", "message": f"Invalid search parameter: {exc}"}

    if norm_min is not None and norm_max is not None and norm_min > norm_max:
        return {
            "status": "error",
            "message": f"budget_min_lakhs ({norm_min}) cannot exceed budget_max_lakhs ({norm_max}).",
        }

    # Include ev_suv automatically if the user seeks an electric SUV under a narrower SUV tag.
    effective_categories = list(norm_categories) if norm_categories else None
    if (
        effective_categories
        and norm_fuels
        and "electric" in norm_fuels
        and any(cat in SUV_SUBCATEGORIES for cat in effective_categories)
        and "ev_suv" not in effective_categories
    ):
        effective_categories.append("ev_suv")

    catalog = load_vehicle_catalog()
    exact_matches = [
        v
        for v in catalog
        if _matches_filters(
            v,
            categories=effective_categories,
            brands=norm_brands,
            budget_min_lakhs=norm_min,
            budget_max_lakhs=norm_max,
            seating_capacity=seating_capacity,
            fuel_types=norm_fuels,
            min_boot_space_liters=min_boot_space_liters,
            require_safety_rating=require_safety_rating,
        )
    ]
    exact_matches.sort(key=lambda v: _score_vehicle(v, norm_max, seating_capacity, norm_fuels))
    limited_exact = exact_matches[:limit]

    relaxed_matches: list[VehicleRecord] = []
    relaxation_reason: str | None = None

    # Supplement with cross-brand / stretch options if fewer than 3 exact matches exist.
    if len(limited_exact) < 3:
        seen_ids = {v.id for v in limited_exact}
        reasons: list[str] = []

        if norm_brands:
            cross_brand = [
                v
                for v in catalog
                if v.id not in seen_ids
                and _matches_filters(
                    v,
                    categories=effective_categories,
                    brands=None,
                    budget_min_lakhs=norm_min,
                    budget_max_lakhs=norm_max,
                    seating_capacity=seating_capacity,
                    fuel_types=norm_fuels,
                    min_boot_space_liters=min_boot_space_liters,
                    require_safety_rating=require_safety_rating,
                )
            ]
            cross_brand.sort(key=lambda v: _score_vehicle(v, norm_max, seating_capacity, norm_fuels))
            for item in cross_brand:
                if item.id not in seen_ids:
                    relaxed_matches.append(item)
                    seen_ids.add(item.id)
            if cross_brand:
                reasons.append("Relaxed preferred_brands filter to surface cross-brand matches.")

        if len(limited_exact) + len(relaxed_matches) == 0 and norm_max is not None:
            stretched_max = round(norm_max * 1.2, 2)
            budget_stretched = [
                v
                for v in catalog
                if v.id not in seen_ids
                and _matches_filters(
                    v,
                    categories=effective_categories,
                    brands=None,
                    budget_min_lakhs=None,
                    budget_max_lakhs=stretched_max,
                    seating_capacity=seating_capacity,
                    fuel_types=norm_fuels,
                )
            ]
            budget_stretched.sort(key=lambda v: _score_vehicle(v, stretched_max, seating_capacity, norm_fuels))
            for item in budget_stretched:
                if item.id not in seen_ids:
                    relaxed_matches.append(item)
                    seen_ids.add(item.id)
            if budget_stretched:
                reasons.append(
                    f"Relaxed budget ceiling by +20% (up to ₹{stretched_max:.2f}L) and brand filter."
                )

        if len(limited_exact) + len(relaxed_matches) == 0:
            category_relaxed = [
                v
                for v in catalog
                if v.id not in seen_ids
                and _matches_filters(
                    v,
                    categories=None,
                    brands=None,
                    budget_min_lakhs=None,
                    budget_max_lakhs=round(norm_max * 1.25, 2) if norm_max is not None else None,
                    seating_capacity=seating_capacity,
                    fuel_types=None,
                )
            ]
            category_relaxed.sort(key=lambda v: _score_vehicle(v, norm_max, seating_capacity, norm_fuels))
            relaxed_matches.extend(category_relaxed[:limit])
            if category_relaxed:
                reasons.append(
                    "No exact segment+fuel combination exists in catalog; showing nearest seating/budget alternatives."
                )

        if reasons:
            relaxation_reason = " ".join(reasons)

    relaxed_matches = relaxed_matches[:limit]
    last_verified = max((v.last_verified for v in catalog), default="unavailable")

    return {
        "status": "ok" if limited_exact else "no_exact_match",
        "exact_match_count": len(exact_matches),
        "matches": [_format_vehicle_dict(v, norm_max) for v in limited_exact],
        "relaxed_matches": [_format_vehicle_dict(v, norm_max) for v in relaxed_matches],
        "relaxation_reason": relaxation_reason,
        "catalog_last_verified": last_verified,
    }


def compare_vehicles(
    model_names: list[str],
    budget_max_lakhs: float | None = None,
) -> dict[str, Any]:
    """Compare 2 to 5 Indian vehicles side by side using curated catalog specifications.

    Args:
        model_names: List of vehicle names to compare (e.g., ["Hyundai Creta", "Kia Seltos"]).
        budget_max_lakhs: Optional maximum ex-showroom budget in INR lakhs for trim-fit context.
    """
    if not model_names or len(model_names) < 2:
        return {
            "status": "error",
            "message": "Please provide at least 2 model names to compare.",
        }

    try:
        norm_max = normalize_budget_to_lakhs(budget_max_lakhs)
    except ValueError as exc:
        return {"status": "error", "message": f"Invalid budget_max_lakhs: {exc}"}

    catalog = load_vehicle_catalog()
    resolved: list[VehicleRecord] = []
    seen_ids: set[str] = set()
    missing_models: list[str] = []

    for raw_name in model_names[:5]:
        matched = _fuzzy_match_vehicle(raw_name, catalog)
        if matched is None:
            missing_models.append(raw_name)
        elif matched.id not in seen_ids:
            resolved.append(matched)
            seen_ids.add(matched.id)

    if not resolved:
        return {
            "status": "not_found",
            "compared_vehicles": [],
            "missing_models": missing_models,
            "message": "None of the requested models exist in the curated catalog; use web search fallback.",
        }

    formatted = [_format_vehicle_dict(v, norm_max) for v in resolved]
    lowest_price = min(resolved, key=lambda v: v.ex_showroom_min_lakhs)
    rated_five_star = [
        f"{v.brand} {v.model}"
        for v in resolved
        if v.ncap_rating and v.ncap_rating.startswith("5-Star")
    ]
    boot_known = [v for v in resolved if v.boot_space_liters is not None]
    largest_boot = max(boot_known, key=lambda v: v.boot_space_liters or 0) if boot_known else None

    highlights: dict[str, Any] = {
        "lowest_entry_price": f"{lowest_price.brand} {lowest_price.model} (₹{lowest_price.ex_showroom_min_lakhs:.2f}L)",
        "five_star_ncap_models": rated_five_star or ["None verified with 5-Star NCAP in comparison"],
        "largest_boot_space": (
            f"{largest_boot.brand} {largest_boot.model} ({largest_boot.boot_space_liters} litres)"
            if largest_boot
            else UNAVAILABLE_BOOT_TEXT
        ),
    }

    budget_note = None
    if norm_max is not None:
        exceeding = [
            f"{v.brand} {v.model} (top trim ₹{v.ex_showroom_max_lakhs:.2f}L)"
            for v in resolved
            if v.ex_showroom_max_lakhs > norm_max
        ]
        if exceeding:
            budget_note = (
                f"Under ₹{norm_max:.2f}L ex-showroom, entry/mid trims qualify while top trims exceed for: "
                + ", ".join(exceeding)
            )
        else:
            budget_note = f"All variants of the compared models fit within ₹{norm_max:.2f}L ex-showroom."

    return {
        "status": "partial" if missing_models else "ok",
        "compared_vehicles": formatted,
        "missing_models": missing_models,
        "comparison_highlights": highlights,
        "budget_note": budget_note,
    }


def check_budget_realism(
    budget_max_lakhs: float,
    category: list[str] | None = None,
    seating_capacity: int | None = None,
    fuel_types: list[str] | None = None,
    preferred_brands: list[str] | None = None,
) -> dict[str, Any]:
    """Assess whether the customer's budget and brand constraints are realistic in India.

    Args:
        budget_max_lakhs: Customer maximum ex-showroom budget in INR lakhs.
        category: Target vehicle categories (e.g., ["suv"]).
        seating_capacity: Required minimum seats (e.g., 5 or 7).
        fuel_types: Target fuels (e.g., ["electric"], ["petrol"]).
        preferred_brands: Preferred brands (e.g., ["Hyundai", "Kia"]).
    """
    try:
        norm_max = normalize_budget_to_lakhs(budget_max_lakhs)
        if norm_max is None or norm_max <= 0:
            raise ValueError("budget_max_lakhs must be greater than 0.")
        norm_categories = normalize_categories(category)
        norm_fuels = normalize_fuel_types(fuel_types)
        norm_brands = normalize_brands(preferred_brands)
    except ValueError as exc:
        return {"status": "error", "message": f"Invalid parameter: {exc}"}

    effective_categories = list(norm_categories) if norm_categories else None
    if (
        effective_categories
        and norm_fuels
        and "electric" in norm_fuels
        and any(cat in SUV_SUBCATEGORIES for cat in effective_categories)
        and "ev_suv" not in effective_categories
    ):
        effective_categories.append("ev_suv")

    catalog = load_vehicle_catalog()
    segment_pool = [
        v
        for v in catalog
        if _matches_filters(
            v,
            categories=effective_categories,
            brands=None,
            seating_capacity=seating_capacity,
            fuel_types=norm_fuels,
        )
    ]

    if not segment_pool:
        # Conflicting combination absent from mass-market catalog (e.g., 7-seater EV SUV under 10L).
        nearest_seating = [
            v
            for v in catalog
            if _matches_filters(
                v,
                categories=None,
                brands=None,
                seating_capacity=seating_capacity,
                budget_max_lakhs=round(norm_max * 1.35, 2),
            )
        ]
        nearest_fuel = [
            v
            for v in catalog
            if _matches_filters(
                v,
                categories=effective_categories,
                brands=None,
                fuel_types=norm_fuels,
                budget_max_lakhs=round(norm_max * 1.5, 2),
            )
        ]
        alternatives = {v.id: v for v in (nearest_seating + nearest_fuel)}.values()
        alt_list = sorted(alternatives, key=lambda v: v.ex_showroom_min_lakhs)[:4]
        return {
            "status": "ok",
            "is_realistic": False,
            "brand_has_match": False,
            "segment_entry_price_lakhs": None,
            "diagnosis": (
                "No vehicle in the curated Indian mass-market catalog matches all constraints simultaneously "
                f"(budget ≤ ₹{norm_max:.2f}L, seating={seating_capacity}, fuel={norm_fuels}, "
                f"category={effective_categories}). Either relax seating/fuel or raise the budget ceiling."
            ),
            "suggested_alternatives": [_format_vehicle_dict(v, norm_max) for v in alt_list],
        }

    segment_entry = min(v.ex_showroom_min_lakhs for v in segment_pool)
    within_budget_all = [v for v in segment_pool if v.ex_showroom_min_lakhs <= norm_max]
    is_realistic = len(within_budget_all) > 0

    brand_matches = [
        v
        for v in within_budget_all
        if not norm_brands or v.brand in norm_brands
    ]
    brand_has_match = len(brand_matches) > 0

    if not is_realistic:
        gap = round(segment_entry - norm_max, 2)
        diagnosis = (
            f"Budget of ₹{norm_max:.2f}L is below the segment entry floor of ₹{segment_entry:.2f}L "
            f"(short by ₹{gap:.2f}L ex-showroom)."
        )
        alt_pool = sorted(segment_pool, key=lambda v: v.ex_showroom_min_lakhs)[:4]
    elif norm_brands and not brand_has_match:
        diagnosis = (
            f"Budget of ₹{norm_max:.2f}L is realistic overall (segment starts at ₹{segment_entry:.2f}L), "
            f"but preferred brand(s) {norm_brands} have no matching vehicle within ₹{norm_max:.2f}L."
        )
        alt_pool = sorted(within_budget_all, key=lambda v: _score_vehicle(v, norm_max, seating_capacity, norm_fuels))[:4]
    else:
        diagnosis = (
            f"Budget of ₹{norm_max:.2f}L is realistic; {len(brand_matches)} matching model(s) "
            f"start at or below ₹{norm_max:.2f}L."
        )
        cross_brand_extras = [v for v in within_budget_all if v not in brand_matches]
        alt_pool = sorted(
            brand_matches + cross_brand_extras,
            key=lambda v: _score_vehicle(v, norm_max, seating_capacity, norm_fuels),
        )[:4]

    return {
        "status": "ok",
        "is_realistic": is_realistic,
        "brand_has_match": brand_has_match,
        "segment_entry_price_lakhs": segment_entry,
        "diagnosis": diagnosis,
        "suggested_alternatives": [_format_vehicle_dict(v, norm_max) for v in alt_pool],
    }


def get_vehicle_details(model_name: str) -> dict[str, Any]:
    """Retrieve complete curated specifications for a single Indian car model.

    Args:
        model_name: Vehicle model name (e.g., "Hyundai Creta" or "Tata Nexon.ev").
    """
    catalog = load_vehicle_catalog()
    matched = _fuzzy_match_vehicle(model_name, catalog)
    if matched is None:
        return {
            "status": "not_found",
            "requested_model": model_name,
            "message": (
                f"{model_name!r} is not in the curated Indian catalog; "
                "use the web search tool to check official specifications."
            ),
        }
    return {
        "status": "ok",
        "vehicle": _format_vehicle_dict(matched),
    }
