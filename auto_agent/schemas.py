"""Pydantic v2 schemas and canonical Indian automotive normalizers."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

BodyType = Literal[
    "hatchback",
    "sedan",
    "compact_suv",
    "midsize_suv",
    "three_row_suv",
    "muv",
    "ev_suv",
]
FuelType = Literal["petrol", "diesel", "electric", "hybrid", "cng"]
UsageType = Literal["city", "highway", "family", "mixed", "commercial"]
IntentMode = Literal["purchase_recommendation", "model_comparison", "upcoming_launches"]
ReliabilityTag = Literal["Confirmed Launch", "Official Announcement", "Media Speculation"]

SUV_SUBCATEGORIES: list[str] = ["compact_suv", "midsize_suv", "three_row_suv", "ev_suv"]

_CATEGORY_ALIASES: dict[str, list[str]] = {
    "suv": SUV_SUBCATEGORIES,
    "suvs": SUV_SUBCATEGORIES,
    "sport utility vehicle": SUV_SUBCATEGORIES,
    "sports utility vehicle": SUV_SUBCATEGORIES,
    "crossover": ["compact_suv", "midsize_suv"],
    "compact suv": ["compact_suv"],
    "subcompact suv": ["compact_suv"],
    "sub 4m suv": ["compact_suv"],
    "micro suv": ["compact_suv"],
    "midsize suv": ["midsize_suv"],
    "mid size suv": ["midsize_suv"],
    "c suv": ["midsize_suv"],
    "three row suv": ["three_row_suv"],
    "3 row suv": ["three_row_suv"],
    "7 seater suv": ["three_row_suv"],
    "full size suv": ["three_row_suv"],
    "ev suv": ["ev_suv"],
    "electric suv": ["ev_suv"],
    "hatchback": ["hatchback"],
    "hatch": ["hatchback"],
    "sedan": ["sedan"],
    "saloon": ["sedan"],
    "muv": ["muv"],
    "mpv": ["muv"],
    "minivan": ["muv"],
}

_FUEL_ALIASES: dict[str, FuelType] = {
    "petrol": "petrol",
    "gas": "petrol",
    "gasoline": "petrol",
    "turbo petrol": "petrol",
    "diesel": "diesel",
    "ev": "electric",
    "electric": "electric",
    "electric vehicle": "electric",
    "bev": "electric",
    "battery electric": "electric",
    "hybrid": "hybrid",
    "strong hybrid": "hybrid",
    "mild hybrid": "hybrid",
    "e:hev": "hybrid",
    "ehev": "hybrid",
    "self-charging hybrid": "hybrid",
    "cng": "cng",
    "bi-fuel": "cng",
}

_USAGE_ALIASES: dict[str, UsageType] = {
    "city": "city",
    "city driving": "city",
    "urban": "city",
    "commute": "city",
    "daily commute": "city",
    "highway": "highway",
    "highway driving": "highway",
    "touring": "highway",
    "road trip": "highway",
    "family": "family",
    "family use": "family",
    "mixed": "mixed",
    "all-rounder": "mixed",
    "daily": "mixed",
    "commercial": "commercial",
    "fleet": "commercial",
    "taxi": "commercial",
}

_BRAND_ALIASES: dict[str, str] = {
    "maruti": "Maruti Suzuki",
    "maruti suzuki": "Maruti Suzuki",
    "suzuki": "Maruti Suzuki",
    "msil": "Maruti Suzuki",
    "tata": "Tata",
    "tata motors": "Tata",
    "mahindra": "Mahindra",
    "mahindra & mahindra": "Mahindra",
    "m&m": "Mahindra",
    "hyundai": "Hyundai",
    "kia": "Kia",
    "toyota": "Toyota",
    "honda": "Honda",
    "mg": "MG",
    "mg motor": "MG",
    "jsw mg": "MG",
    "morris garages": "MG",
    "skoda": "Skoda",
    "vw": "Volkswagen",
    "volkswagen": "Volkswagen",
    "renault": "Renault",
    "nissan": "Nissan",
    "citroen": "Citroen",
    "byd": "BYD",
    "jeep": "Jeep",
}


def _dedupe_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _coerce_to_str_list(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        return parts or None
    if isinstance(raw, (list, tuple, set)):
        parts = [str(item).strip() for item in raw if str(item).strip()]
        return parts or None
    raise ValueError(f"Expected a string or list of strings, got {type(raw).__name__}.")


def _normalize_token(raw: str) -> str:
    return re.sub(r"[\s_-]+", " ", raw.strip().lower())


def normalize_categories(raw: Any) -> list[BodyType] | None:
    """Expand broad aliases like 'suv' before strict BodyType validation."""
    items = _coerce_to_str_list(raw)
    if items is None:
        return None

    expanded: list[str] = []
    unknown: list[str] = []
    for item in items:
        key = _normalize_token(item)
        if key in _CATEGORY_ALIASES:
            expanded.extend(_CATEGORY_ALIASES[key])
        else:
            unknown.append(item)

    if unknown:
        raise ValueError(
            f"Unsupported vehicle category value(s): {unknown}. "
            "Supported categories: hatchback, sedan, suv, compact_suv, midsize_suv, "
            "three_row_suv, ev_suv, muv."
        )
    return _dedupe_preserve(expanded)  # type: ignore[return-value]


def normalize_fuel_types(raw: Any) -> list[FuelType] | None:
    """Map fuel aliases such as 'ev' -> 'electric' before validation."""
    items = _coerce_to_str_list(raw)
    if items is None:
        return None

    normalized: list[str] = []
    unknown: list[str] = []
    for item in items:
        key = _normalize_token(item)
        if key in _FUEL_ALIASES:
            normalized.append(_FUEL_ALIASES[key])
        else:
            unknown.append(item)

    if unknown:
        raise ValueError(
            f"Unsupported fuel type(s): {unknown}. "
            "Supported fuel types: petrol, diesel, electric, hybrid, cng."
        )
    return _dedupe_preserve(normalized)  # type: ignore[return-value]


def normalize_brands(raw: Any) -> list[str] | None:
    """Canonicalize Indian OEM brand names while preserving unknown brands safely."""
    items = _coerce_to_str_list(raw)
    if items is None:
        return None

    normalized: list[str] = []
    for item in items:
        key = _normalize_token(item)
        normalized.append(_BRAND_ALIASES.get(key, item.strip().title()))
    return _dedupe_preserve(normalized)


def normalize_usage_types(raw: Any) -> list[UsageType] | None:
    """Normalize primary usage strings; preserve unknowns only if unmapped."""
    items = _coerce_to_str_list(raw)
    if items is None:
        return None

    normalized: list[str] = []
    unknown: list[str] = []
    for item in items:
        key = _normalize_token(item)
        if key in _USAGE_ALIASES:
            normalized.append(_USAGE_ALIASES[key])
        else:
            unknown.append(item)

    if unknown:
        raise ValueError(
            f"Unsupported usage type(s): {unknown}. "
            "Supported usage types: city, highway, family, mixed, commercial."
        )
    return _dedupe_preserve(normalized)  # type: ignore[return-value]


def normalize_budget_to_lakhs(value: Any) -> float | None:
    """Convert numeric rupees or lakh/crore strings into float lakhs."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("Budget cannot be a boolean.")  # noqa: TRY004
    if isinstance(value, (int, float)):
        numeric = float(value)
        if numeric < 0:
            raise ValueError("Budget cannot be negative.")
        if numeric >= 10_000:
            numeric = round(numeric / 100_000.0, 2)
        return round(numeric, 2)

    if isinstance(value, str):
        cleaned = value.strip().lower().replace(",", "").replace("₹", "").replace("rs.", "").replace("rs", "")
        match = re.search(r"(-?\d+(?:\.\d+)?)", cleaned)
        if not match:
            raise ValueError(f"Could not parse budget value: {value!r}")
        numeric = float(match.group(1))
        if numeric < 0:
            raise ValueError("Budget cannot be negative.")
        if "cr" in cleaned or "crore" in cleaned:
            numeric *= 100.0
        elif "lakh" not in cleaned and not cleaned.endswith("l") and numeric >= 10_000:
            numeric /= 100_000.0
        return round(numeric, 2)

    raise ValueError(f"Unsupported budget type: {type(value).__name__}")


class CustomerPreferences(BaseModel):
    """Structured customer constraints persisted in ADK session.state."""

    category: list[BodyType] | None = None
    preferred_brands: list[str] | None = None
    budget_min_lakhs: float | None = Field(default=None, ge=0.0)
    budget_max_lakhs: float | None = Field(default=None, gt=0.0)
    seating_capacity: int | None = Field(default=None, ge=2, le=9)
    fuel_types: list[FuelType] | None = None
    primary_usage: list[UsageType] | None = None
    space_priority: str | None = None
    priorities: list[str] | None = None
    purchase_timeline_months: int | None = Field(default=None, ge=0, le=36)
    explicit_models_to_compare: list[str] | None = None
    notes: str | None = None

    @field_validator("category", mode="before")
    @classmethod
    def _validate_category(cls, value: Any) -> list[BodyType] | None:
        return normalize_categories(value)

    @field_validator("preferred_brands", mode="before")
    @classmethod
    def _validate_brands(cls, value: Any) -> list[str] | None:
        return normalize_brands(value)

    @field_validator("fuel_types", mode="before")
    @classmethod
    def _validate_fuel_types(cls, value: Any) -> list[FuelType] | None:
        return normalize_fuel_types(value)

    @field_validator("primary_usage", mode="before")
    @classmethod
    def _validate_usage(cls, value: Any) -> list[UsageType] | None:
        return normalize_usage_types(value)

    @field_validator("budget_min_lakhs", "budget_max_lakhs", mode="before")
    @classmethod
    def _validate_budget(cls, value: Any) -> float | None:
        return normalize_budget_to_lakhs(value)

    @field_validator("priorities", "explicit_models_to_compare", mode="before")
    @classmethod
    def _validate_text_lists(cls, value: Any) -> list[str] | None:
        items = _coerce_to_str_list(value)
        return _dedupe_preserve(items) if items is not None else None

    @model_validator(mode="after")
    def _validate_budget_bounds(self) -> CustomerPreferences:
        if (
            self.budget_min_lakhs is not None
            and self.budget_max_lakhs is not None
            and self.budget_min_lakhs > self.budget_max_lakhs
        ):
            raise ValueError(
                f"budget_min_lakhs ({self.budget_min_lakhs}) cannot exceed "
                f"budget_max_lakhs ({self.budget_max_lakhs})."
            )
        return self


class VehicleRecord(BaseModel):
    """Curated Indian passenger vehicle catalog entry."""

    id: str
    brand: str
    model: str
    category: BodyType
    seating_capacity: list[int]
    ex_showroom_min_lakhs: float = Field(gt=0.0)
    ex_showroom_max_lakhs: float = Field(gt=0.0)
    fuel_types: list[FuelType]
    transmissions: list[str]
    powertrain_summary: str
    claimed_mileage_or_range: str
    dimensions_mm: str
    boot_space_liters: int | None = Field(default=None, ge=0)
    ncap_rating: str | None = None
    key_features: list[str]
    pros: list[str]
    cons: list[str]
    best_for_usage: list[UsageType]
    source_url: str
    last_verified: str


class NewsLaunchItem(BaseModel):
    """Normalized automotive news or upcoming launch item with provenance."""

    title: str
    brand: str
    model_name: str
    expected_launch_window: str | None = None
    reliability_tag: ReliabilityTag
    source_name: str
    source_url: str
    published_date: str
    summary: str
    is_stale: bool = False
    freshness_note: str | None = None
