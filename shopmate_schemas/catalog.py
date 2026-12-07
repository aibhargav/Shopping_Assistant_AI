"""Category registry models and dynamic typed specification views.

The registry is intentionally empty initially: ShopMate AI System Design V2
lists illustrative category fields, but does not define every field's dtype,
unit, enum values, valid range, required status, or usage weights. Populate
those decisions explicitly before enabling category-specific validation.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, create_model, field_validator, model_validator

from .common import Category, SchemaModel

FieldDType = Literal["int", "float", "str", "bool", "enum", "list_str"]
FieldOrigin = Literal["offer", "spec"]

_DTYPE_TO_PYTHON: dict[str, Any] = {
    "int": StrictInt,
    "float": StrictFloat,
    "str": StrictStr,
    "bool": StrictBool,
    "enum": StrictStr,
    "list_str": list[StrictStr],
}


class FieldDef(SchemaModel):
    """Definition of one canonical category field."""

    name: str = Field(min_length=1)
    dtype: FieldDType
    unit: str | None = None
    enum_values: list[str] | None = None
    valid_range: tuple[float, float] | None = None
    higher_is_better: bool | None = None
    origin: FieldOrigin = "spec"

    @field_validator("name", "unit")
    @classmethod
    def strip_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("enum_values")
    @classmethod
    def validate_enum_values(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        cleaned = [v.strip() for v in values]
        if any(not v for v in cleaned):
            raise ValueError("enum_values must not contain blank values")
        if len({v.casefold() for v in cleaned}) != len(cleaned):
            raise ValueError("enum_values must be unique (case-insensitive)")
        return cleaned

    @model_validator(mode="after")
    def validate_definition(self) -> "FieldDef":
        if self.dtype == "enum" and not self.enum_values:
            raise ValueError("enum fields require non-empty enum_values")
        if self.dtype != "enum" and self.enum_values is not None:
            raise ValueError("enum_values are only valid when dtype='enum'")
        if self.valid_range is not None:
            low, high = self.valid_range
            if low > high:
                raise ValueError("valid_range lower bound must be <= upper bound")
            if self.dtype not in ("int", "float"):
                raise ValueError("valid_range is only valid for int/float fields")
        if self.origin == "offer" and self.higher_is_better is not None:
            raise ValueError("higher_is_better applies to specification fields, not offer fields")
        return self


class UsageProfile(SchemaModel):
    """Weights and full-score thresholds for a named usage scenario."""

    name: str = Field(min_length=1)
    field_weights: dict[str, float]
    good_enough: dict[str, float] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("name must not be blank")
        return value

    @field_validator("field_weights")
    @classmethod
    def validate_weights(cls, weights: dict[str, float]) -> dict[str, float]:
        if not weights:
            raise ValueError("field_weights must not be empty")
        cleaned: dict[str, float] = {}
        for key, value in weights.items():
            field_name = key.strip()
            if not field_name:
                raise ValueError("field weight keys must not be blank")
            if field_name in cleaned:
                raise ValueError(f"duplicate field weight: {field_name}")
            if not 0 <= value <= 1:
                raise ValueError("each field weight must be between 0 and 1")
            cleaned[field_name] = value
        if abs(sum(cleaned.values()) - 1.0) > 1e-6:
            raise ValueError("field_weights must sum to 1")
        return cleaned

    @field_validator("good_enough")
    @classmethod
    def validate_thresholds(cls, thresholds: dict[str, float]) -> dict[str, float]:
        for key, value in thresholds.items():
            if not key.strip():
                raise ValueError("good_enough field names must not be blank")
            if value < 0:
                raise ValueError("good_enough thresholds must be non-negative")
        return thresholds


class CategorySpec(SchemaModel):
    """Registry entry for one product category."""

    category: Category
    fields: dict[str, FieldDef]
    required_fields: list[str]
    usage_profiles: dict[str, UsageProfile]

    @model_validator(mode="after")
    def validate_registry_references(self) -> "CategorySpec":
        if not self.fields:
            raise ValueError("category must define at least one field")

        for key, definition in self.fields.items():
            if key != definition.name:
                raise ValueError(
                    f"field dictionary key '{key}' must match FieldDef.name '{definition.name}'"
                )

        if len(set(self.required_fields)) != len(self.required_fields):
            raise ValueError("required_fields must not contain duplicates")
        unknown_required = set(self.required_fields) - set(self.fields)
        if unknown_required:
            raise ValueError(f"required_fields contains unknown fields: {sorted(unknown_required)}")

        for key, profile in self.usage_profiles.items():
            if key != profile.name:
                raise ValueError(
                    f"usage profile key '{key}' must match UsageProfile.name '{profile.name}'"
                )
            referenced = set(profile.field_weights) | set(profile.good_enough)
            unknown = referenced - set(self.fields)
            if unknown:
                raise ValueError(
                    f"usage profile '{key}' references unknown fields: {sorted(unknown)}"
                )
            offer_fields = {
                field_name for field_name in referenced
                if self.fields[field_name].origin == "offer"
            }
            if offer_fields:
                raise ValueError(
                    f"usage profiles must score specification fields, not offer fields: {sorted(offer_fields)}"
                )
        return self


# Populated only after category-specific field metadata and usage weights are
# explicitly agreed. Do not infer dtype/ranges/required status from field names.
CATEGORY_REGISTRY: dict[Category, CategorySpec] = {}


def validate_category_registry(
    registry: dict[Category, CategorySpec] | None = None,
) -> None:
    """Validate registry key/category consistency."""
    registry = CATEGORY_REGISTRY if registry is None else registry
    for key, spec in registry.items():
        if key != spec.category:
            raise ValueError(
                f"registry key '{key}' does not match CategorySpec.category '{spec.category}'"
            )


def get_category_spec(category: Category) -> CategorySpec:
    """Return a registered category or raise a clear configuration error."""
    try:
        return CATEGORY_REGISTRY[category]
    except KeyError as exc:
        raise KeyError(
            f"No registry entry configured for category '{category}'. "
            "Populate CATEGORY_REGISTRY before using category-specific validation."
        ) from exc


def create_category_model(
    category: Category,
    *,
    registry: dict[Category, CategorySpec] | None = None,
) -> type:
    """Build a strict Pydantic model containing only fields for this category.

    Required registry fields become required model fields. Other fields are
    optional and default to None. Offer-origin fields are excluded because
    V2 says offer data belongs to ProductListing, not normalized specs.
    """
    registry = CATEGORY_REGISTRY if registry is None else registry
    validate_category_registry(registry)
    if category not in registry:
        raise KeyError(f"No registry entry configured for category '{category}'")

    spec = registry[category]
    model_fields: dict[str, tuple[Any, Any]] = {}
    for field_name, definition in spec.fields.items():
        if definition.origin == "offer":
            continue

        python_type = _DTYPE_TO_PYTHON[definition.dtype]
        if definition.dtype == "enum":
            python_type = Literal[tuple(definition.enum_values or [])]

        field_kwargs: dict[str, Any] = {}
        if definition.valid_range is not None:
            field_kwargs = {"ge": definition.valid_range[0], "le": definition.valid_range[1]}

        if field_name in spec.required_fields:
            default: Any = Field(..., **field_kwargs)
        else:
            python_type = python_type | None
            default = Field(default=None, **field_kwargs)
        model_fields[field_name] = (python_type, default)

    model_name = f"{category.title().replace('_', '')}Specs"
    return create_model(
        model_name,
        __config__=ConfigDict(extra="forbid", validate_assignment=True),
        **model_fields,
    )
