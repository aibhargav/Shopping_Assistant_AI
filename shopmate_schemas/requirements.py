"""User requirements, constraints, preferences and search request."""

from typing import Literal

from pydantic import (
    Field, StrictBool, StrictFloat, StrictInt, StrictStr,
    field_validator, model_validator,
)

from .common import Category, Marketplace, NonEmptyStr, SchemaModel


Operator = Literal["eq", "gte", "lte", "gt", "lt", "in", "contains"]

# Strict union members prevent coercion such as "16" -> 16.
ConstraintValue = (
    StrictBool | StrictInt | StrictFloat | StrictStr | list[StrictStr]
)


class Constraint(SchemaModel):
    """A generic hard requirement or soft preference."""

    constraint_id: NonEmptyStr
    field: NonEmptyStr
    op: Operator
    value: ConstraintValue
    unit: NonEmptyStr | None = None
    raw_text: NonEmptyStr | None = None
    weight: float = Field(
        default=1.0, strict=True, ge=0, le=1, allow_inf_nan=False
    )

    @field_validator("value")
    @classmethod
    def validate_value(cls, value):
        if isinstance(value, float) and not (
            float("-inf") < value < float("inf")
        ):
            raise ValueError("Constraint numeric values must be finite")
        if isinstance(value, list) and not value:
            raise ValueError("Constraint list value cannot be empty")
        return value

    @model_validator(mode="after")
    def validate_operator_value(self):
        if self.op == "in" and not isinstance(self.value, list):
            raise ValueError("'in' requires a list value")
        if self.op == "contains" and not isinstance(self.value, (str, list)):
            raise ValueError("'contains' requires a string or list value")
        if self.op in {"gte", "lte", "gt", "lt"} and (
            isinstance(self.value, bool)
            or not isinstance(self.value, (int, float))
        ):
            raise ValueError(f"'{self.op}' requires a numeric value")
        return self


class Budget(SchemaModel):
    max_price: float | None = Field(
        default=None, strict=True, ge=0, allow_inf_nan=False
    )
    min_price: float | None = Field(
        default=None, strict=True, ge=0, allow_inf_nan=False
    )
    currency: str = Field(
        default="INR", min_length=3, max_length=3, pattern=r"^[A-Z]{3}$"
    )
    inclusive: bool = True

    @model_validator(mode="after")
    def validate_range(self):
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError("min_price cannot exceed max_price")
        return self


def _normalize_brand_list(values: list[str], field_name: str) -> list[str]:
    """Trim brand names and reject blank or duplicate entries."""
    normalized = []
    for value in values:
        brand = value.strip()
        if not brand:
            raise ValueError(f"{field_name} cannot contain blank entries")
        normalized.append(brand)

    folded = [brand.casefold() for brand in normalized]
    if len(folded) != len(set(folded)):
        raise ValueError(f"{field_name} must not contain duplicate brands")
    return normalized


class ProductRequirements(SchemaModel):
    """Hard requirements: failing one makes a product ineligible."""

    budget: Budget = Field(default_factory=Budget)
    constraints: list[Constraint] = Field(default_factory=list)
    brands_include: list[StrictStr] = Field(default_factory=list)
    brands_exclude: list[StrictStr] = Field(default_factory=list)
    condition: list[Literal["new", "refurbished", "used"]] = Field(
        default_factory=lambda: ["new"]
    )

    @field_validator("brands_include", "brands_exclude")
    @classmethod
    def normalize_brand_fields(cls, values, info):
        return _normalize_brand_list(values, info.field_name)

    @field_validator("condition")
    @classmethod
    def validate_condition_list(cls, values):
        if not values:
            raise ValueError("condition must contain at least one value")
        if len(values) != len(set(values)):
            raise ValueError("condition must not contain duplicates")
        return values

    @model_validator(mode="after")
    def validate_brands_and_constraints(self):
        included = {brand.casefold() for brand in self.brands_include}
        excluded = {brand.casefold() for brand in self.brands_exclude}
        if included & excluded:
            raise ValueError("A brand cannot be both included and excluded")

        ids = [item.constraint_id for item in self.constraints]
        if len(ids) != len(set(ids)):
            raise ValueError(
                "constraint_id values must be unique within requirements"
            )
        return self


class ProductPreferences(SchemaModel):
    """Soft preferences: influence ranking but do not determine eligibility."""

    constraints: list[Constraint] = Field(default_factory=list)
    preferred_brands: list[StrictStr] = Field(default_factory=list)

    @field_validator("preferred_brands")
    @classmethod
    def normalize_preferred_brands(cls, values):
        return _normalize_brand_list(values, "preferred_brands")

    @model_validator(mode="after")
    def unique_ids(self):
        ids = [item.constraint_id for item in self.constraints]
        if len(ids) != len(set(ids)):
            raise ValueError("preference constraint_id values must be unique")
        return self


class SearchRequest(SchemaModel):
    category: Category
    requirements: ProductRequirements
    preferences: ProductPreferences = Field(default_factory=ProductPreferences)
    usage: list[NonEmptyStr] = Field(default_factory=list)
    marketplaces: list[Marketplace] = Field(
        default_factory=lambda: ["amazon", "flipkart"]
    )
    max_candidates: int = Field(default=12, strict=True, ge=1, le=30)
    version: int = Field(default=1, strict=True, ge=1)

    @field_validator("usage")
    @classmethod
    def normalize_usage(cls, values):
        normalized = [value.strip() for value in values]
        if any(not value for value in normalized):
            raise ValueError("usage cannot contain blank entries")
        folded = [value.casefold() for value in normalized]
        if len(folded) != len(set(folded)):
            raise ValueError("usage profile names must not contain duplicates")
        return normalized

    @model_validator(mode="after")
    def validate_request(self):
        if len(self.marketplaces) != len(set(self.marketplaces)):
            raise ValueError("marketplaces must not contain duplicates")

        hard_ids = {
            item.constraint_id for item in self.requirements.constraints
        }
        soft_ids = {
            item.constraint_id for item in self.preferences.constraints
        }
        if hard_ids & soft_ids:
            raise ValueError(
                "constraint_id values must be unique across requirements "
                "and preferences within a SearchRequest"
            )
        return self
