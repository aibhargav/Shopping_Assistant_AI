"""Shared primitives and enums used across ShopMate AI contracts."""

from datetime import date
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StringConstraints,
)


# ============================================================
# ENUMS
# ============================================================

Category = Literal["laptop", "smartphone", "tablet"]

Marketplace = Literal["amazon", "flipkart"]

Intent = Literal[
    "NEW_SEARCH",
    "MODIFY_SEARCH",
    "COMPARE_PRODUCTS",
    "PRODUCT_EDUCATION",
    "EXPLAIN_RECOMMENDATION",
    "GENERAL_QUERY",
]

AgentName = Literal[
    "discovery",
    "intelligence",
    "education",
    "recommendation",
]

Status = Literal["success", "partial", "failed"]

Verdict = Literal["pass", "fail", "unverified"]

AttrSource = Literal[
    "spec_block",
    "title",
    "description",
    "detail_page",
    "model_lookup",
]


# ============================================================
# COMMON FIELD TYPES
# ============================================================

NonEmptyStr = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
    ),
]

FiniteNonNegative = Annotated[
    float,
    Field(ge=0, allow_inf_nan=False),
]


# ============================================================
# BASE SCHEMA
# ============================================================

class SchemaModel(BaseModel):
    """Base contract for all ShopMate AI Pydantic schemas."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )


# ============================================================
# MONEY
# ============================================================

class Money(SchemaModel):
    amount: FiniteNonNegative

    currency: str = Field(
        default="INR",
        min_length=3,
        max_length=3,
        pattern=r"^[A-Z]{3}$",
    )


# ============================================================
# TOOL ERROR
# ============================================================

class ToolError(SchemaModel):
    code: Literal[
        "TIMEOUT",
        "RATE_LIMITED",
        "BLOCKED",
        "PARSE_ERROR",
        "NOT_FOUND",
        "INVALID_INPUT",
        "LLM_ERROR",
        "UNKNOWN",
    ]

    message: NonEmptyStr
    retryable: bool = False
    source: str | None = None
    subject_id: str | None = None


# ============================================================
# SOURCE REFERENCE
# ============================================================

class SourceRef(SchemaModel):
    source_id: NonEmptyStr
    title: NonEmptyStr
    url: HttpUrl | None = None
    published: date | None = None
