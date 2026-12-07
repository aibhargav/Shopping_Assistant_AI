"""Shared utilities for MCP tool implementations."""
from __future__ import annotations
from datetime import datetime, timezone
from typing import Any
import re

from shopmate_schemas.catalog import CATEGORY_REGISTRY, get_category_spec
from shopmate_schemas.common import ToolError
from shopmate_schemas.listings import (
    AttributeValue, ExtractedAttribute, Insight, NormalizedSpecifications,
    ProductAnalysis, UsageFit, ValidationIssue, ValidationReport,
)

def now_utc() -> datetime:
    return datetime.now(timezone.utc)

def tool_error(code: str, message: str, *, retryable: bool = False,
               source: str | None = None, subject_id: str | None = None) -> ToolError:
    return ToolError(code=code, message=message, retryable=retryable,
                     source=source, subject_id=subject_id)

def normalize_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()

def parse_scalar(raw: str) -> bool | int | float | str:
    value = raw.strip()
    if value.casefold() in {"yes", "true", "supported", "present"}:
        return True
    if value.casefold() in {"no", "false", "not supported", "absent"}:
        return False
    number = re.fullmatch(r"[-+]?\d+(?:\.\d+)?", value.replace(",", ""))
    if number:
        parsed = float(value.replace(",", ""))
        return int(parsed) if parsed.is_integer() else parsed
    return value

def registry_for(category: str):
    return CATEGORY_REGISTRY.get(category)

def required_fields(category: str) -> list[str]:
    spec = registry_for(category)
    return list(spec.required_fields) if spec else []

def extract_rule_based(product, category: str) -> dict[str, ExtractedAttribute]:
    """Extract raw label/value pairs. Canonical field mapping happens later."""
    found: dict[str, ExtractedAttribute] = {}
    sources = [
        ("spec_block", product.raw_specifications or {}),
    ]
    # Preserve source precedence: structured block, title, description.
    for source, mapping in sources:
        for label, raw in mapping.items():
            label, raw = str(label).strip(), str(raw).strip()
            if label and raw and label not in found:
                found[label] = ExtractedAttribute(
                    label=label, raw_value=raw, source=source, confidence=0.95
                )
    text_sources = [
        ("title", product.title),
        ("description", product.description or ""),
    ]
    spec = registry_for(category)
    if spec:
        for field_name, definition in spec.fields.items():
            aliases = {normalize_key(field_name), normalize_key(field_name.replace("_", " "))}
            for source, text in text_sources:
                if not text:
                    continue
                for alias in aliases:
                    pattern = re.escape(alias)
                    match = re.search(rf"(?i){pattern}\s*[:=-]?\s*([A-Za-z0-9.+\- ]{{1,50}})", text)
                    if match and field_name not in found:
                        found[field_name] = ExtractedAttribute(
                            label=field_name, raw_value=match.group(1).strip(),
                            source=source, confidence=0.72 if source == "title" else 0.55
                        )
                        break
    return found

def normalize_extracted(category: str, extracted: dict[str, ExtractedAttribute]):
    spec = registry_for(category)
    attributes: dict[str, AttributeValue] = {}
    conflicts: dict[str, list[AttributeValue]] = {}
    unmapped: list[str] = []
    if not spec:
        return NormalizedSpecifications(category=category, attributes={}, conflicts={}), list(extracted)
    by_label = {normalize_key(k): k for k in spec.fields}
    precedence = {"detail_page": 5, "spec_block": 4, "title": 3,
                  "description": 2, "model_lookup": 1}
    for label, item in extracted.items():
        canonical = label if label in spec.fields else by_label.get(normalize_key(label))
        if canonical is None:
            # A small alias map is intentionally conservative; category registry remains source of truth.
            canonical = by_label.get(normalize_key(label.replace("_", " ")))
        if canonical is None or spec.fields[canonical].origin == "offer":
            unmapped.append(label)
            continue
        definition = spec.fields[canonical]
        raw = item.raw_value
        value: Any = parse_scalar(raw)
        unit = definition.unit
        if definition.dtype in {"int", "float"}:
            match = re.search(r"[-+]?\d+(?:\.\d+)?", raw.replace(",", ""))
            if not match:
                unmapped.append(label)
                continue
            value = float(match.group())
            if definition.dtype == "int":
                if not value.is_integer():
                    unmapped.append(label)
                    continue
                value = int(value)
            # Conservative unit conversions only when both units are explicit.
            raw_unit = raw[match.end():].strip().casefold()
            if unit and raw_unit and raw_unit != unit.casefold():
                conversions = {
                    ("tb", "gb"): 1024.0, ("g", "kg"): 0.001,
                    ("cm", "inch"): 1 / 2.54, ("cm", "in"): 1 / 2.54,
                }
                factor = conversions.get((raw_unit, unit.casefold()))
                if factor is None:
                    unmapped.append(label)
                    continue
                value *= factor
                if definition.dtype == "int":
                    value = int(round(value))
        elif definition.dtype == "bool":
            if not isinstance(value, bool):
                unmapped.append(label)
                continue
        elif definition.dtype == "list_str":
            value = [x.strip() for x in re.split(r"[,;/]", raw) if x.strip()]
        elif definition.dtype == "enum":
            match = next((x for x in (definition.enum_values or [])
                          if x.casefold() == raw.casefold()), None)
            if match is None:
                unmapped.append(label)
                continue
            value = match
        elif definition.dtype == "str":
            value = raw
        candidate = AttributeValue(value=value, unit=unit, source=item.source,
                                   confidence=item.confidence, raw_text=raw)
        if canonical in attributes:
            previous = attributes[canonical]
            candidates = conflicts.setdefault(canonical, [previous])
            candidates.append(candidate)
            if precedence[item.source] > precedence[previous.source]:
                attributes[canonical] = candidate
        else:
            attributes[canonical] = candidate
    return NormalizedSpecifications(category=category, attributes=attributes,
                                    conflicts=conflicts), unmapped

def validate_normalized(category: str, normalized: NormalizedSpecifications) -> ValidationReport:
    spec = registry_for(category)
    if not spec:
        return ValidationReport(
            status="partial", issues=[],
            completeness=0.0,
            notes=[f"Category registry for '{category}' is not configured; "
                   "category-specific validation was not performed."]
        )
    issues = []
    for field_name in spec.required_fields:
        if field_name not in normalized.attributes or normalized.attributes[field_name].value is None:
            issues.append(ValidationIssue(field=field_name, kind="missing",
                                          detail="Required specification is missing."))
    for field_name, attr in normalized.attributes.items():
        definition = spec.fields[field_name]
        value = attr.value
        valid = True
        expected = definition.dtype
        if expected == "int":
            valid = isinstance(value, int) and not isinstance(value, bool)
        elif expected == "float":
            valid = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif expected == "str":
            valid = isinstance(value, str)
        elif expected == "bool":
            valid = isinstance(value, bool)
        elif expected == "enum":
            valid = isinstance(value, str) and value in (definition.enum_values or [])
        elif expected == "list_str":
            valid = isinstance(value, list) and all(isinstance(x, str) for x in value)
        if definition.valid_range and isinstance(value, (int, float)):
            valid = valid and definition.valid_range[0] <= value <= definition.valid_range[1]
        if not valid:
            issues.append(ValidationIssue(field=field_name, kind="invalid",
                                          detail=f"Value does not satisfy registry dtype/range ({expected})."))
    for field_name in normalized.conflicts:
        issues.append(ValidationIssue(field=field_name, kind="conflict",
                                      detail="Multiple sources disagree on this attribute."))
    required = len(spec.required_fields)
    present = sum(1 for f in spec.required_fields if f in normalized.attributes)
    completeness = present / required if required else 1.0
    if any(i.kind == "invalid" for i in issues):
        status = "invalid"
    elif issues or completeness < 1:
        status = "partial"
    else:
        status = "valid"
    return ValidationReport(status=status, issues=issues, completeness=completeness)

def analyze_normalized(category: str, normalized: NormalizedSpecifications,
                       validation: ValidationReport, usage: list[str]) -> ProductAnalysis:
    spec = registry_for(category)
    strengths, limitations, usage_fit = [], [], {}
    if not spec:
        return ProductAnalysis(
            strengths=[], limitations=[Insight(
                text="Category registry is not configured; product strengths cannot be scored reliably.",
                evidence_fields=[]
            )], usage_fit={}, evidence_notes=["No registry-derived analysis was performed."]
        )
    for field_name, attr in normalized.attributes.items():
        if attr.value is not None and attr.confidence >= 0.5:
            strengths.append(Insight(
                text=f"{field_name.replace('_', ' ')}: {attr.value}"
                     + (f" {attr.unit}" if attr.unit else ""),
                evidence_fields=[field_name]
            ))
    for issue in validation.issues:
        if issue.kind == "missing":
            limitations.append(Insight(text=f"{issue.field.replace('_', ' ')} is not listed.",
                                       evidence_fields=[]))
    for use in usage:
        profile = spec.usage_profiles.get(use)
        if not profile:
            usage_fit[use] = UsageFit(score=0.5, level="unknown",
                                      rationale="No matching usage profile is configured.",
                                      evidence_fields=[])
            continue
        scores, weights, evidence = [], [], []
        for field_name, weight in profile.field_weights.items():
            attr = normalized.attributes.get(field_name)
            if not attr or not isinstance(attr.value, (int, float)):
                continue
            threshold = profile.good_enough.get(field_name)
            if threshold is None:
                field_def = spec.fields[field_name]
                if field_def.valid_range:
                    low, high = field_def.valid_range
                    threshold = high if field_def.higher_is_better else low
                else:
                    continue
            value = float(attr.value)
            if field_def.higher_is_better is False:
                score = 1.0 if value <= threshold else max(0.0, threshold / max(value, 1e-9))
            else:
                score = min(1.0, value / max(threshold, 1e-9))
            scores.append(score * weight); weights.append(weight); evidence.append(field_name)
        score = sum(scores) / sum(weights) if weights else 0.5
        level = ("excellent" if score >= .85 else "good" if score >= .7
                 else "adequate" if score >= .5 else "poor") if weights else "unknown"
        usage_fit[use] = UsageFit(score=score, level=level,
                                  rationale="Computed from configured registry usage weights.",
                                  evidence_fields=evidence)
    return ProductAnalysis(strengths=strengths, limitations=limitations,
                           usage_fit=usage_fit, evidence_notes=[])

def evaluate_constraint(actual: Any, op: str, expected: Any) -> bool | None:
    if actual is None:
        return None
    try:
        if op == "eq": return actual == expected
        if op == "gte": return actual >= expected
        if op == "lte": return actual <= expected
        if op == "gt": return actual > expected
        if op == "lt": return actual < expected
        if op == "in": return actual in expected
        if op == "contains":
            if isinstance(actual, list): return expected in actual
            return str(expected).casefold() in str(actual).casefold()
    except (TypeError, ValueError):
        return None
    return None
