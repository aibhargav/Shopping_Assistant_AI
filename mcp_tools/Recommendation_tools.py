"""Deterministic recommendation tools: hard filters, preferences, ratings, ranking."""
from __future__ import annotations
from collections import defaultdict
import logging
from math import isfinite
from shopmate_schemas.recommendation import (
    HardFilterInput, HardFilterOutput, UnverifiedProduct, RejectedProduct,
    ConstraintEvaluation, PreferenceFilterInput, PreferenceFilterOutput,
    PreferenceMatch, RatingAnalysisInput, RatingAnalysisOutput,
    ProductRatingAnalysis, ProductRankingInput, ProductRankingOutput, RankedProduct,
)
from utils.logger import get_logger

logger = get_logger(__name__)
logger.setLevel(logging.DEBUG)

from ._shared import evaluate_constraint

def _field_value(product, field: str):
    if field == "price":
        return product.listing.price.amount if product.listing.price else None
    if field == "brand":
        return product.listing.brand
    if field == "condition":
        return product.listing.condition if product.listing.condition != "unknown" else None
    if field == "availability":
        return product.listing.availability if product.listing.availability != "unknown" else None
    attr = product.normalized_specs.attributes.get(field)
    return attr.value if attr else None

def _evaluate(product, constraint, min_confidence: float = 0.5):
    actual = _field_value(product, constraint.field)
    attr = product.normalized_specs.attributes.get(constraint.field)
    if actual is None or (attr is not None and attr.confidence < min_confidence):
        verdict = "unverified"
        passed = None
    else:
        passed = evaluate_constraint(actual, constraint.op, constraint.value)
        verdict = "unverified" if passed is None else "pass" if passed else "fail"
    logger.debug(
        "Constraint evaluated: listing_id=%s field=%s op=%s verdict=%s",
        product.listing.listing_id,
        constraint.field,
        constraint.op,
        verdict,
    )
    shortfall = None
    if verdict == "fail" and isinstance(actual, (int, float)) and isinstance(constraint.value, (int, float)):
        if constraint.value:
            shortfall = max(0.0, abs(float(constraint.value) - float(actual)) / abs(float(constraint.value)))
    return ConstraintEvaluation(
        constraint_id=constraint.constraint_id, field=constraint.field,
        verdict=verdict, expected=constraint.value, actual=actual,
        shortfall_pct=shortfall,
        note="Attribute missing or confidence below threshold." if verdict == "unverified" else None
    )

async def apply_hard_filters(input_data: HardFilterInput | dict) -> HardFilterOutput:
    logger.info("Hard product filtering invoked")
    try:
        data = HardFilterInput.model_validate(input_data)
    except Exception:
        logger.exception("Hard filter input validation failed")
        raise
    logger.debug(
        "Hard filter input: products=%d condition=%s budget=%r "
        "constraints=%d min_confidence=%s",
        len(data.products),
        data.requirements.condition,
        data.requirements.budget,
        len(data.requirements.constraints),
        data.min_attribute_confidence,
    )
    eligible, unverified, rejected = [], [], []
    evaluations = {}
    for product in data.products:
        listing = product.listing
        current = []
        failed = []
        unknown = []
        if product.validation.status == "invalid":
            logger.warning(
                "Product rejected as invalid: listing_id=%s",
                listing.listing_id,
            )
            rejected.append(RejectedProduct(listing_id=listing.listing_id, title=listing.title,
                                            reason="data_invalid"))
            evaluations[listing.listing_id] = []
            continue
        # Built-in offer-level rules
        rules = []
        budget = data.requirements.budget
        if budget.max_price is not None:
            rules.append(("budget_max", "price", "lte", budget.max_price))
        if budget.min_price is not None:
            rules.append(("budget_min", "price", "gte", budget.min_price))
        for idx, c in enumerate(data.requirements.constraints):
            rules.append((c.constraint_id, c.field, c.op, c.value))
        for cid, field, op, expected in rules:
            from types import SimpleNamespace
            c = SimpleNamespace(constraint_id=cid, field=field, op=op, value=expected)
            ev = _evaluate(product, c, data.min_attribute_confidence)
            current.append(ev)
            if ev.verdict == "fail": failed.append(ev)
            elif ev.verdict == "unverified": unknown.append(ev.constraint_id)
        if data.requirements.brands_include:
            brand = (listing.brand or "").casefold()
            if not brand:
                unknown.append("brands_include")
                current.append(ConstraintEvaluation(constraint_id="brands_include", field="brand",
                    verdict="unverified", expected=data.requirements.brands_include))
            elif not any(x.casefold() == brand for x in data.requirements.brands_include):
                ev = ConstraintEvaluation(constraint_id="brands_include", field="brand",
                    verdict="fail", expected=data.requirements.brands_include, actual=listing.brand)
                current.append(ev); failed.append(ev)
        if listing.brand and any(x.casefold() == listing.brand.casefold()
                                 for x in data.requirements.brands_exclude):
            ev = ConstraintEvaluation(constraint_id="brands_exclude", field="brand",
                verdict="fail", expected=data.requirements.brands_exclude, actual=listing.brand)
            current.append(ev); failed.append(ev)
        if listing.condition == "unknown":
            unknown.append("condition")
        elif listing.condition not in data.requirements.condition:
            ev = ConstraintEvaluation(constraint_id="condition", field="condition",
                verdict="fail", expected=data.requirements.condition, actual=listing.condition)
            current.append(ev); failed.append(ev)
        if listing.availability == "out_of_stock":
            ev = ConstraintEvaluation(constraint_id="availability", field="availability",
                verdict="fail", expected="in_stock", actual="out_of_stock")
            current.append(ev); failed.append(ev)
        elif listing.availability == "unknown":
            unknown.append("availability")
        evaluations[listing.listing_id] = current
        if failed:
            logger.debug(
                "Product rejected: listing_id=%s failed_constraints=%d",
                listing.listing_id,
                len(failed),
            )
            rejected.append(RejectedProduct(listing_id=listing.listing_id, title=listing.title,
                                            reason="constraint_failed", failed=failed))
        elif unknown:
            logger.debug(
                "Product unverified: listing_id=%s unknown_constraints=%d",
                listing.listing_id,
                len(set(unknown)),
            )
            unverified.append(UnverifiedProduct(product=product,
                                                unverified_constraint_ids=sorted(set(unknown))))
        else:
            logger.debug("Product eligible: listing_id=%s", listing.listing_id)
            eligible.append(product)
    output = HardFilterOutput(
        eligible=eligible,
        unverified=unverified,
        rejected=rejected,
        evaluations=evaluations,
    )
    logger.info(
        "Hard product filtering completed | eligible=%d | unverified=%d | rejected=%d",
        len(output.eligible),
        len(output.unverified),
        len(output.rejected),
    )
    return output

async def apply_preference_filters(input_data: PreferenceFilterInput | dict) -> PreferenceFilterOutput:
    logger.info("Preference filtering invoked")
    try:
        data = PreferenceFilterInput.model_validate(input_data)
    except Exception:
        logger.exception("Preference filter input validation failed")
        raise
    logger.debug(
        "Preference filter input: products=%d constraints=%d preferred_brands=%s",
        len(data.products),
        len(data.preferences.constraints),
        data.preferences.preferred_brands,
    )
    matches = []
    for product in data.products:
        evaluations = []
        matched = evaluated = 0
        constraints = data.preferences.constraints
        for c in constraints:
            ev = _evaluate(product, c)
            evaluations.append(ev)
            if ev.verdict != "unverified":
                evaluated += 1
                if ev.verdict == "pass": matched += 1
        brand = product.listing.brand
        if data.preferences.preferred_brands:
            verdict = ("unverified" if not brand else
                       "pass" if any(brand.casefold() == b.casefold()
                                     for b in data.preferences.preferred_brands) else "fail")
            evaluations.append(ConstraintEvaluation(
                constraint_id="preferred_brands", field="brand", verdict=verdict,
                expected=data.preferences.preferred_brands, actual=brand
            ))
            if verdict != "unverified":
                evaluated += 1
                if verdict == "pass": matched += 1
        total = len(constraints) + (1 if data.preferences.preferred_brands else 0)
        score = matched / evaluated if evaluated else 0.0
        matches.append(PreferenceMatch(
            listing_id=product.listing.listing_id, evaluations=evaluations,
            matched_count=matched, evaluated_count=evaluated,
            total_preferences=total, score=score
        ))
        logger.debug(
            "Preference match: listing_id=%s matched=%d/%d evaluated=%d score=%.3f",
            product.listing.listing_id,
            matched,
            total,
            evaluated,
            score,
        )
    logger.info(
        "Preference filtering completed | matches=%d",
        len(matches),
    )
    return PreferenceFilterOutput(matches=matches)

async def analyze_product_ratings(input_data: RatingAnalysisInput | dict) -> RatingAnalysisOutput:
    logger.info("Product rating analysis invoked")
    try:
        data = RatingAnalysisInput.model_validate(input_data)
    except Exception:
        logger.exception("Rating analysis input validation failed")
        raise
    logger.debug(
        "Rating analysis input: listings=%d prior_mean=%s prior_weight=%s",
        len(data.listings),
        data.prior_mean,
        data.prior_weight,
    )
    analyses = []
    for listing in data.listings:
        avg, count = listing.rating, listing.rating_count
        if avg is None or count is None or count == 0:
            score, reliability = None, "none"
            logger.debug(
                "Rating unavailable: listing_id=%s",
                listing.listing_id,
            )
        else:
            score = ((data.prior_weight * data.prior_mean) + (count * avg)) / (data.prior_weight + count) if data.prior_weight + count else avg
            reliability = "high" if count >= 500 else "medium" if count >= 50 else "low"
            logger.debug(
                "Rating calculated: listing_id=%s average=%s count=%s "
                "bayesian_score=%r reliability=%s",
                listing.listing_id,
                avg,
                count,
                score,
                reliability,
            )
        analyses.append(ProductRatingAnalysis(
            listing_id=listing.listing_id, average_rating=avg, rating_count=count,
            bayesian_score=score, reliability=reliability,
            notes=["No rating data available."] if reliability == "none" else []
        ))
    logger.info(
        "Product rating analysis completed | analyses=%d",
        len(analyses),
    )
    return RatingAnalysisOutput(analyses=analyses)

async def rank_products(input_data: ProductRankingInput | dict) -> ProductRankingOutput:
    logger.info("Product ranking invoked")
    try:
        data = ProductRankingInput.model_validate(input_data)
    except Exception:
        logger.exception("Product ranking input validation failed")
        raise
    cfg = data.config
    logger.debug(
        "Ranking input: products=%d preference_matches=%d rating_analyses=%d "
        "usage=%s top_k=%d",
        len(data.products),
        len(data.preference_matches),
        len(data.rating_analyses),
        data.usage,
        cfg.top_k,
    )
    pref_by_id = {x.listing_id: x for x in data.preference_matches}
    rating_by_id = {x.listing_id: x for x in data.rating_analyses}
    raw = []
    for product in data.products:
        lid = product.listing.listing_id
        usage_scores = [product.analysis.usage_fit[u].score
                        for u in data.usage if product.analysis and u in product.analysis.usage_fit]
        usage = sum(usage_scores) / len(usage_scores) if usage_scores else 0.5
        pref = pref_by_id.get(lid)
        pref_score = pref.score if pref and pref.evaluated_count else 0.5
        rating = rating_by_id.get(lid)
        rating_score = ((rating.bayesian_score - 1) / 4
                        if rating and rating.bayesian_score is not None else None)
        price = product.listing.price.amount if product.listing.price else None
        raw.append({"product": product, "usage": usage, "pref": pref_score,
                    "rating": rating_score, "price": price, "rating_obj": rating})
    # Value signal: usage fit / price, min-max normalized.
    value_raw = {x["product"].listing.listing_id:
                 (x["usage"] / x["price"] if x["price"] and x["price"] > 0 else None)
                 for x in raw}
    known_values = [v for v in value_raw.values() if v is not None]
    low, high = (min(known_values), max(known_values)) if known_values else (None, None)
    available = {
        "usage": any(x["usage"] is not None for x in raw),
        "preferences": any(pref_by_id.get(x["product"].listing.listing_id) and
                           pref_by_id[x["product"].listing.listing_id].evaluated_count for x in raw),
        "rating": any(x["rating"] is not None for x in raw),
        "value": low is not None,
    }
    weights = {"usage": cfg.w_usage_fit, "preferences": cfg.w_preferences,
               "rating": cfg.w_rating, "value": cfg.w_value}
    weights = {k: v for k, v in weights.items() if available[k] and v > 0}
    total_weight = sum(weights.values())
    if total_weight:
        weights = {k: v / total_weight for k, v in weights.items()}
    ranked = []
    for x in raw:
        product = x["product"]; lid = product.listing.listing_id
        vraw = value_raw[lid]
        value = (0.5 if low == high else (vraw-low)/(high-low)) if vraw is not None and low is not None else None
        signals = {"usage": x["usage"], "preferences": x["pref"],
                   "rating": x["rating"], "value": value}
        score = sum(weights[k] * signals[k] for k in weights)
        unknown_ids = data.unverified_constraint_ids.get(lid, [])
        penalty = cfg.unverified_penalty if unknown_ids else 0.0
        score -= penalty
        breakdown = {k: float(signals[k]) for k in weights}
        breakdown["penalty"] = penalty
        reasons = []
        if x["usage"] >= .7: reasons.append("Strong fit for the requested usage based on configured usage profiles.")
        if x["pref"] >= .7 and "preferences" in weights: reasons.append("Matches most evaluated preferences.")
        if x["rating"] is not None and x["rating"] >= .8: reasons.append("Strong Bayesian rating signal.")
        caveats = []
        if unknown_ids: caveats.append("Some hard constraints could not be verified.")
        if product.validation.status != "valid": caveats.append("Specification validation is not fully valid.")
        ranked.append((score, x["price"], -(x["rating_obj"].rating_count or 0) if x["rating_obj"] else 0,
                       lid, product, breakdown, unknown_ids, pref_by_id.get(lid),
                       x["rating_obj"], reasons, caveats))
    ranked.sort(key=lambda x: (-x[0], x[1] if x[1] is not None else float("inf"), x[2], x[3]))
    logger.debug(
        "Normalized ranking signals: available_usage=%s available_preferences=%s "
        "available_rating=%s available_value=%s weights=%s",
        available["usage"],
        available["preferences"],
        available["rating"],
        available["value"],
        weights,
    )
    result = []
    for index, item in enumerate(ranked[:cfg.top_k], 1):
        score, _, _, _, product, breakdown, unknown, pref, rating, reasons, caveats = item
        logger.debug(
            "Ranked product: rank=%d listing_id=%s score=%.6f eligibility=%s "
            "penalty=%r unknown_constraints=%d",
            index,
            product.listing.listing_id,
            score,
            "unverified" if unknown else "verified",
            breakdown.get("penalty", 0.0),
            len(unknown),
        )
        result.append(RankedProduct(
            product=product, rank=index, score=score, score_breakdown=breakdown,
            eligibility="unverified" if unknown else "verified",
            unverified_constraint_ids=unknown, preference_matches=pref,
            rating_analysis=rating, reasons=reasons, caveats=caveats
        ))
    output = ProductRankingOutput(ranked=result)
    logger.info(
        "Product ranking completed | ranked=%d | candidates=%d",
        len(output.ranked),
        len(ranked),
    )
    return output
