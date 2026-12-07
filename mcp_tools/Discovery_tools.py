"""Discovery MCP tool backed by the existing marketplace_search.py scraper.

The scraper itself remains unchanged. This module adapts its existing
search_amazon/search_flipkart functions into the ProductListing contract.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
from datetime import datetime, timezone
from typing import Protocol
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

from shopmate_schemas.common import Money, ToolError
from shopmate_schemas.discovery import MarketplaceSearchInput, MarketplaceSearchOutput
from shopmate_schemas.listings import ProductListing

logger = logging.getLogger(__name__)


class MarketplaceProvider(Protocol):
    async def search(
        self,
        marketplace: str,
        search_request,
        limit: int,
        timeout_s: float,
    ) -> list[ProductListing]:
        ...

    async def lookup(
        self,
        marketplace: str,
        listing_ids: list[str],
        search_request,
        timeout_s: float,
    ) -> list[ProductListing]:
        ...


def build_marketplace_query(search_request) -> str:
    """Build a deterministic search phrase from the structured SearchRequest.

    The current SearchRequest schema has no original free-text query field,
    so this adapter uses only the explicit category and hard requirements.
    """
    parts = [search_request.category]

    requirements = search_request.requirements
    if requirements.brands_include:
        parts.extend(requirements.brands_include)

    field_phrases = {
        "ram_gb": "GB RAM",
        "storage_gb": "GB SSD",
        "storage_type": "",
        "processor": "",
        "cpu": "",
        "cpu_family": "",
        "cpu_tier": "",
        "screen_size_inches": "inch",
        "weight_kg": "kg",
    }

    for constraint in requirements.constraints:
        field = constraint.field
        value = constraint.value
        if isinstance(value, list):
            rendered = " ".join(str(item) for item in value)
        elif isinstance(value, bool):
            rendered = "yes" if value else "no"
        else:
            rendered = str(value)

        unit = constraint.unit or field_phrases.get(field, "")
        label = field.replace("_", " ")
        if field in {"processor", "cpu", "cpu_family", "cpu_tier"}:
            parts.append(rendered)
        elif field == "ram_gb":
            parts.append(f"{rendered} GB RAM")
        elif field == "storage_gb":
            parts.append(f"{rendered} GB SSD")
        elif unit:
            parts.append(f"{rendered} {unit}".strip())
        else:
            parts.append(f"{label} {rendered}")

    budget = requirements.budget
    if budget.max_price is not None:
        parts.extend(["under", f"{budget.max_price:g}"])

    # Remove accidental duplicate whitespace/terms while retaining order.
    return " ".join(str(part).strip() for part in parts if str(part).strip())


def _native_id_from_product(marketplace: str, product: dict) -> str | None:
    if marketplace == "amazon":
        asin = product.get("asin")
        if asin:
            return str(asin).strip()
        match = re.search(r"/dp/([A-Z0-9]{10})", product.get("url", ""), re.I)
        return match.group(1).upper() if match else None

    url = product.get("url", "")
    parsed = urlparse(url)
    pid = parse_qs(parsed.query).get("pid", [None])[0]
    if pid:
        return str(pid).strip()

    # Keep a deterministic fallback from the Flipkart product path.
    path_parts = [part for part in parsed.path.split("/") if part]
    if path_parts:
        return path_parts[-1]
    return None


def _to_product_listing(marketplace: str, product: dict) -> ProductListing:
    platform = str(product.get("platform") or "").casefold()
    expected_platform = "amazon" if marketplace == "amazon" else "flipkart"
    if platform and platform != expected_platform:
        raise ValueError(
            f"Scraper returned platform '{product.get('platform')}' "
            f"while searching '{marketplace}'."
        )

    native_id = _native_id_from_product(marketplace, product)
    if not native_id:
        raise ValueError("Scraper result is missing a stable marketplace listing ID.")

    title = str(product.get("title") or "").strip()
    product_url = str(product.get("url") or "").strip()
    if not title or not product_url:
        raise ValueError("Scraper result is missing title or product URL.")

    price_text = product.get("price")
    price_amount = None
    if price_text:
        # Use the parser already tested in marketplace_search.py.
        import marketplace_search as scraper
        price_amount = scraper.price_to_number(price_text)

    price = Money(amount=price_amount, currency="INR") if price_amount is not None else None
    details = str(product.get("details") or "").strip()

    # The scraper extracts card-level text but does not produce a verified
    # key/value specification map. Keep it as description instead of guessing.
    return ProductListing(
        listing_id=f"{marketplace}:{native_id}",
        marketplace=marketplace,
        native_id=native_id,
        canonical_key=None,
        title=title,
        brand=None,
        model_number=None,
        price=price,
        mrp=None,
        availability="unknown",
        condition="unknown",
        seller=None,
        product_url=product_url,
        raw_specifications={},
        description=details or None,
        rating=product.get("rating"),
        rating_count=product.get("rating_count"),
        variants=[],
        detail_level="search_only",
        retrieved_at=datetime.now(timezone.utc),
    )


class PlaywrightMarketplaceProvider:
    """Adapter that calls the user's existing tested scraper functions."""

    def __init__(self, *, headless: bool | None = None) -> None:
        self.headless = (
            os.getenv("SHOPMATE_PLAYWRIGHT_HEADLESS", "true").casefold()
            not in {"0", "false", "no"}
            if headless is None
            else headless
        )

    async def search(
        self,
        marketplace: str,
        search_request,
        limit: int,
        timeout_s: float,
    ) -> list[ProductListing]:
        import marketplace_search as scraper

        query = build_marketplace_query(search_request)

        async def _run_search():
            async with scraper.async_playwright() as playwright:
                browser = await playwright.chromium.launch(headless=self.headless)
                try:
                    page = await browser.new_page()
                    if marketplace == "amazon":
                        raw_products = await scraper.search_amazon(page, query)
                    elif marketplace == "flipkart":
                        raw_products = await scraper.search_flipkart(page, query)
                    else:
                        raise ValueError(f"Unsupported marketplace: {marketplace}")

                    # The existing scraper's per-marketplace cap is 40.
                    # Respect the MCP input cap without modifying scraper globals.
                    raw_products = raw_products[:limit]
                    return [
                        _to_product_listing(marketplace, item)
                        for item in raw_products
                    ]
                finally:
                    await browser.close()

        return await asyncio.wait_for(_run_search(), timeout=timeout_s)

    async def lookup(
        self,
        marketplace: str,
        listing_ids: list[str],
        search_request,
        timeout_s: float,
    ) -> list[ProductListing]:
        # marketplace_search.py currently implements search-result scraping
        # only; it has no product-detail-page lookup function. Do not pretend
        # search cards are detail-fetched records.
        raise NotImplementedError(
            "The current marketplace_search.py supports search only. "
            "A product-detail lookup function must be added before lookup mode "
            "can return detail_fetched listings."
        )


_provider: MarketplaceProvider | None = None


def configure_marketplace_provider(provider: MarketplaceProvider) -> None:
    """Inject a provider (useful for tests or a future official API adapter)."""
    global _provider
    _provider = provider


def _get_provider() -> MarketplaceProvider:
    global _provider
    if _provider is None:
        _provider = PlaywrightMarketplaceProvider()
    return _provider


async def marketplace_product_search(
    input_data: MarketplaceSearchInput | dict,
) -> MarketplaceSearchOutput:
    request = MarketplaceSearchInput.model_validate(input_data)
    provider = _get_provider()

    errors: list[ToolError] = []
    listings: list[ProductListing] = []
    statuses: dict[str, str] = {}
    queries_used: list[str] = []
    raw_result_count = 0

    query = build_marketplace_query(request.search_request)

    for marketplace in request.search_request.marketplaces:
        try:
            if request.mode == "search":
                found = await provider.search(
                    marketplace,
                    request.search_request,
                    request.per_marketplace_limit,
                    request.timeout_s,
                )
                queries_used.append(f"{marketplace}: {query}")
            else:
                ids = [
                    listing_id
                    for listing_id in request.listing_ids
                    if listing_id.startswith(f"{marketplace}:")
                ]
                if not ids:
                    statuses[marketplace] = "success"
                    continue
                found = await provider.lookup(
                    marketplace,
                    ids,
                    request.search_request,
                    request.timeout_s,
                )

            validated = [ProductListing.model_validate(item) for item in found]
            raw_result_count += len(validated)
            listings.extend(validated)
            statuses[marketplace] = "success"

        except asyncio.TimeoutError:
            statuses[marketplace] = "failed"
            errors.append(
                ToolError(
                    code="TIMEOUT",
                    message=f"{marketplace} request exceeded {request.timeout_s} seconds.",
                    retryable=True,
                    source=marketplace,
                )
            )
        except NotImplementedError as exc:
            statuses[marketplace] = "failed"
            errors.append(
                ToolError(
                    code="UNKNOWN",
                    message=str(exc),
                    retryable=False,
                    source=marketplace,
                )
            )
        except Exception as exc:
            logger.exception("Marketplace operation failed: %s", marketplace)
            statuses[marketplace] = "failed"
            errors.append(
                ToolError(
                    code="UNKNOWN",
                    message=f"{type(exc).__name__}: {exc}",
                    retryable=False,
                    source=marketplace,
                )
            )

    succeeded = sum(value == "success" for value in statuses.values())
    failed = sum(value == "failed" for value in statuses.values())

    if succeeded == 0:
        status = "failed"
    elif failed or errors:
        status = "partial"
    else:
        status = "success"

    # Keep one result per stable marketplace listing ID.
    unique: dict[str, ProductListing] = {}
    for listing in listings:
        unique.setdefault(listing.listing_id, listing)

    return MarketplaceSearchOutput(
        search_id=str(uuid4()),
        status=status,
        listings=list(unique.values()),
        raw_result_count=raw_result_count,
        queries_used=queries_used,
        per_marketplace_status=statuses,
        errors=errors,
    )
