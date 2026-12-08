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
from utils.logger import get_logger

logger = get_logger(__name__)
logger.setLevel(logging.DEBUG)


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
    logger.debug(
        "Building marketplace query for category=%r",
        getattr(search_request, "category", None),
    )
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
    query = " ".join(str(part).strip() for part in parts if str(part).strip())
    logger.debug("Built marketplace query: %r", query)
    return query


def _native_id_from_product(marketplace: str, product: dict) -> str | None:
    if marketplace == "amazon":
        asin = product.get("asin")
        if asin:
            native_id = str(asin).strip()
            logger.debug("Resolved Amazon native ID from ASIN")
            return native_id
        match = re.search(r"/dp/([A-Z0-9]{10})", product.get("url", ""), re.I)
        native_id = match.group(1).upper() if match else None
        logger.debug(
            "Resolved Amazon native ID from URL: found=%s",
            native_id is not None,
        )
        return native_id

    url = product.get("url", "")
    parsed = urlparse(url)
    pid = parse_qs(parsed.query).get("pid", [None])[0]
    if pid:
        native_id = str(pid).strip()
        logger.debug("Resolved Flipkart native ID from pid parameter")
        return native_id

    # Keep a deterministic fallback from the Flipkart product path.
    path_parts = [part for part in parsed.path.split("/") if part]
    if path_parts:
        native_id = path_parts[-1]
        logger.debug("Resolved Flipkart native ID from product path")
        return native_id
    logger.debug("Could not resolve native listing ID")
    return None


def _to_product_listing(marketplace: str, product: dict) -> ProductListing:
    platform = str(product.get("platform") or "").casefold()
    expected_platform = "amazon" if marketplace == "amazon" else "flipkart"
    if platform and platform != expected_platform:
        logger.warning(
            "Scraper platform mismatch for marketplace=%s: got=%r expected=%r",
            marketplace,
            product.get("platform"),
            expected_platform,
        )
        raise ValueError(
            f"Scraper returned platform '{product.get('platform')}' "
            f"while searching '{marketplace}'."
        )

    native_id = _native_id_from_product(marketplace, product)
    if not native_id:
        logger.error("Scraper result is missing a stable marketplace listing ID")
        raise ValueError("Scraper result is missing a stable marketplace listing ID.")

    title = str(product.get("title") or "").strip()
    product_url = str(product.get("url") or "").strip()
    if not title or not product_url:
        logger.error(
            "Scraper result is missing title or URL: listing_id=%s",
            native_id,
        )
        raise ValueError("Scraper result is missing title or product URL.")

    price_text = product.get("price")
    price_amount = None
    if price_text:
        # Use the parser already tested in marketplace_search.py.
        import marketplace_search as scraper
        price_amount = scraper.price_to_number(price_text)

    price = Money(amount=price_amount, currency="INR") if price_amount is not None else None
    details = str(product.get("details") or "").strip()
    logger.debug(
        "Converted scraper result to listing: marketplace=%s listing_id=%s price=%r",
        marketplace,
        native_id,
        price_amount,
    )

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
        image_url=product.get("image_url"),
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
        logger.debug(
            "Initialized Playwright marketplace provider: headless=%s",
            self.headless,
        )

    async def search(
        self,
        marketplace: str,
        search_request,
        limit: int,
        timeout_s: float,
    ) -> list[ProductListing]:
        logger.debug(
            "Starting provider search: marketplace=%s limit=%d timeout_s=%s",
            marketplace,
            limit,
            timeout_s,
        )
        import marketplace_search as scraper

        query = build_marketplace_query(search_request)
        logger.info(
            "Marketplace provider search started | marketplace=%s | query=%r",
            marketplace,
            query,
        )

        async def _run_search():
            logger.debug("Launching Playwright Chromium for marketplace=%s", marketplace)
            if marketplace == "amazon":
                logger.info(
                    "Amazon browser initialization started | headless=%s",
                    self.headless,
                )
            async with scraper.async_playwright() as playwright:
                browser = await playwright.chromium.launch(headless=self.headless)
                if marketplace == "amazon":
                    logger.info("Amazon browser initialized")
                try:
                    page = await browser.new_page()
                    if marketplace == "amazon":
                        logger.info("Amazon browser page initialized")
                    logger.debug("Opened new browser page for marketplace=%s", marketplace)
                    if marketplace == "amazon":
                        raw_products = await scraper.search_amazon(page, query)
                    elif marketplace == "flipkart":
                        raw_products = await scraper.search_flipkart(page, query)
                    else:
                        logger.error("Unsupported marketplace requested: %s", marketplace)
                        raise ValueError(f"Unsupported marketplace: {marketplace}")

                    # The existing scraper's per-marketplace cap is 40.
                    # Respect the MCP input cap without modifying scraper globals.
                    logger.debug(
                        "Scraper returned %d raw results for marketplace=%s",
                        len(raw_products),
                        marketplace,
                    )
                    logger.info(
                        "Marketplace scraper returned | marketplace=%s | "
                        "result_count=%d",
                        marketplace,
                        len(raw_products),
                    )
                    discarded_by_limit = max(0, len(raw_products) - limit)
                    if discarded_by_limit:
                        logger.info(
                            "Marketplace results capped | marketplace=%s | "
                            "discarded=%d | limit=%d",
                            marketplace,
                            discarded_by_limit,
                            limit,
                        )
                    raw_products = raw_products[:limit]
                    listings = []
                    for index, item in enumerate(raw_products, start=1):
                        try:
                            listings.append(_to_product_listing(marketplace, item))
                        except Exception:
                            logger.exception(
                                "Scraper result conversion failed | "
                                "marketplace=%s | result_index=%d",
                                marketplace,
                                index,
                            )
                            raise
                    logger.info(
                        "Marketplace provider search completed | "
                        "marketplace=%s | accepted_listings=%d",
                        marketplace,
                        len(listings),
                    )
                    return listings
                finally:
                    logger.debug("Closing browser for marketplace=%s", marketplace)
                    await browser.close()

        max_attempts = max(1, int(os.getenv("SHOPMATE_MARKETPLACE_MAX_ATTEMPTS", "3")))
        retry_base_delay = max(
            0.0, float(os.getenv("SHOPMATE_MARKETPLACE_RETRY_BASE_DELAY", "1.0"))
        )
        for attempt in range(1, max_attempts + 1):
            try:
                # _run_search creates a fresh Playwright browser for every attempt.
                return await asyncio.wait_for(_run_search(), timeout=timeout_s)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if attempt >= max_attempts:
                    logger.exception(
                        "Marketplace retries exhausted | marketplace=%s | "
                        "attempt=%d | max_attempts=%d | exception_type=%s",
                        marketplace, attempt, max_attempts, type(exc).__name__,
                    )
                    raise
                delay = retry_base_delay * (2 ** (attempt - 1))
                logger.warning(
                    "Marketplace search attempt failed; retrying | marketplace=%s | "
                    "attempt=%d | max_attempts=%d | delay_s=%.2f | "
                    "exception_type=%s | exception_message=%s",
                    marketplace, attempt, max_attempts, delay,
                    type(exc).__name__, str(exc),
                )
                if delay:
                    await asyncio.sleep(delay)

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
        logger.warning(
            "Lookup is not implemented: marketplace=%s listing_ids=%d",
            marketplace,
            len(listing_ids),
        )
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
    logger.debug(
        "Configured marketplace provider: %s",
        type(provider).__name__,
    )


def _get_provider() -> MarketplaceProvider:
    global _provider
    if _provider is None:
        logger.debug("No marketplace provider configured; creating Playwright provider")
        _provider = PlaywrightMarketplaceProvider()
    else:
        logger.debug(
            "Using configured marketplace provider: %s",
            type(_provider).__name__,
        )
    return _provider


async def marketplace_product_search(
    input_data: MarketplaceSearchInput | dict,
) -> MarketplaceSearchOutput:
    logger.info("Marketplace search tool invoked")
    logger.debug("Validating marketplace search input")
    try:
        request = MarketplaceSearchInput.model_validate(input_data)
    except Exception:
        logger.exception("Marketplace search input validation failed")
        raise
    logger.debug(
        "Marketplace search input validated: mode=%s marketplaces=%s limit=%d timeout_s=%s",
        request.mode,
        request.search_request.marketplaces,
        request.per_marketplace_limit,
        request.timeout_s,
    )
    provider = _get_provider()

    errors: list[ToolError] = []
    listings: list[ProductListing] = []
    statuses: dict[str, str] = {}
    queries_used: list[str] = []
    raw_result_count = 0

    query = build_marketplace_query(request.search_request)
    logger.info(
        "Marketplace search execution plan | mode=%s | query=%r | "
        "marketplaces=%s",
        request.mode,
        query,
        request.search_request.marketplaces,
    )

    for marketplace in request.search_request.marketplaces:
        logger.debug(
            "Processing marketplace: %s mode=%s",
            marketplace,
            request.mode,
        )
        query_recorded = False
        try:
            if request.mode == "search":
                logger.info(
                    "Dispatching marketplace search | marketplace=%s | query=%r",
                    marketplace,
                    query,
                )
                found = await provider.search(
                    marketplace,
                    request.search_request,
                    request.per_marketplace_limit,
                    request.timeout_s,
                )
                queries_used.append(f"{marketplace}: {query}")
                query_recorded = True
                logger.debug(
                    "Search completed for marketplace=%s raw_found=%d",
                    marketplace,
                    len(found),
                )
                logger.info(
                    "Marketplace search returned | marketplace=%s | "
                    "result_count=%d | query_recorded=yes",
                    marketplace,
                    len(found),
                )
            else:
                ids = [
                    listing_id
                    for listing_id in request.listing_ids
                    if listing_id.startswith(f"{marketplace}:")
                ]
                if not ids:
                    logger.debug(
                        "No listing IDs supplied for lookup marketplace=%s",
                        marketplace,
                    )
                    statuses[marketplace] = "success"
                    continue
                logger.debug(
                    "Starting lookup for marketplace=%s listing_ids=%d",
                    marketplace,
                    len(ids),
                )
                found = await provider.lookup(
                    marketplace,
                    ids,
                    request.search_request,
                    request.timeout_s,
                )

            validated = []
            for index, item in enumerate(found, start=1):
                try:
                    validated.append(ProductListing.model_validate(item))
                except Exception:
                    logger.exception(
                        "Marketplace listing validation failed | "
                        "marketplace=%s | listing_index=%d",
                        marketplace,
                        index,
                    )
                    raise
            raw_result_count += len(validated)
            listings.extend(validated)
            statuses[marketplace] = "success"
            logger.debug(
                "Marketplace %s succeeded with %d validated listings",
                marketplace,
                len(validated),
            )

        except asyncio.TimeoutError:
            logger.exception(
                "Marketplace request timed out | marketplace=%s | "
                "timeout_s=%s | query_recorded=%s",
                marketplace,
                request.timeout_s,
                query_recorded,
            )
            statuses[marketplace] = "failed"
            tool_error = ToolError(
                code="TIMEOUT",
                message=f"{marketplace} request exceeded {request.timeout_s} seconds.",
                retryable=True,
                source=marketplace,
            )
            errors.append(tool_error)
            if marketplace == "amazon":
                logger.info(
                    "Amazon exception converted to failed marketplace result | "
                    "error=%s",
                    tool_error.model_dump(mode="json"),
                )
        except NotImplementedError as exc:
            logger.exception(
                "Marketplace operation is not implemented | "
                "marketplace=%s | query_recorded=%s",
                marketplace,
                query_recorded,
            )
            statuses[marketplace] = "failed"
            tool_error = ToolError(
                code="UNKNOWN",
                message=str(exc),
                retryable=False,
                source=marketplace,
            )
            errors.append(tool_error)
            if marketplace == "amazon":
                logger.info(
                    "Amazon exception converted to failed marketplace result | "
                    "error=%s",
                    tool_error.model_dump(mode="json"),
                )
        except Exception as exc:
            logger.exception(
                "Marketplace operation failed | marketplace=%s | "
                "query_recorded=%s",
                marketplace,
                query_recorded,
            )
            statuses[marketplace] = "failed"
            tool_error = ToolError(
                code="UNKNOWN",
                message=f"{type(exc).__name__}: {exc}",
                retryable=True,
                source=marketplace,
            )
            errors.append(tool_error)
            if marketplace == "amazon":
                logger.info(
                    "Amazon exception converted to failed marketplace result | "
                    "exception_type=%s | exception_message=%s | error=%s",
                    type(exc).__name__,
                    str(exc),
                    tool_error.model_dump(mode="json"),
                )

    succeeded = sum(value == "success" for value in statuses.values())
    failed = sum(value == "failed" for value in statuses.values())

    if succeeded == 0:
        status = "failed"
    elif failed or errors:
        status = "partial"
    else:
        status = "success"

    logger.info(
        "Marketplace search aggregate | succeeded=%d | failed=%d | status=%s | "
        "queries_used=%s | validated_results=%d",
        succeeded,
        failed,
        status,
        queries_used,
        len(listings),
    )

    # Keep one result per stable marketplace listing ID.
    unique: dict[str, ProductListing] = {}
    for listing in listings:
        if listing.listing_id in unique:
            logger.debug(
                "Discarding duplicate listing | marketplace=%s",
                listing.marketplace,
            )
            continue
        unique[listing.listing_id] = listing

    duplicates_discarded = len(listings) - len(unique)

    output = MarketplaceSearchOutput(
        search_id=str(uuid4()),
        status=status,
        listings=list(unique.values()),
        raw_result_count=raw_result_count,
        queries_used=queries_used,
        per_marketplace_status=statuses,
        errors=errors,
    )
    logger.info(
        "Marketplace search completed | status=%s | marketplaces=%d "
        "| listings=%d | raw_results=%d | errors=%d",
        output.status,
        len(statuses),
        len(output.listings),
        raw_result_count,
        len(errors),
    )
    logger.info(
        "Combined marketplace result count | accepted=%d | "
        "duplicates_discarded=%d | raw_result_count=%d",
        len(output.listings),
        duplicates_discarded,
        output.raw_result_count,
    )
    return output
